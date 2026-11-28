"""Registration E-DRIFT (prereg/M1.md): exact-target drift coverage of versioned answers. SIMULATION on surrogate
environments; the HW-surrogate source is DIAGNOSTIC (built from the held-out HW1 window-1 pool).

    python shotstop/drift_eval.py hw   [reps]   ->  results/E_DRIFT_hw.json
    python shotstop/drift_eval.py syn  [reps]   ->  results/E_DRIFT_syn.json
    python shotstop/drift_eval.py synf [reps]   ->  results/E_DRIFT_synf.json  (CONF-A6 CA-e: W21-W38, source SYN-F)
    python shotstop/drift_eval.py hwF  [reps]   ->  results/E_DRIFT_hw_frozen.json  (E-DRIFT-F: frozen SHOTSTOP-A6, growth cap
    python shotstop/drift_eval.py synF [reps]   ->  results/E_DRIFT_syn_frozen.json of the A7 selection, same environments
                                                                               and streams as hw / syn)

Environment: five states per circuit on a common external clock (HW1 execution times, 24 h period); every round waits
W_r ~ Exp(1 h) truncated at 6 h; modes abrupt / gradual / adapted. The target of an answer is the query evaluated on
the shot-weighted average of the states of its circuits' batches up to its version prefix (ueb.run_versioned).
"""
from __future__ import annotations

import contextlib
import ctypes
import gzip
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import m1_tune_a5 as T5  # noqa: E402
from shotstop import ueb as U  # noqa: E402
from shotstop import workload as WL  # noqa: E402

KNOTS = np.array([3.13, 6.17, 13.32, 15.00, 21.85])
ETA = np.array([0.0, 0.3, 1.0, -0.8, 0.1])
MODES = ("abrupt", "gradual", "adapted")
SYN_TAG = "SYN"
HELD = ["W04", "W06", "W09", "W12"]
FRESH = [f"W{i}" for i in range(21, 39)]
CAP_MULT = 1.0  # A6 policies' growth cap (A7); 1.0 = registered, used by the hw / syn runs


# ---------------------------------------------------------------- environments

def hw_states(L):
    """{cid: (5, A) array}: per-job empirical distributions of HW1 window-1 jobs P1..P5 on the POOL atoms."""
    shots = S.pool_shots(S.pool_jobs(1))
    out = {}
    for c, at in L.atoms.items():
        arrs = shots[c]
        assert len(arrs) == 5, (c, len(arrs))
        st = []
        for x in arrs:
            a = at.atom_of[x]
            assert (a >= 0).all(), f"{c}: job outcome outside the pool atoms"
            st.append(np.bincount(a, minlength=len(at.probs)) / len(x))
        out[c] = np.array(st)
    return out


def syn_states(L, w):
    out = {}
    for c, at in L.atoms.items():
        z = np.where(M.rng_for("E-DRIFT", w, SYN_TAG, "z/" + c, 0).random(len(at.probs)) < 0.5, -1.0, 1.0)
        st = at.probs[None, :] * np.exp(ETA[:, None] * z[None, :])
        out[c] = st / st.sum(1, keepdims=True)
    return out


def clock_state(states, t, mode):
    """State vector at clock time t (hours) for abrupt / gradual."""
    tk = np.concatenate([KNOTS - 24, KNOTS, KNOTS + 24])
    idx = np.concatenate([np.arange(5)] * 3)
    tt = t % 24.0
    i = int(np.searchsorted(tk, tt, side="right") - 1)
    if mode == "abrupt":
        return states[idx[i]]
    t0, t1 = tk[i], tk[i + 1]
    u = (tt - t0) / (t1 - t0)
    return (1 - u) * states[idx[i]] + u * states[idx[i + 1]]


class Env:
    """Patches engine._jobs_for (round marker) and engine.sample_batch (state at the round's clock time)."""

    def __init__(self, L, states, mode, t0, waits, stream_rng):
        self.L, self.states, self.mode, self.t, self.waits = L, states, mode, t0, waits
        self.stream_rng = stream_rng  # (stream key) -> Generator
        self.r = -1
        self.flag = True
        self.key = ""  # stream prefix (B-INDEP: the query id)
        self.hist = {}  # stream key -> list of (nb, p)
        self.cum = {}  # stream key -> cumulative counts
        self.rstate = {}  # (round, stream key) -> state
        self.gens = {}

    def _p(self, sk, cid):
        k = (self.r, sk)
        if k not in self.rstate:
            st = self.states[cid]
            if self.mode == "adapted" and sk in self.cum and self.cum[sk].sum() > 0:
                ph = self.cum[sk] / self.cum[sk].sum()
                self.rstate[k] = st[int(np.argmax(np.abs(st - ph[None, :]).max(1)))]
            else:
                self.rstate[k] = clock_state(st, self.t, "abrupt" if self.mode == "adapted" else self.mode)
        return self.rstate[k]

    def sample(self, rng, L_, cid, nb):
        if self.flag:
            self.r += 1
            assert self.r < len(self.waits), "more rounds than registered waits"
            self.t += self.waits[self.r]
            self.flag = False
        sk = self.key + cid
        p = self._p(sk, cid)
        if sk not in self.gens:
            self.gens[sk] = self.stream_rng(sk)
        #: prefix-consistent shot streams; shot i of a stream uses the stream's i-th uniform,
        # mapped through the inverse CDF of the state at its round (common random numbers across batch partitions)
        u = self.gens[sk].random(nb)
        cdf = np.cumsum(p / p.sum())
        idx = np.minimum(np.searchsorted(cdf, u, side="right"), len(p) - 1)
        cnt = np.bincount(idx, minlength=len(p)).astype(float)
        self.hist.setdefault(sk, []).append((nb, p))
        self.cum[sk] = self.cum.get(sk, 0) + cnt
        return cnt

    @contextlib.contextmanager
    def patched(self):
        jf, sb = E._jobs_for, E.sample_batch

        def jobs_for(*a, **k):
            self.flag = True
            return jf(*a, **k)

        E._jobs_for = jobs_for
        E.sample_batch = self.sample
        try:
            yield self
        finally:
            E._jobs_for, E.sample_batch = jf, sb

    def target_probs(self, sk, n):
        acc, tot = 0, None
        for nb, p in self.hist.get(sk, []):
            if acc >= n:
                break
            tot = nb * p if tot is None else tot + nb * p
            acc += nb
        assert acc == n, (sk, acc, n)
        return tot / n


# ---------------------------------------------------------------- correctness of a versioned answer

def correct(q, rec, L, env, prefix_key=""):
    t, p = q.qtype, q.params
    at = L.atoms
    if t in ("MEAN", "WSUM", "THR"):
        if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
            cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
        else:
            cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
        Lo = Hi = th = 0.0
        ok_all = True
        zero = [rec["prefix"][c] == 0 for c in cids]
        if all(zero):
            return None  # zero exposure everywhere: no target asserted
        for j, (c, sk, w) in enumerate(zip(cids, sks, ws)):
            n = rec["prefix"][c]
            lo_r, hi_r = at[c].mean_range[sk]
            R = hi_r - lo_r
            if n == 0:
                continue  #: skip only the zero-exposure component
            pr = env.target_probs(prefix_key + c, n)
            v = lo_r + R * float(pr @ at[c].mean_vals[sk])
            lo, hi = lo_r + R * rec["lo"][j], lo_r + R * rec["hi"][j]
            ok_all &= lo - 1e-12 <= v <= hi + 1e-12
            th += w * v
            if w >= 0:
                Lo, Hi = Lo + w * lo, Hi + w * hi
            else:
                Lo, Hi = Lo + w * hi, Hi + w * lo
        if any(zero):
            return bool(ok_all)  # positive-prefix components checked; no decision rests on a vacuous component
        if t == "THR" and rec["certified"]:
            tau, d = q.target["tau"], q.target["delta"]
            if Lo >= tau:
                return th >= tau
            if Hi < tau:
                return th < tau
            return abs(th - tau) <= d + 1e-12
        return bool(ok_all)
    c = q.circuits[0]
    n = rec["prefix"][c]
    if n == 0:
        return None
    pr = env.target_probs(prefix_key + c, n)
    if t == "MARG":
        S_ = tuple(p["subset"])
        cells = np.bincount(at[c].cell_of[S_], weights=pr, minlength=2 ** len(S_))
        return bool(np.all((np.array(rec["lo"]) - 1e-12 <= cells) & (cells <= np.array(rec["hi"]) + 1e-12)))
    # TOPK on the registered support
    m = at[c].topk_id >= 0
    po = np.bincount(at[c].topk_id[m], weights=pr[m], minlength=len(at[c].topk_true))
    if rec["certified"]:
        k, g = p["k"], q.target["gamma"]
        pk = np.sort(po)[::-1][k - 1]
        return bool(np.all(po[rec["topk_set"]] >= pk - g - 1e-12))
    return bool(np.all((np.array(rec["lo"]) - 1e-12 <= po) & (po <= np.array(rec["hi"]) + 1e-12)))


# ---------------------------------------------------------------- policies

def run_policy(pol, L, w, src, mode, i, states):
    rg = M.rng_for("E-DRIFT", w, src, f"clock/{mode}", i)
    t0 = float(rg.uniform(0, 24))
    waits = np.minimum(rg.exponential(1.0, 5000), 6.0)
    env = Env(L, states, mode, t0, waits, lambda sk: M.rng_for("E-DRIFT", w, src, f"{mode}/stream/{sk}", i))
    fam = U.family() if pol.endswith("A6") else contextlib.nullcontext()
    with fam, env.patched():
        if pol == "B-INDEP-A6":
            res, recs = run_indep(L, env)
        elif pol == "B-FIX":
            res, recs = run_bfix(L, env)
        elif pol == "B-SHARE-A6":  # REV-1 E-DRIFT-E: shared doubling with SHOTSTOP's sequences and single-group packing
            kw = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
            res, recs = U.run_versioned(L, lambda: A5.run_a5(L, None, **kw, rule="log", term=None, pack_mode="single"))
        else:
            kw = dict(M.SHOTSTOP)
            if pol.endswith("A6"):
                kw["cap_mult"] = CAP_MULT
            fn = (lambda: A5.run_a5(L, None, **kw, rule="log", term="frozen")) if pol == "SHOTSTOP" else \
                (lambda: A5.run_a5(L, None, **kw, rule="log", term=None))
            res, recs = U.run_versioned(L, fn)
    qs = {q.qid: q for q in L.W.queries}
    bad, skipped = [], 0
    for qid, rec in recs.items():
        ok = correct(qs[qid], rec, L, env, prefix_key=(qid if pol == "B-INDEP-A6" else ""))
        if ok is None:
            skipped += 1
        elif not ok:
            bad.append(qid)
    return {"miss": bool(bad), "bad": bad, "time": res["time"], "rounds": res["rounds"], "skipped": skipped,
            "clock_h": env.t - t0, "certified_frac": float(np.mean([bool(r["certified"]) for r in recs.values()])),
            "versions": compact(recs)}


def run_bfix(L, env):
    """B-FIX under drift (REV-1 E-DRIFT-E): its fixed Hoeffding / DKW plan (engine.bfix_shots) drawn in ONE round from
    the environment; every answer is the fixed-sample estimate with the Hoeffding half-width at the drawn size and the
    statistic's alpha share (a conditional-Hoeffding interval for the exposure mean). Modelled usage: engine.bfix_time."""
    req = E.bfix_shots(L)
    lv = WL.alpha_shares(L.W, True)
    env.flag = True
    ph = {}
    for c, n in req.items():
        cnt = env.sample(None, L, c, int(n))
        ph[c] = cnt / cnt.sum()
    recs = {}
    for q in L.W.queries:
        t, p = q.qtype, q.params
        prefix = {c: int(req.get(c, 0)) for c in q.circuits}
        if t in ("MEAN", "WSUM", "THR"):
            if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
                cids, sks = [q.circuits[0]], [p["score_key"]]
            else:
                cids, sks = q.circuits, p["score_keys"]
            lo, hi = [], []
            for c, sk in zip(cids, sks):
                est = float(ph[c] @ L.atoms[c].mean_vals[sk])
                h = math.sqrt(math.log(2 / lv[("mean", c, sk)]) / (2 * req[c]))
                lo.append(est - h)
                hi.append(est + h)
            recs[q.qid] = {"type": t, "certified": True, "prefix": prefix, "lo": lo, "hi": hi}
        elif t == "MARG":
            c, S_ = q.circuits[0], tuple(p["subset"])
            cells = np.bincount(L.atoms[c].cell_of[S_], weights=ph[c], minlength=2 ** len(S_))
            h = [math.sqrt(math.log(2 / lv[("cell", c, S_, y)]) / (2 * req[c])) for y in range(2 ** len(S_))]
            recs[q.qid] = {"type": t, "certified": True, "prefix": prefix,
                           "lo": [float(x - e) for x, e in zip(cells, h)], "hi": [float(x + e) for x, e in zip(cells, h)]}
        else:
            c = q.circuits[0]
            at = L.atoms[c]
            m = at.topk_id >= 0
            po = np.bincount(at.topk_id[m], weights=ph[c][m], minlength=len(at.topk_true))
            sel = [int(i) for i in np.lexsort((np.arange(len(po)), -po))[:p["k"]]]
            recs[q.qid] = {"type": t, "certified": True, "prefix": prefix, "topk_set": sel, "lo": [], "hi": []}
    return {"time": E.bfix_time(L, M.SCEN), "rounds": 1, "reports": {}}, recs


def compact(recs):
    """Versioned answers kept with the run's output (A6 Addendum 2;: per query the
    certification flag, the per-circuit prefix counts, the component intervals (MEAN / WSUM / THR / MARG) or the
    returned set (TOPK; per-outcome intervals only when uncertified), rounded to 1e-9."""
    out = {}
    for qid, r in recs.items():
        d = {"c": r["certified"], "n": r["prefix"]}
        if r["type"] == "TOPK":
            d["set"] = r.get("topk_set", [])
            if not r["certified"]:
                d["lo"], d["hi"] = [round(x, 9) for x in r["lo"]], [round(x, 9) for x in r["hi"]]
        else:
            d["lo"], d["hi"] = [round(x, 9) for x in r["lo"]], [round(x, 9) for x in r["hi"]]
        out[qid] = d
    return out


def run_indep(L, env):
    """B-INDEP (no terminal stage, A6 family): engine.run_indep's order and per-query loop, each query with its own
    shot streams (stream key prefixed by the query id) and its own state; the clock continues across queries."""
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": CAP_MULT}
    tot_t, tot_r, reps, recs = 0.0, 0, {}, {}
    for q in L.W.queries:
        env.key = q.qid
        r_, v_ = U.run_versioned(L, lambda: A5.run_a5(L, None, **{**kw, "shared": False, "qsubset": [q]}))
        tot_t += r_["time"]
        tot_r += r_["rounds"]
        reps.update(r_["reports"])
        recs.update(v_)
    env.key = ""
    return {"time": tot_t, "rounds": tot_r, "reports": reps}, recs


# ---------------------------------------------------------------- driver

def cp_lower(k, n, conf=0.99):
    if k == 0:
        return 0.0
    from scipy.stats import beta
    return float(beta.ppf(1 - conf, k, n - k + 1))


def main(src, reps):
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    sel = json.loads((ROOT / "derisk" / "results" / "M1_A6_dev.json").read_text())["chosen"]
    U.MODE = "grid" if sel == "G" else "mix"
    U.LO_MULT = {"G": 2.0, "M1": 1.0, "M2": 2.0, "M4": 4.0}[sel]
    global CAP_MULT, SYN_TAG
    if src in ("hwF", "synF", "hwE", "synE"):  # E-DRIFT-F / -E: frozen cap; environments and streams of hw / syn
        c = json.loads((ROOT / "derisk" / "results" / "M1_A7_dev.json").read_text())["chosen"]
        CAP_MULT = math.inf if c == "inf" else float(c)
    if src == "hw":
        wids, pols = HELD, ["A-NOTERM-A6", "B-INDEP-A6", "SHOTSTOP", "A-NOTERM-R1"]
    elif src == "hwF":
        wids, pols = HELD, ["A-NOTERM-A6", "B-INDEP-A6"]
    elif src == "synF":
        wids, pols = T5.DEV, ["A-NOTERM-A6"]
    elif src == "hwE":  # REV-1 E-DRIFT-E: efficiency under drift, paired with hwF's SHOTSTOP rows
        wids, pols = HELD, ["B-SHARE-A6", "B-FIX"]
    elif src == "synE":
        wids, pols = T5.DEV, ["B-SHARE-A6", "B-FIX"]
    elif src == "synf":
        c = json.loads((ROOT / "derisk" / "results" / "M1_A7_dev.json").read_text())["chosen"]
        CAP_MULT = math.inf if c == "inf" else float(c)
        SYN_TAG = "SYN-F"
        wids, pols = FRESH, ["A-NOTERM-A6", "B-INDEP-A6"]
    else:
        wids, pols = T5.DEV, ["A-NOTERM-A6", "A-NOTERM-R1"]
    stem = {"hwF": "hw_frozen", "synF": "syn_frozen", "hwE": "hw_eff", "synE": "syn_eff"}.get(src, src)  # case-insensitive file systems: synF != synf
    out_p = ROOT / "results" / f"E_DRIFT_{stem}.json"
    vers_p = ROOT / "results" / f"E_DRIFT_{stem}_versions.jsonl.gz"
    assert not vers_p.exists(), f"{vers_p} exists; refusing to append to an earlier run"
    lab = {"hw": "HW surrogate, DIAGNOSTIC", "syn": "synthetic drift, development set",
           "synf": "synthetic drift, sealed cohort W21-W38 (CONF-A6 CA-e)",
           "hwF": "HW surrogate, frozen controller (E-DRIFT-F)",
           "synF": "synthetic drift, development set, frozen controller (E-DRIFT-F)",
           "hwE": "HW surrogate, efficiency of B-SHARE-A6 and B-FIX (REV-1 E-DRIFT-E)",
           "synE": "synthetic drift, development set, efficiency of B-SHARE-A6 and B-FIX (REV-1 E-DRIFT-E)"}[src]
    env_src = {"hwF": "hw", "synF": "syn", "hwE": "hw", "synE": "syn"}.get(src, SYN_TAG if src == "synf" else src)
    out = {"label": f"E-DRIFT ({lab}); "
                    "simulation, exact targets, dev usage model", "boundary": sel, "reps": reps, "cells": {}}
    t_start = time.time()
    for w in wids:
        L = E.load(w, cand_dir="derived/m1src/POOL_reg") if src in ("hw", "hwF", "hwE") else T5.load(w)
        states = hw_states(L) if src in ("hw", "hwF", "hwE") else syn_states(L, w)
        for mode in MODES:
            for pol in pols:
                rows = [run_policy(pol, L, w, env_src, mode, i, states) for i in range(reps)]
                with gzip.open(vers_p, "at", encoding="utf-8") as fh:
                    for i, r in enumerate(rows):
                        fh.write(json.dumps({"cell": f"{w}|{mode}|{pol}", "rep": i, "v": r.pop("versions")}) + "\n")
                k = sum(r["miss"] for r in rows)
                cell = {"misses": k, "n": reps, "miss_rate": k / reps, "cp99_lower": cp_lower(k, reps),
                        "pass": cp_lower(k, reps) <= 0.05 if pol.endswith("A6") else None,
                        "median_time": float(np.median([r["time"] for r in rows])),
                        "median_rounds": float(np.median([r["rounds"] for r in rows])),
                        "median_clock_h": float(np.median([r["clock_h"] for r in rows])),
                        "median_certified_frac": float(np.median([r["certified_frac"] for r in rows])),
                        "zero_exposure_answers": int(sum(r["skipped"] for r in rows)),
                        "bad_queries": sorted({b for r in rows for b in r["bad"]})}
                out["cells"][f"{w}|{mode}|{pol}"] = cell
                print(w, mode, pol, f"miss {k}/{reps}", "time %.0f rounds %.0f clock %.1f h" % (
                    cell["median_time"], cell["median_rounds"], cell["median_clock_h"]),
                      cell["bad_queries"][:4], "(%.0f s)" % (time.time() - t_start), flush=True)
                out_p.write_text(json.dumps(out, indent=1))
    a6 = [c for k, c in out["cells"].items() if k.endswith("A6")]
    out["H-d_pass"] = all(c["pass"] for c in a6)
    out_p.write_text(json.dumps(out, indent=1))
    print("H-d (all A6 cells pass):", out["H-d_pass"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else (300 if sys.argv[1] in ("hw", "hwF", "hwE") else 100))
