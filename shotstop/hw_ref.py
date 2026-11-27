"""Registration HW-REF (prereg/M1.md): matched hardware reference on recorded shots. REPLAY of the HW1 window-1 pool
(held-out W04 W06 W09 W12; diagnostic, already seen); no QPU use.

    python shotstop/hw_ref.py   ->  results/HW_REF.json  (+ results/HW_REF_versions.jsonl.gz)

Each (job, circuit) splits its 10,000 recorded shots into a consumed half and a reference half (split s = 0..19). A
policy consumes the consumed halves in time order (P1 first, recorded order inside a job). Under the stated
within-job i.i.d. model, an answer's target is sum_j (n_j / n) theta_j; the reference region combines per-job
Maurer-Pontil intervals from the reference halves (beta_ref = 0.05, split over all (job, item) pairs of the
workload). Answers are classified certified success / certified miss / unresolved.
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
from shotstop import drift_eval as DE  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import ueb as U  # noqa: E402
from shotstop import workload as WL  # noqa: E402

WIDS = ["W04", "W06", "W09", "W12"]
SPLITS = 20
JOBS = 5
BETA_REF = 0.05
POLS = ["SHOTSTOP-A6", "SHOTSTOP", "A-NOTERM-R1"]


class Exhausted(Exception):
    pass


def mp_half(mean, var_u, n, d):
    """Two-sided Maurer-Pontil half-width at level d for n samples in [0, 1] (unbiased sample variance var_u)."""
    lg = math.log(4.0 / d)
    return np.sqrt(2.0 * var_u * lg / n) + 7.0 * lg / (3.0 * (n - 1))


def items(L, W):
    """Atomic reference items per circuit: ('mean', sk) / ('cell', S, y) / ('topk', idx)."""
    out = {}
    for q in W.queries:
        for f in WL.component_functionals(q):
            c = f[1]
            if f[0] == "mean":
                out.setdefault(c, set()).add(("mean", f[2]))
            elif f[0] == "cell":
                out.setdefault(c, set()).add(("cell", f[2], f[3]))
            else:
                out.setdefault(c, set()).update(("topk", i) for i in range(len(L.atoms[c].topk_true)))
    return {c: sorted(v, key=str) for c, v in out.items()}


def item_vals(at, it):
    if it[0] == "mean":
        return at.mean_vals[it[1]]
    if it[0] == "cell":
        return (at.cell_of[it[1]] == it[2]).astype(float)
    return (at.topk_id == it[1]).astype(float)


def build(L, shots, w, s):
    """Consumed streams (atom ids, job labels) and per-job reference intervals for every item."""
    its = items(L, L.W)
    n_items = sum(len(v) for v in its.values()) * JOBS
    d = BETA_REF / n_items
    streams, jobs_of, ref = {}, {}, {}
    for c, arrs in shots.items():
        if c not in L.atoms:
            continue
        at = L.atoms[c]
        ids, lab = [], []
        ref[c] = {}
        for j, x in enumerate(arrs):
            a = at.atom_of[x]
            rg = M.rng_for("HW-REF", w, "split", f"{c}/P{j + 1}", s)
            mask = np.zeros(len(x), dtype=bool)
            mask[rg.permutation(len(x))[: len(x) // 2]] = True
            ids.append(a[mask])  # recorded order inside the job
            lab.append(np.full(mask.sum(), j))
            ra = a[~mask]
            cnt = np.bincount(ra, minlength=len(at.probs)).astype(float)
            nr = cnt.sum()
            for it in its.get(c, []):
                v = item_vals(at, it)
                m = float(cnt @ v) / nr
                var_u = max(float(cnt @ (v * v)) / nr - m * m, 0.0) * nr / (nr - 1)
                h = float(mp_half(m, var_u, nr, d))
                ref[c][(j, it)] = (max(m - h, 0.0), min(m + h, 1.0))
        streams[c] = np.concatenate(ids)
        jobs_of[c] = np.concatenate(lab)
    return streams, jobs_of, ref, its


@contextlib.contextmanager
def replay(L, streams):
    pos = {c: 0 for c in streams}
    sb = E.sample_batch

    def draw(rng, L_, cid, nb):
        p = pos[cid]
        if p + nb > len(streams[cid]):
            raise Exhausted(cid)
        pos[cid] = p + nb
        return np.bincount(streams[cid][p:p + nb], minlength=len(L.atoms[cid].probs)).astype(float)

    E.sample_batch = draw
    try:
        yield pos
    finally:
        E.sample_batch = sb


def ref_region(c, it, n, jobs_of, ref):
    w = np.bincount(jobs_of[c][:n], minlength=JOBS) / n
    lo = sum(w[j] * ref[c][(j, it)][0] for j in range(JOBS))
    hi = sum(w[j] * ref[c][(j, it)][1] for j in range(JOBS))
    return lo, hi


def classify(q, rec, L, jobs_of, ref):
    """'success' / 'miss' / 'unresolved' / None (zero exposure)."""
    t, p = q.qtype, q.params
    at = L.atoms
    if t in ("MEAN", "WSUM", "THR"):
        if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
            cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
        else:
            cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
        if any(rec["prefix"][c] == 0 for c in cids):
            return None
        CL = CH = RL = RH = 0.0
        for j, (c, sk, w) in enumerate(zip(cids, sks, ws)):
            lo_r, hi_r = at[c].mean_range[sk]
            R = hi_r - lo_r
            cl, ch = lo_r + R * rec["lo"][j], lo_r + R * rec["hi"][j]
            rl, rh = ref_region(c, ("mean", sk), rec["prefix"][c], jobs_of, ref)
            rl, rh = lo_r + R * rl, lo_r + R * rh
            if w >= 0:
                CL, CH, RL, RH = CL + w * cl, CH + w * ch, RL + w * rl, RH + w * rh
            else:
                CL, CH, RL, RH = CL + w * ch, CH + w * cl, RL + w * rh, RH + w * rl
        if t == "THR" and rec["certified"]:
            tau, d = q.target["tau"], q.target["delta"]
            if CL >= tau:
                ok_lo, ok_hi = RL >= tau, RH >= tau
            elif CH < tau:
                ok_lo, ok_hi = RH < tau, RL < tau
            else:
                ok_lo = RL >= tau - d and RH <= tau + d
                ok_hi = RH >= tau - d and RL <= tau + d
            return "success" if ok_lo else ("miss" if not ok_hi else "unresolved")
        if CL <= RL and RH <= CH:
            return "success"
        if RH < CL or RL > CH:
            return "miss"
        return "unresolved"
    c = q.circuits[0]
    n = rec["prefix"][c]
    if n == 0:
        return None
    if t == "MARG":
        S_ = tuple(p["subset"])
        res = []
        for y in range(2 ** len(S_)):
            rl, rh = ref_region(c, ("cell", S_, y), n, jobs_of, ref)
            cl, ch = rec["lo"][y], rec["hi"][y]
            res.append("success" if cl <= rl and rh <= ch else ("miss" if rh < cl or rl > ch else "unresolved"))
        return "miss" if "miss" in res else ("unresolved" if "unresolved" in res else "success")
    K = len(at[c].topk_true)
    RL = np.array([ref_region(c, ("topk", i), n, jobs_of, ref)[0] for i in range(K)])
    RH = np.array([ref_region(c, ("topk", i), n, jobs_of, ref)[1] for i in range(K)])
    if rec["certified"]:
        k, g = p["k"], q.target["gamma"]
        st = rec["topk_set"]
        if RL[st].min() >= np.sort(RH)[::-1][k - 1] - g:
            return "success"
        if (RH[st] < np.sort(RL)[::-1][k - 1] - g).any():
            return "miss"
        return "unresolved"
    cl, ch = np.array(rec["lo"]), np.array(rec["hi"])
    if ((RH < cl) | (RL > ch)).any():
        return "miss"
    return "success" if ((cl <= RL) & (RH <= ch)).all() else "unresolved"


def run_one(pol, L, streams, cap):
    fam = U.family() if pol == "SHOTSTOP-A6" else contextlib.nullcontext()
    kw = dict(M.SHOTSTOP)
    with fam, replay(L, streams), U.versioned() as V:
        exhausted = False
        try:
            if pol == "SHOTSTOP-A6":
                r = A5.run_a5(L, None, **kw, rule="log", term=None, cap_mult=cap)
            elif pol == "SHOTSTOP":
                r = A5.run_a5(L, None, **kw, rule="log", term="frozen")
            else:
                r = A5.run_a5(L, None, **kw, rule="log", term=None)
            reps = r["reports"]
        except Exhausted:
            # the stream ran out: certified queries keep their certifying records; an open query's last evaluation
            # (at the start of the failed round, on the state then) is its uncertified report
            exhausted = True
            reps = {q.qid: (bool(V[q.qid]["certified"]) if q.qid in V else False, None) for q in L.W.queries}
        recs = U.finalize(L, reps)
    return recs, exhausted


def main():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0
    c7 = json.loads((ROOT / "derisk" / "results" / "M1_A7_dev.json").read_text())["chosen"]
    cap = math.inf if c7 == "inf" else float(c7)
    shots = S.pool_shots(S.pool_jobs(1))
    vers_p = ROOT / "results" / "HW_REF_versions.jsonl.gz"
    assert not vers_p.exists(), "refusing to append to an earlier HW-REF run"
    out = {"label": "HW-REF: replay of recorded HW1 window-1 shots (diagnostic), within-job i.i.d. model, "
                    "beta_ref 0.05", "cap_mult": c7, "splits": SPLITS, "cells": {}}
    t0 = time.time()
    for w in WIDS:
        L = E.load(w, cand_dir="derived/m1src/POOL_reg")
        qs = {q.qid: q for q in L.W.queries}
        for pol in POLS:
            runs = []
            for s in range(SPLITS):
                streams, jobs_of, ref, _ = build(L, shots, w, s)
                recs, exh = run_one(pol, L, streams, cap)
                cls = {qid: classify(qs[qid], rec, L, jobs_of, ref) for qid, rec in recs.items()}
                runs.append({"split": s, "exhausted": exh, "classes": cls})
                with gzip.open(vers_p, "at", encoding="utf-8") as fh:
                    fh.write(json.dumps({"cell": f"{w}|{pol}", "split": s, "v": DE.compact(recs)}) + "\n")
            n_ans = sum(1 for r in runs for v in r["classes"].values() if v is not None)
            cnt = {k: sum(1 for r in runs for v in r["classes"].values() if v == k)
                   for k in ("success", "miss", "unresolved")}
            any_miss = sum(any(v == "miss" for v in r["classes"].values()) for r in runs)
            cell = {"answers": n_ans, **cnt, "runs_with_miss": any_miss, "runs": SPLITS,
                    "frac_runs_with_miss": any_miss / SPLITS, "exhausted_runs": sum(r["exhausted"] for r in runs),
                    "miss_queries": sorted({q for r in runs for q, v in r["classes"].items() if v == "miss"}),
                    "H-e_pass": (any_miss / SPLITS <= 0.10) if pol == "SHOTSTOP-A6" else None}
            out["cells"][f"{w}|{pol}"] = cell
            print(w, pol, cnt, "runs with a certified miss %d/%d" % (any_miss, SPLITS), "exhausted",
                  cell["exhausted_runs"], cell["miss_queries"][:4], "(%.0f s)" % (time.time() - t0), flush=True)
            (ROOT / "results" / "HW_REF.json").write_text(json.dumps(out, indent=1))
    out["H-e_pass"] = all(c["H-e_pass"] for k, c in out["cells"].items() if k.endswith("SHOTSTOP-A6"))
    (ROOT / "results" / "HW_REF.json").write_text(json.dumps(out, indent=1))
    print("H-e:", out["H-e_pass"], flush=True)


if __name__ == "__main__":
    main()
