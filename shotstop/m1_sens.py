"""Registration SENS (prereg/M1.md): descriptive sensitivity of QPU time, rounds and coverage to the query tolerance,
the error level alpha and the degree of shot sharing, on the opened cohort W21-W38. SIMULATION (SIM truth, dev usage
model). Venue prompt #1, lens 3 (sensitivity incl. where the gain shrinks). No hypothesis; expectations and
falsifiers are registered before the run.

    python shotstop/m1_sens.py run       ->  results/SENS.json (resumable per cell x workload; fingerprint checked)
    python shotstop/m1_sens.py summary   ->  results/SENS_summary.json

Cells (one factor at a time around the registered setting s = 1, alpha = 0.05, f = 1):
  tolerance scale s in {0.5, 1, 2}  (eps, gamma, delta multiplied by s; thresholds tau unchanged, as m1_sources.scale_targets)
  alpha in {0.01, 0.05, 0.10}
  query fraction f in {0.25, 0.5, 1}  (a fixed random subset of round(f * n) queries, at least 2; circuits no kept
                                       query reads are dropped)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import pathlib
import sys
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import ueb as U  # noqa: E402

WIDS = [f"W{i}" for i in range(21, 39)]
FAM = {"tfim": WIDS[0:3], "heis": WIDS[3:6], "qaoa": WIDS[6:9], "qpe": WIDS[9:12], "ghzbv": WIDS[12:15],
       "hsim": WIDS[15:18]}
REPS = 20
CAP = 4.0
CELLS = {  # name -> (tolerance scale s, alpha, query fraction f)
    "base": (1.0, 0.05, 1.0),
    "s0.5": (0.5, 0.05, 1.0), "s2": (2.0, 0.05, 1.0),
    "a0.01": (1.0, 0.01, 1.0), "a0.10": (1.0, 0.10, 1.0),
    "f0.25": (1.0, 0.05, 0.25), "f0.5": (1.0, 0.05, 0.5),
}
POL = ["SHOTSTOP-A6", "B-SHARE-A6", "B-INDEP-A6", "B-2STAGE-A5", "B-FIX"]
OUT = ROOT / "results" / "SENS.json"
SUM = ROOT / "results" / "SENS_summary.json"
SRC = ROOT / "derived" / "sens"


def setup():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0


def fingerprint():
    h = hashlib.sha256()
    for f in sorted((ROOT / "shotstop").glob("*.py")):
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    tman = ROOT / "derived" / "transpiled" / "MANIFEST.json"
    if tman.exists():
        h.update(tman.read_bytes())
    h.update(json.dumps({"reps": REPS, "cap": CAP, "cells": CELLS, "mode": U.MODE, "lo": U.LO_MULT}).encode())
    return h.hexdigest()


def cell_doc(cell, w):
    """The registered SIM workload, transformed for the cell (input-level only; the method is unchanged)."""
    s, a, f = CELLS[cell]
    base = yaml.safe_load((ROOT / S.write_source("SIM", w, S.sim_dist) / f"{w}.yaml").read_text())
    doc = S.scale_targets(base, s)
    doc["alpha"] = float(a)
    if f < 1.0:
        n = len(doc["queries"])
        k = max(2, int(round(f * n)))
        rng = np.random.default_rng([20261126, int(w[1:]), int(round(100 * f))])
        keep = sorted(rng.choice(n, size=k, replace=False).tolist())
        doc["queries"] = [doc["queries"][i] for i in keep]
        used = {c for q in doc["queries"] for c in q["circuits"]}
        doc["circuits"] = {c: v for c, v in doc["circuits"].items() if c in used}
    return doc


def load(cell, w):
    d = SRC / cell
    d.mkdir(parents=True, exist_ok=True)
    doc = cell_doc(cell, w)
    (d / f"{w}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    L = E.load(w, cand_dir=str(d.relative_to(ROOT)))
    # CODE-SENS R1 finding 1: the input hash covers the transformed document AND the distributions it references
    h = hashlib.sha256(yaml.safe_dump(doc, sort_keys=True).encode())
    for cid in sorted(doc["circuits"]):
        h.update(cid.encode() + (ROOT / doc["circuits"][cid]["sim_file"]).read_bytes())
    return L, h.hexdigest()


def streams(L, cell, w, r):
    return A5.streams(L, lambda c: M.rng_for("SENS-" + cell, w, "SIM", f"stream/{c}", r))


def run_shared(name, L, cell, w, r):
    share = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
    with streams(L, cell, w, r), U.family():
        if name == "SHOTSTOP-A6":
            fn = lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=CAP)  # noqa: E731
        else:
            fn = lambda: A5.run_a5(L, None, **share, rule="log", term=None, pack_mode="single")  # noqa: E731
        res, _ = U.run_versioned(L, fn)
        return res


def run_indep(L, cell, w, r):
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": CAP}
    per_q = []
    orig = A5.run_a5

    def rec(*a, **k):
        out = orig(*a, **k)
        per_q.append(out["rounds"])
        return out
    A5.run_a5 = rec
    try:
        with U.family():
            res, _ = U.run_versioned(L, lambda: A5.run_indep_a5(
                L, None, kw, seed_fn=lambda qid, c: M.rng_for("SENS-" + cell, w, "SIM", f"indep/{qid}/{c}", r)))
    finally:
        A5.run_a5 = orig
    res["rounds_concurrent"] = max(per_q) if per_q else 0
    return res


def joint(res):
    return all(c for _, c in res["reports"].values())


def complete(res):
    return all(c for c, _ in res["reports"].values())


def run():
    setup()
    fp = fingerprint()
    out = json.loads(OUT.read_text()) if OUT.exists() else {
        "label": "SENS: W21-W38, SIM truth, dev usage model, simulation (descriptive)", "fingerprint": fp, "cells": {}}
    if out["fingerprint"] != fp:
        sys.exit("fingerprint differs from the partial run; refusing to resume")
    t0 = time.time()
    for cell in CELLS:
        C = out["cells"].setdefault(cell, {})
        for w in WIDS:
            L, ih = load(cell, w)
            if w in C:
                if C[w]["input_sha256"] != ih:
                    sys.exit(f"input changed since {cell}/{w} was run; refusing to resume")
                continue
            row = {"input_sha256": ih, "n_queries": len(L.W.queries), "n_circuits": len(L.W.circuits)}
            for name in ("SHOTSTOP-A6", "B-SHARE-A6"):
                ts, rs, cv, done = [], [], [], []
                for r in range(REPS):
                    res = run_shared(name, L, cell, w, r)
                    ts.append(float(res["time"]))
                    rs.append(int(res["rounds"]))
                    cv.append(joint(res))
                    done.append(complete(res))
                row[name] = {"times": ts, "rounds": rs, "joint": cv, "completed": done}
            ts, rs, rc, cv, done = [], [], [], [], []
            for r in range(REPS):
                res = run_indep(L, cell, w, r)
                ts.append(float(res["time"]))
                rs.append(int(res["rounds"]))
                rc.append(int(res["rounds_concurrent"]))
                cv.append(joint(res))
                done.append(complete(res))
            row["B-INDEP-A6"] = {"times": ts, "rounds": rs, "rounds_concurrent": rc, "joint": cv, "completed": done}
            b2 = []
            for r in range(REPS):
                with streams(L, cell, w, r):
                    p1, p2 = A5.b2stage_split(L, None, pilot=M.B2_PILOT, nu2=0.25)
                b2.append(E.plan_time(p1, L, M.SCEN) + E.plan_time(p2, L, M.SCEN))
            row["B-2STAGE-A5"] = {"times": b2}
            row["B-FIX"] = {"times": [float(M.POLICIES["B-FIX"](L, None)["time"])] * REPS}
            C[w] = row
            print(cell, w, "unfinished", {n: REPS - sum(row[n]["completed"]) for n in
                                          ("SHOTSTOP-A6", "B-SHARE-A6", "B-INDEP-A6")
                                          if REPS - sum(row[n]["completed"])},
                  "(%.0f s)" % (time.time() - t0), flush=True)
            OUT.write_text(json.dumps(out, indent=1))
    out["complete"] = True
    OUT.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- descriptive statistics

def med(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return float(s[n // 2])
    a, b = s[n // 2 - 1], s[n // 2]
    return math.inf if math.isinf(a) or math.isinf(b) else 0.5 * (a + b)


def ratio_med(row, name):
    """Median over replications of the paired time ratio P / SHOTSTOP; unfinished SHOTSTOP -> 0, unfinished baseline
    -> +inf, both -> 1 (as CONF-R)."""
    ss, b = row["SHOTSTOP-A6"], row[name]
    bdone = b.get("completed", [True] * REPS)
    out = []
    for r in range(REPS):
        s_ok, b_ok = ss["completed"][r], bdone[r]
        if s_ok and b_ok:
            out.append(b["times"][r] / ss["times"][r])
        else:
            out.append(math.inf if s_ok else (0.0 if b_ok else 1.0))
    return med(out)


def boot(vals, rng, B=20000):
    """95 % workload-bootstrap interval of the median; +inf values allowed (order statistics, no interpolation;
    CODE-SENS R1 should-fix). None if any value is undefined (NaN)."""
    v = np.asarray(vals, float)
    if np.any(np.isnan(v)):
        return None
    m = np.array([med(row) for row in v[rng.integers(0, len(v), size=(B, len(v)))]])
    return [float(np.quantile(m, 0.025, method="inverted_cdf")), float(np.quantile(m, 0.975, method="inverted_cdf"))]


def rounds_ratio(a, b):
    """B-SHARE / SHOTSTOP median-rounds ratio; both infinite -> undefined (NaN) (CODE-SENS R1 finding 3)."""
    if math.isinf(a) and math.isinf(b):
        return math.nan
    return math.inf if math.isinf(a) else a / b


def summary():
    setup()
    d = json.loads(OUT.read_text())
    if not d.get("complete") or d["fingerprint"] != fingerprint():
        sys.exit("run incomplete or fingerprint mismatch")
    rng = np.random.default_rng(20261127)
    res = {"label": "SENS descriptive statistics (simulation)", "cells": {}}
    for cell, C in d["cells"].items():
        for w in WIDS:
            if C[w]["input_sha256"] != load(cell, w)[1]:
                sys.exit(f"input changed: {cell}/{w}")
        st = {"setting": dict(zip(("s", "alpha", "f"), CELLS[cell]))}
        for name in ("B-SHARE-A6", "B-INDEP-A6", "B-2STAGE-A5", "B-FIX"):
            pr = [ratio_med(C[w], name) for w in WIDS]
            st[name] = {"time_ratio_median18": med(pr), "ci95": boot(pr, rng),
                        "min": float(min(pr)), "max": float(max(pr)),
                        "family_median": {f: med([ratio_med(C[w], name) for w in ws]) for f, ws in FAM.items()}}
        rr = lambda w, n, k="rounds": [x if ok else math.inf for x, ok in  # noqa: E731
                                       zip(C[w][n][k], C[w][n]["completed"])]
        st["rounds_median18"] = {n: med([med(rr(w, n)) for w in WIDS]) for n in ("SHOTSTOP-A6", "B-SHARE-A6")}
        st["rounds_median18"]["B-INDEP-A6 (concurrent)"] = med([med(rr(w, "B-INDEP-A6", "rounds_concurrent"))
                                                                 for w in WIDS])
        rat = [rounds_ratio(med(rr(w, "B-SHARE-A6")), med(rr(w, "SHOTSTOP-A6"))) for w in WIDS]
        st["share_over_ss_rounds_median18"] = ("unresolved" if any(math.isnan(x) for x in rat) else med(rat))
        st["min_joint_coverage"] = {n: float(min(np.mean(C[w][n]["joint"]) for w in WIDS))
                                    for n in ("SHOTSTOP-A6", "B-SHARE-A6", "B-INDEP-A6")}
        st["unfinished_runs"] = {n: int(sum(REPS - sum(C[w][n]["completed"]) for w in WIDS))
                                 for n in ("SHOTSTOP-A6", "B-SHARE-A6", "B-INDEP-A6")}
        st["queries_median"] = med([C[w]["n_queries"] for w in WIDS])
        st["ss_time_median18_s"] = med([med([t if ok else math.inf for t, ok in  # finding 2: censored at +inf
                                             zip(C[w]["SHOTSTOP-A6"]["times"], C[w]["SHOTSTOP-A6"]["completed"])])
                                        for w in WIDS])
        res["cells"][cell] = st
    SUM.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
