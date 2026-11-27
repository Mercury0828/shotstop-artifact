"""Amendment A6 development step 1 (prereg/M1.md Amendment A6; development set D only; SIM truth; dev usage model).

    python shotstop/m1_tune_a6.py   ->  derisk/results/M1_A6_dev.json

A-NOTERM (full alpha, no terminal stage) under each registered boundary candidate (G, M1, M2, M4), 50 replications
on the A5 step-1 shot streams; criterion as A5 step 1; then B-INDEP (no terminal stage) under the selected candidate
and under the registered R1 family on common per-query streams (20 replications). Labelled simulation.
"""
from __future__ import annotations

import contextlib
import ctypes
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_tune_a5 as T5  # noqa: E402
from shotstop import ueb as U  # noqa: E402

CANDS = ["G", "M1", "M2", "M4"]
OUT = ROOT / "derisk" / "results"


@contextlib.contextmanager
def cand(name):
    old = (U.MODE, U.LO_MULT)
    U.MODE = "grid" if name == "G" else "mix"
    U.LO_MULT = {"G": 2.0, "M1": 1.0, "M2": 2.0, "M4": 4.0}[name]
    try:
        with U.family():
            yield
    finally:
        U.MODE, U.LO_MULT = old


def main(reps=50, reps_indep=20):
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    ref = json.loads((OUT / "M1_A5_lam.json").read_text())["per_wid"]
    out = {"label": "Amendment A6 step 1: development set D, SIM truth, dev usage model, simulation", "reps": reps,
           "candidates": CANDS, "per_wid": {}}
    t0 = time.time()
    for w in T5.DEV:
        L = T5.load(w)
        row = {"B-FIX": ref[w]["B-FIX"]}
        for k in ("A-NOTERM-log", "A-NOTERM-pred", "SHOTSTOP-A3"):
            row[k] = {"median": float(np.median(ref[w][k]["times"]))}
        for c in CANDS:
            ts, cv, sh = [], 0, []
            with cand(c):
                for i in range(reps):
                    r = T5.run_on(L, w, i, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None))
                    ts.append(r["time"])
                    sh.append(r["shots"])
                    cv += T5.joint(r)
            row[f"A-NOTERM-{c}"] = {"times": ts, "shots": sh, "coverage": cv / reps, "median": float(np.median(ts))}
        out["per_wid"][w] = row
        print(w, "B-FIX %.0f" % row["B-FIX"], "R1 %.0f R5 %.0f A3 %.0f" % (
            row["A-NOTERM-log"]["median"], row["A-NOTERM-pred"]["median"], row["SHOTSTOP-A3"]["median"]),
              " ".join(f"{c} {row[f'A-NOTERM-{c}']['median']:.0f} (cov {row[f'A-NOTERM-{c}']['coverage']:.2f})"
                       for c in CANDS), "(%.0f s)" % (time.time() - t0), flush=True)
    crit = {}
    for c in CANDS:
        k = f"A-NOTERM-{c}"
        crit[c] = {"criterion": T5.fam_mean({w: math.log(out["per_wid"][w]["B-FIX"] / out["per_wid"][w][k]["median"])
                                             for w in T5.DEV}),
                   "eligible": all(out["per_wid"][w][k]["coverage"] >= 0.94 for w in T5.DEV)}
    best = None
    for c in CANDS:  # registered tie order
        if crit[c]["eligible"] and (best is None or crit[c]["criterion"] > crit[best]["criterion"] + 1e-9):
            best = c
    ref_crit = {k: T5.fam_mean({w: math.log(out["per_wid"][w]["B-FIX"] / out["per_wid"][w][k]["median"])
                                for w in T5.DEV}) for k in ("A-NOTERM-log", "A-NOTERM-pred", "SHOTSTOP-A3")}
    out["criteria"], out["chosen"], out["reference_criteria"] = crit, best, ref_crit
    print("criteria", {c: round(v["criterion"], 4) for c, v in crit.items()}, "chosen", best,
          "reference", {k: round(v, 4) for k, v in ref_crit.items()}, flush=True)
    (OUT / "M1_A6_dev.json").write_text(json.dumps(out, indent=1))
    # B-INDEP (no terminal stage): selected candidate vs the registered R1 family, common per-query streams
    kw = {**M.INDEP, "rule": "log", "term": None}
    for w in T5.DEV:
        L = T5.load(w)
        row = out["per_wid"][w]
        for fam in (best, "R1"):
            ts, cv = [], 0
            ctx = cand(fam) if fam != "R1" else contextlib.nullcontext()
            with ctx:
                for i in range(reps_indep):
                    sf = (lambda _i: (lambda qid, cid: M.rng_for("M1-A6", w, "SIM", f"indep/{qid}/{cid}", _i)))(i)
                    r = A5.run_indep_a5(L, None, kw, seed_fn=sf)
                    ts.append(r["time"])
                    cv += T5.joint(r)
            row[f"B-INDEP-{fam}"] = {"times": ts, "coverage": cv / reps_indep, "median": float(np.median(ts))}
        print(w, f"B-INDEP-{best} %.0f B-INDEP-R1 %.0f" % (row[f"B-INDEP-{best}"]["median"], row["B-INDEP-R1"]["median"]),
              "(%.0f s)" % (time.time() - t0), flush=True)
        (OUT / "M1_A6_dev.json").write_text(json.dumps(out, indent=1))
    print("done (%.0f s)" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
