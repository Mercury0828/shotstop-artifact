"""Amendment A7 (prereg/M1.md): growth cap on development set D (SIM truth, dev usage model, simulation).

    python shotstop/m1_tune_a7.py   ->  derisk/results/M1_A7_dev.json

A-NOTERM-A6 (boundary M4, no terminal stage) with cap_mult m in {1, 2, 4, inf}, 50 replications on the A5 step-1
streams; selection as registered (criterion within 0.02 of the best -> fewest family-balanced median rounds).
"""
from __future__ import annotations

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

CANDS = [1.0, 2.0, 4.0, math.inf]
OUT = ROOT / "derisk" / "results"


def name(m):
    return "inf" if math.isinf(m) else str(int(m))


def main(reps=50):
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0  # M4 (A6 step 1)
    ref = json.loads((OUT / "M1_A5_lam.json").read_text())["per_wid"]
    out = {"label": "Amendment A7: development set D, SIM truth, dev usage model, simulation", "reps": reps,
           "per_wid": {}}
    t0 = time.time()
    for w in T5.DEV:
        L = T5.load(w)
        row = {"B-FIX": ref[w]["B-FIX"], "SHOTSTOP-A3": float(np.median(ref[w]["SHOTSTOP-A3"]["times"])),
               "A-NOTERM-pred": float(np.median(ref[w]["A-NOTERM-pred"]["times"]))}
        with U.family():
            for m in CANDS:
                ts, rs, cv = [], [], 0
                for i in range(reps):
                    r = T5.run_on(L, w, i, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None,
                                                              cap_mult=m))
                    ts.append(r["time"])
                    rs.append(r["rounds"])
                    cv += T5.joint(r)
                row[name(m)] = {"times": ts, "rounds": rs, "coverage": cv / reps, "median": float(np.median(ts)),
                                "median_rounds": float(np.median(rs))}
        out["per_wid"][w] = row
        print(w, "B-FIX %.0f A3 %.0f R5 %.0f" % (row["B-FIX"], row["SHOTSTOP-A3"], row["A-NOTERM-pred"]),
              " ".join(f"m{name(m)} {row[name(m)]['median']:.0f}/{row[name(m)]['median_rounds']:.0f}r "
                       f"(cov {row[name(m)]['coverage']:.2f})" for m in CANDS), "(%.0f s)" % (time.time() - t0),
              flush=True)
    crit = {}
    for m in CANDS:
        k = name(m)
        crit[k] = {"criterion": T5.fam_mean({w: math.log(out["per_wid"][w]["B-FIX"] / out["per_wid"][w][k]["median"])
                                             for w in T5.DEV}),
                   "rounds": T5.fam_median({w: out["per_wid"][w][k]["median_rounds"] for w in T5.DEV}),
                   "eligible": all(out["per_wid"][w][k]["coverage"] >= 0.94 for w in T5.DEV)}
    best = max(v["criterion"] for v in crit.values() if v["eligible"])
    near = [name(m) for m in CANDS if crit[name(m)]["eligible"] and crit[name(m)]["criterion"] >= best - 0.02]
    chosen = min(near, key=lambda k: (crit[k]["rounds"], CANDS[[name(m) for m in CANDS].index(k)]))
    out["criteria"], out["chosen"] = crit, chosen
    (OUT / "M1_A7_dev.json").write_text(json.dumps(out, indent=1))
    print("criteria", crit, "chosen", chosen, flush=True)


if __name__ == "__main__":
    main()
