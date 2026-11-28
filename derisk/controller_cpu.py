"""Controller CPU time per round (Section 6, "Planning is cheap"). SIMULATION.

For each workload of W21-W38 (the SENS base cell, i.e. the registered SIM workloads unchanged) and replications 0-2,
run SHOTSTOP-A6 on its SENS streams and divide the process CPU time of the run (controller work plus drawing the
simulated shots, so an upper bound on the controller's own work) by the number of rounds. The per-workload value is the
mean over the three replications; the paper reports the median and the maximum over the 18 workloads.

    OMP_NUM_THREADS=1 python derisk/controller_cpu.py  ->  results/SELFCHECK_controller_cpu.json
"""
from __future__ import annotations

import json
import pathlib
import platform
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import m1_sens as SENS  # noqa: E402

OUT = ROOT / "results" / "SELFCHECK_controller_cpu.json"
WIDS = [f"W{i}" for i in range(21, 39)]
REPS = 3


def main():
    SENS.setup()
    per = {}
    for w in WIDS:
        L, _ = SENS.load("base", w)
        vals = []
        for r in range(REPS):
            t0 = time.process_time()
            res = SENS.run_shared("SHOTSTOP-A6", L, "base", w, r)
            vals.append((time.process_time() - t0) / max(1, int(res["rounds"])))
        per[w] = float(np.mean(vals))
        print(w, round(per[w], 3), flush=True)
    out = {"label": "SHOTSTOP-A6 CPU seconds per round incl. simulated sampling, base cell W21-W38, 3 reps "
                    "(upper bound on controller compute)",
           "machine": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
           "per_wid": per, "median": float(np.median(list(per.values()))), "max": float(max(per.values()))}
    OUT.write_text(json.dumps(out, indent=1))
    print("median", out["median"], "max", out["max"])


if __name__ == "__main__":
    main()
