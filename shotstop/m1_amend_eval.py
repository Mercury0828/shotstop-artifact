"""Amendment hypotheses A1-a / A1-b / A1-c for SHOTSTOP-A3 on the fresh workloads (prereg/M1.md Amendments A1 and A3),
from the SIM coverage summaries and replay cells written by m1_coverage.py / m1_replay.py:
- A1-a: SHOTSTOP-A3 joint coverage >= 0.94 on every fresh workload, unbudgeted and at 1/2 x B-FIX.
- A1-b: time(SHOTSTOP) / time(SHOTSTOP-A3), median over workloads of the per-workload median of replication-paired
  ratios: >= 1.0 over W03 W10 W13 W14, and >= 1.5 over W13 W14.
- A1-c: B-2STAGE / SHOTSTOP-A3, the same statistic: >= 1.3 over the four fresh workloads.
Also reported: B-FIX / SHOTSTOP-A3, B-INDEP / SHOTSTOP-A3 and every policy's ratio to SHOTSTOP-A3. Labelled
simulation, model usage, replay. Output: derisk/results/M1A_fresh_eval.json.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FRESH = ["W03", "W10", "W13", "W14"]
QAOA = ["W13", "W14"]


def med_ratio(cell, num, den):
    a = np.array(cell["policies"][num]["time"], dtype=float)
    b = np.array(cell["policies"][den]["time"], dtype=float)
    return float(np.median(a / b))


def main():
    cov = json.loads((ROOT / "results" / "M1A_fresh_coverage_SIM_reg_SHOTSTOP-A3.json").read_text())["cells"]
    cov_ss = json.loads((ROOT / "results" / "M1A_fresh_coverage_SIM_reg_SHOTSTOP.json").read_text())["cells"]
    cells = {w: json.loads((ROOT / "runs" / "M1" / "replay" / "SIM_reg" / f"{w}.json").read_text()) for w in FRESH}
    out = {"label": "simulation (SIM truth), model usage, replay; Amendment A3 on fresh workloads", "per_workload": {}}
    for w in FRESH:
        c = cells[w]
        row = {"SS/SS-A3": med_ratio(c, "SHOTSTOP", "SHOTSTOP-A3"),
               "med_time_SS": float(np.median(c["policies"]["SHOTSTOP"]["time"])),
               "med_time_SS-A3": float(np.median(c["policies"]["SHOTSTOP-A3"]["time"]))}
        for p in c["policies"]:
            if p != "SHOTSTOP-A3":
                row[f"{p}/SS-A3"] = med_ratio(c, p, "SHOTSTOP-A3")
        row["cov_SS-A3"] = {x["sched"]: x["coverage"] for x in cov if x["wid"] == w}
        row["cov_SS"] = {x["sched"]: x["coverage"] for x in cov_ss if x["wid"] == w}
        out["per_workload"][w] = row
    pw = out["per_workload"]
    a = all(v >= 0.94 for w in FRESH for v in pw[w]["cov_SS-A3"].values())
    b_all = float(np.median([pw[w]["SS/SS-A3"] for w in FRESH]))
    b_qaoa = float(np.median([pw[w]["SS/SS-A3"] for w in QAOA]))
    c_ = float(np.median([pw[w]["B-2STAGE/SS-A3"] for w in FRESH]))
    out["A1-a"] = {"min_coverage": min(v for w in FRESH for v in pw[w]["cov_SS-A3"].values()), "holds": a}
    out["A1-b"] = {"median_all": b_all, "holds_all": b_all >= 1.0, "median_qaoa": b_qaoa, "holds_qaoa": b_qaoa >= 1.5}
    out["A1-c"] = {"median": c_, "holds": c_ >= 1.3}
    for p in ("B-FIX", "B-INDEP", "B-2STAGE", "B-STAB"):
        out[f"median {p}/SS-A3"] = float(np.median([pw[w][f"{p}/SS-A3"] for w in FRESH]))
        out[f"median {p}/SS (frozen)"] = float(np.median([med_ratio(cells[w], p, "SHOTSTOP") for w in FRESH]))
    (ROOT / "derisk" / "results" / "M1A_fresh_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_workload"}, indent=1))
    for w in FRESH:
        r = pw[w]
        print(w, "SS %.0f s  SS-A3 %.0f s  SS/SS-A3 %.2f  B2/SS-A3 %.2f  BFIX/SS-A3 %.2f  INDEP/SS-A3 %.2f  STAB/SS-A3 %.2f"
              % (r["med_time_SS"], r["med_time_SS-A3"], r["SS/SS-A3"], r["B-2STAGE/SS-A3"], r["B-FIX/SS-A3"],
                 r["B-INDEP/SS-A3"], r["B-STAB/SS-A3"]), "cov A3", r["cov_SS-A3"])


if __name__ == "__main__":
    main()
