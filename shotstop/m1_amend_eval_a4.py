"""Amendment A4 hypotheses on the fresh workloads W15-W20 (prereg/M1.md Amendment A4 and its addendum), from the SIM
coverage summaries and replay cells written by m1_coverage.py / m1_replay.py:
- A4-a: SHOTSTOP-A4 joint coverage >= 0.94 on every fresh workload, unbudgeted and at 1/2 x B-FIX.
- A4-b: A-NOTERM / SHOTSTOP-A4, median over workloads of the per-workload median of replication-paired ratios,
  >= 1.0, and the per-workload median >= 0.9 on every fresh workload.
- A4-c: SHOTSTOP-A3 / SHOTSTOP-A4, same statistic, >= 1.0.
- A4-d: B-2STAGE / SHOTSTOP-A4, same statistic, >= 1.3.
Decided by SHOTSTOP-A4 alone. Also reported: every policy's ratio to SHOTSTOP-A4 (including B-INDEP-A4 and the
secondary variant SHOTSTOP-A4-m32), and the same table for SHOTSTOP-A4-m32 (labelled secondary).
Labelled simulation, model usage, replay. Output: derisk/results/M1A4_fresh_eval.json.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FRESH = ["W15", "W16", "W17", "W18", "W19", "W20"]


def med_ratio(cell, num, den):
    a = np.array(cell["policies"][num]["time"], dtype=float)
    b = np.array(cell["policies"][den]["time"], dtype=float)
    return float(np.median(a / b))


def table(cells, ref):
    pw = {}
    for w in FRESH:
        c = cells[w]
        row = {f"med_time_{ref}": float(np.median(c["policies"][ref]["time"]))}
        for p in c["policies"]:
            if p != ref:
                row[f"{p}/{ref}"] = med_ratio(c, p, ref)
        pw[w] = row
    meds = {k: float(np.median([pw[w][k] for w in FRESH])) for k in pw[FRESH[0]] if "/" in k}
    return pw, meds


def main():
    cov = {}
    for p in ("SHOTSTOP-A4", "SHOTSTOP-A4-m32"):
        f = ROOT / "results" / f"M1A4_fresh_coverage_SIM_reg_{p}.json"
        cov[p] = {(x["wid"], x["sched"]): x["coverage"] for x in json.loads(f.read_text())["cells"]}
    cells = {w: json.loads((ROOT / "runs" / "M1" / "replay" / "SIM_reg" / f"{w}.json").read_text()) for w in FRESH}
    out = {"label": "simulation (SIM truth), model usage, replay; Amendment A4 on fresh workloads W15-W20"}
    pw, meds = table(cells, "SHOTSTOP-A4")
    for w in FRESH:
        pw[w]["coverage"] = {s: v for (ww, s), v in cov["SHOTSTOP-A4"].items() if ww == w}
    out["per_workload"], out["median_ratios"] = pw, meds
    b = [pw[w]["A-NOTERM/SHOTSTOP-A4"] for w in FRESH]
    out["A4-a"] = {"min_coverage": min(cov["SHOTSTOP-A4"].values()),
                   "holds": all(v >= 0.94 for v in cov["SHOTSTOP-A4"].values()) and len(cov["SHOTSTOP-A4"]) == 2 * len(FRESH)}
    out["A4-b"] = {"median": float(np.median(b)), "min_per_workload": min(b),
                   "holds": float(np.median(b)) >= 1.0 and min(b) >= 0.9}
    c_ = meds["SHOTSTOP-A3/SHOTSTOP-A4"]
    out["A4-c"] = {"median": c_, "holds": c_ >= 1.0}
    d_ = meds["B-2STAGE/SHOTSTOP-A4"]
    out["A4-d"] = {"median": d_, "holds": d_ >= 1.3}
    pw2, meds2 = table(cells, "SHOTSTOP-A4-m32")
    for w in FRESH:
        pw2[w]["coverage"] = {s: v for (ww, s), v in cov["SHOTSTOP-A4-m32"].items() if ww == w}
    out["secondary_SHOTSTOP-A4-m32"] = {"label": "secondary variant (tie partner); decides no hypothesis",
                                        "per_workload": pw2, "median_ratios": meds2}
    (ROOT / "derisk" / "results" / "M1A4_fresh_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("A4-a", "A4-b", "A4-c", "A4-d")}, indent=1))
    keys = ["A-NOTERM", "SHOTSTOP-A3", "SHOTSTOP", "B-2STAGE", "B-FIX", "B-INDEP", "B-INDEP-A4", "B-STAB",
            "SHOTSTOP-A4-m32"]
    for w in FRESH:
        print(w, "SS-A4 %.0f s" % pw[w]["med_time_SHOTSTOP-A4"],
              " ".join(f"{k} {pw[w][k + '/SHOTSTOP-A4']:.2f}" for k in keys), "cov", pw[w]["coverage"])
    print("medians", {k: round(meds[k + "/SHOTSTOP-A4"], 3) for k in keys})
    print("secondary m32 medians", {k: round(v, 3) for k, v in meds2.items() if k.split("/")[0] in keys + ["SHOTSTOP-A4"]})


if __name__ == "__main__":
    main()
