"""Training-only tuning of the fixed-batch baselines (prereg/M1.md §4 "batch size" for B-PEEK; guide "A-FIXBATCH (best
fixed batch size)"). TRAINING workloads W01 W02 W05 W07 W08 W11, SIM truth, dev usage model, REPS replications per
(workload, b), seeds SeedSequence([20261122, h32("M1-tune-bl"), h32(wid), h32("SIM"), h32(policy/b), i]).

Grid b in {256, 512, 1024, 2048, 4096, 8192, 16384}. Criterion (the one SHOTSTOP was tuned with): maximise the median
over training workloads of B-FIX time / (median policy time). B-PEEK has no guarantee: among the b whose joint coverage
is >= 1 - alpha - 0.01 on every training workload, the criterion decides; if none qualifies, the b with the highest
minimum coverage over workloads (ties: the criterion). Output derisk/results/M1_tune_baselines.json.

`--stab`: B-STAB (prereg §4 "configuration tuned on training for correct answers"): Bisicchia et al.'s TVD threshold
theta in {0.005, 0.01, 0.02, 0.05, 0.1} x batch b in {500, 1000, 2000, 4000} x stability k in {1, 3, 5}, REPS_STAB
replications; the same rule as B-PEEK (coverage first, then the criterion). Output derisk/results/M1_tune_bstab.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import m1_config as M  # noqa: E402
from shotstop import baselines as B  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ["W01", "W02", "W05", "W07", "W08", "W11"]
GRID = [256, 512, 1024, 2048, 4096, 8192, 16384]
REPS = 50
REPS_STAB = 30
STAB_GRID = [(th, b, k) for th in (0.005, 0.01, 0.02, 0.05, 0.1) for b in (500, 1000, 2000, 4000) for k in (1, 3, 5)]


def main():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in TRAIN}
    bfix = {w: E.bfix_time(Ls[w], M.SCEN) for w in TRAIN}
    out = {"reps": REPS, "grid": GRID, "B-FIX": bfix}
    for pol, fn in [("B-PEEK", B.run_peek), ("A-FIXBATCH", B.run_fixbatch)]:
        rows = {}
        for b in GRID:
            per = {}
            for w in TRAIN:
                ts, cv = [], []
                for i in range(REPS):
                    r = fn(Ls[w], M.rng_for("M1-tune-bl", w, "SIM", f"{pol}/{b}", i), M.SCEN, b)
                    ts.append(r["time"])
                    cv.append(all(c for _, c in r["reports"].values()))
                per[w] = {"med_time": float(np.median(ts)), "BFIX/pol": bfix[w] / float(np.median(ts)),
                          "cov": float(np.mean(cv))}
            rows[b] = {"per_wid": per, "crit": float(np.median([v["BFIX/pol"] for v in per.values()])),
                       "min_cov": min(v["cov"] for v in per.values())}
            print(pol, b, round(rows[b]["crit"], 3), "min cov", rows[b]["min_cov"],
                  {w: (round(v["med_time"]), v["cov"]) for w, v in per.items()}, flush=True)
        ok = [b for b in GRID if rows[b]["min_cov"] >= 1 - M.ALPHA - 0.01] if pol == "B-PEEK" else GRID
        if ok:
            chosen = max(ok, key=lambda b: (rows[b]["crit"], -b))
        else:
            chosen = max(GRID, key=lambda b: (rows[b]["min_cov"], rows[b]["crit"]))
        out[pol] = {"rows": rows, "chosen": chosen, "coverage_qualified": ok}
        print(pol, "chosen b =", chosen, flush=True)
    (ROOT / "derisk" / "results" / "M1_tune_baselines.json").write_text(json.dumps(out, indent=1))


def tune_stab():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in TRAIN}
    bfix = {w: E.bfix_time(Ls[w], M.SCEN) for w in TRAIN}
    rows = {}
    for th, b, k in STAB_GRID:
        per = {}
        for w in TRAIN:
            ts, cv = [], []
            for i in range(REPS_STAB):
                r = B.run_stab(Ls[w], M.rng_for("M1-tune-bl", w, "SIM", f"B-STAB/{th}/{b}/{k}", i), M.SCEN,
                               theta=th, b=b, k=k)
                ts.append(r["time"])
                cv.append(all(c for _, c in r["reports"].values()))
            per[w] = {"med_time": float(np.median(ts)), "BFIX/pol": bfix[w] / float(np.median(ts)),
                      "cov": float(np.mean(cv))}
        key = f"{th}/{b}/{k}"
        rows[key] = {"per_wid": per, "crit": float(np.median([v["BFIX/pol"] for v in per.values()])),
                     "min_cov": min(v["cov"] for v in per.values())}
        print("B-STAB", key, round(rows[key]["crit"], 3), "min cov", rows[key]["min_cov"],
              {w: (round(v["med_time"]), v["cov"]) for w, v in per.items()}, flush=True)
    ok = [kk for kk in rows if rows[kk]["min_cov"] >= 1 - M.ALPHA - 0.01]
    chosen = (max(ok, key=lambda kk: rows[kk]["crit"]) if ok
              else max(rows, key=lambda kk: (rows[kk]["min_cov"], rows[kk]["crit"])))
    print("B-STAB chosen", chosen, flush=True)
    (ROOT / "derisk" / "results" / "M1_tune_bstab.json").write_text(json.dumps(
        {"reps": REPS_STAB, "B-FIX": bfix, "rows": rows, "coverage_qualified": ok, "chosen": chosen}, indent=1))


if __name__ == "__main__":
    tune_stab() if "--stab" in sys.argv else main()
