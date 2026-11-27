"""Amendment A1 / A2 tuning (A2 grid: delay in {0, 1} x kappa in {0, 1}; `--a2`). Amendment A1 tuning (prereg/M1.md Amendment A1): kappa in {0, 0.5, 1} on the TRAINING workloads only, SIM truth,
REPS replications, dev usage model, seeds SeedSequence([20261122, h32("M1-A1-tune"), h32(wid), h32("SIM"),
h32("SS-A1/<kappa>"), i]).

Criterion: maximise the median over training of B-FIX / (median SHOTSTOP-A1 time). Eligible: kappa whose joint coverage
is >= 0.94 on every training workload. Also reported: B-2STAGE / SHOTSTOP-A1 (B-2STAGE with its registered pilot, same
seeds per replication). Sanity check: kappa = 0 reproduces m1_config's frozen SHOTSTOP run for run.
Output: derisk/results/M1_A1_tune.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import m1_config as M  # noqa: E402
from shotstop import amend_topk as A  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ["W01", "W02", "W05", "W07", "W08", "W11"]
KAPPAS = [0.0, 0.5, 1.0]
A2_GRID = [(0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0)]  # (delay, kappa)
A3_CAPS = [None, 64, 32, 16]  # pilot_cap m (None = frozen); ties -> smallest m (Amendment A3)
REPS = 50


def sanity(Ls):
    # sanity (CODE-amendA R1 note: also run before the A3 tuning): kappa = 0 == frozen SHOTSTOP (same seed, same run)
    for w in TRAIN:
        for i in range(3):
            r0 = M.POLICIES["SHOTSTOP"](Ls[w], M.rng_for("M1-A1-sanity", w, "SIM", "SS", i))
            r1 = A.run_ss_a1(Ls[w], M.rng_for("M1-A1-sanity", w, "SIM", "SS", i), M.SHOTSTOP, 0.0)
            assert r0["time"] == r1["time"] and r0["shots"] == r1["shots"] and r0["reports"] == r1["reports"], w
    print("sanity: kappa = 0 reproduces the frozen SHOTSTOP", flush=True)


def main():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in TRAIN}
    bfix = {w: E.bfix_time(Ls[w], M.SCEN) for w in TRAIN}
    b2 = {w: [M.POLICIES["B-2STAGE"](Ls[w], M.rng_for("M1-A1-tune", w, "SIM", "B-2STAGE", i))["time"]
              for i in range(REPS)] for w in TRAIN}
    sanity(Ls)
    a2 = "--a2" in sys.argv
    grid = A2_GRID if a2 else [(0, k) for k in KAPPAS]
    out = {"reps": REPS, "B-FIX": bfix, "rows": {}, "grid": grid}
    for d, kap in grid:
        per = {}
        for w in TRAIN:
            ts, cv = [], []
            for i in range(REPS):
                tag = f"SS-A2/{d}/{kap}" if a2 else f"SS-A1/{kap}"
                r = A.run_ss_a1(Ls[w], M.rng_for("M1-A1-tune", w, "SIM", tag, i), M.SHOTSTOP, kap, delay=d)
                ts.append(r["time"])
                cv.append(all(c for _, c in r["reports"].values()))
            med = float(np.median(ts))
            per[w] = {"med_time": med, "BFIX/SS": bfix[w] / med, "B2/SS": float(np.median(b2[w])) / med,
                      "cov": float(np.mean(cv))}
        row = {"per_wid": per, "crit": float(np.median([v["BFIX/SS"] for v in per.values()])),
               "med_B2/SS": float(np.median([v["B2/SS"] for v in per.values()])),
               "min_cov": min(v["cov"] for v in per.values())}
        out["rows"][f"{d}/{kap}"] = row
        print("delay", d, "kappa", kap, "crit %.3f" % row["crit"], "B2/SS %.3f" % row["med_B2/SS"], "min cov",
              row["min_cov"], {w: (round(v["med_time"]), round(v["B2/SS"], 2), v["cov"]) for w, v in per.items()},
              flush=True)
    ok = [k for k in out["rows"] if out["rows"][k]["min_cov"] >= 1 - M.ALPHA - 0.01]
    out["eligible"] = ok
    out["chosen"] = max(ok, key=lambda k: out["rows"][k]["crit"])
    print("chosen (delay/kappa)", out["chosen"], flush=True)
    name = "M1_A2_tune.json" if a2 else "M1_A1_tune.json"
    (ROOT / "derisk" / "results" / name).write_text(json.dumps(out, indent=1))


def tune_a3():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in TRAIN}
    bfix = {w: E.bfix_time(Ls[w], M.SCEN) for w in TRAIN}
    b2 = {w: [M.POLICIES["B-2STAGE"](Ls[w], M.rng_for("M1-A1-tune", w, "SIM", "B-2STAGE", i))["time"]
              for i in range(REPS)] for w in TRAIN}
    sanity(Ls)
    out = {"reps": REPS, "B-FIX": bfix, "rows": {}, "caps": [str(m) for m in A3_CAPS]}
    for m in A3_CAPS:
        per = {}
        for w in TRAIN:
            ts, cv = [], []
            for i in range(REPS):
                r = A.run_ss_a1(Ls[w], M.rng_for("M1-A1-tune", w, "SIM", f"SS-A3/{m}", i), M.SHOTSTOP, 0.0, pilot_cap=m)
                ts.append(r["time"])
                cv.append(all(c for _, c in r["reports"].values()))
            med = float(np.median(ts))
            per[w] = {"med_time": med, "BFIX/SS": bfix[w] / med, "B2/SS": float(np.median(b2[w])) / med,
                      "cov": float(np.mean(cv))}
        row = {"per_wid": per, "crit": float(np.median([v["BFIX/SS"] for v in per.values()])),
               "med_B2/SS": float(np.median([v["B2/SS"] for v in per.values()])),
               "min_cov": min(v["cov"] for v in per.values())}
        out["rows"][str(m)] = row
        print("cap", m, "crit %.4f" % row["crit"], "B2/SS %.3f" % row["med_B2/SS"], "min cov", row["min_cov"],
              {w: (round(v["med_time"]), round(v["B2/SS"], 2), v["cov"]) for w, v in per.items()}, flush=True)
    ok = [m for m in A3_CAPS if out["rows"][str(m)]["min_cov"] >= 1 - M.ALPHA - 0.01]
    best = max(out["rows"][str(m)]["crit"] for m in ok)
    ties = [m for m in ok if out["rows"][str(m)]["crit"] == best]
    chosen = min(ties, key=lambda m: float("inf") if m is None else m)
    out.update({"eligible": [str(m) for m in ok], "best_crit": best, "ties": [str(m) for m in ties], "chosen": str(chosen)})
    print("chosen cap", chosen, flush=True)
    (ROOT / "derisk" / "results" / "M1_A3_tune.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    tune_a3() if "--a3" in sys.argv else main()
