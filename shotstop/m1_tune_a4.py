"""Amendment A4 tuning (prereg/M1.md Amendment A4): m in {16, 32, 64} x (eta, nu) in {(0.05, 0.05), (0.1, 0.1),
(0.2, 0.2)} on the TRAINING workloads only, SIM truth, 50 replications, dev usage model.
Seeds: rng_for("M1-A4-tune", wid, "SIM", f"SS-A4/{m}/{eta}/{nu}", i). SHOTSTOP-A3 and A-NOTERM run on the seeds of
every configuration as well, giving paired ratios per configuration.

Criterion: median over training of B-FIX / (median SHOTSTOP-A4 time). Eligible: coverage >= 0.94 on every training
workload. Ties: smaller m, then larger eta.
Adoption rule: the selected criterion > SHOTSTOP-A3's criterion on the same seeds, AND A-NOTERM / SHOTSTOP-A4 >= 1.0
(median of paired ratios) on >= 5 of the 6 training workloads.
Sanity: (m, eta, nu) = (None, 0.25, 0.375) reproduces the frozen SHOTSTOP run for run.
Output: derisk/results/M1_A4_tune.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import m1_config as M  # noqa: E402
from shotstop import amend_mode as AM  # noqa: E402
from shotstop import amend_topk as A  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ["W01", "W02", "W05", "W07", "W08", "W11"]
GRID = [(m, e, n) for m in (16, 32, 64) for e, n in ((0.05, 0.05), (0.1, 0.1), (0.2, 0.2))]
REPS = 50


def sanity(Ls):
    for w in TRAIN:
        for i in range(3):
            r0 = M.POLICIES["SHOTSTOP"](Ls[w], M.rng_for("M1-A4-sanity", w, "SIM", "SS", i))
            r1 = AM.run_ss_a4(Ls[w], M.rng_for("M1-A4-sanity", w, "SIM", "SS", i), M.SHOTSTOP, None, 0.25, 0.375)
            assert r0["time"] == r1["time"] and r0["shots"] == r1["shots"] and r0["reports"] == r1["reports"], w
    print("sanity: (None, 0.25, 0.375) reproduces the frozen SHOTSTOP", flush=True)


def main():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in TRAIN}
    bfix = {w: E.bfix_time(Ls[w], M.SCEN) for w in TRAIN}
    sanity(Ls)
    out = {"reps": REPS, "B-FIX": bfix, "grid": [list(g) for g in GRID], "rows": {}}
    for m, eta, nu in GRID:
        tag = f"SS-A4/{m}/{eta}/{nu}"
        per = {}
        for w in TRAIN:
            t4, t3, tn, cv = [], [], [], []
            for i in range(REPS):
                g = lambda: M.rng_for("M1-A4-tune", w, "SIM", tag, i)
                r4 = AM.run_ss_a4(Ls[w], g(), M.SHOTSTOP, m, eta, nu)
                t4.append(r4["time"])
                cv.append(all(c for _, c in r4["reports"].values()))
                t3.append(A.run_ss_a1(Ls[w], g(), M.SHOTSTOP, 0.0, pilot_cap=M.A3_CAP)["time"])
                tn.append(E.run_adaptive(Ls[w], g(), **{**M.SHOTSTOP, "terminal": False})["time"])
            t4, t3, tn = map(np.array, (t4, t3, tn))
            per[w] = {"med_time": float(np.median(t4)), "med_time_A3": float(np.median(t3)),
                      "med_time_NOTERM": float(np.median(tn)), "BFIX/SS-A4": bfix[w] / float(np.median(t4)),
                      "BFIX/SS-A3": bfix[w] / float(np.median(t3)), "NOTERM/SS-A4": float(np.median(tn / t4)),
                      "A3/SS-A4": float(np.median(t3 / t4)), "cov": float(np.mean(cv))}
        row = {"per_wid": per, "crit": float(np.median([v["BFIX/SS-A4"] for v in per.values()])),
               "crit_A3": float(np.median([v["BFIX/SS-A3"] for v in per.values()])),
               "n_noterm_ok": sum(v["NOTERM/SS-A4"] >= 1.0 for v in per.values()),
               "min_cov": min(v["cov"] for v in per.values())}
        out["rows"][tag] = row
        print(tag, "crit %.3f (A3 %.3f)" % (row["crit"], row["crit_A3"]), "NOTERM>=1 on", row["n_noterm_ok"], "min cov",
              row["min_cov"], {w: (round(v["med_time"]), round(v["NOTERM/SS-A4"], 2)) for w, v in per.items()},
              flush=True)
    ok = [g for g in GRID if out["rows"][f"SS-A4/{g[0]}/{g[1]}/{g[2]}"]["min_cov"] >= 1 - M.ALPHA - 0.01]
    best = max(out["rows"][f"SS-A4/{g[0]}/{g[1]}/{g[2]}"]["crit"] for g in ok)
    ties = [g for g in ok if out["rows"][f"SS-A4/{g[0]}/{g[1]}/{g[2]}"]["crit"] == best]
    chosen = sorted(ties, key=lambda g: (g[0], -g[1]))[0]
    crow = out["rows"][f"SS-A4/{chosen[0]}/{chosen[1]}/{chosen[2]}"]
    adopted = crow["crit"] > crow["crit_A3"] and crow["n_noterm_ok"] >= 5
    out.update({"eligible": [list(g) for g in ok], "best_crit": best, "ties": [list(g) for g in ties],
                "chosen": list(chosen), "adopted": adopted})
    print("chosen", chosen, "adopted", adopted, flush=True)
    (ROOT / "derisk" / "results" / "M1_A4_tune.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
