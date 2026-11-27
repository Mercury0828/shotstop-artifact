"""Amendment A5 development tuning (prereg/M1.md Amendment A5 and its addenda; development set D only).

  python shotstop/m1_tune_a5.py lam    Step 1: A-NOTERM under every registered lambda rule (50 replications), the
                                       B-2STAGE-A5 split grid, SHOTSTOP-A3 and B-FIX references -> M1_A5_lam.json
  python shotstop/m1_tune_a5.py term   Step 2: SHOTSTOP-A5(r, s) screen (20 replications), at most two eligible
                                       finalists to 50, selection -> M1_A5_tune.json

Shots come from per-circuit streams seeded rng_for("M1-A5", w, "SIM", "stream/" + c, i), the same for every policy in
replication i (prefix-consistent pairing). Labelled simulation (SIM truth), dev usage model.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import amend_topk as AT  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402

FAM = {"tfim": ["W01", "W02", "W15"], "heis": ["W03", "W16"], "qaoa": ["W05", "W13", "W14", "W17"],
       "qpe": ["W07", "W08", "W18"], "ghzbv": ["W10", "W19"], "hsim": ["W11", "W20"]}
DEV = [w for ws in FAM.values() for w in ws]
WT = {w: 1.0 / (len(FAM) * len(ws)) for ws in FAM.values() for w in ws}
LAM_RULES = ["log", "hor", "state", "state_split", "pred"]  # R1..R5 (R5: addendum 1)
NU2 = [0.5, 0.25, 0.10, 0.05]
GRID = [(r, s) for r in (0.05, 0.10, 0.20) for s in (0.70, 0.85, 1.00)]
OUT = ROOT / "derisk" / "results"


def seeds(w, i):
    return lambda c: M.rng_for("M1-A5", w, "SIM", "stream/" + c, i)


def fam_mean(vals):
    return float(sum(WT[w] * v for w, v in vals.items()))


def fam_median(vals):
    items = sorted(vals.items(), key=lambda kv: kv[1])
    acc = 0.0
    for w, v in items:
        acc += WT[w]
        if acc >= 0.5 - 1e-12:
            return float(v)
    return float(items[-1][1])


def run_on(L, w, i, fn):
    with A5.streams(L, seeds(w, i)):
        return fn()


def joint(r):
    return all(c for _, c in r["reports"].values())


def load(w):
    return E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist))


def step_lam(reps=50):
    out = {"label": "development set D, SIM truth, dev usage model, simulation; A5 step 1", "reps": reps,
           "rules": LAM_RULES, "per_wid": {}}
    t0 = time.time()
    for w in DEV:
        L = load(w)
        row = {"B-FIX": float(M.POLICIES["B-FIX"](L, None)["time"])}
        for rule in LAM_RULES:
            ts, cv = [], 0
            for i in range(reps):
                r = run_on(L, w, i, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule=rule, term=None))
                ts.append(r["time"])
                cv += joint(r)
            row[f"A-NOTERM-{rule}"] = {"times": ts, "coverage": cv / reps}
        ts, cv = [], 0
        for i in range(reps):
            r = run_on(L, w, i, lambda: AT.run_ss_a1(L, None, M.SHOTSTOP, 0.0, pilot_cap=M.A3_CAP))
            ts.append(r["time"])
            cv += joint(r)
        row["SHOTSTOP-A3"] = {"times": ts, "coverage": cv / reps}
        for nu2 in NU2:
            ts = []
            for i in range(reps):
                p1, p2 = run_on(L, w, i, lambda: A5.b2stage_split(L, None, pilot=M.B2_PILOT, nu2=nu2))
                ts.append(E.plan_time(p1, L, M.SCEN) + E.plan_time(p2, L, M.SCEN))
            row[f"B-2STAGE-{nu2}"] = {"times": ts}
        out["per_wid"][w] = row
        print(w, "B-FIX %.0f" % row["B-FIX"],
              " ".join(f"{k} {np.median(v['times']):.0f}" for k, v in row.items() if k != "B-FIX"),
              "(%.0f s)" % (time.time() - t0), flush=True)
    crit = {}
    for rule in LAM_RULES:
        k = f"A-NOTERM-{rule}"
        elig = all(out["per_wid"][w][k]["coverage"] >= 0.94 for w in DEV)
        crit[rule] = {"criterion": fam_mean({w: math.log(out["per_wid"][w]["B-FIX"] /
                                                         float(np.median(out["per_wid"][w][k]["times"]))) for w in DEV}),
                      "eligible": elig}
    best = None
    for rule in LAM_RULES:  # registered order; ties -> lower rule number
        if crit[rule]["eligible"] and (best is None or crit[rule]["criterion"] > crit[best]["criterion"] + 1e-9):
            best = rule
    b2 = {nu2: fam_mean({w: math.log(out["per_wid"][w]["B-FIX"] /
                                     float(np.median(out["per_wid"][w][f"B-2STAGE-{nu2}"]["times"]))) for w in DEV})
          for nu2 in NU2}
    nu_best = None
    for nu2 in NU2:
        if nu_best is None or b2[nu2] > b2[nu_best] + 1e-9:
            nu_best = nu2
    out["criteria"], out["chosen_rule"] = crit, best
    out["b2_criteria"], out["chosen_nu2"] = {str(k): v for k, v in b2.items()}, nu_best
    (OUT / "M1_A5_lam.json").write_text(json.dumps(out, indent=1))
    print("criteria", {k: round(v["criterion"], 4) for k, v in crit.items()}, "chosen", best)
    print("B-2STAGE criteria", {k: round(v, 4) for k, v in b2.items()}, "chosen nu2", nu_best)


def eval_cfg(Ls, rule, r, s, reps, ref):
    R, cov, med = {}, {}, {}
    for w in DEV:
        L = Ls[w]
        ts, cv = [], 0
        for i in range(reps):
            x = run_on(L, w, i, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule=rule, term="a5", r=r, s=s))
            ts.append(x["time"])
            cv += joint(x)
        R[w] = float(np.median(np.array(ref[w][:reps]) / np.array(ts)))
        cov[w], med[w] = cv / reps, float(np.median(ts))
    elig = (fam_median(R) >= 1.0 and min(R.values()) >= 0.9 and all(R[w] >= 1.1 for w in ("W01", "W02", "W11"))
            and all(v >= 0.94 for v in cov.values()))
    return {"R_w": R, "coverage": cov, "med_time": med, "fam_median_R": fam_median(R), "min_R": min(R.values()),
            "aggregate": fam_mean({w: math.log(v) for w, v in R.items()}), "eligible": bool(elig)}


def step_term():
    lam = json.loads((OUT / "M1_A5_lam.json").read_text())
    rule = lam["chosen_rule"]
    ref = {w: lam["per_wid"][w][f"A-NOTERM-{rule}"]["times"] for w in DEV}
    Ls = {w: load(w) for w in DEV}
    out = {"label": "development set D, SIM truth, dev usage model, simulation; A5 step 2", "rule": rule,
           "screen": {}, "final": {}}
    t0 = time.time()
    for r, s in GRID:
        res = eval_cfg(Ls, rule, r, s, 20, ref)
        out["screen"][f"{r}/{s}"] = res
        print("screen", r, s, "famMedR %.3f minR %.3f aggr %.4f elig %s" % (res["fam_median_R"], res["min_R"],
              res["aggregate"], res["eligible"]), {w: round(v, 2) for w, v in res["R_w"].items()},
              "(%.0f s)" % (time.time() - t0), flush=True)
    el = [k for k in out["screen"] if out["screen"][k]["eligible"]]
    el.sort(key=lambda k: (-out["screen"][k]["aggregate"], float(k.split("/")[0]), float(k.split("/")[1])))
    fins = el[:2]
    out["finalists"] = fins
    for k in fins:
        r, s = map(float, k.split("/"))
        out["final"][k] = eval_cfg(Ls, rule, r, s, 50, ref)
        print("final", k, out["final"][k]["aggregate"], out["final"][k]["eligible"], flush=True)
    fe = [k for k in fins if out["final"][k]["eligible"]]
    fe.sort(key=lambda k: (-out["final"][k]["aggregate"], float(k.split("/")[0]), float(k.split("/")[1])))
    out["chosen"] = fe[0] if fe else None
    out["adopted"] = bool(fe)
    (OUT / "M1_A5_tune.json").write_text(json.dumps(out, indent=1))
    print("chosen", out["chosen"], "adopted", out["adopted"])


if __name__ == "__main__":
    {"lam": step_lam, "term": step_term}[sys.argv[1]]()
