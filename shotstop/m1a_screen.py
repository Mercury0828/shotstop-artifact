"""M1a repair-#1 screen (ledger/L2_ctrl.md, registered 2026-11-23): training workloads only, workloads/m1 targets,
variance-adaptive TOPK family; SHOTSTOP vs B-FIX, B-2STAGE, B-INDEP, B-SHARE. Resumable per cell (runs/M1a_r1/)."""
from __future__ import annotations

import json
import pathlib
import sys
import time
import zlib

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E  # noqa: E402
from shotstop import workload as WL  # noqa: E402

E.TOPK_FAMILY = "eb"
WL.TOPK_FULL_MAX_QUBITS = 12
E.CAND_DIR = "workloads/m1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "r1"
TERM = {"terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 2048}  # repair #3, tuned on training (M1a_r3_tune*.json)
KW = {"growth": "cost", "kappa": 3.0} if TAG == "r2" else {"growth": "cost", "kappa": 3.0, **TERM} if TAG == "r3" else {}
SHARE_KW = TERM if TAG == "r3" else {}
# B-INDEP: its own training tuning chose pilot 1024 (M1a_r3_tune_indep.json); B-SHARE(-C) chose 2048 (M1a_r3_tune_share.json)
INDEP_KW = {**KW, "pilot": 1024} if TAG == "r3" else KW  # B-SHARE: same stopping family, doubling, one job per round
SCENS = ["mid"] if TAG == "r2" else ["dev", "mid"] if TAG == "r3" else ["low", "mid", "high"]
OUT = ROOT / "runs" / f"M1a_{TAG}"
OUT.mkdir(parents=True, exist_ok=True)
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 200
h32 = lambda s: zlib.crc32(s.encode()) & 0xFFFFFFFF  # noqa: E731


def rng_for(wid, sched, i):
    return np.random.default_rng(np.random.SeedSequence([20261122, h32(f"M1a-{TAG}"), h32(wid), h32("SIM"), h32(sched), int(i)]))


def cell(wid, scen_name):
    path = OUT / f"{wid}__{scen_name}.json"
    if path.exists():
        return json.loads(path.read_text())
    scen = E.SCENARIOS[scen_name]
    L = E.load(wid)
    t0 = time.time()
    bf = E.bfix_time(L, scen)
    T = {k: [] for k in ("SS", "INDEP", "B2", "SHARE", "SHAREC")}
    cov = {k: 0 for k in ("SS", "INDEP", "SHARE", "SHAREC")}
    for i in range(REPS):
        r = E.run_adaptive(L, rng_for(wid, f"SHOTSTOP/{scen_name}", i), scen=scen, **KW)
        T["SS"].append(r["time"]); cov["SS"] += all(c for _, c in r["reports"].values())
        r = E.run_indep(L, rng_for(wid, f"B-INDEP/{scen_name}", i), scen=scen, **INDEP_KW)
        T["INDEP"].append(r["time"]); cov["INDEP"] += all(c for _, c in r["reports"].values())
        r = E.run_adaptive(L, rng_for(wid, f"B-SHARE/{scen_name}", i), scen=scen, pack_mode="single", **SHARE_KW)
        T["SHARE"].append(r["time"]); cov["SHARE"] += all(c for _, c in r["reports"].values())
        if TAG == "r3":  # B-SHARE-C: same stopping family, one job per circuit (no padding to one shot count)
            r = E.run_adaptive(L, rng_for(wid, f"B-SHARE-C/{scen_name}", i), scen=scen, pack_mode="percircuit", **SHARE_KW)
            T["SHAREC"].append(r["time"]); cov["SHAREC"] += all(c for _, c in r["reports"].values())
        p1, p2 = E.b2stage_shots(L, rng_for(wid, f"B-2STAGE/{scen_name}", i), **({"pilot": 2048} if TAG == "r3" else {}))
        T["B2"].append(E.plan_time(p1, L, scen) + E.plan_time(p2, L, scen))
    ss = np.array(T["SS"])
    med = lambda a: float(np.median(a))  # noqa: E731
    res = {"wid": wid, "scenario": scen_name, "reps": REPS, "SS_time_med": med(ss), "BFIX_time": bf,
           "ratios": {"BFIX/SS": med(bf / ss), "BINDEP/SS": med(np.array(T["INDEP"]) / ss),
                      "B2/SS": med(np.array(T["B2"]) / ss), "BSHARE/SS": med(np.array(T["SHARE"]) / ss),
                      **({"BSHAREC/SS": med(np.array(T["SHAREC"]) / ss),
                          "BSHAREbest/SS": med(np.minimum(T["SHARE"], T["SHAREC"]) / ss)} if T["SHAREC"] else {})},
           "joint_cov": {k: v / REPS for k, v in cov.items()}, "seconds": time.time() - t0}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    return res


if __name__ == "__main__":
    split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
    cells = []
    for wid in split["training"]:
        for sc in SCENS:
            r = cell(wid, sc)
            cells.append(r)
            print(wid, sc, {k: round(v, 2) for k, v in r["ratios"].items()}, "cov", r["joint_cov"], flush=True)
    summ = {sc: {k: float(np.median([c["ratios"][k] for c in cells if c["scenario"] == sc]))
                 for k in cells[0]["ratios"]} for sc in SCENS}
    (ROOT / "derisk" / "results" / f"M1a_{TAG}_screen.json").write_text(json.dumps({"summary": summ, "cells": cells}, indent=1))
    print(json.dumps(summ, indent=1))
