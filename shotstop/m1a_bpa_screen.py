"""B-PA screen (registered in ledger/L2_ctrl.md 2026-11-23 before running): training workloads, dev scenario,
200 replications; B-PA from Pontiveros–Adorna's library (shotstop/bpa.py), beta = 1.1 (as published) and beta = 2;
also B-PA's shots priced at the per-shot cost only (no job overhead: a lower bound on any packing of its shots).
Statistic as in the M1a screens (per-workload median of per-replication ratios over SHOTSTOP r3, median over training).
SHOTSTOP r3 times are recomputed with the screen's own seeds (tag M1a-r3) so ratios pair replications."""
from __future__ import annotations

import json
import pathlib
import sys
import zlib

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import bpa  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import workload as WL  # noqa: E402

E.TOPK_FAMILY = "eb"
WL.TOPK_FULL_MAX_QUBITS = 12
E.CAND_DIR = "workloads/m1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 200
TERM = {"growth": "cost", "kappa": 3.0, "terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 2048}
OUT = ROOT / "runs" / "M1a_bpa"
OUT.mkdir(parents=True, exist_ok=True)
h32 = lambda s: zlib.crc32(s.encode()) & 0xFFFFFFFF  # noqa: E731


def rng_for(tag, wid, sched, i):
    return np.random.default_rng(np.random.SeedSequence([20261122, h32(tag), h32(wid), h32("SIM"), h32(sched), int(i)]))


def cell(wid):
    path = OUT / f"{wid}__dev.json"
    if path.exists():
        return json.loads(path.read_text())
    scen = E.SCENARIOS["dev"]
    L = E.load(wid)
    shot_cost = np.mean([1.043 * s for s in L.s_c.values()])
    T = {k: [] for k in ("SS", "PA11", "PA2", "PAshots")}
    cov = {k: 0 for k in ("PA11", "PA2")}
    for i in range(REPS):
        T["SS"].append(E.run_adaptive(L, rng_for("M1a-r3", wid, "SHOTSTOP/dev", i), scen=scen, **TERM)["time"])
        r = bpa.run_bpa(L, rng_for("M1a-bpa", wid, "B-PA-1.1", i), scen=scen, beta=1.1, indep_kw={**TERM, "pilot": 1024})
        T["PA11"].append(r["time"]); cov["PA11"] += all(c for _, c in r["reports"].values())
        r2 = bpa.run_bpa(L, rng_for("M1a-bpa", wid, "B-PA-2", i), scen=scen, beta=2.0, indep_kw={**TERM, "pilot": 1024})
        T["PA2"].append(r2["time"]); cov["PA2"] += all(c for _, c in r2["reports"].values())
        # library shots at per-shot cost only + the TOPK queries (B-INDEP inside B-PA) at their modelled usage
        T["PAshots"].append(min(r["shots"] * shot_cost + r["topk_time"], r2["shots"] * shot_cost + r2["topk_time"]))
    ss = np.array(T["SS"])
    med = lambda a: float(np.median(a))  # noqa: E731
    res = {"wid": wid, "reps": REPS, "SS_time_med": med(ss),
           "ratios": {"BPA1.1/SS": med(np.array(T["PA11"]) / ss), "BPA2/SS": med(np.array(T["PA2"]) / ss),
                      "BPAshotsonly/SS": med(np.array(T["PAshots"]) / ss)},
           "joint_cov": {k: v / REPS for k, v in cov.items()}}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    return res


if __name__ == "__main__":
    split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
    cells = []
    for wid in split["training"]:
        r = cell(wid)
        cells.append(r)
        print(wid, {k: round(v, 2) for k, v in r["ratios"].items()}, "cov", r["joint_cov"], flush=True)
    summ = {k: float(np.median([c["ratios"][k] for c in cells])) for k in cells[0]["ratios"]}
    (ROOT / "derisk" / "results" / "M1a_bpa_screen.json").write_text(json.dumps({"summary": summ, "cells": cells}, indent=1))
    print(json.dumps(summ, indent=1))
