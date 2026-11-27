"""D2b: sharing and cost screen (training workloads only for performance numbers) + pre-registered locate diagnostics.

Policies: SHOTSTOP v0, B-INDEP, B-FIX (deterministic plan), B-2STAGE; 200 replications; scenarios low/mid/high.
Diagnostics (registered in derisk/PREREG.md before this script ran): A) query-type attribution (drop TOPK; drop TOPK+MARG),
B) overhead share, C) shots-only ratios, D) variance structure (true variance / worst case per mean functional),
E) queries per circuit and one-batch workloads (all candidates, non-performance).
Output: runs/D2b/*.json (resumable per cell), derisk/results/D2b_summary.json.
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import sys
import time
import zlib

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E  # noqa: E402
from shotstop import workload as WL  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "D2b"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261122
REPS = 200


def h32(s):
    return zlib.crc32(s.encode()) & 0xFFFFFFFF


def rng_for(item, wid, source, sched, i):
    """Registered seed formula (derisk/PREREG.md): SeedSequence([20261122, hash32(item), hash32(workload),
    hash32(source), hash32(scheduler), i]) with integer replication index i. For D2b the 'scheduler' field encodes
    policy/scenario/variant (scripts review R1 finding 3)."""
    return np.random.default_rng(np.random.SeedSequence([SEED, h32(item), h32(wid), h32(source), h32(sched), int(i)]))


def write_atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def restrict(L, drop_types):
    L2 = copy.copy(L)
    W2 = copy.copy(L.W)
    W2.queries = [q for q in L.W.queries if q.qtype not in drop_types]
    L2.W = W2
    return L2


def overhead_of(jobs_time_fn):
    return None


def run_cell(wid, scen_name, variant, fresh):
    name = f"{wid}__{scen_name}__{variant}"
    path = OUT / f"{name}.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    scen = E.SCENARIOS[scen_name]
    L = E.load(wid)
    if variant == "noTOPK":
        L = restrict(L, {"TOPK"})
    elif variant == "noTOPK_noMARG":
        L = restrict(L, {"TOPK", "MARG"})
    elif variant == "noTHR":
        L = restrict(L, {"THR"})
    if not L.W.queries:
        return None
    t0 = time.time()
    bf_req = E.bfix_shots(L)
    bf_jobs = E.pack(bf_req, L.s_c, scen, "jobs")
    bf_time = sum(E.job_time(m, p, L.s_c, scen) for m, p in bf_jobs)
    bf_shots = sum(m * len(p) for m, p in bf_jobs)
    ss_t, ss_s, ss_r, ind_t, ind_s, b2_t, b2_s, ss_cov, ind_cov = [], [], [], [], [], [], [], 0, 0
    for i in range(REPS):
        r = E.run_adaptive(L, rng_for("D2b", wid, "SIM", f"SHOTSTOP/{scen_name}/{variant}", i), scen=scen)
        ss_t.append(r["time"]); ss_s.append(r["shots"]); ss_r.append(r["rounds"])
        ss_cov += all(c for _, c in r["reports"].values())
        ri = E.run_indep(L, rng_for("D2b", wid, "SIM", f"B-INDEP/{scen_name}/{variant}", i), scen=scen)
        ind_t.append(ri["time"]); ind_s.append(ri["shots"])
        ind_cov += all(c for _, c in ri["reports"].values())
        p1, p2 = E.b2stage_shots(L, rng_for("D2b", wid, "SIM", f"B-2STAGE/{scen_name}/{variant}", i))
        j1, j2 = E.pack(p1, L.s_c, scen), E.pack(p2, L.s_c, scen)
        b2_t.append(sum(E.job_time(m, p, L.s_c, scen) for m, p in j1 + j2))
        b2_s.append(sum(m * len(p) for m, p in j1 + j2))
    med = lambda a: float(np.median(a))  # noqa: E731
    res = {"cell": name, "wid": wid, "scenario": scen_name, "variant": variant, "reps": REPS,
           "n_queries": len(L.W.queries),
           "SHOTSTOP": {"time_med": med(ss_t), "time_q10_q90": [float(np.quantile(ss_t, .1)), float(np.quantile(ss_t, .9))],
                        "shots_med": med(ss_s), "rounds_med": med(ss_r), "joint_cov": ss_cov / REPS},
           "B-INDEP": {"time_med": med(ind_t), "shots_med": med(ind_s), "joint_cov": ind_cov / REPS},
           "B-FIX": {"time": bf_time, "shots": bf_shots, "jobs": len(bf_jobs)},
           "B-2STAGE": {"time_med": med(b2_t), "shots_med": med(b2_s)},
           # registered statistic: per-workload MEDIAN OF PER-REPLICATION RATIOS (scripts review R1 finding 2)
           "ratio_time": {"BFIX/SS": med([bf_time / x for x in ss_t]), "BINDEP/SS": med([a / b for a, b in zip(ind_t, ss_t)]),
                          "B2/SS": med([a / b for a, b in zip(b2_t, ss_t)])},
           "ratio_shots": {"BFIX/SS": med([bf_shots / x for x in ss_s]), "BINDEP/SS": med([a / b for a, b in zip(ind_s, ss_s)]),
                           "B2/SS": med([a / b for a, b in zip(b2_s, ss_s)])},
           "ratio_of_medians_time": {"BFIX/SS": bf_time / med(ss_t), "BINDEP/SS": med(ind_t) / med(ss_t), "B2/SS": med(b2_t) / med(ss_t)},
           "seconds": time.time() - t0}
    write_atomic(path, res)
    return res


def structure_stats(wid):
    """Non-performance statistics (allowed for held-out workloads): circuits, queries, queries per circuit,
    variance spread (true variance / worst-case variance per mean functional), query types."""
    L = E.load(wid)
    qpc = {}
    for q in L.W.queries:
        for c in q.circuits:
            qpc[c] = qpc.get(c, 0) + 1
    var_ratio, var_items = [], {}
    for cid, at in L.atoms.items():
        for sk, v in at.mean_vals.items():
            m = float(at.probs @ v)
            var = float(at.probs @ (v * v)) - m * m
            var_ratio.append(var / 0.25)
            var_items[f"{cid}/{sk}"] = var / 0.25
    types = {}
    for q in L.W.queries:
        types[q.qtype] = types.get(q.qtype, 0) + 1
    return {"wid": wid, "family": L.W.family, "n_circuits": len(L.atoms), "n_queries": len(L.W.queries),
            "queries_per_circuit": {"min": min(qpc.values()), "median": float(np.median(list(qpc.values()))), "max": max(qpc.values())},
            "one_query_circuits": sum(1 for v in qpc.values() if v == 1),
            "var_over_worstcase": {"min": float(np.min(var_ratio)), "median": float(np.median(var_ratio)), "max": float(np.max(var_ratio))} if var_ratio else None,
            "var_over_worstcase_per_functional": var_items,
            "types": types}


if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
    summary = {"structure": {}, "cells": []}
    for wid in sorted(split["kept"] + split["dropped"]):
        summary["structure"][wid] = structure_stats(wid)
    for wid in split["training"]:
        for scen in ["low", "mid", "high"]:
            r = run_cell(wid, scen, "all", fresh)
            summary["cells"].append(r)
            print(r["cell"], {k: round(v, 2) for k, v in r["ratio_time"].items()}, "SS cov", r["SHOTSTOP"]["joint_cov"], flush=True)
        for variant in ["noTOPK", "noTOPK_noMARG", "noTHR"]:
            r = run_cell(wid, "mid", variant, fresh)
            if r:
                summary["cells"].append(r)
                print(r["cell"], {k: round(v, 2) for k, v in r["ratio_time"].items()}, flush=True)
    # medians over training workloads (H2)
    def med_ratio(scen, variant, key):
        v = [c["ratio_time"][key] for c in summary["cells"] if c and c["scenario"] == scen and c["variant"] == variant]
        return float(np.median(v)) if v else None
    summary["H2"] = {s: {v: {k: med_ratio(s, v, k) for k in ["BFIX/SS", "BINDEP/SS", "B2/SS"]}
                         for v in ["all", "noTOPK", "noTOPK_noMARG", "noTHR"]} for s in ["low", "mid", "high"]}
    (ROOT / "derisk" / "results" / "D2b_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["H2"], indent=1))
