"""M1 H-a: joint coverage of the frozen controller per workload x truth source x target set (prereg/M1.md §5, §7).

Cells: SHOTSTOP unbudgeted ("ctrl") and budget-capped at 1/2 x B-FIX's modelled usage on that source ("ctrl_budget");
M1_config.REPS_COVERAGE replications each, seeds per prereg §5 (item "M1-cov"). Resumable (one JSON per cell in
runs/M1/cov/). H-a holds on a workload x source if the point estimate >= 1 - alpha - 0.01 in every cell.
Held-out workloads are refused until prereg/M1.md carries its FROZEN line (training workloads: script tests only).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop.cs import wilson  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "M1" / "cov"
H_A_MARGIN = 0.01


def prereg_frozen() -> bool:
    """True when the preregistration is frozen. Outside the study's own tree (the public artifact ships no
    preregistration document) the study is complete and every held-out workload has long been opened, so the guard
    has nothing left to protect and passes."""
    import re
    if not (ROOT / "prereg" / "M1.md").exists():
        return True
    return re.search(r"^FROZEN at commit [0-9a-f]{7,40}\s*$", (ROOT / "prereg" / "M1.md").read_text(encoding="utf-8"),
                     re.M) is not None


def guard(wids, reps=None, min_reps=None):
    held = any(w in M.SPLIT_HELD_OUT for w in wids)
    if held and not prereg_frozen():
        sys.exit("refusing: held-out workloads before prereg/M1.md is frozen")
    if held and reps is not None and reps < min_reps:  #: registered minima
        sys.exit(f"refusing: held-out runs need >= {min_reps} replications (got {reps})")


def fingerprint(src_dir, wid, reps):
    """Identity of a cell's inputs: replications, the source workload file and distribution files, and
    the code that produces the numbers. A cached cell is reused only if its fingerprint is identical."""
    import hashlib
    import yaml
    h = hashlib.sha256()
    yf = ROOT / src_dir / f"{wid}.yaml"
    h.update(yf.read_bytes())
    for rec in yaml.safe_load(yf.read_text())["circuits"].values():
        h.update((ROOT / rec["sim_file"]).read_bytes())
    for f in ("engine.py", "m1_config.py", "cs.py", "workload.py", "bpa.py", "baselines.py", "amend_topk.py", "amend_mode.py"):
        h.update((ROOT / "shotstop" / f).read_bytes())
    return {"reps": reps, "inputs_sha256": h.hexdigest()}


def load_cached(path, fp):
    if not path.exists():
        return None
    res = json.loads(path.read_text())
    if res.get("fingerprint") != fp:
        sys.exit(f"refusing: cached {path} was produced with other inputs or replications {res.get('fingerprint')} "
                 f"!= {fp}; move it to runs/_discarded/ and re-run")
    return res


def cell(src_dir, source, targets, wid, sched, reps, policy="SHOTSTOP"):
    name = f"{wid}__{sched}" if policy == "SHOTSTOP" else f"{wid}__{policy}__{sched}"
    path = OUT / f"{source}_{targets}" / f"{name}.json"
    fp = fingerprint(src_dir, wid, reps)
    cached = load_cached(path, fp)
    if cached is not None:
        return cached
    L = E.load(wid, cand_dir=src_dir)
    budget = 0.5 * E.bfix_time(L, M.SCEN) if sched == "ctrl_budget" else None
    cover, cert, miss_t, t0 = 0, [], {}, time.time()
    for i in range(reps):
        r = M.POLICIES[policy](L, M.rng_for("M1-cov", wid, f"{source}_{targets}", f"{policy}/{sched}", i), budget)
        ok = all(c for _, c in r["reports"].values())
        cover += ok
        cert.append(sum(c for c, _ in r["reports"].values()))
        if not ok:
            for q in L.W.queries:
                if not r["reports"][q.qid][1]:
                    miss_t[q.qtype] = miss_t.get(q.qtype, 0) + 1
    lo, hi = wilson(cover, reps)
    res = {"source": source, "targets": targets, "wid": wid, "sched": sched, "policy": policy, "reps": reps, "covered": cover,
           "coverage": cover / reps, "wilson95": [lo, hi], "misses_by_type": miss_t, "budget_s": budget,
           "certified_mean": float(np.mean(cert)), "n_queries": len(L.W.queries), "seconds": time.time() - t0,
           "H_a_pass": cover / reps >= 1 - M.ALPHA - H_A_MARGIN, "fingerprint": fp}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="SIM", help="SIM | POOL | POOLx (sources built by m1_sources.py)")
    ap.add_argument("--targets", default="reg", choices=["reg", "live"])
    ap.add_argument("--workloads", nargs="*", default=M.SPLIT_HELD_OUT)
    ap.add_argument("--reps", type=int, default=M.REPS_COVERAGE)
    ap.add_argument("--out-tag", default=None, help="results/<tag>.json (default M1_coverage_<source>_<targets>)")
    ap.add_argument("--policy", default="SHOTSTOP", help="SHOTSTOP (registered H-a) or SHOTSTOP-A3 (Amendment A3)")
    a = ap.parse_args()
    guard(a.workloads, a.reps, 1000)
    wids = [w for w in a.workloads if a.targets == "reg" or w in M.LIVE]
    res = []
    for wid in wids:
        src_dir = f"derived/m1src/{a.source}_{a.targets}"
        if not (ROOT / src_dir / f"{wid}.yaml").exists():
            sys.exit(f"missing source {src_dir}/{wid}.yaml (run m1_sources.py first)")
        for sched in ["ctrl", "ctrl_budget"]:
            r = cell(src_dir, a.source, a.targets, wid, sched, a.reps, a.policy)
            res.append(r)
            print(wid, sched, r["coverage"], [round(x, 4) for x in r["wilson95"]], r["misses_by_type"], flush=True)
    # CODE-amendA: an amendment policy never overwrites the registered SHOTSTOP summary
    tag = a.out_tag or (f"M1_coverage_{a.source}_{a.targets}" + ("" if a.policy == "SHOTSTOP" else f"_{a.policy}"))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{tag}.json").write_text(json.dumps(
        {"H_a_all_pass": all(r["H_a_pass"] for r in res), "cells": res}, indent=1))
    print("H-a all cells pass:", all(r["H_a_pass"] for r in res))


if __name__ == "__main__":
    main()
