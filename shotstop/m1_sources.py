"""M1 truth sources and target sets as workload files the engine loads unchanged (prereg/M1.md §1, §5).

A source is a workload file under `derived/m1src/<SOURCE>_<targets>/<wid>.yaml` whose circuits point to a distribution
file and whose per-shot durations are those of the circuits that run on the device:
- SIM   : D2a's SIM distribution (`derived/sim/<cid>.npy`);
- POOL  : the empirical distribution of all window-1 HW1 pool shots of the circuit (`derived/pool/w1/<cid>.npy`);
- REFj  : the empirical distribution of pool job j alone (a1_checks ORDER references);
targets: `reg` (registered, workloads/m1) or `live` (live workloads only, ε / γ / δ multiplied by the factor f of the
prereg §1 rule, recomputed and checked here). Durations: stored transpiled circuits (`derived/transpiled/MANIFEST.json`)
when the circuit is stored, else the workload file's (training workloads).
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "derived" / "m1src"
TMAN = ROOT / "derived" / "transpiled" / "MANIFEST.json"


def _doc(wid):
    return yaml.safe_load((ROOT / "workloads" / "m1" / f"{wid}.yaml").read_text())


def scale_targets(doc, f):
    d = copy.deepcopy(doc)
    for q in d["queries"]:
        for k in ("eps", "gamma", "delta"):
            if k in q["target"]:
                q["target"][k] = float(q["target"][k]) * f
    return d


def live_factor(wid):
    """Smallest f in LIVE_FACTORS with B-FIX's modelled usage (dev model, registered durations) <= 100 s. B-FIX's plan
    depends only on targets and score ranges, never on outcomes (spec-based rule)."""
    for f in M.LIVE_FACTORS:
        tmp = SRC / "_live_rule"
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / f"{wid}.yaml").write_text(yaml.safe_dump(scale_targets(_doc(wid), f), sort_keys=False))
        L = E.load(wid, cand_dir=str(tmp.relative_to(ROOT)))
        t = E.bfix_time(L, M.SCEN)
        if t <= M.LIVE_BFIX_MAX_S:
            return f, t
    raise RuntimeError(f"{wid}: no factor fits")


def write_source(name, wid, dist_of, targets="reg"):
    """dist_of(cid, rec) -> relative path of the distribution file (.npy) for that circuit."""
    doc = _doc(wid)
    if targets == "live":
        doc = scale_targets(doc, M.LIVE[wid])
    tman = json.loads(TMAN.read_text())["circuits"] if TMAN.exists() else {}
    for cid, rec in doc["circuits"].items():
        rec["sim_file"] = dist_of(cid, rec)
        if cid in tman:
            rec["duration_s"] = float(tman[cid]["duration_s"])
    out = SRC / f"{name}_{targets}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{wid}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(out.relative_to(ROOT))


def sim_dist(cid, rec):
    return rec["sim_file"]


def pool_jobs(window=1, exclude_crossing=False):
    """Window-w HW1 jobs with raw files (ALL-RUNS-REPORTED: failed/cancelled jobs have none; jobs flagged as crossing a
    recalibration are dropped only in the split analysis)."""
    man = json.loads((ROOT / "qpu" / "HW1_manifest.json").read_text())
    pre = M_POOL_PREFIX[window]
    jobs = [r for lab, r in sorted(man["jobs"].items()) if lab.startswith(pre) and r.get("raw_file")]
    if exclude_crossing:
        jobs = [r for r in jobs if r.get("window_key_after", r["window_key"]) == r["window_key"]]
    return jobs


M_POOL_PREFIX = {1: "P", 2: "L"}


def pool_shots(jobs):
    """{cid: [array of outcomes per job, in returned order]} from the raw files (sha256 checked)."""
    out = {}
    for r in jobs:
        raw = ROOT / r["raw_file"].replace("\\", "/")  # manifests written on Windows
        if hashlib.sha256(raw.read_bytes()).hexdigest() != r["raw_sha256"]:
            raise RuntimeError(f"raw file {raw} differs from its recorded sha256")
        z = np.load(raw)
        for i, cid in enumerate(z["cids"]):
            out.setdefault(str(cid), []).append(z[f"pub{i}"])
    return out


def write_empirical(shots_by_cid, tag, k_of):
    d = ROOT / "derived" / "pool" / tag
    d.mkdir(parents=True, exist_ok=True)
    for cid, arrs in shots_by_cid.items():
        x = np.concatenate(arrs)
        p = np.bincount(x, minlength=2 ** k_of[cid]).astype(float)
        np.save(d / f"{cid}.npy", p / p.sum())
    return d


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sim", "pool", "live-rule"])
    ap.add_argument("--workloads", nargs="*", default=M.SPLIT_HELD_OUT)
    ap.add_argument("--exclude-crossing", action="store_true")
    a = ap.parse_args()
    if a.what != "live-rule":  #; live-rule is spec-based (B-FIX's plan ignores outcomes), registered in prereg §1
        from shotstop.m1_coverage import guard
        #: `pool` reads every window-1 job, i.e. the held-out circuits' shots, whatever --workloads says
        guard(M.SPLIT_HELD_OUT if a.what == "pool" else a.workloads)
    if a.what == "live-rule":
        for wid in a.workloads:
            f, t = live_factor(wid)
            print(wid, "f", f, "B-FIX %.0f s" % t, "registered" if M.LIVE.get(wid) == f else "")
        return
    if a.what == "sim":
        for wid in a.workloads:
            write_source("SIM", wid, sim_dist)
            if wid in M.LIVE:
                write_source("SIM", wid, sim_dist, "live")
        print("SIM sources written for", a.workloads)
        return
    jobs = pool_jobs(1, a.exclude_crossing)
    sh = pool_shots(jobs)
    k_of = {cid: int(r["n_measured"]) for cid, r in json.loads(TMAN.read_text())["circuits"].items()}
    tag = "w1x" if a.exclude_crossing else "w1"
    write_empirical(sh, tag, k_of)
    name = "POOLx" if a.exclude_crossing else "POOL"
    for wid in a.workloads:
        write_source(name, wid, lambda cid, rec: f"derived/pool/{tag}/{cid}.npy")
        if wid in M.LIVE:
            write_source(name, wid, lambda cid, rec: f"derived/pool/{tag}/{cid}.npy", "live")
    for j, r in enumerate(jobs, 1):  # per-job references for the ORDER check
        write_empirical(pool_shots([r]), f"ref{j}", k_of)
        for wid in a.workloads:
            write_source(f"REF{j}", wid, lambda cid, rec, j=j: f"derived/pool/ref{j}/{cid}.npy")
    print(name, "sources written from", len(jobs), "jobs:", [r["label"] for r in jobs])


if __name__ == "__main__":
    main()
