"""Registration HW2-LIVE (prereg/M1.md): analysis of the HW2 live runs. Real ibm_cleveland shots.

    .venv/Scripts/python.exe -X utf8 live/hw2_analyze.py   ->  results/HW2_LIVE.json

H-f: for every SHOTSTOP-A6 answer, a reference region from the co-located reference PUBs of the jobs inside its
version (per job and item: two-sided Maurer-Pontil interval at beta_ref = 0.05 split over all (job, item) pairs of
the run; combined with the version's per-job shot weights; within-job i.i.d. model stated, not proved); answers
classified certified success / certified miss / unresolved (HW-REF's rules). Usage: measured vs modelled submitted
usage per job and run.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
from shotstop import hw_ref as HR  # noqa: E402
import hw_live as HL  # noqa: E402

BETA_REF = 0.05


def analyze_run(o, L):
    jobs = {j["label"]: j for j in o["jobs"]}
    jl = sorted(jobs)
    jidx = {lab: i for i, lab in enumerate(jl)}
    its = HR.items(L, L.W)
    # per-circuit job label of every consumed shot position, from the batches (controller stream order)
    jobs_of = {c: np.concatenate([np.full(n, jidx[lab]) for n, lab in bl]) for c, bl in o["batches"].items()}
    # reference PUBs per (job, circuit): counts over atoms
    ref_counts = {}
    for lab, j in jobs.items():
        raw = ROOT / j["raw_file"].replace("\\", "/")
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == j["raw_sha256"], raw
        z = np.load(raw)
        for i, (role, c, _) in enumerate(j["order"]):
            if role == "ref":
                a = L.atoms[c].atom_of[z[f"pub{i}"]]
                ref_counts[(jidx[lab], c)] = ref_counts.get((jidx[lab], c), 0) + np.bincount(
                    a, minlength=len(L.atoms[c].probs)).astype(float)
    pairs = [(jj, c, it) for (jj, c) in ref_counts for it in its.get(c, [])]
    d = BETA_REF / max(len(pairs), 1)
    ref = {}
    for jj, c, it in pairs:
        cnt = ref_counts[(jj, c)]
        v = HR.item_vals(L.atoms[c], it)
        nr = cnt.sum()
        m = float(cnt @ v) / nr
        var_u = max(float(cnt @ (v * v)) / nr - m * m, 0.0) * nr / (nr - 1)
        h = float(HR.mp_half(m, var_u, nr, d))
        ref.setdefault(c, {})[(jj, it)] = (max(m - h, 0.0), min(m + h, 1.0))
    HR.JOBS = len(jl)
    for c in ref:  # a job without a reference PUB of c contributes no shots of c to any version (checked)
        for jj in range(len(jl)):
            for it in its.get(c, []):
                ref[c].setdefault((jj, it), (0.0, 1.0))
    qs = {q.qid: q for q in L.W.queries}
    cls = {}
    for qid, v in o["versions"].items():
        rec = {"certified": v["c"], "prefix": v["n"], "lo": v.get("lo"), "hi": v.get("hi"),
               "topk_set": v.get("set", [])}
        cls[qid] = HR.classify(qs[qid], rec, L, jobs_of, ref)
    return cls


def main():
    out = {"label": "HW2-LIVE analysis: real ibm_cleveland shots, live targets, within-job i.i.d. model (stated)",
           "runs": {}}
    rels = []
    for f in sorted((ROOT / "qpu" / "HW2_runs").glob("*.json")):
        o = json.loads(f.read_text())
        jobs = o["jobs"]
        meas, mod = o["measured_usage_s"], o["modelled_usage_submitted_s"]
        row = {"policy": o["policy"], "wid": o["wid"], "certified": o["certified"], "n_queries": o["n_queries"],
               "rounds": o["rounds"], "modelled_controller_s": o["modelled_usage_controller_s"],
               "modelled_submitted_s": mod, "measured_s": meas, "usage_pending": o["usage_pending_jobs"],
               "rel_usage_error": (meas - mod) / mod if mod else None,
               "per_job_usage": [(j["label"], j["estimate_s"], j["usage_s"]) for j in jobs],
               "wall_clock": [jobs[0]["timestamps"].get("running"), jobs[-1]["timestamps"].get("finished")],
               "window_keys": sorted({j["window_key"] for j in jobs} | {j.get("window_key_after") for j in jobs})}
        if o["k_ref"] > 0:
            L = HL.live_source(o["wid"])
            cls = analyze_run(o, L)
            row["classes"] = cls
            row["counts"] = {k: sum(1 for x in cls.values() if x == k) for k in ("success", "miss", "unresolved")}
            row["any_miss"] = any(x == "miss" for x in cls.values())
        out["runs"][o["run"]] = row
        rels.append(abs(row["rel_usage_error"]))
        print(o["run"], row.get("counts"), "usage modelled %.1f measured %.1f" % (mod, meas), flush=True)
    ss = [r for r in out["runs"].values() if r["policy"] == "SS-A6"]
    out["H-f"] = {"runs_with_miss": sum(r["any_miss"] for r in ss), "runs": len(ss),
                  "holds": sum(r["any_miss"] for r in ss) <= 1 and len(ss) == 6}
    out["usage_check"] = {"median_abs_rel_error": float(np.median(rels)) if rels else None, "runs": len(rels),
                          "holds": (len(rels) == 7 and float(np.median(rels)) <= 0.10)}
    (ROOT / "results" / "HW2_LIVE.json").write_text(json.dumps(out, indent=1, default=str))
    print("H-f", out["H-f"], "usage", out["usage_check"], flush=True)


if __name__ == "__main__":
    main()
