"""K3 diagnosis for the HW1 window-1 pool (held-out W04 W06 W09 W12; recorded hardware shots, no new QPU use).

How large is the between-job drift that the A1 checks detected, in units of each query's registered target?
For every query, the per-job value of its functional (from the job's own empirical distribution, the REFj sources)
is compared with the pooled value (POOL source). Tolerance: eps (MEAN, WSUM, MARG cells), gamma (TOPK support
probabilities), delta (THR). Reports max_j |q_j - q_pool| / tol and the job sequence, for registered and live targets.

    python derisk/diag_k3_w1.py  ->  derisk/results/K3_w1_diag.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402

WIDS = M.SPLIT_HELD_OUT
JOBS = 5


def tol_of(q):
    t = q.target
    return float(t.get("eps", t.get("gamma", t.get("delta"))))


def vec(x):
    return np.atleast_1d(np.asarray(x, dtype=float))


def main():
    man = json.loads((ROOT / "qpu" / "HW1_manifest.json").read_text())["jobs"]
    out = {"label": "HW1 window-1 pool, recorded hardware shots (no new QPU use); K3 diagnosis",
           "jobs": {k: {"submitted_utc": v.get("submitted_utc"), "calib_snapshot": v.get("calib_snapshot"),
                        "window_key": v.get("window_key"), "window_key_after": v.get("window_key_after")}
                    for k, v in man.items() if k.startswith("P")},
           "per_wid": {}}
    for targets in ("reg", "live"):
        for w in WIDS:
            if targets == "live" and w not in M.LIVE:
                continue
            Lp = E.load(w, cand_dir=f"derived/m1src/POOL_{targets}")
            Lj = [E.load(w, cand_dir=f"derived/m1src/REF{j}_reg") for j in range(1, JOBS + 1)]
            rows = []
            for q in Lp.W.queries:
                tol = tol_of(q)
                if targets == "live":
                    tol = tol  # Lp carries the live-scaled targets
                pv = vec(Lp.truth[q.qid])
                jv = [vec(L.truth[q.qid]) for L in Lj]
                if any(len(v) != len(pv) for v in jv):
                    rows.append({"qid": q.qid, "type": q.qtype, "skipped": "support differs between jobs"})
                    continue
                dev = [float(np.max(np.abs(v - pv))) / tol for v in jv]
                rows.append({"qid": q.qid, "type": q.qtype, "circuits": q.circuits, "tol": tol,
                             "max_dev_over_tol": max(dev), "per_job_dev_over_tol": [round(d, 3) for d in dev],
                             "per_job_value": [[round(float(x), 5) for x in v[:4]] for v in jv],
                             "pooled_value": [round(float(x), 5) for x in pv[:4]]})
            md = [r["max_dev_over_tol"] for r in rows if "max_dev_over_tol" in r]
            out["per_wid"][f"{w}_{targets}"] = {
                "queries": rows, "n_queries": len(rows),
                "n_dev_over_0.5": sum(d > 0.5 for d in md), "n_dev_over_1": sum(d > 1.0 for d in md),
                "median_max_dev_over_tol": float(np.median(md)) if md else None,
                "max_max_dev_over_tol": float(np.max(md)) if md else None}
            r = out["per_wid"][f"{w}_{targets}"]
            print(w, targets, "queries", len(rows), "median max|q_j-q|/tol %.3f" % r["median_max_dev_over_tol"],
                  "max %.3f" % r["max_max_dev_over_tol"], ">0.5:", r["n_dev_over_0.5"], ">1:", r["n_dev_over_1"],
                  flush=True)
            for row in sorted(rows, key=lambda x: -x.get("max_dev_over_tol", 0))[:3]:
                print("   ", row["qid"], row["type"], row.get("per_job_dev_over_tol"), "value", row.get("per_job_value"),
                      "pooled", row.get("pooled_value"))
    (ROOT / "derisk" / "results" / "K3_w1_diag.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
