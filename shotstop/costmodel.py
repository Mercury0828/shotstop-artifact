"""Usage model t_hat(job) = a_job + n_pubs * a_pub + m * sum_pubs s_c * beta  (guide §P4.6, one shot count m per job).

Fit by least squares on HW0 metering jobs only (completed jobs with final usage; cancelled jobs excluded from the fit and
reported). Usage is billed in whole seconds, so the fit also reports residuals against ceil(prediction).
Output: results/costmodel_hw0.json (frozen HW0 fit; never refitted on scored runs).
"""
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP_DELAY = 250e-6


def load_jobs():
    man = json.loads((ROOT / "qpu" / "HW0_manifest.json").read_text())
    rows = []
    for lab, r in man["jobs"].items():
        rows.append({"label": lab, "job_id": r.get("job_id"), "state": r.get("final_state"), "final": r.get("usage_final"),
                     "usage_s": r.get("usage_s"), "usage_ru": r.get("usage_ru"), "n_pubs": r["n_pubs"], "shots": r["shots"],
                     "dur": r["duration_s"], "purpose": r["purpose"], "estimate_s": r["estimate_s"]})
    return rows


def fit(rows):
    ok = [r for r in rows if r["final"] and r["usage_s"] is not None and "DONE" in str(r["state"]).upper() and r["purpose"] == "metering"]
    X = np.array([[1.0, r["n_pubs"], r["n_pubs"] * r["shots"] * (REP_DELAY + r["dur"])] for r in ok])
    y = np.array([r["usage_s"] for r in ok], dtype=float)
    yru = np.array([r["usage_ru"] * 60 for r in ok], dtype=float)
    res = {}
    for name, target in [("seconds", y), ("ru_seconds", yru)]:
        coef, *_ = np.linalg.lstsq(X, target, rcond=None)
        pred = X @ coef
        res[name] = {"a_job": coef[0], "a_pub": coef[1], "beta_shot": coef[2],
                     "rel_err": [float((p - t) / t) for p, t in zip(pred, target)],
                     "max_abs_rel_err": float(np.max(np.abs((pred - target) / target))) if len(ok) else None}
    reps = [r for r in rows if r["purpose"] == "repeat" and r["final"]]
    rep_u = [r["usage_s"] for r in reps]
    rep_ru = [r["usage_ru"] * 60 for r in reps]
    out = {"n_metering_jobs": len(ok), "fit": res, "repeats_seconds": rep_u, "repeats_ru_seconds": rep_ru,
           "repeat_spread_ru": (max(rep_ru) - min(rep_ru)) / np.mean(rep_ru) if len(rep_ru) >= 2 else None,
           "jobs": rows}
    return out


if __name__ == "__main__":
    o = fit(load_jobs())
    (ROOT / "results" / "costmodel_hw0.json").write_text(json.dumps(o, indent=1, default=float))
    print(json.dumps({k: v for k, v in o.items() if k != "jobs"}, indent=1, default=float))
