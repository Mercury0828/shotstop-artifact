"""Venue prompt #1, lens 4: recompute the paper's headline time ratios from the raw per-replication records,
independently of the registered runners' summary code, and add 95% workload-bootstrap intervals (lens 3).

    .venv/Scripts/python.exe -X utf8 derisk/selfcheck_headline.py
Reads results/CONF_A6.json, CONF_A6b.json, CONF_A6bX.json, CONF_R.json. Writes results/SELFCHECK_headline.json.
Ratio convention (as registered): per workload, median over replications of the paired ratio P_r / SS_r (B-FIX is
deterministic: B-FIX / SS_r); headline = median over the 18 workloads. Second method: ratio of per-workload medians.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
B = 20000
rng = np.random.default_rng(20261126)


def paired(num, den):
    num = np.asarray(num, float) if np.ndim(num) else np.full(len(den), float(num))
    return float(np.median(num / np.asarray(den, float)))


def ratio_of_medians(num, den):
    return float(np.median(num) / np.median(den)) if np.ndim(num) else float(num) / float(np.median(den))


def boot(vals):
    v = np.asarray(vals, float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = np.median(v[idx], axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def block(per_wid, getter, policies):
    out = {}
    for p in policies:
        pr = [paired(*getter(per_wid[w], p)) for w in per_wid]
        rm = [ratio_of_medians(*getter(per_wid[w], p)) for w in per_wid]
        out[p] = {"median_paired": float(np.median(pr)), "ci95_workload_bootstrap": boot(pr),
                  "median_ratio_of_medians": float(np.median(rm)), "min": float(min(pr)), "max": float(max(pr)),
                  "n_workloads": len(pr)}
    return out


def main():
    res = {}
    a6 = json.loads((R / "CONF_A6.json").read_text())["per_wid"]
    res["CONF_A6 W21-W38"] = block(
        a6, lambda r, p: (r["B-FIX"] if p == "B-FIX" else r["times"][p], r["times"]["SHOTSTOP-A6"]),
        ["B-FIX", "B-INDEP-A6", "B-2STAGE-A5", "SHOTSTOP", "B-STAB"])
    a6b = json.loads((R / "CONF_A6b.json").read_text())["per_wid"]
    res["CONF_A6b W39-W56"] = block(
        a6b, lambda r, p: (r["B-FIX"] if p == "B-FIX" else r["times"][p], r["times"]["SHOTSTOP-A6"]),
        ["B-FIX", "B-INDEP-A6", "B-2STAGE-A5"])
    ax = json.loads((R / "CONF_A6bX.json").read_text())["per_wid"]
    res["CONF_A6bX W39-W56"] = block(
        ax, lambda r, p: (r[p]["times"], r["SHOTSTOP-A6"]["times"]),
        ["B-PA", "B-AEQUO", "B-SHARE-A6", "B-SHARE-C-A6", "B-STAB", "B-PEEK", "B-DEF"])
    cr = json.loads((R / "CONF_R.json").read_text())["per_wid"]
    k0 = next(iter(cr))
    res["CONF_R keys"] = sorted(cr[k0])[:40]
    (R / "SELFCHECK_headline.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict):
            print(k)
            for p, s in v.items():
                print(f"  {p:14s} paired {s['median_paired']:8.3f}  CI {s['ci95_workload_bootstrap'][0]:.3f}-"
                      f"{s['ci95_workload_bootstrap'][1]:.3f}  ratio-of-medians {s['median_ratio_of_medians']:8.3f}"
                      f"  range {s['min']:.2f}-{s['max']:.2f}")
        else:
            print(k, v)


if __name__ == "__main__":
    main()
