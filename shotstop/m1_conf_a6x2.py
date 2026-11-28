"""Registration CONF-A6b-X addendum 2 (prereg/M1.md): B-PA-b2t on W39-W56 (descriptive). SIMULATION.

B-PA-b2t = Pontiveros-Adorna's library with beta 2 on every branch and the tight multi-term split. Paired by run index
with the SHOTSTOP-A6 times stored in results/CONF_A6bX.json (same cohort, same replications).

    python shotstop/m1_conf_a6x2.py  ->  results/CONF_A6bX2.json
"""
from __future__ import annotations

import ctypes
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import bpa  # noqa: E402
from shotstop import m1_conf_a6b as C6b  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import ueb as U  # noqa: E402

REPS = 50
NAME = "B-PA-b2t"
BASE = ROOT / "results" / "CONF_A6bX.json"
OUT = ROOT / "results" / "CONF_A6bX2.json"


def main():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BelowNormal
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0
    base = json.loads(BASE.read_text())["per_wid"]
    out = json.loads(OUT.read_text()) if OUT.exists() else {
        "label": "CONF-A6b-X addendum 2: B-PA-b2t on W39-W56, SIM, dev usage model, simulation, descriptive",
        "per_wid": {}}
    indep_kw = {k: v for k, v in M.INDEP.items() if k != "scen"}
    t0 = time.time()
    for w in C6b.WIDS:
        if w in out["per_wid"]:
            continue
        L = C6b.load(w)
        ts, cov = [], []
        for r in range(REPS):
            rng = M.rng_for("CONF-A6b-X", w, "SIM", NAME, r)
            res = bpa.run_bpa(L, rng, M.SCEN, beta=2.0, indep_kw=indep_kw, tight=True)
            ts.append(float(res["time"]))
            cov.append(all(c for _, c in res["reports"].values()))
        ss = np.array(base[w]["SHOTSTOP-A6"]["times"])
        ratio = float(np.median(np.array(ts) / ss))
        out["per_wid"][w] = {"times": ts, "coverage": float(np.mean(cov)), "ratio_median": ratio,
                             "ratio_median_bpa_b2": base[w]["ratio_median"]["B-PA-b2"]}
        print(w, f"{NAME} {ratio:.2f} (B-PA-b2 {base[w]['ratio_median']['B-PA-b2']:.2f}) cov {np.mean(cov):.2f}",
              "(%.0f s)" % (time.time() - t0), flush=True)
        OUT.write_text(json.dumps(out, indent=1))
    rs = [out["per_wid"][w]["ratio_median"] for w in C6b.WIDS]
    # 95% workload-bootstrap interval of the median, as derisk/selfcheck_headline.py (B = 20,000, seed 20261126)
    v = np.asarray(rs, float)
    bm = np.median(v[np.random.default_rng(20261126).integers(0, len(v), size=(20000, len(v)))], axis=1)
    out["summary"] = {"median_over_workloads": float(np.median(rs)),
                      "ci95_workload_bootstrap": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
                      "family_geo": float(math.exp(np.mean([np.mean([math.log(out["per_wid"][w]["ratio_median"])
                                                                     for w in ws]) for ws in C6b.FAM.values()]))),
                      "range": [float(min(rs)), float(max(rs))],
                      "min_coverage": float(min(out["per_wid"][w]["coverage"] for w in C6b.WIDS))}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
