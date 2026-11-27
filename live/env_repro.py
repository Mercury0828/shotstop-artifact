"""Reproducibility check of the 2026-11-25 runs under the pinned .venv (ENVIRONMENT.md "Interpreter deviation").
Re-runs fixed subsets with the registered seeds and compares the stored numbers exactly.

    .venv/Scripts/python.exe -X utf8 live/env_repro.py   ->  derisk/results/ENV_repro.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import drift_eval as DE  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_conf_a6 as C6  # noqa: E402
from shotstop import m1_conf_a6b as C6b  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_tune_a5 as T5  # noqa: E402
from shotstop import ueb as U  # noqa: E402

R = ROOT / "results"
D = ROOT / "derisk" / "results"


def main():
    U.MODE, U.LO_MULT = "mix", 4.0
    out = {"python": sys.version.split()[0], "numpy": np.__version__, "checks": {}}

    # 1. A7 step: W01, m = 4, 50 replications (times)
    a7 = json.loads((D / "M1_A7_dev.json").read_text())["per_wid"]["W01"]["4"]["times"]
    L = T5.load("W01")
    with U.family():
        ts = [T5.run_on(L, "W01", i, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=4.0))
              ["time"] for i in range(50)]
    out["checks"]["A7 W01 m=4 times (50)"] = ts == a7

    # 2. CONF-A6: W21, the first 20 paired SHOTSTOP-A6 unbudgeted replications and 20 B-INDEP-A6 ones
    c6 = json.loads((R / "CONF_A6.json").read_text())["per_wid"]["W21"]
    L = E.load("W21", cand_dir=C6.S.write_source("SIM", "W21", C6.S.sim_dist))
    ss = []
    for i in range(20):
        with C6.streams(L, "W21", i):
            ss.append(C6.ss_a6(L, 4.0)[0]["time"])
    bi = [C6.bindep_a6(L, "W21", i, 4.0)[0]["time"] for i in range(20)]
    out["checks"]["CONF-A6 W21 SS-A6 times (20)"] = ss == c6["times"]["SHOTSTOP-A6"][:20]
    out["checks"]["CONF-A6 W21 B-INDEP-A6 times (20)"] = bi == c6["times"]["B-INDEP-A6"][:20]

    # 3. CONF-A6b: W39, calibration (first 20) and the beta = 0.5 evaluation (first 50 paired replications)
    anc = json.loads((R / "CONF_A6b_anchors.json").read_text())["per_wid"]["W39"]
    ev = json.loads((R / "CONF_A6b.json").read_text())["per_wid"]["W39"]["curve"]["0.5"]
    L = C6b.load("W39")
    cal = [C6b.indep(L, "W39", "CAL", j)[0]["time"] for j in range(20)]
    out["checks"]["CONF-A6b W39 calibration times (20)"] = cal == anc["times"][:20]
    cap = anc["budgets"]["0.5"]
    sc = [C6b.ncert(C6b.ss(L, "W39", "EVAL", r, cap)[0]) for r in range(50)]
    ic = [C6b.ncert(C6b.indep(L, "W39", "EVAL", r, cap)[0]) for r in range(50)]
    out["checks"]["CONF-A6b W39 beta0.5 certified SS (50)"] = sc == ev["ss_cert"][:50]
    out["checks"]["CONF-A6b W39 beta0.5 certified B-INDEP (50)"] = ic == ev["in_cert"][:50]

    # 4. E-DRIFT HW surrogate: W12 abrupt, A-NOTERM-R1 and A-NOTERM-A6, 50 replications (misses, times)
    hw = json.loads((R / "E_DRIFT_hw.json").read_text())
    L = E.load("W12", cand_dir="derived/m1src/POOL_reg")
    st = DE.hw_states(L)
    rows = {p: [DE.run_policy(p, L, "W12", "hw", "abrupt", i, st) for i in range(50)] for p in ("A-NOTERM-A6",
                                                                                                 "A-NOTERM-R1")}
    vers = {}
    import gzip
    with gzip.open(R / "E_DRIFT_hw_versions.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            x = json.loads(line)
            if x["cell"] in ("W12|abrupt|A-NOTERM-A6", "W12|abrupt|A-NOTERM-R1") and x["rep"] < 50:
                vers[(x["cell"], x["rep"])] = x["v"]
    for p in rows:
        same = all(rows[p][i]["versions"] == vers[(f"W12|abrupt|{p}", i)] for i in range(50))
        out["checks"][f"E-DRIFT W12 abrupt {p} version records (50)"] = same
    out["all_equal"] = all(out["checks"].values())
    (D / "ENV_repro.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
