"""M1a repair #1: joint coverage of the repaired family set (TOPK per-outcome EB) on training workloads, M1 targets.
Same harness as D1 (shotstop/d1_run.py), 2,000 replications per cell; output runs/M1a_r1_cov/."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import yaml  # noqa: E402
from shotstop import d1_run as D, engine as E, workload as WL  # noqa: E402
E.TOPK_FAMILY = "eb"; WL.TOPK_FULL_MAX_QUBITS = 12; E.CAND_DIR = "workloads/m1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "r1"
if TAG == "r3":  # repair #3 configuration (frozen after training tuning), device usage model
    D.RUN_KW = {"scen": E.SCENARIOS["dev"], "growth": "cost", "kappa": 3.0, "terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 2048}
    D.BUDGET_SCEN = "dev"
D.OUT = ROOT / "runs" / f"M1a_{TAG}_cov"; D.OUT.mkdir(parents=True, exist_ok=True)
split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
res = []
for wid in split["training"]:
    for sched in ["ctrl", "random", "ctrl_budget"]:
        r = D.cell_workload(wid, sched, "eb", False)
        res.append(r)
        print(r["cell"], r["coverage"], r["wilson95"], r["misses_by_type"], flush=True)
(ROOT / "derisk" / "results" / f"M1a_{TAG}_coverage.json").write_text(json.dumps(res, indent=1))
