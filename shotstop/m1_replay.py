"""M1 H-b / H-c replay (prereg/M1.md §5, §7): every registered policy on the same workload, truth source and targets.

Per cell (source x targets x workload): M1_config.REPS_REPLAY replications of each policy (seeds per prereg §5, item
"M1-replay"), modelled usage under the frozen dev model (labelled "model usage, replay"), shots, jobs, joint coverage
and certified counts; budget runs at 1/2 x B-FIX's modelled usage for SHOTSTOP and B-INDEP (H-c). Resumable per cell
(runs/M1/replay/). Summary:
- H-b: per workload the median over replications of policy/SHOTSTOP (paired by replication index), then the median
  over workloads; 95 % percentile bootstrap interval resampling workloads and, within each, replications
  (M1_config.N_BOOT draws). Holds if B-FIX/SS >= 2 and B-INDEP/SS >= 1.3.
- H-c: per workload mean certified(SHOTSTOP, budget) / mean certified(B-INDEP, budget), median over workloads >= 1.25.
- A policy whose joint coverage point estimate is < 1 - alpha - 0.01 is flagged "invalid at target": its cheaper time
  never counts as a win.
Held-out workloads are refused until prereg/M1.md is frozen and while any registered policy is unimplemented.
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
from shotstop.m1_coverage import fingerprint, guard, load_cached  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "M1" / "replay"
H_B = {"B-FIX/SS": 2.0, "B-INDEP/SS": 1.3}
H_C = 1.25
DETERMINISTIC = {"B-FIX"}  # no randomness: one evaluation, repeated


def cell(src_dir, source, targets, wid, reps, policies):
    path = OUT / f"{source}_{targets}" / f"{wid}.json"
    fp = fingerprint(src_dir, wid, reps)
    res = load_cached(path, fp) or {"source": source, "targets": targets, "wid": wid, "reps": reps, "policies": {},
                                    "fingerprint": fp}
    todo = [p for p in policies if p not in res["policies"]]
    if not todo and "budget" in res:
        return res
    L = E.load(wid, cand_dir=src_dir)
    for name in todo:
        f, t0 = M.POLICIES[name], time.time()
        rows = {"time": [], "shots": [], "covered": [], "certified": []}
        if name in DETERMINISTIC:
            r = f(L, None)
            for _ in range(reps):
                rows["time"].append(r["time"]); rows["shots"].append(r["shots"])
        else:
            for i in range(reps):
                r = f(L, M.rng_for("M1-replay", wid, f"{source}_{targets}", name, i))
                rows["time"].append(r["time"]); rows["shots"].append(r["shots"])
                if r.get("reports") is not None:
                    rows["covered"].append(bool(all(c for _, c in r["reports"].values())))
                    rows["certified"].append(int(sum(c for c, _ in r["reports"].values())))
        rows["seconds"] = time.time() - t0
        res["policies"][name] = rows
        print(wid, name, "median time %.1f s" % np.median(rows["time"]),
              ("cov %.3f" % np.mean(rows["covered"])) if rows["covered"] else "", flush=True)
        _save(path, res)
    if "budget" not in res:
        b = 0.5 * E.bfix_time(L, M.SCEN)
        res["budget"] = {"budget_s": b}
        for name in ("SHOTSTOP", "B-INDEP"):
            cert, cov = [], []
            for i in range(reps):
                r = M.POLICIES[name](L, M.rng_for("M1-replay", wid, f"{source}_{targets}", f"{name}/budget", i), b)
                cert.append(int(sum(c for c, _ in r["reports"].values())))
                cov.append(bool(all(c for _, c in r["reports"].values())))
            res["budget"][name] = {"certified": cert, "covered": cov}
        _save(path, res)
    return res


def _save(path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(path)


def ratio_reps(cellres, name):
    ss = np.array(cellres["policies"]["SHOTSTOP"]["time"])
    return np.array(cellres["policies"][name]["time"]) / ss


def summarize(cells, policies, rng):
    out = {"model_usage_replay": True, "per_workload": {}, "H_b": {}, "H_c": {}, "invalid_at_target": {}}
    others = [p for p in policies if p != "SHOTSTOP"]
    for c in cells:
        w = out["per_workload"][c["wid"]] = {}
        for p in others:
            w[f"{p}/SS"] = float(np.median(ratio_reps(c, p)))
        for p in policies:
            cv = c["policies"][p]["covered"]
            if cv:
                w[f"cov[{p}]"] = float(np.mean(cv))
                if np.mean(cv) < 1 - M.ALPHA - 0.01:
                    out["invalid_at_target"].setdefault(p, []).append(c["wid"])
        bs, bi = c["budget"]["SHOTSTOP"]["certified"], c["budget"]["B-INDEP"]["certified"]
        w["H_c_ratio"] = float(np.mean(bs) / max(np.mean(bi), 1e-12))
        for p in ("SHOTSTOP", "B-INDEP"):  # R1 finding 2: budget-run coverage (every returned interval, guide H-c)
            cvb = float(np.mean(c["budget"][p]["covered"]))
            w[f"cov[{p}/budget]"] = cvb
            if cvb < 1 - M.ALPHA - 0.01:
                out["invalid_at_target"].setdefault(f"{p}/budget", []).append(c["wid"])
    for p in others:
        key = f"{p}/SS"
        point = float(np.median([out["per_workload"][c["wid"]][key] for c in cells]))
        boots = []
        for _ in range(M.N_BOOT):
            ws = rng.integers(len(cells), size=len(cells))
            meds = []
            for j in ws:
                r = ratio_reps(cells[j], p)
                meds.append(np.median(r[rng.integers(len(r), size=len(r))]))
            boots.append(np.median(meds))
        ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        out["H_b"][key] = {"median_over_workloads": point, "boot95": ci}
        if key in H_B:
            out["H_b"][key]["threshold"] = H_B[key]
            # R1 finding 1: SHOTSTOP's own validity is required too
            out["H_b"][key]["holds"] = (point >= H_B[key] and p not in out["invalid_at_target"]
                                        and "SHOTSTOP" not in out["invalid_at_target"])
    hc = float(np.median([out["per_workload"][c["wid"]]["H_c_ratio"] for c in cells]))
    ss_budget_valid = "SHOTSTOP/budget" not in out["invalid_at_target"]
    out["H_c"] = {"median_ratio_certified_SS_over_INDEP": hc, "threshold": H_C, "SHOTSTOP_budget_valid": ss_budget_valid,
                  "holds": hc >= H_C and ss_budget_valid}
    out["SHOTSTOP_valid"] = "SHOTSTOP" not in out["invalid_at_target"] and ss_budget_valid
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="SIM")
    ap.add_argument("--targets", default="reg", choices=["reg", "live"])
    ap.add_argument("--workloads", nargs="*", default=M.SPLIT_HELD_OUT)
    ap.add_argument("--reps", type=int, default=M.REPS_REPLAY)
    ap.add_argument("--policies", nargs="*", default=None, help="default: all registered")
    ap.add_argument("--allow-missing", action="store_true", help="tests on training workloads only")
    ap.add_argument("--out-tag", default=None)
    a = ap.parse_args()
    guard(a.workloads, a.reps, M.REPS_REPLAY)
    missing = M.missing_policies()
    held = any(w in M.SPLIT_HELD_OUT for w in a.workloads)
    if missing and (held or not a.allow_missing):
        sys.exit(f"refusing: registered policies not implemented: {missing}")
    policies = a.policies or [p for p in M.POLICIES if M.POLICIES[p] is not None]
    if held and set(policies) != set(M.POLICIES):
        sys.exit("refusing: a held-out replay runs every registered policy")
    if "SHOTSTOP" not in policies or "B-INDEP" not in policies:
        sys.exit("SHOTSTOP and B-INDEP are required (ratios, H-c)")
    wids = [w for w in a.workloads if a.targets == "reg" or w in M.LIVE]
    cells = []
    for wid in wids:
        src_dir = f"derived/m1src/{a.source}_{a.targets}"
        if not (ROOT / src_dir / f"{wid}.yaml").exists():
            sys.exit(f"missing source {src_dir}/{wid}.yaml (run m1_sources.py first)")
        cells.append(cell(src_dir, a.source, a.targets, wid, a.reps, policies))
    summ = summarize(cells, policies, np.random.default_rng(np.random.SeedSequence([M.SEED, M.h32("M1-boot")])))
    tag = a.out_tag or f"M1_replay_{a.source}_{a.targets}"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("H_b", "H_c", "invalid_at_target")}, indent=1))


if __name__ == "__main__":
    main()
