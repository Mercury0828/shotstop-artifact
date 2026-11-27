"""M1a repair #3 tuning (ledger/L2_ctrl.md, registered 2026-11-23; grid amended before the full run): rho in
{0.25, 0.5, 0.75} x lam_t in {1, 2} x pilot in {512, 1024},
TRAINING workloads only, 20 replications, dev scenario (HW0 fit). Criterion: median over training of B-FIX/SS,
tie-break B-2STAGE/SS. Output: derisk/results/M1a_r3_tune.json. Seeds tag "M1a-r3-tune"."""
from __future__ import annotations

import itertools
import json
import pathlib
import sys
import zlib

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E  # noqa: E402
from shotstop import workload as WL  # noqa: E402

E.TOPK_FAMILY = "eb"
WL.TOPK_FULL_MAX_QUBITS = 12
E.CAND_DIR = "workloads/m1"
ROOT = pathlib.Path(__file__).resolve().parents[1]
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 20
h32 = lambda s: zlib.crc32(s.encode()) & 0xFFFFFFFF  # noqa: E731


def rng_for(wid, sched, i):
    return np.random.default_rng(np.random.SeedSequence([20261122, h32("M1a-r3-tune"), h32(wid), h32("SIM"), h32(sched), int(i)]))


def tune_ss():
    split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
    scen = E.SCENARIOS["dev"]
    out = {}
    base = {}
    for wid in split["training"]:
        L = E.load(wid)
        b2 = []
        for i in range(REPS):
            p1, p2 = E.b2stage_shots(L, rng_for(wid, "B-2STAGE", i))
            b2.append(E.plan_time(p1, L, scen) + E.plan_time(p2, L, scen))
        base[wid] = {"BFIX": E.bfix_time(L, scen), "B2": b2}
        r0 = [E.run_adaptive(L, rng_for(wid, "SS-r2", i), scen=scen, growth="cost", kappa=3.0)["time"] for i in range(REPS)]
        base[wid]["SS_r2"] = r0
    configs = [("r2", None, None, None)] + [("r3", rho, lam, pil) for rho, lam, pil in itertools.product([0.25, 0.5, 0.75], [1.0, 2.0], [512, 1024])]
    for name, rho, lam, pil in configs:
        rows = {}
        for wid in split["training"]:
            L = E.load(wid)
            if name == "r2":
                ts, cov = base[wid]["SS_r2"], None
            else:
                ts, cv = [], 0
                for i in range(REPS):
                    r = E.run_adaptive(L, rng_for(wid, f"SS-{rho}-{lam}-{pil}", i), scen=scen, growth="cost", kappa=3.0,
                                       terminal=True, rho=rho, lam_t=lam, pilot=pil)
                    ts.append(r["time"])
                    cv += all(c for _, c in r["reports"].values())
                cov = cv / REPS
            ts = np.array(ts)
            rows[wid] = {"SS_med": float(np.median(ts)), "BFIX/SS": float(np.median(base[wid]["BFIX"] / ts)),
                         "B2/SS": float(np.median(np.array(base[wid]["B2"]) / ts)), "cov": cov}
        key = f"{name}" if rho is None else f"rho={rho},lam={lam},pilot={pil}"
        out[key] = {"per_wid": rows, "med_BFIX/SS": float(np.median([r["BFIX/SS"] for r in rows.values()])),
                    "med_B2/SS": float(np.median([r["B2/SS"] for r in rows.values()]))}
        print(key, round(out[key]["med_BFIX/SS"], 2), round(out[key]["med_B2/SS"], 2),
              {w: (round(r["BFIX/SS"], 2), round(r["B2/SS"], 2), r["cov"]) for w, r in rows.items()}, flush=True)
    (ROOT / "derisk" / "results" / "M1a_r3_tune.json").write_text(json.dumps(out, indent=1))


def tune_indep(reps=20):
    """Fairness: B-INDEP picks its own stopping configuration on TRAINING (lowest median over training of its median
    time), among no terminal stage (pilot 512, repair #2) and the terminal stage with pilot 512 / 1024 at rho 0.75,
    lam_t 1. Output derisk/results/M1a_r3_tune_indep.json."""
    split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
    scen = E.SCENARIOS["dev"]
    cfgs = {"noterm-512": {}, "term-512": {"terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 512},
            "term-1024": {"terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 1024},
            "term-2048": {"terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 2048}}
    out = {}
    for name, kw in cfgs.items():
        per = {}
        for wid in split["training"]:
            L = E.load(wid)
            per[wid] = float(np.median([E.run_indep(L, rng_for(wid, f"INDEP-{name}", i), scen=scen, growth="cost",
                                                    kappa=3.0, **kw)["time"] for i in range(reps)]))
        out[name] = {"per_wid": per}
        print(name, per, flush=True)
    # relative to the first config per workload, median over training (scale-free)
    for name in cfgs:
        out[name]["med_rel_to_noterm"] = float(np.median([out[name]["per_wid"][w] / out["noterm-512"]["per_wid"][w] for w in split["training"]]))
    out["chosen"] = min(cfgs, key=lambda n: out[n]["med_rel_to_noterm"])
    (ROOT / "derisk" / "results" / "M1a_r3_tune_indep.json").write_text(json.dumps(out, indent=1))
    print("chosen", out["chosen"], {n: out[n]["med_rel_to_noterm"] for n in cfgs})


if __name__ == "__main__":
    tune_indep(REPS) if "--indep" in sys.argv else tune_ss()
