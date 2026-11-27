"""CONF-R development step (owner #44): rounds vs QPU time of blind geometric batching on development set D.
SIMULATION (SIM truth, dev usage model).   python shotstop/m1_dev_geo.py  ->  derisk/results/M1_GEO_dev.json

Policies on the A5 step-1 streams of D: SHOTSTOP-A6 (frozen), B-SHARE-A6 (registered need-capped doubling, single-group
packing), B-GEO-g (shared shots, A6 family, SHOTSTOP's packing, every open circuit's total grows x g per round,
blind to the predicted need), g in {1.5, 2, 3, 4, 6, 8, 16} x pilot in {512, 2048, 8192}
(round 2 after CODE-R R1: B-GEO now grows every circuit an open query reads; round 1 file M1_GEO_dev.json).  Exploration only: it chooses nothing in SHOTSTOP.
"""
from __future__ import annotations

import ctypes
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_tune_a5 as T5  # noqa: E402
from shotstop import ueb as U  # noqa: E402

GS = [1.5, 2, 3, 4, 6, 8, 16]
PILOTS = [512, 2048, 8192]
OUT = ROOT / "derisk" / "results" / "M1_GEO_dev2.json"  # round 2 (CODE-R R1): broader grid, fixed B-GEO


def policies(L):
    share = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
    geo = {k: v for k, v in M.SHOTSTOP.items() if k not in ("terminal", "rho", "lam_t", "growth")}
    ps = {"SHOTSTOP-A6": lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=4.0),
          "B-SHARE-A6": lambda: A5.run_a5(L, None, **share, rule="log", term=None, pack_mode="single")}
    for g in GS:
        for p in PILOTS:
            ps[f"B-GEO-{g:g}-p{p}"] = (lambda g=g, p=p: A5.run_a5(L, None, **{**geo, "pilot": p}, growth=("geo", float(g)),
                                                                   rule="log", term=None))
    return ps


def main(reps=20):
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0
    out = {"label": "CONF-R development: D, SIM truth, dev usage model, simulation; exploration", "reps": reps,
           "per_wid": {}}
    t0 = time.time()
    for w in T5.DEV:
        L = T5.load(w)
        row = {}
        with U.family():
            for n, fn in policies(L).items():
                ts, rs, cv = [], [], 0
                for i in range(reps):
                    r = T5.run_on(L, w, i, fn)
                    ts.append(float(r["time"]))
                    rs.append(int(r["rounds"]))
                    cv += T5.joint(r)
                row[n] = {"times": ts, "rounds": rs, "coverage": cv / reps}
        ss = np.array(row["SHOTSTOP-A6"]["times"])
        for n in row:
            row[n]["ratio_median"] = float(np.median(np.array(row[n]["times"]) / ss))
            row[n]["median_rounds"] = float(np.median(row[n]["rounds"]))
        out["per_wid"][w] = row
        print(w, " ".join(f"{n} {row[n]['ratio_median']:.2f}/{row[n]['median_rounds']:g}r" for n in row),
              "(%.0f s)" % (time.time() - t0), flush=True)
        OUT.write_text(json.dumps(out, indent=1))
    names = list(out["per_wid"][T5.DEV[0]])
    out["summary"] = {n: {"ratio_fam_median": T5.fam_median({w: out["per_wid"][w][n]["ratio_median"] for w in T5.DEV}),
                          "rounds_fam_median": T5.fam_median({w: out["per_wid"][w][n]["median_rounds"] for w in T5.DEV}),
                          "ratio_min": min(out["per_wid"][w][n]["ratio_median"] for w in T5.DEV),
                          "min_coverage": min(out["per_wid"][w][n]["coverage"] for w in T5.DEV)} for n in names}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
