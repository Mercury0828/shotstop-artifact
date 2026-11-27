"""Registration CONF-A6b-X (prereg/M1.md): the remaining baselines on W39-W56 (descriptive). SIMULATION.

    python shotstop/m1_conf_a6x.py  ->  results/CONF_A6bX.json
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
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import m1_conf_a6b as C6b  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import ueb as U  # noqa: E402

REPS = 50
OUT = ROOT / "results" / "CONF_A6bX.json"


def streams(L, w, r):
    return A5.streams(L, lambda c: M.rng_for("CONF-A6b-X", w, "SIM", f"stream/{c}", r))


def pol_run(name, L, w, r):
    rng = M.rng_for("CONF-A6b-X", w, "SIM", name, r)
    with streams(L, w, r):
        if name == "SHOTSTOP-A6":
            with U.family():
                return A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=4.0)
        if name in ("B-SHARE-A6", "B-SHARE-C-A6"):
            kw = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
            with U.family():
                return A5.run_a5(L, None, **kw, rule="log", term=None,
                                 pack_mode="single" if name == "B-SHARE-A6" else "percircuit")
        return M.POLICIES[name](L, rng)


NAMES = ["SHOTSTOP-A6", "B-PA", "B-PA-b2", "B-AEQUO", "B-SHARE-A6", "B-SHARE-C-A6", "B-STAB", "B-PEEK", "B-DEF"]


def main():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0
    out = json.loads(OUT.read_text()) if OUT.exists() else {"label": "CONF-A6b-X: W39-W56, SIM, dev usage model, "
                                                                     "simulation, descriptive", "per_wid": {}}
    t0 = time.time()
    for w in C6b.WIDS:
        if w in out["per_wid"]:
            continue
        L = C6b.load(w)
        row = {}
        for name in NAMES:
            ts, cov = [], []
            for r in range(REPS):
                res = pol_run(name, L, w, r)
                ts.append(float(res["time"]))
                if res.get("reports") is not None:
                    cov.append(all(c for _, c in res["reports"].values()))
            row[name] = {"times": ts, "coverage": float(np.mean(cov)) if cov else None}
        ss = np.array(row["SHOTSTOP-A6"]["times"])
        row["ratio_median"] = {n: float(np.median(np.array(row[n]["times"]) / ss)) for n in NAMES[1:]}
        out["per_wid"][w] = row
        print(w, " ".join(f"{n} {row['ratio_median'][n]:.2f}" for n in NAMES[1:]),
              "cov", {n: row[n]["coverage"] for n in ("B-STAB", "B-PEEK", "B-DEF")}, "(%.0f s)" % (time.time() - t0),
              flush=True)
        OUT.write_text(json.dumps(out, indent=1))
    fam = C6b.FAM
    out["summary"] = {n: {"median_over_workloads": float(np.median([out["per_wid"][w]["ratio_median"][n] for w in C6b.WIDS])),
                          "family_geo": float(math.exp(np.mean([np.mean([math.log(max(out["per_wid"][w]["ratio_median"][n], 1e-12))
                                                                         for w in ws]) for ws in fam.values()]))),
                          "min_coverage": (min(out["per_wid"][w][n]["coverage"] for w in C6b.WIDS)
                                           if out["per_wid"][C6b.WIDS[0]][n]["coverage"] is not None else None)}
                      for n in NAMES[1:]}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
