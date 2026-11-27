"""CA-c diagnosis on the development set D (prereg/M1.md, CONF-A6 outcome): certified counts of SHOTSTOP-A6 and
B-INDEP-A6 at alternative budget anchors. Development only, SIM truth, dev usage model, simulation; no decision.

    python shotstop/hc_diag.py  ->  derisk/results/HC_diag.json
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
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_tune_a5 as T5  # noqa: E402
from shotstop import ueb as U  # noqa: E402

CAP = 4.0


def ss(L, w, i, b):
    with A5.streams(L, lambda c: M.rng_for("HC-DIAG", w, "SIM", f"stream/{c}", i)), U.family():
        return A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=CAP, budget=b)


def indep(L, w, i, b):
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": CAP}
    with U.family():
        return A5.run_indep_a5(L, None, kw, budget=b,
                               seed_fn=lambda qid, c: M.rng_for("HC-DIAG", w, "SIM", f"indep/{qid}/{c}", i))


def ncert(r):
    return sum(c for c, _ in r["reports"].values())


def main(reps=50):
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0
    out = {"label": "CA-c diagnosis, development set D, SIM, dev usage model, simulation (no decision)", "per_wid": {}}
    t0 = time.time()
    for w in T5.DEV:
        L = T5.load(w)
        bfix = float(M.POLICIES["B-FIX"](L, None)["time"])
        ti = float(np.median([indep(L, w, 1000 + i, None)["time"] for i in range(20)]))
        ts = float(np.median([ss(L, w, 2000 + i, None)["time"] for i in range(20)]))
        row = {"B-FIX": bfix, "B-INDEP-A6": ti, "SHOTSTOP-A6": ts, "n_queries": len(L.W.queries)}
        for name, b in (("half_bfix", 0.5 * bfix), ("quarter_bfix", 0.25 * bfix), ("half_indep", 0.5 * ti)):
            cs = [ncert(ss(L, w, i, b)) for i in range(reps)]
            ci = [ncert(indep(L, w, i, b)) for i in range(reps)]
            row[name] = {"budget_s": b, "ss": float(np.mean(cs)), "indep": float(np.mean(ci)),
                         "ratio": float(np.mean(cs) / max(np.mean(ci), 1e-9))}
        out["per_wid"][w] = row
        print(w, "B-FIX %.0f B-INDEP %.0f SS %.0f n %d" % (bfix, ti, ts, row["n_queries"]),
              " ".join(f"{k}: {row[k]['ss']:.1f}/{row[k]['indep']:.1f}={row[k]['ratio']:.2f}"
                       for k in ("half_bfix", "quarter_bfix", "half_indep")), "(%.0f s)" % (time.time() - t0), flush=True)
        (ROOT / "derisk" / "results" / "HC_diag.json").write_text(json.dumps(out, indent=1))
    for k in ("half_bfix", "quarter_bfix", "half_indep"):
        v = {w: out["per_wid"][w][k]["ratio"] for w in T5.DEV}
        out[k] = {"median": float(np.median(list(v.values()))), "fam_median": T5.fam_median(v),
                  "fam_geo": math.exp(T5.fam_mean({w: math.log(x) for w, x in v.items()}))}
        print(k, out[k], flush=True)
    (ROOT / "derisk" / "results" / "HC_diag.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
