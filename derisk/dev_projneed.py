"""DEV ONLY, exploratory (NEGATIVE-RESULT-RESOLVE, REV-1 T8 repair attempt 1). SIMULATION.

T8 found SHOTSTOP-A6's QPU-time gain over B-SHARE-A6 closing as workloads grow (1.15x at one copy, 1.01x at eight),
with SHOTSTOP buying ~40 % more shots at eight copies. Hypothesis: the need predictor scales the current half-width
as 1/sqrt(n) (n (h_n / h*)^2 - n), but the mixture boundary's half-width u(V)/n has a lower-order term ~ log(2/a)/n
that is large at the pilot and grows as the alpha share shrinks with more statistics, so the 1/sqrt(n) extrapolation
overshoots the need. Repair candidate PROJ: invert the boundary itself, n' = min{n' >= n : u(V n'/n, a)/n' <= h*}
(variance rate V/n held fixed), for MEAN / WSUM / THR (fixed point of the time-weighted split) and MARG; TOPK unchanged.
The confidence sequences are untouched (only the controller's predictions change, so Theorem 4.1 is unaffected).

    python derisk/dev_projneed.py  ->  results/DEV_projneed.json, printed summary
Workloads: the 16 DEV workloads only, copies 1 and 8, 5 replications, stream tag REV1-T8b-dev (as T8b (b)).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import engine as E  # noqa: E402
from shotstop import m1_tune_a5 as TA  # noqa: E402
from shotstop import rev1_exp as X  # noqa: E402
from shotstop import ueb as U  # noqa: E402
from shotstop import workload as WL  # noqa: E402

_orig = E.eval_query


def h_at(o, n2):
    """Projected half-width (unit scale) of sequence o after n2 total shots, variance rate held fixed."""
    if o.n <= 0:
        return o.half_width()
    V2 = max(o.V, 0.0) * n2 / o.n
    return float(U.bnd(np.array(V2), o.alpha, o.lam)) / n2


def n_for(o, hstar):
    """Smallest total n2 >= o.n with h_at(o, n2) <= hstar (geometric bisection)."""
    if not hasattr(o, "V") or hstar <= 0:
        return None
    lo, hi = float(max(o.n, 1)), float(max(o.n, 1))
    while h_at(o, hi) > hstar and hi < 1e10:
        hi *= 2
    if hi >= 1e10:
        return hi
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if h_at(o, mid) <= hstar:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.001:
            break
    return hi


def eval_proj(q, I, L, shared):
    cert, correct, need = _orig(q, I, L, shared)
    if cert or not need:
        return cert, correct, need
    t, p = q.qtype, q.params
    objs = [I.objs[E.inst_key(q, f, shared)] for f in WL.component_functionals(q)]
    if not all(hasattr(o, "V") for o in objs):
        return cert, correct, need  # TOPK and other vector sequences: unchanged
    at = L.atoms
    if t in ("MEAN", "WSUM", "THR"):
        if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
            cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
        else:
            cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
        Lo = Hi = 0.0
        Rs = []
        for o, c, sk, w in zip(objs, cids, sks, ws):
            lo_r, hi_r = at[c].mean_range[sk]
            R = hi_r - lo_r
            Rs.append(R)
            l, h = lo_r + R * o.lo, lo_r + R * o.hi
            Lo, Hi = (Lo + w * l, Hi + w * h) if w >= 0 else (Lo + w * h, Hi + w * l)
        if t == "THR":
            tgt = max(abs(0.5 * (Lo + Hi) - q.target["tau"]), q.target["delta"] / 2)
        else:
            tgt = q.target["eps"]
        s = [L.s_c[c] for c in cids]
        ng = [max(o.n, 1) for o in objs]
        for _ in range(4):  # fixed point: coefficients a_g evaluated at the projected sizes
            a_g = [abs(w) * R * h_at(o, n) * math.sqrt(n) for o, w, R, n in zip(objs, ws, Rs, ng)]
            S = sum((ag ** (2 / 3)) * (sg ** (1 / 3)) for ag, sg in zip(a_g, s))
            ng = [max((S ** 2) * ((ag / sg) ** (2 / 3)) / (tgt ** 2), o.n) for o, ag, sg in zip(objs, a_g, s)]
        new = {}
        for o, c, n in zip(objs, cids, ng):
            new[c] = max(new.get(c, 0.0), n - o.n)
        return cert, correct, new
    if t == "MARG":
        c = q.circuits[0]
        return cert, correct, {c: max(n_for(o, q.target["eps"]) - o.n for o in objs)}
    return cert, correct, need


def main(reps=5):
    X.setup()
    p = ROOT / "results" / "DEV_projneed.json"
    out = json.loads(p.read_text()) if p.exists() else {"per_wid": {}}
    out["label"] = "DEV exploratory: boundary-inverted need predictor (PROJ) vs SHOTSTOP-A6 / B-SHARE-A6, copies 1 and 8"
    t0 = time.time()
    for w in TA.DEV:
        if w in out["per_wid"]:
            continue
        doc, row = X.base_doc(w), {}
        for cp in (1, 8):
            cell = f"x{cp}_o1"
            L = X.load_doc("t8bdev_" + cell, w, X.scaled_doc(doc, cp, 1))
            E.eval_query = eval_proj
            try:
                res = [X.run_ss(L, "REV1-T8b-dev", w, r) for r in range(reps)]
            finally:
                E.eval_query = _orig
            row[cell] = {"time": [x["time"] for x in res], "rounds": [x["rounds"] for x in res],
                         "shots": [int(sum(x["shots"].values())) if isinstance(x["shots"], dict) else int(x["shots"])
                                   for x in res], "complete": [X.complete(x) for x in res],
                         "joint": [X.joint(x) for x in res]}
        out["per_wid"][w] = row
        print(w, " ".join("%s t %.0f r %.0f" % (c, np.median(v["time"]), np.median(v["rounds"])) for c, v in row.items()),
              "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
