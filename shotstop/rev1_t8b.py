"""Registration REV-1 T8b (prereg/M1.md): B-Share rounds at scale (a) and the margin diagnosis on DEV workloads (b).
SIMULATION, dev usage model, frozen SHOTSTOP-A6. Single-threaded.

    python shotstop/rev1_t8b.py rounds  ->  results/REV1_scale_share_rounds.json
    python shotstop/rev1_t8b.py margin  ->  results/REV1_T8b_margin.json
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_tune_a5 as TA  # noqa: E402
from shotstop import rev1_exp as X  # noqa: E402
from shotstop import ueb as U  # noqa: E402


def rounds(reps=10):
    X.setup()
    p = ROOT / "results" / "REV1_scale_share_rounds.json"
    t8 = json.loads((ROOT / "results" / "REV1_scale.json").read_text())["per_wid"]
    out = json.loads(p.read_text()) if p.exists() else {"per_wid": {}}
    out["label"] = "REV-1 T8b (a): B-SHARE-A6 rounds in the T8 cells (same streams)"
    t0 = time.time()
    for w in X.FRESH:
        if w in out["per_wid"]:
            continue
        doc, row = X.base_doc(w), {}
        for cp, ov in X.SCALE:
            cell = f"x{cp}_o{ov}"
            L = X.load_doc("scale_" + cell, w, X.scaled_doc(doc, cp, ov))
            sh = [X.run_share(L, "REV1-scale-" + cell, w, r) for r in range(reps)]
            row[cell] = {"share_rounds": [x["rounds"] for x in sh], "share_time": [x["time"] for x in sh],
                         "time_matches_T8": bool(np.allclose([x["time"] for x in sh], t8[w][cell]["share_time"]))}
        out["per_wid"][w] = row
        print(w, " ".join("%s r %.1f match %s" % (c, np.median(v["share_rounds"]), v["time_matches_T8"])
                          for c, v in row.items()), "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


def run_ss_margin(L, tag, w, r, margin):
    kw = {**M.SHOTSTOP, "margin": margin}
    with A5.streams(L, lambda c: M.rng_for(tag, w, "SIM", f"stream/{c}", r)), U.family():
        return A5.run_a5(L, None, **kw, rule="log", term=None, cap_mult=X.CAP)


def margin(reps=5):
    X.setup()
    p = ROOT / "results" / "REV1_T8b_margin.json"
    out = json.loads(p.read_text()) if p.exists() else {"per_wid": {}}
    out["label"] = "REV-1 T8b (b): margin diagnosis on DEV workloads (diagnostic variant margin 1.0, not a method)"
    t0 = time.time()
    for w in TA.DEV:
        if w in out["per_wid"]:
            continue
        doc, row = X.base_doc(w), {}
        for cp in (1, 8):
            cell = f"x{cp}_o1"
            L = X.load_doc("t8bdev_" + cell, w, X.scaled_doc(doc, cp, 1))
            tag = "REV1-T8b-dev"  # registered literal tag (circuit names already differ per copy)
            res = {"ss": [run_ss_margin(L, tag, w, r, 1.2) for r in range(reps)],
                   "ss_m10": [run_ss_margin(L, tag, w, r, 1.0) for r in range(reps)],
                   "share": [X.run_share(L, tag, w, r) for r in range(reps)]}
            row[cell] = {k: {"time": [x["time"] for x in v], "rounds": [x["rounds"] for x in v],
                             "shots": [int(sum(x["shots"].values())) if isinstance(x["shots"], dict) else int(x["shots"])
                                       for x in v], "complete": [X.complete(x) for x in v],
                             "joint": [X.joint(x) for x in v]} for k, v in res.items()}
        out["per_wid"][w] = row
        print(w, " ".join("%s %s t %.0f r %.0f" % (c, k, np.median(v["time"]), np.median(v["rounds"]))
                          for c, rr in row.items() for k, v in rr.items()), "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"rounds": rounds, "margin": margin}[sys.argv[1]]()
