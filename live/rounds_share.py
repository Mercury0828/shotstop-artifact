"""CONF-A6b-X addendum 1 (post hoc, descriptive): rounds of SHOTSTOP-A6 and B-SHARE-A6 on W39-W56, replications
0-19 of CONF-A6b-X (same streams).  .venv/Scripts/python.exe -X utf8 live/rounds_share.py"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import m1_conf_a6b as C6b  # noqa: E402
from shotstop import m1_conf_a6x as X  # noqa: E402
from shotstop import ueb as U  # noqa: E402

U.MODE, U.LO_MULT = "mix", 4.0
stored = json.loads((ROOT / "results" / "CONF_A6bX.json").read_text())["per_wid"]
out = {}
for w in C6b.WIDS:
    L = C6b.load(w)
    row = {}
    for n in ("SHOTSTOP-A6", "B-SHARE-A6"):
        rs, ts = [], []
        for r in range(20):
            res = X.pol_run(n, L, w, r)
            rs.append(res["rounds"])
            ts.append(float(res["time"]))
        assert ts == stored[w][n]["times"][:20], (w, n)  # same runs as the registered ones
        row[n] = {"median_rounds": float(np.median(rs)), "rounds": rs}
    out[w] = row
    print(w, row["SHOTSTOP-A6"]["median_rounds"], row["B-SHARE-A6"]["median_rounds"], flush=True)
med = {n: float(np.median([out[w][n]["median_rounds"] for w in out])) for n in ("SHOTSTOP-A6", "B-SHARE-A6")}
(ROOT / "results" / "CONF_A6bX_rounds.json").write_text(json.dumps({"label": "post hoc, descriptive", "per_wid": out,
                                                                     "median_of_median_rounds": med}, indent=1))
print(med)
