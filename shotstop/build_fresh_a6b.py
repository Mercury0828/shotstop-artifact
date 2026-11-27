"""Sealed cohort W39-W56 for CONF-A6b (prereg/M1.md "Registration CONF-A6b", registered before this build).
Instance parameters drawn by np.random.default_rng([20261122, 392]) sequentially in workload order, exactly as
registered; D2a generator in M1 mode; query RNG SeedSequence [20261122, 39]; the newest calibration snapshot.
Writes workloads/m1/W39..W56.yaml, derived/sim/W39_*..W56_*.npy (refuses to overwrite),
derisk/results/fresh_a6b_circuits.json (incl. the drawn instances). No QPU time (backend target only).

    python shotstop/build_fresh_a6b.py --dry   prints the drawn instances only (no generator call)
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
WIDS = [f"W{i}" for i in range(39, 57)]
FAMILY = {**{w: "tfim" for w in WIDS[0:3]}, **{w: "heis" for w in WIDS[3:6]}, **{w: "qaoa" for w in WIDS[6:9]},
          **{w: "qpe" for w in WIDS[9:12]}, **{w: "ghzbv" for w in WIDS[12:15]}, **{w: "hsim" for w in WIDS[15:18]}}


def draw_instances():
    r = np.random.default_rng([20261122, 392])
    out, aseed, gseed = {}, 401, 501
    for w in WIDS:
        fam = FAMILY[w]
        if fam in ("tfim", "heis"):
            insts = []
            for _ in range(3):
                L = int(r.choice([8, 10, 12, 14, 16]))
                h = str(r.choice(["0.5", "1", "2"]))
                insts.append((L, h, aseed))
                aseed += 1
            out[w] = insts
        elif fam == "qaoa":
            ns = sorted(int(x) for x in r.choice(np.arange(8, 21, 2), size=6, replace=False))
            out[w] = [(n, gseed + i) for i, n in enumerate(ns)]
            gseed += 6
        elif fam == "qpe":
            insts = [(int(r.integers(8, 13)), round(float(r.random()), 4)) for _ in range(6)]
            out[w] = sorted(insts)
        elif fam == "ghzbv":
            g = sorted(int(x) for x in r.choice(np.arange(8, 20), size=3, replace=False))
            b = sorted(int(x) for x in r.choice(np.arange(8, 19), size=3, replace=False))
            out[w] = (g, b)
        else:
            ns = sorted(int(x) for x in r.choice(np.arange(8, 21, 2), size=6, replace=False))
            out[w] = [(n, float(r.choice([0.7, 0.8, 1.0, 1.2])), float(r.choice([0.5, 0.7, 1.0]))) for n in ns]
    return out


def main():
    inst = draw_instances()
    if "--dry" in sys.argv:
        for w, v in inst.items():
            print(w, FAMILY[w], v)
        return
    for w in WIDS:
        if (ROOT / "workloads" / "m1" / f"{w}.yaml").exists() or list((ROOT / "derived" / "sim").glob(f"{w}_*.npy")):
            sys.exit(f"refusing: {w} already exists")
    sys.argv.append("--m1")  # d2a_build reads its mode from argv at import
    sys.path.insert(0, str(ROOT))
    from shotstop import d2a_build as D
    D.rng = np.random.default_rng([D.SEED, 39])
    summ = []
    for w in WIDS:
        fam = FAMILY[w]
        if fam in ("tfim", "heis"):
            summ.append(D.dump(w, fam, *D.ham_workload(w, fam, f"{fam}/{fam}.hdf5", inst[w])))
        elif fam == "qaoa":
            summ.append(D.dump(w, "qaoa", *D.qaoa_workload(w, inst[w])))
        elif fam == "qpe":
            summ.append(D.dump(w, "qpe", *D.qpe_workload(w, inst[w])))
        elif fam == "ghzbv":
            summ.append(D.dump(w, "ghzbv", *D.ghzbv_workload(w, *inst[w])))
        else:
            summ.append(D.dump(w, "hsim", *D.hsim_workload(w, inst[w])))
    recs = {c: r for c, r in D.CIRC_REC.items() if c.split("_")[0] in WIDS}
    (ROOT / "derisk" / "results" / "fresh_a6b_circuits.json").write_text(json.dumps(
        {"calib_snapshot": pathlib.Path(D.props_file).name, "instances": {w: inst[w] for w in WIDS},
         "workloads": summ, "circuits": recs}, indent=1, default=float))
    print(summ, "calibration", pathlib.Path(D.props_file).name)


if __name__ == "__main__":
    main()
