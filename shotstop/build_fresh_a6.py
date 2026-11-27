"""Sealed confirmation cohort W21-W38 for CONF-A6 (prereg/M1.md: cohort registered under Amendment A5, taken over by
Registration CONF-A6 before this build). D2a generator in M1 mode, query RNG SeedSequence [20261122, 21] used
sequentially in the registered order, the newest calibration snapshot. Instances exactly as registered.
Writes workloads/m1/W21..W38.yaml, derived/sim/W21_*..W38_*.npy (refuses to overwrite) and
derisk/results/fresh_a6_circuits.json. Contacts IBM only for the backend's target (no QPU time).
Run ONLY after CODE-A6 PASS and the A7 selection commit (CONF-A6).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
WIDS = [f"W{i}" for i in range(21, 39)]
HAM = {"W21": ("tfim", [(10, "2", 301), (12, "1", 302), (16, "0.5", 303)]),
       "W22": ("tfim", [(8, "2", 304), (14, "1", 305), (16, "2", 306)]),
       "W23": ("tfim", [(10, "0.5", 307), (12, "2", 308), (14, "2", 309)]),
       "W24": ("heis", [(10, "0.5", 310), (12, "0.5", 311), (16, "2", 312)]),
       "W25": ("heis", [(8, "2", 313), (14, "1", 314), (16, "0.5", 315)]),
       "W26": ("heis", [(10, "2", 316), (12, "2", 317), (14, "0.5", 318)])}
QAOA = {"W27": [(8, 31), (10, 32), (12, 33), (14, 34), (16, 35), (18, 36)],
        "W28": [(10, 37), (12, 38), (14, 39), (16, 40), (18, 41), (20, 42)],
        "W29": [(8, 43), (10, 44), (12, 45), (16, 46), (18, 47), (20, 48)]}
QPE = {"W30": [(8, 0.0907), (9, 0.5403), (10, 0.3090), (10, 0.8090), (11, 0.1736), (12, 0.6427)],
       "W31": [(8, 0.4794), (9, 0.1987), (10, 0.7568), (11, 0.5646), (11, 0.0998), (12, 0.8415)],
       "W32": [(9, 0.3827), (9, 0.9239), (10, 0.1951), (11, 0.6235), (12, 0.4339), (12, 0.7818)]}
GHZBV = {"W33": ([9, 12, 15], [10, 13, 16]), "W34": ([8, 14, 19], [8, 14, 18]), "W35": ([11, 13, 17], [11, 15, 17])}
HSIM = {"W36": [(8, 0.7, 0.7), (10, 1.2, 1.0), (12, 1.0, 0.5), (14, 0.8, 1.0), (16, 1.2, 0.5), (18, 1.0, 0.7)],
        "W37": [(8, 1.2, 1.0), (10, 0.8, 0.5), (12, 0.7, 0.7), (14, 1.0, 1.0), (16, 0.8, 0.5), (20, 1.0, 0.7)],
        "W38": [(8, 1.0, 0.7), (10, 1.0, 1.0), (12, 1.2, 0.7), (14, 0.7, 0.5), (18, 1.2, 1.0), (20, 0.8, 0.5)]}


def main():
    for w in WIDS:
        if (ROOT / "workloads" / "m1" / f"{w}.yaml").exists() or list((ROOT / "derived" / "sim").glob(f"{w}_*.npy")):
            sys.exit(f"refusing: {w} already exists")
    sys.argv.append("--m1")  # d2a_build reads its mode from argv at import
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from shotstop import d2a_build as D
    D.rng = np.random.default_rng([D.SEED, 21])
    summ = []
    for w in WIDS:
        if w in HAM:
            fam, insts = HAM[w]
            summ.append(D.dump(w, fam, *D.ham_workload(w, fam, f"{fam}/{fam}.hdf5", insts)))
        elif w in QAOA:
            summ.append(D.dump(w, "qaoa", *D.qaoa_workload(w, QAOA[w])))
        elif w in QPE:
            summ.append(D.dump(w, "qpe", *D.qpe_workload(w, QPE[w])))
        elif w in GHZBV:
            summ.append(D.dump(w, "ghzbv", *D.ghzbv_workload(w, *GHZBV[w])))
        else:
            summ.append(D.dump(w, "hsim", *D.hsim_workload(w, HSIM[w])))
    recs = {c: r for c, r in D.CIRC_REC.items() if c.split("_")[0] in WIDS}
    (ROOT / "derisk" / "results" / "fresh_a6_circuits.json").write_text(json.dumps(
        {"calib_snapshot": pathlib.Path(D.props_file).name, "workloads": summ, "circuits": recs}, indent=1, default=float))
    print(summ, "calibration", pathlib.Path(D.props_file).name)


if __name__ == "__main__":
    main()
