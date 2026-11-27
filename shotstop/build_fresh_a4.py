"""Fresh workloads W15-W20 for the Amendment A4 evaluation (prereg/M1.md Amendment A4, registered before this build).
One workload per D2a family, built with the D2a generator's own functions in M1 mode (THR delta relative to the score
range), query RNG SeedSequence [20261122, 15], the newest calibration snapshot. Instances exactly as registered.
Writes workloads/m1/W15..W20.yaml, derived/sim/W15_*..W20_*.npy (refuses to overwrite) and
derisk/results/fresh_a4_circuits.json. Contacts IBM only for the backend's target (no QPU time).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
WIDS = ["W15", "W16", "W17", "W18", "W19", "W20"]


def main():
    for w in WIDS:
        if (ROOT / "workloads" / "m1" / f"{w}.yaml").exists() or list((ROOT / "derived" / "sim").glob(f"{w}_*.npy")):
            sys.exit(f"refusing: {w} already exists")
    sys.argv.append("--m1")  # d2a_build reads its mode from argv at import
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from shotstop import d2a_build as D
    D.rng = np.random.default_rng([D.SEED, 15])
    summ = [
        D.dump("W15", "tfim", *D.ham_workload("W15", "tfim", "tfim/tfim.hdf5", [(10, "1", 201), (14, "0.5", 202), (14, "2", 203)])),
        D.dump("W16", "heis", *D.ham_workload("W16", "heis", "heis/heis.hdf5", [(10, "1", 204), (14, "0.5", 205), (14, "2", 206)])),
        D.dump("W17", "qaoa", *D.qaoa_workload("W17", [(8, 25), (10, 26), (12, 27), (14, 28), (16, 29), (20, 30)])),
        D.dump("W18", "qpe", *D.qpe_workload("W18", [(8, 0.1618), (9, 0.4472), (10, 0.2236), (10, 0.9), (11, 0.7321), (12, 0.3679)])),
        D.dump("W19", "ghzbv", *D.ghzbv_workload("W19", [9, 13, 18], [9, 13, 18])),
        D.dump("W20", "hsim", *D.hsim_workload("W20", [(8, 0.8, 0.7), (10, 1.0, 0.7), (12, 0.8, 1.0), (14, 1.2, 0.7), (16, 1.0, 0.7), (18, 0.7, 1.0)])),
    ]
    recs = {c: r for c, r in D.CIRC_REC.items() if c.split("_")[0] in WIDS}
    (ROOT / "derisk" / "results" / "fresh_a4_circuits.json").write_text(json.dumps(
        {"calib_snapshot": pathlib.Path(D.props_file).name, "workloads": summ, "circuits": recs}, indent=1, default=float))
    print(summ, "calibration", pathlib.Path(D.props_file).name)


if __name__ == "__main__":
    main()
