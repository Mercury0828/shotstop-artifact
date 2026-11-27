"""Fresh QAOA workloads W13, W14 for the Amendment A1-A3 evaluation (prereg/M1.md Amendment A1, registered before this
build). They use the D2a generator's own functions (`d2a_build.qaoa_workload`, `dump`) in M1 mode (THR delta relative
to the score range), with:
- query RNG SeedSequence [20261122, 13];
- graph seeds as registered: W13 (14,13) (14,14) (16,15) (16,16) (20,17) (20,18); W14 (8,19) (8,20) (10,21) (10,22)
  (12,23) (12,24);
- the current calibration snapshot (newest in calib/props).
Writes workloads/m1/W13.yaml, W14.yaml, derived/sim/W13_*.npy, W14_*.npy (refuses to overwrite) and
derisk/results/fresh_circuits.json. Contacts IBM only for the backend's target (no QPU time).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FRESH = {"W13": [(14, 13), (14, 14), (16, 15), (16, 16), (20, 17), (20, 18)],
         "W14": [(8, 19), (8, 20), (10, 21), (10, 22), (12, 23), (12, 24)]}


def main():
    for w in FRESH:
        if (ROOT / "workloads" / "m1" / f"{w}.yaml").exists() or list((ROOT / "derived" / "sim").glob(f"{w}_*.npy")):
            sys.exit(f"refusing: {w} already exists")
    sys.argv.append("--m1")  # d2a_build reads its mode from argv at import
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from shotstop import d2a_build as D
    D.rng = np.random.default_rng([D.SEED, 13])
    summ = [D.dump(w, "qaoa", *D.qaoa_workload(w, sizes)) for w, sizes in FRESH.items()]
    recs = {c: r for c, r in D.CIRC_REC.items() if c.split("_")[0] in FRESH}
    (ROOT / "derisk" / "results" / "fresh_circuits.json").write_text(json.dumps(
        {"calib_snapshot": pathlib.Path(D.props_file).name, "workloads": summ, "circuits": recs}, indent=1, default=float))
    print(summ, "calibration", pathlib.Path(D.props_file).name)


if __name__ == "__main__":
    main()
