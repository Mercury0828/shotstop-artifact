"""D4: run Bisicchia et al.'s IncrementalExecution (commit e0368ef, unchanged) on one circuit of one training workload.

The runner samples from our SIM distribution (counts dict of bitstrings). Only checks that the released code runs
unchanged on our inputs (H4); no performance number is frozen here.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXT = ROOT / "derived" / "ext" / "quantum-incremental-execution"
sys.path.insert(0, str(EXT))
from src.inc_exc.incremental_execution import IncrementalExecution  # noqa: E402
from src.inc_exc.stopping_criteria import (constant_next_shots, constant_stability_criterion,  # noqa: E402
                                            delta_distance_criterion)

p = np.load(ROOT / "derived" / "sim" / "W05_g0.npy")
k = int(round(np.log2(len(p))))
rng = np.random.default_rng([20261122, 4])


def runner(*, shots: int):
    idx = rng.choice(len(p), size=shots, p=p)
    u, c = np.unique(idx, return_counts=True)
    return {format(int(i), f"0{k}b"): int(n) for i, n in zip(u, c)}


inc = IncrementalExecution(stopping_criterion=delta_distance_criterion(threshold=0.05),
                           stability_criterion=constant_stability_criterion(3),
                           next_shots=constant_next_shots(500), default_shots=500, max_shots=20000, verbose=False)
res = inc.run(runner=runner)
tot = sum(res.values()) if isinstance(res, dict) else None
out = {"repo_commit": "e0368ef683c566ca9d1eace0878fa9d72dedf319", "circuit": "W05_g0", "ran_unchanged": True,
       "total_shots": tot, "config": "delta TVD<0.05, k=3, constant 500-shot batches, max 20000"}
(ROOT / "derisk" / "results" / "D4_bstab_check.json").write_text(json.dumps(out, indent=1))
print(out)
