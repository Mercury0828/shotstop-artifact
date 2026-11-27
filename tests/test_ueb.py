"""Tests for the A6 uniform acquired-exposure family (shotstop/ueb.py). Synthetic data and W01 (training) only."""
import math
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import ueb as U  # noqa: E402


def test_no_running_intersection_drift_example():
    # review ruling §2.2: zeros then ones; the later interval must cover 0.5 (no intersection with the first)
    for mode in ("mix", "grid"):
        U.MODE = mode
        o = U.UEBMean(0.05, 0.01)
        o.update(2048, 0.0, 0.0)
        assert o.lo <= 0.0 <= o.hi
        o.update(2048, 2048.0, 2048.0)
        assert o.lo <= 0.5 <= o.hi
    U.MODE = "mix"


def test_statistics_and_centring():
    o = U.UEBMean(0.05, 0.01)
    o.update(2, 1.0, 1.0)          # x = (0, 1), m = 0.5 -> V = 0.5
    o.update(3, 1.0, 1.0)          # m = (0.5 + 1) / 3 = 0.5; x = (0, 0, 1) -> V += 0.25 + 0.25 + 0.25
    assert o.n == 5 and math.isclose(o.sx, 2.0) and math.isclose(o.V, 1.25)


def test_mixture_boundary_root():
    lam = U.grid(0.01)
    u = float(U.boundary(np.array(300.0), 0.01, lam))
    z = -math.log(len(lam)) + lam * u - U.g(lam) * 300.0
    lse = z.max() + math.log(np.exp(z - z.max()).sum())
    assert lse >= math.log(2 / 0.01) - 1e-9 and lse <= math.log(2 / 0.01) + 1e-6


def test_versions_and_zero_exposure():
    from shotstop import m1_config as M, amend_a5 as A5, m1_tune_a5 as T5
    L = T5.load("W01")
    with U.family():
        r, V = U.run_versioned(L, lambda: T5.run_on(L, "W01", 0, lambda: A5.run_a5(
            L, None, **M.SHOTSTOP, rule="log", term=None)))
        assert set(V) == set(r["reports"])
        for qid, rec in V.items():
            assert rec["certified"] == r["reports"][qid][0]
            assert all(n > 0 for n in rec["prefix"].values())
        kw = {**M.INDEP, "rule": "log", "term": None}
        r0, V0 = U.run_versioned(L, lambda: A5.run_indep_a5(L, None, kw, budget=0.0))
        assert set(V0) == set(r0["reports"])
        for rec in V0.values():
            assert not rec["certified"] and all(n == 0 for n in rec["prefix"].values())
            assert set(rec["no_exposure"]) == set(rec["prefix"])
