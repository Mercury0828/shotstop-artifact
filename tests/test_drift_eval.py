"""Tests for the E-DRIFT harness (shotstop/drift_eval.py). Synthetic data only."""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import drift_eval as D  # noqa: E402


class _L:
    pass


def _env(p):
    states = {"c": np.tile(p, (5, 1))}
    return D.Env(_L(), states, "abrupt", 0.0, np.ones(10), lambda sk: np.random.default_rng(7))


def test_stream_prefix_consistency():
    p = np.array([0.2, 0.3, 0.5])
    e1, e2 = _env(p), _env(p)
    a = e1.sample(None, None, "c", 100)
    e2.flag = True
    b = e2.sample(None, None, "c", 40)
    b = b + e2.sample(None, None, "c", 60)
    assert np.array_equal(a, b)


def test_target_probs_shot_weighted():
    e = _env(np.array([1.0, 0.0, 0.0]))
    e.sample(None, None, "c", 30)
    e.states["c"] = np.tile(np.array([0.0, 1.0, 0.0]), (5, 1))
    e.flag = True
    e.sample(None, None, "c", 10)
    assert np.allclose(e.target_probs("c", 40), [0.75, 0.25, 0.0])
    assert np.allclose(e.target_probs("c", 30), [1.0, 0.0, 0.0])
