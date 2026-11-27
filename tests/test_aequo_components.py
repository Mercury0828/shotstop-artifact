"""Checks of the B-AEQUO reimplementation's components (D4 falsifier branch: "reimplement AEQuO's allocation from the
paper and Functions.py ... test it").

1. bayes_stats on a {0, 1} score equals AEQuO's Functions.py bayes_Mean / bayes_Var (Beta(1, 1) posterior of a +-1
   Pauli, after the +-1 -> {0, 1} rescaling: mean' = (mean + 1) / 2, var' = var / 4) for many outcome counts.
2. bf_allocate equals the paper's bucket filling done literally (one shot at a time to the setting with the largest
   reduction of sum A_c / m_c) on random instances, including non-zero starting allocations.
Usage: python tests/test_aequo_components.py
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop.baselines import bayes_stats, bf_allocate  # noqa: E402


def aequo_functions():
    spec = importlib.util.spec_from_file_location(
        "aequo_functions", ROOT / "derived" / "ext" / "VQE_measurement_optimization" / "Functions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # needs networkx; the file is the authors' released code (commit 2aed9e1)
    return mod


def literal_bf(m_prev, A, chunk):
    m = np.array(m_prev, dtype=float)
    d = np.zeros(len(A), dtype=np.int64)
    for _ in range(chunk):
        gain = np.array([np.inf if mi == 0 else a / mi - a / (mi + 1) for a, mi in zip(A, m)])
        i = int(np.argmax(gain))
        d[i] += 1
        m[i] += 1
    return d


def obj(m, A):
    return float(np.sum(np.asarray(A) / np.asarray(m, dtype=float)))


def main():
    F = aequo_functions()
    worst = 0.0
    for x0 in range(0, 60, 3):
        for x1 in range(0, 60, 7):
            xd = {(1, 1): x0, (-1, -1): x1, (1, -1): 0, (-1, 1): 0}
            mu, var = F.bayes_Mean(xd), F.bayes_Var(xd)
            m2, v2 = bayes_stats(x0 + x1, float(x0), float(x0))  # {0,1} score: sum x = sum x^2 = x0
            worst = max(worst, abs((mu + 1) / 2 - m2), abs(var / 4 - v2))
    assert worst < 1e-12, worst
    print(f"PASS  bayes_stats == Functions.bayes_Mean / bayes_Var (max |diff| {worst:.1e})")

    rng = np.random.default_rng([20261122, 515])
    cases = [([1, 1, 1, 1], [20.0, 1.0, 1.0, 1.0], 8)]  # review finding 3
    for t in range(500):
        k = int(rng.integers(1, 7))
        A = rng.uniform(0.01, 5.0, size=k) * (10.0 ** rng.integers(-2, 3, size=k))
        m_prev = rng.integers(0, 50, size=k) if t % 2 else np.zeros(k, dtype=int)
        cases.append((m_prev, A, int(rng.integers(1, 400))))
    for m_prev, A, chunk in cases:
        d1, d2 = bf_allocate(m_prev, A, chunk), literal_bf(m_prev, A, chunk)
        assert np.array_equal(d1, d2), (m_prev, A, chunk, d1, d2)
    print(f"PASS  bf_allocate == literal one-shot-at-a-time bucket filling on {len(cases)} instances "
          "(incl. the R1 counterexample)")

    # per-Pauli Bayesian estimates of a setting == Functions.py bayes_Mean / bayes_Var / bayes_Cov
    from shotstop.baselines import _bayes_setting
    from shotstop import workload as WL
    k, masks = 4, [0b0001, 0b0011, 0b0110, 0b1111]
    coef = rng.normal(size=len(masks))
    x = WL.outcomes(k)
    U = np.stack([(WL.popcount(x & np.uint32(m)) % 2) == 0 for m in masks], axis=1)
    for n in (0, 7, 300):
        cnt = rng.multinomial(n, np.full(2 ** k, 1 / 2 ** k)).astype(float)
        e, A = _bayes_setting(cnt, U, coef)
        sh = []
        for xi, c in enumerate(cnt):
            sh += [xi] * int(c)
        ev = np.array([[1 if U[s_, j] else -1 for j in range(len(masks))] for s_ in sh]).reshape(-1, len(masks))
        D = {}
        for j in range(len(masks)):
            for i in range(len(masks)):
                D[j, i] = {(a, b): int(np.sum((ev[:, j] == a) & (ev[:, i] == b))) if len(ev) else 0
                           for a in (1, -1) for b in (1, -1)}
        mean_ref = sum(coef[j] * F.bayes_Mean(D[j, j]) for j in range(len(masks)))
        A_ref = sum(coef[j] * coef[i] * (F.bayes_Var(D[j, j]) if i == j else F.bayes_Cov(D[j, i], D[j, j], D[i, i]))
                    for j in range(len(masks)) for i in range(len(masks)))
        assert abs(e - mean_ref) < 1e-12 and abs(A - A_ref) < 1e-12, (n, e, mean_ref, A, A_ref)
    print("PASS  per-Pauli Bayesian mean / variance graph == Functions.py (n = 0, 7, 300)")


if __name__ == "__main__":
    main()
