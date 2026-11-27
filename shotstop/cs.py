"""Confidence-sequence families (provisional Phase-0 implementations of GIVEN constructions; C-VALID decides in M1).

EBMean  — predictable plug-in empirical-Bernstein CS for a mean of [0,1]-valued shots (Waudby-Smith & Ramdas,
          arXiv 2010.09686, Theorem 2, eqs. (13)-(15)), evaluated at batch boundaries. Within a batch, lambda and the
          centring are frozen at values computed from data before the batch (both predictable). Theorem 2 permits any
          (0,1)-valued predictable lambda; the batch-frozen centring m_b replaces the per-shot mu_hat_{i-1} of (15)
          — G10 Theorem 4 (Howard et al.) allows any [a,b]-valued predictable centring. FLAG for C-VALID / code review.
          Running intersection kept (allowed by Theorem 2).
DKWBand — time-uniform DKW band (Howard & Ramdas, arXiv 1906.09712, Theorem 2 eq. (16) with m = 1):
          P(exists t: ||F_t - F||_inf > 0.85 sqrt((loglog(e t) + C)/t)) <= 1612 exp(-1.25 C), C >= 7;
          C = 0.8 log(1612/alpha). Singleton probabilities under a fixed order: |p_hat - p| <= 2 eta.
PeekNormal — B-PEEK: fixed-sample normal interval recomputed after every batch (no time-uniform guarantee).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


class EBMean:
    __slots__ = ("alpha", "c", "n", "sx", "sxx", "S_l", "S_lx", "S_vpsi", "lo", "hi")

    def __init__(self, alpha: float, c: float = 0.5):
        assert 0 < alpha < 1
        self.alpha, self.c = alpha, c
        self.n = 0
        self.sx = 0.0
        self.sxx = 0.0
        self.S_l = 0.0
        self.S_lx = 0.0
        self.S_vpsi = 0.0
        self.lo, self.hi = 0.0, 1.0

    def _mu_hat(self):
        return (0.5 + self.sx) / (self.n + 1)

    def _sigma2_hat(self):
        # regularised variance estimate (only used to choose lambda; any predictable lambda is valid)
        if self.n == 0:
            return 0.25
        m = self.sx / self.n
        var = max(self.sxx / self.n - m * m, 0.0)
        return (0.25 + self.n * var) / (self.n + 1)

    def update(self, nb: int, bsum: float, bsumsq: float):
        """Add a batch of nb shots with sum bsum and sum of squares bsumsq (values in [0,1])."""
        if nb <= 0:
            return
        t_end = self.n + nb
        lam = math.sqrt(2 * math.log(2 / self.alpha) / (self._sigma2_hat() * t_end * math.log(1 + t_end)))
        lam = min(lam, self.c)
        m = self._mu_hat()  # predictable centring, frozen for the batch
        v_sum = 4.0 * (bsumsq - 2 * m * bsum + nb * m * m)
        psi = (-math.log(1 - lam) - lam) / 4.0
        self.S_l += lam * nb
        self.S_lx += lam * bsum
        self.S_vpsi += v_sum * psi
        self.n = t_end
        self.sx += bsum
        self.sxx += bsumsq
        center = self.S_lx / self.S_l
        half = (math.log(2 / self.alpha) + self.S_vpsi) / self.S_l
        self.lo = max(self.lo, center - half)
        self.hi = min(self.hi, center + half)
        if self.lo > self.hi:  # empty running intersection: report the degenerate point (counts as a miss if wrong)
            self.lo = self.hi = 0.5 * (self.lo + self.hi)

    def half_width(self):
        return 0.5 * (self.hi - self.lo)

    def interval(self):
        return self.lo, self.hi


class PeekNormal:
    """B-PEEK: mean +- z_{1-a/2} * sd / sqrt(n), recomputed at every batch (no anytime guarantee)."""

    __slots__ = ("alpha", "n", "sx", "sxx", "lo", "hi")

    def __init__(self, alpha: float, c: float = 0.5):
        self.alpha, self.n, self.sx, self.sxx = alpha, 0, 0.0, 0.0
        self.lo, self.hi = 0.0, 1.0

    def update(self, nb, bsum, bsumsq):
        if nb <= 0:
            return
        self.n += nb
        self.sx += bsum
        self.sxx += bsumsq
        m = self.sx / self.n
        var = max(self.sxx / self.n - m * m, 0.0)
        h = norm.ppf(1 - self.alpha / 2) * math.sqrt(var / self.n)
        self.lo, self.hi = max(0.0, m - h), min(1.0, m + h)

    def half_width(self):
        return 0.5 * (self.hi - self.lo)

    def interval(self):
        return self.lo, self.hi


class DKWBand:
    """Time-uniform DKW band over a fixed outcome order; tracks counts of the supported outcomes."""

    __slots__ = ("alpha", "C", "n", "counts")

    def __init__(self, alpha: float, support: int):
        self.alpha = alpha
        self.C = 0.8 * math.log(1612 / alpha)
        assert self.C >= 7, "Theorem 2 of Howard & Ramdas requires C >= 7"
        self.n = 0
        self.counts = np.zeros(support, dtype=np.int64)

    def update(self, nb: int, id_counts: np.ndarray):
        self.n += nb
        self.counts += id_counts

    def eta(self):
        if self.n == 0:
            return 1.0
        t = self.n
        return 0.85 * math.sqrt((math.log(math.log(math.e * t)) + self.C) / t)

    def phat(self):
        return self.counts / max(self.n, 1)


class BetMean:
    """M1a repair #2: hedged-capital betting confidence sequence for a [0,1] mean (Waudby-Smith & Ramdas, G11,
    Theorem 3 / eqs. for the hedged capital process), evaluated at batch boundaries on a grid of candidate means.
    Bets are predictable: lambda^{+-}(m) = min(lambda_PrPl, c/m) or min(lambda_PrPl, c/(1-m)) with lambda_PrPl frozen per
    batch from data before the batch. Capital K(m) = 1/2 K+(m) + 1/2 K-(m); the CS is {m : K(m) < 1/alpha}, reported as
    the [min, max] of the non-rejected grid points widened by one grid step; running intersection kept.
    update() takes the batch's distinct values and their counts (exact product over the batch, any within-batch order)."""

    G = np.linspace(0.0, 1.0, 2001)[1:-1]

    def __init__(self, alpha: float, c: float = 0.5):
        self.alpha, self.c = alpha, c
        self.n, self.sx, self.sxx = 0, 0.0, 0.0
        self.logKp = np.zeros_like(self.G)
        self.logKm = np.zeros_like(self.G)
        self.lo, self.hi = 0.0, 1.0

    def _sigma2(self):
        if self.n == 0:
            return 0.25
        m = self.sx / self.n
        return (0.25 + self.n * max(self.sxx / self.n - m * m, 0.0)) / (self.n + 1)

    def update_values(self, vals: np.ndarray, cnts: np.ndarray):
        nb = int(round(cnts.sum()))
        if nb <= 0:
            return
        t_end = self.n + nb
        lam = math.sqrt(2 * math.log(2 / self.alpha) / (self._sigma2() * t_end * math.log(1 + t_end)))
        Gm = self.G[:, None]
        lp = np.minimum(lam, self.c / Gm)
        lm = np.minimum(lam, self.c / (1 - Gm))
        dv = vals[None, :] - Gm
        self.logKp += (cnts[None, :] * np.log1p(lp * dv)).sum(1)
        self.logKm += (cnts[None, :] * np.log1p(-lm * dv)).sum(1)
        self.n = t_end
        self.sx += float(cnts @ vals)
        self.sxx += float(cnts @ (vals * vals))
        logK = np.logaddexp(self.logKp, self.logKm) + math.log(0.5)
        keep = logK < math.log(1 / self.alpha)
        step = self.G[1] - self.G[0]
        if keep.any():
            lo, hi = self.G[keep].min() - step, self.G[keep].max() + step
        else:
            lo = hi = float(self.G[np.argmin(logK)])
        self.lo, self.hi = max(self.lo, lo), min(self.hi, hi)
        if self.lo > self.hi:
            self.lo = self.hi = 0.5 * (self.lo + self.hi)

    def half_width(self):
        return 0.5 * (self.hi - self.lo)


class TopkEB:
    """M1a repair #1 (variance-adaptive TOPK): one predictable plug-in EB confidence sequence per outcome of a fixed,
    registered outcome support (all 2^n outcomes when n <= 12), each a Bernoulli mean at level alpha / |support|
    (union bound), vectorised; batch-frozen lambda and centring as in EBMean. Answer rule (engine): R = empirical
    top-k; certified when min_{x in R} L(x) >= max_{y not in R} U(y) - gamma. On the joint event that every outcome's
    sequence covers, either R is the true top-k or some true top-k outcome t lies outside R, whence
    p_(k) <= p(t) <= U(t) <= max_{y not in R} U(y), and every x in R has p(x) >= L(x) >= p_(k) - gamma.
    (Provisional; C-VALID checks it.)"""

    def __init__(self, alpha: float, support: int, c: float = 0.5):
        self.alpha_x = alpha / support
        self.c = c
        self.n = 0
        self.cnt = np.zeros(support)
        self.S_l = np.zeros(support)
        self.S_lx = np.zeros(support)
        self.S_vpsi = np.zeros(support)
        self.lo = np.zeros(support)
        self.hi = np.ones(support)

    def update(self, nb: int, id_counts: np.ndarray):
        if nb <= 0:
            return
        n0, t_end = self.n, self.n + nb
        if n0 == 0:
            s2 = np.full_like(self.cnt, 0.25)
        else:
            m = self.cnt / n0
            s2 = (0.25 + n0 * m * (1 - m)) / (n0 + 1)
        lam = np.minimum(np.sqrt(2 * math.log(2 / self.alpha_x) / (s2 * t_end * math.log(1 + t_end))), self.c)
        mu = (0.5 + self.cnt) / (n0 + 1)  # predictable centring frozen for the batch
        b = id_counts.astype(float)
        v_sum = 4.0 * (b - 2 * mu * b + nb * mu * mu)  # x in {0,1}: sum x^2 = sum x
        psi = (-np.log1p(-lam) - lam) / 4.0
        self.S_l += lam * nb
        self.S_lx += lam * b
        self.S_vpsi += v_sum * psi
        self.cnt += b
        self.n = t_end
        center = self.S_lx / self.S_l
        half = (math.log(2 / self.alpha_x) + self.S_vpsi) / self.S_l
        self.lo = np.maximum(self.lo, center - half)
        self.hi = np.minimum(self.hi, center + half)
        bad = self.lo > self.hi
        if np.any(bad):
            mid = 0.5 * (self.lo[bad] + self.hi[bad])
            self.lo[bad] = mid
            self.hi[bad] = mid

    def phat(self):
        return self.cnt / max(self.n, 1)


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)
