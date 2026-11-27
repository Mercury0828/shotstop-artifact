"""Registered baselines and ablations that are not in engine.py (prereg/M1.md §4, frozen 9e45272; guide BASELINE-TABLE).

The frozen engine is used unchanged:
- its Instances, eval_query, packing, usage model and sampler are called directly;
- for the Hoeffding and normal families, the engine's family classes are temporarily rebound (`families`), so its
  controller runs with another confidence-sequence family and nothing else changes.

Every policy returns dict(time, shots, reports{qid: (certified, correct)} or None), where time is modelled usage
under scen.

- B-DEF: 4,096 shots per circuit in the fewest jobs; plug-in answers, all reported (certified = answered).
  "Correct" means the answer meets the query's target against the truth:
  - MEAN / WSUM: |estimate - truth| <= eps.
  - THR (R1 finding 1): the plug-in answer is "within" if |estimate - tau| <= delta, else the side of tau; it is
    scored as that answer ("within" correct iff |truth - tau| <= delta; a side correct iff the truth is on it).
  - MARG: every cell within eps.
  - TOPK: the empirical top-k has every true probability >= p_(k) - gamma.
- B-ORACLE: a bound, not a policy (no coverage replayed). It knows every P_c and computes the fixed per-circuit shots
  n_c that minimise the shot time sum_c s_c n_c JOINTLY over all queries (R1 finding 4), subject to every query's
  normal-approximation interval meeting its target at the per-query share alpha_q (Bonferroni, sum <= alpha):
  - MEAN / WSUM: sum_c V_qc / n_c <= (h_q / z_q)^2, with V_qc the variance under P_c of the query's per-shot value on
    circuit c, and h_q = eps.
  - THR: as its base, with h_q = max(a, delta - a), where a = |mu - tau|; either certifiable answer suffices.
  - MARG: per cell, at alpha_q / #cells (a lower bound on n_c).
  - TOPK: per-outcome half-width (p_(k) - p_(k+1) + gamma) / 2, at alpha_q / |support| (a lower bound on n_c).
  It is a convex program: SLSQP in log n from the feasible per-query plan, then ceil. The plan is packed with the
  controller's cost objective.
- B-PEEK: every round, b shots on every circuit with an open query (one round = the packed jobs of that request).
  The intervals are normal fixed-sample intervals at the shared alpha_phi, recomputed after every round (cs.PeekNormal;
  TOPK per outcome, `TopkPeek`). A query stops when it certifies under the engine's rule. No anytime guarantee.
  b is tuned on training.
- A-FIXBATCH: the same fixed-batch loop with SHOTSTOP's EB sequences at the full shared alpha_phi (no terminal stage,
  which needs the controller's need predictions). b is the best fixed batch size on training.
- A-HOEFF: SHOTSTOP (m1_config controller, terminal stage kept) with predictable-mixture Hoeffding sequences (PrPl-H,
  Waudby-Smith & Ramdas arXiv 2010.09686, Prop. 1) in place of empirical-Bernstein sequences, for every functional
  (TOPK: per outcome at alpha / |support|).
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
from scipy.stats import norm

from shotstop import engine as E
from shotstop import workload as WL

DEF_SHOTS = 4096


# ---------------------------------------------------------------- confidence-sequence families for the ablations

class HoeffMean:
    """PrPl-H (Waudby-Smith & Ramdas, Prop. 1) for a [0,1] mean, batch-frozen lambda_t = min(sqrt(8 log(2/a) /
    (t log(1+t))), 1) at the batch's end time (deterministic, hence predictable): centre sum(l x) / sum(l), half-width
    (log(2/a) + sum(l^2) / 8) / sum(l); running intersection."""

    __slots__ = ("alpha", "n", "S_l", "S_lx", "S_l2", "lo", "hi")

    def __init__(self, alpha: float, c: float = 0.5):
        assert 0 < alpha < 1
        self.alpha, self.n, self.S_l, self.S_lx, self.S_l2 = alpha, 0, 0.0, 0.0, 0.0
        self.lo, self.hi = 0.0, 1.0

    def update(self, nb, bsum, bsumsq):
        if nb <= 0:
            return
        t = self.n + nb
        lam = min(math.sqrt(8 * math.log(2 / self.alpha) / (t * math.log(1 + t))), 1.0)
        self.S_l += lam * nb
        self.S_lx += lam * bsum
        self.S_l2 += lam * lam * nb
        self.n = t
        c = self.S_lx / self.S_l
        h = (math.log(2 / self.alpha) + self.S_l2 / 8) / self.S_l
        self.lo, self.hi = max(self.lo, c - h), min(self.hi, c + h)
        if self.lo > self.hi:
            self.lo = self.hi = 0.5 * (self.lo + self.hi)

    def half_width(self):
        return 0.5 * (self.hi - self.lo)

    def interval(self):
        return self.lo, self.hi


class TopkHoeff:
    """PrPl-H per outcome of the registered support at alpha / |support| (union bound), vectorised."""

    def __init__(self, alpha: float, support: int, c: float = 0.5):
        self.alpha_x = alpha / support
        self.n = 0
        self.cnt = np.zeros(support)
        self.S_l, self.S_l2 = 0.0, 0.0
        self.S_lx = np.zeros(support)
        self.lo, self.hi = np.zeros(support), np.ones(support)

    def update(self, nb, id_counts):
        if nb <= 0:
            return
        t = self.n + nb
        lam = min(math.sqrt(8 * math.log(2 / self.alpha_x) / (t * math.log(1 + t))), 1.0)
        b = id_counts.astype(float)
        self.S_l += lam * nb
        self.S_l2 += lam * lam * nb
        self.S_lx += lam * b
        self.cnt += b
        self.n = t
        c = self.S_lx / self.S_l
        h = (math.log(2 / self.alpha_x) + self.S_l2 / 8) / self.S_l
        self.lo, self.hi = np.maximum(self.lo, c - h), np.minimum(self.hi, c + h)
        bad = self.lo > self.hi
        if np.any(bad):
            mid = 0.5 * (self.lo[bad] + self.hi[bad])
            self.lo[bad] = mid
            self.hi[bad] = mid

    def phat(self):
        return self.cnt / max(self.n, 1)


class TopkPeek:
    """B-PEEK for TOPK: per-outcome normal interval p_hat +- z_{1 - a / (2 |support|)} sqrt(p_hat (1 - p_hat) / n),
    recomputed after every batch (no anytime guarantee)."""

    def __init__(self, alpha: float, support: int, c: float = 0.5):
        self.z = float(norm.ppf(1 - alpha / support / 2))
        self.n = 0
        self.cnt = np.zeros(support)
        self.lo, self.hi = np.zeros(support), np.ones(support)

    def update(self, nb, id_counts):
        if nb <= 0:
            return
        self.cnt += id_counts.astype(float)
        self.n += nb
        p = self.cnt / self.n
        h = self.z * np.sqrt(p * (1 - p) / self.n)
        self.lo, self.hi = np.maximum(p - h, 0.0), np.minimum(p + h, 1.0)

    def phat(self):
        return self.cnt / max(self.n, 1)


@contextlib.contextmanager
def families(mean_cls=None, topk_cls=None):
    """Rebind the engine's EB family classes for one run (single-threaded; always restored)."""
    em, tk = E.EBMean, E.TopkEB
    try:
        if mean_cls is not None:
            E.EBMean = mean_cls
        if topk_cls is not None:
            E.TopkEB = topk_cls
        yield
    finally:
        E.EBMean, E.TopkEB = em, tk


# ---------------------------------------------------------------- plug-in answers (B-DEF; B-STAB uses them too)

def plugin_reports(L, counts):
    """counts: {cid: atom counts}. Returns {qid: (True, correct)} for plug-in answers (see module docstring)."""
    at = L.atoms
    rep = {}
    for q in L.W.queries:
        t, p = q.qtype, q.params
        tru = L.truth[q.qid]
        if t in ("MEAN", "WSUM", "THR"):
            if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
                cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
            else:
                cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
            est = 0.0
            for c, sk, w in zip(cids, sks, ws):
                lo, hi = at[c].mean_range[sk]
                n = counts[c].sum()
                est += w * (lo + (hi - lo) * float(counts[c] @ at[c].mean_vals[sk]) / n)
            if t == "THR":  # R1 finding 1: score the answer actually given
                tau, d = q.target["tau"], q.target["delta"]
                if abs(est - tau) <= d:
                    ok = abs(tru - tau) <= d
                else:
                    ok = (tru >= tau) if est >= tau else (tru < tau)
            else:
                ok = abs(est - tru) <= q.target["eps"]
        elif t == "MARG":
            c, S = q.circuits[0], tuple(p["subset"])
            ph = np.bincount(at[c].cell_of[S], weights=counts[c], minlength=2 ** len(S)) / counts[c].sum()
            ok = bool(np.max(np.abs(ph - tru)) <= q.target["eps"])
        else:  # TOPK
            c = q.circuits[0]
            ph = E._topk_counts(L, c, counts[c]) / counts[c].sum()
            k, g = p["k"], q.target["gamma"]
            R = np.lexsort((np.arange(len(ph)), -ph))[:k]
            pk = np.sort(tru)[::-1][k - 1]
            ok = bool(np.all(tru[R] >= pk - g))
        rep[q.qid] = (True, bool(ok))
    return rep


def run_def(L, rng, scen, shots=DEF_SHOTS):
    req = {c: shots for c in L.W.circuits}
    counts = {c: E.sample_batch(rng, L, c, shots) for c in L.W.circuits}
    return {"time": E.plan_time(req, L, scen, "jobs"), "shots": shots * len(req), "reports": plugin_reports(L, counts)}


# ---------------------------------------------------------------- B-ORACLE (a bound)

def _combined(L, c, comps):
    """Variance and mean under P_c of the per-shot value sum_{(sk, w) in comps} w * score_sk on circuit c."""
    at = L.atoms[c]
    y = np.zeros(len(at.probs))
    for sk, w in comps:
        lo, hi = at.mean_range[sk]
        y += w * (lo + (hi - lo) * at.mean_vals[sk])
    m = float(at.probs @ y)
    return max(float(at.probs @ (y * y)) - m * m, 0.0), m


def oracle_shots(L):
    from scipy.optimize import minimize
    shares = WL.alpha_shares(L.W, False)
    aq = {}
    for k, a in shares.items():
        aq[k[0]] = aq.get(k[0], 0.0) + a
    circs = sorted(L.W.circuits)
    lb = {c: 1.0 for c in circs}
    sums = []  # (V: {c: variance}, rhs)
    for q in L.W.queries:
        t, p, a = q.qtype, q.params, aq[q.qid]
        if t in ("MEAN", "WSUM", "THR"):
            if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
                cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
            else:
                cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
            by_c = {}
            for c, sk, w in zip(cids, sks, ws):
                by_c.setdefault(c, []).append((sk, w))
            vm = {c: _combined(L, c, comps) for c, comps in by_c.items()}
            if t == "THR":
                a_ = abs(sum(m for _, m in vm.values()) - q.target["tau"])
                h = max(a_, q.target["delta"] - a_)
            else:
                h = q.target["eps"]
            z = float(norm.ppf(1 - a / 2))
            r = (h / z) ** 2
            V = {c: v for c, (v, _) in vm.items() if v > 0}
            if len(V) == 1:
                (c, v), = V.items()
                lb[c] = max(lb[c], v / r)
            elif V:
                sums.append((V, r))
        elif t == "MARG":
            c, S = q.circuits[0], tuple(p["subset"])
            pc = L.marg_truth[(c, S)]
            z = float(norm.ppf(1 - a / len(pc) / 2))
            lb[c] = max(lb[c], z * z * float(np.max(pc * (1 - pc))) / q.target["eps"] ** 2)
        else:
            c = q.circuits[0]
            pt = np.sort(L.atoms[c].topk_true)[::-1]
            k, g = p["k"], q.target["gamma"]
            h = (pt[k - 1] - (pt[k] if len(pt) > k else 0.0) + g) / 2
            z = float(norm.ppf(1 - a / len(pt) / 2))
            lb[c] = max(lb[c], z * z * float(np.max(pt * (1 - pt))) / h ** 2)
    s = np.array([L.s_c[c] for c in circs])
    n0 = np.array([lb[c] for c in circs])
    for V, r in sums:  # feasible start: each sum constraint's own time-optimal split
        tot = sum(math.sqrt(v * L.s_c[c]) for c, v in V.items())
        for i, c in enumerate(circs):
            if c in V:
                n0[i] = max(n0[i], tot * math.sqrt(V[c] / L.s_c[c]) / r)
    n = n0
    if sums:
        idx = {c: i for i, c in enumerate(circs)}
        cons = [{"type": "ineq", "fun": (lambda u, V=V, r=r: 1.0 - sum(v / math.exp(u[idx[c]]) for c, v in V.items()) / r)}
                for V, r in sums]
        res = minimize(lambda u: float(s @ np.exp(u)) / float(s @ n0), np.log(n0), method="SLSQP",
                       bounds=[(math.log(lb[c]), None) for c in circs], constraints=cons,
                       options={"maxiter": 500, "ftol": 1e-12})
        cand = np.exp(res.x)
        for V, r in sums:  # restore exact feasibility (SLSQP tolerance) by scaling the constraint's circuits
            f = sum(v / cand[idx[c]] for c, v in V.items()) / r
            if f > 1:
                for c in V:
                    cand[idx[c]] *= f
        if float(s @ cand) < float(s @ n0):
            n = cand
    return {c: int(math.ceil(max(x, 1.0) - 1e-9)) for c, x in zip(circs, n)}


def run_oracle(L, rng, scen):
    req = oracle_shots(L)
    return {"time": E.plan_time(req, L, scen), "shots": int(sum(req.values())), "reports": None}


# ---------------------------------------------------------------- fixed-batch loop (B-PEEK, A-FIXBATCH)

def run_fixed_batch(L, rng, *, b, family, scen, budget=None, max_rounds=400, shot_cap=20_000_000):
    levels = WL.alpha_shares(L.W, True)
    I = E.Instances(L, levels, family)
    open_q = {q.qid: q for q in L.W.queries}
    reports, time_used, rounds, nshots = {}, 0.0, 0, 0
    while open_q and rounds < max_rounds and nshots <= shot_cap:
        circs = sorted({c for q in open_q.values() for c in q.circuits})
        jobs = E._jobs_for({c: int(b) for c in circs}, L, scen, "dp")
        cost = E._jobs_cost(jobs, L, scen)
        if budget is not None and time_used + cost > budget:
            break
        time_used += cost
        for m, pubs in jobs:
            for c in pubs:
                I.feed(c, E.sample_batch(rng, L, c, m), m)
                nshots += m
        rounds += 1
        for qid in list(open_q):
            cert, corr, _ = E.eval_query(open_q[qid], I, L, True)
            if cert:
                reports[qid] = (True, corr)
                del open_q[qid]
    for qid, q in open_q.items():
        _, corr, _ = E.eval_query(q, I, L, True)
        reports[qid] = (False, corr)
    return {"time": time_used, "rounds": rounds, "shots": int(nshots), "reports": reports}


def run_peek(L, rng, scen, b, budget=None):
    with families(topk_cls=TopkPeek):
        return run_fixed_batch(L, rng, b=b, family="peek", scen=scen, budget=budget)


def run_fixbatch(L, rng, scen, b, budget=None):
    return run_fixed_batch(L, rng, b=b, family="eb", scen=scen, budget=budget)


def run_hoeff(L, rng, ss_kw, budget=None):
    with families(HoeffMean, TopkHoeff):
        return E.run_adaptive(L, rng, budget=budget, **ss_kw)


# ---------------------------------------------------------------- B-AEQUO (Shlosberg et al., Quantum 2023; reimplemented)

def bayes_stats(n, s1, s2):
    """AEQuO's Bayesian estimates (Functions.py bayes_Mean / bayes_Var: Beta(1, 1) posterior of a +-1 Pauli) for a
    score normalised to [0, 1]: one pseudo-observation at each end of the range; returns (posterior mean, posterior
    expected variance) in normalised units. For a {0, 1} score this equals bayes_Mean / bayes_Var exactly (after the
    +-1 -> {0, 1} rescaling)."""
    a0 = n + 2.0
    m = (s1 + 1.0) / a0
    s2p = max((s2 + 1.0) / a0 - m * m, 0.0)
    return m, s2p * a0 / (a0 + 1.0)


def bf_allocate(m_prev, A, chunk):
    """Bucket filling (AEQuO's BF, paper §4): add `chunk` shots one at a time, each to the setting with the largest
    reduction of sum_c A_c / m_c (ties: lowest index). The t-th shot of setting c (t >= 1) reduces the cost by
    A_c / ((t - 1) t) (infinite for t = 1). Exact and fast (R1 finding 3):
    - every shot whose reduction exceeds a threshold g is taken (threshold found by bisection so that at most `chunk`
      shots qualify); these are exactly the first shots of the literal greedy order;
    - the remainder is completed greedily with a heap (index tie-break).
    tests/test_aequo_components.py compares the result with the literal one-shot-at-a-time loop."""
    import heapq
    m_prev = np.asarray(m_prev, dtype=np.int64)
    A = np.maximum(np.asarray(A, dtype=float), 1e-300)
    d = np.zeros(len(A), dtype=np.int64)
    zero = np.flatnonzero(m_prev == 0)
    if len(zero) >= chunk:  # infinite-reduction first shots fill the whole chunk (lowest index first)
        d[zero[:chunk]] = 1
        return d

    def taken(g):  # new shots with reduction > g
        with np.errstate(over="ignore"):
            x = (1.0 + np.sqrt(1.0 + 4.0 * A / g)) / 2.0  # t (t - 1) < A / g  <=>  t < x
        x = np.minimum(x, m_prev + chunk + 2.0)  # beyond this, the count already exceeds the chunk (no overflow)
        return np.maximum(np.ceil(x) - 1 - m_prev, 0).astype(np.int64)

    lo, hi = math.log(1e-300), math.log(float(A.max()) * 4 + 1.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if taken(math.exp(mid)).sum() > chunk:
            lo = mid
        else:
            hi = mid
    d = taken(math.exp(hi))

    def red(i):
        t = m_prev[i] + d[i] + 1
        return math.inf if t == 1 else A[i] / ((t - 1) * t)

    heap = [(-red(i), i) for i in range(len(A))]
    heapq.heapify(heap)
    for _ in range(int(chunk - d.sum())):
        _, i = heapq.heappop(heap)
        d[i] += 1
        heapq.heappush(heap, (-red(i), i))
    return d


def _bayes_setting(counts_x, U, coef):
    """AEQuO's Bayesian estimates for one measurement setting from its cumulative outcome counts (Functions.py
    bayes_Mean, bayes_Var, bayes_Cov for every Pauli term and pair of terms of the setting). U: outcomes x terms,
    True where the term's eigenvalue is +1; coef: the terms' coefficients in the observable. Returns (estimate of the
    setting's part of the observable, A = sum_{j,i} c_j c_i Q_ji)."""
    n = float(counts_x.sum())
    Uf = U.astype(float)
    x0 = Uf.T @ counts_x
    x1 = n - x0
    mean = (x0 - x1) / (n + 2)
    N11 = Uf.T @ (counts_x[:, None] * Uf)  # ++
    N10 = Uf.T @ (counts_x[:, None] * (1 - Uf))  # +-
    N01 = N10.T  # -+
    N00 = n - N11 - N10 - N01  # --
    den = (x0 + x1 + 2)
    p00 = 4 * np.outer(x0 + 1, x0 + 1) / np.outer(den, den)
    p01 = 4 * np.outer(x0 + 1, x1 + 1) / np.outer(den, den)
    p10 = 4 * np.outer(x1 + 1, x0 + 1) / np.outer(den, den)
    p11 = 4 * np.outer(x1 + 1, x1 + 1) / np.outer(den, den)
    Q = 4 * ((N11 + p00) * (N00 + p11) - (N10 + p01) * (N01 + p10)) / ((N11 + N10 + N01 + N00 + 4) *
                                                                       (N11 + N10 + N01 + N00 + 5))
    np.fill_diagonal(Q, 4 * (x0 + 1) * (x1 + 1) / ((n + 2) * (n + 3)))
    return float(coef @ mean), float(coef @ Q @ coef)


def run_aequo(L, rng, scen, indep_kw, m0_per_setting=1024, growth=2.0, max_rounds=40):
    """B-AEQUO: AEQuO's adaptive allocation for each WSUM query; every other query is answered by B-INDEP (indep_kw).
    Every registered WSUM is a weighted sum of Pauli-sum scores, one per circuit.

    Setup:
    - Each circuit is one measurement setting (clique). Its Pauli terms carry coefficients w_g x coef_j.
    - AEQuO's Bayesian mean, variance and covariance estimates (Functions.py formulas, R1 finding 2) are updated from
      the setting's cumulative outcome counts, drawn from the circuit's full outcome distribution (the source's
      sim_file).
    - (Delta O)^2 = sum_c A_c / m_c, with A_c = sum over the setting's term pairs of c_j c_i Q_ji (settings are disjoint).

    Rounds:
    - Shots are allocated by bucket filling (exact, `bf_allocate`).
    - The first round is m0_per_setting x #settings shots; each later round is `growth` times the previous one (the
      paper's chunks of increasing size, with l = growth - 1).
    - Each round's request is packed into jobs, as every policy's is.

    Stopping: when its own error estimate meets the target, z_q * Delta O <= eps, with z_q = Phi^-1(1 - alpha_q / 2).

    Reporting:
    - Reported: the interval O ± z_q Delta O. Certified if it met the target; correct if it covers the truth.
    - No anytime guarantee. The query's shots are its own (no sharing), as for B-INDEP."""
    shares = WL.alpha_shares(L.W, False)
    aq = {}
    for k_, a in shares.items():
        aq[k_[0]] = aq.get(k_[0], 0.0) + a
    reports, t_tot, s_tot = {}, 0.0, 0
    for q in L.W.queries:
        if q.qtype != "WSUM":
            r = E.run_adaptive(L, rng, shared=False, qsubset=[q], **indep_kw)
            reports.update(r["reports"])
            t_tot += r["time"]
            s_tot += r["shots"]
            continue
        p = q.params
        cs = sorted(set(q.circuits))
        U, coef, prob, cnt = {}, {}, {}, {}
        for c in cs:
            spec = L.W.circuits[c]
            k = int(spec["k"])
            x = WL.outcomes(k)
            masks, cf = [], []
            for cc, sk, w in zip(q.circuits, p["score_keys"], p["weights"]):
                if cc != c:
                    continue
                sd = spec["scores"][sk]
                if sd["kind"] != "pauli_sum":
                    raise ValueError(f"B-AEQUO needs Pauli-sum scores ({c}:{sk} is {sd['kind']})")
                for cf_j, m_j in sd["terms"]:
                    masks.append(int(m_j))
                    cf.append(float(w) * float(cf_j))
            U[c] = np.stack([(WL.popcount(x & np.uint32(m)) % 2) == 0 for m in masks], axis=1)
            coef[c] = np.array(cf)
            prob[c] = np.load(E.ROOT / spec["sim_file"])
            cnt[c] = np.zeros(2 ** k)
        z = float(norm.ppf(1 - aq[q.qid] / 2))
        chunk, cert = m0_per_setting * len(cs), False
        for _ in range(max_rounds):
            A = [_bayes_setting(cnt[c], U[c], coef[c])[1] for c in cs]
            d = bf_allocate([int(cnt[c].sum()) for c in cs], A, int(chunk))
            req = {c: int(k_) for c, k_ in zip(cs, d) if k_ > 0}
            jobs = E._jobs_for(req, L, scen, "dp")
            t_tot += E._jobs_cost(jobs, L, scen)
            for m, pubs in jobs:
                for c in pubs:
                    cnt[c] += rng.multinomial(m, prob[c])
                    s_tot += m
            est, var = 0.0, 0.0
            for c in cs:
                e_c, a_c = _bayes_setting(cnt[c], U[c], coef[c])
                est += e_c
                var += a_c / max(cnt[c].sum(), 1.0)
            half = z * math.sqrt(max(var, 0.0))
            if half <= q.target["eps"]:
                cert = True
                break
            chunk *= growth
        tru = L.truth[q.qid]
        reports[q.qid] = (cert, bool(est - half <= tru <= est + half))
    return {"time": t_tot, "shots": int(s_tot), "reports": reports}


# ---------------------------------------------------------------- B-STAB (Bisicchia et al., released code, unchanged)

_IE = None


def _ie():
    global _IE
    if _IE is None:
        import sys
        ext = str(E.ROOT / "derived" / "ext" / "quantum-incremental-execution")  # commit e0368ef
        if ext not in sys.path:
            sys.path.insert(0, ext)
        from src.inc_exc import incremental_execution as ie, stopping_criteria as sc
        _IE = (ie, sc)
    return _IE


def run_stab(L, rng, scen, *, theta, b, k, max_shots=2_000_000):
    """B-STAB: per circuit, Bisicchia et al.'s IncrementalExecution (commit e0368ef, unchanged) with their
    delta_distance_criterion (TVD between the cumulative distribution with and without the last batch < theta),
    constant_stability_criterion(k) and constant_next_shots(b), default_shots b. The runner draws outcomes of the
    circuit's distribution (the source's sim_file, full outcome space). Circuits run in parallel rounds: round i holds
    the i-th batch of every circuit still running, packed into jobs as the controller's requests are (dev model).
    Queries are answered plug-in from each circuit's stopped distribution (no guarantee)."""
    ie, sc = _ie()
    counts, batches = {}, {}
    for c in sorted(L.W.circuits):
        p = np.load(E.ROOT / L.W.circuits[c]["sim_file"])
        sizes = []

        def runner(*, shots, p=p, sizes=sizes):
            x = rng.choice(len(p), size=int(shots), p=p)
            u, n = np.unique(x, return_counts=True)
            sizes.append(int(shots))
            return {int(a): int(m) for a, m in zip(u, n)}

        inc = ie.IncrementalExecution(stopping_criterion=sc.delta_distance_criterion(threshold=theta),
                                      stability_criterion=sc.constant_stability_criterion(k),
                                      next_shots=sc.constant_next_shots(b), default_shots=b, max_shots=max_shots,
                                      verbose=False)
        cum = inc.run(runner=runner)
        out = np.array(list(cum.keys()), dtype=np.int64)
        w = np.array(list(cum.values()), dtype=float)
        at = L.atoms[c]
        a = at.atom_of[out]
        if np.any(a < 0):
            raise RuntimeError(f"{c}: sampled outcome outside the atoms")
        counts[c] = np.bincount(a, weights=w, minlength=len(at.probs))
        batches[c] = sizes
    t = 0.0
    for i in range(max(len(s) for s in batches.values())):
        req = {c: s[i] for c, s in batches.items() if i < len(s)}
        t += E._jobs_cost(E._jobs_for(req, L, scen, "dp"), L, scen)
    return {"time": t, "shots": int(sum(sum(s) for s in batches.values())), "reports": plugin_reports(L, counts),
            "rounds": max(len(s) for s in batches.values())}
