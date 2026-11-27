"""Amendment A5 (prereg/M1.md, registered 2026-11-24 #33).

Contents:
- lam_rule(rule): context manager selecting the EB sequences' predictable lambda rule
    "log"         the registered rule (no patch);
    "hor"         lambda = min(0.5, sqrt(2 log(2/a) / (s2_prev * t_end)))  (no log(1+t) factor);
    "state"       lambda_b = argmin_{0<lam<=0.5} (A + b v g(lam)) / (D + b lam), A = log(2/a) + S_vpsi, D = S_l;
    "state_split" as "state"; the pilot is fed to the sequences in two sub-batches (run loop).
  Any lambda computed from data before its batch is predictable, so the guarantee is unchanged.
- predict_need(): the projected-interval need predictor (rules "state", "state_split"; and the terminal comparator).
- run_a5(): a copy of engine.run_adaptive's loop (engine.py unchanged) with
    term=None     no terminal stage (A-NOTERM under the chosen rule);
    term="frozen" the engine's registered terminal stage (used ONLY by the equivalence tests);
    term="a5"     the A5 terminal stage: fresh-batch EB interval at r a (sequence at (1 - r) a), admission by
                  C_T <= s C_cont, A3's pilot cap, 5 % committed-work allowance.
- run_indep_a5(): B-INDEP's loop around run_a5 (fresh state per query, independent shot streams per query).
- b2stage_split(): B-2STAGE with the UCB / interval split nu2 (nu2 = 0.5 is the registered B-2STAGE).
- streams(): per-circuit shot streams (prefix-consistent common random numbers across policies).
"""
from __future__ import annotations

import contextlib
import copy
import math

import numpy as np

from shotstop import engine as E
from shotstop import workload as WL
from shotstop.cs import EBMean, TopkEB

LAM_C = 0.5
SPLIT_FIRST = 256
RULES = ("log", "hor", "state", "state_split", "pred")
_HOR = {}  # rule "pred": id(sequence object) -> absolute predicted stopping horizon set by the run loop at plan time


# ---------------------------------------------------------------- lambda rules

def g(lam):
    return -np.log1p(-lam) - lam


def lam_state(A, D, b, v, c=LAM_C):
    """argmin_{0<lam<=c} (A + b v g(lam)) / (D + b lam), elementwise. The derivative's sign is that of
    F(lam) = v[(D + b lam) lam / (1 - lam) - b g(lam)] - A, which is increasing with F(0) = -A < 0: 30-step bisection;
    lam = c when F(c) <= 0."""
    A = np.asarray(A, dtype=float)
    D = np.asarray(D, dtype=float)
    v = np.asarray(v, dtype=float)
    A, D, v = np.broadcast_arrays(A, D, v)
    b = float(b)

    def F(lam):
        return v * ((D + b * lam) * lam / (1 - lam) - b * g(lam)) - A

    lo = np.zeros(A.shape)
    hi = np.full(A.shape, c)
    top = F(hi) <= 0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        pos = F(mid) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return np.where(top, c, 0.5 * (lo + hi))


def _lam(rule, a, S_vpsi, S_l, n0, b, s2, c=LAM_C, obj=None):
    t_end = n0 + b
    if rule == "pred":  # state-aware, tuned to the predicted stopping horizon (>= this batch) set before the batch
        T = _HOR.get(id(obj), t_end) if obj is not None else t_end
        return lam_state(math.log(2 / a) + S_vpsi, S_l, max(b, T - n0), s2, c)
    if rule == "log":
        return np.minimum(np.sqrt(2 * math.log(2 / a) / (s2 * t_end * math.log(1 + t_end))), c)
    if rule == "hor":
        return np.minimum(np.sqrt(2 * math.log(2 / a) / (s2 * t_end)), c)
    return lam_state(math.log(2 / a) + S_vpsi, S_l, b, s2, c)


def _eb_update(self, nb, bsum, bsumsq, rule):
    """EBMean.update with the chosen predictable lambda; the rest is the registered update verbatim."""
    if nb <= 0:
        return
    t_end = self.n + nb
    lam = float(_lam(rule, self.alpha, self.S_vpsi, self.S_l, self.n, nb, self._sigma2_hat(), self.c, self))
    m = self._mu_hat()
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
    if self.lo > self.hi:
        self.lo = self.hi = 0.5 * (self.lo + self.hi)


def _topk_s2(o):
    n0 = o.n
    if n0 == 0:
        return np.full_like(o.cnt, 0.25)
    m = o.cnt / n0
    return (0.25 + n0 * m * (1 - m)) / (n0 + 1)


def _topk_update(self, nb, id_counts, rule):
    """TopkEB.update with the chosen predictable lambda; the rest is the registered update verbatim."""
    if nb <= 0:
        return
    n0, t_end = self.n, self.n + nb
    lam = np.asarray(_lam(rule, self.alpha_x, self.S_vpsi, self.S_l, n0, nb, _topk_s2(self), self.c, self),
                     dtype=float)
    mu = (0.5 + self.cnt) / (n0 + 1)
    b = id_counts.astype(float)
    v_sum = 4.0 * (b - 2 * mu * b + nb * mu * mu)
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


@contextlib.contextmanager
def lam_rule(rule):
    assert rule in RULES, rule
    if rule == "log":
        yield
        return
    r = "state" if rule == "state_split" else rule
    eu, tu = EBMean.update, TopkEB.update
    _HOR.clear()
    EBMean.update = lambda self, nb, bsum, bsumsq: _eb_update(self, nb, bsum, bsumsq, r)
    TopkEB.update = lambda self, nb, ids: _topk_update(self, nb, ids, r)
    try:
        yield
    finally:
        EBMean.update, TopkEB.update = eu, tu
        _HOR.clear()


# ---------------------------------------------------------------- projected-interval need predictor

def _proj(o, b, rule):
    """A copy of sequence o projected b shots ahead under the rule (forecast only; never fed back)."""
    p = copy.copy(o)
    if b <= 0 or o.n == 0:
        return p
    r = "state" if rule in ("state_split", "pred") else rule
    if isinstance(o, TopkEB):
        mu = o.cnt / o.n
        s2 = _topk_s2(o)
        lam = np.asarray(_lam(r, o.alpha_x, o.S_vpsi, o.S_l, o.n, b, s2, o.c), dtype=float)
        A = math.log(2 / o.alpha_x) + o.S_vpsi
        H = (A + b * s2 * g(lam)) / (o.S_l + b * lam)
        cen = (o.S_lx + b * lam * mu) / (o.S_l + b * lam)
        p.lo = np.maximum(o.lo, np.maximum(cen - H, 0.0))
        p.hi = np.minimum(o.hi, np.minimum(cen + H, 1.0))
        bad = p.lo > p.hi
        if np.any(bad):
            mid = 0.5 * (p.lo[bad] + p.hi[bad])
            p.lo[bad] = mid
            p.hi[bad] = mid
        p.cnt = o.cnt + b * mu
        p.n = o.n + b
        return p
    mu = o.sx / o.n
    s2 = o._sigma2_hat()
    lam = float(_lam(r, o.alpha, o.S_vpsi, o.S_l, o.n, b, s2, o.c))
    A = math.log(2 / o.alpha) + o.S_vpsi
    H = (A + b * s2 * float(g(lam))) / (o.S_l + b * lam)
    cen = (o.S_lx + b * lam * mu) / (o.S_l + b * lam)
    p.lo = max(o.lo, max(cen - H, 0.0))
    p.hi = min(o.hi, min(cen + H, 1.0))
    if p.lo > p.hi:
        p.lo = p.hi = 0.5 * (p.lo + p.hi)
    p.n = o.n + b
    return p


class _ProxyI:
    def __init__(self, objs):
        self.objs = objs


def _cid(key):
    f = key if key[0] in ("mean", "cell", "dkw") else key[1:]
    return f[1]


def predict_need(q, I, L, shared, rule):
    """Per-circuit remaining need of q: the current predictor's allocation shape, rescaled by the smallest scale s at
    which the projected intervals certify q under its actual answer rule (registered A5 R3 predictor)."""
    cert, _, base = E.eval_query(q, I, L, shared)
    base = {c: max(v, 0.0) for c, v in base.items()}
    if cert or not any(v > 0 for v in base.values()):
        return base
    keys = [E.inst_key(q, f, shared) for f in WL.component_functionals(q)]

    def certifies(s):
        objs = dict(I.objs)
        for k in keys:
            objs[k] = _proj(I.objs[k], int(math.ceil(s * base.get(_cid(k), 0.0))), rule)
        return E.eval_query(q, _ProxyI(objs), L, shared)[0]

    lo, hi = -10.0, 6.0
    if not certifies(2.0 ** hi):
        return base
    if certifies(2.0 ** lo):
        s = 2.0 ** lo
    else:
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if certifies(2.0 ** mid):
                hi = mid
            else:
                lo = mid
        s = 2.0 ** hi
    return {c: v * s for c, v in base.items()}


# ---------------------------------------------------------------- fresh-batch EB terminal interval (A5)

def _vt(o):
    """Pre-stage regularised residual-variance forecast (positive)."""
    return _topk_s2(o) if isinstance(o, TopkEB) else o._sigma2_hat()


def _mt(o):
    """Pre-stage empirical mean (TOPK: per outcome)."""
    if isinstance(o, TopkEB):
        return o.cnt / max(o.n, 1)
    return o.sx / o.n if o.n > 0 else 0.5


def ebT_half(v, N, a):
    lam = lam_state(math.log(2 / a), 0.0, N, v)
    return (math.log(2 / a) + N * np.asarray(v) * g(lam)) / (N * lam)


def ebT_n(v, e, a):
    """Smallest N whose fresh-batch EB half-width (N v in place of Q_T) is <= e."""
    if float(ebT_half(v, 1, a)) <= e:
        return 1
    hi = 2
    while float(ebT_half(v, hi, a)) > e:
        hi *= 2
        if hi > 2 ** 40:
            return hi
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if float(ebT_half(v, mid, a)) <= e:
            hi = mid
        else:
            lo = mid
    return hi


def term_need_a5(q, cid, I, L, aT, shared):
    """engine.term_need's allocation logic with the fresh-batch EB sizing and the CURRENT sequence state."""
    keys = [E.inst_key(q, f, shared) for f in WL.component_functionals(q)]
    V = {"_range": {}}
    for k in keys:
        V[k] = _vt(I.objs[k])
        f = k if k[0] in ("mean", "cell", "dkw") else k[1:]
        if f[0] == "mean":
            lo_r, hi_r = L.atoms[f[1]].mean_range[f[2]]
            V["_range"][k] = hi_r - lo_r
    bn = E.bern_n
    E.bern_n = ebT_n
    try:
        return E.term_need(q, cid, V, aT, shared)
    finally:
        E.bern_n = bn


def apply_terminal_a5(L, I, cid, counts, snap, aT):
    """Intersect every instance on cid with its fresh-batch EB interval from the terminal batch (N = counts.sum();
    m, v from the pre-stage snapshot; lambda_T from N and v)."""
    N = int(round(counts.sum()))
    if N < 1:
        return
    for key, f in I.by_circuit.get(cid, []):
        o = I.objs[key]
        m, v = snap[key]
        if f[0] == "dkw":
            a = aT[key] / len(L.atoms[cid].topk_true)
            x = E._topk_counts(L, cid, counts)
            lam = lam_state(math.log(2 / a), 0.0, N, v)
            Q = x * (1 - m) ** 2 + (N - x) * m ** 2
            h = (math.log(2 / a) + g(lam) * Q) / (N * lam)
            yb = x / N
            o.lo = np.maximum(o.lo, yb - h)
            o.hi = np.minimum(o.hi, yb + h)
            bad = o.lo > o.hi
            if np.any(bad):
                mid = 0.5 * (o.lo[bad] + o.hi[bad])
                o.lo[bad] = mid
                o.hi[bad] = mid
        else:
            a = aT[key]
            vals = E._key_vals(L, f)
            lam = float(lam_state(math.log(2 / a), 0.0, N, v))
            Q = float(counts @ ((vals - m) ** 2))
            h = (math.log(2 / a) + float(g(lam)) * Q) / (N * lam)
            yb = float(counts @ vals) / N
            o.lo = max(o.lo, yb - h)
            o.hi = min(o.hi, yb + h)
            if o.lo > o.hi:
                o.lo = o.hi = 0.5 * (o.lo + o.hi)


# ---------------------------------------------------------------- shot streams (common random numbers)

class _Streams:
    def __init__(self, L, seed_fn):
        self.L, self.seed_fn, self.st = L, seed_fn, {}

    def draw(self, cid, nb):
        if cid not in self.st:
            p = np.asarray(self.L.atoms[cid].probs, dtype=float)
            cdf = np.cumsum(p)
            cdf /= cdf[-1]
            self.st[cid] = [self.seed_fn(cid), cdf, np.empty(0, dtype=np.int64), 0]
        s = self.st[cid]
        rng, cdf, buf, pos = s
        if pos + nb > len(buf):
            extra = max(pos + nb - len(buf), 65536)
            new = np.searchsorted(cdf, rng.random(extra), side="right")
            new = np.minimum(new, len(cdf) - 1)
            buf = np.concatenate([buf[pos:], new])
            pos = 0
            s[2] = buf
        out = np.bincount(buf[pos:pos + nb], minlength=len(cdf)).astype(float)
        s[3] = pos + nb
        return out


@contextlib.contextmanager
def streams(L, seed_fn):
    """E.sample_batch reads consecutive shots of a per-circuit stream (seed_fn(cid) -> Generator)."""
    S = _Streams(L, seed_fn)
    sb = E.sample_batch
    E.sample_batch = lambda rng, L_, cid, nb: S.draw(cid, nb)
    try:
        yield S
    finally:
        E.sample_batch = sb


# ---------------------------------------------------------------- the run loop

def run_a5(L, rng, *, shared=True, family="eb", scen=E.SCENARIOS["mid"], budget=None, qsubset=None,
           max_rounds=200, shot_cap=20_000_000, pack_mode="dp", growth="double", kappa=3.0, margin=1.2,
           pilot=E.PILOT, budget_select=True, rule="log", term=None, rho=0.5, lam_t=1.0, r=0.1, s=1.0,
           cap=32, allow=0.05, log=None, cap_mult=1.0, **_ignored):
    """engine.run_adaptive's loop (scheduler="ctrl") with the A5 options; see the module docstring.
    rule="log", term=None reproduces A-NOTERM; rule="log", term="frozen" reproduces the registered SHOTSTOP."""
    W = L.W
    qs = qsubset if qsubset is not None else W.queries
    levels_all = WL.alpha_shares(W, shared)
    keys = set()
    for q in qs:
        for f in WL.component_functionals(q):
            keys.add(E.inst_key(q, f, shared))
    a_job, a_pub, beta, _ceil = E._scn(scen)
    Ifull = None
    if term == "frozen":
        lvT = {k: rho * levels_all[k] / 2 for k in keys}
        I = E.Instances(L, {k: (1 - rho) * levels_all[k] for k in keys}, family)
        pilot_counts, V = {}, None
    elif term == "a5":
        aT = {k: r * levels_all[k] for k in keys}
        I = E.Instances(L, {k: (1 - r) * levels_all[k] for k in keys}, family)
        Ifull = E.Instances(L, {k: levels_all[k] for k in keys}, family)  # shadow: scheduling forecasts only
        snaps, D_extra, B_ord = {}, 0.0, 0.0
    else:
        I = E.Instances(L, {k: levels_all[k] for k in keys}, family)
    done_t = set()
    proj = rule in ("state", "state_split", "pred")
    split = rule == "state_split"
    circs = sorted({c for q in qs for c in q.circuits})
    nshots = {c: 0 for c in circs}
    open_q = {q.qid: q for q in qs}
    reports = {}
    time_used, rounds = 0.0, 0

    def cost(req):
        return E._jobs_cost(E._jobs_for(req, L, scen, pack_mode), L, scen) if req else 0.0

    with lam_rule(rule):
        while open_q and rounds < max_rounds:
            term_now = set()
            if rounds == 0:
                req = {c: pilot for c in circs if any(c in q.circuits for q in open_q.values())}
                if term == "a5":
                    B_ord += cost(req)
            else:
                need, need_q = {}, {}
                for q in open_q.values():
                    nd = predict_need(q, I, L, shared, rule) if proj else E.eval_query(q, I, L, shared)[2]
                    need_q[q.qid] = nd
                    for c, v in nd.items():
                        need[c] = max(need.get(c, 0.0), v)
                req = {}
                for c, v in need.items():
                    if v <= 0:
                        continue
                    if growth == "cost" and L.s_c[c] * v * margin <= kappa * scen[0]:
                        rr = int(math.ceil(v * margin))
                    elif cap_mult == 1.0:
                        rr = int(math.ceil(min(v, max(nshots[c], pilot))))
                    else:  # Amendment A7: growth cap cap_mult x the circuit's shots (inf: no cap), margin as above
                        rr = int(math.ceil(min(v * margin, cap_mult * max(nshots[c], pilot))))
                    req[c] = max(rr, 64)
                if isinstance(growth, tuple) and growth[0] == "geo":
                    # CONF-R B-GEO-g: blind geometric growth; every circuit an open query reads grows its total x g,
                    # whatever the predicted need (the need above is unused)
                    req = {c: max(int(math.ceil((growth[1] - 1.0) * max(nshots[c], pilot))), 64)
                           for c in sorted({c for q in open_q.values() for c in q.circuits})}
                if term == "frozen" and V is not None:
                    for c in sorted(req):
                        if c in done_t:
                            continue
                        nT = max((E.term_need(q, c, V, lvT, shared) for q in open_q.values() if c in q.circuits),
                                 default=0)
                        if 0 < nT <= lam_t * need[c]:
                            req[c] = nT
                            term_now.add(c)
                if term == "a5" and req:
                    C0 = cost(req)
                    B_ord += C0
                    cur, nreq = dict(req), len(req)
                    for c in sorted(req):
                        if c in done_t:
                            continue
                        oq = [q for q in open_q.values() if c in q.circuits]
                        nT = max((term_need_a5(q, c, I, L, aT, shared) for q in oq), default=0)
                        if nT <= 0:
                            continue
                        if nshots[c] <= pilot and nT > cap * pilot:  # A3 safeguard (pilot-only data)
                            continue
                        n_split = max((_pred_c(q, c, I, L, shared, rule) for q in oq), default=0.0)
                        n_full = max((_pred_c(q, c, Ifull, L, shared, rule) for q in oq), default=0.0)
                        n_cont = min(n_split, n_full)
                        c_T = beta * L.s_c[c] * nT + a_job / nreq
                        k, acc, nh = 0, 0.0, nshots[c]
                        while acc < n_cont and k < 60:
                            rem = n_cont - acc
                            if growth == "cost" and L.s_c[c] * rem * margin <= kappa * scen[0]:
                                k += 1
                                break
                            step = min(rem, max(nh, pilot))
                            acc += step
                            nh += step
                            k += 1
                        c_cont = beta * L.s_c[c] * n_cont + k * a_job / nreq
                        if log is not None:
                            log.append({"round": rounds, "cid": c, "nT": int(nT), "n_cont": float(n_cont),
                                        "n_split": float(n_split), "n_full": float(n_full), "c_T": c_T,
                                        "c_cont": c_cont})
                        if c_T > s * c_cont:
                            continue
                        trial = {**cur, c: int(nT)}
                        if D_extra + max(cost(trial) - C0, 0.0) > allow * B_ord:
                            continue
                        cur = trial
                        term_now.add(c)
                        snaps[c] = {key: (_mt(I.objs[key]), _vt(I.objs[key])) for key, _ in I.by_circuit.get(c, [])}
                    if term_now:
                        D_extra += max(cost(cur) - C0, 0.0)
                        if log is not None:
                            log.append({"round": rounds, "terminal": sorted(term_now)})
                    req = cur
                if not req:
                    req = {c: 64 for c in {c for q in open_q.values() for c in q.circuits}}
                elif budget is not None and budget_select and cost(req) > budget - time_used:
                    req, term_now = E._budget_select(open_q, need_q, req, term_now, budget - time_used, L, scen,
                                                     pack_mode, margin)
                    if not req:
                        break
            if rule == "pred" and rounds > 0:  # predicted stopping horizon per sequence, fixed before the draws
                for c, rq in req.items():
                    T = nshots[c] + (rq if c in term_now else max(rq, int(math.ceil(need.get(c, 0.0)))))
                    for key, _f in I.by_circuit.get(c, []):
                        A5_set_h(I.objs[key], T)
                        if Ifull is not None:
                            A5_set_h(Ifull.objs[key], T)
            jobs = E._jobs_for(req, L, scen, pack_mode)
            if budget is not None:
                planned = sum(E.job_time(m, pubs, L.s_c, scen) for m, pubs in jobs)
                while jobs and time_used + planned > budget:
                    jobs.sort(key=lambda j: E.job_time(j[0], j[1], L.s_c, scen))
                    jobs.pop()
                    planned = sum(E.job_time(m, pubs, L.s_c, scen) for m, pubs in jobs)
                if not jobs:
                    break
            tb = {}
            for m, pubs in jobs:
                time_used += E.job_time(m, pubs, L.s_c, scen)
                for c in pubs:
                    if split and rounds == 0 and m > SPLIT_FIRST:
                        parts = [E.sample_batch(rng, L, c, SPLIT_FIRST), E.sample_batch(rng, L, c, m - SPLIT_FIRST)]
                        for cnt_p, nb_p in zip(parts, (SPLIT_FIRST, m - SPLIT_FIRST)):
                            I.feed(c, cnt_p, nb_p)
                            if Ifull is not None:
                                Ifull.feed(c, cnt_p, nb_p)
                        cnt = parts[0] + parts[1]
                    else:
                        cnt = E.sample_batch(rng, L, c, m)
                        I.feed(c, cnt, m)
                        if Ifull is not None:
                            Ifull.feed(c, cnt, m)
                    nshots[c] += m
                    if (term == "frozen" and (rounds == 0 or c in term_now)) or (term == "a5" and c in term_now):
                        tb[c] = tb.get(c, 0) + cnt
            if term == "frozen":
                if rounds == 0:
                    pilot_counts = tb
                    V = E.pilot_var_ucbs(L, I, pilot_counts, lvT)
                    V["_range"] = {}
                    for k in keys:
                        f = k if k[0] in ("mean", "cell", "dkw") else k[1:]
                        if f[0] == "mean":
                            lo_r, hi_r = L.atoms[f[1]].mean_range[f[2]]
                            V["_range"][k] = hi_r - lo_r
                else:
                    for c in term_now:
                        if c in tb:
                            E.apply_terminal(L, I, c, tb[c], V, lvT)
                        done_t.add(c)
            elif term == "a5":
                for c in term_now:
                    if c in tb:
                        apply_terminal_a5(L, I, c, tb[c], snaps[c], aT)
                    done_t.add(c)
            rounds += 1
            for qid in list(open_q):
                cert, corr, _ = E.eval_query(open_q[qid], I, L, shared)
                if cert:
                    reports[qid] = (True, corr)
                    del open_q[qid]
            if sum(nshots.values()) > shot_cap:
                break
        for qid, q in open_q.items():
            cert, corr, _ = E.eval_query(q, I, L, shared)
            reports[qid] = (False, corr)
    return {"time": time_used, "rounds": rounds, "shots": int(sum(nshots.values())), "reports": reports}


def A5_set_h(o, T):
    _HOR[id(o)] = T


def _pred_c(q, c, I, L, shared, rule):
    """Projected-interval need of q on circuit c (the A5 comparator always uses the projected predictor, with the
    chosen rule's lambda for the projection)."""
    return predict_need(q, I, L, shared, "state" if rule in ("state_split", "pred") else rule).get(c, 0.0)


def run_indep_a5(L, rng, kw, budget=None, order="cost", seed_fn=None):
    """B-INDEP's loop (same order and per-query budgets as engine.run_indep) around run_a5 with a fresh state per
    query. seed_fn(qid, cid) -> Generator gives each query its own shot streams (None: the caller's sampler)."""
    scen = kw.get("scen", E.SCENARIOS["mid"])
    tot_t, tot_r, tot_s, reps = 0.0, 0, 0, {}
    qs = list(L.W.queries)
    if budget is not None and order == "cost":
        qs.sort(key=lambda q: (E.plan_time(E.bfix_shots(L, [q]), L, scen), q.qid))
    for q in qs:
        rem = None if budget is None else max(budget - tot_t, 0.0)
        if rem is not None and rem <= 0:
            reps[q.qid] = (False, True)
            continue
        ctx = streams(L, lambda cid, _q=q.qid: seed_fn(_q, cid)) if seed_fn is not None else contextlib.nullcontext()
        with ctx:
            r_ = run_a5(L, rng, **{**kw, "shared": False, "budget": rem, "qsubset": [q]})
        tot_t += r_["time"]
        tot_r += r_["rounds"]
        tot_s += r_["shots"]
        reps.update(r_["reports"])
    return {"time": tot_t, "rounds": tot_r, "shots": tot_s, "reports": reps}


# ---------------------------------------------------------------- B-2STAGE with a tunable split

def b2stage_split(L, rng, pilot=1024, nu2=0.5):
    """engine.b2stage_shots with the variance UCB at nu2 * a and the stage-2 Bernstein interval at (1 - nu2) * a
    (nu2 = 0.5 is the registered B-2STAGE; same formulas otherwise)."""
    lv = WL.alpha_shares(L.W, True)
    stats = {c: E.sample_batch(rng, L, c, pilot) for c in L.atoms}
    pil = {c: pilot for c in L.atoms}
    req = {}

    def n_bern(var_ucb, eps, a2):  # two-sided Bernstein at level a2
        Lg = math.log(2 / a2)
        A = math.sqrt(2 * var_ucb * Lg)
        return ((A + math.sqrt(A * A + 4 * eps * Lg / 3)) / (2 * eps)) ** 2

    def var_ucb(vals, cnt, d):
        n = cnt.sum()
        m = (cnt @ vals) / n
        s2 = max((cnt @ (vals * vals)) / n - m * m, 0.0) * n / (n - 1)
        return min((math.sqrt(s2) + math.sqrt(2 * math.log(2 / d) / (n - 1))) ** 2, 0.25)  # as the engine

    for q in L.W.queries:
        t, p = q.qtype, q.params
        if t in ("MEAN", "WSUM", "THR"):
            if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
                cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
            else:
                cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
            eps = q.target["eps"] if t != "THR" else q.target["delta"] / 2
            Rg = [L.atoms[c].mean_range[sk][1] - L.atoms[c].mean_range[sk][0] for c, sk in zip(cids, sks)]
            u = [(R * R / max(abs(w), 1e-12)) ** (1 / 3) for R, w in zip(Rg, ws)]
            scale = eps / sum(abs(w) * ui for w, ui in zip(ws, u))
            for c, sk, R, ui in zip(cids, sks, Rg, u):
                a = lv[("mean", c, sk)]
                e = scale * ui / R
                v = var_ucb(L.atoms[c].mean_vals[sk], stats[c], nu2 * a)
                req[c] = max(req.get(c, 0), int(math.ceil(n_bern(v, e, (1 - nu2) * a))))
        elif t == "MARG":
            c, S_ = q.circuits[0], tuple(p["subset"])
            for y in range(2 ** len(S_)):
                a = lv[("cell", c, S_, y)]
                vals = (L.atoms[c].cell_of[S_] == y).astype(float)
                v = var_ucb(vals, stats[c], nu2 * a)
                req[c] = max(req.get(c, 0), int(math.ceil(n_bern(v, q.target["eps"], (1 - nu2) * a))))
        else:
            c = q.circuits[0]
            a = lv[("dkw", c, "topk")]
            gam = q.target["gamma"]
            n = math.log(2 / a) / (2 * (gam / 4) ** 2)
            if E.TOPK_FAMILY == "eb":
                at = L.atoms[c]
                S_ = len(at.topk_true)
                mk = at.topk_id >= 0
                cnt = np.bincount(at.topk_id[mk], weights=stats[c][mk], minlength=S_)
                npil = stats[c].sum()
                ph = cnt / npil
                ucb = np.minimum((np.sqrt(ph * (1 - ph) * npil / (npil - 1))
                                  + math.sqrt(2 * math.log(2 * S_ / (nu2 * a)) / (npil - 1))) ** 2, 0.25)
                n = min(n, n_bern(float(ucb.max()), gam / 2, (1 - nu2) * a / S_))
            req[c] = max(req.get(c, 0), int(math.ceil(n)))
    return pil, req
