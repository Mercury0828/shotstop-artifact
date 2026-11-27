"""Uniform acquired-exposure EB confidence sequences (K3 repair
DESIGN_DECISIONS #36). DEVELOPMENT CODE: the construction and its constants are frozen on development SIM data before
any drift evaluation; the proof is in the paper.

Target (Theorem 1′): for a [0,1]-valued functional phi of circuit c, theta_n = (1/n) sum_{i<=n} mu_i with
mu_i = E[X_i | F_{i-1}] (the circuit's conditional laws may drift arbitrarily with the global history).

Construction (one functional, two-sided level a):
  statistics  n, S = sum x, V = sum (x - m_i)^2, with a predictable centring m_i (frozen per batch);
  mixture     M_n^+(theta) = sum_k w_k exp(lam_k n (xbar - theta) - g(lam_k) V),  g(l) = -log(1 - l) - l,
              over a fixed grid lam_1 < ... < lam_K (log-spaced on [lam_lo, LAM_HI], equal weights w_k = 1/K),
              chosen BEFORE any shot from the registered query tolerances only (no data);
  boundary    u(V) = the u >= 0 with log sum_k w_k exp(lam_k u - g(lam_k) V) = log(2/a)  (bisection);
  interval    [xbar - u(V)/n, xbar + u(V)/n] ∩ [0, 1]; the lower side uses M_n^-, symmetric.
  Each exp(+-lam (X_i - mu_i) - g(lam)(X_i - m_i)^2) has conditional mean <= 1 for predictable m_i in [0,1] and
  lam in [0,1) (Howard et al. 2021, App. A.8 / Fan et al.); a fixed mixture of such products is a nonnegative
  supermartingale; Ville at a/2 per side. The weights on the shots are uniform (lam constant over time inside each
  component), so the target is the uniform exposure average. NO running intersection across prefixes (ruling §2.2).

Centring: m for a batch = the previous batch's regularised mean (0.5 + prev_sum) / (prev_nb + 1); 0.5 for the first
batch (predictable; tracks drift between jobs; ruling §3.3).

Grid lower end: lam_lo = max(LAM_FLOOR, LO_MULT * tol01), tol01 = the smallest registered tolerance of any query that
reads the functional, on the functional's [0,1] scale (MEAN eps/R, THR delta/(2R), WSUM eps/(sum|w|R) or
delta/(2 sum|w|R), MARG eps, TOPK gamma/2). LAM_HI = 0.5, K = 24, LO_MULT = 2 (development defaults).
"""
from __future__ import annotations

import contextlib
import math

import numpy as np

from shotstop import engine as E
from shotstop import workload as WL
from shotstop.cs import EBMean, TopkEB

LAM_HI = 0.5
LAM_FLOOR = 1e-4
LO_MULT = 2.0
K = 24
BISECT = 40
MODE = "mix"  # "mix": the mixture M<m> candidates; "grid": candidate G (ruling §3.2 lambda-grid union)
GK = np.arange(40)
GLAM = 2.0 ** (-GK - 1)
GLW = -np.log((GK + 1.0) * (GK + 2.0))


def g(lam):
    return -np.log1p(-lam) - lam


def grid(lam_lo, lam_hi=None, k=None):
    lam_hi = LAM_HI if lam_hi is None else lam_hi
    k = K if k is None else k
    lam_lo = min(max(lam_lo, LAM_FLOOR), lam_hi)
    return np.geomspace(lam_lo, lam_hi, k) if lam_lo < lam_hi else np.array([lam_hi])


def boundary_grid(V, a):
    """Candidate G: u(V) = min_k (log(2 / (a w_k)) + g(lam_k) V) / lam_k, lam_k = 2^-(k+1), w_k = 1/((k+1)(k+2))."""
    V = np.asarray(V, dtype=float)
    return ((math.log(2.0 / a) - GLW + g(GLAM) * V[..., None]) / GLAM).min(-1)


def bnd(V, a, lam):
    return boundary_grid(V, a) if lam is None else boundary(V, a, lam)


def boundary(V, a, lam):
    """u(V) for an array V (any shape): smallest u >= 0 with log mean_k exp(lam_k u - g(lam_k) V) >= log(2/a)."""
    V = np.asarray(V, dtype=float)
    lw = -math.log(len(lam))
    tgt = math.log(2.0 / a)
    gl = g(lam)
    # upper bracket: the largest-lam component alone (mixture >= w_K * component)
    hi = (tgt - lw + gl[-1] * V) / lam[-1]
    lo = np.zeros_like(V)
    Vx = V[..., None]
    for _ in range(BISECT):
        mid = 0.5 * (lo + hi)
        z = lw + lam * mid[..., None] - gl * Vx
        zm = z.max(-1)
        f = zm + np.log(np.exp(z - zm[..., None]).sum(-1)) - tgt
        up = f >= 0
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    return hi


class UEBMean(EBMean):
    """Scalar uniform-target EB sequence; same interface as cs.EBMean (n, lo, hi, update, half_width, interval)."""

    __slots__ = ("lam", "V", "m_next")

    def __init__(self, alpha: float, lam_lo: float = 1e-3):
        super().__init__(alpha)
        self.lam = grid(lam_lo) if MODE == "mix" else None
        self.V = 0.0
        self.m_next = 0.5

    def update(self, nb: int, bsum: float, bsumsq: float):
        if nb <= 0:
            return
        m = self.m_next
        self.V += bsumsq - 2 * m * bsum + nb * m * m
        self.n += nb
        self.sx += bsum
        self.sxx += bsumsq
        self.m_next = (0.5 + bsum) / (nb + 1)
        u = float(bnd(np.array(max(self.V, 0.0)), self.alpha, self.lam))
        xb = self.sx / self.n
        self.lo, self.hi = max(0.0, xb - u / self.n), min(1.0, xb + u / self.n)


class UTopkEB(TopkEB):
    """One uniform-target EB sequence per outcome of the registered support, level alpha / |support| each (union
    bound), all on the circuit's common prefix; answer rule unchanged (engine.eval_query, TopkEB branch)."""

    def __init__(self, alpha: float, support: int, lam_lo: float = 1e-3):
        super().__init__(alpha, support)
        self.lam = grid(lam_lo) if MODE == "mix" else None
        self.V = np.zeros(support)
        self.m_next = np.full(support, 0.5)

    def update(self, nb: int, id_counts: np.ndarray):
        if nb <= 0:
            return
        b = id_counts.astype(float)
        m = self.m_next
        self.V += b - 2 * m * b + nb * m * m  # x in {0,1}
        self.cnt += b
        self.n += nb
        self.m_next = (0.5 + b) / (nb + 1)
        u = bnd(np.maximum(self.V, 0.0), self.alpha_x, self.lam)
        xb = self.cnt / self.n
        self.lo = np.maximum(0.0, xb - u / self.n)
        self.hi = np.minimum(1.0, xb + u / self.n)


# ---------------------------------------------------------------- registered tolerances (pre-data)

def tol01(W, L) -> dict:
    """{functional key f: smallest [0,1]-scale tolerance of a query reading f}, and per (qid,) + f for B-INDEP."""
    out = {}

    def put(key, v):
        out[key] = min(out.get(key, float("inf")), v)

    for q in W.queries:
        t, p = q.qtype, q.params
        comps = WL.component_functionals(q)
        if t in ("MEAN", "WSUM", "THR"):
            if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
                cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
            else:
                cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
            e = q.target["eps"] if t != "THR" else q.target["delta"] / 2
            Rs = [L.atoms[c].mean_range[sk][1] - L.atoms[c].mean_range[sk][0] for c, sk in zip(cids, sks)]
            den = sum(abs(w) * R for w, R in zip(ws, Rs))
            for f in comps:
                put(f, e / den)
                put((q.qid,) + f, e / den)
        elif t == "MARG":
            for f in comps:
                put(f, q.target["eps"])
                put((q.qid,) + f, q.target["eps"])
        else:
            for f in comps:
                put(f, q.target["gamma"] / 2)
                put((q.qid,) + f, q.target["gamma"] / 2)
    return out


def _instances_init(self, L, levels: dict, family: str = "eb"):
    self.L = L
    self.objs = {}
    self.by_circuit = {}
    tol = tol01(L.W, L)
    for key, a in levels.items():
        f = key if key[0] in ("mean", "cell", "dkw") else key[1:]
        lam_lo = LO_MULT * tol[key]
        if f[0] == "dkw":
            o = UTopkEB(a, len(L.atoms[f[1]].topk_true), lam_lo)
        else:
            o = UEBMean(a, lam_lo)
        self.objs[key] = o
        self.by_circuit.setdefault(f[1], []).append((key, f))


@contextlib.contextmanager
def family():
    """Within the context every engine.Instances (SHOTSTOP / A-NOTERM / B-INDEP sequences) uses the uniform-target
    family. The terminal stage is not supported (run with term=None / A-NOTERM)."""
    old = E.Instances.__init__
    E.Instances.__init__ = _instances_init
    try:
        yield
    finally:
        E.Instances.__init__ = old


# ---------------------------------------------------------------- versioned answers (C-VALID-DRIFT R1 finding B1)

VERSIONS: dict = {}  # qid -> the immutable report of the query's LAST evaluation on a run's Instances


def _record(q, I, L, shared, res):
    cert = bool(res[0])
    comps = WL.component_functionals(q)
    objs = [I.objs[E.inst_key(q, f, shared)] for f in comps]
    prefix = {}
    for f, o in zip(comps, objs):
        prefix[f[1]] = int(o.n)
    rec = {"qid": q.qid, "type": q.qtype, "certified": cert, "prefix": prefix,
           "no_exposure": sorted(c for c, n in prefix.items() if n == 0)}
    if q.qtype == "TOPK":
        o = objs[0]
        ph = o.phat()
        order = np.lexsort((np.arange(len(ph)), -ph))
        rec["topk_set"] = [int(x) for x in order[:q.params["k"]]]
        rec["lo"], rec["hi"] = o.lo.tolist(), o.hi.tolist()
    else:
        rec["components"] = [list(f) for f in comps]
        rec["lo"] = [float(o.lo) for o in objs]
        rec["hi"] = [float(o.hi) for o in objs]
    VERSIONS[q.qid] = rec


def _eval_recording(q, I, L, shared):
    res = _EVAL0(q, I, L, shared)
    if isinstance(I, E.Instances):
        _record(q, I, L, shared, res)
    return res


_EVAL0 = E.eval_query


@contextlib.contextmanager
def versioned():
    """Within the context, every engine.eval_query on a run's Instances records the query's version; after a run,
    VERSIONS[qid] is the report at the query's last evaluation: for a certified query, the certifying evaluation
    (it is not evaluated again), i.e. its answer and the per-circuit prefix counts N_c(tau_q). Components with a
    zero prefix are listed under "no_exposure" (C-VALID-DRIFT R1 finding B2: no acquired-exposure target yet; the
    vacuous interval [0, 1] is reported and no coverage is asserted for them)."""
    VERSIONS.clear()
    E.eval_query = _eval_recording
    try:
        yield VERSIONS
    finally:
        E.eval_query = _EVAL0


def finalize(L, reports: dict) -> dict:
    """Complete VERSIONS for every reported query (C-VALID-DRIFT R1 audits, GAP 2): a query that was never evaluated
    (B-INDEP skipped at budget exhaustion) gets an explicit zero-exposure report: uncertified, prefix 0 on every
    circuit it reads, vacuous intervals, all circuits under "no_exposure". Returns a copy of the completed records,
    to be stored with the run's output before the next run clears VERSIONS."""
    qs = {q.qid: q for q in L.W.queries}
    for qid in reports:
        if qid in VERSIONS:
            continue
        q = qs[qid]
        comps = WL.component_functionals(q)
        rec = {"qid": qid, "type": q.qtype, "certified": False, "prefix": {f[1]: 0 for f in comps},
               "no_exposure": sorted({f[1] for f in comps})}
        if q.qtype == "TOPK":
            s = len(L.atoms[q.circuits[0]].topk_true)
            rec["topk_set"], rec["lo"], rec["hi"] = [], [0.0] * s, [1.0] * s
        else:
            rec["components"] = [list(f) for f in comps]
            rec["lo"], rec["hi"] = [0.0] * len(comps), [1.0] * len(comps)
        VERSIONS[qid] = rec
    return {k: dict(v) for k, v in VERSIONS.items() if k in reports}


def run_versioned(L, fn):
    """Run fn() (a run_a5 / run_indep_a5 call) with recording on; return (result, completed version records)."""
    with versioned():
        r = fn()
        return r, finalize(L, r["reports"])
