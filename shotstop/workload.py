"""Workload specification: query types, registered functionals, alpha split, per-circuit feature atoms (Phase 0).

A workload W = (C, Q, targets). Each query q has a share alpha_q = alpha / |Q| (equal split, registered before any
shot). q distributes alpha_q over its component functionals:
  MEAN / THR-on-MEAN : 1 mean functional at alpha_q
  WSUM / THR-on-WSUM : G mean functionals (one per circuit), alpha_q / G each
  MARG               : 2^k cell (Bernoulli-mean) functionals, alpha_q / 2^k each
  TOPK               : 1 DKW band at alpha_q
Shared instances (SHOTSTOP): identical functionals (same circuit, same score / cell / band) read by several queries are
one instance whose level is the SUM of the shares (sum over instances = alpha, asserted). Independent instances
(B-INDEP): every (query, component) is its own instance at its own share, sampled from its own shots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

ALPHA = 0.05


# ---------------------------------------------------------------- per-shot scores over outcome indices

def popcount(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32)
    c = np.zeros_like(a)
    while np.any(a):
        c += a & 1
        a >>= 1
    return c


def outcomes(k: int) -> np.ndarray:
    return np.arange(2 ** k, dtype=np.uint32)


def score_vector(kind: str, k: int, **kw) -> tuple[np.ndarray, float, float]:
    """Return (values over all 2^k outcome indices, lo, hi). Bit i of the index = measured qubit i."""
    x = outcomes(k)
    if kind == "parity":  # product of Z on bits in mask: (-1)^{popcount(x & mask)}
        m = kw["mask"]
        v = 1.0 - 2.0 * (popcount(x & np.uint32(m)) % 2)
        return v.astype(float), -1.0, 1.0
    if kind == "pauli_sum":  # sum_j c_j * parity(mask_j)   (all terms diagonal in this circuit's basis)
        v = np.zeros(2 ** k)
        for c, m in kw["terms"]:
            v += c * (1.0 - 2.0 * (popcount(x & np.uint32(m)) % 2))
        r = float(sum(abs(c) for c, _ in kw["terms"]))
        return v, -r, r
    if kind == "cut":
        v = np.zeros(2 ** k)
        for (i, j) in kw["edges"]:
            v += (((x >> i) & 1) != ((x >> j) & 1)).astype(float)
        return v, 0.0, float(len(kw["edges"]))
    if kind == "cutge":  # indicator that the cut value is >= c
        v = np.zeros(2 ** k)
        for (i, j) in kw["edges"]:
            v += (((x >> i) & 1) != ((x >> j) & 1)).astype(float)
        return (v >= kw["c"]).astype(float), 0.0, 1.0
    if kind == "magnetization":
        v = (k - 2.0 * popcount(x)) / k
        return v.astype(float), -1.0, 1.0
    if kind == "pattern":
        return (x == np.uint32(kw["pattern"])).astype(float), 0.0, 1.0
    raise ValueError(kind)


# ---------------------------------------------------------------- spec objects

@dataclass
class Query:
    qid: str
    qtype: str  # MEAN WSUM MARG TOPK THR
    circuits: list[str]
    params: dict
    target: dict  # {"eps": ...} | {"gamma": ...} | {"delta": ..., "tau": ...}


@dataclass
class Workload:
    wid: str
    family: str
    circuits: dict  # cid -> dict(meta: n_measured, hash, duration_s, sim_file, ...)
    queries: list[Query]
    alpha: float = ALPHA
    notes: dict = field(default_factory=dict)


def component_functionals(q: Query) -> list[tuple]:
    """Functional keys (hashable) a query needs, in a fixed order. Key forms:
    ("mean", cid, score_key) ; ("cell", cid, S_tuple, y) ; ("dkw", cid, k_support_tag)."""
    t, p = q.qtype, q.params
    if t == "MEAN":
        return [("mean", q.circuits[0], p["score_key"])]
    if t == "WSUM":
        return [("mean", c, sk) for c, sk in zip(q.circuits, p["score_keys"])]
    if t == "THR":
        base = p["base"]
        if base == "MEAN":
            return [("mean", q.circuits[0], p["score_key"])]
        return [("mean", c, sk) for c, sk in zip(q.circuits, p["score_keys"])]
    if t == "MARG":
        S = tuple(p["subset"])
        return [("cell", q.circuits[0], S, y) for y in range(2 ** len(S))]
    if t == "TOPK":
        return [("dkw", q.circuits[0], "topk")]
    raise ValueError(t)


def alpha_shares(W: Workload, shared: bool) -> dict:
    """Return {instance_key: level}.

    shared=True (SHOTSTOP, B-FIX, B-2STAGE): alpha split EQUALLY over the distinct registered functionals Phi
    (derisk/PREREG.md D1: "alpha split: equal over the registered functionals"), alpha_phi = alpha / |Phi|.
    shared=False (B-INDEP, guide §P4.4 "same per-query shares"): query q's share is
    alpha_q = sum_{phi in q} alpha_phi / m_phi (m_phi = number of queries reading phi), so sum_q alpha_q = alpha;
    q's own instances split alpha_q equally over its components. Code-review R1 finding 2 (2026-11-23)."""
    m: dict = {}
    for q in W.queries:
        for f in set(component_functionals(q)):
            m[f] = m.get(f, 0) + 1
    a_phi = W.alpha / len(m)
    out: dict = {}
    if shared:
        out = {f: a_phi for f in m}
    else:
        for q in W.queries:
            comps = component_functionals(q)
            aq = sum(a_phi / m[f] for f in set(comps))
            for f in comps:
                out[(q.qid,) + f] = out.get((q.qid,) + f, 0.0) + aq / len(comps)
    assert sum(out.values()) <= W.alpha * (1 + 1e-9), "alpha shares exceed alpha"
    return out


# ---------------------------------------------------------------- atoms (compressed joint feature distribution)

TOPK_SUPPORT = 256
TOPK_FULL_MAX_QUBITS = 0  # M1a repair #1 sets 12: keep ALL 2^k outcomes individually when k <= 12


def topk_support(k: int) -> int:
    return 2 ** k if k <= TOPK_FULL_MAX_QUBITS else TOPK_SUPPORT


@dataclass
class CircuitAtoms:
    cid: str
    probs: np.ndarray  # (A,)
    mean_vals: dict  # score_key -> (A,) values normalised to [0,1]
    mean_range: dict  # score_key -> (lo, hi)
    cell_of: dict  # S_tuple -> (A,) int cell index
    topk_id: np.ndarray | None  # (A,) int in [0, TOPK_SUPPORT) or -1 (pooled rest)
    topk_true: np.ndarray | None  # (TOPK_SUPPORT,) true probabilities of the supported outcomes (desc order)
    truth_mean: dict  # score_key -> true mean in [0,1] units
    atom_of: np.ndarray | None = None  # (2^k,) atom index of each outcome, -1 if its atom has probability 0 (a1_checks)


def build_atoms(cid: str, p: np.ndarray, k: int, scores: dict, subsets: list[tuple], want_topk: bool) -> CircuitAtoms:
    """scores: score_key -> (values over outcomes, lo, hi)."""
    cols = []
    norm = {}
    for sk, (v, lo, hi) in scores.items():
        u = (v - lo) / (hi - lo)
        norm[sk] = u
        cols.append(np.round(u * 1e9).astype(np.int64))
    x = outcomes(k)
    cells = {}
    for S in subsets:
        c = np.zeros(2 ** k, dtype=np.int64)
        for j, q in enumerate(S):
            c |= (((x >> q) & 1).astype(np.int64) << j)
        cells[S] = c
        cols.append(c)
    tk = None
    if want_topk:
        order = np.argsort(-p, kind="stable")[:topk_support(k)]
        tk = -np.ones(2 ** k, dtype=np.int64)
        tk[order] = np.arange(len(order))
        cols.append(tk)
    if not cols:
        cols.append(np.zeros(2 ** k, dtype=np.int64))
    M = np.stack(cols, axis=1)
    uniq, inv = np.unique(M, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    probs = np.bincount(inv, weights=p, minlength=len(uniq))
    first = np.zeros(len(uniq), dtype=np.int64)
    first[inv[::-1]] = np.arange(len(inv))[::-1]  # any representative index per atom
    mean_vals = {sk: norm[sk][first] for sk in scores}
    cell_of = {S: cells[S][first] for S in subsets}
    topk_id = tk[first] if want_topk else None
    topk_true = p[np.argsort(-p, kind="stable")[:topk_support(k)]] if want_topk else None
    truth = {sk: float(np.dot(p, norm[sk])) for sk in scores}
    keep = probs > 0
    new_idx = np.cumsum(keep) - 1
    atom_of = np.where(keep[inv], new_idx[inv], -1)
    return CircuitAtoms(cid, probs[keep] / probs[keep].sum(), {s: v[keep] for s, v in mean_vals.items()},
                        {sk: (scores[sk][1], scores[sk][2]) for sk in scores}, {S: c[keep] for S, c in cell_of.items()},
                        topk_id[keep] if want_topk else None, topk_true, truth, atom_of)


def marg_truth(p: np.ndarray, k: int, S: tuple) -> np.ndarray:
    x = outcomes(k)
    c = np.zeros(2 ** k, dtype=np.int64)
    for j, q in enumerate(S):
        c |= (((x >> q) & 1).astype(np.int64) << j)
    return np.bincount(c, weights=p, minlength=2 ** len(S))


def hamlib_terms(text: str) -> list[tuple[float, dict]]:
    """Parse HamLib openfermion-style text '1.0 [Z0 Z1] +' into [(coef, {qubit: letter})]."""
    out = []
    for line in text.strip().splitlines():
        line = line.strip().rstrip("+").strip()
        if not line:
            continue
        coef, rest = line.split("[", 1)
        ops = rest.rstrip("]").split()
        d = {int(o[1:]): o[0] for o in ops}
        out.append((float(coef), d))
    return out


def eps_from_menu(rng, rng_width: float) -> float:
    return float(rng.choice([0.01, 0.02, 0.05])) * rng_width
