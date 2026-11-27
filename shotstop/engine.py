"""Phase-0 engine: workload loading, shared/independent instances, answer rules, SHOTSTOP v0 controller, baselines,
job packing and the usage-model scenarios. Provisional — Phase 0, internal (derisk/PREREG.md).

Sources are i.i.d. from each circuit's SIM distribution, compressed to the joint distribution of the features the
registered functionals read (exact for MEAN/MARG; TOPK keeps the 256 most probable outcomes individually and pools the
rest into one category that is never eligible for a top-k answer). A batch of b shots of circuit c is a multinomial
draw over c's atoms; the confidence sequences are updated at batch boundaries only (valid: they are time-uniform).
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import numpy as np
import yaml

from . import workload as WL
from .cs import BetMean, DKWBand, EBMean, PeekNormal, TopkEB

TOPK_FAMILY = "dkw"  # Phase-0 default; M1a repair #1 uses "eb" (per-outcome EB sequences, cs.TopkEB)

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP_DELAY = 250e-6
MAX_SHOTS = 100_000
MAX_EXPERIMENTS = 300
PILOT = 512
CAND_DIR = "workloads/candidates"  # M1 runs set "workloads/m1" (THR delta relative to the score range, HI-4)
SCENARIOS = {"low": (2.0, 0.0), "mid": (5.0, 0.5), "high": (10.0, 2.0),  # (a_job, a_pub) seconds
             # M1a: HW0 measured usage model (results/costmodel_hw0.json, frozen): a_job, a_pub, per-shot multiplier
             # beta on (rep_delay + duration), billed seconds = ceil(60 * RU) per job
             "dev": (1.70, 0.002, 1.043, True)}


def _scn(scen):
    """(a_job, a_pub, beta, ceil_per_job) for a 2-tuple (Phase-0 scenarios) or a 4-tuple (dev)."""
    return (scen[0], scen[1], 1.0, False) if len(scen) == 2 else tuple(scen)


# ---------------------------------------------------------------- loading

@dataclass
class LoadedWorkload:
    wid: str
    W: WL.Workload
    atoms: dict  # cid -> CircuitAtoms
    s_c: dict  # cid -> per-shot time (s)
    truth: dict  # qid -> truth object
    marg_truth: dict  # (cid, S) -> cell probs


def load(wid: str, cand_dir=None) -> LoadedWorkload:
    cand_dir = cand_dir or CAND_DIR
    doc = yaml.safe_load((ROOT / cand_dir / f"{wid}.yaml").read_text())
    queries = [WL.Query(**q) for q in doc["queries"]]
    W = WL.Workload(wid, doc["family"], doc["circuits"], queries, doc["alpha"])
    atoms, s_c, mtruth = {}, {}, {}
    subsets = {c: set() for c in doc["circuits"]}
    used_scores = {c: set() for c in doc["circuits"]}
    topk_c = set()
    for q in queries:
        for f in WL.component_functionals(q):
            if f[0] == "mean":
                used_scores[f[1]].add(f[2])
            elif f[0] == "cell":
                subsets[f[1]].add(f[2])
            else:
                topk_c.add(f[1])
    for cid, cd in doc["circuits"].items():
        p = np.load(ROOT / cd["sim_file"])
        k = cd["k"]
        scores = {}
        for sk in sorted(used_scores[cid]):
            sd = dict(cd["scores"][sk])
            kind = sd.pop("kind")
            if kind == "pauli_sum":
                sd["terms"] = [(float(a), int(b)) for a, b in sd["terms"]]
            if kind in ("cut", "cutge"):
                sd["edges"] = [tuple(e) for e in sd["edges"]]
            scores[sk] = WL.score_vector(kind, k, **sd)
        atoms[cid] = WL.build_atoms(cid, p, k, scores, sorted(subsets[cid]), cid in topk_c)
        s_c[cid] = REP_DELAY + float(cd["duration_s"])
        for S in subsets[cid]:
            mtruth[(cid, S)] = WL.marg_truth(p, k, S)
    truth = {}
    for q in queries:
        truth[q.qid] = query_truth(q, atoms, mtruth)
    return LoadedWorkload(wid, W, atoms, s_c, truth, mtruth)


def mean_natural(atoms, cid, sk):
    lo, hi = atoms[cid].mean_range[sk]
    return lo + (hi - lo) * atoms[cid].truth_mean[sk]


def query_truth(q, atoms, mtruth):
    t, p = q.qtype, q.params
    if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
        return mean_natural(atoms, q.circuits[0], p["score_key"])
    if t == "WSUM" or (t == "THR" and p["base"] == "WSUM"):
        return sum(w * mean_natural(atoms, c, sk) for c, sk, w in zip(q.circuits, p["score_keys"], p["weights"]))
    if t == "MARG":
        return mtruth[(q.circuits[0], tuple(p["subset"]))]
    if t == "TOPK":
        return atoms[q.circuits[0]].topk_true
    raise ValueError(t)


# ---------------------------------------------------------------- instances

class Instances:
    """Holds one confidence-sequence object per instance key, fed by batches of a circuit's atoms."""

    def __init__(self, L: LoadedWorkload, levels: dict, family: str = "eb"):
        self.L = L
        self.objs = {}
        self.by_circuit = {}
        for key, a in levels.items():
            f = key if key[0] in ("mean", "cell", "dkw") else key[1:]
            if f[0] == "dkw":
                sup = len(L.atoms[f[1]].topk_true)
                o = TopkEB(a, sup) if TOPK_FAMILY == "eb" else DKWBand(a, sup)
            else:
                o = {"eb": EBMean, "peek": PeekNormal, "bet": BetMean}[family](a)
            self.objs[key] = o
            self.by_circuit.setdefault(f[1], []).append((key, f))

    _uniq: dict = {}

    def _distinct(self, cid, sk, v):
        key = (id(self.L), cid, sk)
        if key not in self._uniq:
            u, inv = np.unique(v, return_inverse=True)
            self._uniq[key] = (u, inv.reshape(-1))
        return self._uniq[key]

    def feed(self, cid: str, counts: np.ndarray, nb: int):
        at = self.L.atoms[cid]
        for key, f in self.by_circuit.get(cid, []):
            o = self.objs[key]
            if f[0] == "mean":
                v = at.mean_vals[f[2]]
                if isinstance(o, BetMean):
                    u, inv = self._distinct(cid, f[2], v)
                    o.update_values(u, np.bincount(inv, weights=counts, minlength=len(u)))
                else:
                    o.update(nb, float(counts @ v), float(counts @ (v * v)))
            elif f[0] == "cell":
                v = (at.cell_of[f[2]] == f[3]).astype(float)
                s = float(counts @ v)
                if isinstance(o, BetMean):
                    o.update_values(np.array([0.0, 1.0]), np.array([nb - s, s]))
                else:
                    o.update(nb, s, s)
            else:
                m = at.topk_id >= 0
                ids = np.bincount(at.topk_id[m], weights=counts[m], minlength=len(at.topk_true)).astype(np.int64)
                o.update(nb, ids)

    def n_shots(self, cid):
        lst = self.by_circuit.get(cid, [])
        return lst[0] and self.objs[lst[0][0]].n if lst else 0


def inst_key(q, f, shared):
    return f if shared else (q.qid,) + f


# ---------------------------------------------------------------- answers

def eval_query(q, I: Instances, L: LoadedWorkload, shared: bool):
    """Return (certified, correct_if_reported_now, need_by_circuit) using current instance states."""
    t, p = q.qtype, q.params
    comps = WL.component_functionals(q)
    objs = [I.objs[inst_key(q, f, shared)] for f in comps]
    truth = L.truth[q.qid]
    at = L.atoms
    need = {}
    if t in ("MEAN", "WSUM", "THR"):
        if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
            cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
        else:
            cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
        Lo = Hi = 0.0
        a_g = []
        for o, c, sk, w in zip(objs, cids, sks, ws):
            lo_r, hi_r = at[c].mean_range[sk]
            R = hi_r - lo_r
            l, h = lo_r + R * o.lo, lo_r + R * o.hi
            if w >= 0:
                Lo += w * l
                Hi += w * h
            else:
                Lo += w * h
                Hi += w * l
            a_g.append(abs(w) * R * o.half_width() * math.sqrt(max(o.n, 1)))
        half = 0.5 * (Hi - Lo)
        if t == "THR":
            tau, d = q.target["tau"], q.target["delta"]
            if Lo >= tau:
                ans, cert = ">=", True
            elif Hi < tau:
                ans, cert = "<", True
            elif Lo >= tau - d and Hi <= tau + d:
                ans, cert = "within", True
            else:
                ans, cert = None, False
            if cert:
                correct = (truth >= tau) if ans == ">=" else (truth < tau) if ans == "<" else (abs(truth - tau) <= d)
            else:
                correct = Lo <= truth <= Hi
            tgt = max(abs(0.5 * (Lo + Hi) - tau), d / 2)
        else:
            cert = half <= q.target["eps"]
            correct = Lo <= truth <= Hi
            tgt = q.target["eps"]
        if not cert:
            # Lagrange split over components (time-weighted): n_g* = (sum a^{2/3} s^{1/3})^2 (a_g/s_g)^{2/3} / tgt^2
            s = [L.s_c[c] for c in cids]
            S = sum((ag ** (2 / 3)) * (sg ** (1 / 3)) for ag, sg in zip(a_g, s))
            for o, c, ag, sg in zip(objs, cids, a_g, s):
                nstar = (S ** 2) * ((ag / sg) ** (2 / 3)) / (tgt ** 2)
                need[c] = max(need.get(c, 0.0), nstar - o.n)
        return cert, correct, need
    if t == "MARG":
        tru = truth
        cert = all(o.half_width() <= q.target["eps"] for o in objs)
        correct = all(o.lo <= tru[i] <= o.hi for i, o in enumerate(objs))
        if not cert:
            c = q.circuits[0]
            need[c] = max(o.n * (o.half_width() / q.target["eps"]) ** 2 - o.n for o in objs)
        return cert, correct, need
    if t == "TOPK" and isinstance(objs[0], TopkEB):
        o = objs[0]
        k, g = p["k"], q.target["gamma"]
        ph = o.phat()
        order = np.lexsort((np.arange(len(ph)), -ph))
        R, rest = order[:k], order[k:]
        minL = float(o.lo[R].min())
        maxU = float(o.hi[rest].max()) if len(rest) else 0.0
        cert = minL >= maxU - g
        tru = truth
        if cert:
            pk = np.sort(tru)[::-1][k - 1]
            correct = bool(np.all(tru[R] >= pk - g))
        else:
            correct = bool(np.all((o.lo <= tru) & (tru <= o.hi)))
        if not cert:
            xs = R[int(np.argmin(o.lo[R]))]
            ys = rest[int(np.argmax(o.hi[rest]))]
            w = (o.hi[ys] - ph[ys]) + (ph[xs] - o.lo[xs])
            room = g + (ph[xs] - ph[ys])
            n = max(o.n, 1)
            need[q.circuits[0]] = n * (w / room) ** 2 - o.n
        return cert, correct, need
    if t == "TOPK":
        o = objs[0]
        k, g = p["k"], q.target["gamma"]
        eta = o.eta()
        ph = o.phat()
        order = np.lexsort((np.arange(len(ph)), -ph))
        R = order[:k]
        gap = ph[order[k - 1]] - ph[order[k]] if len(ph) > k else 1.0
        cert = (4 * eta <= g) or (gap > 4 * eta)
        tru = truth
        if cert:
            pk = np.sort(tru)[::-1][k - 1]
            correct = bool(np.all(tru[R] >= pk - g))
        else:
            correct = bool(np.all(np.abs(ph - tru) <= 2 * eta))
        if not cert:
            n = max(o.n, 1)
            t1 = n * (eta / (g / 4)) ** 2
            t2 = n * (eta / (gap / 4)) ** 2 if gap > 0 else float("inf")
            need[q.circuits[0]] = min(t1, t2) - o.n
        return cert, correct, need
    raise ValueError(t)


# ---------------------------------------------------------------- packing and cost

def job_time(m: int, pubs: list, s_c: dict, scen) -> float:
    a_job, a_pub, beta, ceil = _scn(scen)
    t = a_job + sum(a_pub + beta * m * s_c[c] for c in pubs)
    return float(math.ceil(t)) if ceil else t


J_SPLIT = 6  # candidate PUB multiplicities per circuit when searching a group's shot count


def _group_best(r: np.ndarray, s: np.ndarray, scen, objective="cost"):
    """Best single shot count m for a group of circuits (all PUBs of the group share m; a circuit with request r gets
    ceil(r/m) PUBs). Candidates: m = ceil(r_c / j), j = 1..J_SPLIT (the PUB-count breakpoints), m <= MAX_SHOTS.
    objective 'cost': minimise modelled usage; 'jobs': minimise job count, then usage. Returns (key, cost, m)."""
    # breakpoints m = ceil(r_c / j) for small j AND for j just above the minimum PUB count ceil(r_c / MAX_SHOTS)
    # (code-review R2 finding 1: requests > 6 * MAX_SHOTS had no breakpoint below MAX_SHOTS)
    jmin = np.ceil(r / MAX_SHOTS)
    js = np.concatenate([np.tile(np.arange(1, J_SPLIT + 1), (len(r), 1)), jmin[:, None] + np.arange(0, J_SPLIT + 1)[None, :]], axis=1)
    cand = np.unique(np.ceil(r[:, None] / js).astype(np.int64).ravel())
    cand = np.concatenate([cand, [MAX_SHOTS]])
    cand = cand[(cand >= 1) & (cand <= MAX_SHOTS)]
    pubs = np.ceil(r[:, None] / cand[None, :])  # (g, K)
    npubs = pubs.sum(0)
    njobs = np.ceil(npubs / MAX_EXPERIMENTS)
    a_job, a_pub, beta, _ = _scn(scen)
    cost = njobs * a_job + (pubs * (a_pub + beta * cand[None, :] * s[:, None])).sum(0)
    k = int(np.lexsort((cost, njobs))[0]) if objective == "jobs" else int(np.argmin(cost))
    return (njobs[k], cost[k]) if objective == "jobs" else cost[k], float(cost[k]), int(cand[k])


def pack(req: dict, s_c: dict, scen, objective="cost") -> list:
    """Partition circuits (sorted by requested shots) into jobs with ONE shot count per job (D0 fact: the Sampler
    refuses PUBs with different shot counts). DP over contiguous groups of the sorted requests; each group's shot count
    is searched over PUB-count breakpoints (_group_best). objective 'cost' (SHOTSTOP rounds, B-2STAGE, B-INDEP):
    minimise modelled usage. objective 'jobs' (B-FIX, registered "fewest jobs the device limits allow"): one group
    if it fits the device limits, shot count chosen to minimise usage among the fewest-job plans.
    Returns list of jobs: (m, [cid, ...] with repeats for multiple PUBs). Code-review R1 finding 1 (2026-11-23)."""
    items = sorted((r, c) for c, r in req.items() if r > 0)
    n = len(items)
    if n == 0:
        return []
    r = np.array([x for x, _ in items], dtype=float)
    s = np.array([s_c[c] for _, c in items])
    if objective == "jobs":
        _, _, m = _group_best(r, s, scen, "jobs")
        groups = [(0, n, m)]
    else:
        best = [0.0] + [math.inf] * n
        arg = [(0, 0)] * (n + 1)
        for j in range(1, n + 1):
            for i in range(j):
                _, cost, m = _group_best(r[i:j], s[i:j], scen)
                if best[i] + cost < best[j]:
                    best[j], arg[j] = best[i] + cost, (i, m)
        groups, j = [], n
        while j > 0:
            i, m = arg[j]
            groups.append((i, j, m))
            j = i
    jobs = []
    for i, j, m in groups:
        pubs = []
        for rr, c in items[i:j]:
            pubs += [c] * int(math.ceil(rr / m))
        for b in range(0, len(pubs), MAX_EXPERIMENTS):
            jobs.append((m, pubs[b:b + MAX_EXPERIMENTS]))
    return jobs


# ---------------------------------------------------------------- M1a repair #3: fixed-sample terminal stage

def bern_half(v, n, a):
    """Two-sided Bernstein half-width at level a for the mean of n i.i.d. values in [0,1] with variance <= v:
    P(|mean - mu| >= t) <= 2 exp(-n t^2 / (2 v + 2 t / 3)) solved for t (|X - mu| <= 1). v may be an array."""
    Lg = math.log(2 / a)
    return Lg / (3 * n) + np.sqrt((Lg / (3 * n)) ** 2 + 2 * np.asarray(v) * Lg / n)


def bern_n(v, e, a):
    """Smallest n with bern_half(v, n, a) <= e: n e^2 = log(2/a) (2 v + 2 e / 3)."""
    Lg = math.log(2 / a)
    return int(math.ceil(Lg * (2 * v + 2 * e / 3) / (e * e)))


def mp_var_ucb(s2_unbiased, n, d):
    """Maurer-Pontil (2009, Thm 10) one-sided upper confidence bound for the variance of [0,1] values at level d
    from a sample of FIXED size n; capped at 1/4. Elementwise for arrays."""
    if n < 2:
        return np.full_like(np.asarray(s2_unbiased, dtype=float), 0.25)
    return np.minimum((np.sqrt(np.maximum(s2_unbiased, 0.0)) + math.sqrt(2 * math.log(1 / d) / (n - 1))) ** 2, 0.25)


def _key_vals(L, f):
    """Per-atom values in [0,1] of a mean/cell functional f, or None for TOPK."""
    at = L.atoms[f[1]]
    if f[0] == "mean":
        return at.mean_vals[f[2]]
    if f[0] == "cell":
        return (at.cell_of[f[2]] == f[3]).astype(float)
    return None


def _topk_counts(L, cid, counts):
    at = L.atoms[cid]
    m = at.topk_id >= 0
    return np.bincount(at.topk_id[m], weights=counts[m], minlength=len(at.topk_true))


def pilot_var_ucbs(L, I, pilot_counts, lvV):
    """Variance UCBs from the fixed-size pilot (round 0) for every instance key, at level lvV[key] (TOPK: per outcome,
    union over the support)."""
    V = {}
    for cid, lst in I.by_circuit.items():
        cnt = pilot_counts.get(cid)
        n = 0 if cnt is None else int(round(cnt.sum()))
        for key, f in lst:
            if n < 2:
                V[key] = 0.25 if f[0] != "dkw" else np.full(len(L.atoms[cid].topk_true), 0.25)
                continue
            if f[0] == "dkw":
                ph = _topk_counts(L, cid, cnt) / n
                V[key] = mp_var_ucb(ph * (1 - ph) * n / (n - 1), n, lvV[key] / len(ph))
            else:
                v = _key_vals(L, f)
                mu = (cnt @ v) / n
                s2 = max((cnt @ (v * v)) / n - mu * mu, 0.0) * n / (n - 1)
                V[key] = float(mp_var_ucb(s2, n, lvV[key]))
    return V


def term_need(q, cid, V, lvT, shared):
    """Fresh terminal shots on circuit cid so that q's components on cid reach their fixed-sample targets
    (B-2STAGE's allocation for WSUM; THR at delta/2, which certifies whenever the interval has width <= delta)."""
    t, p = q.qtype, q.params
    comps = WL.component_functionals(q)
    keys = [inst_key(q, f, shared) for f in comps]
    n = 0
    if t in ("MEAN", "WSUM", "THR"):
        if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
            cids, ws = [q.circuits[0]], [1.0]
        else:
            cids, ws = q.circuits, p["weights"]
        eps = q.target["eps"] if t != "THR" else q.target["delta"] / 2
        Rg = [V["_range"][k] for k in keys]
        u = [(R * R / max(abs(w), 1e-12)) ** (1 / 3) for R, w in zip(Rg, ws)]
        scale = eps / sum(abs(w) * ui for w, ui in zip(ws, u))
        for k, c, R, ui in zip(keys, cids, Rg, u):
            if c == cid:
                n = max(n, bern_n(V[k], scale * ui / R, lvT[k]))
    elif t == "MARG":
        for k in keys:
            n = max(n, bern_n(V[k], q.target["eps"], lvT[k]))
    else:
        k = keys[0]
        n = max(n, bern_n(float(np.max(V[k])), q.target["gamma"] / 2, lvT[k] / len(V[k])))
    return n


def apply_terminal(L, I, cid, counts, V, lvT):
    """Intersect every instance on cid with its fixed-sample Bernstein interval from the fresh terminal batch."""
    n = int(round(counts.sum()))
    if n < 1:
        return
    for key, f in I.by_circuit.get(cid, []):
        o = I.objs[key]
        if f[0] == "dkw":
            ph = _topk_counts(L, cid, counts) / n
            h = bern_half(V[key], n, lvT[key] / len(ph))
            o.lo = np.maximum(o.lo, ph - h)
            o.hi = np.minimum(o.hi, ph + h)
            bad = o.lo > o.hi
            if np.any(bad):
                mid = 0.5 * (o.lo[bad] + o.hi[bad])
                o.lo[bad] = mid
                o.hi[bad] = mid
        else:
            v = _key_vals(L, f)
            mu = float(counts @ v) / n
            h = float(bern_half(V[key], n, lvT[key]))
            o.lo = max(o.lo, mu - h)
            o.hi = min(o.hi, mu + h)
            if o.lo > o.hi:
                o.lo = o.hi = 0.5 * (o.lo + o.hi)


# ---------------------------------------------------------------- one run of SHOTSTOP / B-INDEP / random scheduler

def _jobs_for(req, L, scen, pack_mode):
    """The jobs a round's request becomes under the policy's packing."""
    if pack_mode == "single":  # B-SHARE: one job per round, every requested circuit at the largest request
        m = int(min(max(req.values()), MAX_SHOTS))
        pubs = []
        for c, r in sorted(req.items()):
            pubs += [c] * int(math.ceil(r / m))
        return [(m, pubs[i:i + MAX_EXPERIMENTS]) for i in range(0, len(pubs), MAX_EXPERIMENTS)]
    if pack_mode == "percircuit":  # B-SHARE-C: one job per requested circuit at its own request (no padding)
        jobs = []
        for c, r in sorted(req.items()):
            k = int(math.ceil(r / MAX_SHOTS))
            jobs.append((int(math.ceil(r / k)), [c] * k))
        return jobs
    return pack(req, L.s_c, scen)


def _jobs_cost(jobs, L, scen):
    return sum(job_time(m, pubs, L.s_c, scen) for m, pubs in jobs)


def _budget_select(open_q, need_q, req, term_now, rem, L, scen, pack_mode, margin):
    """Budget-mode round plan (M1a budget-mode repair). Each open query's request this round: for each circuit it
    needs, the circuit's terminal batch if the circuit goes terminal now (its size is fixed for the circuit), else
    min(round request, ceil(margin x the query's predicted remaining need)). Greedy: queries by the packed usage of
    their own request, ascending; a query is added if the packed usage of the union (per-circuit maximum) stays within
    the remaining budget rem. If no query fits, the cheapest query's non-terminal requests are scaled down to fit
    (its circuits leave the terminal set this round). Returns (req, term_now); req may be empty (nothing fits)."""
    def q_req(q):
        r = {}
        for c, v in need_q.get(q.qid, {}).items():
            if c not in req or v <= 0:
                continue
            r[c] = req[c] if c in term_now else min(req[c], max(64, int(math.ceil(v * margin))))
        return r

    cand = []
    for q in open_q.values():
        r = q_req(q)
        if r:
            cand.append((_jobs_cost(_jobs_for(r, L, scen, pack_mode), L, scen), q.qid, r))
    cand.sort(key=lambda x: (x[0], x[1]))
    sel = {}
    for _, _, r in cand:
        u = dict(sel)
        for c, v in r.items():
            u[c] = max(u.get(c, 0), v)
        if _jobs_cost(_jobs_for(u, L, scen, pack_mode), L, scen) <= rem:
            sel = u
    if sel:
        return sel, {c for c in term_now if c in sel}
    if not cand:
        return {}, set()
    r = cand[0][2]
    lo_f, hi_f = 0.0, 1.0
    for _ in range(30):  # largest scale factor whose packed usage fits
        f = 0.5 * (lo_f + hi_f)
        rr = {c: max(64, int(v * f)) for c, v in r.items()}
        if _jobs_cost(_jobs_for(rr, L, scen, pack_mode), L, scen) <= rem:
            lo_f = f
        else:
            hi_f = f
    rr = {c: max(64, int(v * lo_f)) for c, v in r.items()}
    if lo_f <= 0 or _jobs_cost(_jobs_for(rr, L, scen, pack_mode), L, scen) > rem:
        return {}, set()
    return rr, set()


def sample_batch(rng, L, cid, nb):
    return rng.multinomial(nb, L.atoms[cid].probs).astype(float)


def run_adaptive(L: LoadedWorkload, rng, *, scheduler="ctrl", shared=True, family="eb", scen=SCENARIOS["mid"],
                 budget=None, qsubset=None, max_rounds=200, shot_cap=20_000_000, pack_mode="dp", cand_dir=None, growth="double", kappa=3.0, margin=1.2,
                 terminal=False, rho=0.5, lam_t=1.0, pilot=PILOT, budget_select=True):
    """SHOTSTOP v0 (shared=True) or one query's B-INDEP run (shared=False, qsubset=[q]).
    terminal=True (M1a repair #3): each instance's level alpha_phi is split into (1-rho) alpha_phi for its confidence
    sequence, rho alpha_phi / 2 for a pilot variance UCB and rho alpha_phi / 2 for ONE fixed-sample terminal stage per
    circuit; a circuit goes terminal when the fresh shots that make its open queries certify by Bernstein (pilot
    variance UCB) are at most lam_t x the confidence sequences' predicted remaining need. Terminal shots feed the
    sequences too; each instance reports the intersection of its intervals.
    budget_select=True (M1a budget-mode repair, CODE-m1a_budget): when a round's plan would exceed the remaining
    budget, pursue the open queries whose predicted remaining need fits it, cheapest first (greedy over the packed
    usage of the union of their requests); if none fits, spend what is left on the cheapest query. Uses only data from
    earlier rounds (the scheduler stays predictable); no effect without a budget.
    Returns dict(time, rounds, shots, reports{qid:(certified, correct)})."""
    W = L.W
    qs = qsubset if qsubset is not None else W.queries
    levels_all = WL.alpha_shares(W, shared)
    keys = set()
    for q in qs:
        for f in WL.component_functionals(q):
            keys.add(inst_key(q, f, shared))
    if terminal:
        lvT = {k: rho * levels_all[k] / 2 for k in keys}
        I = Instances(L, {k: (1 - rho) * levels_all[k] for k in keys}, family)
        pilot_counts, V, done_t = {}, None, set()
    else:
        I = Instances(L, {k: levels_all[k] for k in keys}, family)
    circs = sorted({c for q in qs for c in q.circuits})
    nshots = {c: 0 for c in circs}
    open_q = {q.qid: q for q in qs}
    reports = {}
    time_used, rounds = 0.0, 0
    while open_q and rounds < max_rounds:
        # ---- plan (uses only data from earlier rounds)
        term_now = set()
        if rounds == 0:
            req = {c: pilot for c in circs if any(c in q.circuits for q in open_q.values())}
        elif scheduler == "random":
            m = int(rng.choice([256, 512, 1024, 2048, 4096, 8192, 16384]))
            act = sorted({c for q in open_q.values() for c in q.circuits})
            chosen = [c for c in act if rng.random() < 0.6] or [act[int(rng.integers(len(act)))]]
            req = {c: m for c in chosen}
        else:
            need, need_q = {}, {}
            for q in open_q.values():
                _, _, nd = eval_query(q, I, L, shared)
                need_q[q.qid] = nd
                for c, v in nd.items():
                    need[c] = max(need.get(c, 0.0), v)
            req = {}
            for c, v in need.items():
                if v <= 0:
                    continue
                if growth == "cost" and L.s_c[c] * v * margin <= kappa * scen[0]:
                    # M1a repair #2: the predicted remaining shot time is small next to one job's overhead ->
                    # request the whole predicted need (x margin) now instead of doubling (fewer rounds)
                    r = int(math.ceil(v * margin))
                else:
                    r = int(math.ceil(min(v, max(nshots[c], pilot))))  # at most doubling per round
                req[c] = max(r, 64)
            if terminal and V is not None:
                for c in sorted(req):
                    if c in done_t:
                        continue
                    nT = max((term_need(q, c, V, lvT, shared) for q in open_q.values() if c in q.circuits), default=0)
                    if 0 < nT <= lam_t * need[c]:
                        req[c] = nT
                        term_now.add(c)
            if not req:  # all needs non-positive but not certified (rounding) -> small step
                req = {c: 64 for c in {c for q in open_q.values() for c in q.circuits}}
            elif budget is not None and budget_select and                     _jobs_cost(_jobs_for(req, L, scen, pack_mode), L, scen) > budget - time_used:
                req, term_now = _budget_select(open_q, need_q, req, term_now, budget - time_used, L, scen, pack_mode,
                                               margin)
                if not req:
                    break
        jobs = _jobs_for(req, L, scen, pack_mode)
        if budget is not None:
            planned = sum(job_time(m, pubs, L.s_c, scen) for m, pubs in jobs)
            while jobs and time_used + planned > budget:
                jobs.sort(key=lambda j: job_time(j[0], j[1], L.s_c, scen))
                jobs.pop()  # drop the most expensive job
                planned = sum(job_time(m, pubs, L.s_c, scen) for m, pubs in jobs)
            if not jobs:
                break
        # ---- execute
        tb = {}
        for m, pubs in jobs:
            time_used += job_time(m, pubs, L.s_c, scen)
            for c in pubs:
                cnt = sample_batch(rng, L, c, m)
                I.feed(c, cnt, m)
                nshots[c] += m
                if terminal and (rounds == 0 or c in term_now):
                    tb[c] = tb.get(c, 0) + cnt
        if terminal:
            if rounds == 0:  # pilot of fixed size -> variance UCBs (level rho alpha_phi / 2)
                pilot_counts = tb
                V = pilot_var_ucbs(L, I, pilot_counts, lvT)
                V["_range"] = {}
                for k in keys:
                    f = k if k[0] in ("mean", "cell", "dkw") else k[1:]
                    if f[0] == "mean":
                        lo_r, hi_r = L.atoms[f[1]].mean_range[f[2]]
                        V["_range"][k] = hi_r - lo_r
            else:
                for c in term_now:
                    if c in tb:
                        apply_terminal(L, I, c, tb[c], V, lvT)
                    done_t.add(c)
        rounds += 1
        # ---- stop certified queries (answers frozen at their report round)
        for qid in list(open_q):
            cert, corr, _ = eval_query(open_q[qid], I, L, shared)
            if cert:
                reports[qid] = (True, corr)
                del open_q[qid]
        if sum(nshots.values()) > shot_cap:
            break
    for qid, q in open_q.items():  # uncertified at the end: report current intervals
        cert, corr, _ = eval_query(q, I, L, shared)
        reports[qid] = (False, corr)
    return {"time": time_used, "rounds": rounds, "shots": int(sum(nshots.values())), "reports": reports}


def run_indep(L, rng, scen=SCENARIOS["mid"], family="eb", budget=None, order="cost", **kw):
    """B-INDEP: each query its own instances at its own share, its own shots and jobs; times add up.
    Budget mode, order="cost" (M1a, strongest fair version): queries are run cheapest first by the modelled usage of
    their own fixed-sample plan (data-free); order="workload" keeps the workload order (Phase-0 behaviour)."""
    tot_t, tot_r, tot_s, reps = 0.0, 0, 0, {}
    qs = list(L.W.queries)
    if budget is not None and order == "cost":
        qs.sort(key=lambda q: (plan_time(bfix_shots(L, [q]), L, scen), q.qid))
    for q in qs:
        rem = None if budget is None else max(budget - tot_t, 0.0)
        if rem is not None and rem <= 0:
            reps[q.qid] = (False, True)  # never sampled: reports its trivial interval (covers)
            continue
        r = run_adaptive(L, rng, shared=False, family=family, scen=scen, budget=rem, qsubset=[q], **kw)
        tot_t += r["time"]
        tot_r += r["rounds"]
        tot_s += r["shots"]
        reps.update(r["reports"])
    return {"time": tot_t, "rounds": tot_r, "shots": tot_s, "reports": reps}


# ---------------------------------------------------------------- fixed plans

def bfix_shots(L, queries=None) -> dict:
    """B-FIX: fixed-sample Hoeffding / DKW sizes at the shared alpha levels, worst-case variance (optionally only for
    the given queries — used to order B-INDEP's queries in budget mode)."""
    lv = WL.alpha_shares(L.W, True)
    req = {}
    for q in (L.W.queries if queries is None else queries):
        t, p = q.qtype, q.params
        if t in ("MEAN", "WSUM", "THR"):
            if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
                cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
            else:
                cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
            eps = q.target["eps"] if t != "THR" else q.target["delta"] / 2
            Rg = [L.atoms[c].mean_range[sk][1] - L.atoms[c].mean_range[sk][0] for c, sk in zip(cids, sks)]
            # eps_g proportional to (R_g^2/|w_g|)^{1/3}, scaled so that sum |w_g| eps_g = eps
            u = [(R * R / max(abs(w), 1e-12)) ** (1 / 3) for R, w in zip(Rg, ws)]
            scale = eps / sum(abs(w) * ui for w, ui in zip(ws, u))
            for c, sk, R, ui in zip(cids, sks, Rg, u):
                a = lv[("mean", c, sk)]
                e = scale * ui
                n = math.log(2 / a) * R * R / (2 * e * e)
                req[c] = max(req.get(c, 0), int(math.ceil(n)))
        elif t == "MARG":
            c, S = q.circuits[0], tuple(p["subset"])
            for y in range(2 ** len(S)):
                a = lv[("cell", c, S, y)]
                n = math.log(2 / a) / (2 * q.target["eps"] ** 2)
                req[c] = max(req.get(c, 0), int(math.ceil(n)))
        else:
            c = q.circuits[0]
            a = lv[("dkw", c, "topk")]
            g = q.target["gamma"]
            n = math.log(2 / a) / (2 * (g / 4) ** 2)  # fixed-sample DKW (Massart), 4 eta <= gamma
            if TOPK_FAMILY == "eb":  # strongest fixed plan: also per-outcome Hoeffding union, half-width gamma/2
                S = len(L.atoms[c].topk_true)
                n = min(n, math.log(2 * S / a) / (2 * (g / 2) ** 2))
            req[c] = max(req.get(c, 0), int(math.ceil(n)))
    return req


def b2stage_shots(L, rng, pilot=1024) -> tuple[dict, dict]:
    """B-2STAGE: pilot per circuit; stage-2 sizes from a Bernstein bound with a Maurer-Pontil variance UCB from the
    pilot (each at alpha_phi/2). Returns (pilot_req, stage2_req)."""
    lv = WL.alpha_shares(L.W, True)
    pil = {c: pilot for c in L.atoms}
    stats = {}
    for c in L.atoms:
        cnt = sample_batch(rng, L, c, pilot)
        stats[c] = cnt
    req = {}

    def n_bern(var_ucb, eps, a):
        Lg = math.log(4 / a)
        A = math.sqrt(2 * var_ucb * Lg)
        return ((A + math.sqrt(A * A + 4 * eps * Lg / 3)) / (2 * eps)) ** 2

    def var_ucb(vals, cnt, a):
        n = cnt.sum()
        m = (cnt @ vals) / n
        s2 = max((cnt @ (vals * vals)) / n - m * m, 0.0) * n / (n - 1)
        return min((math.sqrt(s2) + math.sqrt(2 * math.log(2 / a) / (n - 1))) ** 2, 0.25)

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
                e = scale * ui / R  # normalised
                v = var_ucb(L.atoms[c].mean_vals[sk], stats[c], a / 2)
                req[c] = max(req.get(c, 0), int(math.ceil(n_bern(v, e, a))))
        elif t == "MARG":
            c, S = q.circuits[0], tuple(p["subset"])
            for y in range(2 ** len(S)):
                a = lv[("cell", c, S, y)]
                vals = (L.atoms[c].cell_of[S] == y).astype(float)
                v = var_ucb(vals, stats[c], a / 2)
                req[c] = max(req.get(c, 0), int(math.ceil(n_bern(v, q.target["eps"], a))))
        else:
            c = q.circuits[0]
            a = lv[("dkw", c, "topk")]
            g = q.target["gamma"]
            n = math.log(2 / a) / (2 * (g / 4) ** 2)
            if TOPK_FAMILY == "eb":  # per-outcome Bernstein with the pilot's largest variance UCB (union over outcomes)
                at = L.atoms[c]
                S = len(at.topk_true)
                m = at.topk_id >= 0
                cnt = np.bincount(at.topk_id[m], weights=stats[c][m], minlength=S)
                npil = stats[c].sum()
                ph = cnt / npil
                ucb = np.minimum((np.sqrt(ph * (1 - ph) * npil / (npil - 1)) + math.sqrt(2 * math.log(2 * S / (a / 2)) / (npil - 1))) ** 2, 0.25)
                n = min(n, n_bern(float(ucb.max()), g / 2, a / S))
            req[c] = max(req.get(c, 0), int(math.ceil(n)))
    return pil, req


def plan_time(req, L, scen, objective="cost"):
    return sum(job_time(m, pubs, L.s_c, scen) for m, pubs in pack(req, L.s_c, scen, objective))


def bfix_time(L, scen):
    """B-FIX modelled usage: its fixed shot plan packed with the registered fewest-jobs objective."""
    return plan_time(bfix_shots(L), L, scen, "jobs")
