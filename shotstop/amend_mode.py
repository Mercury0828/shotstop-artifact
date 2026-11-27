"""Amendment A4 candidate (prototype; owner ruling #31): commit each circuit after the pilot (SHOTSTOP-A4).

Diagnosis (training only, `derisk/results/M1_term_diag.json`):
- The terminal stage loses to A-NOTERM on training W05, W07 and W08 because most circuits there never take a terminal
  batch, yet their sequences still run at (1 - rho) alpha_phi (rho = 0.75).
- The terminal batches that do fire end their circuit (no shots after them) and save shots.

Mechanism. The level alpha_phi of each primitive phi is split, before any shot, into three registered constants:
  eta alpha_phi   the sequence C1 over all shots of its circuit (as registered, but smaller);
  nu alpha_phi    the pilot's Maurer-Pontil variance UCB (as registered, but smaller);
  beta alpha_phi  (beta = 1 - eta - nu) for EXACTLY ONE of two uses, chosen per circuit after the pilot.
After the pilot (round 0, fixed size), each circuit c is put in a mode, as a function of the pilot data only:
  T (terminal): c keeps the registered terminal stage. Its Bernstein terminal interval gets level beta alpha_phi
    (TOPK: per outcome / |support|), intersected with C1.
  S (sequential): c never takes a terminal batch. beta alpha_phi funds a second confidence sequence C2 per primitive on
    c, over the post-pilot shots only. C2's lambda and centring use the pilot's empirical mean and variance; these are
    functions of data independent of the post-pilot shots. Each primitive reports the running intersection of C1 and C2.
Mode rule: c is T iff its frozen circuit-level terminal request at the pilot is <= m x pilot. This request is the
maximum over its open queries of engine.term_need, as in A3, with the variance UCB at level nu and the interval at
level beta. Otherwise c is S.
m = None: every circuit is T. With (eta, nu) = (1 - rho, rho / 2), this is the registered controller, apart from beta.

Validity (to be proved by the C-VALID-A4 attacker; not proved here). Per primitive, the failure
events are:
- E_C1: level eta, fixed in advance, all shots;
- E_V: level nu, a pilot event;
- E_B on T: level beta, conditional on the past at the terminal decision;
- E_C2 on S: level beta, conditional on F_pilot.
The modes are disjoint, so the total is eta + nu + beta = 1 (times alpha_phi).

Code: a context manager rebinds, for one run:
- engine.pilot_var_ucbs: variance level nu, and the mode decision;
- engine.term_need: 0 for S circuits, level beta;
- engine.apply_terminal: level beta;
- engine.Instances.feed: C2 updates and their intersection into C1's running lo / hi.
The engine is called with rho = 1 - eta, so C1 has level eta. engine.py is not modified.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np

from shotstop import engine as E
from shotstop import workload as WL
from shotstop.cs import EBMean, TopkEB


class WarmEBMean(EBMean):
    """EBMean whose predictable lambda / centring also use a prior sample (the pilot), which C2 does not cover."""

    def __init__(self, alpha, n_p, sx_p, sxx_p, c=0.5):
        super().__init__(alpha, c)
        self._p = (n_p, sx_p, sxx_p)

    def _mu_hat(self):
        n_p, sx_p, _ = self._p
        return (0.5 + sx_p + self.sx) / (n_p + self.n + 1)

    def _sigma2_hat(self):
        n_p, sx_p, sxx_p = self._p
        n = n_p + self.n
        if n == 0:
            return 0.25
        m = (sx_p + self.sx) / n
        var = max((sxx_p + self.sxx) / n - m * m, 0.0)
        return (0.25 + n * var) / (n + 1)


class WarmTopkEB(TopkEB):
    """TopkEB whose predictable lambda / centring also use the pilot's outcome counts (not covered by C2)."""

    def __init__(self, alpha, support, cnt_p, c=0.5):
        super().__init__(alpha, support, c)
        self._cp = np.asarray(cnt_p, dtype=float)
        self._np = float(self._cp.sum())

    def update(self, nb, id_counts):
        if nb <= 0:
            return
        n0, t_end = self.n, self.n + nb
        npool = self._np + n0
        m = (self._cp + self.cnt) / max(npool, 1.0)
        s2 = (0.25 + npool * m * (1 - m)) / (npool + 1)
        lam = np.minimum(np.sqrt(2 * math.log(2 / self.alpha_x) / (s2 * t_end * math.log(1 + t_end))), self.c)
        mu = (0.5 + self._cp + self.cnt) / (npool + 1)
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


def _intersect(o, o2):
    if isinstance(o.lo, np.ndarray):
        o.lo = np.maximum(o.lo, o2.lo)
        o.hi = np.minimum(o.hi, o2.hi)
        bad = o.lo > o.hi
        if np.any(bad):
            mid = 0.5 * (o.lo[bad] + o.hi[bad])
            o.lo[bad] = mid
            o.hi[bad] = mid
    else:
        o.lo = max(o.lo, o2.lo)
        o.hi = min(o.hi, o2.hi)
        if o.lo > o.hi:
            o.lo = o.hi = 0.5 * (o.lo + o.hi)


@contextlib.contextmanager
def commit_after_pilot(m, eta, nu, log=None, probe=None):
    """SHOTSTOP-A4 for one run of engine.run_adaptive(..., terminal=True, rho=1 - eta). The engine's lvT is
    rho alpha_phi / 2 = (1 - eta) alpha_phi / 2; the wrappers rescale it to nu alpha_phi (variance UCB) and
    beta alpha_phi (terminal interval, C2)."""
    beta = 1.0 - eta - nu
    assert eta > 0 and nu > 0 and beta > 0
    sV, sB = nu / ((1 - eta) / 2), beta / ((1 - eta) / 2)
    pv, tn, ap, fd = E.pilot_var_ucbs, E.term_need, E.apply_terminal, E.Instances.feed
    st = {"S": set(), "C2": {}}
    if probe is not None:  # tests only: read access to the run state
        probe["st"] = st

    def lvB(lvT):
        return {k: v * sB for k, v in lvT.items()}

    def circuit_nT(I, cid, V, lvT, shared):
        out = 0
        for q in I.L.W.queries:
            if cid not in q.circuits:
                continue
            if any(E.inst_key(q, f, shared) not in I.objs for f in WL.component_functionals(q)):
                continue
            if E.eval_query(q, I, I.L, shared)[0]:
                continue
            out = max(out, tn(q, cid, V, lvB(lvT), shared))
        return out

    def pilot_var_ucbs(L, I, pilot_counts, lvV):
        V = pv(L, I, pilot_counts, {k: v * sV for k, v in lvV.items()})
        st.update({"I": I, "pending": (L, pilot_counts, lvV)})
        # C-VALID-A4 R1 (c): commit every circuit HERE, before any post-pilot shot can be drawn (the engine's
        # empty-request fallback would otherwise draw before the first term_need call). V["_range"] is computed exactly
        # as engine.run_adaptive does right after this call (it then overwrites it with the same values).
        V["_range"] = {}
        for k in I.objs:
            f = k if k[0] in ("mean", "cell", "dkw") else k[1:]
            if f[0] == "mean":
                lo_r, hi_r = L.atoms[f[1]].mean_range[f[2]]
                V["_range"][k] = hi_r - lo_r
        decide(V, any(k[0] in ("mean", "cell", "dkw") for k in I.objs))
        return V

    def decide(V, shared):
        L, pilot_counts, lvT = st.pop("pending")
        I = st["I"]
        for cid, lst in I.by_circuit.items():
            cnt = pilot_counts.get(cid)
            n0 = 0.0 if cnt is None else float(cnt.sum())
            if m is None or n0 < 2 or circuit_nT(I, cid, V, lvT, shared) <= m * n0:
                continue  # mode T
            st["S"].add(cid)
            at = L.atoms[cid]
            for key, f in lst:
                a2 = lvT[key] * sB
                if f[0] == "dkw":
                    o2 = WarmTopkEB(a2, len(at.topk_true), E._topk_counts(L, cid, cnt))
                else:
                    v = E._key_vals(L, f)
                    o2 = WarmEBMean(a2, n0, float(cnt @ v), float(cnt @ (v * v)))
                st["C2"][key] = (f, o2)
        if log is not None:
            log.append({"S": sorted(st["S"]), "T": sorted(set(I.by_circuit) - st["S"])})

    def term_need(q, cid, V, lvT, shared):
        if "pending" in st:  # first planning call after the pilot: V["_range"] is filled by now
            decide(V, shared)
        if cid in st["S"]:
            return 0
        return tn(q, cid, V, lvB(lvT), shared)

    def apply_terminal(L, I, cid, counts, V, lvT):
        return ap(L, I, cid, counts, V, lvB(lvT))

    def feed(self, cid, counts, nb):
        fd(self, cid, counts, nb)
        if self is not st.get("I") or cid not in st["S"]:
            return
        at = self.L.atoms[cid]
        for key, f in self.by_circuit.get(cid, []):
            o2 = st["C2"][key][1]
            if f[0] == "mean":
                v = at.mean_vals[f[2]]
                o2.update(nb, float(counts @ v), float(counts @ (v * v)))
            elif f[0] == "cell":
                s = float(counts @ (at.cell_of[f[2]] == f[3]).astype(float))
                o2.update(nb, s, s)
            else:
                mk = at.topk_id >= 0
                ids = np.bincount(at.topk_id[mk], weights=counts[mk], minlength=len(at.topk_true)).astype(np.int64)
                o2.update(nb, ids)
            _intersect(self.objs[key], o2)

    E.pilot_var_ucbs, E.term_need, E.apply_terminal, E.Instances.feed = pilot_var_ucbs, term_need, apply_terminal, feed
    try:
        yield
    finally:
        E.pilot_var_ucbs, E.term_need, E.apply_terminal, E.Instances.feed = pv, tn, ap, fd


def run_ss_a4(L, rng, ss_kw, m, eta, nu, budget=None, log=None, probe=None):
    with commit_after_pilot(m, eta, nu, log, probe):
        return E.run_adaptive(L, rng, budget=budget, **{**ss_kw, "rho": 1.0 - eta})


def run_indep_a4(L, rng, indep_kw, m, eta, nu, budget=None, scen=None, order="cost"):
    """B-INDEP-A4: engine.run_indep's loop (same query order, same per-query budgets) with a FRESH A4 context around
    each query's run (C-VALID-A4 R1 (d): the mode / C2 state must not persist across queries)."""
    kw = {k: v for k, v in indep_kw.items() if k != "scen"}
    scen = indep_kw.get("scen", E.SCENARIOS["mid"]) if scen is None else scen
    tot_t, tot_r, tot_s, reps = 0.0, 0, 0, {}
    qs = list(L.W.queries)
    if budget is not None and order == "cost":
        qs.sort(key=lambda q: (E.plan_time(E.bfix_shots(L, [q]), L, scen), q.qid))
    for q in qs:
        rem = None if budget is None else max(budget - tot_t, 0.0)
        if rem is not None and rem <= 0:
            reps[q.qid] = (False, True)
            continue
        with commit_after_pilot(m, eta, nu):
            r = E.run_adaptive(L, rng, shared=False, scen=scen, budget=rem, qsubset=[q], **{**kw, "rho": 1.0 - eta})
        tot_t += r["time"]
        tot_r += r["rounds"]
        tot_s += r["shots"]
        reps.update(r["reports"])
    return {"time": tot_t, "rounds": tot_r, "shots": tot_s, "reports": reps}
