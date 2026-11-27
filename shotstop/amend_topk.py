"""Amendment A1 (prereg/M1.md, 2026-11-24): gap-aware sizing of the TOPK terminal batch (SHOTSTOP-A1).

The frozen engine sizes a TOPK terminal batch for a per-outcome half-width gamma / 2 (`engine.term_need`). The engine's
TOPK certification rule is min_{x in R} L(x) >= max_{y not in R} U(y) - gamma. With a common half-width h, that rule
holds once h <= (gap + gamma) / 2, where gap = p_(k) - p_(k+1).

SHOTSTOP-A1 sizes the batch for the half-width (kappa * g_hat + gamma) / 2. Here g_hat is the pilot's plug-in gap over
the registered support: the empirical TOPK frequencies of the round-0 (pilot) counts, sorted, the k-th minus the
(k+1)-th.

Unchanged:
- the variance UCB (max over the support of the pilot's per-outcome Maurer-Pontil UCB);
- the level (lvT / |support|);
- everything else in the controller.

Validity: the terminal sample size is a function of pilot data only, and the terminal batch is fresh. The fixed-sample
Bernstein interval therefore keeps its level, exactly as for the frozen sizing; only the number of shots changes.

Mechanism: `gap_aware_topk(kappa)` rebinds engine.pilot_var_ucbs and engine.term_need for the duration of one run.
- The pilot frequencies are stored in the variance dict under the extra key "_topk_ph" (V is indexed by key only).
- The engine source is not modified.
- kappa = 0 reproduces the frozen controller exactly.

Amendment A2 (prereg/M1.md, 2026-11-24): with delay = 1, a circuit's terminal stage is eligible only once its sequences
hold more shots than the pilot, i.e. after at least one non-pilot round. Until then term_need returns 0, which the
engine reads as "not eligible".
- Why: after the pilot alone, each EB sequence's only batch used the prior variance 0.25 for lambda, which inflates
  the predicted remaining need that the trigger compares against.
- (delay, kappa) = (0, 0) is the frozen controller.

Amendment A3 (prereg/M1.md, 2026-11-24), pilot_cap = m: while a circuit's sequences hold only the pilot, its terminal
batch is allowed only if nT <= m x pilot. Otherwise term_need returns 0, so the decision waits for one non-pilot round.
pilot_cap = None is the frozen controller.
"""
from __future__ import annotations

import contextlib

import numpy as np

from shotstop import engine as E
from shotstop import workload as WL


@contextlib.contextmanager
def gap_aware_topk(kappa: float, delay: int = 0, pilot_cap=None):
    pv, tn = E.pilot_var_ucbs, E.term_need

    def pilot_var_ucbs(L, I, pilot_counts, lvV):
        V = pv(L, I, pilot_counts, lvV)
        ph = {}
        for cid, lst in I.by_circuit.items():
            cnt = pilot_counts.get(cid)
            n = 0 if cnt is None else float(cnt.sum())
            if n < 2:
                continue
            for key, f in lst:
                if f[0] == "dkw":
                    ph[key] = E._topk_counts(L, cid, cnt) / n
        V["_topk_ph"] = ph
        V["_pilot_n"] = {cid: (0.0 if c is None else float(c.sum())) for cid, c in pilot_counts.items()}
        V["_I"] = I  # the run's Instances, read by term_need for A2's delay (shots so far per circuit)
        return V

    def circuit_nT(cid, V, lvT, shared):
        """The frozen circuit-level terminal request: max over the circuit's still-open queries (engine.py's `nT`).
        Called only on pilot-only data: no shots were fed since the engine's last stop check, so "not certified now"
        is exactly the engine's open set; queries outside this run's instances (qsubset runs) are skipped."""
        I = V["_I"]
        out = 0
        for q2 in I.L.W.queries:
            if cid not in q2.circuits:
                continue
            if any(E.inst_key(q2, f, shared) not in I.objs for f in WL.component_functionals(q2)):
                continue
            if E.eval_query(q2, I, I.L, shared)[0]:
                continue
            out = max(out, sized(q2, cid, V, lvT, shared))
        return out

    def term_need(q, cid, V, lvT, shared):
        pilot_only = V["_I"].n_shots(cid) <= V["_pilot_n"].get(cid, 0.0)
        if delay and pilot_only:
            return 0  # A2: no terminal decision on pilot-only data
        # A3 (CODE-amendA R1 finding 1): the cap vetoes the circuit's whole terminal batch, i.e. it is applied to the
        # circuit-level maximum the engine forms, not to one query's request
        if pilot_cap is not None and pilot_only and \
                circuit_nT(cid, V, lvT, shared) > pilot_cap * V["_pilot_n"].get(cid, 0.0):
            return 0  # no large one-shot commitment on pilot-only data
        return sized(q, cid, V, lvT, shared)

    def sized(q, cid, V, lvT, shared):
        if kappa == 0 or q.qtype != "TOPK":
            return tn(q, cid, V, lvT, shared)
        key = E.inst_key(q, WL.component_functionals(q)[0], shared)
        ph = V.get("_topk_ph", {}).get(key)
        if ph is None:
            return tn(q, cid, V, lvT, shared)
        k, g = q.params["k"], q.target["gamma"]
        s = np.sort(ph)[::-1]
        gap = max(float(s[k - 1] - (s[k] if len(s) > k else 0.0)), 0.0)
        return E.bern_n(float(np.max(V[key])), (kappa * gap + g) / 2, lvT[key] / len(V[key]))

    E.pilot_var_ucbs, E.term_need = pilot_var_ucbs, term_need
    try:
        yield
    finally:
        E.pilot_var_ucbs, E.term_need = pv, tn


def run_ss_a1(L, rng, ss_kw, kappa, budget=None, delay=0, pilot_cap=None):
    """SHOTSTOP-A1/A2: the frozen controller configuration (ss_kw = m1_config.SHOTSTOP) with gap-aware TOPK sizing
    (kappa) and A2's terminal delay (delay rounds)."""
    with gap_aware_topk(kappa, delay, pilot_cap):
        return E.run_adaptive(L, rng, budget=budget, **ss_kw)
