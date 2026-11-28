"""B-PA: Pontiveros–Adorna's empirical-Bernstein stopping rule run from THEIR library (qiskit-shot-planner, commit
bf2da1a, `derived/ext/qiskit-shot-planner`), per query, Bonferroni
alpha (BASELINE-TABLE v1.0), on our samplers.

Mapping (stated in the paper's setup):
- MEAN: `EmpiricalBernsteinStopper(eps/R, alpha_q, a=0, b=1)` on the normalised score; interval estimate ± eps.
- WSUM: `bonferroni_estimate` (their multi-term mode) with coefficients w_g R_g on values centred to [-1/2, 1/2]
  (their R = 1), alpha_q, default (non-tight) accuracy split; interval energy ± eps.
- THR: as MEAN / WSUM at eps = delta/2 (an interval of width <= delta always certifies, R3 semantics).
- MARG: one stopper per cell (their AdaptiveSampler construction) at alpha_q / 2^k, eps.
- TOPK: not covered by the library -> B-INDEP for that query (stated).
Each call of the library's batch sampler is one IBM job with one PUB (their Qiskit path samples per checkpoint).
`beta` is their geometric checkpoint factor: 1.1 as published; `beta=2` is the variant with fewer jobs (reported too).
Their cap: if no checkpoint stops, they stop at the Hoeffding size and report estimate ± eps (as published).
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import numpy as np

from . import engine as E
from . import workload as WL

_SRC = pathlib.Path(__file__).resolve().parents[1] / "derived" / "ext" / "qiskit-shot-planner" / "src" / "qamp_shotplanner"


def _load():
    """Load their planners without executing the package __init__ (which pulls Qiskit/Aer helpers we do not use)."""
    if "qamp_shotplanner.planners.bonferroni" in sys.modules:
        return sys.modules["qamp_shotplanner.planners.ebs_stopping"], sys.modules["qamp_shotplanner.planners.bonferroni"]
    for name, path in [("qamp_shotplanner", _SRC), ("qamp_shotplanner.planners", _SRC / "planners"),
                       ("qamp_shotplanner.stats", _SRC / "stats")]:
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    mods = {}
    for name in ["stats.running_stats", "planners.hoeffding", "planners.empirical_bernstein", "planners.ebs_stopping",
                 "planners.bonferroni"]:
        full = "qamp_shotplanner." + name
        spec = importlib.util.spec_from_file_location(full, _SRC / (name.replace(".", "/") + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["planners.ebs_stopping"], mods["planners.bonferroni"]


class _Meter:
    def __init__(self, L, scen):
        self.L, self.scen, self.time, self.jobs, self.shots = L, scen, 0.0, 0, 0

    def sampler(self, rng, cid, vals):
        def sample_many(n):
            n = int(n)
            self.time += E.job_time(n, [cid], self.L.s_c, self.scen)
            self.jobs += 1
            self.shots += n
            cnt = rng.multinomial(n, self.L.atoms[cid].probs)
            return np.repeat(vals, cnt).tolist()
        return sample_many


class _BonRes:
    def __init__(self, energy):
        self.energy = energy


def _bonferroni_beta(ebs, terms, eps, delta, beta):
    """Their `bonferroni_estimate(terms, eps, delta, R=1.0, tight=True)` line by line (uniform delta split, tight
    accuracy split eps_j = eps / ||c||_1, per-term EBS stopper on [-1/2, 1/2]), with `beta` passed to each stopper
    (their library leaves the stopper at its default beta in this function)."""
    m = len(terms)
    delta_j = delta / m
    l1 = sum(abs(c) for c, _ in terms)
    eps_j = eps / l1
    energy = 0.0
    for coeff, sampler in terms:
        st = ebs.EmpiricalBernsteinStopper(epsilon_stat=eps_j, delta=delta_j, a=-0.5, b=0.5, beta=beta)
        energy += coeff * st.run_batched(sampler).estimate
    return _BonRes(energy)


def run_bpa(L, rng, scen=E.SCENARIOS["dev"], beta=1.1, indep_kw=None, tight=False):
    ebs, bon = _load()
    lv = WL.alpha_shares(L.W, False)
    M = _Meter(L, scen)
    reports = {}
    t_topk = 0.0
    for q in L.W.queries:
        t, p = q.qtype, q.params
        comps = WL.component_functionals(q)
        a_q = sum(lv[(q.qid,) + f] for f in comps)
        truth = L.truth[q.qid]
        if t == "TOPK":
            r = E.run_adaptive(L, rng, shared=False, scen=scen, qsubset=[q], **(indep_kw or {}))
            t_topk += r["time"]
            reports.update(r["reports"])
            continue
        if t == "MARG":
            c, S = q.circuits[0], tuple(p["subset"])
            ok = True
            for y in range(2 ** len(S)):
                vals = (L.atoms[c].cell_of[S] == y).astype(float)
                st = ebs.EmpiricalBernsteinStopper(q.target["eps"], a_q / 2 ** len(S), 0.0, 1.0, beta=beta)
                res = st.run_batched(M.sampler(rng, c, vals))
                ok &= abs(res.estimate - truth[y]) <= q.target["eps"]
            reports[q.qid] = (True, bool(ok))
            continue
        if t == "MEAN" or (t == "THR" and p["base"] == "MEAN"):
            cids, sks, ws = [q.circuits[0]], [p["score_key"]], [1.0]
        else:
            cids, sks, ws = q.circuits, p["score_keys"], p["weights"]
        eps = q.target["eps"] if t != "THR" else q.target["delta"] / 2
        rng_lo = [L.atoms[c].mean_range[sk] for c, sk in zip(cids, sks)]
        if len(cids) == 1:
            (lo_r, hi_r), c, sk = rng_lo[0], cids[0], sks[0]
            R = hi_r - lo_r
            st = ebs.EmpiricalBernsteinStopper(eps / R, a_q, 0.0, 1.0, beta=beta)
            res = st.run_batched(M.sampler(rng, c, L.atoms[c].mean_vals[sk]))
            est = lo_r + R * res.estimate
        else:
            terms = [(w * (hi - lo), M.sampler(rng, c, L.atoms[c].mean_vals[sk] - 0.5))
                     for (lo, hi), c, sk, w in zip(rng_lo, cids, sks, ws)]
            # their energy is sum_j c_j (mean of y - 1/2); add back the offsets sum_g w_g (lo_g + R_g / 2)
            if tight:  # CONF-A6b-X addendum 2: their tight split, with beta passed to every per-term stopper
                res = _bonferroni_beta(ebs, terms, eps, a_q, beta)
            else:
                res = bon.bonferroni_estimate(terms, eps, a_q, R=1.0)
            est = res.energy + sum(w * (lo + 0.5 * (hi - lo)) for (lo, hi), w in zip(rng_lo, ws))
        Lo, Hi = est - eps, est + eps
        if t == "THR":
            tau, d = q.target["tau"], q.target["delta"]
            if Lo >= tau:
                corr = truth >= tau
            elif Hi < tau:
                corr = truth < tau
            else:  # width <= delta and the interval contains tau -> "within"
                corr = abs(truth - tau) <= d
            reports[q.qid] = (True, bool(corr))
        else:
            reports[q.qid] = (True, bool(Lo <= truth <= Hi))
    return {"time": M.time + t_topk, "jobs": M.jobs, "shots": M.shots, "topk_time": t_topk, "reports": reports}
