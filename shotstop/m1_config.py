"""M1 frozen configuration (prereg/M1.md §3–§5): the controller, every baseline / ablation, seeds, replication counts.
One place, imported by m1_coverage.py, m1_replay.py and a1_checks.py, frozen with the pre-registration.

A policy entry is a function (L, rng, budget) -> dict(time, jobs?, shots, reports{qid: (certified, correct)}) or None
when it is not implemented yet; the final (registered) runs refuse to start while any registered policy is None.
"""
from __future__ import annotations

import zlib

import numpy as np

from shotstop import amend_mode as AMD
from shotstop import amend_topk as AT
from shotstop import baselines as BL
from shotstop import engine as E
from shotstop import workload as WL

E.TOPK_FAMILY = "eb"
WL.TOPK_FULL_MAX_QUBITS = 12

SEED = 20261122
ALPHA = WL.ALPHA
SCEN = E.SCENARIOS["dev"]  # frozen HW0 usage model (a_job 1.70 s, a_pub 0.002 s, beta 1.043, billed ceil per job)
SPLIT_HELD_OUT = ["W04", "W06", "W09", "W12"]
LIVE = {"W04": 1.0, "W09": 3.0, "W12": 1.5}  # live workloads and target factor f (prereg §1 rule; m1_sources checks it)
LIVE_FACTORS = [1.0, 1.5, 2.0, 3.0, 4.0]
LIVE_BFIX_MAX_S = 100.0

REPS_COVERAGE = 2000  # >= 1,000 registered (prereg §5)
REPS_REPLAY = 200
N_BOOT = 2000

# controller (prereg §3, tuned on training; derisk/results/M1a_r3_tune*.json)
SHOTSTOP = {"scen": SCEN, "growth": "cost", "kappa": 3.0, "margin": 1.2, "terminal": True, "rho": 0.75, "lam_t": 1.0,
            "pilot": 2048}
INDEP = {**SHOTSTOP, "pilot": 1024}  # B-INDEP's own training tuning
SHARE = {"scen": SCEN, "terminal": True, "rho": 0.75, "lam_t": 1.0, "pilot": 2048}  # doubling, as registered
B2_PILOT = 2048
# post-freeze baselines (prereg §10; frozen in prereg/M1-eval.md), tuned on training only
PEEK_B = 16384  # derisk/results/M1_tune_baselines.json (no b reaches coverage 0.94; highest minimum coverage 0.92)
FIXBATCH_B = 4096  # same file (best fixed batch size)
STAB_CFG = {"theta": 0.1, "b": 4000, "k": 3}  # derisk/results/M1_tune_bstab.json (coverage-qualified, best criterion 14.2)
A3_CAP = 32  # Amendment A3 (prereg/M1.md, 2026-11-24): chosen on training, derisk/results/M1_A3_tune.json
A4_CFG = (16, 0.1, 0.1)  # Amendment A4 (m, eta, nu): chosen on training by the registered rule (tie with m = 32 -> smaller m),
#                         derisk/results/M1_A4_tune.json
A4_CFG_M32 = (32, 0.1, 0.1)  # A4 addendum: the tied configuration, a secondary reported variant (prereg/M1.md A4 addendum)
AEQUO_M0, AEQUO_GROWTH = 1024, 2.0  # per setting, first round; chunk growth (AEQuO's l = 1); not tuned (as published)


def h32(s: str) -> int:
    return zlib.crc32(s.encode()) & 0xFFFFFFFF


def rng_for(item: str, wid: str, source: str, policy: str, i: int):
    """prereg §5: SeedSequence([20261122, h32(item), h32(wid), h32(source), h32(policy/scenario), i])."""
    return np.random.default_rng(np.random.SeedSequence([SEED, h32(item), h32(wid), h32(source), h32(policy), int(i)]))


# ---------------------------------------------------------------- policies

def _ss(L, rng, budget=None):
    return E.run_adaptive(L, rng, budget=budget, **SHOTSTOP)


def _indep(L, rng, budget=None):
    return E.run_indep(L, rng, budget=budget, **INDEP)


def _share(L, rng, budget=None):
    return E.run_adaptive(L, rng, budget=budget, pack_mode="single", **SHARE)


def _sharec(L, rng, budget=None):
    return E.run_adaptive(L, rng, budget=budget, pack_mode="percircuit", **SHARE)


def _b2(L, rng, budget=None):
    p1, p2 = E.b2stage_shots(L, rng, pilot=B2_PILOT)
    return {"time": E.plan_time(p1, L, SCEN) + E.plan_time(p2, L, SCEN), "shots": int(sum(p1.values()) + sum(p2.values())),
            "reports": None}  # fixed-sample Bernstein with a pilot UCB: valid by construction; coverage not replayed


def _bfix(L, rng, budget=None):
    req = E.bfix_shots(L)
    return {"time": E.bfix_time(L, SCEN), "shots": int(sum(req.values())), "reports": None}  # Hoeffding: valid


def _bpa(beta):
    def f(L, rng, budget=None):
        from shotstop import bpa
        return bpa.run_bpa(L, rng, SCEN, beta=beta, indep_kw={k: v for k, v in INDEP.items() if k != "scen"})
    return f


def _def(L, rng, budget=None):  # B-DEF: 4,096 shots per circuit, plug-in answers
    return BL.run_def(L, rng, SCEN)


def _oracle(L, rng, budget=None):  # B-ORACLE: a bound (knows P_c), no coverage replayed
    return BL.run_oracle(L, rng, SCEN)


def _peek(L, rng, budget=None):
    return BL.run_peek(L, rng, SCEN, PEEK_B, budget)


def _fixbatch(L, rng, budget=None):  # A-FIXBATCH: SHOTSTOP's EB sequences, best fixed batch, no terminal stage
    return BL.run_fixbatch(L, rng, SCEN, FIXBATCH_B, budget)


def _hoeff(L, rng, budget=None):  # A-HOEFF: SHOTSTOP with Hoeffding (PrPl-H) sequences
    return BL.run_hoeff(L, rng, SHOTSTOP, budget)


def _stab(L, rng, budget=None):
    return BL.run_stab(L, rng, SCEN, **STAB_CFG)


def _aequo(L, rng, budget=None):
    return BL.run_aequo(L, rng, SCEN, INDEP, m0_per_setting=AEQUO_M0, growth=AEQUO_GROWTH)


def _ss_a3(L, rng, budget=None):  # SHOTSTOP-A3 (amendment; reported next to the frozen SHOTSTOP)
    return AT.run_ss_a1(L, rng, SHOTSTOP, 0.0, budget, pilot_cap=A3_CAP)


def _ss_a4(L, rng, budget=None):  # SHOTSTOP-A4 (amendment; commit each circuit after the pilot)
    return AMD.run_ss_a4(L, rng, SHOTSTOP, *A4_CFG, budget=budget)


def _ss_a4_m32(L, rng, budget=None):  # SHOTSTOP-A4-m32 (A4 addendum: secondary variant, the tied configuration)
    return AMD.run_ss_a4(L, rng, SHOTSTOP, *A4_CFG_M32, budget=budget)


def _indep_a4(L, rng, budget=None):  # B-INDEP-A4: B-INDEP's configuration with the A4 mechanism (fresh state per query)
    return AMD.run_indep_a4(L, rng, INDEP, *A4_CFG, budget=budget)


def _noterm(L, rng, budget=None):  # A-NOTERM: the controller without the terminal stage
    return E.run_adaptive(L, rng, budget=budget, **{**SHOTSTOP, "terminal": False})


def _nocost(L, rng, budget=None):  # A-NOCOST: doubling instead of cost-aware growth
    return E.run_adaptive(L, rng, budget=budget, **{**SHOTSTOP, "growth": "double"})


# registered policies (prereg §4); post-freeze implementations in shotstop/baselines.py
POLICIES = {
    "SHOTSTOP": _ss, "B-FIX": _bfix, "B-2STAGE": _b2, "B-INDEP": _indep, "B-SHARE": _share, "B-SHARE-C": _sharec,
    "B-PA": _bpa(1.1), "B-PA-b2": _bpa(2.0),
    "B-STAB": _stab, "B-AEQUO": _aequo, "B-DEF": _def, "B-PEEK": _peek, "B-ORACLE": _oracle,
    "A-NOTERM": _noterm, "A-NOCOST": _nocost, "A-NOSHARE": _indep, "A-FIXBATCH": _fixbatch, "A-HOEFF": _hoeff,
    "SHOTSTOP-A3": _ss_a3, "SHOTSTOP-A4": _ss_a4, "SHOTSTOP-A4-m32": _ss_a4_m32, "B-INDEP-A4": _indep_a4,
}


def missing_policies():
    """Registered policies that cannot run yet (None, or a tuned configuration not yet filled in)."""
    out = [k for k, v in POLICIES.items() if v is None]
    if STAB_CFG is None:
        out.append("B-STAB")
    # R1 note: the post-freeze baselines are usable for held-out replay only once prereg/M1-eval.md is frozen
    import pathlib
    import re
    f = pathlib.Path(__file__).resolve().parents[1] / "prereg" / "M1-eval.md"
    if not (f.exists() and re.search(r"^FROZEN at commit [0-9a-f]{7,40}\s*$", f.read_text(encoding="utf-8"), re.M)):
        out.append("prereg/M1-eval.md not frozen")
    return out
