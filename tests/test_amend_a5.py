"""Amendment A5 checks (training workloads only, SIM; no confirmation data):
1. run_a5(rule="log", term=None) reproduces A-NOTERM (engine.run_adaptive, terminal=False) run for run, unbudgeted and
   budgeted; run_a5(rule="log", term="frozen") reproduces the registered SHOTSTOP.
2. run_indep_a5 with rule "log" and the frozen terminal reproduces engine.run_indep (unbudgeted and budgeted).
3. b2stage_split(nu2=0.5) reproduces engine.b2stage_shots.
4. lam_state matches a dense-grid argmin; ebT_n is the smallest N meeting the target.
5. Shot streams are prefix-consistent (batches of 100 + 200 == one batch of 300).
6. A5 runs (every rule, term="a5"): at most one terminal batch per circuit; the terminal snapshot (m, v) equals the
   sequence state BEFORE the stage's shots; joint coverage on 30 replications of W01 and W05.
"""
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402


def same(a, b):
    return (a["time"], a["shots"], a["reports"]) == (b["time"], b["shots"], b["reports"])


def main():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in ("W01", "W05", "W07", "W11")}
    for w, L in Ls.items():
        for i in range(2):
            g = lambda: M.rng_for("A5-test", w, "SIM", "x", i)
            for bud in (None, 0.5 * E.bfix_time(L, M.SCEN)):
                a = E.run_adaptive(L, g(), budget=bud, **{**M.SHOTSTOP, "terminal": False})
                b = A5.run_a5(L, g(), budget=bud, **M.SHOTSTOP, rule="log", term=None)
                assert same(a, b), ("noterm", w, bud)
                a = E.run_adaptive(L, g(), budget=bud, **M.SHOTSTOP)
                b = A5.run_a5(L, g(), budget=bud, **M.SHOTSTOP, rule="log", term="frozen")
                assert same(a, b), ("frozen", w, bud)
                a = E.run_indep(L, g(), budget=bud, **M.INDEP)
                b = A5.run_indep_a5(L, g(), {**M.INDEP, "rule": "log", "term": "frozen"}, budget=bud)
                assert same(a, b), ("indep", w, bud)
            p1, p2 = E.b2stage_shots(L, g(), pilot=M.B2_PILOT)
            q1, q2 = A5.b2stage_split(L, g(), pilot=M.B2_PILOT, nu2=0.5)
            assert (p1, p2) == (q1, q2), ("b2", w)
    print("1-3 PASS: equivalence (A-NOTERM, SHOTSTOP, B-INDEP, B-2STAGE; unbudgeted and budgeted)")

    grid = np.linspace(1e-6, 0.5, 200001)
    for A, D, b, v in ((8.0, 0.0, 2048, 0.25), (8.0, 300.0, 4096, 0.02), (12.0, 50.0, 1000, 0.1), (5.0, 0.0, 10, 0.2)):
        f = (A + b * v * A5.g(grid)) / (D + b * grid)
        lam = float(A5.lam_state(A, D, b, v))
        fl = (A + b * v * float(A5.g(lam))) / (D + b * lam)
        assert fl <= f.min() * (1 + 1e-6), (A, D, b, v, lam, grid[f.argmin()])
    for v, e, a in ((0.05, 0.01, 1e-3), (0.2, 0.003, 1e-4), (0.01, 0.02, 1e-2)):
        n = A5.ebT_n(v, e, a)
        assert float(A5.ebT_half(v, n, a)) <= e < float(A5.ebT_half(v, n - 1, a)), (v, e, a, n)
    print("4 PASS: lam_state argmin, ebT_n minimal")

    L = Ls["W01"]
    cid = sorted(L.atoms)[0]
    mk = lambda c: np.random.default_rng(7)
    with A5.streams(L, mk) as S1:
        x = S1.draw(cid, 100) + S1.draw(cid, 200)
    with A5.streams(L, mk) as S2:
        y = S2.draw(cid, 300)
    assert np.array_equal(x, y)
    print("5 PASS: shot streams prefix-consistent")

    for w in ("W01", "W05"):
        L = Ls[w]
        for rule in A5.RULES:
            ok = 0
            for i in range(30):
                fired = {}
                ap = A5.apply_terminal_a5

                def wrap(L_, I, c, counts, snap, aT, _f=fired):
                    _f[c] = _f.get(c, 0) + 1
                    for key, _ in I.by_circuit[c]:
                        o = I.objs[key]
                        # the sequence has already been fed the stage's shots: undo them to compare with the snapshot
                        if isinstance(o, A5.TopkEB):
                            cnt0 = o.cnt - E._topk_counts(L_, c, counts)
                            n0 = o.n - counts.sum()
                            assert np.allclose(snap[key][0], cnt0 / n0)
                        else:
                            vals = E._key_vals(L_, _)
                            n0 = o.n - counts.sum()
                            assert abs(snap[key][0] - (o.sx - counts @ vals) / n0) < 1e-12
                    return ap(L_, I, c, counts, snap, aT)

                A5.apply_terminal_a5 = wrap
                try:
                    with A5.streams(L, lambda c, _i=i: M.rng_for("A5-test", w, "SIM", "stream/" + c, _i)):
                        r = A5.run_a5(L, None, **M.SHOTSTOP, rule=rule, term="a5", r=0.1, s=1.0)
                finally:
                    A5.apply_terminal_a5 = ap
                assert all(v == 1 for v in fired.values()), fired
                ok += all(c for _, c in r["reports"].values())
            print(f"  {w} {rule}: joint coverage {ok}/30")
            assert ok >= 27
    print("6 PASS: one terminal per circuit, pre-stage snapshot, coverage")


if __name__ == "__main__":
    main()
