"""Amendment A4 checks (training workloads only, SIM):
1. SHOTSTOP-A4 with (m, eta, nu) = (None, 0.25, 0.375) reproduces the frozen SHOTSTOP run for run.
2. B-INDEP-A4 with (None, 0.25, 0.375) reproduces the frozen B-INDEP run for run (unbudgeted and budgeted).
3. After the C-VALID-A4 R1 (c) change (commit inside pilot_var_ucbs), the selected configuration reproduces the
   tuning medians in derisk/results/M1_A4_tune.json on W01 and W05 (same seeds).
4. No S circuit ever takes a terminal batch, and C2 never sees a pilot shot (C2.n == post-pilot shots of its circuit).
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_mode as AM  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402


def main():
    Ls = {w: E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist)) for w in ("W01", "W05", "W07", "W11")}
    for w, L in Ls.items():
        for i in range(2):
            g = lambda: M.rng_for("A4-test", w, "SIM", "x", i)
            a, b = M.POLICIES["SHOTSTOP"](L, g()), AM.run_ss_a4(L, g(), M.SHOTSTOP, None, 0.25, 0.375)
            assert (a["time"], a["shots"], a["reports"]) == (b["time"], b["shots"], b["reports"]), ("ss", w)
            for bud in (None, 0.5 * E.bfix_time(L, M.SCEN)):
                a = E.run_indep(L, g(), budget=bud, **M.INDEP)
                b = AM.run_indep_a4(L, g(), M.INDEP, None, 0.25, 0.375, budget=bud)
                assert (a["time"], a["shots"], a["reports"]) == (b["time"], b["shots"], b["reports"]), ("indep", w, bud)
    print("1-2 PASS: frozen equivalence (SHOTSTOP, B-INDEP unbudgeted and budgeted)")
    tune = json.loads((ROOT / "derisk" / "results" / "M1_A4_tune.json").read_text())
    m, eta, nu = tune["chosen"]
    tag = f"SS-A4/{m}/{eta}/{nu}"
    for w in ("W01", "W05"):
        ts = [AM.run_ss_a4(Ls[w], M.rng_for("M1-A4-tune", w, "SIM", tag, i), M.SHOTSTOP, m, eta, nu)["time"]
              for i in range(50)]
        assert float(np.median(ts)) == tune["rows"][tag]["per_wid"][w]["med_time"], (w, np.median(ts))
    print("3 PASS: tuning medians reproduced after the commit-point change")
    # 4: instrument terminal batches, shots per circuit and C2's sample counts
    for w in ("W05", "W07", "W11"):
        L = Ls[w]
        for i in range(5):
            st_log, fired, tot, probe = [], [], {}, {}
            ap, sb = E.apply_terminal, E.sample_batch
            E.apply_terminal = lambda L_, I, cid, counts, V, lvT, _ap=ap: (fired.append(cid), _ap(L_, I, cid, counts, V, lvT))[1]
            E.sample_batch = lambda rng_, L_, cid, nb, _sb=sb: (tot.__setitem__(cid, tot.get(cid, 0) + nb), _sb(rng_, L_, cid, nb))[1]
            try:
                AM.run_ss_a4(L, M.rng_for("A4-test4", w, "SIM", "x", i), M.SHOTSTOP, m, eta, nu, log=st_log, probe=probe)
            finally:
                E.apply_terminal, E.sample_batch = ap, sb
            S_c = set(st_log[-1]["S"])
            assert not (S_c & set(fired)), (w, S_c & set(fired))
            for key, (f, o2) in probe["st"]["C2"].items():
                assert o2.n == tot[f[1]] - M.SHOTSTOP["pilot"], (w, key, o2.n, tot[f[1]])
    print("4 PASS: no S circuit took a terminal batch; every C2 holds exactly the post-pilot shots of its circuit")


if __name__ == "__main__":
    main()
