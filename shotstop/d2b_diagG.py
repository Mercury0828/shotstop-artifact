"""D2b diagnostic G (PREREG amendment 9): per-query isolation, shots of SHOTSTOP v0 vs B-FIX per query type."""
import copy, json, math, pathlib, sys, zlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E, workload as WL  # noqa: E402
ROOT = pathlib.Path(__file__).resolve().parents[1]
h32 = lambda s: zlib.crc32(s.encode()) & 0xFFFFFFFF  # noqa: E731
out = {}
for wid in ["W01", "W05", "W07", "W11"]:
    L = E.load(wid)
    a_full = WL.alpha_shares(L.W, False)
    for q in L.W.queries:
        L1 = copy.copy(L); W1 = copy.copy(L.W); W1.queries = [q]; L1.W = W1
        # give the lone query the same alpha it has as an independent query in the full workload
        W1.alpha = sum(v for k, v in a_full.items() if k[0] == q.qid)
        bf = sum(E.bfix_shots(L1).values())
        ss, rr = [], []
        for i in range(50):
            rng = np.random.default_rng(np.random.SeedSequence([20261122, h32("D2bG"), h32(wid), h32("SIM"), h32(q.qid), i]))
            r = E.run_adaptive(L1, rng)
            ss.append(r["shots"]); rr.append(r["rounds"])
        out.setdefault(q.qtype, []).append({"wid": wid, "qid": q.qid, "bfix_shots": bf, "ss_shots_med": float(np.median(ss)),
                                            "ratio_bfix_over_ss": bf / float(np.median(ss)), "rounds_med": float(np.median(rr))})
summ = {t: {"n": len(v), "median_ratio_bfix_over_ss": float(np.median([x["ratio_bfix_over_ss"] for x in v])),
            "min": float(np.min([x["ratio_bfix_over_ss"] for x in v])), "max": float(np.max([x["ratio_bfix_over_ss"] for x in v]))}
        for t, v in out.items()}
(ROOT / "derisk" / "results" / "D2b_diagG.json").write_text(json.dumps({"summary": summ, "per_query": out}, indent=1))
print(json.dumps(summ, indent=1))
for t, v in out.items():
    for x in v:
        print(t, x["qid"], "BFIX/SS shots %.2f" % x["ratio_bfix_over_ss"], "rounds", x["rounds_med"])
