"""Registration REV-1 (prereg/M1.md): descriptive experiments requested by the external review. SIMULATION.

    python shotstop/rev1_exp.py budget  ->  results/REV1_budget.json  (T9: budget curve with B-SHARE-A6 and the
                                             greedy-rebuild ablation, W39-W56, paired with CONF-A6b's SHOTSTOP runs)
    python shotstop/rev1_exp.py near    ->  results/REV1_near.json    (T7: thresholds near / inside the band, top-k
                                             near ties, W21-W38)
    python shotstop/rev1_exp.py scale   ->  results/REV1_scale.json   (T8: workloads with 2x / 4x / 8x circuits and
                                             statistics, and 2x / 4x query overlap, W21-W38)

All runs: SIM truth (ideal + depolarising + readout distributions), dev usage model, frozen SHOTSTOP-A6 (A6 family M4,
growth cap 4). Every run is single-threaded; resumable per workload.
"""
from __future__ import annotations

import copy
import ctypes
import json
import math
import pathlib
import sys
import time
import tracemalloc

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_conf_a6b as C6b  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import ueb as U  # noqa: E402
from shotstop import workload as WL  # noqa: E402

CAP = 4.0
FRESH = [f"W{i}" for i in range(21, 39)]
SRC = ROOT / "derived" / "rev1"


def setup():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0


def base_doc(w):
    return yaml.safe_load((ROOT / S.write_source("SIM", w, S.sim_dist) / f"{w}.yaml").read_text())


def load_doc(cell, w, doc):
    d = SRC / cell
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{w}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return E.load(w, cand_dir=str(d.relative_to(ROOT)))


def ncert(r):
    return int(sum(c for c, _ in r["reports"].values()))


def joint(r):
    return all(c for _, c in r["reports"].values())


def complete(r):
    """Every query certified (a run stopped by the engine's shot / round guard is incomplete; its time is censored)."""
    return all(c for c, _ in r["reports"].values())


def run_ss(L, tag, w, r, budget=None, budget_select=True):
    with A5.streams(L, lambda c: M.rng_for(tag, w, "SIM", f"stream/{c}", r)), U.family():
        return A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=CAP, budget=budget,
                         budget_select=budget_select)


def run_share(L, tag, w, r, budget=None):
    kw = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
    with A5.streams(L, lambda c: M.rng_for(tag, w, "SIM", f"stream/{c}", r)), U.family():
        return A5.run_a5(L, None, **kw, rule="log", term=None, pack_mode="single", budget=budget)


def run_indep(L, tag, w, r):
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": CAP}
    with U.family():
        return A5.run_indep_a5(L, None, kw, seed_fn=lambda qid, c: M.rng_for(tag, w, "SIM", f"indep/{qid}/{c}", r))


def out_io(name):
    p = ROOT / "results" / f"REV1_{name}.json"
    return p, (json.loads(p.read_text()) if p.exists() else {"per_wid": {}})


# ---------------------------------------------------------------- T9: budgets

def budget(reps=50):
    """Same cohort, budgets and streams as CONF-A6b (`EVAL` tag, replications 0..reps-1): B-SHARE-A6 under the same
    greedy budget rule, and SHOTSTOP-A6 with the greedy rebuild switched off (a round that exceeds the remaining budget
    is cut by dropping its most expensive jobs). Paired with the stored SHOTSTOP-A6 / B-INDEP-A6 certified counts."""
    setup()
    anc = json.loads(C6b.ANCH.read_text())["per_wid"]
    stored = json.loads(C6b.OUT.read_text())["per_wid"]
    p, out = out_io("budget")
    out["label"] = ("REV-1 T9: budget curve on W39-W56 (simulation, dev usage model); B-SHARE-A6 and SHOTSTOP-A6 "
                    "without greedy rebuild, paired with CONF-A6b replications 0..%d" % (reps - 1))
    t0 = time.time()
    for w in C6b.WIDS:
        if w in out["per_wid"] or not anc[w]["resolved"]:
            continue
        L = C6b.load(w)
        row = {}
        for b in C6b.BETAS:
            cap = anc[w]["budgets"][str(b)]
            sh, nb = [], []
            for r in range(reps):
                with A5.streams(L, lambda c: M.rng_for("CONF-A6b", w, "EVAL", f"stream/{c}", r)), U.family():
                    kw = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
                    rs = A5.run_a5(L, None, **kw, rule="log", term=None, pack_mode="single", budget=cap)
                sh.append(ncert(rs))
                with A5.streams(L, lambda c: M.rng_for("CONF-A6b", w, "EVAL", f"stream/{c}", r)), U.family():
                    rn = A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=CAP, budget=cap,
                                   budget_select=False)
                nb.append(ncert(rn))
            st = stored[w]["curve"][str(b)]
            row[str(b)] = {"budget_s": cap, "share": sh, "ss_noselect": nb, "ss": st["ss_cert"][:reps],
                           "indep": st["in_cert"][:reps]}
        out["per_wid"][w] = {"n_queries": len(L.W.queries), "curve": row}
        print(w, " ".join("%s: SS %.1f SH %.1f NS %.1f IN %.1f" % (
            b, np.mean(row[b]["ss"]), np.mean(row[b]["share"]), np.mean(row[b]["ss_noselect"]),
            np.mean(row[b]["indep"])) for b in ("0.1", "0.3", "0.5")), "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- T7: near thresholds and near ties

THR_X = [0.0, 0.5, 1.0, 1.5, 2.0]   # tau = truth + x * delta (x = 0: centre of the band; 1: band edge)
TOPK_R = [0.25, 1.0, 4.0]           # gamma = r * (p_k - p_{k+1}) of the true support distribution


def near_docs(w):
    doc = base_doc(w)
    L = E.load(w, cand_dir=str(S.write_source("SIM", w, S.sim_dist)))
    docs = {}
    thr = [q for q in doc["queries"] if q["qtype"] == "THR"]
    for x in THR_X:
        d = copy.deepcopy(doc)
        d["queries"] = []
        for q in thr:
            q2 = copy.deepcopy(q)
            q2["target"]["tau"] = float(L.truth[q["qid"]]) + x * float(q["target"]["delta"])
            d["queries"].append(q2)
        docs[f"thr{x}"] = d
    tk = [q for q in doc["queries"] if q["qtype"] == "TOPK"]
    for rr in TOPK_R:
        d = copy.deepcopy(doc)
        d["queries"] = []
        for q in tk:
            c, k = q["circuits"][0], int(q["params"]["k"])
            pt = np.sort(L.atoms[c].topk_true)[::-1]
            gap = float(pt[k - 1] - pt[k]) if len(pt) > k else 0.0
            if gap <= 0:
                continue
            q2 = copy.deepcopy(q)
            q2["target"]["gamma"] = rr * gap
            d["queries"].append(q2)
        docs[f"topk{rr}"] = d
    for d in docs.values():
        used = {c for q in d["queries"] for c in q["circuits"]}
        d["circuits"] = {c: v for c, v in d["circuits"].items() if c in used}
    return docs


def near(reps=20):
    setup()
    p, out = out_io("near")
    out["label"] = "REV-1 T7: near-threshold and near-tie workloads from W21-W38 (simulation, dev usage model)"
    t0 = time.time()
    for w in FRESH:
        if w in out["per_wid"]:
            continue
        row = {}
        for cell, doc in near_docs(w).items():
            if not doc["queries"]:
                continue
            L = load_doc("near_" + cell, w, doc)
            tag = "REV1-near-" + cell
            ss = [run_ss(L, tag, w, r) for r in range(reps)]
            sh = [run_share(L, tag, w, r) for r in range(reps)]
            row[cell] = {"n_queries": len(doc["queries"]),
                         "ss_time": [x["time"] for x in ss], "ss_rounds": [x["rounds"] for x in ss],
                         "ss_joint": [joint(x) for x in ss], "ss_cert": [ncert(x) for x in ss],
                         "ss_complete": [complete(x) for x in ss],
                         "share_time": [x["time"] for x in sh], "share_rounds": [x["rounds"] for x in sh],
                         "share_complete": [complete(x) for x in sh], "share_joint": [joint(x) for x in sh],
                         "bfix_time": float(E.bfix_time(L, M.SCEN))}
        out["per_wid"][w] = row
        print(w, " ".join("%s %.1f/%.1f" % (c, np.median(v["share_time"]) / max(np.median(v["ss_time"]), 1e-9),
                                            v["bfix_time"] / max(np.median(v["ss_time"]), 1e-9)) for c, v in row.items()),
              "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- T8: scale

def scaled_doc(doc, copies, overlap):
    """`copies` disjoint renamed copies of the workload (more circuits and statistics, same structure) and, per copy,
    `overlap` - 1 extra queries per original MEAN / MARG query on the same statistic at another tolerance (more queries
    per statistic)."""
    d = {k: v for k, v in doc.items() if k not in ("circuits", "queries")}
    d["circuits"], d["queries"] = {}, []
    for j in range(copies):
        ren = {c: f"{c}_c{j}" for c in doc["circuits"]}
        for c, v in doc["circuits"].items():
            d["circuits"][ren[c]] = copy.deepcopy(v)
        for q in doc["queries"]:
            q2 = copy.deepcopy(q)
            q2["qid"] = f"{q['qid']}_c{j}"
            q2["circuits"] = [ren[c] for c in q["circuits"]]
            d["queries"].append(q2)
            if q["qtype"] in ("MEAN", "MARG"):
                for o in range(1, overlap):
                    q3 = copy.deepcopy(q2)
                    q3["qid"] = f"{q2['qid']}_o{o}"
                    q3["target"]["eps"] = float(q["target"]["eps"]) * (1.0 + 0.5 * o)
                    d["queries"].append(q3)
    return d


SCALE = [(1, 1), (2, 1), (4, 1), (8, 1), (1, 2), (1, 4)]


def scale(reps=10):
    setup()
    p, out = out_io("scale")
    out["label"] = "REV-1 T8: scaled workloads from W21-W38 (simulation, dev usage model)"
    t0 = time.time()
    for w in FRESH:
        if w in out["per_wid"]:
            continue
        doc = base_doc(w)
        row = {}
        for cp, ov in SCALE:
            cell = f"x{cp}_o{ov}"
            L = load_doc("scale_" + cell, w, scaled_doc(doc, cp, ov))
            tag = "REV1-scale-" + cell
            ss, cpu = [], []
            for r in range(reps):
                c0 = time.process_time()
                x = run_ss(L, tag, w, r)
                cpu.append((time.process_time() - c0) / max(1, x["rounds"]))
                ss.append(x)
            tracemalloc.start()
            run_ss(L, tag, w, 0)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            sh = [run_share(L, tag, w, r) for r in range(reps)]
            ind = [run_indep(L, tag, w, r) for r in range(reps)]
            row[cell] = {"n_circuits": len(L.atoms), "n_queries": len(L.W.queries),
                         "n_statistics": len(WL.alpha_shares(L.W, True)),
                         "ss_time": [x["time"] for x in ss], "ss_rounds": [x["rounds"] for x in ss],
                         "ss_joint": [joint(x) for x in ss], "ss_cpu_per_round": cpu, "ss_peak_mem_bytes": int(peak),
                         "ss_complete": [complete(x) for x in ss],
                         "share_time": [x["time"] for x in sh], "share_complete": [complete(x) for x in sh],
                         "indep_time": [x["time"] for x in ind], "indep_complete": [complete(x) for x in ind]}
        out["per_wid"][w] = row
        print(w, " ".join("%s IN %.2f SH %.2f r %.0f cpu %.2f" % (
            c, np.median(np.array(v["indep_time"]) / np.array(v["ss_time"])),
            np.median(np.array(v["share_time"]) / np.array(v["ss_time"])), np.median(v["ss_rounds"]),
            np.median(v["ss_cpu_per_round"])) for c, v in row.items()), "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- T7b: near ties at the workload's own gamma

TIE_RHO = [0.25, 1.0, 4.0]          # target ratio (p_k' - p_{k'+1}) / gamma, gamma kept at the query's menu value


def neartie_docs(w):
    """TOPK queries only; gamma unchanged; k replaced by the k' in 1..8 whose true gap p_k' - p_{k'+1} is closest
    (in log ratio) to rho * gamma (positive gaps only). Records the achieved gap / gamma per query."""
    doc = base_doc(w)
    L = E.load(w, cand_dir=str(S.write_source("SIM", w, S.sim_dist)))
    docs = {}
    tk = [q for q in doc["queries"] if q["qtype"] == "TOPK"]
    for rho in TIE_RHO:
        d = copy.deepcopy(doc)
        d["queries"], ach = [], []
        for q in tk:
            c, g = q["circuits"][0], float(q["target"]["gamma"])
            pt = np.sort(L.atoms[c].topk_true)[::-1]
            best = None
            for k2 in range(1, min(8, len(pt) - 1) + 1):
                gap = float(pt[k2 - 1] - pt[k2])
                if gap <= 0:
                    continue
                dist = abs(np.log(gap / (rho * g)))
                if best is None or dist < best[0]:
                    best = (dist, k2, gap)
            if best is None:
                continue
            q2 = copy.deepcopy(q)
            q2["params"]["k"] = best[1]
            d["queries"].append(q2)
            ach.append(best[2] / g)
        d["_achieved"] = ach
        docs[f"tie{rho}"] = d
    for d in docs.values():
        used = {c for q in d["queries"] for c in q["circuits"]}
        d["circuits"] = {c: v for c, v in d["circuits"].items() if c in used}
    return docs


def neartie(reps=20):
    setup()
    p, out = out_io("neartie")
    out["label"] = "REV-1 T7b: near-tie TOPK workloads at the menu gamma from W21-W38 (simulation, dev usage model)"
    t0 = time.time()
    for w in FRESH:
        if w in out["per_wid"]:
            continue
        row = {}
        for cell, doc in neartie_docs(w).items():
            ach = doc.pop("_achieved")
            if not doc["queries"]:
                continue
            L = load_doc("neartie_" + cell, w, doc)
            tag = "REV1-neartie-" + cell
            ss = [run_ss(L, tag, w, r) for r in range(reps)]
            sh = [run_share(L, tag, w, r) for r in range(reps)]
            row[cell] = {"n_queries": len(doc["queries"]), "gap_over_gamma": ach,
                         "ks": [q["params"]["k"] for q in doc["queries"]],
                         "ss_time": [x["time"] for x in ss], "ss_rounds": [x["rounds"] for x in ss],
                         "ss_joint": [joint(x) for x in ss], "ss_cert": [ncert(x) for x in ss],
                         "ss_complete": [complete(x) for x in ss],
                         "share_time": [x["time"] for x in sh], "share_rounds": [x["rounds"] for x in sh],
                         "share_complete": [complete(x) for x in sh], "share_joint": [joint(x) for x in sh],
                         "bfix_time": float(E.bfix_time(L, M.SCEN))}
        if not row:
            continue
        out["per_wid"][w] = row
        print(w, " ".join("%s %.1f/%.1f c%.2f" % (c, np.median(v["share_time"]) / max(np.median(v["ss_time"]), 1e-9),
                                                 v["bfix_time"] / max(np.median(v["ss_time"]), 1e-9),
                                                 np.mean(v["ss_complete"])) for c, v in row.items()),
              "(%.0f s)" % (time.time() - t0), flush=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"budget": budget, "near": near, "scale": scale, "neartie": neartie}[sys.argv[1]]()
