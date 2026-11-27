"""Registration CONF-A6 (prereg/M1.md): confirmation of the frozen SHOTSTOP-A6 on the sealed cohort W21-W38.
SIMULATION (SIM truth, stationary: the common target P_c), dev usage model. Resumable per workload.

    python shotstop/m1_conf_a6.py run       ->  results/CONF_A6.json   (CA-a .. CA-d)
    python shotstop/m1_conf_a6.py summary   ->  hypotheses CA-a .. CA-d
CA-e (drift on fresh) runs through shotstop/drift_eval.py synf.
"""
from __future__ import annotations

import contextlib
import ctypes
import gzip
import hashlib
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import drift_eval as DE  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import ueb as U  # noqa: E402

WIDS = [f"W{i}" for i in range(21, 39)]
FAM = {"tfim": WIDS[0:3], "heis": WIDS[3:6], "qaoa": WIDS[6:9], "qpe": WIDS[9:12], "ghzbv": WIDS[12:15],
       "hsim": WIDS[15:18]}
REPS_PAIRED, REPS_COV = 200, 1000
OUT = ROOT / "results" / "CONF_A6.json"


def frozen_cap():
    c = json.loads((ROOT / "derisk" / "results" / "M1_A7_dev.json").read_text())["chosen"]
    return math.inf if c == "inf" else float(c)


def streams(L, w, i, tag="stream"):
    return A5.streams(L, lambda c: M.rng_for("CONF-A6", w, "SIM", f"{tag}/{c}", i))


def ss_a6(L, cap, budget=None):
    with U.family():  # returns (result, versioned answers) (A6 Addendum 2)
        return U.run_versioned(L, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=cap,
                                                       budget=budget))


def bindep_a6(L, w, i, cap, budget=None):
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": cap}
    with U.family():
        return U.run_versioned(L, lambda: A5.run_indep_a5(
            L, None, kw, budget=budget, seed_fn=lambda qid, c: M.rng_for("CONF-A6", w, "SIM", f"indep/{qid}/{c}", i)))


def joint(r):
    return all(c for _, c in r["reports"].values())


def ncert(r):
    return int(sum(c for c, _ in r["reports"].values()))


def run_workload(w, cap):
    L = E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist))
    bfix = float(M.POLICIES["B-FIX"](L, None)["time"])
    b = 0.5 * bfix
    res = {"B-FIX": bfix, "budget_s": b}
    t0 = time.time()
    rows = {k: [] for k in ("SHOTSTOP-A6", "B-INDEP-A6", "B-2STAGE-A5", "SHOTSTOP", "A-NOTERM-R1", "B-STAB")}
    cov_u, cov_b, cert_ss, cert_in, cov_in_b = 0, 0, [], [], 0
    vers = []
    for i in range(REPS_COV):
        with streams(L, w, i):
            r, v = ss_a6(L, cap)
        vers.append({"policy": "SHOTSTOP-A6", "rep": i, "budget": None, "v": DE.compact(v)})
        cov_u += joint(r)
        if i < REPS_PAIRED:
            rows["SHOTSTOP-A6"].append(r["time"])
        with streams(L, w, i, "budget"):
            rb, v = ss_a6(L, cap, b)
        vers.append({"policy": "SHOTSTOP-A6", "rep": i, "budget": b, "v": DE.compact(v)})
        cov_b += joint(rb)
        if i < REPS_PAIRED:
            cert_ss.append(ncert(rb))
    for i in range(REPS_PAIRED):
        r_, v = bindep_a6(L, w, i, cap)
        rows["B-INDEP-A6"].append(r_["time"])
        vers.append({"policy": "B-INDEP-A6", "rep": i, "budget": None, "v": DE.compact(v)})
        ri, v = bindep_a6(L, w, 10_000 + i, cap, b)
        vers.append({"policy": "B-INDEP-A6", "rep": i, "budget": b, "v": DE.compact(v)})
        cert_in.append(ncert(ri))
        cov_in_b += joint(ri)
        with streams(L, w, i):
            p1, p2 = A5.b2stage_split(L, None, pilot=M.B2_PILOT, nu2=0.25)
        rows["B-2STAGE-A5"].append(E.plan_time(p1, L, M.SCEN) + E.plan_time(p2, L, M.SCEN))
        with streams(L, w, i):
            rows["SHOTSTOP"].append(A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term="frozen")["time"])
        with streams(L, w, i):
            rows["A-NOTERM-R1"].append(A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None)["time"])
        # B-STAB samples through its own rng, not the stream wrapper: paired by replication index only (CODE-A6 R1 7)
        rows["B-STAB"].append(M.POLICIES["B-STAB"](L, M.rng_for("CONF-A6", w, "SIM", "bstab", i))["time"])
    res.update({"times": rows, "cov_unbudgeted": cov_u / REPS_COV, "cov_budget": cov_b / REPS_COV,
                "cert_ss_budget": cert_ss, "cert_indep_budget": cert_in, "cov_indep_budget": cov_in_b / REPS_PAIRED,
                "n_queries": len(L.W.queries), "seconds": time.time() - t0})
    with gzip.open(ROOT / "results" / f"CONF_A6_versions_{w}.jsonl.gz", "wt", encoding="utf-8") as fh:
        for x in vers:
            fh.write(json.dumps(x) + "\n")
    return res


def fingerprint(cap):
    h = hashlib.sha256()
    for f in sorted((ROOT / "shotstop").glob("*.py")):  # CODE-A6 R2: every module of the package
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    tman = ROOT / "derived" / "transpiled" / "MANIFEST.json"
    if tman.exists():
        h.update(tman.read_bytes())
    h.update(json.dumps({"cap": str(cap), "mode": U.MODE, "lo_mult": U.LO_MULT, "paired": REPS_PAIRED,
                         "cov": REPS_COV}).encode())
    return h.hexdigest()


def input_hash(w):
    """sha256 of a workload's inputs: its YAML and every SIM distribution file it names (CODE-A6 R2)."""
    import yaml
    h = hashlib.sha256()
    y = ROOT / "workloads" / "m1" / f"{w}.yaml"
    h.update(y.read_bytes())
    for rec in yaml.safe_load(y.read_text())["circuits"].values():
        h.update((ROOT / rec["sim_file"]).read_bytes())
    return h.hexdigest()


def run():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0
    cap = frozen_cap()
    fp = fingerprint(cap)
    out = json.loads(OUT.read_text()) if OUT.exists() else {
        "label": "CONF-A6: sealed cohort W21-W38, SIM truth (stationary common target), dev usage model, simulation",
        "cap_mult": str(cap), "fingerprint": fp, "per_wid": {}}
    if out.get("fingerprint") != fp:  # CODE-A6 R1 finding 3: never resume across methods, sizes or code
        sys.exit(f"refusing to resume: fingerprint {out.get('fingerprint')} != {fp}")
    for w in WIDS:
        if w in out["per_wid"]:
            if out["per_wid"][w].get("input_sha256") != input_hash(w):
                sys.exit(f"refusing to resume: inputs of {w} changed since its run")
            continue
        out["per_wid"][w] = run_workload(w, cap)
        out["per_wid"][w]["input_sha256"] = input_hash(w)
        r = out["per_wid"][w]
        med = {k: float(np.median(v)) for k, v in r["times"].items()}
        print(w, "B-FIX %.0f" % r["B-FIX"], " ".join(f"{k} {v:.0f}" for k, v in med.items()),
              "cov %.4f / %.4f" % (r["cov_unbudgeted"], r["cov_budget"]),
              "cert %.2f vs %.2f" % (np.mean(r["cert_ss_budget"]), np.mean(r["cert_indep_budget"])),
              "(%.0f s)" % r["seconds"], flush=True)
        OUT.write_text(json.dumps(out, indent=1))


def paired_median(r, num):
    a = np.array(r["times"][num]) if num != "B-FIX" else np.full(REPS_PAIRED, r["B-FIX"])
    return float(np.median(a / np.array(r["times"]["SHOTSTOP-A6"])))


def summary():
    out = json.loads(OUT.read_text())
    P = out["per_wid"]
    assert len(P) == len(WIDS), "run incomplete"
    rat = {k: {w: paired_median(P[w], k) for w in WIDS} for k in ("B-FIX", "B-INDEP-A6", "B-2STAGE-A5", "SHOTSTOP",
                                                                   "A-NOTERM-R1", "B-STAB")}
    hc = {w: float(np.mean(P[w]["cert_ss_budget"]) / max(np.mean(P[w]["cert_indep_budget"]), 1e-9)) for w in WIDS}
    med = {k: float(np.median(list(v.values()))) for k, v in rat.items()}
    ca_a = all(P[w]["cov_unbudgeted"] >= 0.94 and P[w]["cov_budget"] >= 0.94 for w in WIDS)
    s = {"CA-a": ca_a,  # CODE-A6 R1 finding 4: H-b and H-c are conditional on coverage (prereg §7)
         "CA-b": ca_a and med["B-FIX"] >= 2 and med["B-INDEP-A6"] >= 1.3,
         "CA-c": ca_a and float(np.median(list(hc.values()))) >= 1.25,
         "CA-d": med["B-2STAGE-A5"] >= 1.3,
         "median_ratios": med, "per_wid_ratios": rat, "H-c_per_wid": hc,
         "H-c_median": float(np.median(list(hc.values()))),
         "coverage": {w: (P[w]["cov_unbudgeted"], P[w]["cov_budget"]) for w in WIDS},
         "family_geo": {k: float(math.exp(np.mean([np.mean([math.log(v[w]) for w in ws]) for ws in FAM.values()])))
                        for k, v in rat.items()}}
    out["summary"] = s
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: s[k] for k in ("CA-a", "CA-b", "CA-c", "CA-d", "median_ratios", "H-c_median", "family_geo")},
                     indent=1))


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
