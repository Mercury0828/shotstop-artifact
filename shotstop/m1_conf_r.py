"""Registration CONF-R (prereg/M1.md, incl. addendum 1): rounds and QPU time on the sealed cohort W57-W74.
SIMULATION (SIM truth, dev usage model). Owner ruling #44.

    python shotstop/m1_conf_r.py run       ->  results/CONF_R.json + results/CONF_R_versions_<w>.jsonl.gz
                                              (resumable per workload; fingerprint and input hashes checked)
    python shotstop/m1_conf_r.py summary   ->  results/CONF_R_summary.json (registered statistics)
"""
from __future__ import annotations

import ctypes
import gzip
import hashlib
import json
import math
import pathlib
import sys
import time
from datetime import datetime

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import drift_eval as DE  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import ueb as U  # noqa: E402

WIDS = [f"W{i}" for i in range(57, 75)]
FAM = {"tfim": WIDS[0:3], "heis": WIDS[3:6], "qaoa": WIDS[6:9], "qpe": WIDS[9:12], "ghzbv": WIDS[12:15],
       "hsim": WIDS[15:18]}
REPS = 50
CAP = 4.0
GS = [1.5, 2, 3, 4, 6, 8, 16]
PILOTS = [512, 2048, 8192]
GEO = [f"B-GEO-{g:g}-p{p}" for g in GS for p in PILOTS]
SHARED = ["B-SHARE-A6"] + GEO  # the shared-batching set S of H-r2 / H-r3
COV_SET = ["SHOTSTOP-A6"] + SHARED + ["B-INDEP-A6"]
OTHER = ["B-INDEP-A6", "B-2STAGE-A5", "B-FIX"]
HR1_MIN, HR2_MIN, HR3_MAX = 1.5, 1.20, 2  # addendum 1
QS = [0.0, 60.0, 600.0, 3600.0]  # queue wait per round (s), latency model (secondary)
HW2_SHA = "d59e1d3ea32d44e4e0ea7997f39ffd9d94c2a362aed1e3f051b4b57560a3a955"  # the 7 qpu/HW2_runs/*.json files
OUT = ROOT / "results" / "CONF_R.json"
SUM = ROOT / "results" / "CONF_R_summary.json"


def setup():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0


def load(w):
    return E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist))


def fingerprint():
    h = hashlib.sha256()
    for f in sorted((ROOT / "shotstop").glob("*.py")):
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    tman = ROOT / "derived" / "transpiled" / "MANIFEST.json"  # duration overrides used by m1_sources (R1 finding 5)
    if tman.exists():
        h.update(tman.read_bytes())
    h.update(json.dumps({"reps": REPS, "cap": CAP, "gs": GS, "pilots": PILOTS, "mode": U.MODE,
                         "lo": U.LO_MULT}).encode())
    return h.hexdigest()


def input_hash(w):
    import yaml
    h = hashlib.sha256()
    y = ROOT / "workloads" / "m1" / f"{w}.yaml"
    h.update(y.read_bytes())
    for rec in yaml.safe_load(y.read_text())["circuits"].values():
        h.update((ROOT / rec["sim_file"]).read_bytes())
    return h.hexdigest()


def streams(L, w, r):
    return A5.streams(L, lambda c: M.rng_for("CONF-R", w, "SIM", f"stream/{c}", r))


def run_shared(name, L, w, r):
    share = {k: v for k, v in M.SHARE.items() if k not in ("terminal", "rho", "lam_t")}
    geo = {k: v for k, v in M.SHOTSTOP.items() if k not in ("terminal", "rho", "lam_t", "growth")}
    with streams(L, w, r), U.family():
        if name == "SHOTSTOP-A6":
            fn = lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=CAP)  # noqa: E731
        elif name == "B-SHARE-A6":
            fn = lambda: A5.run_a5(L, None, **share, rule="log", term=None, pack_mode="single")  # noqa: E731
        else:
            g, p = name[len("B-GEO-"):].split("-p")
            fn = lambda: A5.run_a5(L, None, **{**geo, "pilot": int(p)}, growth=("geo", float(g)),  # noqa: E731
                                   rule="log", term=None)
        return U.run_versioned(L, fn)


def run_indep(L, w, r):
    """B-INDEP-A6 (as in CONF-A6b); rounds recorded summed over queries (as run) and as the maximum over queries
    (concurrent per-query runs)."""
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": CAP}
    per_q = []
    orig = A5.run_a5

    def rec(*a, **k):
        out = orig(*a, **k)
        per_q.append(out["rounds"])
        return out
    A5.run_a5 = rec
    try:
        with U.family():
            res, vs = U.run_versioned(L, lambda: A5.run_indep_a5(
                L, None, kw, seed_fn=lambda qid, c: M.rng_for("CONF-R", w, "SIM", f"indep/{qid}/{c}", r)))
    finally:
        A5.run_a5 = orig
    res["rounds_concurrent"] = max(per_q) if per_q else 0
    return res, vs


def joint(res):
    return all(c for _, c in res["reports"].values())


def complete(res):
    return all(c for c, _ in res["reports"].values())


def run():
    setup()
    fp = fingerprint()
    out = json.loads(OUT.read_text()) if OUT.exists() else {
        "label": "CONF-R: W57-W74, SIM truth, dev usage model, simulation", "fingerprint": fp, "per_wid": {}}
    if out["fingerprint"] != fp:
        sys.exit("fingerprint differs from the partial run; refusing to resume")
    for w in out["per_wid"]:  # R1 finding 5: completed workloads re-checked before they are skipped
        if out["per_wid"][w]["input_sha256"] != input_hash(w):
            sys.exit(f"input changed since {w} was run; refusing to resume")
    t0 = time.time()
    for w in WIDS:
        if w in out["per_wid"]:
            continue
        L = load(w)
        row = {"input_sha256": input_hash(w), "n_queries": len(L.W.queries)}
        vers = []
        for name in ["SHOTSTOP-A6"] + SHARED:
            ts, rs, cv, done = [], [], [], []
            for r in range(REPS):
                res, vs = run_shared(name, L, w, r)
                ts.append(float(res["time"]))
                rs.append(int(res["rounds"]))
                cv.append(joint(res))
                done.append(complete(res))
                vers.append({"policy": name, "rep": r, "v": DE.compact(vs)})
            row[name] = {"times": ts, "rounds": rs, "joint": cv, "completed": done}
        ts, rs, rc, cv, done = [], [], [], [], []
        for r in range(REPS):
            res, vs = run_indep(L, w, r)
            ts.append(float(res["time"]))
            rs.append(int(res["rounds"]))
            rc.append(int(res["rounds_concurrent"]))
            cv.append(joint(res))
            done.append(complete(res))
            vers.append({"policy": "B-INDEP-A6", "rep": r, "v": DE.compact(vs)})
        row["B-INDEP-A6"] = {"times": ts, "rounds": rs, "rounds_concurrent": rc, "joint": cv, "completed": done}
        b2 = []
        for r in range(REPS):
            with streams(L, w, r):
                p1, p2 = A5.b2stage_split(L, None, pilot=M.B2_PILOT, nu2=0.25)
            b2.append(E.plan_time(p1, L, M.SCEN) + E.plan_time(p2, L, M.SCEN))
        row["B-2STAGE-A5"] = {"times": b2, "rounds": [2] * REPS, "completed": [True] * REPS}
        bf = float(M.POLICIES["B-FIX"](L, None)["time"])
        row["B-FIX"] = {"times": [bf] * REPS, "rounds": [1] * REPS, "completed": [True] * REPS}
        with gzip.open(ROOT / "results" / f"CONF_R_versions_{w}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for x in vers:
                fh.write(json.dumps(x) + "\n")
        out["per_wid"][w] = row
        # progress only (no statistic): timing and unfinished counts
        print(w, "unfinished", {n: REPS - sum(row[n]["completed"]) for n in COV_SET if REPS - sum(row[n]["completed"])},
              "(%.0f s)" % (time.time() - t0), flush=True)
        OUT.write_text(json.dumps(out, indent=1))
    out["complete"] = True
    OUT.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- registered statistics

def med(xs):
    """Ordinary median (average of the two middle order statistics for even n); an infinite middle value makes the
    median infinite (R1 finding 2)."""
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return float(s[n // 2])
    a, b = s[n // 2 - 1], s[n // 2]
    return math.inf if math.isinf(a) or math.isinf(b) else 0.5 * (a + b)


def median18(xs):
    assert len(xs) == 18
    return med(xs)


def completion_rounds(row, name, key="rounds"):
    """Rounds to completion; an unfinished run is censored at +inf (R1 finding 4)."""
    b = row[name]
    return [float(x) if ok else math.inf for x, ok in zip(b[key], b["completed"])]


def completion_times(row, name):
    b = row[name]
    return [float(x) if ok else math.inf for x, ok in zip(b["times"], b["completed"])]


def ratio_med(row, name):
    """Median over replications of the paired time ratio; unfinished: SHOTSTOP -> 0, baseline -> +inf, both -> 1."""
    ss, b = row["SHOTSTOP-A6"], row[name]
    out = []
    for r in range(REPS):
        s_ok, b_ok = ss["completed"][r], b["completed"][r]
        if s_ok and b_ok:
            out.append(b["times"][r] / ss["times"][r])
        else:
            out.append(math.inf if s_ok else (0.0 if b_ok else 1.0))
    return med(out)


def hw2_overhead():
    """Per-round non-QPU overhead o on the live queue once running: per HW2 run, (last job finished - first job
    running - measured usage) / rounds; o = median over the 7 pinned runs."""
    files = sorted((ROOT / "qpu" / "HW2_runs").glob("*.json"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    if h.hexdigest() != HW2_SHA:
        sys.exit("HW2 run files differ from the pinned set")
    P = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
    vals = []
    for f in files:
        d = json.loads(f.read_text())
        J = list(d["jobs"].values()) if isinstance(d["jobs"], dict) else list(d["jobs"])
        t0 = min(P(j["timestamps"]["running"]) for j in J)
        t1 = max(P(j["timestamps"]["finished"]) for j in J)
        vals.append(((t1 - t0).total_seconds() - sum(j["usage_s"] for j in J)) / d["rounds"])
    return med(vals), vals


def summary():
    setup()  # R1 finding 1: fingerprint under the registered configuration
    d = json.loads(OUT.read_text())
    if not d.get("complete") or d["fingerprint"] != fingerprint():
        sys.exit("run incomplete or fingerprint mismatch")
    P = d["per_wid"]
    for w in WIDS:
        if P[w]["input_sha256"] != input_hash(w):
            sys.exit(f"input changed: {w}")
    gate = {w: {n: float(np.mean(P[w][n]["joint"])) for n in COV_SET} for w in WIDS}
    cov_ok = all(v >= 0.94 for g in gate.values() for v in g.values())
    unfinished = {w: {n: int(REPS - sum(P[w][n]["completed"])) for n in COV_SET} for w in WIDS}
    ss_complete = all(unfinished[w]["SHOTSTOP-A6"] == 0 for w in WIDS)
    per = {}
    for w in WIDS:
        row = P[w]
        rs = med(completion_rounds(row, "SHOTSTOP-A6"))
        tr = {n: ratio_med(row, n) for n in SHARED + OTHER}
        rr = {n: med(completion_rounds(row, n)) for n in SHARED + OTHER}
        match = [tr[n] for n in SHARED if rr[n] <= rs]
        dom = [n for n in SHARED if tr[n] <= 1.0 and rr[n] <= rs]
        per[w] = {"ss_rounds": rs, "time_ratio": tr, "rounds": rr,
                  "indep_rounds_concurrent": med(completion_rounds(row, "B-INDEP-A6", "rounds_concurrent")),
                  "R1": rr["B-SHARE-A6"] / rs, "M": min(match) if match else math.inf, "dominated_by": dom}
    hr1 = median18([per[w]["R1"] for w in WIDS])
    hr2 = median18([per[w]["M"] for w in WIDS])
    ndom = sum(bool(per[w]["dominated_by"]) for w in WIDS)
    o, ovals = hw2_overhead()

    def latency(row, name, q, key="rounds"):
        return med(completion_rounds(row, name, key)) * (q + o) + med(completion_times(row, name))
    lat = {}
    for q in QS:
        lq = {}
        for n in SHARED + OTHER:
            lq[n] = median18([latency(P[w], n, q) / latency(P[w], "SHOTSTOP-A6", q) for w in WIDS])
        # B-INDEP-A6 if its queries ran concurrently: concurrent rounds; QPU time still summed (same jobs, overlapped
        # submission; each round's jobs still bill separately) -- an optimistic latency for B-INDEP
        lq["B-INDEP-A6 (concurrent)"] = median18([latency(P[w], "B-INDEP-A6", q, "rounds_concurrent")
                                                  / latency(P[w], "SHOTSTOP-A6", q) for w in WIDS])
        lat[str(q)] = lq
    holds = ss_complete and cov_ok and hr1 >= HR1_MIN and hr2 >= HR2_MIN and ndom <= HR3_MAX
    s = {"label": "CONF-R registered statistics (simulation)", "coverage": gate, "coverage_gate": cov_ok,
         "unfinished": unfinished, "shotstop_completed_every_run": ss_complete, "per_wid": per,
         "H-r1": hr1, "H-r1_holds": hr1 >= HR1_MIN,
         "H-r2": hr2, "H-r2_holds": hr2 >= HR2_MIN,
         "H-r3_dominated_workloads": ndom, "H-r3_holds": ndom <= HR3_MAX,
         "H-r_holds": holds,
         "secondary": {"time_ratio_median18": {n: median18([per[w]["time_ratio"][n] for w in WIDS])
                                               for n in SHARED + OTHER},
                       "rounds_median18": {n: median18([per[w]["rounds"][n] for w in WIDS]) for n in SHARED + OTHER},
                       "ss_rounds_median18": median18([per[w]["ss_rounds"] for w in WIDS]),
                       "indep_rounds_concurrent_median18": median18([per[w]["indep_rounds_concurrent"] for w in WIDS]),
                       "hw2_overhead_s": o, "hw2_overhead_runs": ovals, "latency_ratio_median18": lat}}
    SUM.write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k.startswith("H-") or k in ("coverage_gate",
                                                                                "shotstop_completed_every_run")},
                     indent=1))
    print(json.dumps(s["secondary"], indent=1))


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
