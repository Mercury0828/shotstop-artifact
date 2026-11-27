"""Registration CONF-A6b (prereg/M1.md): H-c' on the sealed cohort W39-W56, with the budget curve, H-b, CA-d's
statistic, coverage and budget compliance. SIMULATION (SIM truth = stationary common target), dev usage model.

    python shotstop/m1_conf_a6b.py calibrate  ->  results/CONF_A6b_anchors.json   (commit it before evaluating)
    python shotstop/m1_conf_a6b.py evaluate   ->  results/CONF_A6b.json (+ CONF_A6b_versions_W*.jsonl.gz); resumable
    python shotstop/m1_conf_a6b.py summary    ->  hypotheses, intervals, curves
"""
from __future__ import annotations

import ctypes
import gzip
import hashlib
import json
import math
import pathlib
import subprocess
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

WIDS = [f"W{i}" for i in range(39, 57)]
FAM = {"tfim": WIDS[0:3], "heis": WIDS[3:6], "qaoa": WIDS[6:9], "qpe": WIDS[9:12], "ghzbv": WIDS[12:15],
       "hsim": WIDS[15:18]}
BETAS = [round(0.1 * k, 1) for k in range(1, 11)]
CAP = 4.0
REPS_CAL, REPS_EVAL, REPS_COV = 200, 200, 1000
ANCH = ROOT / "results" / "CONF_A6b_anchors.json"
OUT = ROOT / "results" / "CONF_A6b.json"


def setup():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    U.MODE, U.LO_MULT = "mix", 4.0


def load(w):
    return E.load(w, cand_dir=S.write_source("SIM", w, S.sim_dist))


def ss(L, w, tag, r, budget=None):
    with A5.streams(L, lambda c: M.rng_for("CONF-A6b", w, tag, f"stream/{c}", r)), U.family():
        return U.run_versioned(L, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=CAP,
                                                       budget=budget))


def indep(L, w, tag, r, budget=None):
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": CAP}
    with U.family():
        return U.run_versioned(L, lambda: A5.run_indep_a5(
            L, None, kw, budget=budget, seed_fn=lambda qid, c: M.rng_for("CONF-A6b", w, tag, f"indep/{qid}/{c}", r)))


def ncert(r):
    return int(sum(c for c, _ in r["reports"].values()))


def joint(r):
    return all(c for _, c in r["reports"].values())


def fingerprint():
    h = hashlib.sha256()
    for f in sorted((ROOT / "shotstop").glob("*.py")):
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    tman = ROOT / "derived" / "transpiled" / "MANIFEST.json"
    if tman.exists():
        h.update(tman.read_bytes())
    h.update(json.dumps({"cap": CAP, "mode": U.MODE, "lo": U.LO_MULT, "cal": REPS_CAL, "eval": REPS_EVAL,
                         "cov": REPS_COV, "betas": BETAS}).encode())
    return h.hexdigest()


def input_hash(w):
    import yaml
    h = hashlib.sha256()
    y = ROOT / "workloads" / "m1" / f"{w}.yaml"
    h.update(y.read_bytes())
    for rec in yaml.safe_load(y.read_text())["circuits"].values():
        h.update((ROOT / rec["sim_file"]).read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- calibration

def calibrate():
    setup()
    if ANCH.exists():
        sys.exit("anchors exist; calibration is done once")
    out = {"label": "CONF-A6b calibration: B-INDEP-A6 unbudgeted, 200 replications per workload (seeds CAL)",
           "fingerprint": fingerprint(), "per_wid": {}}
    t0 = time.time()
    for w in WIDS:
        L = load(w)
        ts, cens = [], 0
        for j in range(REPS_CAL):
            r, _ = indep(L, w, "CAL", j)
            if joint_cert(r):
                ts.append(r["time"])
            else:
                cens += 1
        # median completion time; censored replications count as +inf (they did not complete); the anchor is
        # unresolved when that median is not finite (at least half the replications censored)
        allt = np.sort(np.array(ts + [math.inf] * cens))
        med = float(np.median(allt))
        resolved = math.isfinite(med)
        tref = med if resolved else None
        out["per_wid"][w] = {"T_ref": tref, "censored": cens, "resolved": resolved, "n_queries": len(L.W.queries),
                             "budgets": {str(b): (b * tref if resolved else None) for b in BETAS},
                             "input_sha256": input_hash(w), "times": ts}
        print(w, "T_ref", tref, "censored", cens, "(%.0f s)" % (time.time() - t0), flush=True)
        ANCH.write_text(json.dumps(out, indent=1))
    out["complete"] = True
    ANCH.write_text(json.dumps(out, indent=1))


def joint_cert(r):
    return all(c for c, _ in r["reports"].values())


# ---------------------------------------------------------------- evaluation

def anchor_digest():
    return hashlib.sha256(ANCH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def anchors_committed():
    rel = str(ANCH.relative_to(ROOT)).replace("\\", "/")
    ok = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    return ok and clean


def run_workload(w, anc):
    L = load(w)
    t0 = time.time()
    res = {"n_queries": len(L.W.queries), "B-FIX": float(M.POLICIES["B-FIX"](L, None)["time"])}
    vers = []
    a = anc["per_wid"][w]
    curve = {}
    if a["resolved"]:
        for b in BETAS:
            cap = a["budgets"][str(b)]
            row = {"budget_s": cap, "ss_cert": [], "in_cert": [], "ss_spend": [], "in_spend": [], "ss_joint": [],
                   "in_joint": []}
            for r in range(REPS_EVAL):
                rs, vs = ss(L, w, "EVAL", r, cap)
                ri, vi = indep(L, w, "EVAL", r, cap)
                row["ss_cert"].append(ncert(rs))
                row["in_cert"].append(ncert(ri))
                row["ss_spend"].append(rs["time"])
                row["in_spend"].append(ri["time"])
                row["ss_joint"].append(joint(rs))
                row["in_joint"].append(joint(ri))
                vers.append({"policy": "SHOTSTOP-A6", "beta": b, "rep": r, "v": DE.compact(vs)})
                vers.append({"policy": "B-INDEP-A6", "beta": b, "rep": r, "v": DE.compact(vi)})
            row["compliance_violations"] = int(sum(s > cap + 1e-9 for s in row["ss_spend"] + row["in_spend"]))
            curve[str(b)] = row
        # coverage at beta 0.5: 1,000 replications (the first 200 are the evaluation runs above)
        cap = a["budgets"]["0.5"]
        cov_b = sum(curve["0.5"]["ss_joint"])
        extra_spend = []
        for r in range(REPS_EVAL, REPS_COV):
            rs, vs = ss(L, w, "EVAL", r, cap)
            cov_b += joint(rs)
            extra_spend.append(rs["time"])
            vers.append({"policy": "SHOTSTOP-A6", "beta": 0.5, "rep": r, "v": DE.compact(vs)})
        res["cov_budget_0.5"] = cov_b / REPS_COV
        res["cov_extra_spend"] = extra_spend  # CODE-A6b R1 finding 7
        res["cov_extra_violations"] = int(sum(x > cap + 1e-9 for x in extra_spend))
    res["curve"] = curve
    # unbudgeted: H-b, CA-d, coverage
    rows = {"SHOTSTOP-A6": [], "B-INDEP-A6": [], "B-2STAGE-A5": []}
    done = {"SHOTSTOP-A6": [], "B-INDEP-A6": []}  # CODE-A6b R1 finding 4: completion status (all queries certified)
    cov_u = 0
    for r in range(REPS_COV):
        rs, vs = ss(L, w, "EVAL-U", r)
        cov_u += joint(rs)
        vers.append({"policy": "SHOTSTOP-A6", "beta": None, "rep": r, "v": DE.compact(vs)})
        if r < REPS_EVAL:
            rows["SHOTSTOP-A6"].append(rs["time"])
            done["SHOTSTOP-A6"].append(joint_cert(rs))
            ri, vi = indep(L, w, "EVAL-U", r)
            rows["B-INDEP-A6"].append(ri["time"])
            done["B-INDEP-A6"].append(joint_cert(ri))
            vers.append({"policy": "B-INDEP-A6", "beta": None, "rep": r, "v": DE.compact(vi)})
            with A5.streams(L, lambda c: M.rng_for("CONF-A6b", w, "EVAL-U", f"stream/{c}", r)):
                p1, p2 = A5.b2stage_split(L, None, pilot=M.B2_PILOT, nu2=0.25)
            rows["B-2STAGE-A5"].append(E.plan_time(p1, L, M.SCEN) + E.plan_time(p2, L, M.SCEN))
    res["times"] = rows
    res["completed"] = done
    res["cov_unbudgeted"] = cov_u / REPS_COV
    res["seconds"] = time.time() - t0
    res["input_sha256"] = input_hash(w)
    with gzip.open(ROOT / "results" / f"CONF_A6b_versions_{w}.jsonl.gz", "wt", encoding="utf-8") as fh:
        for x in vers:
            fh.write(json.dumps(x) + "\n")
    return res


def evaluate():
    setup()
    anc = json.loads(ANCH.read_text())
    if not anc.get("complete") or not anchors_committed():
        sys.exit("anchors must be complete and committed (frozen) before any budgeted run")
    fp = fingerprint()
    if anc["fingerprint"] != fp:  # CODE-A6b R1 finding 2: anchors must describe the frozen comparator
        sys.exit("anchors were calibrated under a different code / configuration fingerprint")
    ad = anchor_digest()
    out = json.loads(OUT.read_text()) if OUT.exists() else {
        "label": "CONF-A6b: sealed cohort W39-W56, SIM truth, dev usage model, simulation", "fingerprint": fp,
        "anchor_sha256": ad, "per_wid": {}}
    if out["fingerprint"] != fp:
        sys.exit("refusing to resume: fingerprint changed")
    if out.get("anchor_sha256") != ad:  # CODE-A6b R1 finding 3
        sys.exit("refusing to resume: anchors changed since the first evaluated workload")
    for w in WIDS:
        if anc["per_wid"][w]["input_sha256"] != input_hash(w):
            sys.exit(f"inputs of {w} changed since calibration")
        if w in out["per_wid"]:
            if out["per_wid"][w]["input_sha256"] != input_hash(w):
                sys.exit(f"inputs of {w} changed since its run")
            continue
        out["per_wid"][w] = run_workload(w, anc)
        r = out["per_wid"][w]
        c5 = r["curve"].get("0.5")
        print(w, "T_ref", anc["per_wid"][w]["T_ref"],
              "beta0.5 cert %.2f vs %.2f" % (np.mean(c5["ss_cert"]), np.mean(c5["in_cert"])) if c5 else "unresolved",
              "SS %.0f INDEP %.0f B-FIX %.0f B2 %.0f" % (np.median(r["times"]["SHOTSTOP-A6"]),
                                                       np.median(r["times"]["B-INDEP-A6"]), r["B-FIX"],
                                                       np.median(r["times"]["B-2STAGE-A5"])),
              "cov %.4f / %s" % (r["cov_unbudgeted"], r.get("cov_budget_0.5")), "(%.0f s)" % r["seconds"], flush=True)
        OUT.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- summary

def ratio_of_means(s, i):
    ms, mi = float(np.mean(s)), float(np.mean(i))
    if ms == 0 and mi == 0:
        return 1.0
    if mi == 0:
        return math.inf
    return ms / mi


def median18(v):
    x = sorted(v)
    return 0.5 * (x[8] + x[9])


def q_ext(b, q):
    """Quantile of an extended-real sample by order statistics (inverted CDF; no arithmetic between infinities)."""
    x = np.sort(np.asarray(b, dtype=float))
    k = max(int(math.ceil(q * len(x))) - 1, 0)
    return float(x[k])


def summary():
    out = json.loads(OUT.read_text())
    anc = json.loads(ANCH.read_text())
    if out.get("anchor_sha256") != anchor_digest():  # CODE-A6b R1 finding 3
        sys.exit("results were produced with different anchors")
    P = out["per_wid"]
    assert len(P) == len(WIDS), "evaluation incomplete"
    rng = np.random.default_rng([20261122, 393])
    resolved = [w for w in WIDS if anc["per_wid"][w]["resolved"]]
    full = len(resolved) == 18
    Rw = {w: ratio_of_means(P[w]["curve"]["0.5"]["ss_cert"], P[w]["curve"]["0.5"]["in_cert"]) for w in resolved}
    hc = median18([Rw[w] for w in WIDS]) if full else None
    ci_a = ci_b = None
    if full:  # CODE-A6b R1 finding 5: intervals only for the registered full-cohort statistic
        boot_a, boot_b = [], []
        for _ in range(2000):
            v = []
            for w in WIDS:
                idx = rng.integers(0, REPS_EVAL, REPS_EVAL)
                v.append(ratio_of_means(np.array(P[w]["curve"]["0.5"]["ss_cert"])[idx],
                                        np.array(P[w]["curve"]["0.5"]["in_cert"])[idx]))
            boot_a.append(median18(v))
        for _ in range(2000):
            boot_b.append(median18([Rw[w] for ws in FAM.values() for w in rng.choice(ws, size=3, replace=True)]))
        ci_a = [q_ext(boot_a, 0.025), q_ext(boot_a, 0.975)]  # finding 6: extended-real quantiles
        ci_b = [q_ext(boot_b, 0.025), q_ext(boot_b, 0.975)]

    def ratios(w, num):
        """per-replication time ratios num / SHOTSTOP-A6; an unfinished run counts as +inf time (finding 4)."""
        ts = np.array([t if d else math.inf for t, d in zip(P[w]["times"]["SHOTSTOP-A6"],
                                                             P[w]["completed"]["SHOTSTOP-A6"])])
        if num == "B-FIX":
            a = np.full(REPS_EVAL, P[w]["B-FIX"])
        elif num == "B-INDEP-A6":
            a = np.array([t if d else math.inf for t, d in zip(P[w]["times"][num], P[w]["completed"][num])])
        else:
            a = np.array(P[w]["times"][num])
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(np.isinf(ts), np.where(np.isinf(a), np.nan, 0.0), a / ts)
        return r

    def paired_median(w, num):
        r = ratios(w, num)
        # ordinary median (average of the two middle ratios for an even count), registered H-b reducer (R2)
        return float(np.median(np.where(np.isnan(r), 1.0, r))) if len(r) else math.nan

    hb = {k: median18([paired_median(w, k) for w in WIDS]) for k in ("B-FIX", "B-INDEP-A6", "B-2STAGE-A5")}
    unfinished = {w: {k: int(sum(not d for d in P[w]["completed"][k])) for k in P[w]["completed"]} for w in WIDS}
    # finding 1: coverage gate needs every required value present and >= 0.94
    # every required coverage value must be present (R2: an unresolved anchor leaves the budgeted coverage missing,
    # so the coverage condition, and every claim conditional on it, is unresolved rather than met)
    cov_missing = [w for w in WIDS if P[w].get("cov_budget_0.5") is None]
    cov_ok = (not cov_missing) and all(P[w]["cov_unbudgeted"] >= 0.94 and P[w]["cov_budget_0.5"] >= 0.94
                                       for w in WIDS)
    curves = {w: {b: {"mean_cert_ss": float(np.mean(P[w]["curve"][b]["ss_cert"])),
                      "mean_cert_in": float(np.mean(P[w]["curve"][b]["in_cert"])),
                      "F_ss": float(np.mean(P[w]["curve"][b]["ss_cert"])) / P[w]["n_queries"],
                      "F_in": float(np.mean(P[w]["curve"][b]["in_cert"])) / P[w]["n_queries"],
                      "spend_ss": float(np.mean(P[w]["curve"][b]["ss_spend"])),
                      "spend_in": float(np.mean(P[w]["curve"][b]["in_spend"])),
                      "cov_ss": float(np.mean(P[w]["curve"][b]["ss_joint"])),
                      "cov_in": float(np.mean(P[w]["curve"][b]["in_joint"]))}
                  for b in P[w]["curve"]} for w in resolved}
    for w in curves:
        for b in curves[w]:
            curves[w][b]["F_diff"] = curves[w][b]["F_ss"] - curves[w][b]["F_in"]
    G = float(np.mean([c["F_diff"] for w in WIDS for c in curves[w].values()])) if full else None
    G_resolved_only = (float(np.mean([c["F_diff"] for w in curves for c in curves[w].values()]))
                       if curves and not full else None)
    fam_curve = ({b: {k: float(np.mean([np.mean([curves[w][b][k] for w in ws]) for ws in FAM.values()]))
                      for k in ("F_ss", "F_in", "F_diff")} for b in (str(x) for x in BETAS)} if full else None)
    fam_hc = {f: {"R_w": [Rw.get(w) for w in ws],
                  "mean_cert_ss": [curves[w]["0.5"]["mean_cert_ss"] if w in curves else None for w in ws],
                  "mean_cert_in": [curves[w]["0.5"]["mean_cert_in"] if w in curves else None for w in ws],
                  "F_diff": [curves[w]["0.5"]["F_diff"] if w in curves else None for w in ws]} for f, ws in FAM.items()}
    viol = int(sum(P[w]["curve"][b]["compliance_violations"] for w in resolved for b in P[w]["curve"])) + int(
        sum(P[w].get("cov_extra_violations", 0) for w in resolved))
    geo = (math.inf if any(math.isinf(v) for v in Rw.values()) else float(math.exp(np.mean(np.log(list(Rw.values()))))))
    s = {"H-c'": hc, "H-c'_holds": (hc is not None and math.isfinite(hc) and hc >= 1.25 and cov_ok),
         "H-c'_unresolved_magnitude": hc is not None and not math.isfinite(hc),
         "H-c'_CI_replications": ci_a, "H-c'_CI_workloads": ci_b,
         "R_w": Rw, "infinite_R_w": [w for w, v in Rw.items() if math.isinf(v)],
         "geo_mean_R_w": geo if full else None, "unresolved_anchors": [w for w in WIDS if w not in resolved],
         "family_beta0.5": fam_hc,
         "H-b": hb, "H-b_holds": cov_ok and hb["B-FIX"] >= 2 and hb["B-INDEP-A6"] >= 1.3,
         "CA-d_stat": hb["B-2STAGE-A5"], "CA-d_holds": cov_ok and hb["B-2STAGE-A5"] >= 1.3,
         "unfinished_unbudgeted_runs": unfinished,
         "coverage_ok": cov_ok, "coverage_missing_unresolved": cov_missing, "coverage": {w: (P[w]["cov_unbudgeted"], P[w].get("cov_budget_0.5")) for w in WIDS},
         "G": G, "G_resolved_only_DESCRIPTIVE": G_resolved_only, "family_balanced_curve": fam_curve,
         "compliance_violations": viol, "curves": curves}
    out["summary"] = s
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "curves"}, indent=1, default=str))


if __name__ == "__main__":
    {"calibrate": calibrate, "evaluate": evaluate, "summary": summary}[sys.argv[1]]()
