"""Hardware job runner for the approved QPU tiers (guide §0e). HW0 plan from qpu/HW0_estimate.md; HW1 recorded shot
pools in `hw.py pool ...` (see the HW1 section below; plan from derived/transpiled/MANIFEST.json, qpu/HW1_estimate.md).

HW0 modes:
  (default)            local dry run: build + transpile the jobs, print the plan and reservations; submits NOTHING.
  --ibm-dry-run        submit every job with dry_run=True (IBM reports the usage it would charge; 0 QPU-s per IBM docs).
  --approved HW0 --cap 60   real submission with admission control:
                       measured tier usage + R(new job) <= cap  (jobs run one at a time, so no other job is running).
Resume: qpu/<tier>_manifest[_dryrun].json records every submitted job id; a submitted job is retrieved by id, never
resubmitted. Every finished real job is appended to qpu/ledger.csv with its raw per-shot bitstrings (returned order) in
qpu/raw/<job_id>.npz. The API token is read by QiskitRuntimeService from ~/.qiskit and never touched here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import pathlib
import sys
import time

import numpy as np
from qiskit import ClassicalRegister, qasm3, qpy, transpile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import circuits as C  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
QPU = ROOT / "qpu"
EST_SHA = "9505d3068cba2850f0a4e1a904a70d40151be2b230012eb0e4d915f1cc3bcc73"
SUBJOB_OVERHEAD = 2.0
REP_DELAY = 250e-6


def hw0_circuits():
    """The three circuits named in qpu/HW0_estimate.md (definitions identical to workloads/candidates/*.yaml)."""
    return {
        "W01_H0_Z": C.CircuitSpec("W01_H0_Z", "tfim", C.basis_change(C.ansatz_state(8, seed=101), "Z"), list(range(8))),
        "W12_s0": C.CircuitSpec("W12_s0", "hsim", C.tfim_trotter(14, 1.0, 0.5, 4), list(range(14))),
        "W12_s4": C.CircuitSpec("W12_s4", "hsim", C.tfim_trotter(20, 1.2, 0.5, 4), list(range(20))),
    }


# (label, circuit, n_pubs, shots per PUB, purpose) in the submission order of the estimate file
HW0_JOBS = [
    ("A1", "W01_H0_Z", 1, 2048, "A1 peek"),
    ("M1", "W01_H0_Z", 1, 256, "metering"), ("M2", "W01_H0_Z", 1, 8192, "metering"),
    ("M3", "W01_H0_Z", 4, 2048, "metering"), ("M4", "W01_H0_Z", 16, 512, "metering"),
    ("M5", "W12_s0", 16, 256, "metering"), ("M6", "W12_s4", 4, 2048, "metering"), ("M7", "W12_s4", 1, 2048, "metering"),
    ("R1", "W01_H0_Z", 1, 1024, "repeat"), ("A2", "W01_H0_Z", 1, 2048, "A1 peek"),
    ("R2", "W01_H0_Z", 1, 1024, "repeat"), ("A3", "W01_H0_Z", 1, 2048, "A1 peek"),
    ("R3", "W01_H0_Z", 1, 1024, "repeat"), ("A4", "W01_H0_Z", 1, 2048, "A1 peek"),
]
RESERVATION = {"A": 4, "M1": 3, "M2": 6, "M3": 6, "M4": 6, "M5": 4, "M6": 6, "M7": 4, "R": 3}


def reservation(label):
    # Addendum 2026-11-23 (qpu/HW0_addendum.md): the first job (A1, 2,048 shots) was cancelled by max_execution_time = 4 s
    # although IBM billed 3 s; the job-time limit is evidently not the billed usage. R(job) is raised to 10 s per job
    # (used for max_execution_time and for admission while usage is pending); the 60-s cap on counted usage is unchanged.
    return max(10, RESERVATION.get(label, RESERVATION.get(label[0])))


def transpiled(spec, backend):
    qc = spec.logical.copy()
    cr = ClassicalRegister(len(spec.measured), "meas")
    qc.add_register(cr)
    for i, q in enumerate(spec.measured):
        qc.measure(q, cr[i])
    tq = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=11)
    buf = io.BytesIO()
    qpy.dump(tq, buf)
    q3 = qasm3.dumps(tq)
    return tq, {"qpy_sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                "qasm3_sha256": hashlib.sha256(q3.encode()).hexdigest(),
                "duration_s": float(tq.estimate_duration(backend.target, unit="s"))}


def estimate(n_pubs, shots, dur):
    return SUBJOB_OVERHEAD + n_pubs * shots * (REP_DELAY + dur)


def atomic_write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def ledger_has(job_id):
    f = QPU / "ledger.csv"
    return f.exists() and job_id in f.read_text(encoding="utf-8")


def write_ledger(rec, p, tier):
    ts = (rec.get("metrics") or {}).get("timestamps", {})
    with open(QPU / "ledger.csv", "a", encoding="utf-8") as f:
        f.write(",".join(str(x) for x in [
            dt.date.today().isoformat(), rec["job_id"], tier, "job", "ibm_cleveland", p["circuit"], p["n_pubs"],
            p["shots"], rec["usage_s"], rec["usage_ru"], ts.get("created", ""), ts.get("running", ""),
            ts.get("finished", ""), rec["calib_snapshot"], rec.get("raw_file", ""), rec.get("raw_sha256", ""),
            f"{p['label']} {p['purpose']} {rec['final_state']}"]) + "\n")


def counted(rec):
    """Usage counted against the cap: measured seconds when final, otherwise the reservation (never NaN, never 0 while
    IBM's usage is still pending) — code review R1 findings 1 and 2."""
    if rec.get("usage_final"):
        return float(rec["usage_s"])
    return float(rec["reservation_s"])


def wait_usage(job, tries=60, pause=10):
    """Poll metrics until IBM reports a final (non-pending) usage; return (seconds, ru, metrics, final?)."""
    m = {}
    for _ in range(tries):
        m = job.metrics()
        u = m.get("usage", {}) or {}
        st = u.get("status")  # final only when a status is present and is not "pending" (runtime treats missing as pending)
        if st is not None and st != "pending" and u.get("qpu_charge_time_seconds") is not None:
            try:
                return float(job.usage()), float(job.usage(resource_units=True)), m, True
            except Exception:  # noqa: BLE001
                pass
        time.sleep(pause)
    return float("nan"), float("nan"), m, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ibm-dry-run", action="store_true")
    ap.add_argument("--approved", default=None)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--estimate-sha", default=None)
    a = ap.parse_args()
    tier = "HW0"  # this runner implements the HW0 plan only (code review R1 finding 7)
    real = a.approved is not None
    if real:
        if a.approved != "HW0" or a.cap is None or not math.isfinite(a.cap) or not (0 < a.cap <= 60):
            sys.exit("refusing: real submission needs --approved HW0 --cap <finite seconds <= 60 (owner approval)>")
        est = hashlib.sha256((QPU / "HW0_estimate.md").read_bytes()).hexdigest()
        if est != EST_SHA or a.estimate_sha != EST_SHA:
            sys.exit(f"refusing: estimate file sha256 {est} does not match the approved {EST_SHA}")
    from qiskit_ibm_runtime import QiskitRuntimeService, Sampler

    service = QiskitRuntimeService()
    backend = service.backend("ibm_cleveland")
    specs = hw0_circuits()
    tcs = {k: transpiled(v, backend) for k, v in specs.items()}
    plan = []
    for label, cid, npub, shots, purpose in HW0_JOBS:
        plan.append({"label": label, "circuit": cid, "n_pubs": npub, "shots": shots, "purpose": purpose,
                     "estimate_s": estimate(npub, shots, tcs[cid][1]["duration_s"]), "reservation_s": reservation(label),
                     **tcs[cid][1]})
    print("jobs", len(plan), "sum estimate %.1f s, sum reservations %d s"
          % (sum(p["estimate_s"] for p in plan), sum(p["reservation_s"] for p in plan)))
    if not real and not a.ibm_dry_run:
        print("local dry run only: nothing submitted")
        return
    man_path = QPU / f"{tier}_manifest{'' if real else '_dryrun'}.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"jobs": {}}
    props = backend.properties()
    snap = ROOT / "calib" / "props" / f"ibm_cleveland_props_{props.last_update_date.strftime('%Y%m%dT%H%M%SZ')}.json"
    if not snap.exists():
        snap.write_text(json.dumps(props.to_dict(), default=str))
    for p in plan:
        lab = p["label"]
        rec = man["jobs"].get(lab)
        # intent recorded BEFORE submission (finding 3): a crash after acceptance is recovered via the job tag
        if rec is not None and rec.get("status") == "SUBMITTING":
            found = list(service.jobs(job_tags=[rec["tag"]], limit=5))
            if not found:
                sys.exit(f"refusing to resubmit {lab}: intent recorded (tag {rec['tag']}) but no job found; check the IBM dashboard")
            rec.update({"job_id": found[0].job_id(), "status": "SUBMITTED"})
            atomic_write(man_path, man)
        if rec is None:
            if real:
                used = sum(counted(r) for r in man["jobs"].values() if r.get("job_id"))
                if used + p["reservation_s"] > a.cap:
                    print(f"admission refused for {lab}: counted {used:.1f} + R {p['reservation_s']} > cap {a.cap}")
                    break
                # early-stop rule on the first three jobs that COMPLETED with final usage (addendum 2026-11-23: A1 was
                # cancelled and its usage stays 'pending'); every earlier job is final or counted at its reservation
                prior = [man["jobs"][q["label"]] for q in plan if q["label"] in man["jobs"] and man["jobs"][q["label"]].get("job_id")]
                if any(not r.get("usage_final") and "ERROR" not in str(r.get("final_state", "")).upper() for r in prior):
                    print("pausing: a submitted job's usage is not final yet; re-run later")
                    break
                firsts = [r for r in prior if r.get("usage_final")][:3]
                if len(firsts) == 3:
                    if np.mean([r["usage_s"] / r["estimate_s"] for r in firsts]) > 1.5:
                        print("stopping: mean usage/estimate of the first 3 jobs > 1.5 (estimate-file rule)")
                        break
            stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')
            tag_ = f"shotstop-{tier}{'' if real else '-dry'}-{lab}-{stamp}"
            rec = {"status": "SUBMITTING", "tag": tag_, **p}
            man["jobs"][lab] = rec
            atomic_write(man_path, man)
            sampler = Sampler(mode=backend)
            sampler.options.default_shots = p["shots"]
            sampler.options.twirling.enable_gates = False
            sampler.options.twirling.enable_measure = False
            sampler.options.dynamical_decoupling.enable = False
            sampler.options.environment.job_tags = [tag_]
            if real:
                sampler.options.max_execution_time = int(p["reservation_s"])
            job = sampler.run([tcs[p["circuit"]][0]] * p["n_pubs"], shots=p["shots"], dry_run=not real)
            rec.update({"job_id": job.job_id(), "status": "SUBMITTED",
                        "submitted_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
            atomic_write(man_path, man)
            print("submitted", lab, rec["job_id"], flush=True)
        if rec.get("status") == "DONE" and rec.get("usage_final"):
            if real and not ledger_has(rec["job_id"]):  # reconcile a ledger row lost in a crash (R2 finding 6)
                write_ledger(rec, p, tier)
            continue
        if rec.get("status") == "DONE" and "ERROR" in str(rec.get("final_state", "")).upper():
            continue  # cancelled job already recorded; its reservation stays counted (addendum)
        job = service.job(rec["job_id"])
        res, err = None, None
        try:
            res = job.result()  # waits
        except Exception as e:  # cancelled / failed jobs are still accounted (finding 5)
            err = repr(e)
        usage_s, usage_ru, metrics, final = wait_usage(job)
        rec.update({"status": "DONE", "final_state": str(job.status()), "error": err, "usage_final": final,
                    "usage_s": usage_s if final else None, "usage_ru": usage_ru if final else None,
                    "metrics": metrics, "calib_snapshot": str(snap.relative_to(ROOT))})
        if real and res is not None and "raw_file" not in rec:
            arrays = {f"pub{i}": np.array(pr.data.meas.get_bitstrings()) for i, pr in enumerate(res)}
            raw = QPU / "raw" / f"{rec['job_id']}.npz"
            np.savez_compressed(raw, **arrays)
            rec["raw_file"] = str(raw.relative_to(ROOT))
            rec["raw_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
        atomic_write(man_path, man)  # commit before the ledger append (finding 6)
        if real and final and not ledger_has(rec["job_id"]):
            write_ledger(rec, p, tier)
        print("done", lab, rec["final_state"], "usage_s", usage_s, "ru", usage_ru, "final", final,
              "estimate", round(p["estimate_s"], 2), flush=True)
        if not final:
            print(f"usage of {lab} not final yet; its reservation stays counted; re-run later to refresh")
    if real:
        print("tier usage counted:", round(sum(counted(r) for r in man["jobs"].values() if r.get("job_id")), 2))


# ===================================================================== HW1 pool mode (M1a; prereg/M1.md §9)
#
#   python shotstop/hw.py pool --window 1                 local plan only (loads + verifies the stored circuits)
#   python shotstop/hw.py pool --window 1 --mock DIR      offline mock cloud under DIR (resume tests; writes only DIR)
#   python shotstop/hw.py pool --window 1 --approved HW1 --cap 600 --estimate-sha <sha>   real submission
#
# One invocation handles one calibration window: it first reconciles every job of the tier already in the manifest
# (retrieve by id or by tag, never resubmit), then submits at most --max-jobs new jobs of that window, one at a time,
# each only if: no tier job has non-final usage; the tier's first job passed the early-stop rule; the calibration
# window key (sx + cz recalibration dates) equals the window's first job's; >= --min-gap-h hours since the window's
# previous submission; counted tier usage + R(new) <= cap; account remaining >= 1.1 x (cap - counted).
TRANSPILED = ROOT / "derived" / "transpiled"
LIVE_WIDS = ("W04", "W09", "W12")
POOL_SHOTS = 10_000
POOL_WINDOWS = {1: ("P", 5, None), 2: ("L", 3, LIVE_WIDS)}  # label prefix, number of jobs, workloads (None = all stored)
RES_FACTOR, EARLY_STOP = 1.2, 1.15
CLEAR_MIN_AGE_H = 1.0  # review finding 4: an intent may be cleared only once it is this old


class Paths:
    def __init__(self, base: pathlib.Path):
        self.qpu, self.calib = base / "qpu", base / "calib" / "props"
        self.raw, self.ledger = self.qpu / "raw", self.qpu / "ledger.csv"
        for d in (self.qpu, self.calib, self.raw):
            d.mkdir(parents=True, exist_ok=True)


def crash_point(name, label):
    """Fault injection for the kill -> restart -> resume test only (env SHOTSTOP_CRASH_AT=<point>:<label>)."""
    import os
    if os.environ.get("SHOTSTOP_CRASH_AT") == f"{name}:{label}":
        print(f"[test] simulated crash at {name}:{label}", flush=True)
        os._exit(9)


def load_stored(window):
    """Stored transpiled circuits of the window, verified against derived/transpiled/MANIFEST.json (file sha256 and
    canonical hash after loading). Returns (cids, circuits, manifest, manifest_sha256)."""
    mp = TRANSPILED / "MANIFEST.json"
    man_bytes = mp.read_bytes()
    man = json.loads(man_bytes)
    wids = POOL_WINDOWS[window][2]
    cids = sorted(c for c, r in man["circuits"].items() if wids is None or r["wid"] in wids)
    circs = []
    for c in cids:
        r = man["circuits"][c]
        raw = (ROOT / r["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["qpy_sha256"]:
            sys.exit(f"refusing: {r['file']} sha256 differs from the manifest")
        tq = qpy.load(io.BytesIO(raw))[0]
        if C.canonical_hash(tq) != r["canonical_hash"]:
            sys.exit(f"refusing: canonical hash of {c} differs from the manifest")
        circs.append(tq)
    return cids, circs, man, hashlib.sha256(man_bytes).hexdigest()


def pool_plan(man):
    """All jobs of the tier (both windows), in submission order. t-hat from the frozen HW0 usage model (engine 'dev')."""
    from shotstop import engine as E
    plan = []
    for w, (pre, njobs, wids) in POOL_WINDOWS.items():
        cids = sorted(c for c, r in man["circuits"].items() if wids is None or r["wid"] in wids)
        s_c = {c: E.REP_DELAY + float(man["circuits"][c]["duration_s"]) for c in cids}
        t_hat = E.job_time(POOL_SHOTS, cids, s_c, E.SCENARIOS["dev"])
        for j in range(1, njobs + 1):
            plan.append({"label": f"{pre}{j}", "window": w, "circuits": cids, "n_pubs": len(cids), "shots": POOL_SHOTS,
                         "estimate_s": t_hat, "reservation_s": int(math.ceil(RES_FACTOR * t_hat)),
                         "purpose": f"pool window {w}"})
    return plan


def window_key(props: dict) -> str:
    """Calibration-window key: the most common date-hour of the cz and of the sx gate_error parameters (the daily
    sx + cz recalibration, D0 / HI-4 #13). Hourly single-pair refreshes do not change it."""
    import collections
    key = []
    for gname in ("cz", "sx"):
        cnt = collections.Counter(str(p.get("date"))[:13] for g in props["gates"] if g.get("gate", g.get("name")) == gname
                                  for p in g["parameters"] if p["name"] == "gate_error")
        key.append(f"{gname}@{cnt.most_common(1)[0][0] if cnt else 'none'}")
    return " ".join(key)


def snapshot(backend, paths):
    props = backend.properties(refresh=True)  # R5 finding 1: the SDK otherwise returns its cached properties
    f = paths.calib / f"ibm_cleveland_props_{props.last_update_date.strftime('%Y%m%dT%H%M%SZ')}.json"
    if not f.exists():
        f.write_text(json.dumps(props.to_dict(), default=str))
    return f, window_key(json.loads(f.read_text()))


def save_raw(res, cids, path):
    """Per-shot outcomes in returned order as integers (bit i = classical bit i = measured qubit i, the SIM index
    convention), one array per PUB, plus the circuit ids in PUB order."""
    arrays = {f"pub{i}": np.array([int(s, 2) for s in pr.data.meas.get_bitstrings()], dtype=np.uint32)
              for i, pr in enumerate(res)}
    if len(arrays) != len(cids):
        raise RuntimeError(f"result has {len(arrays)} PUBs, expected {len(cids)}")
    np.savez_compressed(path, cids=np.array(cids), **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pool_ledger_row(rec, paths):
    ts = (rec.get("metrics") or {}).get("timestamps", {})
    with open(paths.ledger, "a", encoding="utf-8") as f:
        f.write(",".join(str(x) for x in [
            dt.date.today().isoformat(), rec["job_id"], "HW1", "job", "ibm_cleveland",
            f"pool-w{rec['window']}({rec['n_pubs']} circuits; derived/transpiled/MANIFEST.json {rec['transpiled_manifest_sha256'][:12]})",
            rec["n_pubs"], rec["shots"], rec["usage_s"], rec["usage_ru"], ts.get("created", ""), ts.get("running", ""),
            ts.get("finished", ""), rec["calib_snapshot"], rec.get("raw_file", ""), rec.get("raw_sha256", ""),
            f"{rec['label']} {rec['purpose']} {rec['final_state']} window_key={rec['window_key']}"]) + "\n")


def pool_main(argv):
    ap = argparse.ArgumentParser(prog="hw.py pool")
    ap.add_argument("--window", type=int, choices=sorted(POOL_WINDOWS), required=True)
    ap.add_argument("--mock", default=None, help="offline mock cloud directory (tests)")
    ap.add_argument("--approved", default=None)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--estimate-sha", default=None)
    ap.add_argument("--max-jobs", type=int, default=1)
    ap.add_argument("--min-gap-h", type=float, default=3.0)
    ap.add_argument("--clear-intent", default=None, help="label whose recorded intent has NO job on IBM (dashboard checked)")
    ap.add_argument("--clear-min-age-h", type=float, default=None, help="mock tests only (real mode: fixed 1 h)")
    a = ap.parse_args(argv)
    tier = "HW1"
    if a.clear_min_age_h is not None and a.mock is None:
        sys.exit("refusing: --clear-min-age-h is for mock tests only")
    clear_min_age = CLEAR_MIN_AGE_H if a.clear_min_age_h is None else a.clear_min_age_h
    cids, circs, tman, tman_sha = load_stored(a.window)
    plan = pool_plan(tman)
    print("tier", tier, "jobs", len(plan), "sum t-hat %d s, sum R %d s" % (sum(p["estimate_s"] for p in plan),
                                                                     sum(p["reservation_s"] for p in plan)))
    for p in plan:
        print(" ", p["label"], "window", p["window"], p["n_pubs"], "PUBs x", p["shots"], "t-hat", p["estimate_s"],
              "R", p["reservation_s"])
    real, mock = a.approved is not None, a.mock is not None
    if real and mock:
        sys.exit("refusing: --approved and --mock are exclusive")
    if real:
        if a.approved != tier or a.cap is None or not math.isfinite(a.cap) or not (0 < a.cap <= 600):
            sys.exit("refusing: real submission needs --approved HW1 --cap <finite seconds <= 600 (owner approval)>")
        est_file, sha_file = QPU / "HW1_estimate.md", QPU / "HW1_estimate.sha256"
        if not sha_file.exists():
            sys.exit("refusing: qpu/HW1_estimate.sha256 missing (the estimate is not final)")
        est = hashlib.sha256(est_file.read_bytes()).hexdigest()
        if not (est == a.estimate_sha == sha_file.read_text().split()[0]):
            sys.exit(f"refusing: estimate sha256 {est} does not match the approved one")
        if f"transpiled manifest sha256: {tman_sha}" not in est_file.read_text(encoding="utf-8"):
            sys.exit("refusing: the approved estimate does not name this transpiled manifest")
        # review arbiter note on claim 6: the estimate and its .sha256 must be committed and unmodified
        if not committed_clean([est_file, sha_file, TRANSPILED / "MANIFEST.json"]):
            sys.exit("refusing: the estimate, its .sha256 or the transpiled manifest is not committed or has local changes")
    if not real and not mock:
        print("local plan only: nothing submitted")
        return
    cap = a.cap if real else (a.cap or 600.0)
    paths = Paths(ROOT if real else pathlib.Path(a.mock))
    if real:
        from qiskit_ibm_runtime import QiskitRuntimeService, Sampler
        service = QiskitRuntimeService()
    else:
        from shotstop.hw_mock import MockCloud, MockSampler as Sampler
        service = MockCloud(pathlib.Path(a.mock) / "cloud", tman)
    backend = service.backend("ibm_cleveland")
    man_path = paths.qpu / f"{tier}_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"jobs": {}}
    snap, wkey = snapshot(backend, paths)
    print("calibration window key now:", wkey)

    poll = 0 if mock else 10  # seconds between usage polls

    def now():
        return dt.datetime.now(dt.timezone.utc)

    if a.clear_intent:
        rec = man["jobs"].get(a.clear_intent)
        if rec is None or rec.get("status") != "SUBMITTING":
            sys.exit(f"refusing to clear {a.clear_intent}: no SUBMITTING intent")
        # review finding 4: a submission request still in flight could create the job after an empty lookup, so an
        # intent is cleared only once it is >= 1 h old; its reservation stays counted (counted_tier) and its tag is
        # looked up again on every run (a job that appears is adopted as an orphan: counted, paused on, ledgered)
        age_h = (now() - dt.datetime.fromisoformat(rec["submitted_utc"])).total_seconds() / 3600
        if age_h < clear_min_age:
            sys.exit(f"refusing to clear {a.clear_intent}: intent is {age_h:.2f} h old < {clear_min_age} h")
        if list(service.jobs(job_tags=[rec["tag"]], limit=5)):
            sys.exit(f"refusing to clear {a.clear_intent}: a job with tag {rec['tag']} exists")
        man.setdefault("cleared_intents", []).append({**rec, "cleared_utc": now().isoformat()})
        del man["jobs"][a.clear_intent]
        atomic_write(man_path, man)
        print("cleared intent", a.clear_intent, rec["tag"], "(its reservation stays counted)")

    def finish(rec):
        """Retrieve a submitted job (waits), record usage, raw shots, manifest, ledger. Idempotent."""
        if rec.get("status") == "DONE" and (rec.get("usage_final") or rec.get("error")):
            # final, or failed/cancelled (its reservation stays counted, HW0 addendum)
            if not rec.get("usage_final"):
                # review finding 3: a failed job whose usage was pending: poll again on every run; its one ledger
                # row is written once the usage is final
                u_s, u_ru, metrics, final = wait_usage(service.job(rec["job_id"]), tries=3, pause=poll)
                if final:
                    rec.update({"usage_final": True, "usage_s": u_s, "usage_ru": u_ru, "metrics": metrics})
                    atomic_write(man_path, man)
                else:
                    print(f"{rec['label']}: failed job, usage still pending; ledger row pending (reservation counted)",
                          flush=True)
            if rec.get("usage_final") and not ledger_has_in(paths, rec["job_id"]):
                pool_ledger_row(rec, paths)
            return
        job = service.job(rec["job_id"])
        res, err = None, None
        try:
            res = job.result()
        except Exception as e:  # noqa: BLE001  cancelled / failed jobs are still accounted
            err = repr(e)
        if err is not None:
            # R4 finding 2: an exception is a job failure only if IBM reports a terminal failure state; otherwise
            # (network error, still running, DONE but fetch failed) the job stays SUBMITTED, which pauses submissions,
            # and is retried on the next run
            # R5 finding 2: only an exact terminal failure state from IBM (JobStatus literal ERROR / CANCELLED)
            # counts; a status call that itself fails leaves the job SUBMITTED
            try:
                st = str(job.status())
            except Exception as e:  # noqa: BLE001
                st = f"unavailable: {e!r}"
            if st.strip().upper() not in ("ERROR", "CANCELLED"):
                rec["last_fetch_error"] = err
                atomic_write(man_path, man)
                print(f"could not retrieve {rec['label']} (state {st}): {err}; it stays SUBMITTED; re-run later",
                      flush=True)
                return
        usage_s, usage_ru, metrics, final = wait_usage(job, pause=poll)
        # calibration key after the job: a job that crossed a recalibration is flagged for the split analysis
        # (ALL-RUNS-REPORTED (ii), prereg/M1.md §8)
        rec["window_key_after"] = snapshot(backend, paths)[1]
        if rec["window_key_after"] != rec["window_key"]:
            print(f"WARNING: {rec['label']} may have crossed a recalibration ({rec['window_key']} -> "
                  f"{rec['window_key_after']}); flagged for the split analysis", flush=True)
        if res is not None and "raw_file" not in rec:
            raw = paths.raw / f"{rec['job_id']}.npz"
            rec["raw_sha256"] = save_raw(res, rec["circuits"], raw)
            rec["raw_file"] = str(raw.relative_to(paths.qpu.parent))
            crash_point("raw", rec["label"])
        rec.update({"status": "DONE", "final_state": str(job.status()), "error": err, "usage_final": final,
                    "usage_s": usage_s if final else None, "usage_ru": usage_ru if final else None,
                    "metrics": metrics})
        atomic_write(man_path, man)
        crash_point("done", rec["label"])
        if final and not ledger_has_in(paths, rec["job_id"]):
            pool_ledger_row(rec, paths)
        print("done", rec["label"], rec["final_state"], "usage_s", usage_s, "final", final, "t-hat", rec["estimate_s"],
              flush=True)

    # 1a. review finding 4: a job carrying a cleared intent's tag (a delayed acceptance) is adopted as an orphan job
    #     of the tier: it is reconciled, counted, paused on and ledgered like any other, but is never a pool job
    for c in man.get("cleared_intents", []):
        if c.get("adopted_as"):
            continue
        found = list(service.jobs(job_tags=[c["tag"]], limit=5))
        if not found:
            continue
        if len(found) > 1:
            sys.exit(f"refusing: {len(found)} jobs carry tag {c['tag']}; resolve by hand")
        olab, k = f"orphan-{c['label']}", 1
        while olab in man["jobs"]:
            k += 1
            olab = f"orphan{k}-{c['label']}"
        man["jobs"][olab] = {**{x: v for x, v in c.items() if x != "cleared_utc"}, "label": olab,
                             "purpose": f"{c['purpose']} (job of a cleared intent; not a pool job)",
                             "job_id": found[0].job_id(), "status": "SUBMITTED", "recovered_by_tag": True,
                             "gap_anchor_utc": now().isoformat()}
        c["adopted_as"] = olab
        atomic_write(man_path, man)
        print(f"WARNING: a job with the cleared tag {c['tag']} appeared; adopted as {olab}; report to the owner",
              flush=True)

    # 1b. reconcile every recorded job of the tier (both windows and orphans): recover intents by tag, finish pending
    for lab in list(man["jobs"]):
        rec = man["jobs"][lab]
        if rec.get("status") == "SUBMITTING":
            found = list(service.jobs(job_tags=[rec["tag"]], limit=5))
            if not found:
                sys.exit(f"refusing to resubmit {lab}: intent recorded (tag {rec['tag']}) but no job found; check the "
                         f"IBM dashboard, then re-run with --clear-intent {lab} (allowed once the intent is >= "
                         f"{CLEAR_MIN_AGE_H} h old)")
            if len(found) > 1:
                sys.exit(f"refusing: {len(found)} jobs carry tag {rec['tag']}; resolve by hand")
            # review finding 1: the true submission time lies between the intent and now; the min-gap rule uses now
            rec.update({"job_id": found[0].job_id(), "status": "SUBMITTED", "recovered_by_tag": True,
                        "gap_anchor_utc": now().isoformat()})
            atomic_write(man_path, man)
        finish(rec)

    def counted_tier():
        # cleared intents keep their reservation counted unless their job was adopted (then the orphan counts)
        return (sum(counted(r) for r in man["jobs"].values() if r.get("job_id"))
                + sum(float(c["reservation_s"]) for c in man.get("cleared_intents", []) if not c.get("adopted_as")))

    # 2. submit at most --max-jobs new jobs of this window
    todo = [p for p in plan if p["window"] == a.window and p["label"] not in man["jobs"]]
    submitted = 0
    for p in todo:
        if submitted >= a.max_jobs:
            break
        lab = p["label"]
        recs = list(man["jobs"].values())  # every tier job, orphans included
        if any(r.get("status") != "DONE" or (not r.get("usage_final") and not r.get("error")) for r in recs):
            print("pausing: a submitted job's usage is not final yet; re-run later")
            break
        if recs:
            first = min(recs, key=lambda r: r["submitted_utc"])
            used_first = first["usage_s"] if first.get("usage_final") else first["reservation_s"]
            if used_first > EARLY_STOP * first["estimate_s"]:
                print(f"stopping the tier: first job {first['label']} used {used_first} s > {EARLY_STOP} x t-hat "
                      f"{first['estimate_s']} (estimate-file rule); report to the owner")
                break
        wrecs = sorted([r for r in recs if r["window"] == a.window], key=lambda r: r["submitted_utc"])
        if wrecs:
            # review finding 1: anchor = latest time the submission is known to have happened (acceptance returned, or
            # the recovery by tag); the gap counts from the latest anchor of the window
            last = max(dt.datetime.fromisoformat(r.get("gap_anchor_utc", r["submitted_utc"])) for r in wrecs)
            due = last + dt.timedelta(hours=a.min_gap_h)
            if now() < due:
                print(f"next job {lab} not before {due.isoformat()} (min gap {a.min_gap_h} h)")
                break
        used = counted_tier()
        if used + p["reservation_s"] > cap:
            print(f"admission refused for {lab}: counted {used:.1f} + R {p['reservation_s']} > cap {cap}")
            break
        rem = service.usage().get("usage_remaining_seconds")
        if rem is None or float(rem) < 1.1 * (cap - used):
            print(f"account check refused for {lab}: remaining {rem} < 1.1 x (cap - counted) = {1.1 * (cap - used):.0f}")
            break
        # review finding 2: the calibration is re-read (refresh=True) as the LAST network call before
        # the intent and the submission; only local work (intent write, sampler set-up) and the SDK's own submission
        # follow. A recalibration inside that residual interval cannot be excluded by a client; it is detected by
        # window_key_after (the job is flagged for the split analysis and the window stops).
        snap, wkey = snapshot(backend, paths)
        if wrecs and wrecs[0]["window_key"] != wkey:
            print(f"stopping window {a.window}: calibration window changed ({wrecs[0]['window_key']} -> {wkey}) after "
                  f"{len(wrecs)} job(s); report to the owner (no job of a window may cross a recalibration)")
            break
        if p["circuits"] != cids:
            sys.exit("internal: plan circuits differ from the loaded window circuits")
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        tag_ = f"shotstop-{tier}{'-mock' if mock else ''}-{lab}-{stamp}"
        # submitted_utc is set at the intent (seconds before submission) and refreshed on acceptance, so a job
        # recovered by tag after a crash keeps a submission time for the ordering and min-gap rules
        rec = {"status": "SUBMITTING", "tag": tag_, **p, "window_key": wkey,
               "submitted_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "calib_snapshot": str(snap.relative_to(paths.qpu.parent)), "transpiled_manifest_sha256": tman_sha,
               "canonical_hashes": [tman["circuits"][c]["canonical_hash"] for c in cids]}
        man["jobs"][lab] = rec
        atomic_write(man_path, man)
        crash_point("intent", lab)
        sampler = Sampler(mode=backend)
        sampler.options.default_shots = p["shots"]
        sampler.options.twirling.enable_gates = False
        sampler.options.twirling.enable_measure = False
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.environment.job_tags = [tag_]
        sampler.options.max_execution_time = int(p["reservation_s"])
        job = sampler.run(circs, shots=p["shots"])
        crash_point("accepted", lab)
        t_acc = now().isoformat()
        rec.update({"job_id": job.job_id(), "status": "SUBMITTED", "submitted_utc": t_acc, "gap_anchor_utc": t_acc})
        atomic_write(man_path, man)
        print("submitted", lab, rec["job_id"], flush=True)
        crash_point("submitted", lab)
        submitted += 1
        finish(rec)
    pend = [r["label"] for r in man["jobs"].values() if r.get("job_id") and not ledger_has_in(paths, r["job_id"])]
    if pend:
        print("ledger rows pending (usage not final yet; re-run later):", pend)
    print("tier usage counted:", round(counted_tier(), 2), "of cap", cap)


def ledger_has_in(paths, job_id):
    return paths.ledger.exists() and job_id in paths.ledger.read_text(encoding="utf-8")


def committed_clean(files):
    """True if every file is tracked by git and has no uncommitted change (index or working tree)."""
    import subprocess
    for f in files:
        rel = str(pathlib.Path(f).resolve().relative_to(ROOT)).replace("\\", "/")
        if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode != 0:
            return False
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT, capture_output=True).returncode != 0:
            return False
    return True


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pool":
        pool_main(sys.argv[2:])
    else:
        main()
