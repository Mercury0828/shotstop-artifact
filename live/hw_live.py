"""HW2 live adaptive runs (qpu/HW2_redesign_plan.md, option A, owner ruling #41).

    python live/hw_live.py --wid W09 --policy SS-A6 --run 1                    local plan only (nothing submitted)
    python live/hw_live.py --wid W09 --policy SS-A6 --run 1 --mock DIR         offline mock cloud (resume tests)
    python live/hw_live.py --wid W09 --policy SS-A6 --run 1 --approved HW2 --cap 500 --estimate-sha <sha>
    python live/hw_live.py --inputs-hash                                       print the live-inputs sha256

One invocation drives one live run of a frozen policy on one live workload at live targets:
- SS-A6      = SHOTSTOP-A6 (shared controller, A6 family M4, growth cap 4, no terminal stage), unbudgeted, with one
               co-located reference PUB per controller PUB (same stored circuit and shot count);
- BINDEP-A6  = B-INDEP-A6 (per-query loop, same family and cap), unbudgeted, without reference PUBs (option A).
The controller runs in-process. Each round's packed jobs (engine._jobs_for) are submitted to IBM; PUB order is
shuffled with a seeded RNG and recorded; the controller is fed only its own PUBs, restored to its requested order.
Resume: the controller is deterministic given the data, so a restart replays every recorded round from the saved raw
shots (requests must equal the records; raw files must match their sha256 and PUB metadata) and continues; a
submitted job is retrieved by id or tag, never resubmitted. A tier-wide lock file excludes concurrent invocations.
Admission per job: every job of the tier is reconciled first; no job of the tier may have non-final usage (failed
jobs included); a job whose final usage exceeds 1.15 x its t-hat stops the tier; counted tier usage + R(job) <= cap;
account remaining >= 1.1 x (cap - counted). Approval binds the estimate file to the transpiled-manifest sha256 and
to the live-inputs sha256 (package code, this driver, live workloads, pool distributions, live target factors);
each run records the inputs hash and refuses to resume under a different one. Outputs: qpu/HW2_manifest.json,
qpu/raw/<job_id>.npz, qpu/ledger.csv, qpu/HW2_runs/<run>.json. The API token stays in ~/.qiskit
(QiskitRuntimeService reads it); nothing here reads, prints or stores it.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shotstop import amend_a5 as A5  # noqa: E402
from shotstop import drift_eval as DE  # noqa: E402
from shotstop import engine as E  # noqa: E402
from shotstop import hw as H  # noqa: E402
from shotstop import m1_config as M  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import ueb as U  # noqa: E402

TIER = "HW2"
CAP_MAX = 500.0
LIVE = ("W04", "W09", "W12")
POLICIES = ("SS-A6", "BINDEP-A6")
K_REF = {"SS-A6": 1, "BINDEP-A6": 0}  # option A: references only for SHOTSTOP-A6 (CODE-HW2 R1 finding 4)
SMOOTH = 1e-3


class Paused(Exception):
    """The run stops here (admission refused, job failed or not retrievable yet); a re-run resumes it."""


# ---------------------------------------------------------------- inputs

def inputs_hash():
    """sha256 binding the code and inputs of the live runs (CODE-HW2 R1 finding 9)."""
    h = hashlib.sha256()
    files = sorted((ROOT / "shotstop").glob("*.py")) + [pathlib.Path(__file__)]
    files += [ROOT / "workloads" / "m1" / f"{w}.yaml" for w in LIVE]
    tman = json.loads((H.TRANSPILED / "MANIFEST.json").read_text())
    files += [H.TRANSPILED / "MANIFEST.json"]  # CODE-HW2 R2: the manifest's contents are part of the inputs
    files += sorted(ROOT / "derived" / "pool" / "w1" / f"{c}.npy" for c, r in tman["circuits"].items()
                    if r["wid"] in LIVE)
    for f in files:
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    h.update(json.dumps({"live": {w: M.LIVE[w] for w in LIVE}, "smooth": SMOOTH, "k_ref": K_REF}).encode())
    return h.hexdigest()


def live_source(w):
    """Live-target workload whose atoms cover every outcome: sim_file = 0.999 x the HW1 window-1 pool distribution +
    0.001 x uniform (only the atom table and the registered TOPK support depend on it; the pool ranking fixes the
    support). Truth values are not used live."""
    d = ROOT / "derived" / "live"
    d.mkdir(parents=True, exist_ok=True)

    def dist_of(cid, rec):
        f = d / f"{cid}.npy"
        p = np.load(ROOT / "derived" / "pool" / "w1" / f"{cid}.npy")
        q = (1 - SMOOTH) * p + SMOOTH / len(p)
        if not f.exists() or not np.array_equal(np.load(f), q):
            np.save(f, q)
        return str(f.relative_to(ROOT)).replace("\\", "/")

    return E.load(w, cand_dir=S.write_source("LIVE", w, dist_of, targets="live"))


def ctrl_counts(order, z, atoms):
    """Controller PUBs of a finished job: {cid: [count vectors]} in the controller's requested order (the recorded
    original index of each controller PUB), never a reference PUB (CODE-HW2 R1 finding 5)."""
    got = []
    for i, (role, c, orig) in enumerate(order):
        if role == "ctrl":
            a = atoms[c].atom_of[z[f"pub{i}"]]
            assert (a >= 0).all(), "live outcome outside the atom table"
            got.append((int(orig), c, np.bincount(a, minlength=len(atoms[c].probs)).astype(float)))
    out = {}
    for _, c, cnt in sorted(got, key=lambda x: x[0]):
        out.setdefault(c, []).append(cnt)
    return out


# ---------------------------------------------------------------- the live sampler

class Live:
    def __init__(self, a, L, run_id, cids_all, circs_all, tman, tman_sha, k_ref):
        self.a, self.L, self.run_id, self.k_ref = a, L, run_id, k_ref
        self.real, self.mock = a.approved is not None, a.mock is not None
        self.paths = H.Paths(ROOT if not self.mock else pathlib.Path(a.mock))
        self.man_path = self.paths.qpu / f"{TIER}_manifest.json"
        self.man = json.loads(self.man_path.read_text()) if self.man_path.exists() else {"jobs": {}, "runs": {}}
        self.circ = dict(zip(cids_all, circs_all))
        self.tman, self.tman_sha = tman, tman_sha
        self.cap = a.cap if self.real else (a.cap or CAP_MAX)
        self.round = -1
        self.queue = {}
        self.batches = {}
        self.key = ""
        if self.real:
            from qiskit_ibm_runtime import QiskitRuntimeService, Sampler
            self.service, self.Sampler = QiskitRuntimeService(), Sampler
        else:
            from shotstop.hw_mock import MockCloud, MockSampler
            self.service, self.Sampler = MockCloud(pathlib.Path(a.mock) / "cloud", tman), MockSampler
        self.backend = self.service.backend("ibm_cleveland")
        self.poll = 0 if self.mock else 10

    def save(self):
        H.atomic_write(self.man_path, self.man)

    @staticmethod
    def now():
        return dt.datetime.now(dt.timezone.utc)

    def raw_path(self, rec):
        return (self.paths.qpu.parent if self.mock else ROOT) / rec["raw_file"]

    # ---------------- accounting
    def counted_tier(self):
        return sum(H.counted(r) for r in self.man["jobs"].values() if r.get("job_id") or r.get("status") == "SUBMITTING")

    def reconcile_tier(self):
        """Retrieve / finish every recorded job of the tier before any new submission (CODE-HW2 R1 finding 2)."""
        for rec in list(self.man["jobs"].values()):
            if rec.get("status") == "SUBMITTING":
                self.recover(rec)
            if rec.get("job_id"):
                self.finish(rec, block=False)

    def admit(self, res_s):
        recs = list(self.man["jobs"].values())
        pend = [r["label"] for r in recs if r.get("status") != "DONE" or not r.get("usage_final")]
        if pend:  # failed jobs included: their usage must be final too
            return f"jobs of the tier with non-final usage: {pend}"
        for r in recs:
            if r["usage_s"] > H.EARLY_STOP * r["estimate_s"]:  # finding 3: the stated rule, no allowance
                return f"job {r['label']} used {r['usage_s']} s > {H.EARLY_STOP} x t-hat {r['estimate_s']:.2f} (tier stops)"
        used = self.counted_tier()
        if used + res_s > self.cap:
            return f"counted {used:.1f} + R {res_s} > cap {self.cap}"
        rem = self.service.usage().get("usage_remaining_seconds")
        if rem is None or float(rem) < 1.1 * (self.cap - used):
            return f"account remaining {rem} < 1.1 x (cap - counted)"
        return None

    def recover(self, rec):
        found = list(self.service.jobs(job_tags=[rec["tag"]], limit=5))
        if not found:
            raise Paused(f"intent {rec['label']} recorded (tag {rec['tag']}) but no job found; check the IBM dashboard; "
                         f"an intent may be cleared by hand in the manifest only after >= 1 h (never resubmitted here)")
        if len(found) > 1:
            raise Paused(f"{len(found)} jobs carry tag {rec['tag']}; resolve by hand")
        rec.update({"job_id": found[0].job_id(), "status": "SUBMITTED", "recovered_by_tag": True})
        self.save()

    # ---------------- one job: submit (or recover), wait, record
    def run_job(self, lab, m, pubs):
        rng = np.random.default_rng(int(hashlib.sha256(lab.encode()).hexdigest()[:12], 16))
        roles = [("ctrl", c, i) for i, c in enumerate(pubs)] + [("ref", c, i) for i, c in enumerate(pubs)] * self.k_ref
        order = [list(roles[i]) for i in rng.permutation(len(roles))]
        spec = {"m": int(m), "pubs": list(pubs), "order": order}
        rec = self.man["jobs"].get(lab)
        if rec is not None:
            if {k: rec[k] for k in ("m", "pubs", "order")} != spec:
                raise SystemExit(f"refusing: the controller now requests {spec['m']} x {spec['pubs']} for {lab}, which "
                                 f"differs from the recorded job (non-deterministic replay)")
            hashes = [self.tman["circuits"][r[1]]["canonical_hash"] for r in order]
            if rec.get("transpiled_manifest_sha256") != self.tman_sha or rec.get("canonical_hashes") != hashes:
                raise SystemExit(f"refusing: {lab} was recorded under a different transpiled manifest / circuits")
            if rec.get("status") == "SUBMITTING":
                self.recover(rec)
        else:
            s_c = {c: E.REP_DELAY + float(self.tman["circuits"][c]["duration_s"]) for c in pubs}
            t_hat = E.job_time(m, [r[1] for r in order], s_c, E.SCENARIOS["dev"])
            res_s = int(math.ceil(H.RES_FACTOR * t_hat)) + 2
            why = self.admit(res_s)
            if why:
                raise Paused(f"admission refused for {lab}: {why}")
            snap, wkey = H.snapshot(self.backend, self.paths)
            tag = f"shotstop-{TIER}{'-mock' if self.mock else ''}-{lab}-{self.now().strftime('%Y%m%dT%H%M%S')}"
            rec = {"label": lab, "status": "SUBMITTING", "tag": tag, **spec, "run": self.run_id, "round": self.round,
                   "estimate_s": t_hat, "reservation_s": res_s, "window_key": wkey,
                   "submitted_utc": self.now().isoformat(),
                   "calib_snapshot": str(snap.relative_to(self.paths.qpu.parent)).replace("\\", "/"),
                   "transpiled_manifest_sha256": self.tman_sha,
                   "canonical_hashes": [self.tman["circuits"][r[1]]["canonical_hash"] for r in order]}
            self.man["jobs"][lab] = rec
            self.save()
            H.crash_point("intent", lab)
            sampler = self.Sampler(mode=self.backend)
            sampler.options.default_shots = m
            sampler.options.twirling.enable_gates = False
            sampler.options.twirling.enable_measure = False
            sampler.options.dynamical_decoupling.enable = False
            sampler.options.environment.job_tags = [tag]
            sampler.options.max_execution_time = res_s
            job = sampler.run([self.circ[r[1]] for r in order], shots=m)
            H.crash_point("accepted", lab)
            rec.update({"job_id": job.job_id(), "status": "SUBMITTED", "submitted_utc": self.now().isoformat()})
            self.save()
            print("submitted", lab, rec["job_id"], f"{len(order)} PUBs x {m}", flush=True)
        self.finish(rec, block=True)
        if rec.get("error") or "raw_file" not in rec:
            raise Paused(f"job {lab} failed or has no data ({rec.get('error')}); report to the owner")
        raw = self.raw_path(rec)
        if hashlib.sha256(raw.read_bytes()).hexdigest() != rec["raw_sha256"]:  # finding 6
            raise SystemExit(f"refusing: {raw} differs from its recorded sha256")
        z = np.load(raw)
        if [str(c) for c in z["cids"]] != [r[1] for r in rec["order"]]:
            raise SystemExit(f"refusing: PUB metadata of {raw} differs from the recorded order")
        return ctrl_counts(rec["order"], z, self.L.atoms)

    def finish(self, rec, block):
        if rec.get("status") == "DONE":
            if not rec.get("usage_final"):
                u_s, u_ru, metrics, final = H.wait_usage(self.service.job(rec["job_id"]), tries=3, pause=self.poll)
                if final:
                    rec.update({"usage_final": True, "usage_s": u_s, "usage_ru": u_ru, "metrics": metrics})
                    self.save()
            if rec.get("usage_final") and not H.ledger_has_in(self.paths, rec["job_id"]):
                self.ledger(rec)
            return
        job = self.service.job(rec["job_id"])
        if not block:
            try:
                st = str(job.status()).strip().upper()
            except Exception:  # noqa: BLE001
                return
            if st not in ("DONE", "ERROR", "CANCELLED"):
                return
        res, err = None, None
        try:
            res = job.result()  # blocks while the job waits in IBM's queue
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        if err is not None:
            try:
                st = str(job.status())
            except Exception as e:  # noqa: BLE001
                st = f"unavailable: {e!r}"
            if st.strip().upper() not in ("ERROR", "CANCELLED"):
                rec["last_fetch_error"] = err
                self.save()
                raise Paused(f"could not retrieve {rec['label']} (state {st}); re-run later")
        u_s, u_ru, metrics, final = H.wait_usage(job, pause=self.poll)
        rec["window_key_after"] = H.snapshot(self.backend, self.paths)[1]
        if res is not None and "raw_file" not in rec:
            raw = self.paths.raw / f"{rec['job_id']}.npz"
            rec["raw_sha256"] = H.save_raw(res, [r[1] for r in rec["order"]], raw)
            rec["raw_file"] = str(raw.relative_to(self.paths.qpu.parent)).replace("\\", "/")
            H.crash_point("raw", rec["label"])
        rec.update({"status": "DONE", "final_state": str(job.status()), "error": err, "usage_final": final,
                    "usage_s": u_s if final else None, "usage_ru": u_ru if final else None, "metrics": metrics})
        self.save()
        H.crash_point("done", rec["label"])
        if final and not H.ledger_has_in(self.paths, rec["job_id"]):
            self.ledger(rec)
        print("done", rec["label"], rec["final_state"], "usage_s", u_s, "t-hat %.1f" % rec["estimate_s"], flush=True)

    def ledger(self, rec):
        ts = (rec.get("metrics") or {}).get("timestamps", {})
        n_ref = sum(1 for r in rec["order"] if r[0] == "ref")
        with open(self.paths.ledger, "a", encoding="utf-8") as f:
            f.write(",".join(str(x) for x in [
                dt.date.today().isoformat(), rec["job_id"], TIER, "job", "ibm_cleveland",
                f"live {rec['run']} round {rec['round']} ({len(rec['order'])} PUBs incl. {n_ref} reference)",
                len(rec["order"]), rec["m"], rec["usage_s"], rec["usage_ru"], ts.get("created", ""),
                ts.get("running", ""), ts.get("finished", ""), rec["calib_snapshot"], rec.get("raw_file", ""),
                rec.get("raw_sha256", ""), f"{rec['label']} {rec['final_state']} window_key={rec['window_key']}"]) + "\n")

    # ---------------- engine hooks
    @contextlib.contextmanager
    def hooked(self):
        jf, sb = E._jobs_for, E.sample_batch

        def jobs_for(req, L_, scen, pack_mode):
            jobs = jf(req, L_, scen, pack_mode)
            self.round += 1
            self.queue = {}
            for j, (m, pubs) in enumerate(jobs):
                lab = f"{self.run_id}-r{self.round}-j{j}"
                for c, lst in self.run_job(lab, m, pubs).items():
                    self.queue.setdefault(c, []).extend((x, lab) for x in lst)
            return jobs

        def sample(rng, L_, cid, nb):
            cnt, lab = self.queue[cid].pop(0)
            assert int(cnt.sum()) == nb, (cid, cnt.sum(), nb)
            self.batches.setdefault(self.key + cid, []).append((int(nb), lab))
            return cnt

        E._jobs_for, E.sample_batch = jobs_for, sample
        try:
            yield self
        finally:
            E._jobs_for, E.sample_batch = jf, sb


@contextlib.contextmanager
def tier_lock(qpu_dir):
    """Exclusive tier-wide lock (CODE-HW2 R1 finding 1): O_CREAT | O_EXCL; a stale lock is removed by hand only."""
    f = qpu_dir / f"{TIER}.lock"
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"refusing: {f} exists (another invocation runs, or a crashed one left it: check that no "
                         f"hw_live process runs, then delete the file by hand)")
    os.write(fd, f"pid {os.getpid()} {dt.datetime.now(dt.timezone.utc).isoformat()}\n".encode())
    os.close(fd)
    try:
        yield
    finally:
        f.unlink(missing_ok=True)


def run_policy(live, L, policy):
    if policy == "SS-A6":
        return U.run_versioned(L, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=4.0))
    kw = {**M.INDEP, "rule": "log", "term": None, "cap_mult": 4.0}
    reps, recs, tot = {}, {}, {"time": 0.0, "rounds": 0, "shots": 0}
    for q in L.W.queries:  # run_indep_a5's unbudgeted loop, one query at a time, with the stream key per query
        live.key = q.qid + "/"
        r_, v_ = U.run_versioned(L, lambda: A5.run_a5(L, None, **{**kw, "shared": False, "qsubset": [q]}))
        for k in tot:
            tot[k] += r_[k]
        reps.update(r_["reports"])
        recs.update(v_)
    live.key = ""
    return {**tot, "reports": reps}, recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wid", choices=LIVE)
    ap.add_argument("--policy", choices=POLICIES)
    ap.add_argument("--run", type=int)
    ap.add_argument("--mock", default=None)
    ap.add_argument("--approved", default=None)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--estimate-sha", default=None)
    ap.add_argument("--inputs-hash", action="store_true")
    a = ap.parse_args(argv)
    if a.inputs_hash:
        print(inputs_hash())
        return
    if not (a.wid and a.policy and a.run):
        ap.error("--wid, --policy and --run are required")
    U.MODE, U.LO_MULT = "mix", 4.0
    run_id = f"{a.wid}-{a.policy}-{a.run}"
    real, mock = a.approved is not None, a.mock is not None
    if real and mock:
        sys.exit("refusing: --approved and --mock are exclusive")
    cids, circs, tman, tman_sha = H.load_stored(2)  # window 2 = the live circuits W04 W09 W12
    ih = inputs_hash()
    if real:
        if a.approved != TIER or a.cap is None or not math.isfinite(a.cap) or not (0 < a.cap <= CAP_MAX):
            sys.exit(f"refusing: real submission needs --approved {TIER} --cap <= {CAP_MAX} (owner approval)")
        est_file, sha_file = H.QPU / "HW2_estimate.md", H.QPU / "HW2_estimate.sha256"
        if not sha_file.exists():
            sys.exit("refusing: qpu/HW2_estimate.sha256 missing (the estimate is not final)")
        est = hashlib.sha256(est_file.read_bytes()).hexdigest()
        if not (est == a.estimate_sha == sha_file.read_text().split()[0]):
            sys.exit(f"refusing: estimate sha256 {est} does not match the approved one")
        text = est_file.read_text(encoding="utf-8")
        if f"transpiled manifest sha256: {tman_sha}" not in text or f"live inputs sha256: {ih}" not in text:
            sys.exit("refusing: the approved estimate does not name this transpiled manifest and these live inputs")
        if not H.committed_clean([est_file, sha_file, H.TRANSPILED / "MANIFEST.json", pathlib.Path(__file__)]):
            sys.exit("refusing: the estimate, its .sha256, the manifest or this driver is not committed or is modified")
    L = live_source(a.wid)
    if not real and not mock:
        print(run_id, "local plan only: live workload", a.wid, "queries", len(L.W.queries), "circuits",
              sorted(L.atoms), "live inputs sha256", ih, "nothing submitted")
        return
    qpu_dir = H.Paths(ROOT if not mock else pathlib.Path(a.mock)).qpu
    with tier_lock(qpu_dir):
        live = Live(a, L, run_id, cids, circs, tman, tman_sha, K_REF[a.policy])
        runrec = live.man["runs"].setdefault(run_id, {"started_utc": live.now().isoformat(), "status": "RUNNING",
                                                     "inputs_sha256": ih, "transpiled_manifest_sha256": tman_sha})
        if runrec["inputs_sha256"] != ih or runrec.get("transpiled_manifest_sha256") != tman_sha:
            sys.exit(f"refusing to resume {run_id}: live inputs or the transpiled manifest changed since it started")
        live.save()
        try:
            live.reconcile_tier()
            with U.family(), live.hooked():
                res, recs = run_policy(live, L, a.policy)
        except Paused as e:
            runrec["status"] = f"PAUSED: {e}"
            live.save()
            print("paused:", e, flush=True)
            return
        jobs = [r for r in live.man["jobs"].values() if r.get("run") == run_id]
        pending = [r["label"] for r in jobs if not r.get("usage_final")]
        out = {"run": run_id, "label": "HW2 live run (ibm_cleveland)" if real else "HW2 MOCK run (offline)",
               "policy": a.policy, "wid": a.wid, "targets": "live", "k_ref": live.k_ref, "inputs_sha256": ih,
               "rounds": res["rounds"], "shots_controller": res["shots"],
               # finding 7: like-for-like usage figures
               "modelled_usage_controller_s": res["time"],
               "modelled_usage_submitted_s": float(sum(r["estimate_s"] for r in jobs)),
               "measured_usage_s": float(sum(r["usage_s"] for r in jobs if r.get("usage_final"))),
               "usage_pending_jobs": pending,
               "jobs": [{k: r.get(k) for k in ("label", "job_id", "round", "m", "pubs", "order", "estimate_s",
                                              "usage_s", "usage_final", "window_key", "window_key_after", "raw_file",
                                              "raw_sha256")} | {"timestamps": (r.get("metrics") or {}).get("timestamps",
                                                                                                         {})}
                        for r in jobs],
               "batches": live.batches, "versions": DE.compact(recs),
               "certified": int(sum(v["certified"] for v in recs.values())), "n_queries": len(L.W.queries)}
        od = live.paths.qpu / f"{TIER}_runs"
        od.mkdir(parents=True, exist_ok=True)
        (od / f"{run_id}.json").write_text(json.dumps(out, indent=1, default=str))
        # finding 8: completion with pending usage is not "DONE"; a re-run replays and refreshes the totals
        runrec.update({"status": "DONE" if not pending else "DONE_USAGE_PENDING",
                       "finished_utc": live.now().isoformat()})
        live.save()
        print(run_id, runrec["status"], "certified", out["certified"], "/", out["n_queries"],
              "modelled controller %.1f s, submitted %.1f s, measured %.1f s" % (
                  out["modelled_usage_controller_s"], out["modelled_usage_submitted_s"], out["measured_usage_s"]),
              "rounds", out["rounds"], flush=True)


if __name__ == "__main__":
    main()
