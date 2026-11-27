"""Kill -> restart -> resume test of `hw.py pool` against the offline mock cloud (guide §P6.4; HW1 prerequisite 3).

Runs the runner as a subprocess (one at a time, single thread) in fresh temporary directories; nothing talks to IBM
and nothing is written outside the temporary directories.
Usage: python tests/test_hw_pool_resume.py [substring ...]   (only scenarios whose name contains a substring)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable
ENV0 = {**os.environ, "RAYON_NUM_THREADS": "1", "QISKIT_PARALLEL": "FALSE", "OMP_NUM_THREADS": "1",
        "PYTHONWARNINGS": "ignore"}
P = [f"P{i}" for i in range(1, 6)]
W1 = ["--window", "1"]


def run(d, *args, crash=None, factor=None, extra=None):
    env = dict(ENV0)
    for k in [k for k in env if k.startswith("SHOTSTOP_")]:
        env.pop(k)
    env.update(extra or {})
    if crash:
        env["SHOTSTOP_CRASH_AT"] = crash
    if factor:
        env["SHOTSTOP_MOCK_USAGE_FACTOR"] = str(factor)
    r = subprocess.run([PY, str(ROOT / "shotstop" / "hw.py"), "pool", "--mock", str(d), *args],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def state(d):
    man = json.loads((d / "qpu" / "HW1_manifest.json").read_text())
    cloud = [json.loads(f.read_text()) for f in sorted((d / "cloud").glob("*.json"))]
    led = (d / "qpu" / "ledger.csv").read_text().splitlines() if (d / "qpu" / "ledger.csv").exists() else []
    return man, cloud, led


def check_complete(d, labels, n_cloud=None):
    man, cloud, led = state(d)
    tags = [t for c in cloud for t in c["tags"]]
    for lab in labels:
        rec = man["jobs"][lab]
        assert rec["status"] == "DONE" and rec["usage_final"], (lab, rec["status"])
        assert sum(1 for t in tags if t == rec["tag"]) == 1, f"{lab} submitted more than once"
        assert sum(1 for row in led if rec["job_id"] in row) == 1, f"{lab} ledger rows != 1"
        raw = d / rec["raw_file"]
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == rec["raw_sha256"]
        z, zc = np.load(raw), np.load(d / "cloud" / f"{rec['job_id']}.npz")
        assert list(z["cids"]) == rec["circuits"]
        for i in range(rec["n_pubs"]):
            assert np.array_equal(z[f"pub{i}"], zc[f"pub{i}"]), "raw shots differ from what the cloud returned"
    n = len(labels) if n_cloud is None else n_cloud
    assert len(cloud) == n, f"cloud has {len(cloud)} jobs, expected {n}"
    return man


def recal_props():
    src = sorted((ROOT / "calib" / "props").glob("ibm_cleveland_props_*.json"))[-1]
    props = json.loads(src.read_text())
    for g in props["gates"]:
        if g.get("gate", g.get("name")) == "cz":
            for p in g["parameters"]:
                p["date"] = "2099-01-01 10:00:00-06:00"
    props["last_update_date"] = "2099-01-01 10:00:00-06:00"
    return props


# ------------------------------------------------------------------ scenarios (each gets a fresh directory d)

def s_normal(d):
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0")
    assert rc == 0, out
    man = check_complete(d, P)
    assert sum(man["jobs"][p]["usage_s"] for p in P) == 5 * man["jobs"]["P1"]["estimate_s"]
    rc, out = run(d, "--window", "2", "--max-jobs", "5", "--min-gap-h", "0")
    assert rc == 0 and "admission refused" not in out, out
    check_complete(d, P + ["L1", "L2", "L3"])


def s_crash(point):
    def f(d):
        rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0", crash=f"{point}:P2")
        assert rc == 9, (point, out)
        rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0")
        if point == "intent":
            assert rc != 0 and "refusing to resubmit P2" in out, out
            rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0", "--clear-intent", "P2", "--clear-min-age-h", "0")
        assert rc == 0, (point, out)
        man = check_complete(d, P)
        if point == "accepted":
            assert man["jobs"]["P2"].get("recovered_by_tag"), "accepted job not recovered by tag"
    return f


def s_early_stop(d):
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0", factor=1.2)
    assert rc == 0 and "stopping the tier" in out and len(state(d)[1]) == 1, out


def s_recal(d):
    rc, out = run(d, *W1, "--max-jobs", "1", "--min-gap-h", "0")
    assert rc == 0, out
    (d / "props.json").write_text(json.dumps(recal_props()))
    rc, out = run(d, *W1, "--max-jobs", "4", "--min-gap-h", "0")
    assert rc == 0 and "calibration window changed" in out and len(state(d)[1]) == 1, out


def s_recal_reconcile(d):  # R4 finding 1
    rc, out = run(d, *W1, "--max-jobs", "1", "--min-gap-h", "0")
    assert rc == 0, out
    (d / "props_next.json").write_text(json.dumps(recal_props()))
    rc, out = run(d, *W1, "--max-jobs", "4", "--min-gap-h", "0", extra={"SHOTSTOP_MOCK_PROPS_AFTER": "1"})
    assert rc == 0 and "calibration window changed" in out and len(state(d)[1]) == 1, out


def s_recal_usage_call(d):  # review finding 2: recalibration while the account-usage call is outstanding
    rc, out = run(d, *W1, "--max-jobs", "1", "--min-gap-h", "0")
    assert rc == 0, out
    (d / "props_next.json").write_text(json.dumps(recal_props()))
    rc, out = run(d, *W1, "--max-jobs", "4", "--min-gap-h", "0", extra={"SHOTSTOP_MOCK_RECAL_ON_USAGE": "1"})
    assert rc == 0 and "calibration window changed" in out and len(state(d)[1]) == 1, out


def s_fetch_error(mode):  # R4 finding 2 (result fetch fails) and R5 finding 2 (status call fails too)
    def f(d):
        rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0", extra={"SHOTSTOP_MOCK_FETCH_ERROR": mode})
        man, cloud, _ = state(d)
        assert rc == 0 and len(cloud) == 1 and man["jobs"]["P1"]["status"] == "SUBMITTED" and "pausing" in out, out
        rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0")
        assert rc == 0, out
        check_complete(d, P)
    return f


def s_failed_pending_usage(d):  # review finding 3: a failed job whose usage is final only later gets one ledger row
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0",
                  extra={"SHOTSTOP_MOCK_JOB_FAILS": "1", "SHOTSTOP_MOCK_USAGE_PENDING": "1"})
    man, cloud, led = state(d)
    p1 = man["jobs"]["P1"]
    assert rc == 0 and len(cloud) == 1 and p1["status"] == "DONE" and p1["error"] and not p1["usage_final"], out
    assert not any(p1["job_id"] in row for row in led) and "stopping the tier" in out, out  # reservation 89 > 1.15 t-hat
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0")  # usage now final
    assert rc == 0, out
    man, cloud, led = state(d)
    p1 = man["jobs"]["P1"]
    assert p1["usage_final"] and sum(1 for row in led if p1["job_id"] in row) == 1, out
    check_complete(d, P[1:], n_cloud=5)
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0")  # idempotent: still exactly one row
    assert sum(1 for row in state(d)[2] if p1["job_id"] in row) == 1


def s_gap_after_recovery(d):  # review finding 1: the intent time must not anchor the min gap after a recovery
    rc, out = run(d, *W1, "--max-jobs", "1", "--min-gap-h", "3", crash="accepted:P1")
    assert rc == 9, out
    mp = d / "qpu" / "HW1_manifest.json"
    man = json.loads(mp.read_text())  # the intent was written 3 h 1 min before the (crashed) acceptance
    man["jobs"]["P1"]["submitted_utc"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=3, minutes=1)).isoformat()
    mp.write_text(json.dumps(man))
    rc, out = run(d, *W1, "--max-jobs", "2", "--min-gap-h", "3")
    man, cloud, _ = state(d)
    assert rc == 0 and man["jobs"]["P1"].get("recovered_by_tag") and "not before" in out and len(cloud) == 1, out


def s_clear_intent(d):  # review finding 4: min age, cleared reservation stays counted, late job adopted as orphan
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0", crash="intent:P2")
    assert rc == 9, out
    rc, out = run(d, *W1, "--max-jobs", "0", "--clear-intent", "P2")
    assert rc != 0 and "h old <" in out, out
    rc, out = run(d, *W1, "--max-jobs", "0", "--clear-intent", "P2", "--clear-min-age-h", "0")
    assert rc == 0 and "cleared intent P2" in out, out
    rc, out = run(d, *W1, "--max-jobs", "1", "--min-gap-h", "0", "--cap", "200")  # 74 + 89 (cleared) + 89 > 200
    assert rc == 0 and "admission refused for P2" in out and len(state(d)[1]) == 1, out
    man = json.loads((d / "qpu" / "HW1_manifest.json").read_text())
    tag = man["cleared_intents"][0]["tag"]
    cl = d / "cloud"  # the in-flight submission commits late: a job with the cleared tag appears
    src = json.loads((cl / f"{man['jobs']['P1']['job_id']}.json").read_text())
    jid = f"mock{len(list(cl.glob('*.json'))):04d}"
    (cl / f"{jid}.json").write_text(json.dumps({**src, "tags": [tag]}))
    shutil.copy(cl / f"{man['jobs']['P1']['job_id']}.npz", cl / f"{jid}.npz")
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0")
    assert rc == 0 and "adopted as orphan-P2" in out, out
    man = check_complete(d, P + ["orphan-P2"])
    assert man["jobs"]["orphan-P2"]["tag"] == tag != man["jobs"]["P2"]["tag"]


def s_min_gap(d):
    run(d, *W1, "--max-jobs", "1", "--min-gap-h", "3")
    rc, out = run(d, *W1, "--max-jobs", "1", "--min-gap-h", "3")
    assert rc == 0 and "not before" in out and len(state(d)[1]) == 1, out


def s_cap(d):
    rc, out = run(d, *W1, "--max-jobs", "5", "--min-gap-h", "0", "--cap", "100")
    assert rc == 0 and "admission refused for P2" in out and len(state(d)[1]) == 1, out


def s_real_refuses(d):
    r = subprocess.run([PY, str(ROOT / "shotstop" / "hw.py"), "pool", *W1, "--approved", "HW1", "--cap", "600",
                        "--estimate-sha", "0" * 64], capture_output=True, text=True, env=ENV0, cwd=ROOT)
    assert r.returncode != 0 and "refusing" in r.stdout + r.stderr


SCENARIOS = {
    "normal (8 jobs, both windows)": s_normal,
    **{f"kill at {pt}:P2 -> restart": s_crash(pt) for pt in ["intent", "accepted", "submitted", "raw", "done"]},
    "early stop (usage 1.2 x t-hat)": s_early_stop,
    "recalibration inside a window stops it": s_recal,
    "recalibration while reconciling stops the window": s_recal_reconcile,
    "recalibration during the account-usage call stops the window (review )": s_recal_usage_call,
    **{f"transient fetch error (mode {m}) pauses, then resumes without loss": s_fetch_error(m) for m in ("1", "2")},
    "failed job with pending usage gets its one ledger row later (review )": s_failed_pending_usage,
    "min gap after a recovery by tag counts from the recovery (review )": s_gap_after_recovery,
    "clear-intent: min age, reservation kept, late job adopted (review )": s_clear_intent,
    "min gap 3 h enforced": s_min_gap,
    "admission control (cap 100)": s_cap,
    "real mode refuses without a final estimate": s_real_refuses,
}


def main():
    sel = sys.argv[1:]
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for i, (name, f) in enumerate(SCENARIOS.items()):
            if sel and not any(s in name for s in sel):
                continue
            try:
                f(pathlib.Path(td) / f"s{i:02d}")
                res[name] = "PASS"
            except AssertionError as e:
                res[name] = f"FAIL {str(e)[:300]!r}"
    for k, v in res.items():
        print(f"{v}  {k}")
    sys.exit(0 if all(v == "PASS" for v in res.values()) else 1)


if __name__ == "__main__":
    main()
