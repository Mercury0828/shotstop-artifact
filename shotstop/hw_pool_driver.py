"""Thin scheduler for one HW1 pool window (owner approval DESIGN_DECISIONS #30): calls the reviewed runner
`hw.py pool` once per attempt (each call submits at most one job and enforces every rule itself: cap, early stop,
calibration window, min gap, pause, account check, resume) and waits between calls. It never submits anything itself.

Stops (exit 0) when every job of the window is DONE, and stops for the owner (exit 2) on any runner refusal / stop
message or non-zero exit. "not before <time>" -> sleep until then (+ 2 min); "pausing" / "could not retrieve" -> retry
in 10 min. Everything the runner prints is appended to qpu/HW1_run.log with a UTC timestamp.

Usage: python shotstop/hw_pool_driver.py --window 1 --cap 600 --estimate-sha <sha256> [--max-hours 20]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "qpu" / "HW1_run.log"
STOP_WORDS = ("stopping", "refusing", "admission refused", "account check refused", "WARNING", "Traceback")


def now():
    return dt.datetime.now(dt.timezone.utc)


def log(text):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"===== {now().isoformat()} =====\n{text}\n")


def window_done(window):
    man = ROOT / "qpu" / "HW1_manifest.json"
    if not man.exists():
        return False
    jobs = json.loads(man.read_text())["jobs"]
    pre, n = {1: ("P", 5), 2: ("L", 3)}[window]
    return all(jobs.get(f"{pre}{j}", {}).get("status") == "DONE" for j in range(1, n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, choices=[1, 2], required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--estimate-sha", required=True)
    ap.add_argument("--max-hours", type=float, default=20.0)
    a = ap.parse_args()
    t_end = now() + dt.timedelta(hours=a.max_hours)
    cmd = [sys.executable, str(ROOT / "shotstop" / "hw.py"), "pool", "--window", str(a.window), "--approved", "HW1",
           "--cap", str(a.cap), "--estimate-sha", a.estimate_sha]
    while now() < t_end:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        out = r.stdout + r.stderr
        log(f"exit {r.returncode}\n{out}")
        print(now().isoformat(), "runner exit", r.returncode, flush=True)
        if window_done(a.window):
            print("window complete", flush=True)
            return 0
        if r.returncode != 0 or any(w in out for w in STOP_WORDS):
            print("stopping for the owner: see qpu/HW1_run.log", flush=True)
            return 2
        m = re.search(r"not before (\S+)", out)
        if m:
            due = dt.datetime.fromisoformat(m.group(1)) + dt.timedelta(minutes=2)
            wait = max((due - now()).total_seconds(), 60.0)
        else:
            wait = 600.0  # pausing / could not retrieve / just finished a job: re-check soon
        print(now().isoformat(), f"waiting {wait / 60:.0f} min", flush=True)
        time.sleep(wait)
    print("max hours reached", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
