"""Runs the approved HW2 plan (qpu/HW2_estimate.md, owner approval DESIGN_DECISIONS #42) in its order, one
`live/hw_live.py` invocation per run. Stops at the first run that does not finish (pause, refusal, early stop) and
prints why; a re-invocation continues where it stopped (finished runs are skipped).

    .venv/Scripts/python.exe -X utf8 live/run_hw2.py --estimate-sha <sha> --cap 500
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
ORDER = [("W09", "SS-A6", 1), ("W04", "SS-A6", 1), ("W12", "SS-A6", 1), ("W09", "SS-A6", 2), ("W04", "SS-A6", 2),
         ("W12", "SS-A6", 2), ("W09", "BINDEP-A6", 1)]


def status(run_id):
    f = ROOT / "qpu" / "HW2_manifest.json"
    return json.loads(f.read_text())["runs"].get(run_id, {}).get("status") if f.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-sha", required=True)
    ap.add_argument("--cap", type=float, required=True)
    a = ap.parse_args()
    for wid, pol, k in ORDER:
        rid = f"{wid}-{pol}-{k}"
        for attempt in range(13):  # usage-pending refreshes: up to ~2 h
            if status(rid) == "DONE":
                break
            p = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "live" / "hw_live.py"), "--wid", wid,
                                "--policy", pol, "--run", str(k), "--approved", "HW2", "--cap", str(a.cap),
                                "--estimate-sha", a.estimate_sha], cwd=ROOT,
                               creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            st = status(rid)
            print(f"[run_hw2] {rid}: exit {p.returncode}, status {st}", flush=True)
            if p.returncode != 0 or st is None or st.startswith("PAUSED"):
                print(f"[run_hw2] STOP at {rid}: report to the owner", flush=True)
                return 1
            if st == "DONE_USAGE_PENDING":
                time.sleep(600)
        if status(rid) != "DONE":
            print(f"[run_hw2] STOP at {rid}: usage still pending after refreshes", flush=True)
            return 1
    print("[run_hw2] all approved runs DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
