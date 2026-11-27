"""D0: query ibm_cleveland configuration, usage (both units) and 7 days of calibration snapshots. Free (no QPU time).

The saved account in ~/.qiskit is used; the token is never read or printed. Output: calib/*.json, derisk/results/D0_ibm.json.
"""
import datetime as dt
import hashlib
import json
import pathlib

from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAL = ROOT / "calib"
OUT = ROOT / "derisk" / "results"
now = dt.datetime.now(dt.timezone.utc)
stamp = now.strftime("%Y%m%dT%H%M%SZ")

service = QiskitRuntimeService()
names = [b.name for b in service.backends()]
backend = service.backend("ibm_cleveland")
cfg = backend.configuration()
cfg_d = cfg.to_dict()
# drop account-identifying fields if any appear
for k in list(cfg_d):
    if any(s in k.lower() for s in ("crn", "instance", "hub", "group", "project", "account", "user")):
        cfg_d.pop(k)
(CAL / f"ibm_cleveland_configuration_{stamp}.json").write_text(json.dumps(cfg_d, default=str, indent=1))

usage = service.usage()
usage_safe = {k: v for k, v in usage.items() if not any(s in k.lower() for s in ("crn", "instance", "id", "account", "user", "plan_id"))}
(CAL / f"service_usage_{stamp}.json").write_text(json.dumps(usage_safe, default=str, indent=1))

# calibration snapshots every 2 h over 7 days; keep unique last_update_date
snaps = {}
for h in range(0, 7 * 24 + 1, 2):
    t = now - dt.timedelta(hours=h)
    try:
        p = backend.properties(datetime=t)
    except Exception as e:  # logged, not fatal
        snaps.setdefault("_errors", []).append(f"{t.isoformat()}: {type(e).__name__}: {e}")
        continue
    if p is None:
        continue
    lu = p.last_update_date.isoformat()
    if lu not in snaps:
        d = p.to_dict()
        txt = json.dumps(d, default=str)
        fn = CAL / "props" / f"ibm_cleveland_props_{p.last_update_date.strftime('%Y%m%dT%H%M%SZ')}.json"
        fn.write_text(txt)
        snaps[lu] = {"queried_at": t.isoformat(), "file": str(fn.relative_to(ROOT)), "sha256": hashlib.sha256(txt.encode()).hexdigest()}

res = {
    "retrieved_utc": now.isoformat(),
    "backends_visible": names,
    "config": {k: cfg_d.get(k) for k in ("backend_name", "n_qubits", "max_shots", "max_experiments", "rep_delay_range",
                                          "default_rep_delay", "rep_times", "processor_type", "basis_gates", "dynamic_reprate_enabled",
                                          "supported_instructions")},
    "usage": usage_safe,
    "snapshots": snaps,
}
(OUT / "D0_ibm.json").write_text(json.dumps(res, default=str, indent=1))
print(json.dumps({k: res[k] for k in ("backends_visible", "config", "usage")}, default=str, indent=1)[:4000])
print("unique snapshots:", len([k for k in snaps if not k.startswith("_")]), "errors:", len(snaps.get("_errors", [])))
