"""D0: analyse calibration-snapshot cadence and what changes between consecutive snapshots."""
import json, pathlib, datetime as dt, statistics as st
ROOT = pathlib.Path(__file__).resolve().parents[1]
files = sorted((ROOT / "calib" / "props").glob("ibm_cleveland_props_*.json"))
snaps = []
for f in files:
    d = json.loads(f.read_text())
    lu = dt.datetime.fromisoformat(str(d["last_update_date"]))
    q = {}
    for i, qb in enumerate(d["qubits"]):
        for p in qb:
            q[(i, p["name"])] = (p["value"], str(p.get("date")))
    g = {}
    for gate in d["gates"]:
        gate.setdefault("name", gate.get("gate"))
        for p in gate["parameters"]:
            g[(gate.get("gate", gate["name"]), tuple(gate["qubits"]), p["name"])] = (p["value"], str(p.get("date")))
    snaps.append((lu, q, g))
snaps.sort(key=lambda s: s[0])
gaps = [(b[0] - a[0]).total_seconds() / 3600 for a, b in zip(snaps, snaps[1:])]
print("n snapshots", len(snaps), "first", snaps[0][0], "last", snaps[-1][0])
print("gap hours: min %.2f median %.2f max %.2f" % (min(gaps), st.median(gaps), max(gaps)))
rows = []
for a, b in zip(snaps, snaps[1:]):
    def changed(x, y, key_filter):
        keys = [k for k in x if key_filter(k) and k in y]
        return sum(1 for k in keys if x[k][1] != y[k][1]), len(keys)
    ro = changed(a[1], b[1], lambda k: k[1] == "readout_error")
    t1 = changed(a[1], b[1], lambda k: k[1] == "T1")
    cz = changed(a[2], b[2], lambda k: k[0] == "cz" and k[2] == "gate_error")
    sx = changed(a[2], b[2], lambda k: k[0] == "sx" and k[2] == "gate_error")
    rows.append((b[0].isoformat(), ro, t1, cz, sx))
print("snapshot_time | readout_error dates changed | T1 dates changed | cz gate_error dates changed | sx gate_error dates changed")
for r in rows:
    print(r[0], "| ro %d/%d | T1 %d/%d | cz %d/%d | sx %d/%d" % (r[1][0], r[1][1], r[2][0], r[2][1], r[3][0], r[3][1], r[4][0], r[4][1]))
