"""Transpile each hardware circuit ONCE and store it (prereg/M1.md §9; HW1 prerequisite 2).

For every circuit of the given workloads (default: the held-out W04 W06 W09 W12):
1. rebuild the logical circuit from the workload file's recorded construction parameters (same builders as D2a);
2. CHECK the rebuild against D2a: the ideal distribution composed with D2a's recorded depolarizing weight and the
   readout confusion of D2a's physical qubits (D2a's calibration snapshot) must reproduce the stored SIM file
   `derived/sim/<cid>.npy` (max abs difference <= 1e-12) — this verifies the logical circuit independently of the target;
3. transpile with the D2a settings (optimization_level 1, seed_transpiler 11) against the current ibm_cleveland target,
   or, with --pin-d2a-layout, with initial_layout fixed to D2a's physical qubits for the measured qubits;
4. store `derived/transpiled/<cid>.qpy`, check that the QPY round trip preserves `circuits.canonical_hash`, and write
   `derived/transpiled/MANIFEST.json` (canonical hash, QPY sha256, physical measured qubits, durations, ops, versions,
   whether layout / QPY bytes equal D2a's).
Read-only on IBM (backend target and properties); submits nothing. Refuses to overwrite an existing stored circuit.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import io
import json
import pathlib
import sys

import numpy as np
import yaml
from qiskit import ClassicalRegister, qpy, transpile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import circuits as C  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "derived" / "transpiled"
HELD_OUT = ["W04", "W06", "W09", "W12"]
OPT_LEVEL, SEED = 1, 11


def rebuild(cid: str, rec: dict) -> C.CircuitSpec:
    fam = rec["family"]
    if fam in ("tfim", "heis"):
        L = int(rec["n_logical"])
        return C.CircuitSpec(cid, fam, C.basis_change(C.ansatz_state(L, seed=int(rec["ansatz_seed"])), rec["basis"]),
                             list(range(L)))
    if fam == "qaoa":
        n = int(rec["n"])
        edges = [tuple(int(x) for x in e) for e in rec["edges"]]
        return C.CircuitSpec(cid, fam, C.qaoa_maxcut(n, edges, gamma=float(rec["gamma"]), beta=float(rec["beta"])),
                             list(range(n)))
    if fam == "qpe":
        t = int(rec["t"])
        return C.CircuitSpec(cid, fam, C.qpe_phase(t, float(rec["phase"])), list(range(t)))
    if fam == "ghzbv":
        n = int(rec["n"])
        if "_ghz" in cid:
            return C.CircuitSpec(cid, fam, C.ghz(n), list(range(n)))
        return C.CircuitSpec(cid, fam, C.bernstein_vazirani(n, int(rec["secret"])), list(range(n)))
    if fam == "hsim":
        n = int(rec["n"])
        return C.CircuitSpec(cid, fam, C.tfim_trotter(n, float(rec["h"]), float(rec["t"]), int(rec["steps"])),
                             list(range(n)))
    raise ValueError(f"unknown family {fam} for {cid}")


def check_against_sim(spec: C.CircuitSpec, rec: dict) -> float:
    props = json.loads((ROOT / "calib" / "props" / rec["calib_snapshot"]).read_text())
    p = C.ideal_probs(spec)
    w = float(rec["depol_weight"])
    p = (1 - w) * p + w / (2 ** len(spec.measured))
    p10, p01 = C.readout_from_props(props, rec["physical_measured"])
    p = C.apply_readout(p, p10, p01)
    sim = np.load(ROOT / rec["sim_file"])
    return float(np.max(np.abs(p - sim)))


def with_measure(spec: C.CircuitSpec):
    qc = spec.logical.copy()
    cr = ClassicalRegister(len(spec.measured), "meas")
    qc.add_register(cr)
    for i, q in enumerate(spec.measured):
        qc.measure(q, cr[i])
    return qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", nargs="*", default=HELD_OUT)
    ap.add_argument("--pin-d2a-layout", action="store_true")
    a = ap.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService
    import qiskit
    import qiskit_ibm_runtime

    backend = QiskitRuntimeService().backend("ibm_cleveland")
    props = backend.properties()
    snap = ROOT / "calib" / "props" / f"ibm_cleveland_props_{props.last_update_date.strftime('%Y%m%dT%H%M%SZ')}.json"
    if not snap.exists():
        snap.write_text(json.dumps(props.to_dict(), default=str))
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"circuits": {}}
    man.update({"settings": {"optimization_level": OPT_LEVEL, "seed_transpiler": SEED, "backend": "ibm_cleveland",
                             "pin_d2a_layout": a.pin_d2a_layout},
                "versions": {"qiskit": qiskit.__version__, "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
                             "python": sys.version.split()[0]}})
    for wid in a.workloads:
        doc = yaml.safe_load((ROOT / "workloads" / "m1" / f"{wid}.yaml").read_text())
        for cid, rec in doc["circuits"].items():
            if cid in man["circuits"]:
                print("kept (already stored)", cid)
                continue
            spec = rebuild(cid, rec)
            dev = check_against_sim(spec, rec)
            if not dev <= 1e-12:
                sys.exit(f"refusing: rebuilt {cid} does not reproduce its D2a SIM file (max |diff| {dev:.3e})")
            qc = with_measure(spec)
            kw = {}
            if a.pin_d2a_layout:
                if len(spec.measured) != spec.logical.num_qubits:
                    sys.exit(f"refusing: {cid} has unmeasured qubits; D2a recorded no physical qubit for them")
                kw["initial_layout"] = list(rec["physical_measured"])
            tq = transpile(qc, backend=backend, optimization_level=OPT_LEVEL, seed_transpiler=SEED, **kw)
            buf = io.BytesIO()
            qpy.dump(tq, buf)
            raw = buf.getvalue()
            f = OUT / f"{cid}.qpy"
            if f.exists():
                sys.exit(f"refusing to overwrite {f}")
            f.write_bytes(raw)
            with open(f, "rb") as fh:
                back = qpy.load(fh)[0]
            ch = C.canonical_hash(tq)
            if C.canonical_hash(back) != ch:
                sys.exit(f"refusing: QPY round trip changes the canonical hash of {cid}")
            layout = tq.layout.final_index_layout(filter_ancillas=True)
            phys = [layout[q] for q in spec.measured]
            man["circuits"][cid] = {
                "wid": wid, "file": f"derived/transpiled/{cid}.qpy", "canonical_hash": ch,
                "qpy_sha256": hashlib.sha256(raw).hexdigest(), "physical_measured": phys,
                "n_measured": len(spec.measured), "duration_s": float(tq.estimate_duration(backend.target, unit="s")),
                "ops": {k: int(v) for k, v in tq.count_ops().items()},
                "sim_rebuild_max_abs_diff": dev, "same_layout_as_d2a": phys == list(rec["physical_measured"]),
                "same_qpy_as_d2a": hashlib.sha256(raw).hexdigest() == rec["transpiled_sha256"],
                "d2a_duration_s": float(rec["duration_s"]), "target_calibration": snap.name,
                "stored_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
            print(cid, "layout==D2a", man["circuits"][cid]["same_layout_as_d2a"], "qpy==D2a",
                  man["circuits"][cid]["same_qpy_as_d2a"], "dur %.3g us" % (1e6 * man["circuits"][cid]["duration_s"]),
                  flush=True)
            tmp = man_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(man, indent=1))
            tmp.replace(man_path)
    print("stored", len(man["circuits"]), "circuits; manifest sha256",
          hashlib.sha256(man_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
