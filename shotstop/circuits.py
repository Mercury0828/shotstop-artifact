"""Circuit construction, fixed-layout transpilation and SIM distributions (Phase-0 D2a).

SIM construction used in Phase 0 (deviation from derisk/PREREG.md registered in derisk/results/D2a.md before any
performance number): for every circuit, the ideal statevector distribution of the logical circuit, composed with
(i) a global depolarizing mixture of weight 1 - prod_g (1 - e_g) over the transpiled circuit's 1q/2q gates (gate errors
from the saved calibration snapshot) and (ii) the snapshot's per-qubit readout confusion (prob_meas1_prep0,
prob_meas0_prep1) of the physical qubits the layout assigns. Labelled `ideal+depol+readout`. Shots drawn i.i.d. from
it have exactly known truth, which is all D1/D2b need.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Statevector


# ---------------------------------------------------------------- builders (logical circuits, measured qubits = all)

def ansatz_state(n: int, seed: int, layers: int = 2) -> QuantumCircuit:
    """Seeded shallow hardware-efficient ansatz: RY layer, CZ chain, RY layer (x layers)."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(layers):
        for q in range(n):
            qc.ry(float(rng.uniform(-math.pi / 3, math.pi / 3)), q)
        for q in range(0, n - 1, 2):
            qc.cz(q, q + 1)
        for q in range(1, n - 1, 2):
            qc.cz(q, q + 1)
    for q in range(n):
        qc.ry(float(rng.uniform(-math.pi / 4, math.pi / 4)), q)
    return qc


def basis_change(qc: QuantumCircuit, basis: str) -> QuantumCircuit:
    """Append a uniform measurement-basis change (all qubits measured in X, Y or Z)."""
    out = qc.copy()
    for q in range(out.num_qubits):
        if basis == "X":
            out.h(q)
        elif basis == "Y":
            out.sdg(q)
            out.h(q)
    return out


def qaoa_maxcut(n: int, edges, gamma: float, beta: float) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for (i, j) in edges:
        qc.rzz(2 * gamma, i, j)
    for q in range(n):
        qc.rx(2 * beta, q)
    return qc


def qpe_phase(t: int, phase: float) -> QuantumCircuit:
    """Phase estimation of U = P(2*pi*phase) on one eigenstate qubit with t counting qubits; measured: counting qubits."""
    qc = QuantumCircuit(t + 1)
    qc.x(t)
    qc.h(range(t))
    for k in range(t):
        qc.cp(2 * math.pi * phase * (2 ** k), k, t)
    qc.append(QFTGate(t).inverse(), range(t))
    return qc


def ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qc


def bernstein_vazirani(n: int, secret: int) -> QuantumCircuit:
    """n data qubits + 1 ancilla; measured: data qubits."""
    qc = QuantumCircuit(n + 1)
    qc.x(n)
    qc.h(range(n + 1))
    for q in range(n):
        if (secret >> q) & 1:
            qc.cx(q, n)
    qc.h(range(n))
    return qc


def tfim_trotter(n: int, h: float, t: float, steps: int) -> QuantumCircuit:
    """First-order Trotter evolution of the 1D TFIM (open chain) from |0...0>."""
    dt = t / steps
    qc = QuantumCircuit(n)
    for _ in range(steps):
        for q in range(n - 1):
            qc.rzz(2 * dt, q, q + 1)
        for q in range(n):
            qc.rx(2 * h * dt, q)
    return qc


# ---------------------------------------------------------------- spec / SIM

@dataclass
class CircuitSpec:
    cid: str
    family: str
    logical: QuantumCircuit  # without measurement
    measured: list[int]  # logical qubits measured (outcome bit i = measured[i])
    meta: dict = field(default_factory=dict)


def ideal_probs(spec: CircuitSpec) -> np.ndarray:
    """Ideal outcome distribution over the measured qubits; index bit i <-> measured[i]."""
    sv = Statevector.from_instruction(spec.logical)
    p = sv.probabilities(qargs=spec.measured)
    p = np.clip(p.real, 0, None)
    return p / p.sum()


def apply_readout(p: np.ndarray, p10: list[float], p01: list[float]) -> np.ndarray:
    """Compose per-bit readout confusion. p10[i] = P(read 1 | prep 0), p01[i] = P(read 0 | prep 1) for bit i."""
    n = len(p10)
    t = p.reshape([2] * n)  # axis order: numpy reshape is big-endian -> axis k is bit (n-1-k)
    for i in range(n):
        ax = n - 1 - i
        m = np.array([[1 - p10[i], p01[i]], [p10[i], 1 - p01[i]]])  # rows: read, cols: prep
        t = np.moveaxis(np.tensordot(m, t, axes=([1], [ax])), 0, ax)
    out = t.reshape(-1)
    out = np.clip(out, 0, None)
    return out / out.sum()


def transpile_fixed(spec: CircuitSpec, backend, seed: int = 11):
    qc = spec.logical.copy()
    from qiskit import ClassicalRegister
    cr = ClassicalRegister(len(spec.measured), "meas")
    qc.add_register(cr)
    for i, q in enumerate(spec.measured):
        qc.measure(q, cr[i])
    tq = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=seed)
    buf = io.BytesIO()
    qpy.dump(tq, buf)
    h = hashlib.sha256(buf.getvalue()).hexdigest()
    layout = tq.layout.final_index_layout(filter_ancillas=True) if tq.layout is not None else list(range(qc.num_qubits))
    phys_measured = [layout[q] for q in spec.measured]
    ops = tq.count_ops()
    try:
        dur = tq.estimate_duration(backend.target, unit="s")
    except Exception:  # pragma: no cover
        dur = float("nan")
    return tq, h, phys_measured, dict(ops), float(dur)


def canonical_hash(tq) -> str:
    """Canonical hash of a transpiled circuit, independent of the QPY writer version (M1a to-do: QPY bytes are not
    reproducible across library versions). Hashes, in program order, each instruction's name, PHYSICAL qubit indices,
    clbit indices and parameters (floats as repr after rounding to 12 significant digits), plus the global phase and
    the number of qubits/clbits. Pool and live jobs must submit circuits with equal canonical hashes (prereg/M1.md §9)."""
    import json as _json

    def num(x):
        try:
            return float(f"{float(x):.12g}")
        except (TypeError, ValueError):
            return str(x)

    qidx = {q: i for i, q in enumerate(tq.qubits)}
    cidx = {c: i for i, c in enumerate(tq.clbits)}
    rows = [[tq.num_qubits, tq.num_clbits, num(tq.global_phase)]]
    for ins in tq.data:
        op = ins.operation
        rows.append([op.name, [qidx[q] for q in ins.qubits], [cidx[c] for c in ins.clbits], [num(x) for x in op.params]])
    return hashlib.sha256(_json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def depol_weight(tq, props: dict) -> float:
    """1 - prod(1 - e_g) over transpiled 1q/2q gates, gate errors taken from the properties snapshot dict."""
    err = {}
    for g in props["gates"]:
        name = g.get("gate", g.get("name"))
        for p in g["parameters"]:
            if p["name"] == "gate_error":
                err[(name, tuple(g["qubits"]))] = float(p["value"])
    keep = 1.0
    for inst in tq.data:
        name = inst.operation.name
        if name in ("measure", "barrier", "delay", "rz"):
            continue
        qs = tuple(tq.find_bit(q).index for q in inst.qubits)
        e = err.get((name, qs), err.get((name, tuple(reversed(qs))), 0.0))
        e = min(max(e, 0.0), 0.5)
        keep *= (1 - e)
    return 1 - keep


def readout_from_props(props: dict, phys: list[int]):
    p10, p01 = [], []
    for q in phys:
        d = {p["name"]: float(p["value"]) for p in props["qubits"][q]}
        p10.append(d.get("prob_meas1_prep0", d.get("readout_error", 0.0)))
        p01.append(d.get("prob_meas0_prep1", d.get("readout_error", 0.0)))
    return p10, p01


def sim_distribution(spec: CircuitSpec, tq, phys, props) -> tuple[np.ndarray, dict]:
    p = ideal_probs(spec)
    w = depol_weight(tq, props)
    k = len(spec.measured)
    p = (1 - w) * p + w / (2 ** k)
    p10, p01 = readout_from_props(props, phys)
    p = apply_readout(p, p10, p01)
    return p, {"depol_weight": w, "readout_p10_mean": float(np.mean(p10)), "readout_p01_mean": float(np.mean(p01)),
               "construction": "ideal+depol+readout"}
