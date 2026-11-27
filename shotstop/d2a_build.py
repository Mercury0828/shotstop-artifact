"""D2a: build >= 12 candidate workloads, transpile on a fixed layout, SIM distributions, selection + split.

Outputs: workloads/candidates/<wid>.yaml, derived/sim/<cid>.npy, derisk/results/D2a_circuits.json,
workloads/split.yaml. No performance number is computed here.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import pathlib
import sys

import h5py
import numpy as np
import yaml
from qiskit_ibm_runtime import QiskitRuntimeService

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import circuits as C  # noqa: E402
from shotstop import workload as WL  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEED = 20261122
rng = np.random.default_rng([SEED, 2])
SIMDIR = ROOT / "derived" / "sim"
SIMDIR.mkdir(parents=True, exist_ok=True)
M1 = "--m1" in sys.argv  # HI-4 (2026-11-23): THR delta relative to the score range for M1 runs
CANDIR = ROOT / "workloads" / ("m1" if M1 else "candidates")
DSCALE = (lambda r: r) if M1 else (lambda r: 1.0)
CANDIR.mkdir(parents=True, exist_ok=True)

props_file = sorted(glob.glob(str(ROOT / "calib" / "props" / "*.json")))[-1]
PROPS = json.loads(open(props_file).read())
service = QiskitRuntimeService()
BACKEND = service.backend("ibm_cleveland")

CIRC_REC = {}


def register(spec: C.CircuitSpec):
    tq, h, phys, ops, dur = C.transpile_fixed(spec, BACKEND)
    p, info = C.sim_distribution(spec, tq, phys, PROPS)
    np.save(SIMDIR / f"{spec.cid}.npy", p)
    CIRC_REC[spec.cid] = {"family": spec.family, "n_measured": len(spec.measured), "n_logical": spec.logical.num_qubits,
                          "transpiled_sha256": h, "physical_measured": phys, "ops": ops, "duration_s": dur,
                          "sim_file": f"derived/sim/{spec.cid}.npy", "sim_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
                          "calib_snapshot": pathlib.Path(props_file).name, **info, **spec.meta}
    return p


def mask(qs):
    return int(sum(1 << q for q in qs))


def tau_offset(truth, delta):
    return float(truth + rng.choice([-5, -2, 2, 5]) * delta)


def hamlib(file, key):
    with h5py.File(ROOT / "workloads" / "downloads" / file, "r") as f:
        return WL.hamlib_terms(f[key][()].decode())


def ham_workload(wid, family, file, insts):
    circuits, queries, notes = {}, [], {"hamlib_file": file}
    for hi, (L, hval, aseed) in enumerate(insts):
        key = f"graph-1D-grid-pbc-qubitnodes_Lx-{L}_h-{hval}"
        terms = hamlib(file, key)
        groups = {}
        for coef, d in terms:
            letters = set(d.values())
            assert len(letters) == 1, f"mixed-letter term {d}"
            groups.setdefault(letters.pop(), []).append((coef, mask(d.keys())))
        state = C.ansatz_state(L, seed=aseed)
        cids, sks, ws, ranges = [], [], [], []
        for basis in sorted(groups):
            cid = f"{wid}_H{hi}_{basis}"
            spec = C.CircuitSpec(cid, family, C.basis_change(state, basis), list(range(L)),
                                 {"hamlib_key": key, "basis": basis, "ansatz_seed": aseed})
            p = register(spec)
            v, lo, hi_ = WL.score_vector("pauli_sum", L, terms=groups[basis])
            circuits[cid] = {"k": L, "scores": {f"{basis}_sum": {"kind": "pauli_sum", "terms": groups[basis]}}, "p": p}
            cids.append(cid); sks.append(f"{basis}_sum"); ws.append(1.0); ranges.append(hi_ - lo)
        width = sum(ranges)
        e = WL.eps_from_menu(rng, width)
        queries.append(WL.Query(f"{wid}_H{hi}_E", "WSUM", cids, {"score_keys": sks, "weights": ws}, {"eps": e}))
        # truth of energy for THR tau
        tru = 0.0
        for cid, sk in zip(cids, sks):
            v, lo, hi_ = WL.score_vector("pauli_sum", L, terms=circuits[cid]["scores"][sk]["terms"])
            tru += float(np.dot(circuits[cid]["p"], v))
        d = float(rng.choice([0.01, 0.02])) * DSCALE(width)  # Phase 0: absolute; M1: x range (HI-4)
        queries.append(WL.Query(f"{wid}_H{hi}_Ethr", "THR", cids, {"base": "WSUM", "score_keys": sks, "weights": ws},
                                {"delta": d, "tau": tau_offset(tru, d)}))
        for cid, sk, r in zip(cids, sks, ranges):
            queries.append(WL.Query(f"{wid}_{cid.split('_', 1)[1]}_mean", "MEAN", [cid], {"score_key": sk},
                                    {"eps": WL.eps_from_menu(rng, r)}))
        zc = [c for c in cids if c.endswith("_Z")][0]
        circuits[zc]["scores"]["mag"] = {"kind": "magnetization"}
        queries.append(WL.Query(f"{wid}_H{hi}_mag", "MEAN", [zc], {"score_key": "mag"}, {"eps": WL.eps_from_menu(rng, 2.0)}))
        queries.append(WL.Query(f"{wid}_H{hi}_marg", "MARG", [zc], {"subset": [0, 1, 2] if family == "heis" else [0, 1]},
                                {"eps": float(rng.choice([0.01, 0.02, 0.05]))}))
    return circuits, queries, notes


def random_3reg(n, seed):
    r = np.random.default_rng(seed)
    for _ in range(1000):
        stubs = np.repeat(np.arange(n), 3)
        r.shuffle(stubs)
        e = set()
        ok = True
        for a, b in stubs.reshape(-1, 2):
            if a == b or (min(a, b), max(a, b)) in e:
                ok = False
                break
            e.add((int(min(a, b)), int(max(a, b))))
        if ok:
            return sorted(e)
    raise RuntimeError("no 3-regular graph")


def qaoa_workload(wid, sizes):
    circuits, queries = {}, []
    for i, (n, gseed) in enumerate(sizes):
        edges = random_3reg(n, gseed)
        cid = f"{wid}_g{i}"
        spec = C.CircuitSpec(cid, "qaoa", C.qaoa_maxcut(n, edges, gamma=0.4, beta=0.35), list(range(n)),
                             {"n": n, "graph_seed": gseed, "edges": edges, "gamma": 0.4, "beta": 0.35})
        p = register(spec)
        v, lo, hi = WL.score_vector("cut", n, edges=edges)
        thr_cut = float(np.quantile(v, 0.9))
        circuits[cid] = {"k": n, "scores": {"cut": {"kind": "cut", "edges": edges}}, "p": p}
        # THR on the probability that the cut value is >= its 90th-percentile value (a pattern-set probability)
        circuits[cid]["scores"]["cutge"] = {"kind": "cutge", "edges": edges, "c": thr_cut}
        ind = (v >= thr_cut).astype(float)
        tru = float(np.dot(p, ind))
        d = float(rng.choice([0.01, 0.02]))
        queries += [
            WL.Query(f"{cid}_topk", "TOPK", [cid], {"k": int(rng.choice([2, 3]))}, {"gamma": float(rng.choice([0.005, 0.01]))}),
            WL.Query(f"{cid}_cut", "MEAN", [cid], {"score_key": "cut"}, {"eps": WL.eps_from_menu(rng, hi - lo)}),
            WL.Query(f"{cid}_cutthr", "THR", [cid], {"base": "MEAN", "score_key": "cutge"}, {"delta": d, "tau": tau_offset(tru, d)}),
            WL.Query(f"{cid}_marg", "MARG", [cid], {"subset": [0, 1]}, {"eps": float(rng.choice([0.01, 0.02, 0.05]))}),
        ]
    return circuits, queries, {}


def qpe_workload(wid, cfg):
    circuits, queries = {}, []
    for i, (t, phase) in enumerate(cfg):
        cid = f"{wid}_p{i}"
        spec = C.CircuitSpec(cid, "qpe", C.qpe_phase(t, phase), list(range(t)), {"t": t, "phase": phase})
        p = register(spec)
        best = int(np.argmax(p))
        circuits[cid] = {"k": t, "scores": {"pbest": {"kind": "pattern", "pattern": best}}, "p": p}
        queries += [
            WL.Query(f"{cid}_topk", "TOPK", [cid], {"k": int(rng.choice([1, 2, 3]))}, {"gamma": float(rng.choice([0.005, 0.01]))}),
            WL.Query(f"{cid}_marg", "MARG", [cid], {"subset": [t - 3, t - 2, t - 1]}, {"eps": float(rng.choice([0.01, 0.02, 0.05]))}),
            WL.Query(f"{cid}_pbest", "MEAN", [cid], {"score_key": "pbest"}, {"eps": WL.eps_from_menu(rng, 1.0)}),
        ]
    return circuits, queries, {}


def ghzbv_workload(wid, ghz_ns, bv_ns):
    circuits, queries = {}, []
    for i, n in enumerate(ghz_ns):
        cid = f"{wid}_ghz{i}"
        p = register(C.CircuitSpec(cid, "ghzbv", C.ghz(n), list(range(n)), {"n": n}))
        circuits[cid] = {"k": n, "scores": {"par": {"kind": "parity", "mask": (1 << n) - 1}}, "p": p}
        v, lo, hi = WL.score_vector("parity", n, mask=(1 << n) - 1)
        tru = float(np.dot(p, v))
        d = float(rng.choice([0.01, 0.02])) * DSCALE(2.0)  # Phase 0: absolute; M1: x range 2 (HI-4)
        queries += [
            WL.Query(f"{cid}_par", "MEAN", [cid], {"score_key": "par"}, {"eps": WL.eps_from_menu(rng, 2.0)}),
            WL.Query(f"{cid}_parthr", "THR", [cid], {"base": "MEAN", "score_key": "par"}, {"delta": d, "tau": tau_offset(tru, d)}),
            WL.Query(f"{cid}_marg", "MARG", [cid], {"subset": [0, 1, 2]}, {"eps": float(rng.choice([0.01, 0.02, 0.05]))}),
        ]
    for i, n in enumerate(bv_ns):
        cid = f"{wid}_bv{i}"
        secret = int(np.random.default_rng([SEED, 7, n]).integers(1, 2 ** n))
        p = register(C.CircuitSpec(cid, "ghzbv", C.bernstein_vazirani(n, secret), list(range(n)), {"n": n, "secret": secret}))
        circuits[cid] = {"k": n, "scores": {"psecret": {"kind": "pattern", "pattern": secret}}, "p": p}
        queries += [
            WL.Query(f"{cid}_topk", "TOPK", [cid], {"k": 1}, {"gamma": float(rng.choice([0.005, 0.01]))}),
            WL.Query(f"{cid}_psec", "MEAN", [cid], {"score_key": "psecret"}, {"eps": WL.eps_from_menu(rng, 1.0)}),
        ]
    return circuits, queries, {}


def hsim_workload(wid, cfg):
    circuits, queries = {}, []
    for i, (n, h, t) in enumerate(cfg):
        cid = f"{wid}_s{i}"
        steps = 4
        p = register(C.CircuitSpec(cid, "hsim", C.tfim_trotter(n, h, t, steps), list(range(n)), {"n": n, "h": h, "t": t, "steps": steps}))
        circuits[cid] = {"k": n, "scores": {"mag": {"kind": "magnetization"}, "zz01": {"kind": "parity", "mask": 3}}, "p": p}
        v, lo, hi = WL.score_vector("magnetization", n)
        tru = float(np.dot(p, v))
        d = float(rng.choice([0.01, 0.02])) * DSCALE(2.0)  # Phase 0: absolute; M1: x range 2 (HI-4)
        queries += [
            WL.Query(f"{cid}_mag", "MEAN", [cid], {"score_key": "mag"}, {"eps": WL.eps_from_menu(rng, 2.0)}),
            WL.Query(f"{cid}_magthr", "THR", [cid], {"base": "MEAN", "score_key": "mag"}, {"delta": d, "tau": tau_offset(tru, d)}),
            WL.Query(f"{cid}_marg", "MARG", [cid], {"subset": [0, 1]}, {"eps": float(rng.choice([0.01, 0.02, 0.05]))}),
            WL.Query(f"{cid}_zz", "MEAN", [cid], {"score_key": "zz01"}, {"eps": WL.eps_from_menu(rng, 2.0)}),
        ]
    return circuits, queries, {}


def dump(wid, family, circuits, queries, notes):
    doc = {"wid": wid, "family": family, "alpha": WL.ALPHA, "notes": notes,
           "circuits": {c: {"k": v["k"], "scores": v["scores"], **{kk: vv for kk, vv in CIRC_REC[c].items()}} for c, v in circuits.items()},
           "queries": [q.__dict__ for q in queries]}
    (CANDIR / f"{wid}.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(doc, default=float)), sort_keys=False))
    return {"wid": wid, "family": family, "n_circuits": len(circuits), "n_queries": len(queries)}


if __name__ == "__main__":
    summ = []
    summ.append(dump("W01", "tfim", *ham_workload("W01", "tfim", "tfim/tfim.hdf5", [(8, "1", 101), (12, "0.5", 102), (12, "2", 103)])))
    summ.append(dump("W02", "tfim", *ham_workload("W02", "tfim", "tfim/tfim.hdf5", [(8, "0.5", 104), (16, "1", 105), (16, "2", 106)])))
    summ.append(dump("W03", "heis", *ham_workload("W03", "heis", "heis/heis.hdf5", [(8, "1", 107), (12, "1", 108)])))
    summ.append(dump("W04", "heis", *ham_workload("W04", "heis", "heis/heis.hdf5", [(8, "0.5", 109), (12, "2", 110), (16, "1", 111)])))
    summ.append(dump("W05", "qaoa", *qaoa_workload("W05", [(8, 1), (8, 2), (10, 3), (10, 4), (12, 5), (12, 6)])))
    summ.append(dump("W06", "qaoa", *qaoa_workload("W06", [(14, 7), (14, 8), (16, 9), (16, 10), (20, 11), (20, 12)])))
    summ.append(dump("W07", "qpe", *qpe_workload("W07", [(8, 0.1234), (8, 0.3712), (9, 0.6180), (9, 0.2817), (10, 0.4142), (10, 0.7071)])))
    summ.append(dump("W08", "qpe", *qpe_workload("W08", [(10, 0.1414), (10, 0.5772), (11, 0.3333), (11, 0.8660), (12, 0.2718), (12, 0.6931)])))
    summ.append(dump("W09", "ghzbv", *ghzbv_workload("W09", [8, 12, 16], [8, 12, 16])))
    summ.append(dump("W10", "ghzbv", *ghzbv_workload("W10", [10, 14, 20], [10, 14, 19])))
    summ.append(dump("W11", "hsim", *hsim_workload("W11", [(8, 1.0, 0.5), (8, 1.0, 1.0), (10, 0.7, 0.5), (10, 0.7, 1.0), (12, 1.2, 0.5), (12, 1.2, 1.0)])))
    summ.append(dump("W12", "hsim", *hsim_workload("W12", [(14, 1.0, 0.5), (14, 1.0, 1.0), (16, 0.7, 0.5), (16, 0.7, 1.0), (20, 1.2, 0.5), (20, 1.2, 1.0)])))
    (ROOT / "derisk" / "results" / ("D2a_circuits_m1.json" if M1 else "D2a_circuits.json")).write_text(json.dumps(CIRC_REC, indent=1, default=float))
    # ---- selection (most queries, >= 1 per family) and seeded family-stratified split
    by_fam = {}
    for s in summ:
        by_fam.setdefault(s["family"], []).append(s)
    ranked = sorted(summ, key=lambda s: (-s["n_queries"], s["wid"]))
    keep = list(ranked)
    while len(keep) > 10:
        # drop the smallest candidate whose family keeps >= 1 member
        for s in reversed(keep):
            if sum(1 for t in keep if t["family"] == s["family"]) > 1:
                keep.remove(s)
                break
    srng = np.random.default_rng([SEED, 99])
    fams = sorted({s["family"] for s in keep})
    srng.shuffle(fams)
    held = []
    for f in fams[:4]:
        members = sorted([s["wid"] for s in keep if s["family"] == f])
        held.append(members[int(srng.integers(len(members)))])
    split = {"rule": "derisk/PREREG.md D2a; seed [20261122, 99]", "kept": sorted(s["wid"] for s in keep),
             "dropped": sorted(s["wid"] for s in summ if s not in keep), "held_out": sorted(held),
             "training": sorted(s["wid"] for s in keep if s["wid"] not in held), "family_order": fams}
    (ROOT / "workloads" / ("split_m1_check.yaml" if M1 else "split.yaml")).write_text(yaml.safe_dump(split, sort_keys=False))
    print(json.dumps(summ, indent=0))
    print(json.dumps(split, indent=0))
    big = {c: r for c, r in CIRC_REC.items() if r["n_measured"] > 20 or not (r["duration_s"] <= 125e-6)}
    print("H0(c) violations:", {c: (r["n_measured"], r["duration_s"]) for c, r in big.items()})
