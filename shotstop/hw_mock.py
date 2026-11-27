"""Offline mock of the few IBM Runtime calls `hw.py pool` makes — for the kill -> restart -> resume test only.

State lives in a directory (one JSON + one npz per job), so a killed runner and its restart see the same "cloud".
Jobs complete immediately; outcomes are drawn i.i.d. from each circuit's SIM distribution (`derived/sim/<cid>.npy`),
circuits are identified by their canonical hash. Usage = the frozen model's t-hat x SHOTSTOP_MOCK_USAGE_FACTOR
(default 1). Calibration properties: `<dir>/props.json` if present (to simulate a recalibration), else the newest
saved snapshot in calib/props. Nothing here talks to IBM.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import types

import numpy as np

from shotstop import circuits as C
from shotstop import engine as E

ROOT = pathlib.Path(__file__).resolve().parents[1]


class _Props:
    def __init__(self, d):
        self._d = d
        self.last_update_date = dt.datetime.fromisoformat(str(d["last_update_date"]))

    def to_dict(self):
        return self._d


class MockBackend:
    def __init__(self, cloud):
        self.cloud = cloud

    def properties(self, refresh=False):
        # like the SDK, return the cached properties unless refresh=True.
        # SHOTSTOP_MOCK_PROPS_AFTER=n: the first n refreshes of this process see the normal snapshot, later ones
        # `<dir>/props_next.json` (a recalibration while the runner is reconciling)
        if not refresh and getattr(self, "_cached", None) is not None:
            return self._cached
        self.calls = getattr(self, "calls", 0) + 1
        after = os.environ.get("SHOTSTOP_MOCK_PROPS_AFTER")
        f = self.cloud.d.parent / "props.json"
        if (after is not None and self.calls > int(after)) or (self.cloud.d.parent / "recal_flag").exists():
            f = self.cloud.d.parent / "props_next.json"
        if not f.exists():
            f = sorted((ROOT / "calib" / "props").glob("ibm_cleveland_props_*.json"))[-1]
        self._cached = _Props(json.loads(f.read_text()))
        return self._cached


class _Meas:
    def __init__(self, ints, k):
        self.ints, self.k = ints, k

    def get_bitstrings(self):
        return [format(int(x), f"0{self.k}b") for x in self.ints]


class MockJob:
    def __init__(self, cloud, jid):
        self.cloud, self.jid = cloud, jid
        self.rec = json.loads((cloud.d / f"{jid}.json").read_text())

    def job_id(self):
        return self.jid

    def status(self):
        if os.environ.get("SHOTSTOP_MOCK_FETCH_ERROR") == "2":  # the status call fails too
            raise ConnectionError("mock: connection reset (status)")
        if self.rec.get("failed"):
            return "ERROR"
        return "RUNNING" if os.environ.get("SHOTSTOP_MOCK_FETCH_ERROR") else "DONE"

    def result(self):
        if os.environ.get("SHOTSTOP_MOCK_FETCH_ERROR"):  # transient retrieval failure while the job still runs
            raise ConnectionError("mock: connection reset")
        if self.rec.get("failed"):
            raise RuntimeError("mock: RuntimeJobFailureError (job failed on the device)")
        z = np.load(self.cloud.d / f"{self.jid}.npz")
        return [types.SimpleNamespace(data=types.SimpleNamespace(meas=_Meas(z[f"pub{i}"], k)))
                for i, k in enumerate(self.rec["k"])]

    def metrics(self):
        if os.environ.get("SHOTSTOP_MOCK_USAGE_PENDING"):  # IBM has not finalised the usage yet
            return {"usage": {"status": "pending", "qpu_charge_time_seconds": None}, "timestamps": {}}
        return {"usage": {"status": "final", "qpu_charge_time_seconds": self.rec["usage_s"]},
                "timestamps": {"created": self.rec["created"], "running": self.rec["created"],
                               "finished": self.rec["created"]}}

    def usage(self, resource_units=False):
        return self.rec["usage_s"] * (0.0147 if resource_units else 1.0)


class MockCloud:
    def __init__(self, d: pathlib.Path, tman: dict):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.by_hash = {r["canonical_hash"]: (c, r) for c, r in tman["circuits"].items()}

    def backend(self, name):
        return MockBackend(self)

    def usage(self):
        if os.environ.get("SHOTSTOP_MOCK_RECAL_ON_USAGE"):  # the device recalibrates while this call is outstanding
            (self.d.parent / "recal_flag").touch()
        return {"usage_remaining_seconds": 10_000}

    def _all(self):
        return sorted(p.stem for p in self.d.glob("*.json"))

    def jobs(self, job_tags=(), limit=5):
        out = [MockJob(self, j) for j in self._all()]
        return [j for j in out if set(job_tags) & set(j.rec["tags"])][:limit]

    def job(self, jid):
        return MockJob(self, jid)

    def submit(self, circuits, shots, tags, max_execution_time):
        jid = f"mock{len(self._all()):04d}"
        rng = np.random.default_rng([20261122, 777, len(self._all())])
        cids, ks, arrays, s_c = [], [], {}, {}
        for i, tq in enumerate(circuits):
            cid, r = self.by_hash[C.canonical_hash(tq)]
            p = np.load(ROOT / "derived" / "sim" / f"{cid}.npy")
            arrays[f"pub{i}"] = rng.choice(len(p), size=shots, p=p).astype(np.uint32)
            cids.append(cid)
            ks.append(int(r["n_measured"]))
            s_c[cid] = E.REP_DELAY + float(r["duration_s"])
        t_hat = E.job_time(shots, cids, s_c, E.SCENARIOS["dev"])
        usage = float(np.ceil(t_hat * float(os.environ.get("SHOTSTOP_MOCK_USAGE_FACTOR", "1"))))
        np.savez_compressed(self.d / f"{jid}.npz", **arrays)
        (self.d / f"{jid}.json").write_text(json.dumps({
            "tags": list(tags), "cids": cids, "k": ks, "shots": shots, "usage_s": usage,
            "failed": bool(os.environ.get("SHOTSTOP_MOCK_JOB_FAILS")),
            "max_execution_time": max_execution_time, "created": dt.datetime.now(dt.timezone.utc).isoformat()}))
        return MockJob(self, jid)


class MockSampler:
    def __init__(self, mode):
        self.backend = mode
        ns = types.SimpleNamespace
        self.options = ns(default_shots=None, max_execution_time=None, twirling=ns(), dynamical_decoupling=ns(),
                          environment=ns(job_tags=[]))

    def run(self, pubs, shots):
        return self.backend.cloud.submit(pubs, shots, self.options.environment.job_tags, self.options.max_execution_time)
