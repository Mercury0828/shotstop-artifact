"""D1: joint coverage of the provisional families on synthetic i.i.d. sources (training workloads' SIM distributions
and hand-made sources). Resumable: one JSON per cell in runs/D1/, existing cells are skipped (--fresh to redo).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import zlib

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import engine as E  # noqa: E402
from shotstop import workload as WL  # noqa: E402
from shotstop.cs import EBMean, PeekNormal, wilson  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "D1"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261122
REPS = 2000


def h32(s: str) -> int:
    return zlib.crc32(s.encode()) & 0xFFFFFFFF


def rng_for(item, wid, source, sched, i):
    return np.random.default_rng(np.random.SeedSequence([SEED, h32(item), h32(wid), h32(source), h32(sched), i]))


def write_atomic(path: pathlib.Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


RUN_KW: dict = {}  # M1a repair #3 coverage: extra run_adaptive options (empty = Phase-0 behaviour)
BUDGET_SCEN = "mid"


def cell_workload(wid, sched, family, fresh):
    name = f"{wid}__{sched}__{family}"
    path = OUT / f"{name}.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    L = E.load(wid)
    budget = None
    if sched == "ctrl_budget":
        budget = 0.5 * E.bfix_time(L, E.SCENARIOS[BUDGET_SCEN])
    cover = 0
    per_type_miss = {}
    certified = []
    t0 = time.time()
    for i in range(REPS):
        rng = rng_for("D1", wid, "SIM", f"{sched}/{family}", i)
        r = E.run_adaptive(L, rng, scheduler="random" if sched == "random" else "ctrl", family=family, budget=budget, **RUN_KW)
        ok = all(c for _, c in r["reports"].values())
        cover += ok
        certified.append(sum(c for c, _ in r["reports"].values()))
        if not ok:
            for q in L.W.queries:
                if not r["reports"][q.qid][1]:
                    per_type_miss[q.qtype] = per_type_miss.get(q.qtype, 0) + 1
    lo, hi = wilson(cover, REPS)
    res = {"cell": name, "wid": wid, "scheduler": sched, "family": family, "reps": REPS, "covered": cover,
           "coverage": cover / REPS, "wilson95": [lo, hi], "misses_by_type": per_type_miss,
           "certified_median": float(np.median(certified)), "n_queries": len(L.W.queries),
           "budget_s": budget, "seconds": time.time() - t0}
    write_atomic(path, res)
    return res


# ---------------------------------------------------------------- hand-made sources

def single_mean_tape_run(rng, gen, alpha=0.05, eps=0.02, family="eb", batch_rule="double", max_n=400_000):
    """One MEAN query on a [0,1] per-shot tape produced by gen(rng, n); truth supplied by gen.truth.
    Controller: pilot 512 then doubling, stop when half-width <= eps. Report correctness at stop."""
    o = (EBMean if family == "eb" else PeekNormal)(alpha)
    n, b = 0, 512
    while True:
        x = gen(rng, b)
        o.update(b, float(x.sum()), float((x * x).sum()))
        n += b
        if o.half_width() <= eps or n >= max_n:
            break
        b = n  # doubling
    return o.lo <= gen.truth <= o.hi, n


class Bern:
    def __init__(self, p):
        self.p, self.truth = p, p

    def __call__(self, rng, b):
        return (rng.random(b) < self.p).astype(float)


class ConstZ:
    """X_t = Z, Z ~ Bernoulli(1/2) drawn once per replication; E[X_t] = 1/2."""

    truth = 0.5

    def __init__(self):
        self.z = None

    def __call__(self, rng, b):
        if self.z is None:
            self.z = float(rng.random() < 0.5)
        return np.full(b, self.z)


class AR1:
    """Per-shot score in {0,1}: thresholded Gaussian AR(1) with lag-1 correlation rho of the latent; mean 1/2."""

    truth = 0.5

    def __init__(self, rho=0.3):
        # registered: lag-1 correlation 0.3 of the per-shot SCORE. For a thresholded Gaussian AR(1) with latent
        # correlation r, the binary score's lag-1 correlation is (2/pi) arcsin(r); so r = sin(pi * rho / 2).
        # (Code-review R1 finding 3, 2026-11-23.)
        self.rho, self.state = math.sin(math.pi * rho / 2), None

    def __call__(self, rng, b):
        e = rng.standard_normal(b)
        z = np.empty(b)
        s = rng.standard_normal() if self.state is None else self.state
        for i in range(b):
            s = self.rho * s + math.sqrt(1 - self.rho ** 2) * e[i]
            z[i] = s
        self.state = s
        return (z > 0).astype(float)


def special_cells(fresh):
    res = {}
    specs = {
        "lowvar_p0.995_eb": (lambda: Bern(0.995), "eb", 0.005),
        "lowvar_p0.995_peek": (lambda: Bern(0.995), "peek", 0.005),
        "lowvar_p0.95_peek": (lambda: Bern(0.95), "peek", 0.01),
        "mid_p0.5_eb": (lambda: Bern(0.5), "eb", 0.02),
        "XeqZ_eb": (lambda: ConstZ(), "eb", 0.02),
        "AR1_rho0.3_eb": (lambda: AR1(0.3), "eb", 0.02),
    }
    for name, (mk, fam, eps) in specs.items():
        path = OUT / f"special__{name}.json"
        if path.exists() and not fresh:
            res[name] = json.loads(path.read_text())
            continue
        reps = REPS if not name.startswith("AR1") else 500  # AR(1) generator is per-shot Python (slow); declared here
        cov = 0
        ns = []
        for i in range(reps):
            rng = rng_for("D1special", name, "synthetic", fam, i)
            ok, n = single_mean_tape_run(rng, mk(), eps=eps, family=fam)
            cov += int(bool(ok))
            ns.append(n)
        lo, hi = wilson(cov, reps)
        r = {"cell": name, "reps": reps, "covered": cov, "coverage": cov / reps, "wilson95": [lo, hi],
             "median_shots": float(np.median(ns)), "alpha": 0.05, "eps": eps}
        write_atomic(path, r)
        res[name] = r
    return res


def near_tie_topk(fresh):
    """Hand-made TOPK source: probabilities with gaps just above gamma around the k-th outcome (k = 2, gamma = 0.01)."""
    path = OUT / "special__neartie_topk.json"
    if path.exists() and not fresh:
        return json.loads(path.read_text())
    from shotstop.cs import DKWBand
    gamma, k, alpha = 0.01, 2, 0.05
    p = np.array([0.30, 0.20, 0.189, 0.178] + [0.0] * 0)
    rest = 1 - p.sum()
    probs = np.concatenate([p, np.full(64, rest / 64)])
    cov, ns = 0, []
    for i in range(REPS):
        rng = rng_for("D1special", "neartie", "synthetic", "dkw", i)
        o = DKWBand(alpha, len(probs))
        n, b = 0, 512
        while True:
            c = rng.multinomial(b, probs)
            o.update(b, c)
            n += b
            eta = o.eta()
            ph = o.phat()
            order = np.lexsort((np.arange(len(ph)), -ph))
            gap = ph[order[k - 1]] - ph[order[k]]
            if 4 * eta <= gamma or gap > 4 * eta or n > 5_000_000:
                break
            b = n
        R = order[:k]
        pk = np.sort(probs)[::-1][k - 1]
        cov += int(bool(np.all(probs[R] >= pk - gamma)))
        ns.append(n)
    lo, hi = wilson(cov, REPS)
    r = {"cell": "neartie_topk", "reps": REPS, "covered": cov, "coverage": cov / REPS, "wilson95": [lo, hi],
         "median_shots": float(np.median(ns)), "gamma": gamma, "k": k}
    write_atomic(path, r)
    return r


if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    split = yaml.safe_load((ROOT / "workloads" / "split.yaml").read_text())
    out = {"workloads": [], "special": None}
    for wid in split["training"]:
        for sched, fam in [("ctrl", "eb"), ("random", "eb"), ("ctrl_budget", "eb"), ("ctrl", "peek")]:
            r = cell_workload(wid, sched, fam, fresh)
            out["workloads"].append(r)
            print(r["cell"], r["coverage"], r["wilson95"], r["misses_by_type"], "%.0fs" % r["seconds"], flush=True)
    out["special"] = special_cells(fresh)
    out["neartie"] = near_tie_topk(fresh)
    for k, v in out["special"].items():
        print(k, v["coverage"], v["wilson95"], v["median_shots"])
    print("neartie", out["neartie"])
    (ROOT / "derisk" / "results" / "D1_summary.json").write_text(json.dumps(out, indent=1))
