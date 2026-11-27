"""A1 checks on an HW1 shot pool (prereg/M1.md §6; guide K3 and §P6.3). Three registered checks and the K3 rule.

Data: the window's HW1 pool jobs (raw files sha256-checked, `m1_sources.pool_jobs` / `pool_shots`): per circuit, one
array of outcomes per job in returned order. Every registered functional of a circuit is the shared instance set of
its workload (`workload.alpha_shares(W, True)`); outcomes are mapped to the workload's atoms (`CircuitAtoms.atom_of`)
built from the pool's own empirical distribution, so every recorded outcome has an atom.

Checks 1 and 2 are ONE Monte Carlo permutation test per circuit (exact under exchangeability, whatever the tails of
the component statistics; Bonferroni over circuits: a circuit fails if p < ALPHA_A1 / N_circuits). p-value: sequential
Monte Carlo (Besag & Clifford 1991) — h / l if the h-th exceedance (h = 20) occurs at permutation l, else
(1 + #{T* >= T}) / (B + 1) with B = max(2000, ceil(4 / threshold)) (smallest attainable p ~ threshold / 4).
1. BETWEEN-JOB homogeneity. Components, per registered functional group of the circuit: a χ² homogeneity statistic of
   the jobs x categories table — MEAN score keys (categories = distinct per-shot values, or bins at the pooled
   deciles if more than 10), MARG subsets (cells), TOPK (support outcomes + the pooled rest); categories merged on
   pooled totals until every expected count is >= 5 — and, for each MEAN score key, the job-means statistic
   sum_j n_j (mean_j - mean)^2 / pooled variance. T = max over components of -log(asymptotic upper-tail p), used only
   as a statistic; calibrated by permuting shots across the circuit's jobs (job sizes fixed).
2. WITHIN-JOB serial dependence, in returned order (CAVEAT: returned order may not be execution order). Series: each
   MEAN score key, each registered MARG cell indicator, for TOPK the indicators of the k most frequent pooled
   outcomes; a (job, series) is used if at least MIN_MINORITY shots of the job differ from the series' most common
   value. T = max over used (job, series) of max(max_{l=1..10} |r_l| sqrt(n), |Wald-Wolfowitz runs z|) (binary series
   as is, others split at > the job median); calibrated by permuting shots within each job.
3. ORDER (reference-disjoint miss rate, guide K3): replication r (r = 0..J-1) runs the frozen controller (SHOTSTOP,
   m1_config, unbudgeted) on each workload at its ORDER targets — the window's targets (window 1 registered, window 2
   live) x the smallest f in ORDER_FACTORS with B-FIX's per-circuit plan <= one job's shots (spec-based; at the
   registered targets SHOTSTOP needs 17k-260k shots per circuit on training workloads, more than a 50k pool) — every
   circuit's shots consumed in recorded order from the tape job r, r+1, ..., J-1, 0, ..., r-1 (each job in returned
   order), so replications read (about) disjoint one-job segments. Every
   reported interval of every query (its component instances, recorded at the query's report) is compared with the
   reference interval of the same functional from the REST of the pool (the circuit's pooled shots minus those this
   replication consumed): two-sided Maurer-Pontil empirical-Bernstein at level ALPHA_REF / |Phi_W| per functional
   (TOPK: further / |support|). A replication is a miss if some reported interval is disjoint from its reference
   interval; under A1 the miss rate is <= alpha + ALPHA_REF. Control (diagnostic, not part of K3): the same with
   N_CTRL tapes that are random permutations of the pooled shots. A replication whose tape runs out is reported as
   such and excluded from the miss rate.
K3 fires if more than 10 % of the pool's circuits fail check 1 or check 2, or the ORDER miss rate exceeds
alpha + ALPHA_REF + 0.02 on any workload (alpha = 0.05).

Modes: `--window 1|2` (HW1 pools; held-out circuits, refused until prereg/M1.md is frozen); `--synthetic` (training
workloads, i.i.d. pools from SIM, optionally with planted drift / serial dependence — script tests); `--hw0` (checks 1-2
on the three HW0 W01_H0_Z jobs, the HW0 A1 peek's data).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import pathlib
import shutil
import sys

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from shotstop import m1_config as M  # noqa: E402  (sets the frozen TOPK family first)
from shotstop import engine as E  # noqa: E402
from shotstop import m1_sources as S  # noqa: E402
from shotstop import workload as WL  # noqa: E402
from shotstop.cs import wilson  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALPHA_A1 = 0.01
ALPHA_REF = 0.01
K3_FRAC = 0.10
K3_EXCESS = 0.02
LAGS = 10
N_PERM = 2_000  # minimum number of permutations B; B = max(N_PERM, ceil(4 / threshold))
H_SEQ = 20  # sequential permutation p-value: stop a key at its 20th exceedance (Besag & Clifford 1991)
MIN_EXP = 5.0
MIN_MINORITY = 50  # within-job: shots of the job differing from the series' most common value
N_CTRL = 20
ORDER_FACTORS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]


# ---------------------------------------------------------------- data

def wid_of(wids):
    out = {}
    for w in wids:
        for c in yaml.safe_load((ROOT / "workloads" / "m1" / f"{w}.yaml").read_text())["circuits"]:
            out[c] = w
    return out


def k_of(wids):
    out = {}
    for w in wids:
        for c, r in yaml.safe_load((ROOT / "workloads" / "m1" / f"{w}.yaml").read_text())["circuits"].items():
            out[c] = int(r["k"])
    return out


def build_sources(shots, wids, name, targets):
    """Workload files whose circuits point to the pool's own empirical distributions (m1_sources conventions)."""
    tag = f"a1_{name.lower()}"
    S.write_empirical({c: a for c, a in shots.items()}, tag, k_of(wids))
    out = None
    for w in wids:
        out = S.write_source(name, w, lambda cid, rec, tag=tag: f"derived/pool/{tag}/{cid}.npy", targets)
    return out, [ROOT / "derived" / "pool" / tag, ROOT / out]


def atoms_of(L, cid, arr):
    a = L.atoms[cid].atom_of[np.asarray(arr, dtype=np.int64)]
    if np.any(a < 0):
        raise RuntimeError(f"{cid}: recorded outcome outside the source distribution's atoms")
    return a


def functionals_on(L, cid):
    return sorted((f for f in WL.alpha_shares(L.W, True) if f[1] == cid), key=repr)


def topk_k(L, cid):
    return max((q.params["k"] for q in L.W.queries if q.qtype == "TOPK" and q.circuits[0] == cid), default=0)


# ---------------------------------------------------------------- checks 1-2: permutation tests per circuit

def _merge_map(tot, nmin, N, ordinal):
    """Category map merging pooled categories until every expected count n_j x total / N is >= MIN_EXP (n_j >= nmin).
    Depends on pooled totals and job sizes only, so it is invariant under the permutations."""
    groups = [[i] for i in range(len(tot)) if tot[i] > 0]
    gt = [float(tot[g[0]]) for g in groups]
    while len(groups) > 1 and nmin * min(gt) / N < MIN_EXP:
        i = int(np.argmin(gt))
        if ordinal:
            j = i - 1 if i == len(groups) - 1 or (i > 0 and gt[i - 1] <= gt[i + 1]) else i + 1
        else:
            j = int(np.argsort(gt)[1])
        groups[j] += groups[i]
        gt[j] += gt[i]
        del groups[i], gt[i]
    m = np.zeros(len(tot), dtype=np.int64)
    for k, g in enumerate(groups):
        m[g] = k
    return m, len(groups)


def between_components(L, cid, allx, nj):
    at = L.atoms[cid]
    N, nmin = len(allx), int(min(nj))
    comps, done_S = [], set()
    for f in functionals_on(L, cid):
        if f[0] == "mean":
            v = at.mean_vals[f[2]]
            u = np.unique(v[allx])
            if len(u) <= 10:
                cat = np.minimum(np.searchsorted(u, v), len(u) - 1)
            else:
                cat = np.searchsorted(np.unique(np.quantile(v[allx], np.linspace(0.1, 0.9, 9))), v, side="right")
            m, C = _merge_map(np.bincount(cat[allx], minlength=int(cat.max()) + 1), nmin, N, True)
            comps.append({"kind": "chi2", "name": f"mean:{f[2]}", "map": m[cat], "C": C})
            comps.append({"kind": "jobmeans", "name": f"mean:{f[2]}", "v": v, "var": float(v[allx].var())})
        elif f[0] == "cell" and f[2] not in done_S:
            done_S.add(f[2])
            cat = at.cell_of[f[2]]
            m, C = _merge_map(np.bincount(cat[allx], minlength=2 ** len(f[2])), nmin, N, False)
            comps.append({"kind": "chi2", "name": f"marg:{list(f[2])}", "map": m[cat], "C": C})
        elif f[0] == "dkw":
            cat = at.topk_id + 1  # 0 = pooled rest
            m, C = _merge_map(np.bincount(cat[allx], minlength=len(at.topk_true) + 1), nmin, N, False)
            comps.append({"kind": "chi2", "name": "topk", "map": m[cat], "C": C})
    return [c for c in comps if c["kind"] == "jobmeans" or c["C"] >= 2]


def between_stat(comps, xs, starts, nj):
    """xs: atom index per shot, jobs concatenated (job j starts at starts[j]). Returns (T, [-log p per component])."""
    J, N = len(nj), float(nj.sum())
    out = []
    for c in comps:
        if c["kind"] == "chi2":
            T = np.stack([np.bincount(c["map"][xs[a:a + n]], minlength=c["C"]) for a, n in zip(starts, nj.astype(int))])
            E_ = np.outer(nj, T.sum(0)) / N
            x2 = float(((T - E_) ** 2 / E_).sum())
            out.append(-float(stats.chi2.logsf(x2, (J - 1) * (c["C"] - 1))))
        else:
            s = np.add.reduceat(c["v"][xs], starts)
            S_ = float(np.sum(s * s / nj) - s.sum() ** 2 / N)
            out.append(-float(stats.chi2.logsf(S_ / c["var"], J - 1)) if c["var"] > 0 else 0.0)
    return (max(out) if out else 0.0), out


def series_of(L, cid, allx):
    at = L.atoms[cid]
    out = []
    for f in functionals_on(L, cid):
        if f[0] == "mean":
            out.append((f"mean:{f[2]}", at.mean_vals[f[2]]))
        elif f[0] == "cell":
            out.append((f"cell:{list(f[2])}={f[3]}", (at.cell_of[f[2]] == f[3]).astype(float)))
    kk = topk_k(L, cid)
    if kk:
        t = at.topk_id[allx]
        cnt = np.bincount(t[t >= 0], minlength=len(at.topk_true))
        for i in np.argsort(-cnt, kind="stable")[:kk]:
            out.append((f"topk-outcome:{int(i)}", (at.topk_id == i).astype(float)))
    return out


def within_prep(L, cid, jobs_atoms, labels):
    """Per job: the used series, centred, with their fixed dichotomisation (mean, sum of squares, median and counts are
    invariant under within-job permutation)."""
    prep = []
    for name, v in series_of(L, cid, np.concatenate(jobs_atoms)):
        for lab, a in zip(labels, jobs_atoms):
            x = v[a].astype(float)
            u, cnt = np.unique(x, return_counts=True)
            if len(x) - cnt.max() < MIN_MINORITY:
                continue
            b = (x == u[-1]) if len(u) == 2 else (x > np.median(x))
            n1, n = int(b.sum()), len(b)
            n0 = n - n1
            mu = 2 * n1 * n0 / n + 1
            var = 2 * n1 * n0 * (2 * n1 * n0 - n) / (n * n * (n - 1))
            xc = x - x.mean()
            prep.append({"series": name, "job": lab, "x": xc, "d": float(xc @ xc), "b": b, "mu": mu,
                         "sd": math.sqrt(var) if var > 0 else 0.0})
    return prep


def within_z(e, x, b):
    n = len(x)
    r = max(abs(float(x[:-l] @ x[l:])) / e["d"] for l in range(1, LAGS + 1))
    z_runs = abs(1 + int(np.count_nonzero(b[1:] != b[:-1])) - e["mu"]) / e["sd"] if e["sd"] > 0 else 0.0
    return r * math.sqrt(n), z_runs


def within_stat(prep, perms=None):
    zs = []
    for e in prep:
        if perms is None:
            zs.append(within_z(e, e["x"], e["b"]))
        else:
            idx = perms[e["job"]]
            zs.append(within_z(e, e["x"][idx], e["b"][idx]))
    return max((max(z) for z in zs), default=0.0), zs


def perm_test(stat_obs, draw, B):
    """Sequential Monte Carlo p-value (Besag & Clifford 1991) of stat_obs; draw() returns one permuted statistic."""
    # R1 finding 1: a NaN statistic is an error (never a rejection); +inf ties count as exceedances
    if math.isnan(stat_obs):
        raise ValueError("observed statistic is NaN")
    tol = 1e-9 * abs(stat_obs) if math.isfinite(stat_obs) else 0.0
    ge = l = 0
    while l < B:
        l += 1
        t = draw()
        if math.isnan(t):
            raise ValueError("permuted statistic is NaN")
        ge += t >= stat_obs - tol
        if ge >= H_SEQ:
            return ge / l, l
    return (ge + 1) / (B + 1), l


def circuit_tests(L, cid, jobs_atoms, labels, thr, rng_b, rng_w):
    B = max(N_PERM, int(math.ceil(4 / thr)))
    nj = np.array([len(a) for a in jobs_atoms], dtype=float)
    starts = np.concatenate([[0], np.cumsum(nj)[:-1]]).astype(np.int64)
    allx = np.concatenate(jobs_atoms)
    comps = between_components(L, cid, allx, nj)
    Tb, lp = between_stat(comps, allx, starts, nj)
    if comps:
        pb, lb = perm_test(Tb, lambda: between_stat(comps, allx[rng_b.permutation(len(allx))], starts, nj)[0], B)
    else:
        pb, lb = 1.0, 0
    prep = within_prep(L, cid, jobs_atoms, labels)
    Tw, zs = within_stat(prep)
    sizes = dict(zip(labels, nj.astype(int)))
    if prep:
        pw, lw = perm_test(Tw, lambda: within_stat(prep, {k: rng_w.permutation(n) for k, n in sizes.items()})[0], B)
    else:
        pw, lw = 1.0, 0
    top = sorted(([e["series"], e["job"], round(z[0], 2), round(z[1], 2)] for e, z in zip(prep, zs)),
                 key=lambda t: -max(t[2], t[3]))[:5]
    return {"between": {"T": Tb, "p": pb, "permutations": lb, "B": B,
                        "components": [{"name": c["name"], "kind": c["kind"], "asymptotic_p": math.exp(-v)}
                                       for c, v in zip(comps, lp)]},
            "within": {"T": Tw, "p": pw, "permutations": lw, "B": B, "n_series_jobs": len(prep),
                       "largest_z [series, job, ac, runs]": top}}


# ---------------------------------------------------------------- check 3: ORDER

class TapeExhausted(Exception):
    pass


class Tape:
    def __init__(self, tapes):
        self.t, self.pos = tapes, {c: 0 for c in tapes}

    def batch(self, rng, L, cid, nb):
        p, nb = self.pos[cid], int(nb)
        seg = self.t[cid][p:p + nb]
        if len(seg) < nb:
            raise TapeExhausted(cid)
        self.pos[cid] = p + nb
        return np.bincount(seg, minlength=len(L.atoms[cid].probs)).astype(float)


@contextlib.contextmanager
def recorded_order(tape, rec):
    """Feed the engine from the tape and record each query's component intervals at every evaluation (the last one is
    the reported one: certified queries are not evaluated after their report). The engine code is unchanged."""
    sb, eq = E.sample_batch, E.eval_query

    def ev(q, I, L, shared):
        out = eq(q, I, L, shared)
        rec[q.qid] = [(f, np.array(I.objs[E.inst_key(q, f, shared)].lo, dtype=float).copy(),
                       np.array(I.objs[E.inst_key(q, f, shared)].hi, dtype=float).copy())
                      for f in WL.component_functionals(q)]
        return out

    E.sample_batch, E.eval_query = tape.batch, ev
    try:
        yield
    finally:
        E.sample_batch, E.eval_query = sb, eq


def mp_half(s2, n, a):
    lg = math.log(4 / a)
    return np.sqrt(2 * s2 * lg / n) + 7 * lg / (3 * (n - 1))


def ref_interval(L, f, cnt, a):
    n = float(cnt.sum())
    if n < 2:
        return -np.inf, np.inf
    at = L.atoms[f[1]]
    if f[0] == "dkw":
        m = at.topk_id >= 0
        ph = np.bincount(at.topk_id[m], weights=cnt[m], minlength=len(at.topk_true)) / n
        h = mp_half(ph * (1 - ph) * n / (n - 1), n, a / len(ph))
        return ph - h, ph + h
    v = E._key_vals(L, f)
    mu = float(cnt @ v) / n
    s2 = max(float(cnt @ (v * v)) / n - mu * mu, 0.0) * n / (n - 1)
    h = float(mp_half(s2, n, a))
    return mu - h, mu + h


def order_rep(L, tapes, total, rng):
    tape, rec = Tape(tapes), {}
    try:
        with recorded_order(tape, rec):
            r = M.POLICIES["SHOTSTOP"](L, rng)
    except TapeExhausted as e:
        return {"exhausted": str(e)}
    a = ALPHA_REF / len(WL.alpha_shares(L.W, True))
    refs, items = {}, []
    for qid in sorted(rec):
        for f, lo, hi in rec[qid]:
            if f not in refs:
                c = f[1]
                used = np.bincount(tapes[c][:tape.pos[c]], minlength=len(total[c]))
                refs[f] = ref_interval(L, f, total[c] - used, a)
            rl, rh = refs[f]
            if np.any((lo > rh) | (hi < rl)):
                items.append([qid, repr(f)])
    return {"miss": bool(items), "disjoint": items[:20], "used": {c: int(p) for c, p in tape.pos.items()},
            "certified": int(sum(c for c, _ in r["reports"].values())), "n_queries": len(r["reports"]),
            "model_time_s": r["time"]}


def order_check(L, jobs_atoms_by_c, labels, rng_ctrl, seed_of):
    J = len(labels)
    total = {c: np.bincount(np.concatenate(ja), minlength=len(L.atoms[c].probs)) for c, ja in jobs_atoms_by_c.items()}
    reps, ctrl = [], []
    for r in range(J):
        tapes = {c: np.concatenate([ja[(r + i) % J] for i in range(J)]) for c, ja in jobs_atoms_by_c.items()}
        reps.append({"start_job": labels[r], **order_rep(L, tapes, total, seed_of("ORDER", r))})
    for i in range(N_CTRL):
        tapes = {c: rng_ctrl.permutation(np.concatenate(ja)) for c, ja in jobs_atoms_by_c.items()}
        ctrl.append(order_rep(L, tapes, total, seed_of("ORDER-ctrl", i)))

    def rate(rs):
        done = [x for x in rs if "miss" in x]
        k = sum(x["miss"] for x in done)
        return {"completed": len(done), "exhausted": len(rs) - len(done), "misses": k,
                "miss_rate": (k / len(done)) if done else None, "wilson95": list(wilson(k, len(done))) if done else None}

    job_n = min(len(a) for ja in jobs_atoms_by_c.values() for a in ja)
    max_used = max((u for x in reps if "used" in x for u in x["used"].values()), default=0)
    return {"recorded": rate(reps), "control_permuted": rate(ctrl), "replications": reps,
            "max_shots_used_per_circuit": max_used, "segments_disjoint": max_used <= job_n}


# ---------------------------------------------------------------- driver

def order_source(src_dir, wid, n_job):
    """ORDER targets (prereg §6): the source's targets x the smallest f in ORDER_FACTORS such that B-FIX's per-circuit
    shot plan is <= one job's shots (spec-based: B-FIX's plan depends on targets and score ranges only), so each
    replication reads about one job. Returns (f, source dir)."""
    doc = yaml.safe_load((ROOT / src_dir / f"{wid}.yaml").read_text())
    out = ROOT / f"{src_dir}_order"
    out.mkdir(parents=True, exist_ok=True)
    for f in ORDER_FACTORS:
        (out / f"{wid}.yaml").write_text(yaml.safe_dump(S.scale_targets(doc, f), sort_keys=False))
        L = E.load(wid, cand_dir=str(out.relative_to(ROOT)))
        if max(E.bfix_shots(L).values()) <= n_job:
            return f, str(out.relative_to(ROOT))
    raise RuntimeError(f"{wid}: no ORDER factor fits one job")


def run_checks(shots, labels, wids, src_dir, seed_tag, do_order=True):
    """shots: {cid: [outcome array per job]} for every circuit of the workloads wids."""
    if len(labels) < 2 or any(len(a) != len(labels) or min(len(x) for x in a) < 2 for a in shots.values()):
        raise SystemExit("refusing: the A1 checks need >= 2 jobs with >= 2 shots each for every circuit (R1 finding 1)")
    w_of = wid_of(wids)
    Ls = {w: E.load(w, cand_dir=src_dir) for w in wids}
    circs = sorted(c for c in shots if c in w_of)
    ja = {c: [atoms_of(Ls[w_of[c]], c, a) for a in shots[c]] for c in circs}
    thr = ALPHA_A1 / max(len(circs), 1)
    per_c = {}
    for c in circs:
        w = w_of[c]
        r = circuit_tests(Ls[w], c, ja[c], labels, thr, M.rng_for("A1-between", w, seed_tag, c, 0),
                          M.rng_for("A1-within", w, seed_tag, c, 0))
        r.update({"workload": w, "between_fail": r["between"]["p"] < thr, "within_fail": r["within"]["p"] < thr})
        per_c[c] = r
        print(c, "between p %.2g" % r["between"]["p"], "within p %.2g" % r["within"]["p"],
              "FAIL" if r["between_fail"] or r["within_fail"] else "", flush=True)
    n_fail = sum(v["between_fail"] or v["within_fail"] for v in per_c.values())
    out = {"labels": labels, "n_circuits": len(circs), "threshold_per_circuit": thr,
           "within_caveat": "returned order may not be execution order",
           "circuits_failing_between": sum(v["between_fail"] for v in per_c.values()),
           "circuits_failing_within": sum(v["within_fail"] for v in per_c.values()),
           "circuits_failing": n_fail, "circuit_fail_fraction": n_fail / max(len(circs), 1), "per_circuit": per_c,
           "order": {}}
    k3_circ = n_fail / max(len(circs), 1) > K3_FRAC
    k3_order = []
    if do_order:
        lim = M.ALPHA + ALPHA_REF + K3_EXCESS
        for w in wids:
            cw = [c for c in circs if w_of[c] == w]
            if sorted(cw) != sorted(Ls[w].W.circuits):
                out["order"][w] = {"skipped": "not every circuit of the workload is in the pool"}
                continue
            n_job = min(len(a) for c in cw for a in shots[c])
            f_o, src_o = order_source(src_dir, w, n_job)
            Lo = E.load(w, cand_dir=src_o)  # same distributions (same atoms), ORDER targets
            o = order_check(Lo, {c: ja[c] for c in cw}, labels,
                            M.rng_for("A1-order-ctrl", w, seed_tag, "perm", 0),
                            lambda item, i, w=w: M.rng_for(f"A1-{item}", w, seed_tag, "SHOTSTOP", i))
            o["order_target_factor"] = f_o
            o["limit"] = lim
            mr = o["recorded"]["miss_rate"]
            o["fires"] = mr is not None and mr > lim
            if o["fires"]:
                k3_order.append(w)
            out["order"][w] = o
            print(w, "ORDER recorded", o["recorded"], "control", o["control_permuted"], flush=True)
    out["K3"] = {"fires": bool(k3_circ or k3_order), "circuit_fraction_rule": bool(k3_circ),
                 "order_rule_workloads": k3_order, "thresholds": {"circuit_fraction": K3_FRAC,
                                                                  "order_miss_rate": M.ALPHA + ALPHA_REF + K3_EXCESS}}
    return out


def synthetic_pool(wids, J, n, drift, sticky, tag):
    shots = {}
    for w in wids:
        doc = yaml.safe_load((ROOT / "workloads" / "m1" / f"{w}.yaml").read_text())
        for c, r in doc["circuits"].items():
            p = np.load(ROOT / r["sim_file"])
            rng = M.rng_for("A1-synth", w, tag, c, 0)
            arrs = []
            for j in range(J):
                wj = drift * j / max(J - 1, 1)
                pj = (1 - wj) * p + wj * np.full(len(p), 1.0 / len(p))
                x = rng.choice(len(p), size=n, p=pj / pj.sum())
                if sticky > 0:
                    keep = rng.random(n) < sticky
                    keep[0] = False
                    idx = np.where(keep, 0, np.arange(n))
                    x = x[np.maximum.accumulate(idx)]
                arrs.append(x.astype(np.uint32))
            shots[c] = arrs
    return shots


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--window", type=int, choices=[1, 2])
    g.add_argument("--synthetic", action="store_true", help="training workloads only (script tests)")
    g.add_argument("--hw0", action="store_true", help="checks 1-2 on the HW0 W01_H0_Z jobs A2-A4")
    ap.add_argument("--workloads", nargs="*", default=None)
    ap.add_argument("--exclude-crossing", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--drift", type=float, default=0.0)
    ap.add_argument("--sticky", type=float, default=0.0)
    ap.add_argument("--no-order", action="store_true")
    ap.add_argument("--out-tag", default=None)
    a = ap.parse_args()
    cleanup = []
    try:
        if a.window:
            wids = M.SPLIT_HELD_OUT if a.window == 1 else sorted(M.LIVE)
            from shotstop.m1_coverage import guard
            guard(wids)  # held-out circuits: refused until prereg/M1.md is frozen
            jobs = S.pool_jobs(a.window, a.exclude_crossing)
            shots = S.pool_shots(jobs)
            labels = [r["label"] for r in jobs]
            name = f"A1w{a.window}{'x' if a.exclude_crossing else ''}"
            src_dir, _ = build_sources(shots, wids, name, "reg" if a.window == 1 else "live")
            res = run_checks(shots, labels, wids, src_dir, name, not a.no_order)
            tag = a.out_tag or f"A1_{name}"
        elif a.synthetic:
            wids = a.workloads or ["W01", "W07"]
            if any(w in M.SPLIT_HELD_OUT for w in wids):
                sys.exit("refusing: --synthetic is for training workloads")
            name = f"A1TEST{'d' if a.drift else ''}{'s' if a.sticky else ''}"
            cleanup = [ROOT / "derived" / "pool" / f"a1_{name.lower()}", S.SRC / f"{name}_reg",
                       S.SRC / f"{name}_reg_order"]  # removed in `finally`, also after an error (R1 note)
            shots = synthetic_pool(wids, a.jobs, a.n, a.drift, a.sticky, name)
            labels = [f"S{j + 1}" for j in range(a.jobs)]
            src_dir, _ = build_sources(shots, wids, name, "reg")
            res = run_checks(shots, labels, wids, src_dir, name, not a.no_order)
            res["synthetic"] = {"workloads": wids, "jobs": a.jobs, "n": a.n, "drift": a.drift, "sticky": a.sticky}
            tag = a.out_tag or f"TEST_{name}"
        else:
            cleanup = [ROOT / "derived" / "pool" / "a1_hw0", S.SRC / "A1HW0_reg"]
            man = json.loads((ROOT / "qpu" / "HW0_manifest.json").read_text())
            labels = ["A2", "A3", "A4"]
            arrs = [np.array([int(b, 2) for b in np.load(ROOT / man["jobs"][l]["raw_file"])["pub0"]],
                             dtype=np.uint32) for l in labels]
            doc = yaml.safe_load((ROOT / "workloads" / "m1" / "W01.yaml").read_text())
            shots = {"W01_H0_Z": arrs}
            S.write_empirical(shots, "a1_hw0", {"W01_H0_Z": int(doc["circuits"]["W01_H0_Z"]["k"])})
            src_dir = S.write_source("A1HW0", "W01", lambda cid, rec: "derived/pool/a1_hw0/W01_H0_Z.npy"
                                     if cid == "W01_H0_Z" else rec["sim_file"])
            res = run_checks(shots, labels, ["W01"], src_dir, "A1HW0", False)
            tag = a.out_tag or "A1_HW0"
        res["label"] = "A1 checks (prereg/M1.md §6); ORDER is a reference-consistency check, never coverage"
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / f"{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    finally:
        for d in cleanup:
            shutil.rmtree(d, ignore_errors=True)
    print(json.dumps({k: res[k] for k in ("n_circuits", "threshold_per_circuit", "circuits_failing_between",
                                          "circuits_failing_within", "K3")}, indent=1))


if __name__ == "__main__":
    main()
