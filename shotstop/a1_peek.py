"""HW0 A1 peek (PREREG amendment 10): homogeneity across jobs and within-job serial dependence, W01_H0_Z."""
import json, math, pathlib, sys
import numpy as np
from scipy import stats
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import yaml  # noqa: E402
from shotstop import workload as WL  # noqa: E402
ROOT = pathlib.Path(__file__).resolve().parents[1]
man = json.loads((ROOT / "qpu" / "HW0_manifest.json").read_text())
doc = yaml.safe_load((ROOT / "workloads" / "candidates" / "W01.yaml").read_text())
terms = [(float(a), int(b)) for a, b in doc["circuits"]["W01_H0_Z"]["scores"]["Z_sum"]["terms"]]
score, lo, hi = WL.score_vector("pauli_sum", 8, terms=terms)
jobs = []
for lab in ["A2", "A3", "A4"]:
    r = man["jobs"][lab]
    bits = np.load(ROOT / r["raw_file"])["pub0"]
    idx = np.array([int(b, 2) for b in bits])  # qubit 0 = least significant bit
    jobs.append(idx)
res = {"jobs": ["A2", "A3", "A4"], "n_per_job": [len(j) for j in jobs]}
cells = np.array([np.bincount(j & 3, minlength=4) for j in jobs])
chi = stats.chi2_contingency(cells)
res["marg01_counts"] = cells.tolist(); res["marg01_chi2_p"] = float(chi.pvalue)
vals = np.unique(score)
tab = np.array([[np.sum(score[j] == v) for v in vals] for j in jobs])
tab = tab[:, tab.sum(0) > 0]
chi2 = stats.chi2_contingency(tab)
res["zsum_chi2_p"] = float(chi2.pvalue)
res["zsum_means"] = [float(score[j].mean()) for j in jobs]
lag, runs = [], []
for j in jobs:
    x = score[j]; x = x - x.mean()
    r1 = float((x[:-1] * x[1:]).sum() / (x * x).sum())
    lag.append({"rho1": r1, "bound": 3 / math.sqrt(len(x)), "flag": abs(r1) > 3 / math.sqrt(len(x))})
    b = (j & 1).astype(int); n1, n0 = b.sum(), len(b) - b.sum()
    R = 1 + np.sum(b[1:] != b[:-1]); mu = 2 * n1 * n0 / len(b) + 1
    var = 2 * n1 * n0 * (2 * n1 * n0 - len(b)) / (len(b) ** 2 * (len(b) - 1))
    z = (R - mu) / math.sqrt(var); runs.append({"z": float(z), "p": float(2 * stats.norm.sf(abs(z)))})
res["lag1"] = lag; res["runs_q0"] = runs
res["H3b_holds"] = bool(res["marg01_chi2_p"] >= 0.01 and res["zsum_chi2_p"] >= 0.01 and not any(l["flag"] for l in lag) and all(r["p"] >= 0.01 for r in runs))
(ROOT / "derisk" / "results" / "HW0_a1_peek.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
