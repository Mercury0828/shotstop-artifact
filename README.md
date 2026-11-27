# SHOTSTOP — code and data

Code and data for the paper *SHOTSTOP: Jointly Valid Answers to Many Aggregate Queries over Drifting Cloud Quantum
Samplers* (PVLDB research track submission). SHOTSTOP answers a workload of aggregate queries (weighted sums of Pauli
expectations, marginals, top-k outcomes, threshold tests) over several quantum circuits by sampling a cloud QPU. Shots
of a circuit are shared by every query that reads it, each query stops when its own answer rule certifies it, and the
answers are jointly valid for the shots they used even when the device drifts between jobs.

Everything needed to recompute every number and figure of the paper from the recorded data is here, together with the
code that produced those data and the recorded shots from the IBM device.

## Layout

| Path | Content |
|---|---|
| `shotstop/` | the engine (`engine.py`, `workload.py`), confidence sequences (`cs.py`, `ueb.py`), the controller and packer (`amend_a5.py`, `costmodel.py`), baselines (`baselines.py`, `bpa.py`), hardware driver (`hw.py`), workload generators (`build_fresh_*.py`, `d2a_build.py`, `circuits.py`) and one runner per experiment (`m1_*.py`, `drift_eval.py`, `hw_ref.py`) |
| `live/` | live runs on `ibm_cleveland` (`hw_live.py`, `run_hw2.py`) and their analysis (`hw2_analyze.py`) |
| `workloads/m1/` | the workloads (W01–W74): circuits, score definitions, queries and targets |
| `derived/sim/` | exact output distribution of every simulated circuit (`.npy`, 2^k probabilities); the simulation truth |
| `derived/transpiled/` | transpiled circuits and their manifest (durations used by the usage model) |
| `calib/` | published device configuration and calibration snapshots of `ibm_cleveland` used by the generators |
| `qpu/` | job manifests, per-run records, usage ledger and the raw recorded shots (`qpu/raw/<job_id>.npz`) of all QPU runs |
| `results/` | the outputs of every experiment in the paper (`*.json`; `*_versions*.jsonl.gz` hold each answer's version record) |
| `derisk/selfcheck_headline.py` | recomputes the paper's QPU-time ratios and their workload-bootstrap intervals from the per-replication records |
| `paper/figs/make_figs.py` | draws the paper's result figures from `results/` |
| `tests/` | unit tests |

## Environment

Python 3.11 with the pinned packages in `ENVIRONMENT.lock.txt` (key versions: numpy 2.4.6, scipy 1.17.1,
qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, pyyaml 6.0.4, h5py 3.16.0, matplotlib 3.11.2).

```bash
python -m venv .venv && .venv/bin/pip install -r ENVIRONMENT.lock.txt     # Windows: .venv\Scripts\pip
```

All simulations are single-threaded (`OMP_NUM_THREADS=1`); every random stream is derived from a fixed seed, so
re-running an experiment reproduces the recorded replications exactly.

## Recompute the paper's numbers and figures (minutes)

```bash
python derisk/selfcheck_headline.py        # Table 2 ratios + 95% workload-bootstrap intervals -> results/SELFCHECK_headline.json
python paper/figs/make_figs.py             # figures -> paper/figs/*.pdf
```

## Re-run the experiments

Each runner is resumable per workload and records a fingerprint of the code and its inputs. To re-run one from
scratch, move its result file out of `results/` first.

| Paper item | Command | Output | Single-thread time |
|---|---|---|---|
| QPU time, cohort W21–W38 (Table 2) | `python shotstop/m1_conf_a6.py run` | `results/CONF_A6.json` | ~6 h |
| QPU time and budget curve, cohort W39–W56 (Table 2, budget figure) | `python shotstop/m1_conf_a6b.py calibrate`, then `evaluate` | `results/CONF_A6b*.json` | ~16 h |
| Published and shared-batching baselines, W39–W56 (Table 2) | `python shotstop/m1_conf_a6x.py` | `results/CONF_A6bX.json` | several hours |
| Rounds vs QPU time, cohort W57–W74 (rounds figure) | `python shotstop/m1_conf_r.py run`, then `summary` | `results/CONF_R*.json` | ~1.1 h |
| Sensitivity to tolerance, error level and sharing | `python shotstop/m1_sens.py run`, then `summary` | `results/SENS*.json` | ~1 h |
| Correctness under drift, SHOTSTOP as presented and B-Indep (drift figure, blue) | `python shotstop/drift_eval.py hwF`, `synF` | `results/E_DRIFT_{hw,syn}_frozen.json` | ~4 h |
| Correctness under drift, predecessor (drift figure, orange); fresh cohort | `python shotstop/drift_eval.py hw`, `syn`, `synf` | `results/E_DRIFT_{hw,syn,synf}.json` | ~3 h |
| Replay on recorded hardware shots | `python shotstop/hw_ref.py` | `results/HW_REF.json` | minutes |
| Drift between jobs on the device | `python derisk/diag_k3_w1.py` | `derisk/results/K3_w1_diag.json` | minutes |
| Extended version (full proof of Theorem 1, supplementary tables) | `python derisk/make_techreport_tables.py` for the tables | `techreport/main.pdf` | seconds |
| Usage model fit | `python shotstop/costmodel.py` | `results/costmodel_hw0.json` | seconds |
| Live runs: analysis of the recorded runs | `python live/hw2_analyze.py` | `results/HW2_LIVE.json` | seconds |
| Live runs: new runs (needs an IBM Quantum account) | `python live/run_hw2.py` | `qpu/HW2_runs/*.json` | QPU time |

Hardware-derived distributions (`derived/pool/`) are rebuilt on first use from the raw shots in `qpu/raw/`.
Regenerating the workloads themselves (`shotstop/build_fresh_*.py`) needs the HamLib `tfim.zip` and `heis.zip`
archives (HamLib, Sawaya et al., Quantum 2024, https://portal.nersc.gov/cfs/m888/dcamps/hamlib/) in
`workloads/downloads/`, checked against `workloads/downloads/SHA256SUMS`; it is not needed to re-run the experiments.

## Integrity checks

The `summary` commands refuse to run when the code fingerprint stored in a result file differs from the current code.
The fingerprints in the shipped result files were computed on the development tree in which the experiments ran; in
this repository the comments of some source files differ, so the shipped files are best checked with
`derisk/selfcheck_headline.py` (which recomputes the statistics from the raw replications without the fingerprint
check) or by re-running an experiment from scratch, which reproduces its recorded replications.

## Licence

Code: MIT (`LICENSE`). Data (`workloads/`, `derived/`, `calib/`, `qpu/`, `results/`): CC BY 4.0
(`LICENSE-DATA`). HamLib-derived Hamiltonian terms in `workloads/` follow HamLib's terms (cite the HamLib paper).
