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
| `derived/pool/`, `derived/m1src/` | per-job output distributions built from the recorded hardware shots, and the workloads that use them (hardware surrogate, replay, live analysis) |
| `derived/transpiled/` | transpiled circuits and their manifest (durations used by the usage model) |
| `calib/` | published device configuration and calibration snapshots of `ibm_cleveland` used by the generators |
| `qpu/` | job manifests, per-run records, usage ledger and the raw recorded shots (`qpu/raw/<job_id>.npz`) of all QPU runs |
| `results/` | the outputs of every experiment in the paper (`*.json`; `*_versions*.jsonl.gz` hold each answer's version record) |
| `derisk/results/` | the frozen controller configurations used by the runners (`M1_A6_dev.json`, `M1_A7_dev.json`) and the drift diagnostic (`K3_w1_diag.json`) |
| `derisk/` | `selfcheck_headline.py` (Table 3 ratios and intervals), `diag_k3_w1.py` (drift between jobs), `controller_cpu.py` (CPU per round), `demo_w09.py` (running example), `make_techreport_tables.py`, and the report scripts of the near-boundary, scale, budget and drift-efficiency experiments (`rev1_*.py`, `e_drift_e_report.py`, `dev_projneed.py`) |
| `techreport/` | the extended version (`main.pdf`: full proof of the paper's Theorem 4.1 and supplementary results) and its LaTeX sources |
| `paper/figs/make_figs.py` | draws the paper's result figures from `results/` |
| `tests/` | unit tests |

## Environment

Python 3.11 with the pinned packages in `ENVIRONMENT.lock.txt` (key versions: numpy 2.4.6, scipy 1.17.1,
qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, pyyaml 6.0.4, h5py 3.16.0, matplotlib 3.11.2).

```bash
python -m venv .venv
.venv/bin/pip install -r ENVIRONMENT.lock.txt          # Windows: .venv\Scripts\pip
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # Windows: set ... for each
PY=.venv/bin/python                                    # Windows: .venv\Scripts\python
```

Two published baselines run their authors' code, which is not redistributed here. Clone it at the pinned commits:

```bash
git clone https://github.com/marcjermaine-pontiveros/qiskit-shot-planner derived/ext/qiskit-shot-planner
git -C derived/ext/qiskit-shot-planner checkout bf2da1a          # B-PA (shotstop/bpa.py)
git clone https://github.com/GBisi/quantum-incremental-execution derived/ext/quantum-incremental-execution
git -C derived/ext/quantum-incremental-execution checkout e0368ef   # B-Stab (shotstop/baselines.py)
```

All simulations are single-threaded; every random stream is derived from a fixed seed, so re-running an experiment
reproduces the recorded replications exactly. Run times below are single-thread times on an Intel Core i9 (13th/14th
generation) desktop under Windows 11.

## Recompute the paper's numbers and figures (minutes)

```bash
$PY derisk/selfcheck_headline.py   # Table 3 ratios + 95% workload-bootstrap intervals -> results/SELFCHECK_headline.json
$PY derisk/diag_k3_w1.py           # drift between jobs (Section 2.3, Fig. 1)   -> derisk/results/K3_w1_diag.json
$PY derisk/rev1_budget_report.py   # Figure 5 curves from results/REV1_budget.json -> results/REV1_budget_summary.json
$PY derisk/rev1_near_report.py     # Section 7.6 near-boundary ratios -> results/REV1_near_summary.json
$PY derisk/rev1_scale_report.py    # Section 7.6 scale ratios, maxima, CPU, memory -> results/REV1_scale_summary.json
$PY derisk/e_drift_e_report.py     # efficiency under drift (Section 7.2) -> results/E_DRIFT_E_summary.json
$PY paper/figs/make_figs.py        # Figures 1 and 3-6 -> paper/figs/*.pdf (Figure 2 is a diagram)
$PY derisk/demo_w09.py             # running example W09 (Section 5.2)         -> results/DEMO_W09.json
$PY derisk/controller_cpu.py       # CPU per round (Section 6)                  -> results/SELFCHECK_controller_cpu.json
```

`results/CONF_A6bX2.json` (the tight-split row of Table 3) carries its own interval, computed by its runner.

## Re-run the experiments

Each runner writes into `results/` and refuses to overwrite an earlier run. To re-run one from scratch, move its result
file **and** its version log (`results/<NAME>_versions*.jsonl.gz`, where present) out of `results/` first.

| Paper item | Command | Output | Single-thread time |
|---|---|---|---|
| QPU time, cohort W21–W38 (Table 3) | `$PY shotstop/m1_conf_a6.py run` | `results/CONF_A6.json` | ~6 h |
| QPU time and budget curve, cohort W39–W56 (Table 3, Figure 5) | see the note below | `results/CONF_A6b*.json` | ~16 h |
| Published and shared-batching baselines, W39–W56 (Table 3) | `$PY shotstop/m1_conf_a6x.py` | `results/CONF_A6bX.json` | ~20 min |
| Pontiveros–Adorna planner, β = 2 with the tight multi-term split, W39–W56 (Table 3) | `$PY shotstop/m1_conf_a6x2.py` (pairs with `results/CONF_A6bX.json`) | `results/CONF_A6bX2.json` | ~2 min |
| Rounds vs QPU time, cohort W57–W74 (Figure 4) | `$PY shotstop/m1_conf_r.py run`, then `summary` | `results/CONF_R*.json` | ~1.1 h |
| Sensitivity to tolerance, error level and sharing (Figure 6) | `$PY shotstop/m1_sens.py run`, then `summary` | `results/SENS*.json` | ~1 h |
| Correctness under drift, SHOTSTOP as presented and B-Indep (Figure 3, blue) | `$PY shotstop/drift_eval.py hwF`, `synF` | `results/E_DRIFT_{hw,syn}_frozen.json` | ~4 h |
| Correctness under drift, predecessor (Figure 3, orange); fresh cohort | `$PY shotstop/drift_eval.py hw`, `syn`, `synf` | `results/E_DRIFT_{hw,syn,synf}.json` | ~3 h |
| Replay on recorded hardware shots (Section 7.2) | `$PY shotstop/hw_ref.py` | `results/HW_REF.json` | minutes |
| Equal-distribution and within-job tests, 18 of 27 circuits (Section 2.3) | `$PY shotstop/a1_checks.py --window 1` | `results/A1_A1w1.json` | minutes |
| Usage model fit (Section 6) | `$PY shotstop/costmodel.py` | `results/costmodel_hw0.json` | seconds |
| Live runs: analysis of the recorded runs (Table 4) | `$PY live/hw2_analyze.py` | `results/HW2_LIVE.json` | seconds |
| Efficiency under drift, B-Share and B-Fix (Table drift-eff) | `$PY shotstop/drift_eval.py hwE`, `synE`, then `$PY derisk/e_drift_e_report.py` | `results/E_DRIFT_{hw,syn}_eff.json`, `results/E_DRIFT_E_summary.json` | hours |
| Near-threshold and near-tie queries (Section 7.6) | `$PY shotstop/rev1_exp.py near`, `neartie`, then `$PY derisk/rev1_near_report.py` | `results/REV1_near*.json` | ~0.5 h + ~10 min |
| Larger workloads (Section 7.6) | `$PY shotstop/rev1_exp.py scale`, `$PY shotstop/rev1_t8b.py rounds`, then `$PY derisk/rev1_scale_report.py` | `results/REV1_scale*.json` | hours |
| Shot parity at scale on development workloads (Section 7.6) | `$PY shotstop/rev1_t8b.py margin`, `$PY derisk/dev_projneed.py`, then `$PY derisk/rev1_t8b_report.py` | `results/REV1_T8b_*.json`, `results/DEV_projneed.json` | ~1 h |
| Budget curve with B-Share and without the budget rule (Figure 5) | `$PY shotstop/rev1_exp.py budget`, then `$PY derisk/rev1_budget_report.py` | `results/REV1_budget*.json` | ~1.5 h |
| Extended version tables | `$PY derisk/make_techreport_tables.py`, then `pdflatex main.tex` twice in `techreport/` | `techreport/supp_body.tex`, `techreport/main.pdf` | seconds |

**Budget experiment (W39–W56).** The budgets are anchored on per-query stopping's measured need, frozen before any
budgeted run. `$PY shotstop/m1_conf_a6b.py calibrate` writes `results/CONF_A6b_anchors.json` (move the shipped file
away first); `evaluate` runs only when that anchors file is committed and unchanged in the git working tree
(`git add results/CONF_A6b_anchors.json && git commit`), so that the anchors cannot change after budgeted results are
seen; `summary` then writes the hypotheses, intervals and curves read by `paper/figs/make_figs.py`.

**New live runs** need an IBM Quantum account saved with `QiskitRuntimeService.save_account` (the token stays in
`~/.qiskit`) and a cost estimate: `live/run_hw2.py` takes `--estimate-sha` (sha256 of the estimate file
`qpu/HW2_estimate.md` that you write) and `--cap` (QPU seconds); it skips run identifiers that already exist in
`qpu/HW2_runs/`. The recorded runs need neither.

**Workload regeneration** (`shotstop/build_fresh_*.py`, `shotstop/d2a_build.py`) is not needed to re-run the
experiments. It needs the HamLib `tfim.zip` and `heis.zip` archives (HamLib, Sawaya et al., Quantum 2024,
https://portal.nersc.gov/cfs/m888/dcamps/hamlib/) extracted in `workloads/downloads/` (checked against
`workloads/downloads/SHA256SUMS`) and a saved IBM Quantum account, because the generator reads the device's
configuration; the snapshots used for the paper are in `calib/`.

## Integrity checks

The `summary` commands refuse to run when the code fingerprint stored in a result file differs from the current code.
The fingerprints in the shipped result files were computed on the development tree in which the experiments ran; in
this repository the comments of some source files differ, so the shipped files are best checked with
`derisk/selfcheck_headline.py` (which recomputes the statistics from the raw replications without the fingerprint
check) or by re-running an experiment from scratch, which reproduces its recorded replications. Comments in the code
refer to the study's preregistration (`prereg/M1.md`), which fixed every confirmatory experiment before it ran; that
document is not part of this repository.

## Licence

Code: MIT (`LICENSE`). Data (`workloads/`, `derived/`, `calib/`, `qpu/`, `results/`): CC BY 4.0
(`LICENSE-DATA`). HamLib-derived Hamiltonian terms in `workloads/` follow HamLib's terms (cite the HamLib paper).
