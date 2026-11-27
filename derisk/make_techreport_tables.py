"""Supplementary tables of the extended version (techreport/supp_body.tex) from committed result files only.

    .venv/Scripts/python.exe -X utf8 derisk/make_techreport_tables.py
Reads results/E_DRIFT_hw_frozen.json, E_DRIFT_hw.json, E_DRIFT_syn_frozen.json, E_DRIFT_syn.json, CONF_A6.json,
SENS_summary.json.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"


def load(name):
    return json.loads((R / name).read_text())


def drift_hw():
    hf, hw = load("E_DRIFT_hw_frozen.json")["cells"], load("E_DRIFT_hw.json")["cells"]
    rows = []
    for w in ["W04", "W06", "W09", "W12"]:
        for m in ["abrupt", "gradual", "adapted"]:
            k = f"{w}|{m}|"
            rows.append(f"{w} & {m} & {hf[k + 'A-NOTERM-A6']['misses']} & {hf[k + 'B-INDEP-A6']['misses']} & "
                        f"{hw[k + 'SHOTSTOP']['misses']} & {hw[k + 'A-NOTERM-R1']['misses']} \\\\")
    return "\n".join([
        "\\subsection{Drift experiment, hardware surrogate}",
        "Misses out of 300 runs per setting (simulation with exact targets). SHOTSTOP and \\textsc{B-Indep} use the "
        "presented controller; the two predecessor columns use the predecessor's sequences with and without its final "
        "fixed-sample stage.",
        "", "\\begin{center}\\small", "\\begin{tabular}{llcccc}", "\\toprule",
        "workload & drift & SHOTSTOP & \\textsc{B-Indep} & predecessor & predecessor, no final stage \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{center}", ""])


def drift_syn():
    sf, sy = load("E_DRIFT_syn_frozen.json")["cells"], load("E_DRIFT_syn.json")["cells"]
    wids = sorted({k.split("|")[0] for k in sf})
    rows = []
    for w in wids:
        a = [sf[f"{w}|{m}|A-NOTERM-A6"]["misses"] for m in ["abrupt", "gradual", "adapted"]]
        b = [sy[f"{w}|{m}|A-NOTERM-R1"]["misses"] for m in ["abrupt", "gradual", "adapted"]]
        rows.append(f"{w} & {a[0]} / {a[1]} / {a[2]} & {b[0]} / {b[1]} / {b[2]} \\\\")
    return "\n".join([
        "\\subsection{Drift experiment, synthetic drift on the development workloads}",
        "Misses out of 100 runs per setting, for abrupt / gradual / adapted drift.",
        "", "\\begin{center}\\small", "\\begin{tabular}{lcc}", "\\toprule",
        "workload & SHOTSTOP & predecessor's sequences, no final stage \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{center}", ""])


def time_per_workload():
    a6 = load("CONF_A6.json")["per_wid"]
    rows = []
    for w in sorted(a6, key=lambda s: int(s[1:])):
        r = a6[w]
        ss = np.asarray(r["times"]["SHOTSTOP-A6"], float)
        fx = float(np.median(r["B-FIX"] / ss))
        ind = float(np.median(np.asarray(r["times"]["B-INDEP-A6"], float) / ss))
        two = float(np.median(np.asarray(r["times"]["B-2STAGE-A5"], float) / ss))
        rows.append(f"{w} & {float(np.median(ss)):.0f} & {fx:.2f} & {ind:.2f} & {two:.2f} \\\\")
    return "\n".join([
        "\\subsection{QPU time per workload, cohort W21--W38}",
        "SHOTSTOP's median modelled QPU time and the per-workload median paired ratios of each baseline to SHOTSTOP "
        "(200 runs per workload, simulation).",
        "", "\\begin{center}\\small", "\\begin{tabular}{lcccc}", "\\toprule",
        "workload & SHOTSTOP (s) & \\textsc{B-Fix} & \\textsc{B-Indep} & \\textsc{B-2stage} \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{center}", ""])


def sens():
    c = load("SENS_summary.json")["cells"]
    names = {"base": "base", "s0.5": "tolerances $\\times$0.5", "s2": "tolerances $\\times$2",
             "a0.01": "$\\alpha=0.01$", "a0.10": "$\\alpha=0.10$", "f0.5": "half of the queries",
             "f0.25": "a quarter of the queries"}
    rows = []
    for k in ["base", "s0.5", "s2", "a0.01", "a0.10", "f0.5", "f0.25"]:
        v = c[k]
        cells = []
        for p in ["B-FIX", "B-2STAGE-A5", "B-INDEP-A6", "B-SHARE-A6"]:
            lo, hi = v[p]["ci95"]
            cells.append(f"{v[p]['time_ratio_median18']:.2f} [{lo:.2f}, {hi:.2f}]")
        rows.append(f"{names[k]} & {v['ss_time_median18_s']:.1f} & " + " & ".join(cells) + " \\\\")
    return "\n".join([
        "\\subsection{Sensitivity}",
        "Median over 18 workloads (W21--W38) of the per-workload median paired QPU-time ratio to SHOTSTOP, with 95\\% "
        "workload-bootstrap intervals (20 runs per workload and setting, simulation).",
        "", "\\begin{center}\\small", "\\begin{tabular}{lccccc}", "\\toprule",
        "setting & SHOTSTOP (s) & \\textsc{B-Fix} & \\textsc{B-2stage} & \\textsc{B-Indep} & \\textsc{B-Share} \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{center}", ""])


def main():
    body = "\n".join([drift_hw(), drift_syn(), time_per_workload(), sens()])
    (ROOT / "techreport" / "supp_body.tex").write_text(body, encoding="utf-8")
    print("wrote techreport/supp_body.tex")


if __name__ == "__main__":
    main()
