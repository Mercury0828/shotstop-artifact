"""Paper figures from committed result files (no simulation here).

    .venv/Scripts/python.exe -X utf8 paper/figs/make_figs.py
Writes paper/figs/fig_drift.pdf, fig_budget.pdf and fig_rounds.pdf.
Palette: validated categorical slots 1-3 (blue #2a78d6, orange #eb6834, aqua #1baf7a; all-pairs CVD-safe);
text in neutral ink; one y-axis per panel.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figs"
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "font.family": "serif", "pdf.fonttype": 42})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_drift():
    # SHOTSTOP and B-Indep: the frozen controller (E-DRIFT-F, cap 4); predecessor rows: E-DRIFT (unchanged config)
    hw = json.loads((ROOT / "results" / "E_DRIFT_hw.json").read_text())["cells"]
    syn = json.loads((ROOT / "results" / "E_DRIFT_syn.json").read_text())["cells"]
    hwf = json.loads((ROOT / "results" / "E_DRIFT_hw_frozen.json").read_text())["cells"]
    synf = json.loads((ROOT / "results" / "E_DRIFT_syn_frozen.json").read_text())["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    wids, modes = ["W04", "W06", "W09", "W12"], ["abrupt", "gradual", "adapted"]
    x = np.arange(len(wids) * len(modes))
    pols = [("A-NOTERM-A6", BLUE, "o", "SHOTSTOP"),
            ("B-INDEP-A6", BLUE, "s", "B-Indep (same sequences)"),
            ("SHOTSTOP", ORANGE, "^", "predecessor (λ-weighted, intersected, final stage)"),
            ("A-NOTERM-R1", ORANGE, "v", "predecessor sequences, no final stage")]
    for k, (p, col, mk, lab) in enumerate(pols):
        src = hwf if p in ("A-NOTERM-A6", "B-INDEP-A6") else hw
        y = [src[f"{w}|{m}|{p}"]["miss_rate"] for w in wids for m in modes]
        ax.scatter(x + (k - 1.5) * 0.14, y, s=14, color=col, marker=mk, label=lab, edgecolors="#fcfcfb",
                   linewidths=0.4, zorder=3)
    ax.axhline(0.05, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.text(len(x) - 0.4, 0.07, "α = 0.05", ha="right", va="bottom", color=INK2, fontsize=7)
    ax.set_xticks(x, [f"{w}\n{m[:3]}" for w in wids for m in modes], fontsize=7)
    ax.set_ylabel("joint miss rate (300 runs)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("(a) surrogate from HW1 per-job distributions", fontsize=7.5, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
    ax = axes[1]
    for j, m in enumerate(modes):
        a6 = [c["miss_rate"] for k, c in synf.items() if f"|{m}|A-NOTERM-A6" in k]
        r1 = [c["miss_rate"] for k, c in syn.items() if f"|{m}|A-NOTERM-R1" in k]
        jit = np.linspace(-0.12, 0.12, len(a6))
        ax.scatter(j - 0.18 + jit, a6, s=9, color=BLUE, marker="o", edgecolors="#fcfcfb", linewidths=0.4, zorder=3,
                   label="SHOTSTOP" if j == 0 else None)
        ax.scatter(j + 0.18 + jit, r1, s=9, color=ORANGE, marker="v", edgecolors="#fcfcfb", linewidths=0.4,
                   zorder=3, label="predecessor sequences" if j == 0 else None)
    ax.axhline(0.05, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_xticks(range(3), modes)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("(b) synthetic drift, 16 workloads (100 runs each)", fontsize=7.5, color=INK, loc="left")
    style(ax)  # same markers as panel (a); one legend for both panels
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig_drift.pdf")


def fig_budget():
    s = json.loads((ROOT / "results" / "CONF_A6b.json").read_text())["summary"]
    betas = [str(round(0.1 * k, 1)) for k in range(1, 11)]
    b = np.array([float(x) for x in betas])
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for w, cur in s["curves"].items():
        ax.plot(b, [cur[x]["F_in"] for x in betas], color=ORANGE, linewidth=0.7, alpha=0.5)
        ax.plot(b, [cur[x]["F_ss"] for x in betas], color=BLUE, linewidth=0.7, alpha=0.5)
    fc = s["family_balanced_curve"]
    ax.plot(b, [fc[x]["F_in"] for x in betas], color=ORANGE, linewidth=2, marker="v", markersize=4, label="B-Indep")
    ax.plot(b, [fc[x]["F_ss"] for x in betas], color=BLUE, linewidth=2, marker="o", markersize=4, label="SHOTSTOP")
    ax.axvline(0.5, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.text(0.48, 0.05, "H-c′ budget", color=INK2, fontsize=7, ha="right")
    ax.set_xlabel("QPU budget / B-INDEP's calibrated completion time")
    ax.set_ylabel("certified fraction of queries")
    ax.set_ylim(0, 1.04)
    ax.set_xlim(0.05, 1.03)
    style(ax)
    ax.grid(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig_budget.pdf")


def fig_rounds():
    """Time vs rounds on the sealed CONF-R cohort W57-W74 (aggregate medians over workloads)."""
    s = json.loads((ROOT / "results" / "CONF_R_summary.json").read_text())["secondary"]
    t, r = s["time_ratio_median18"], s["rounds_median18"]
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    geo = [p for p in t if p.startswith("B-GEO")]
    mk = {"512": "^", "2048": "s", "8192": "D"}
    # dodge coincident points (same median rounds, time within 2%) horizontally so both markers stay visible
    xs = {p: float(r[p]) for p in geo + ["B-SHARE-A6"]}
    pts = sorted(xs, key=lambda p: (xs[p], t[p]))
    for a, b in zip(pts, pts[1:]):
        if xs[a] == r[b] and abs(np.log(t[a] / t[b])) < 0.02:
            xs[a], xs[b] = r[a] * 0.95, r[b] * 1.05
    for pil in ("512", "2048", "8192"):
        ps = [p for p in geo if p.endswith(f"-p{pil}")]
        ax.scatter([xs[p] for p in ps], [t[p] for p in ps], s=13, color=ORANGE, marker=mk[pil], alpha=0.85,
                   edgecolors="#fcfcfb", linewidths=0.4, zorder=3, label=f"blind growth, pilot {pil}")
    ax.scatter([r["B-SHARE-A6"]], [t["B-SHARE-A6"]], s=22, color=ORANGE, marker="P", edgecolors="#fcfcfb",
               linewidths=0.4, zorder=3, label="shared doubling (B-Share)")
    oth = [("B-INDEP-A6", r["B-INDEP-A6"], "B-Indep"), ("B-INDEP-A6", s["indep_rounds_concurrent_median18"],
           "B-Indep, concurrent"), ("B-2STAGE-A5", r["B-2STAGE-A5"], "B-2stage"), ("B-FIX", r["B-FIX"], "B-Fix")]
    for p, rr, lab in oth:
        ax.scatter([rr], [t[p]], s=16, color=INK2, marker="o", edgecolors="#fcfcfb", linewidths=0.4, zorder=3)
        off, ha = {"B-2STAGE-A5": ((-6, -2), "right"), "B-INDEP-A6": ((4, 2), "left")}.get(p, ((4, 2), "left"))
        if lab == "B-Indep, concurrent":
            off, ha = (5, -11), "left"
        ax.annotate(lab, (rr, t[p]), xytext=off, textcoords="offset points", fontsize=7, color=INK2, ha=ha)
    ax.scatter([s["ss_rounds_median18"]], [1.0], s=60, color=BLUE, marker="*", edgecolors="#fcfcfb",
               linewidths=0.4, zorder=4, label="SHOTSTOP")
    ax.annotate("SHOTSTOP", (s["ss_rounds_median18"], 1.0), xytext=(-7, 0), textcoords="offset points",
                fontsize=7, color=INK, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 40], ["1", "2", "3", "5", "10", "20", "40"])
    ax.set_yticks([1, 1.5, 2, 3, 5, 10], ["1", "1.5", "2", "3", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("adaptive rounds (median)")
    ax.set_ylabel("QPU time / SHOTSTOP's")
    ax.set_ylim(0.8, 13)
    ax.set_xlim(0.8, 60)
    style(ax)
    ax.grid(False)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig_rounds.pdf")


if __name__ == "__main__":
    fig_drift()
    fig_budget()
    fig_rounds()
    print("ok")
