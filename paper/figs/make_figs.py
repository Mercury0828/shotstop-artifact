"""Paper figures from committed result files (no simulation here).

    .venv/Scripts/python.exe -X utf8 paper/figs/make_figs.py
Writes paper/figs/fig_motivation.pdf, fig_drift.pdf, fig_budget.pdf and fig_rounds.pdf.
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
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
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
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), gridspec_kw={"width_ratios": [1.4, 1]})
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
    ax.set_title("(a) hardware surrogate, four workloads (300 runs each)", fontsize=7.5, color=INK, loc="left")
    style(ax)
    leg = ax.legend(fontsize=7, frameon=True, loc="upper left", ncol=1, framealpha=1, borderpad=0.2)
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_facecolor("white")
    leg.set_zorder(5)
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
    rv = json.loads((ROOT / "results" / "REV1_budget_summary.json").read_text())["levels"]  # REV-1 T9 (same reps)
    betas = [str(round(0.1 * k, 1)) for k in range(1, 11)]
    b = np.array([float(x) for x in betas])
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    for w, cur in s["curves"].items():
        ax.plot(b, [cur[x]["F_in"] for x in betas], color=INK2, linewidth=0.6, alpha=0.35)
        ax.plot(b, [cur[x]["F_ss"] for x in betas], color=BLUE, linewidth=0.7, alpha=0.4)
    fc = s["family_balanced_curve"]
    ax.plot(b, [fc[x]["F_in"] for x in betas], color=INK2, linewidth=1.6, marker="v", markersize=3.5, label="B-Indep")
    ax.plot(b, [rv[x]["frac_ss_noselect"] for x in betas], color=AQUA, linewidth=1.6, marker="s", markersize=3,
            linestyle=(0, (3, 1.5)), label="SHOTSTOP, no budget rule")
    ax.plot(b, [rv[x]["frac_share"] for x in betas], color=ORANGE, linewidth=1.6, marker="P", markersize=3.5,
            label="B-Share")
    ax.plot(b, [fc[x]["F_ss"] for x in betas], color=BLUE, linewidth=2, marker="o", markersize=3.5, label="SHOTSTOP")
    ax.axvline(0.5, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.text(0.49, 1.035, "half of B-Indep's need", color=INK2, fontsize=7, ha="right", va="bottom")
    ax.set_xlabel("QPU budget / B-Indep's calibrated completion time")
    ax.set_ylabel("certified fraction of queries")
    ax.set_ylim(0, 1.12)
    ax.set_xlim(0.05, 1.03)
    style(ax)
    ax.grid(False)
    ax.legend(fontsize=6.3, frameon=False, loc="lower right", bbox_to_anchor=(1.02, -0.03), handlelength=2.0,
              labelspacing=0.12, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig_budget.pdf")


def fig_rounds():
    """Time vs rounds on the sealed CONF-R cohort W57-W74 (aggregate medians over workloads)."""
    s = json.loads((ROOT / "results" / "CONF_R_summary.json").read_text())["secondary"]
    t, r = s["time_ratio_median18"], s["rounds_median18"]
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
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


def fig_motivation():
    """Fig. 1: one BV circuit's answer on five ibm_cleveland jobs inside one calibration window (K3 diagnosis)."""
    d = json.loads((ROOT / "derisk" / "results" / "K3_w1_diag.json").read_text())
    q = next(x for x in d["per_wid"]["W09_reg"]["queries"] if x["qid"] == "W09_bv2_topk")
    top = [v[0] for v in q["per_job_value"]]
    sec = [v[1] for v in q["per_job_value"]]
    pool_top, pool_sec = q["pooled_value"][0], q["pooled_value"][1]
    # REV-1 (review V.1, panel R1): the deviation is stated in the tolerance of the Mean query that estimates this
    # probability (W09_bv2_psec, eps = 0.02), as in the text; not in the TopK query's gamma
    qm = next(x for x in d["per_wid"]["W09_reg"]["queries"] if x["qid"] == "W09_bv2_psec")
    assert abs(qm["pooled_value"][0] - pool_top) < 1e-9
    gam = qm["tol"]
    times = ["03:08", "06:10", "13:19", "15:00", "21:51"]  # execution times (UTC), derisk/results/K3_w1.md
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(3.33, 1.75))
    ax.axhline(pool_top, color=BLUE, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.axhline(pool_sec, color=ORANGE, linewidth=0.7, linestyle=(0, (1, 1.5)))
    ax.plot(x, top, color=BLUE, marker="o", markersize=4, linewidth=1.2, label="most likely outcome (the secret)")
    ax.plot(x, sec, color=ORANGE, marker="v", markersize=4, linewidth=1.2, linestyle=(0, (4, 1.5)),
            label="second most likely outcome")
    ax.plot([], [], color=INK2, linewidth=0.7, linestyle=(0, (3, 2)), label="same, all five jobs pooled")
    j = int(np.argmax([abs(t - pool_top) for t in top]))
    ax.annotate("", xy=(j, top[j] + 0.025), xytext=(j, pool_top),
                arrowprops=dict(arrowstyle="<->", color=INK2, linewidth=0.6, shrinkA=0, shrinkB=0))
    ax.text(j + 0.50, 0.40, f"{abs(top[j] - pool_top) / gam:.1f}× the\ntolerance ε", fontsize=7, color=INK,
            ha="center", va="center")
    ax.set_xticks(x, [f"job {i + 1}\n{t}" for i, t in enumerate(times)], fontsize=7)
    ax.set_xlim(-0.3, 4.4)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("probability")
    style(ax)
    ax.grid(False)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(-0.02, 0.47), handlelength=2.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_motivation.pdf")


def fig_sens():
    """Sensitivity (SENS, simulation, W21-W38): time ratio vs SHOTSTOP when tolerances scale and when queries are removed."""
    c = json.loads((ROOT / "results" / "SENS_summary.json").read_text())["cells"]
    pols = [("B-FIX", INK2, "s", "fixed-sample", (0, ()), 0.90), ("B-2STAGE-A5", ORANGE, "^", "two-stage", (0, (4, 1.5)), 0.965),
            ("B-INDEP-A6", BLUE, "o", "per-query stopping", (0, (1, 1)), 1.035),
            ("B-SHARE-A6", "#1baf7a", "D", "shared doubling", (0, (5, 1, 1, 1)), 1.10)]
    panels = [(["s0.5", "base", "s2"], [0.5, 1, 2], "tolerance scale", "(a) looser tolerances"),
              (["f0.25", "f0.5", "base"], [0.25, 0.5, 1], "fraction of queries kept", "(b) fewer queries")]
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.75), sharey=True)
    for ax, (cells, xs, xl, title) in zip(axes, panels):
        for p, col, mk, lab, ls, dx in pols:
            y = np.array([c[k][p]["time_ratio_median18"] for k in cells])
            lo = np.array([c[k][p]["ci95"][0] for k in cells])
            hi = np.array([c[k][p]["ci95"][1] for k in cells])
            xx = [x * dx for x in xs]  # small dodge so coincident medians stay visible
            ax.errorbar(xx, y, yerr=[y - lo, hi - y], color=col, marker=mk, markersize=3.5, linewidth=1.0,
                        linestyle=ls, elinewidth=0.6, capsize=1.5, capthick=0.6, label=lab)
        ax.axhline(1.0, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()
        ax.set_xlabel(xl, fontsize=7)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        ax.set_yscale("log")
        style(ax)
        ax.grid(False)
    axes[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0].set_ylabel("QPU time / SHOTSTOP")
    axes[0].set_ylim(0.8, 26)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.83))
    fig.savefig(OUT / "fig_sens.pdf")


if __name__ == "__main__":
    fig_sens()
    fig_motivation()
    fig_drift()
    fig_budget()
    fig_rounds()
    print("ok")
