"""Draw every figure of the paper from the files in results/.

Usage: python code/make_figures.py results figures
Fonts: Times New Roman when installed, otherwise the metric-compatible TeX Gyre Termes.
Each figure is written as a 600 dpi PNG and a PDF.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

for path in font_manager.findSystemFonts() + [
        "/usr/share/texmf/fonts/opentype/public/tex-gyre/" + f"texgyretermes-{s}.otf"
        for s in ("regular", "bold", "italic", "bolditalic")]:
    if ("termes" in path.lower() or "times" in path.lower()) and os.path.exists(path):
        font_manager.fontManager.addfont(path)
AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif") if f in AVAILABLE)

plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.2, "lines.markersize": 4.5, "xtick.direction": "out",
    "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

BLUE, ORANGE, GREEN, GREY, BLACK = "#0072B2", "#D55E00", "#009E73", "#7F7F7F", "#1A1A1A"
STYLE = {  # colour, marker, line style
    "Proposed": (BLUE, "o", "-"), "Calibrated": (ORANGE, "s", "--"), "Raw GBM": (GREEN, "^", "-."),
    "Elevation logistic": (GREY, "D", ":"), "Station rate": (BLACK, "v", (0, (3, 1, 1, 1))),
}
NAMES = {"Proposed": "Shared factor (proposed)", "Calibrated": "Calibrated, independent",
         "Raw GBM": "Uncalibrated, independent", "Elevation logistic": "Elevation only",
         "Station rate": "Station rate"}


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def framework(out):
    fig, ax = plt.subplots(figsize=(3.45, 3.9))
    ax.set_xlim(-0.25, 10.25), ax.set_ylim(0.6, 12.1), ax.axis("off")   # margins keep the box outlines inside

    def box(x, y, w, h, text, colours):
        fill, edge = colours
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                    linewidth=1.4, edgecolor=edge, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, linespacing=1.15)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, linewidth=1.0, color=BLACK,
                                     shrinkA=0, shrinkB=0))

    orange, green, purple = ("#FFD8A8", "#D55E00"), ("#B9EBCF", "#00855F"), ("#E0CCF5", "#6A3D9A")
    blue, teal, pink, gold = ("#BBDCF7", "#0062A0"), ("#B5EBF0", "#007F8C"), ("#FBCADF", "#B8236A"), ("#FFE680", "#9A7400")
    box(1.0, 10.6, 8.0, 1.2, "Recorded passes of SatNOGS stations\n(schedule and outcome)", orange)
    box(0.0, 8.5, 4.7, 1.35, "Schedule features of\ncandidate passes", green)
    box(5.3, 8.5, 4.7, 1.35, "History of outcomes\nended before " + r"$t_0-L$", purple)
    box(1.0, 6.7, 8.0, 1.1, "Boosted-tree score", blue)
    box(1.0, 4.9, 8.0, 1.1, "Isotonic calibration: pass probability " + r"$p_c$", teal)
    box(1.0, 2.9, 8.0, 1.3, "Shared factor per satellite and time block\n(one parameter " + r"$\sigma$" + ")", pink)
    box(1.0, 0.9, 8.0, 1.3, "Greedy selection of passes before the\ndeadline until the target is met", gold)
    arrow((2.8, 10.6), (2.35, 9.87)), arrow((7.2, 10.6), (7.65, 9.87))
    arrow((2.35, 8.5), (3.2, 7.82)), arrow((7.65, 8.5), (6.8, 7.82))
    arrow((5, 6.7), (5, 6.02)), arrow((5, 4.9), (5, 4.22)), arrow((5, 2.9), (5, 2.22))
    save(fig, out, "fig1_framework")


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def reliability(res, out):
    d = pd.read_csv(os.path.join(res, "test_predictions.csv.gz"))
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--", zorder=1)
    edges = np.linspace(0, 1, 9)
    for off, name in zip((-0.008, 0.0, 0.008), ("Calibrated", "Raw GBM", "Station rate")):
        p, y = d[name].to_numpy(), d.y.to_numpy()
        k = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
        xs, ys, lo, hi = [], [], [], []
        for b in range(len(edges) - 1):
            m = k == b
            if m.sum() < 20:
                continue
            obs = y[m].mean()
            a, c = wilson(y[m].sum(), m.sum())
            xs.append(p[m].mean() + off), ys.append(obs), lo.append(obs - a), hi.append(c - obs)
        col, mk, ls = STYLE[name]
        label = {"Calibrated": "Calibrated", "Raw GBM": "Uncalibrated", "Station rate": "Station rate"}[name]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, capsize=2, elinewidth=0.7, label=label)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted success probability"), ax.set_ylabel("Observed success fraction")
    ax.legend(loc="upper left")
    save(fig, out, "fig2_reliability")


def joint(res, out):
    d = pd.read_csv(os.path.join(res, "joint_failure.csv"))
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.plot(d.k, d.observed, color=BLACK, marker="o", label="Observed")
    ax.plot(d.k, d.shared, color=BLUE, marker="s", ls="--", label="Shared factor")
    ax.plot(d.k, d.independent, color=ORANGE, marker="^", ls="-.", label="Independent")
    ax.set_yscale("log")
    ax.set_xticks(d.k)
    ax.set_xlabel("Passes drawn from one block, $k$"), ax.set_ylabel("Probability that all $k$ fail")
    ax.legend(loc="lower left")
    save(fig, out, "fig3_joint_failure")


def tradeoff(res, out, deadline):
    s = pd.read_csv(os.path.join(res, "routing_summary.csv"))
    s = s[s.D == deadline]
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    for name, (col, mk, ls) in STYLE.items():
        g = s[s.strategy == name].sort_values("eps", ascending=False)
        ax.plot(g.contacts, g.delivery, color=col, marker=mk, ls=ls, label=NAMES[name])
    for name, mk in (("Earliest", "P"), ("Elevation", "X")):
        g = s[s.strategy.str.match(name + "-")].sort_values("contacts")
        ax.plot(g.contacts, g.delivery, color="#B0B0B0", marker=mk, lw=0.8,
                label="Earliest $k$" if name == "Earliest" else "Highest elevation $k$")
    ax.set_xlabel("Mean passes reserved per bundle"), ax.set_ylabel("Fraction with replay success")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, out, "fig4_tradeoff")


def promises(res, out, deadline):
    s = pd.read_csv(os.path.join(res, "routing_summary.csv"))
    s = s[s.D == deadline]
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    low = 1.0
    for name, (col, mk, ls) in STYLE.items():
        g = s[s.strategy == name].sort_values("promised")
        ax.plot(g.promised, g.delivery, color=col, marker=mk, ls=ls, label=NAMES[name])
        low = min(low, g.promised.min(), g.delivery.min())
    low = np.floor((low - 0.02) * 20) / 20
    ax.plot([low, 1], [low, 1], color=GREY, lw=0.8, ls="--", zorder=1)
    ax.set_xlim(low, 1.005), ax.set_ylim(low, 1.005)
    ax.set_xlabel("Mean promised replay-success probability"), ax.set_ylabel("Fraction with replay success")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, out, "fig5_promises")


def graphical_abstract(res, out):
    """One landscape panel: the pipeline and three results read from the result files."""
    pred = pd.read_csv(os.path.join(res, "prediction.csv")).groupby("model").auc.mean()
    s = pd.read_csv(os.path.join(res, "routing_summary.csv"))
    row = s[(s.strategy == "Proposed") & (s.D == 2.0) & (s.eps == 0.05)].iloc[0]
    j = pd.read_csv(os.path.join(res, "joint_failure.csv")).set_index("k").loc[8]
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    ax.set_xlim(0, 30), ax.set_ylim(0, 11), ax.axis("off")

    def box(x, y, w, h, text, fill, size=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    linewidth=0.8, edgecolor=BLACK, facecolor=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.3)

    steps = [("Recorded satellite\npasses", "#F7F0E4"), ("Calibrated pass\nprobability", "#E5EFF7"),
             ("Selection of passes\nbefore a deadline", "#E5EFF7"), ("Check promise\nagainst outcome", "#F7F0E4")]
    for i, (text, fill) in enumerate(steps):
        x = 0.2 + i * 7.7
        box(x, 7.4, 6.4, 2.8, text, fill)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + 6.4, 8.8), (x + 7.7, 8.8), arrowstyle="-|>", mutation_scale=9,
                                         linewidth=0.8, color=BLACK, shrinkA=0, shrinkB=0))
    results = [
        f"Logistic regression\nbest AUC {pred['Logistic regression']:.3f}\n(elevation only {pred['Elevation logistic']:.2f})\nrouting policy omitted",
        f"2 h deadline; target 0.95\npromised {row.promised:.2f}\nreplay success {row.delivery:.2f}\ngap {row.gap:.3f}; 95% CI\n{row.gap_lo:.3f} to {row.gap_hi:.3f}\n1 test day; 5,105 unknown labels",
        f"Failures are dependent\nall 8 passes fail: {j.observed:.2f}\nmodel predicts {j.shared:.3f}",
    ]
    for i, text in enumerate(results):
        box(0.2 + i * 10.0, 0.6, 9.5, 4.6, text, "white", size=8.5)
    save(fig, out, "graphical_abstract")


def runtime(res, out):
    d = pd.read_csv(os.path.join(res, "runtime.csv")).groupby("n")[["independent_ms", "shared_ms"]].median()
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    ax.plot(d.index, d.shared_ms, color=BLUE, marker="o", label="Shared factor")
    ax.plot(d.index, d.independent_ms, color=ORANGE, marker="s", ls="--", label="Independent")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Candidate passes, $n$"), ax.set_ylabel("Median selection time (ms)")
    ax.legend(loc="upper left")
    save(fig, out, "fig6_runtime")


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]
    deadline = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    os.makedirs(out, exist_ok=True)
    framework(out)
    reliability(res, out)
    joint(res, out)
    tradeoff(res, out, deadline)
    promises(res, out, deadline)
    runtime(res, out)
    graphical_abstract(res, out)
    print("font used:", FONT)
