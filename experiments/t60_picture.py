"""Topic 60, part C: the picture. The network's error against sampled error and against G, 60 games, families by colour and marker

    python experiments/t60_picture.py        results/t60-picture.png, from results/t60-numbers.csv and t60-links.csv

Drawn as the numbers are, size not taken out. The correlations in the headings have it taken out.
"""

import sys

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import t60_core as C

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY = {"signal": ("#257de0", "o", "signal"), "duel": ("#f47230", "s", "duel"), "leduc": ("#00b894", "^", "changed Leduc")}      # the reference palette's first three, validated for scatter
HOLE = "signal:seed=3876"


def main():
    d = pd.read_csv(C.RESULTS / "t60-numbers.csv")
    t = pd.read_csv(C.RESULTS / "t60-links.csv").set_index(["key", "games"])
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True, dpi=150)
    y = np.exp(d.net_1000)
    minus = lambda v: f"{v:+.2f}".replace("-", "\u2212")                    # noqa: E731
    for ax, key, x, what in ((axes[0], "C1", np.exp(d.sampled), "Sampled play"), (axes[1], "C2", d.G, "Worth of hidden information, G")):
        r = t.loc[(key, "all")]
        for f, (colour, marker, name) in FAMILY.items():
            m = d.family == f
            ax.scatter(x[m], y[m], s=74 if marker == "^" else 60, c=colour, marker=marker, edgecolors="white", linewidths=1.3, label=name, zorder=3)
        ax.set_yscale("log")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, which="both")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{what}: {minus(r.r)} ({minus(r.low)} to {minus(r.high)})", loc="left", fontsize=12.5, color=INK, pad=22)
        ax.text(0, 1.015, "   ".join(f"{FAMILY[f][2]} {minus(t.loc[(key, f)].r)}" for f in FAMILY), transform=ax.transAxes, color=SOFT, fontsize=10, va="bottom")
        h = d.index[d.game == HOLE][0]
        ax.annotate("the one game with a hole", (x[h], y[h]), xytext=(-9 if key == "C1" else 9, 0), textcoords="offset points", color=SOFT, fontsize=9.5, va="center", ha="right" if key == "C1" else "left",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    plain = FuncFormatter(lambda v, _: f"{v:g}" if v >= 1e-4 else f"{v:.0e}".replace("e-0", "e\u2212"))
    axes[0].yaxis.set_major_formatter(plain)
    axes[0].set_xscale("log")
    axes[0].xaxis.set_major_formatter(plain)
    axes[1].set_xlim(left=0)
    axes[0].set_ylabel("Network's error at pass 1,000")
    axes[0].set_xlabel("Error of the sampled rule at 10\u2077 nodes")
    axes[1].set_xlabel("G, against plain CFR's average after 100 passes")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.4)
    fig.text(0.012, 0.972, "A network's error goes with sampled error, and less clearly with G", fontsize=15, fontweight="semibold", va="top")
    fig.text(0.012, 0.018, "60 games of topic 53. Everything over the payoff range, as measured. The numbers above each plot are rank correlations with tree size taken out (90% band, then each family alone).", fontsize=9.5, color=SOFT)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.80, bottom=0.155, wspace=0.07)
    fig.savefig(C.RESULTS / "t60-picture.png", facecolor="white")


if __name__ == "__main__":
    C.settle()
    with C.turn():
        main()
    C.note("picture", C.cpu())
