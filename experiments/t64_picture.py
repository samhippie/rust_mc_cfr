"""Topic 64: the picture, and the numbers behind it            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t64_picture.py          results/t64-course.png and results/t64-course.md (network over table by pass), from results/t64-by-pass.csv

Error by training pass, last policy: thin and thick games side by side, one row a pull. Thick lines: geometric mean over the three bet sizes and two seeds; faint lines: single bet sizes. Colour is the player, as in topic 62.
"""

import sys

sys.dont_write_bytecode = True
import t64_core as C

C.settle()
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {"table": ("Table", "#257de0", "o"), "net": ("Network", "#f47230", "s"), C.SLOW: ("Table at the network's rate (control)", "#00b894", "D")}
SHOWN = (7, 28, 98, 301, 1000)                                              # passes with a mark


def means(d):
    """Geometric means over seeds by bet size, and over both"""
    ln = np.log(d.assign(level=d.level).pivot_table(index="t", columns=["bets", "seed"], values="level"))
    return np.exp(ln.T.groupby(level="bets").mean().T), np.exp(ln.mean(axis=1))


def picture(d):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), dpi=160, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.83, bottom=0.075, wspace=0.06, hspace=0.17)
    fig.text(0.085, 0.962, "Error by training pass: network and table where practice is thin and where it is thick", color=INK, fontsize=13.5, weight="bold")
    fig.text(0.085, 0.934, "Thin: 20 ranks, 2,000 games a pass. Thick: 5 ranks, 50,000 games a pass. Last policy, lower is better.", color=SOFT, fontsize=10)
    fig.text(0.085, 0.912, "Strong lines: geometric mean over three bet sizes and two seeds. Faint lines: each bet size.", color=SOFT, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=c, lw=2, marker=m, ms=8, mec="white", mew=1.2, label=n) for n, c, m in SERIES.values()], loc="upper left", bbox_to_anchor=(0.076, 0.905), ncol=3, frameon=False, fontsize=10, labelcolor=INK, handlelength=2.2, columnspacing=2)
    low, high = d.level.min(), d.level.max()
    for (i, pull), (j, kind) in ((x, y) for x in enumerate(C.PULLS) for y in enumerate(("thin", "thick"))):
        ax = axes[i, j]
        for player, (_, colour, mark) in SERIES.items():
            x = d[(d.kind == kind) & (d.pull == pull) & (d.player == player)]
            if x.empty:
                continue
            by, all_ = means(x)
            assert by.shape[1] == 3
            ax.plot(by.index, by, color=colour, lw=0.8, alpha=0.35, zorder=2)
            ax.plot(all_.index, all_, color=colour, lw=2, solid_capstyle="round", zorder=4)
            m = all_.loc[list(SHOWN)]
            ax.plot(m.index, m, mark, color=colour, ms=8, mec="white", mew=1.5, zorder=5, clip_on=False)
        ax.set_title(f"{kind.capitalize()}, pull {pull}", color=INK, fontsize=11, loc="left", pad=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(6.5, 1080)
        ax.set_ylim(low * 0.85, high * 1.1)
        ax.xaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000]))
        ax.yaxis.set_major_locator(FixedLocator([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=SOFT, length=0, labelsize=10)
        if j == 0:
            ax.set_ylabel("Error, share of the payoff range", color=SOFT, fontsize=10.5)
        if i == 1:
            ax.set_xlabel("Training pass", color=SOFT, fontsize=10.5)
    fig.savefig(C.RESULTS / "t64-course.png", facecolor="white")


def numbers(d):
    passes, rows = (14, 28, 49, 100, 301, 602, 1000), []
    for kind in ("thin", "thick"):
        for pull in C.PULLS:
            x = {p: means(d[(d.kind == kind) & (d.pull == pull) & (d.player == p)])[1] for p in SERIES if p != C.SLOW or kind == "thin"}
            for p in x:
                rows.append([kind, pull, SERIES[p][0], *(f"{100 * x[p][t]:.3g}%" for t in passes)])
            rows.append([kind, pull, "**network over table**", *(f"{x['net'][t] / x['table'][t]:.2f}" for t in passes)])
    head = ["Game", "Pull", "", *(f"{t:,}" for t in passes)]
    text = "Error by pass, single readings, geometric mean over three bet sizes and two seeds.\n\n" + "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"
    (C.RESULTS / "t64-course.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    meter = C.Meter("picture")
    with C.turn(12):
        d = pd.read_csv(C.RESULTS / "t64-by-pass.csv")
        numbers(d)
        picture(d)
