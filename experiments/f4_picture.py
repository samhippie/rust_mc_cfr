"""Follow-up F4: the picture            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f4_picture.py          results/f4-course.png, from results/f4-by-pass.csv and f4-scores.csv

Left and middle: error by training pass, a panel for each pull. Right: the stage error by rate. Thin games, last policy. Tables are one blue, darker with a higher rate; the network is orange, as in topic 64.
"""

import sys

sys.dont_write_bytecode = True
import f4_core as C

C.settle()
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

INK, SOFT, GRID, ORANGE = "#191919", "#666666", "#e4e4e4", "#f47230"
BLUES = {"slow": "#84b9f3", "table": "#519ced", "t2": "#2370cd", "t4": "#1757ac", "t8": "#0e3d7e"}
MARKS = {"slow": "D", "table": "o", "t2": "^", "t4": "v", "t8": "P", "net": "s", "n2": "s"}
SHOWN = (7, 28, 98, 301, 1000)


def main():
    d, s = pd.read_csv(C.RESULTS / "f4-by-pass.csv"), pd.read_csv(C.RESULTS / "f4-scores.csv")
    arms = [a for a in (*BLUES, "net", "n2") if a in set(d.arm)]
    colour = {**BLUES, "net": ORANGE, "n2": ORANGE}
    label = {a: ("Table" if a in BLUES else "Network") + f", {C.TIMES[a]} times" for a in arms}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.9), dpi=150, sharey=True, gridspec_kw=dict(width_ratios=(1, 1, 0.8)))
    fig.subplots_adjust(left=0.062, right=0.985, top=0.735, bottom=0.105, wspace=0.07)
    fig.text(0.062, 0.945, "The thin games once more, with other rates for the table", color=INK, fontsize=13.5, weight="bold")
    fig.text(0.062, 0.9, "20 ranks, 2,000 games a pass. Last policy, geometric mean over three bet sizes and two seeds. \"1 times\" is the rate of topic 64 (table 0.0033, network 0.001). Lower is better.", color=SOFT, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=colour[a], lw=2, ls="--" if a == "n2" else "-", marker=MARKS[a], ms=8, mec="white", mew=1.2, label=label[a]) for a in arms], loc="upper left", bbox_to_anchor=(0.055, 0.885), ncol=len(arms), frameon=False,
               fontsize=10, labelcolor=INK, handlelength=2.2, columnspacing=1.6)
    ln = lambda x: np.exp(np.log(x).mean(axis=1))                           # noqa: E731
    for ax, pull in zip(axes, C.PULLS):
        for a in arms:
            m = ln(d[(d.arm == a) & (d.pull == pull)].pivot_table(index="t", columns=["bets", "seed"], values="level"))
            ax.plot(m.index, m, color=colour[a], lw=2, ls="--" if a == "n2" else "-", solid_capstyle="round", zorder=5 if a in ("net", "n2") else 4)
            m = m.loc[list(SHOWN)]
            ax.plot(m.index, m, MARKS[a], color=colour[a], ms=8, mec="white", mew=1.5, zorder=6, clip_on=False)
        ax.set_title(f"By pass, pull {pull}", color=INK, fontsize=11, loc="left", pad=7)
        ax.set_xscale("log")
        ax.set_xlim(6.5, 1080)
        ax.xaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set_xlabel("Training pass", color=SOFT, fontsize=10.5)
    ax = axes[2]
    e = s[(s.who == "net") & s.t.isin((960, 980, 1000))].groupby(["arm", "pull", "bets", "seed"]).error.mean()
    e = np.exp(np.log(e).groupby(level=["arm", "pull"]).mean())
    for group, c in ((tuple(a for a in arms if a in BLUES), BLUES["t2"]), (tuple(a for a in arms if a not in BLUES), ORANGE)):
        for pull, ls, fill in zip(C.PULLS, ("-", (0, (4, 2.5))), (True, False)):
            x, y = [float(C.TIMES[a]) for a in group], [e[a, pull] for a in group]
            ax.plot(x, y, color=c, lw=2, ls=ls, marker="o" if c != ORANGE else "s", ms=8, mfc=c if fill else "white", mec="white" if fill else c, mew=1.5, zorder=5)
            ax.annotate(f"{'Table' if c != ORANGE else 'Network'}, pull {pull}", (x[-1], y[-1]), xytext=(9, (7 if fill else -3) if c != ORANGE else (-4 if fill else -2)), textcoords="offset points", color=INK, fontsize=9.5, va="center")
    ax.set_title("At the end, by rate", color=INK, fontsize=11, loc="left", pad=7)
    ax.set_xscale("log")
    times = sorted({float(C.TIMES[a]) for a in arms})
    ax.set_xlim(0.25, max(times) * 3.6)
    ax.xaxis.set_major_locator(FixedLocator(times))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("Rate, times topic 64's own", color=SOFT, fontsize=10.5)
    for ax in axes:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.03, 0.05, 0.1, 0.2]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=SOFT, length=0, labelsize=10)
    axes[0].set_ylabel("Error, share of the payoff range", color=SOFT, fontsize=10.5)
    fig.savefig(C.RESULTS / "f4-course.png", facecolor="white")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    meter = C.Meter("picture")
    with C.turn(12):
        main()
