"""Topic 62: the pictures            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t62_picture.py course      results/t62-course.png     error of the rare copy by pass, 0.3 bluffs a pass; needs only the runs, so it can be drawn before the verdicts
    python experiments/t62_picture.py dial        results/t62-dial.png       error of the rare copy by bluffs a pass (from results/t62-scores.csv.gz)

Colour is the player and its kind, always the same; one panel a pull. The seeds stand behind the means.
"""

import sys

sys.dont_write_bytecode = True
import t62_verdict as V                                                     # first: idle priority, processor 20
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {("table", "same"): ("Table", "#257de0", "o"), ("net", "same"): ("Network, both copies ask the same", "#f47230", "s"), ("net", "opposite"): ("Network, the common copy asks the opposite", "#00b894", "D")}
FLOOR = 0.0002                                                              # of the log axis; lower means are drawn on it


def frame(title, below, width=11.0):
    fig, axes = plt.subplots(1, 2, figsize=(width, 5.6), dpi=160, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.745, bottom=0.115, wspace=0.07)
    fig.text(0.075, 0.945, title, color=INK, fontsize=13.5, weight="bold")
    fig.text(0.075, 0.898, below, color=SOFT, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=c, lw=2, marker=m, ms=8, mec="white", mew=1.2, label=n) for n, c, m in SERIES.values()], loc="upper left", bbox_to_anchor=(0.066, 0.885), ncol=3, frameon=False, fontsize=10, labelcolor=INK, handlelength=2.2, columnspacing=2)
    for ax, pull in zip(axes, V.PULLS):
        ax.set_title(f"Pull {pull}", color=INK, fontsize=11, loc="left", pad=8)
        ax.set_yscale("log")
        ax.set_ylim(FLOOR, 0.5)
        ax.yaxis.set_major_locator(FixedLocator([0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=SOFT, length=0, labelsize=10)
    axes[0].set_ylabel("Error of the rare copy, share of the payoff range", color=SOFT, fontsize=10.5)
    return fig, axes


def course():
    d = [x for x in V.parts() if x[0]["tag"] == "" and x[0]["bluffs"] == 0.3 and (x[0]["player"], x[0]["kind"]) in SERIES]
    assert len(d) == 6
    s = pd.concat([V.score(*x) for x in d])
    fig, axes = frame("Error by training pass where the deciding hand comes 0.3 times a pass", "Thick: mean of ten seeds. Thin: single seeds. Last policy, every 20th pass. Lower is better.")
    for ax, pull in zip(axes, V.PULLS):
        for (player, kind), (_, colour, mark) in SERIES.items():
            w = s[(s.player == player) & (s.kind == kind) & (s.pull == pull)].pivot(index="t", columns="seed", values="error")
            assert w.shape == (50, 10)
            ax.plot(w.index, w.clip(lower=FLOOR), color=colour, lw=0.6, alpha=0.3, zorder=2)
            m = w.mean(axis=1)
            ax.plot(m.index, m, color=colour, lw=2, solid_capstyle="round", zorder=4)
            m = m[m.index % 200 == 0]
            ax.plot(m.index, m, mark, color=colour, ms=8, mec="white", mew=1.5, zorder=5, clip_on=False)
        ax.set_xlim(0, 1010)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set_xlabel("Training pass", color=SOFT, fontsize=10.5)
    fig.savefig(V.RESULTS / "t62-course.png", facecolor="white")


def dial():
    s = pd.read_csv(V.RESULTS / "t62-scores.csv.gz", keep_default_na=False)
    s = s[s.t.isin(V.LATE)]
    levels = list(V.G.LEVELS)
    lines = ((0.05, "5%: lost"), (0.02, "2%: kept"))
    fig, axes = frame("How often the deciding hand comes, and what is left of the right answer", "Large marks: mean over seeds, passes 520 to 1,000. Small dots: single seeds (ten at 0.3, five elsewhere). Last policy. Lower is better.")
    fig.subplots_adjust(right=0.925)
    for ax, pull in zip(axes, V.PULLS):
        for k, ((player, kind), (_, colour, mark)) in enumerate(SERIES.items()):
            d = s[(s.player == player) & (s.kind == kind) & (s.pull == pull)]
            seeds = d.groupby(["bluffs", "seed"]).error.mean()
            x = np.arange(len(levels)) + 0.13 * (k - 1)
            for i, h in enumerate(levels):
                y = seeds.loc[h].clip(lower=FLOOR)
                ax.plot([x[i]] * len(y), y, "o", color=colour, ms=3.5, mew=0, alpha=0.45, zorder=3)
            ax.plot(x, [seeds.loc[h].mean() for h in levels], color=colour, lw=2, marker=mark, ms=8.5, mec="white", mew=1.5, zorder=5, solid_capstyle="round")
        for y, text in lines:
            ax.axhline(y, color=SOFT, lw=1.2, ls=(0, (5, 3.5)), zorder=1)
            if ax is axes[1]:
                ax.text(1.012, y, text, color=SOFT, fontsize=9.5, va="center", transform=ax.get_yaxis_transform())
        ax.set_xlim(-0.45, len(levels) - 0.6)
        ax.set_xticks(range(len(levels)), [f"{h:g}" for h in levels])
        ax.set_xlabel("Bluffs a pass in the rare copy at exact play", color=SOFT, fontsize=10.5)
    fig.savefig(V.RESULTS / "t62-dial.png", facecolor="white")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("course", "dial"):
        sys.exit(__doc__)
    dict(course=course, dial=dial)[what]()
