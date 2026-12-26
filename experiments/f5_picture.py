"""Follow-up F5: the error by pass, networks and tables, both pulls -> results/f5-course.png (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f5_picture.py       from results/f5-course.csv.gz, which `f5_tables.py all` writes

Line: geometric mean over the ten duels and two seeds, a reading every 7th and every 100th pass. The learner copies itself after every 100th pass.
"""

import sys

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
PULL = {"0.045": "#257de0", "0.1": "#f47230"}                              # as in topic 61's picture: the pull has the colour, the panel says who learns
PANELS = [("Networks", {"0.045": "a", "0.1": "b"}), ("Tables", {"0.045": "ta", "0.1": "tb"})]


def draw(readings, out):
    x = np.exp(readings.assign(ln=np.log(readings.level)).groupby(["arm", "game", "t"]).ln.mean().groupby(["arm", "t"]).mean())
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, dpi=160)
    low, high = x.min() / 1.15, x.max() * 1.15
    gap = np.log(high / low) / 17
    for ax, (title, arms) in zip(axes, PANELS):
        ends = {p: np.log(x[a].iloc[-1]) for p, a in arms.items()}
        middle, apart = sum(ends.values()) / 2, abs(ends["0.045"] - ends["0.1"])
        at = ends if apart >= gap else {p: middle + (gap / 2 if e == max(ends.values()) else -gap / 2) for p, e in ends.items()}
        for p, a in arms.items():
            v = x[a]
            ax.plot(v.index, v, color=PULL[p], linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
            ax.plot([1000], [v.iloc[-1]], "o", color=PULL[p], markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=5, clip_on=False)
            ax.plot([1014, 1040], [v.iloc[-1], np.exp(at[p])], color=SOFT, linewidth=.8, clip_on=False, zorder=1)
            ax.text(1050, np.exp(at[p]), f"pull {p}", va="center", color=INK, fontsize=11)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, fontweight="semibold")
        ax.set(yscale="log", xlim=(0, 1000), ylim=(low, high), xlabel="pass")
        ax.set_xticks(range(0, 1001, 200), ["0", "200", "400", "600", "800", "1,000"])
        ticks = [t for t in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if low <= t <= high]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks([], minor=True)
        ax.grid(True, axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(which="both", length=0, labelleft=ax is axes[0])
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("NashConv of the last policy, share of the payoff range")
    fig.suptitle("Error by pass in ten duels: a pull of 0.045 or 0.1", x=.07, y=.975, ha="left", fontsize=15, fontweight="semibold", color=INK)
    fig.text(.07, .02, "Line: geometric mean of ten duels with two seeds each, a reading every 7 passes. The reference is a copy of the learner, made after every 100th pass.", color=SOFT, fontsize=10)
    fig.subplots_adjust(left=.085, right=.9, top=.85, bottom=.17, wspace=.32)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    C.settle()
    with C.turn(15):
        draw(pd.read_csv(F.RESULTS / "f5-course.csv.gz"), F.RESULTS / "f5-course.png")
