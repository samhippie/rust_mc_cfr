"""Topic 61: the error by pass of all arms -> results/t61-course.png (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t61_picture.py          from results/t61-course.csv.gz, which `t61_tables.py all` writes
    python experiments/t61_picture.py check    topic 55's networks a, b and d (in the place of s) and follow-up F1's tables -> HOME/check-course.png

Line: geometric mean over ten games and two seeds, a reading every 7th pass. Arm a stands in every panel. The learner copies itself after every 100th pass.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import t61_core as C

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = dict(a="#257de0", b="#f47230", s="#00b894", w="#ec4647", x="#ee7fac", x20="#008a17", ta="#92beef", tb="#f9b898")      # tables: the lighter shade of the same pull
NAME = dict(a="a", b="b, pull 0.1", s="s, told its strength", w="w, told a wrong one", x="x, attacker", x20="x20, with even play", ta="table, as a", tb="table, as b")
PANELS = [("Pull", ("ta", "tb", "b", "a")), ("Input", ("s", "w", "a")), ("Opponent", ("x", "x20", "a"))]


def placed(ys, gap):
    """Heights of the labels (log scale), moved apart where they would touch"""
    order = np.argsort(ys)
    out = np.array(ys, float)[order]
    for _ in range(200):
        for i in range(len(out) - 1):
            if out[i + 1] - out[i] < gap - 1e-9:
                m = (out[i] + out[i + 1]) / 2
                out[i], out[i + 1] = m - gap / 2, m + gap / 2
    return dict(zip(order, out))


def draw(readings, out, note):
    x = readings.assign(ln=np.log(readings.level)).groupby(["arm", "game", "t"]).ln.mean().groupby(["arm", "t"]).mean()
    arms = set(readings.arm)
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True, dpi=160)
    low, high = np.exp(x.min()) / 1.15, np.exp(x.max()) * 1.15
    for ax, (title, inside) in zip(axes, PANELS):
        inside = [k for k in inside if k in arms]
        lines = {k: np.exp(x[k]) for k in inside}
        at = placed([np.log(v.iloc[-1]) for v in lines.values()], np.log(high / low) / 17)
        for i, (k, v) in enumerate(lines.items()):
            table = k in ("ta", "tb")
            ax.plot(v.index, v, color=COLOR[k], linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=2 if table else 4 if k == "a" else 3)
            ax.plot([1000], [v.iloc[-1]], "o", color=COLOR[k], markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=5, clip_on=False)
            ax.plot([1012, 1040], [v.iloc[-1], np.exp(at[i])], color=GRID if table else SOFT, linewidth=.8, clip_on=False, zorder=1)
            ax.text(1050, np.exp(at[i]), NAME[k], va="center", color=INK, fontsize=10.5)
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
    fig.suptitle("Error by pass: what keeps a rare answer?", x=.055, y=.975, ha="left", fontsize=15, fontweight="semibold", color=INK)
    fig.text(.055, .02, note, color=SOFT, fontsize=10)
    fig.subplots_adjust(left=.07, right=.885, top=.85, bottom=.17, wspace=.5)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    C.settle()
    if sys.argv[1:] == ["check"]:
        import t61_tables as T
        folder = dict(a=(C.T55, "a"), b=(C.T55, "b"), s=(C.T55, "d"), ta=(C.DATA / "f1", "a"), tb=(C.DATA / "f1", "b"))
        draw(T.course(folder, lambda k: [(s, folder[k][0] / f"parts/{s}-{folder[k][1]}") for s in C.draws(C.RESULTS / "t55-games.csv")]), C.HOME / "check-course.png", "CHECK: topic 55's runs, its arm d in the place of s")
    else:
        draw(pd.read_csv(C.RESULTS / "t61-course.csv.gz"), C.RESULTS / "t61-course.png", "Line: geometric mean of ten games with two seeds each, a reading every 7 passes. a: pull 0.045, as the bot's. The other arms are a with the change their name says.")
