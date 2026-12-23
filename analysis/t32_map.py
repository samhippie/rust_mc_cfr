"""Topic 32: the square as four maps -> results/t32-square.png (from results/t32-square.csv.gz)"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, SOFT = "#1f1f1f", "#5c5c5c"
CMAP = LinearSegmentedColormap.from_list("div", ["#1f5fbf", "#8fb4e6", "#efefef", "#f0a3a0", "#c4302b"])
NAMES = {"full": "full prediction", "half": "half prediction", "UCF": "UCF", "fitskip": "/fitskip", "noundo": "UCF without the undo", "nopace": "UCF without the pace"}


def main():
    d = pd.read_csv(ROOT / "results" / "t32-square.csv.gz")
    m = d.assign(t=d.best.fillna(50_000)).groupby(["rule", "x", "y"]).t.median()
    none = d.groupby(["rule", "x", "y"]).best.count() == 0
    fig, axes = plt.subplots(2, 2, figsize=(11, 11.2), facecolor="white")
    for ax, (a, b) in zip(axes.flat, (("full", "half"), ("UCF", "fitskip"), ("UCF", "noundo"), ("UCF", "nopace"))):
        r = np.log10(m[a] / m[b]).unstack("y")
        dead = (none[a] & none[b]).unstack("y").values
        z = np.ma.masked_where(dead, r.values)
        im = ax.pcolormesh(np.arange(22), np.arange(22), z, cmap=CMAP, vmin=-2, vmax=2, edgecolors="white", linewidth=1)
        for i, j in np.argwhere(dead):
            ax.plot(j + 0.5, i + 0.5, marker="x", color="#a8a8a8", ms=4, mew=0.9)
        t = [0, 3, 6, 8, 10, 12, 14, 17, 20]
        ax.set_xticks([k + 0.5 for k in t], [f"{r.columns[k]:g}" for k in t], fontsize=8, color=SOFT)
        ax.set_yticks([k + 0.5 for k in t], [f"{r.index[k]:g}" for k in t], fontsize=8, color=SOFT)
        ax.tick_params(length=0)
        ax.set_title(f"{NAMES[a]} against {NAMES[b]}", fontsize=11, color=INK, loc="left")
        ax.set_xlabel("y*, player 2's share", fontsize=9, color=SOFT)
        ax.set_ylabel("x*, player 1's share (moves first)", fontsize=9, color=SOFT)
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Where each rule loses among all mixed 2 x 2 games", x=0.065, y=0.985, ha="left", fontsize=14, color=INK)
    fig.text(0.065, 0.955, "Iterations to 1e-12 of the range, median of five copies, at most 50,000. x: neither rule solves any copy.", fontsize=9.5, color=SOFT)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.925, bottom=0.115, hspace=0.2, wspace=0.16)
    bar = fig.colorbar(im, cax=fig.add_axes([0.3, 0.045, 0.4, 0.014]), orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
    bar.ax.set_xticklabels(["100x faster", "10x", "equal", "10x", "100x slower"], fontsize=9, color=SOFT)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.ax.set_title("the first-named rule is", fontsize=9, color=SOFT)
    fig.savefig(ROOT / "results" / "t32-square.png", dpi=110, facecolor="white")


if __name__ == "__main__":
    main()
