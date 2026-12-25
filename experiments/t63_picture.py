"""Topic 63: the error by nodes for a game that settles and one that doesn't, both ways of sampling -> results/t63-error-by-nodes.png

    python experiments/t63_picture.py

Drawn from HOME/places-runs (four readings per factor of ten; the instrumented program gives the pinned one's NashConv exactly). Line: geometric mean over 4 seeds; band: the
4 seeds' lowest to highest. The dot is the first reading from which the last strategy is exact (under 1e-12 of the range) in every seed.
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import t63_lib as T
from t63_places import slug

PANELS = [("duel:seed=39", "settles"), ("duel:seed=51", "doesn't settle")]
WAYS = [("one", "one path", "#257de0"), ("every", "every move", "#f47230")]
INK, SOFT, GRID, RANGE = "#191919", "#666666", "#e6e6e6", 2


def curves(game, way):
    runs = [list(csv.DictReader(open(T.HOME / "places-runs" / f"{slug(game)}-{way}-{s}.curve.csv"))) for s in T.SEEDS]
    assert len({len(r) for r in runs}) == 1
    out, exact = [], None
    for rows in zip(*runs):
        e = [float(r["average"]) / RANGE for r in rows]
        out.append((T.geo(float(r["nodes"]) for r in rows), T.geo(e), min(e), max(e)))
        done = max(float(r["last"]) for r in rows) / RANGE < 1e-12
        exact = (exact or out[-1][:2]) if done else None
    return out, exact


def main():
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, dpi=160)
    for ax, (game, what) in zip(axes, PANELS):
        ends = {}
        for way, name, color in WAYS:
            c, exact = curves(game, way)
            x, y, low, high = zip(*c)
            ax.fill_between(x, low, high, color=color, alpha=.15, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round", label=name)
            if exact:
                ax.plot(*exact, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=5)
            ends[way] = y[-1]
            ax.annotate(name, (x[-1], y[-1]), xytext=(8, {"one": 6, "every": -6}[way]), textcoords="offset points", va="center", color=INK, annotation_clip=False)
        r = ends["one"] / ends["every"]
        ax.set_title(f"{game}: {what}", loc="left", fontsize=12, color=INK, pad=22)
        ax.text(0, 1.025, f"at 10⁸ nodes one path's error is {r:.3g} times as large", transform=ax.transAxes, color=SOFT)
        ax.set(xscale="log", yscale="log", xlabel="nodes visited", xlim=(1e4, 1e8))
        ax.grid(True, which="major", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("NashConv of the average, share of the payoff range")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.62, 1.0), ncols=2, frameon=False)
    fig.suptitle("Error by nodes, both ways of sampling", x=.06, y=.985, ha="left", fontsize=15, fontweight="semibold", color=INK)
    fig.text(.06, .015, "Line: geometric mean of 4 seeds, band: lowest to highest. Dot: from here on the last strategy is exact in all 4 seeds.", color=SOFT, fontsize=10)
    fig.subplots_adjust(left=.075, right=.91, top=.79, bottom=.15, wspace=.34)
    fig.savefig(T.RESULTS / "t63-error-by-nodes.png", facecolor="white")


if __name__ == "__main__":
    T.settle()
    main()
