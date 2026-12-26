"""F3: the picture (C:/Users/Sam/.venvs/cfr-lab): results/f3-share.png, the share of a perfect answer's winnings by pass, one line an arm, from results/f3-scores.csv"""

import csv
import sys

sys.dont_write_bytecode = True
import f3_core as F
import numpy as np
from f3_tables import band

C = F.C
C.settle()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"copy": "#257de0", "copy+odd": "#f47230", "fresh": "#00b894", "fresh+odd": "#ec4647", "early": "#8a8984"}
STARTS = {"copy": "copy of the target", "copy+odd": "copy, 20% even play", "fresh": "new weights", "fresh+odd": "new weights, 20% even play", "early": "the target's weights at pass 100"}

if __name__ == "__main__":
    share = {}
    for r in csv.DictReader(open(C.RESULTS / "f3-scores.csv")):
        if r["arm"] != "perfect":
            share.setdefault((r["arm"], int(r["pass"])), {}).setdefault(r["game"], []).append(float(r["wins"]) / float(r["best"]))
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": "#1f1f1d", "axes.labelcolor": "#5f5e58", "xtick.color": "#5f5e58", "ytick.color": "#5f5e58"})
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    ends = {}
    for arm, color in COLORS.items():
        b = np.array([band([np.mean(v) for v in share[arm, t].values()]) for t in F.KEPT]) * 100
        ax.fill_between(F.KEPT, b[:, 1], b[:, 2], color=color, alpha=0.10, linewidth=0)
        ax.plot(F.KEPT, b[:, 0], color=color, linewidth=2, marker="o", markersize=5, linestyle="--" if arm == "early" else "-", markeredgecolor="white", markeredgewidth=1)
        ends[arm] = b[-1, 0]
    low, high = ax.get_ylim()
    gap, y = 0.052 * (max(high, 100) - min(low, 0)), None
    for arm in sorted(ends, key=ends.get):
        y = ends[arm] if y is None else max(ends[arm], y + gap)
        ax.annotate(f"{STARTS[arm]}  {ends[arm]:.0f}%", (200, ends[arm]), (211, y), va="center", fontsize=10.5, annotation_clip=False, arrowprops=dict(arrowstyle="-", color=COLORS[arm], linewidth=0.8, shrinkA=2, shrinkB=3, relpos=(0, 0.5)))
    for v in (100 / 3, 200 / 3):
        ax.axhline(v, color="#b9b8b1", linewidth=1, linestyle=(0, (4, 4)), zorder=0)
    ax.text(12, 200 / 3 + 1.2, "2/3", color="#5f5e58", fontsize=9.5); ax.text(12, 100 / 3 + 1.2, "1/3", color="#5f5e58", fontsize=9.5)
    ax.set_ylim(min(low, 0), max(high, 102)); ax.set_xlim(5, 200); ax.set_xticks(F.KEPT)
    ax.set_xlabel("Passes of the attacker (6,235 games on each seat in each)"); ax.set_ylabel("Winnings, % of a perfect answer's")
    ax.set_title("What five attackers win against a network that stands still", loc="left", fontsize=13, pad=26, fontweight="semibold")
    ax.text(0, 1.03, "Mean of ten games with two targets each; shaded: 90% band by redrawing the games", transform=ax.transAxes, color="#5f5e58", fontsize=10)
    ax.grid(axis="y", color="#e8e7e1", linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b9b8b1"); ax.tick_params(length=0)
    fig.subplots_adjust(left=0.08, right=0.70, top=0.84, bottom=0.12)
    fig.savefig(C.RESULTS / "f3-share.png")
