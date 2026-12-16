"""Tables for E9 (experiments/e9.py): results/e9-tables.md"""

import gzip
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e9  # noqa: E402

RESULTS = ROOT / "results"
FLOOR = -15.0

# (modifier, the rule it modifies, its variants)
FAMILIES = [
    ("pdcfr+/chop", "pdcfr+", ["pdcfr+/chop:0.01", "pdcfr+/chop:0.1"]),
    ("pdcfr+/restart", "pdcfr+", ["pdcfr+/restart:0.01", "pdcfr+/restart:0.1"]),
    ("pcfr+/chop", "pcfr+", ["pcfr+/chop:0.01", "pcfr+/chop:0.1"]),
    ("pcfr+/restart", "pcfr+", ["pcfr+/restart:0.01", "pcfr+/restart:0.1"]),
    ("greedy", "cfr/sim", ["cfr/sim/greedy", "cfr/sim/greedy:0.5"]),
]


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def ratio(delta):
    return f"{10 ** delta:.2f}"


def scores():
    d = pd.read_csv(source("e9-full.csv"))
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    score = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last), 10 ** FLOOR))
    return last.assign(score=score).pivot_table(index="game", columns="rule", values="score")


def summary(delta):
    return (f"{ratio(delta.mean())} | {ratio(delta.median())} | {(delta < -0.01).mean():.0%} | "
            f"{(delta > 0.01).mean():.0%} | {ratio(delta.max())} | {ratio(delta.min())}")


def main():
    p = scores()
    games = sorted(p.index)
    rng = random.Random(7)
    shuffled = games[:]
    rng.shuffle(shuffled)
    half_a, half_b = set(shuffled[: len(games) // 2]), set(shuffled[len(games) // 2:])
    stuck = p.index[p["pdcfr+"] > FLOOR + 1]

    out = ["# E9: stabilised predictive RM+ and greedy weights, full passes", "",
           f"{len(games)} games with mixed equilibria, 5,000 iterations. A run scores the lower NashConv of its "
           "average and its last iterate, floored at 1e-15. Ratios are to the rule each modifier changes; "
           "\"ahead\" and \"behind\" count games more than 2% apart.", ""]

    # does the rerun reproduce E4?
    e4 = pd.read_csv(source("e4-full.csv"))
    e4 = e4.loc[e4.groupby(["game", "rule"]).steps.idxmax()]
    mine = pd.read_csv(source("e9-full.csv"))
    mine = mine.loc[mine.groupby(["game", "rule"]).steps.idxmax()]
    m = mine.merge(e4, on=["game", "rule", "steps"], suffixes=("", "_e4"))
    same = (m.nash_conv == m.nash_conv_e4) & (m.nash_conv_last == m.nash_conv_last_e4)
    out.append(f"E4's three predictive rules rerun: {same.sum()} of {len(m)} runs bit-identical to E4's.\n")

    lines = ["**K chosen on half A, reported on half B** (and on B's games where `pdcfr+` stops short of the floor)",
             "", "| Modifier | Chosen | Half A | Half B: geo. mean | Median | Ahead | Behind | Worst | Best "
             "| B, stuck games | B, neither at the floor | B, at the floor (base, modifier) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, base, variants in FAMILIES:
        a = sorted(half_a)
        best = min(variants, key=lambda v: (p.loc[a, v] - p.loc[a, base]).mean())
        b = sorted(half_b)
        delta = p.loc[b, best] - p.loc[b, base]
        b_stuck = [g for g in b if g in stuck]
        at = lambda rule: p.loc[b, rule] <= FLOOR + 1e-9  # noqa: E731
        neither = ~at(best) & ~at(base)
        lines.append(f"| {name} | `{best}` | {ratio((p.loc[a, best] - p.loc[a, base]).mean())} | {summary(delta)} "
                     f"| {ratio((p.loc[b_stuck, best] - p.loc[b_stuck, base]).mean())} ({len(b_stuck)} games) "
                     f"| {ratio(delta[neither].mean())} ({neither.sum()} games) | {at(base).sum()}, {at(best).sum()} |")
    out.append("\n".join(lines) + "\n")

    lines = ["**Every rule on all games** (ratio to `pdcfr+`, and games at the floor)", "",
             "| Rule | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor | Neither at the floor |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rule in e9.RULES:
        delta = p[rule] - p["pdcfr+"]
        neither = (p[rule] > FLOOR + 1e-9) & (p["pdcfr+"] > FLOOR + 1e-9)
        lines.append(f"| `{rule}` | {summary(delta)} | {(p[rule] <= FLOOR + 1e-9).sum()} "
                     f"| {ratio(delta[neither].mean())} ({neither.sum()}) |")
    out.append("\n".join(lines) + "\n")

    t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").family.first()
    fam = p.groupby(p.index.map(t)).median()
    lines = ["**Median log10 score by family**", "", "| Rule | " + " | ".join(fam.index) + " |",
             "|---|" + "---|" * len(fam.index)]
    for rule in e9.RULES:
        lines.append(f"| `{rule}` | " + " | ".join(f"{v:.1f}" for v in fam[rule]) + " |")
    out.append("\n".join(lines) + "\n")
    (RESULTS / "e9-tables.md").write_text("\n".join(out), encoding="utf-8")

    path = RESULTS / "e9-full.csv"
    if path.exists():
        with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
    print("wrote results/e9-tables.md")


if __name__ == "__main__":
    main()
