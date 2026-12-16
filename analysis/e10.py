"""Tables for E10 (experiments/e10.py): results/e10-tables.md"""

import gzip
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e10  # noqa: E402

RESULTS = ROOT / "results"
FLOOR = -15.0


def source(name):
    path = RESULTS / name
    return path if path.exists() else Path(str(path) + ".gz")


def ratio(delta):
    return f"{10 ** delta:.3g}"


def scores(d, budget):
    """log10 of the lower NashConv of each run's answer and last iterate at its last
    checkpoint within the budget (a restart's checks can overshoot a checkpoint by a few)"""
    d = d[d.steps <= budget + 5]
    last = d.loc[d.groupby(["game", "rule"]).steps.idxmax()]
    score = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last), 10 ** FLOOR))
    return last.assign(score=score).pivot_table(index="game", columns="rule", values="score")


def halves(games):
    """E9's split: half A chooses, half B reports"""
    shuffled = sorted(games)
    random.Random(7).shuffle(shuffled)
    return sorted(shuffled[: len(shuffled) // 2]), sorted(shuffled[len(shuffled) // 2:])


def row(name, p, games, rule, base):
    delta = (p.loc[games, rule] - p.loc[games, base])
    floor = lambda r: int((p.loc[games, r] <= FLOOR).sum())  # noqa: E731
    return (f"| {name} | {len(games)} | {ratio(delta.mean())} | {ratio(delta.median())} | {(delta < -0.01).mean():.0%} | "
            f"{(delta > 0.01).mean():.0%} | {ratio(delta.max())} | {ratio(delta.min())} | {floor(base)}, {floor(rule)} |")


HEAD = ["| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |",
        "|---|---|---|---|---|---|---|---|---|"]


def main():
    d = pd.read_csv(source("e10-full.csv"))
    p, early = scores(d, 5000), scores(d, 1000)
    a, b = halves(p.index)
    lp = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")

    out = ["# E10: restarts from the average and from an extrapolation, full passes", "",
           f"{len(p)} games with mixed equilibria, a budget of 5,000 iterations; a restart rule's NashConv checks "
           "count as iterations. A run scores the lower NashConv of its answer (its average, or its last restart "
           "point if that is better) and its last iterate, floored at 1e-15. Ratios are of NashConv, rule over "
           "reference; \"ahead\" and \"behind\" count games more than 2% apart.", ""]

    e9 = pd.read_csv(source("e9-full.csv"))
    m = d.merge(e9, on=["game", "rule", "steps"], suffixes=("", "_e9"))
    same = (m.nash_conv == m.nash_conv_e9) & (m.nash_conv_last == m.nash_conv_last_e9)
    out.append(f"`pcfr+` and `pdcfr+` rerun: {same.sum()} of {len(m)} checkpoints bit-identical to E9's.\n")

    first = min(e10.VARIANTS, key=lambda v: p.loc[a, v].mean())
    second = min(e10.VARIANTS + e10.ROUND_2, key=lambda v: p.loc[a, v].mean())
    out += ["**Every rule, mean log10 NashConv** (the lowest on half A at 5,000 is reported on half B: among the "
            "first round's variants, and among both rounds')", "",
            "| Rule | Round | Half A, 5,000 | Half B, 5,000 | Half A, 1,000 | Half B, 1,000 |", "|---|---|---|---|---|---|"]
    for group, rules in [("1", e10.VARIANTS), ("2", e10.ROUND_2), ("other", e10.OTHERS), ("reference", e10.REFERENCES)]:
        for v in rules:
            mark = " (chosen in round 1)" if v == first else ""
            mark += " (chosen over both)" if v == second else ""
            out.append(f"| `{v}`{mark} | {group} | {p.loc[a, v].mean():.2f} | {p.loc[b, v].mean():.2f} | "
                       f"{early.loc[a, v].mean():.2f} | {early.loc[b, v].mean():.2f} |")
    out.append("")

    clean = [g for g in b if g not in e10.DEVELOPED_ON]
    stuck = [g for g in b if p.loc[g, "pdcfr+"] > FLOOR + 1]
    small = [g for g in b if g in lp.index]
    big = [g for g in b if g not in lp.index]
    groups = [("half B", b), ("without the games developed on", clean), ("where `pdcfr+` stops short of the floor", stuck),
              ("at most 400 sequences a player", small), ("larger", big)]
    shown = list(dict.fromkeys([first, second, "pcfr+/restart-avg:0.5"]))
    for rule in shown:
        for base in ["pdcfr+", "pcfr+"]:
            out += [f"**`{rule}` against `{base}`, half B, 5,000 iterations**", ""] + HEAD
            out += [row(name, p, games, rule, base) for name, games in groups]
            out.append("")
    for rule in shown[:2]:
        out += [f"**`{rule}` against `pdcfr+`, half B, 1,000 iterations**", ""] + HEAD
        out += [row(name, early, games, rule, "pdcfr+") for name, games in groups]
        out.append("")
    chosen = second

    # by sharpness: does the rule close the gap the diagnosis found?
    s = lp.loc[[g for g in p.index if g in lp.index]].copy()
    s["quarter"] = pd.qcut(np.log10(s.sharpness), 4, labels=["flattest quarter", "third", "second", "sharpest quarter"])
    out += ["**By the equilibrium's sharpness** (all games with an LP; share at the floor and median log10 NashConv)", "",
            f"| Quarter | Games | `pdcfr+` at the floor | `{chosen}` at the floor | `pdcfr+` median | `{chosen}` median |",
            "|---|---|---|---|---|---|"]
    for name, part in s.groupby("quarter", observed=True):
        games = list(part.index)
        out.append(f"| {name} | {len(games)} | {(p.loc[games, 'pdcfr+'] <= FLOOR).mean():.0%} | {(p.loc[games, chosen] <= FLOOR).mean():.0%} | "
                   f"{p.loc[games, 'pdcfr+'].median():.1f} | {p.loc[games, chosen].median():.1f} |")
    out.append("")

    worst = (p.loc[b, chosen] - p.loc[b, "pdcfr+"]).sort_values(ascending=False).head(5)
    out += [f"**Where `{chosen}` loses most to `pdcfr+` on half B** (log10 NashConv: rule, reference)", ""]
    out += [f"- `{g}`: {p.loc[g, chosen]:.1f}, {p.loc[g, 'pdcfr+']:.1f}" for g in worst.index]
    out.append("")

    (RESULTS / "e10-tables.md").write_text("\n".join(out), encoding="utf-8")
    raw = RESULTS / "e10-full.csv"
    if raw.exists():
        with open(raw, "rb") as f, gzip.open(str(raw) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
    print("\n".join(out))


if __name__ == "__main__":
    main()
