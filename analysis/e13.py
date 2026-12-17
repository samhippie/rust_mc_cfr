"""E13's tables: a prediction scale that adapts during the run

    python analysis/e13.py      (writes results/e13-tables.md)

The new rules against `pdcfr+`, the restart rule (R/sparse) and the restart rule with a
quarter of the prediction, on E12's sets at the same budgets. Scores as in E12: log10 of the
better of the average (or restart point) and the last iterate's NashConv.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e12_analysis", HERE / "e12.py")
e12a = importlib.util.module_from_spec(spec)
sys.modules["e12_analysis"] = e12a
spec.loader.exec_module(e12a)
read, log_score, FLOOR, e10 = e12a.read, e12a.log_score, e12a.FLOOR, e12a.e10
RESULTS = e12a.RESULTS
CHOSEN = e12a.CHOSEN
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
QUARTER = "pdcfr+/guess:cur:1:0.25" + T
NAMES = {"pdcfr+": "`pdcfr+`", CHOSEN: "R/sparse", QUARTER: "quarter", CHOSEN + "/switch:0.25:3": "switch, F 3",
         CHOSEN + "/switch:0.25:1": "switch, F 1", "pdcfr+/adapt:10" + T: "fit, 10", CHOSEN + "/switch:0.25:3:1000": "switch, F 3, min 1,000"}
NEW = [CHOSEN + "/switch:0.25:3", CHOSEN + "/switch:0.25:1", "pdcfr+/adapt:10" + T, CHOSEN + "/switch:0.25:3:1000"]


def compare(out, q, rules, against, games, title):
    """Ratios of geometric means against each rule in `against`, with counts"""
    out += [title, "", "| Rule | Against | Ratio | Ahead | Behind | 10x ahead | 10x behind | At the floor |", "|---|---|---|---|---|---|---|---|"]
    for rule in rules:
        if rule not in q:
            continue
        for other in against:
            if other not in q or other == rule:
                continue
            g = [x for x in games if not (np.isnan(q.loc[x, rule]) or np.isnan(q.loc[x, other]))]
            d = q.loc[g, rule] - q.loc[g, other]
            out.append(f"| {NAMES[rule]} | {NAMES[other]} | {e10.ratio(d.mean())} | {(d < -0.01).sum()} | {(d > 0.01).sum()} | "
                       f"{(d <= -1).sum()} | {(d >= 1).sum()} | {int((q.loc[g, rule] <= FLOOR).sum())} ({int((q.loc[g, other] <= FLOOR).sum())}) |")
    out.append("")


def hard(out):
    d = read("e13-hard.csv")
    if d is None:
        return
    base = pd.concat([read("e12-long.csv"), read("e12-quarter-hard.csv")], ignore_index=True)
    lab = pd.concat([d, base], ignore_index=True)
    lab = lab[lab.steps <= 100_005].copy()
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")
    lab["rel"] = np.minimum(lab.nash_conv, lab.nash_conv_last) / f.loc[lab.game, "range"].values
    rules = ["pdcfr+", CHOSEN, QUARTER] + NEW
    games = list(dict.fromkeys(e12a.e12.HARD))
    out += ["## The 14 hard games", "", "log10 NashConv over the payoff range at 100,000 iterations.", "",
            "| Game | " + " | ".join(NAMES[r] for r in rules) + " |", "|---|" + "---|" * len(rules)]
    solved = dict.fromkeys(rules, 0)
    for game in games:
        cells = []
        for rule in rules:
            x = lab[(lab.game == game) & (lab.rule == rule)].sort_values("steps")
            if x.empty or x.steps.max() < 99_995:
                cells.append("")
                continue
            v = np.log10(max(x.rel.iloc[-1], 1e-17))
            solved[rule] += v <= -13
            cells.append(f"{v:.1f}")
        out.append(f"| `{game}` | " + " | ".join(cells) + " |")
    out += ["| Solved (1e-13) | " + " | ".join(str(solved[r]) for r in rules) + " |", ""]


def mixed(out):
    d = read("e13-mixed.csv")
    if d is None:
        return
    ref = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
    ref = ref[ref.rule.isin(["pdcfr+", CHOSEN])]
    quarter = read("e12-halfscale.csv")
    q = log_score(pd.concat([d, ref, quarter[quarter.rule == QUARTER]]), 5000)
    a, b = e10.halves(q.index)
    for part, games in (("A", a), ("B", b)):
        compare(out, q, NEW, [CHOSEN, QUARTER, "pdcfr+"], list(games), f"**The 192 mixed games at 5,000 iterations, half {part}** (floor counts: the rule's, then the other's)")


def long(out):
    d = read("e13-long.csv")
    if d is None:
        return
    base = pd.concat([read("e11-long.csv"), read("e12-quarterlong.csv")], ignore_index=True)
    q = log_score(pd.concat([d, base], ignore_index=True), 50_000)
    games = sorted(set(d.game))
    compare(out, q, NEW, [CHOSEN, QUARTER, "pdcfr+"], games, "**E11's 69 stalled games at 50,000 iterations**")
    for rule in NEW:
        if rule in q:
            worst = (q.loc[games, rule] - q.loc[games, CHOSEN]).sort_values(ascending=False)
            out.append(f"- {NAMES[rule]}, largest losses to R/sparse: " + ", ".join(f"`{g}` {q.loc[g, rule]:.1f} against {q.loc[g, CHOSEN]:.1f}"
                                                                                for g in worst.index[:3] if worst[g] > 0.01))
    out.append("")


def big(out):
    d = read("e13-big.csv")
    if d is None:
        return
    if read("e13-bigmin.csv") is not None:
        d = pd.concat([d, read("e13-bigmin.csv")], ignore_index=True)
    base = pd.concat([read("e12-big.csv"), read("e12-bigscale.csv")], ignore_index=True)
    allr = pd.concat([d, base], ignore_index=True)
    budgets = {}
    for _, group in e12a.e12.BIG:
        budgets.update(group)
    rules = ["pdcfr+", CHOSEN, QUARTER] + [r for r in NEW if r in set(d.rule)]
    marks = [2000, 5000, 10_000, 20_000, 50_000]
    out += ["## The six big games", "", "log10 NashConv at each checkpoint up to the game's budget.", "",
            "| Game | Rule | " + " | ".join(f"{m:,}" for m in marks) + " |", "|---|---|" + "---|" * len(marks)]
    last = {}
    for game in sorted(budgets, key=lambda g: budgets[g]):
        for rule in rules:
            x = allr[(allr.game == game) & (allr.rule == rule)].sort_values("steps")
            if x.empty:
                continue
            cells = []
            for m in marks:
                y = x[x.steps <= m + 5]
                if m > budgets[game] + 5 or y.empty:
                    cells.append("")
                    continue
                cells.append(f"{np.log10(max(min(y.nash_conv.iloc[-1], y.nash_conv_last.iloc[-1]), 1e-15)):.2f}")
            last[(game, rule)] = np.log10(max(min(x.nash_conv.iloc[-1], x.nash_conv_last.iloc[-1]), 1e-15))
            out.append(f"| `{game}` | {NAMES[rule]} | " + " | ".join(cells) + " |")
    out += ["", "| Rule | Against | Ratio at the budget | Ahead 10x | Behind 10x |", "|---|---|---|---|---|"]
    for rule in rules[3:]:
        for other in ["pdcfr+", CHOSEN, QUARTER]:
            diffs = [last[(g, rule)] - last[(g, other)] for g in budgets if (g, rule) in last and (g, other) in last]
            out.append(f"| {NAMES[rule]} | {NAMES[other]} | {10 ** np.mean(diffs):.3g} | {sum(x <= -1 for x in diffs)} | {sum(x >= 1 for x in diffs)} |")
    out.append("")


def main():
    out = ["# E13 tables", ""]
    for part in (hard, mixed, long, big):
        part(out)
    (RESULTS / "e13-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in ["e13-hard.csv", "e13-mixed.csv", "e13-long.csv", "e13-big.csv", "e13-big-events.csv", "e13-bigmin.csv", "e13-bigmin-events.csv", "e13-probe.csv", "e13-probe2.csv"]:
        raw = RESULTS / name
        packed = Path(str(raw) + ".gz")
        if raw.exists():
            if packed.exists():
                with gzip.open(packed, "rb") as g:
                    if g.read() == raw.read_bytes():
                        continue
            with open(raw, "rb") as f, gzip.open(packed, "wb") as g:
                shutil.copyfileobj(f, g)
    print("\n".join(out))


if __name__ == "__main__":
    main()
