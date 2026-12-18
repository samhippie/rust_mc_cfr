"""E15: after E14, cheapest first

    python analysis/e15.py      (writes results/e15-tables.md)

fresh2      Twelve more big games no rule was designed against: R/sparse, the quarter and
            the switch at 3, at budgets by size as E14's six fresh games.
gain        `/gain:10:C` (E12's cycle model per infoset) on R/sparse: the screen of C on
            the 192 mixed games, then the chosen C on the hard, stalled and big games.
trend       `/trend` (E12's trend restart) with the quarter on the four sets, and with
            R/sparse on the 192.
Ratios are geometric means of NashConv (log10 of the better of the average or restart point
and the last iterate, floored at -15), below 1 in the rule's favour.
"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e14_analysis", HERE / "e14.py")
e14a = importlib.util.module_from_spec(spec)
sys.modules["e14_analysis"] = e14a
spec.loader.exec_module(e14a)
read, FLOOR, e10, RESULTS, CHOSEN, e12a = e14a.read, e14a.FLOOR, e14a.e10, e14a.RESULTS, e14a.CHOSEN, e14a.e12a
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
QUARTER, SWITCH = e14a.QUARTER, e14a.SWITCH
GAIN = f"pdcfr+/gain:10:0.3{T}"
NAMES = {CHOSEN: "R/sparse", QUARTER: "quarter", SWITCH: "switch, 3", GAIN: "gain, 0.3",
         f"pdcfr+/gain:10:0.5{T}": "gain, 0.5", f"pdcfr+/gain:10:0.7{T}": "gain, 0.7",
         QUARTER + "/trend": "quarter + trend", CHOSEN + "/trend": "R/sparse + trend"}
FRESH2 = {"goofspiel:6:payoff=points": 5000, "goofspiel:6:info=winners:payoff=points": 5000, "leduc:ranks=5:rounds=3": 10_000,
          "leduc:ranks=8:suits=3": 20_000, "leduc:ranks=6:suits=4": 20_000, "leduc:ranks=11": 20_000, "leduc:ranks=11+skew:1": 20_000,
          "leduc:ranks=10:independent=1": 50_000, "leduc:ranks=10:table=7": 50_000, "leduc:ranks=9+mistake:10:0.5": 50_000,
          "liars-dice:dice=1-2:sides=4": 50_000, "duel:seed=201:stages=4": 50_000}


def scored(names):
    d = pd.concat([read(n) for n in names if (RESULTS / n).exists() or (RESULTS / (n + ".gz")).exists()], ignore_index=True)
    d["s"] = np.log10(np.minimum(d.nash_conv, d.nash_conv_last).clip(lower=10.0 ** FLOOR))
    return d


def at_budget(d, budgets, rules):
    """game x rule: the score at the game's budget (NaN where the run is missing or short)"""
    out = pd.DataFrame(index=list(budgets), columns=rules, dtype=float)
    for game, budget in budgets.items():
        for rule in rules:
            x = d[(d.game == game) & (d.rule == rule)]
            if len(x) and x.steps.max() >= budget - 5:
                out.loc[game, rule] = e14a.at(x, budget)
    return out


def table(out, q, title, against=(CHOSEN, QUARTER)):
    """Per rule: its mean, its geometric-mean ratio to each rule in `against`, and on how
    many games it is 10 times or more behind each, over the games all of them have"""
    rules = [r for r in q.columns if q[r].notna().any()]
    against = [a for a in against if a in rules]
    out += [title, "", "| Rule | Mean log10 | " + " | ".join(f"Against {NAMES[a]}" for a in against) + " | "
            + " | ".join(f"10x behind {NAMES[a]}" for a in against) + " | Games | At the floor |",
            "|---|---|" + "---|" * (2 * len(against) + 2)]
    for r in rules:
        v = q[r]
        ok = v.notna()
        for a in against:
            ok &= q[a].notna()
        diffs = [(v - q[a])[ok] for a in against]
        out.append(f"| {NAMES[r]} | {v[ok].mean():.2f} | " + " | ".join(e10.ratio(d.mean()) for d in diffs) + " | "
                   + " | ".join(str((d >= 1).sum()) for d in diffs) + f" | {ok.sum()} | {(v[ok] <= FLOOR + 0.01).sum()} |")
    out.append("")


def per_game(out, q, budgets):
    rules = [r for r in q.columns if q[r].notna().any()]
    out += ["| Game | Budget | " + " | ".join(NAMES[r] for r in rules) + " |", "|---|---|" + "---|" * len(rules)]
    for game in budgets:
        out.append(f"| `{game}` | {budgets[game]:,} | " + " | ".join(f"{q.loc[game, r]:.2f}" for r in rules) + " |")
    out.append("")


def fresh2(out):
    out += ["## Twelve more fresh big games, and the gain on all 18", ""]
    rules, against = [CHOSEN, QUARTER, SWITCH, GAIN], (CHOSEN, QUARTER, SWITCH)
    q = at_budget(scored(["e15-fresh2.csv", "e15-gainfresh.csv"]), FRESH2, rules)
    table(out, q, "**At their budgets**", against)
    per_game(out, q, FRESH2)
    # with E14's six fresh games and E11's six big games
    first = at_budget(scored(["e12-big.csv", "e12-bigscale.csv", "e13-big.csv", "e15-big.csv"]), e14a_big_budgets(), rules)
    six = at_budget(scored(["e14-fresh.csv", "e15-gainfresh.csv"]), e14a.FRESH, rules)
    table(out, six, "**E14's six fresh big games**", against)
    per_game(out, six, e14a.FRESH)
    for title, parts in [("**The 18 fresh big games (E14's six and these twelve)**", [six, q]), ("**All 24 big games**", [first, six, q])]:
        table(out, pd.concat(parts), title, against)


def e14a_big_budgets():
    budgets = {}
    for _, group in e12a.e12.BIG:
        budgets.update(group)
    return budgets


def mixed_halves(names, rules, over=0):
    """Half A and half B of the 192 mixed games, and game x rule: the score at 5,000
    iterations. A run whose last point lands up to `over` past 5,000 (a restart check can
    take it to 5,001) counts there too; E15 and E16 dropped those (over 0)."""
    ref = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
    d = pd.concat([ref[ref.rule == CHOSEN], read("e12-halfscale.csv")] + [read(n) for n in names], ignore_index=True)
    d = d[(d.steps >= 5000) & (d.steps <= 5000 + over)]
    d["s"] = np.log10(np.minimum(d.nash_conv, d.nash_conv_last).clip(lower=10.0 ** FLOOR))
    q = d.pivot_table(index="game", columns="rule", values="s")
    games = sorted(set(read("e15-mixed.csv").game))
    q = q.loc[games, [r for r in rules if r in q.columns]]
    return e10.halves(q.index), q


def sets(out):
    out += ["## The gain and the trend on the four sets", ""]
    rules = [CHOSEN, QUARTER, SWITCH] + [r for r in NAMES if "/gain" in r or "/trend" in r]
    (a, b), q = mixed_halves(["e13-mixed.csv", "e15-mixed.csv"], rules)
    table(out, q.loc[list(a)], "**The 192 mixed games at 5,000 iterations, half A** (the screen of C)", (CHOSEN, QUARTER, SWITCH))
    table(out, q.loc[list(b)], "**Half B**", (CHOSEN, QUARTER, SWITCH))
    small = [CHOSEN, QUARTER, SWITCH, GAIN, QUARTER + "/trend"]
    hard = scored(["e12-long.csv", "e12-quarter-hard.csv", "e13-hard.csv", "e15-hard.csv"])
    table(out, at_budget(hard, {g: 100_000 for g in dict.fromkeys(e12a.e12.HARD)}, small), "**The 14 hard games at 100,000 iterations**", (CHOSEN, QUARTER, SWITCH))
    long = scored(["e11-long.csv", "e12-quarterlong.csv", "e13-long.csv", "e15-long.csv"])
    table(out, at_budget(long, {g: 50_000 for g in sorted(set(read("e13-long.csv").game))}, small), "**E11's 69 stalled games at 50,000 iterations**", (CHOSEN, QUARTER, SWITCH))
    big = scored(["e12-big.csv", "e12-bigscale.csv", "e13-big.csv", "e15-big.csv"])
    qb = at_budget(big, e14a_big_budgets(), small)
    table(out, qb, "**The six big games at their budgets**", (CHOSEN, QUARTER, SWITCH))
    per_game(out, qb, e14a_big_budgets())


def main():
    out = ["# E15 tables", ""]
    for part in (fresh2, sets):
        try:
            part(out)
        except (FileNotFoundError, KeyError, ValueError) as error:
            out += [f"({part.__name__}: not run yet: {error})", ""]
    (RESULTS / "e15-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in ["e15-fresh2.csv", "e15-fresh2-events.csv", "e15-gainfresh.csv", "e15-gainfresh-events.csv", "e15-mixed.csv", "e15-hard.csv", "e15-long.csv", "e15-big.csv", "e15-big-events.csv"]:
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
