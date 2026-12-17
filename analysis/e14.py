"""E14: what's left after E13, cheapest first

    python analysis/e14.py      (writes results/e14-tables.md)

warm-up     R/sparse with no restart checks before iteration 100 (/warmup:100).
fresh       Six big games no rule was designed against (experiments/e14.py fresh).
portfolio   Run the restart rule (R/sparse) and its quarter-scaled version each for half the
            budget and answer with the better: is that safer than the switch? From the
            curves already run (E9 to E13), no new runs. The value at half the budget is
            interpolated in log10 NashConv against log iterations between the checkpoints
            around it (a factor 1.78 apart); "conservative" takes the checkpoint before it.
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
read, FLOOR, e10, RESULTS, CHOSEN = e12a.read, e12a.FLOOR, e12a.e10, e12a.RESULTS, e12a.CHOSEN
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
QUARTER = "pdcfr+/guess:cur:1:0.25" + T
SWITCH = CHOSEN + "/switch:0.25:3"
SWITCH_MIN = SWITCH + ":1000"
WARMUP = CHOSEN + "/warmup:100"


def curves(names):
    d = pd.concat([read(n) for n in names], ignore_index=True)
    d["s"] = np.log10(np.minimum(d.nash_conv, d.nash_conv_last).clip(lower=10.0 ** FLOOR))
    return d


def at(x, step, conservative=False):
    """log10 NashConv of one run at `step`: interpolated, or the checkpoint before"""
    x = x.sort_values("steps")
    before = x[x.steps <= step + 5]
    after = x[x.steps >= step - 5]
    if before.empty or after.empty:
        return np.nan
    b, a = before.iloc[-1], after.iloc[0]
    if conservative or a.steps == b.steps:
        return b.s
    w = (np.log(step) - np.log(b.steps)) / (np.log(a.steps) - np.log(b.steps))
    return (1 - w) * b.s + w * a.s


def scores(d, budgets):
    """Per game: each rule at its budget, and the portfolio of R and the quarter at half"""
    rows = []
    for game, budget in budgets.items():
        g = d[d.game == game]
        row = {"game": game}
        for rule, name in [(CHOSEN, "R"), (QUARTER, "Q"), (SWITCH, "S"), (SWITCH_MIN, "Smin"), (WARMUP, "W")]:
            x = g[g.rule == rule]
            row[name] = at(x, budget) if len(x) and x.steps.max() >= budget - 5 else np.nan
        halves = [at(g[g.rule == r], budget / 2) for r in (CHOSEN, QUARTER)]
        safe = [at(g[g.rule == r], budget / 2, True) for r in (CHOSEN, QUARTER)]
        row["P"] = min(halves)
        row["Pc"] = min(safe)
        rows.append(row)
    return pd.DataFrame(rows).set_index("game")


NAMES = {"R": "R/sparse", "Q": "quarter", "S": "switch, 3", "Smin": "switch, 3, min 1,000", "W": "warm-up 100", "P": "portfolio", "Pc": "portfolio, conservative"}


def table(out, q, title):
    rules = [r for r in NAMES if r in q and q[r].notna().any()]
    out += [title, "", "| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |",
            "|---|---|---|---|---|---|---|---|"]
    best = q[["R", "Q"]].min(axis=1)
    for r in rules:
        v = q[r]
        ok = v.notna()
        dr, dq, db = (v - q.R)[ok], (v - q.Q)[ok], (v - best)[ok]
        out.append(f"| {NAMES[r]} | {v[ok].mean():.2f} | {e10.ratio(dr.mean())} | {e10.ratio(dq.mean())} | {(dr >= 1).sum()} | {(dq >= 1).sum()} | "
                   f"{(db >= 1).sum()} of {ok.sum()} | {(v[ok] <= FLOOR + 0.01).sum()} |")
    out.append("")


def portfolio(out):
    out += ["## A portfolio of the two scales, and a warm-up", "", "Warm-up 100 makes no restart checks before iteration 100; half A of the 192 chose 100 of 20, 100 and 300.", ""]
    hard = curves(["e12-long.csv", "e12-quarter-hard.csv", "e13-hard.csv", "e14-hard.csv"])
    table(out, scores(hard, {g: 100_000 for g in dict.fromkeys(e12a.e12.HARD)}), "**The 14 hard games at 100,000 iterations**")
    ref = pd.concat([read("e9-full.csv"), read("e11-guards.csv")])
    mixed = pd.concat([ref[ref.rule == CHOSEN], read("e12-halfscale.csv"), read("e13-mixed.csv"), read("e14-mixed.csv")], ignore_index=True)
    mixed["s"] = np.log10(np.minimum(mixed.nash_conv, mixed.nash_conv_last).clip(lower=10.0 ** FLOOR))
    games = sorted(set(read("e13-mixed.csv").game))
    q = scores(mixed, {g: 5000 for g in games})
    a, b = e10.halves(q.index)
    table(out, q.loc[list(a)], "**The 192 mixed games at 5,000 iterations, half A**")
    table(out, q.loc[list(b)], "**Half B**")
    long = curves(["e11-long.csv", "e12-quarterlong.csv", "e13-long.csv", "e14-long.csv"])
    table(out, scores(long, {g: 50_000 for g in sorted(set(read("e13-long.csv").game))}), "**E11's 69 stalled games at 50,000 iterations**")
    big = curves(["e12-big.csv", "e12-bigscale.csv", "e13-big.csv", "e13-bigmin.csv", "e14-big.csv"])
    budgets = {}
    for _, group in e12a.e12.BIG:
        budgets.update(group)
    qb = scores(big, budgets)
    table(out, qb, "**The six big games at their budgets**")
    out += ["| Game | Budget | " + " | ".join(NAMES[r] for r in NAMES) + " |", "|---|---|" + "---|" * len(NAMES)]
    for game in sorted(budgets, key=budgets.get):
        out.append(f"| `{game}` | {budgets[game]:,} | " + " | ".join(f"{qb.loc[game, r]:.2f}" for r in NAMES) + " |")
    out.append("")


FRESH = {"goofspiel:6:info=winners": 5000, "liars-dice:sides=7:wild=0": 20_000, "leduc:ranks=12": 20_000,
         "leduc:ranks=7:suits=3": 50_000, "leduc:ranks=9:bets=3-3": 50_000, "liars-dice:sides=6:wild=0": 50_000}


def fresh(out):
    out += ["## Six fresh big games", "", "Other versions of the lab's families, 0.3 to 2.7 million nodes, that no rule was designed against.", ""]
    d = curves(["e14-fresh.csv"])
    q = scores(d, FRESH).drop(columns=["P", "Pc"])
    table(out, q, "**At their budgets**")
    rules = [r for r in NAMES if r in q and q[r].notna().any()]
    out += ["| Game | Budget | " + " | ".join(NAMES[r] for r in rules) + " |", "|---|---|" + "---|" * len(rules)]
    for game in FRESH:
        out.append(f"| `{game}` | {FRESH[game]:,} | " + " | ".join(f"{q.loc[game, r]:.2f}" for r in rules) + " |")
    out.append("")


def main():
    out = ["# E14 tables", ""]
    portfolio(out)
    fresh(out)
    (RESULTS / "e14-tables.md").write_text("\n".join(out), encoding="utf-8")
    for name in ["e14-mixed.csv", "e14-hard.csv", "e14-long.csv", "e14-big.csv", "e14-big-events.csv", "e14-fresh.csv", "e14-fresh-events.csv"]:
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
