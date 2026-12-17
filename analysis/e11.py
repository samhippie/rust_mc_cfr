"""Tables for E11 (experiments/e11.py): results/e11-tables.md"""

import gzip
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e11  # noqa: E402

spec = importlib.util.spec_from_file_location("analysis_e10", ROOT / "analysis" / "e10.py")
e10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e10)

RESULTS = ROOT / "results"
FLOOR = e10.FLOOR
BASE = e11.BASE


def versus(name, score, base, games):
    delta = score[games] - base[games]
    return (f"| {name} | {score[games].mean():.2f} | {e10.ratio(delta.mean())} | {(delta < -0.01).mean():.0%} | "
            f"{(delta > 0.01).mean():.0%} | {e10.ratio(delta.max())} | {int((score[games] <= FLOOR).sum())} |")


def guards(out):
    d = pd.concat([pd.read_csv(e10.source("e10-full.csv")), pd.read_csv(e10.source("e11-guards.csv"))])
    at = {n: e10.scores(d, n) for n in (1000, 1778, 3162, 5000)}
    p = at[5000]
    a, b = e10.halves(p.index)
    chosen = min(e11.GUARDS, key=lambda v: p.loc[a, v].mean())
    out += ["## Guards against bad restarts", "",
            f"{len(p)} mixed games, 5,000 iterations with checks counted. The unguarded rule is E10's choice, "
            f"`{BASE}`. Ratios are of NashConv to `pdcfr+`'s on the same games; \"worst\" is the largest.", "",
            "| Rule | Half A: mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor | "
            "Half B: mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rule in [BASE] + e11.GUARDS + ["pdcfr+", "pcfr+"]:
        mark = " (chosen: lowest mean on half A)" if rule == chosen else ""
        cells = [versus("", p[rule], p["pdcfr+"], games).split(" | ", 1)[1].rstrip(" |") for games in (a, b)]
        out.append(f"| `{rule}`{mark} | {cells[0]} | {cells[1]} |")
    out.append("")

    delta = p.loc[b, chosen] - p.loc[b, BASE]
    out += [f"`{chosen}` against the unguarded rule on half B: geometric mean ratio {e10.ratio(delta.mean())}, "
            f"ahead on {(delta < -0.01).mean():.0%} of games and behind on {(delta > 0.01).mean():.0%}, "
            f"largest loss {e10.ratio(delta.max())}, largest gain {e10.ratio(delta.min())}.", ""]

    out += ["**Splitting the budget between `pdcfr+` and the restart rule** (from the same runs' checkpoints: one "
            "for 1,778 iterations and the other for 3,162, 4,940 in all, scoring the better; against `pdcfr+` for "
            "5,000)", "",
            "| Half | Runs | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |", "|---|---|---|---|---|---|---|---|"]
    splits = [("the restart rule for 5,000", p[BASE]),
              ("`pdcfr+` 1,778 + restart rule 3,162", np.minimum(at[1778]["pdcfr+"], at[3162][BASE])),
              ("`pdcfr+` 3,162 + restart rule 1,778", np.minimum(at[3162]["pdcfr+"], at[1778][BASE])),
              ("`pdcfr+` for 3,162 alone", at[3162]["pdcfr+"])]
    for half, games in (("A", a), ("B", b)):
        for name, score in splits:
            out.append(f"| {half} " + versus(name, score, p["pdcfr+"], games))
    out.append("")
    return chosen, p


def long_runs(out, chosen, short):
    path = e10.source("e11-long.csv")
    if not path.exists():
        return
    d = pd.read_csv(path)
    rules = ["pdcfr+", "pcfr+", BASE, chosen]
    budgets = [10000, 17783, 31623, 50000]
    games = sorted(d.game.unique())
    _, b = e10.halves(short.index)
    out += ["## 50,000 iterations", "",
            f"The {len(games)} games where `pdcfr+` stops short of the floor at 5,000 (E9), run ten times longer. "
            "The 5,000 column is from the guard runs above.", "",
            "**Games at the floor, of " + str(len(games)) + "**", "",
            "| Rule | 5,000 | " + " | ".join(f"{n:,}" for n in budgets) + " |", "|---|" + "---|" * (len(budgets) + 1)]
    at = {n: e10.scores(d, n) for n in budgets}
    at[5000] = short.loc[games]
    for rule in rules:
        out.append(f"| `{rule}` | " + " | ".join(str(int((at[n][rule] <= FLOOR).sum())) for n in [5000] + budgets) + " |")
    out += ["", "**Mean log10 NashConv**", "", "| Rule | 5,000 | " + " | ".join(f"{n:,}" for n in budgets) + " |",
            "|---|" + "---|" * (len(budgets) + 1)]
    for rule in rules:
        out.append(f"| `{rule}` | " + " | ".join(f"{at[n][rule].mean():.2f}" for n in [5000] + budgets) + " |")
    out.append("")
    for name, part in (("all", games), ("half B only", [g for g in games if g in b])):
        out += [f"**Against `pdcfr+` at the same budget, {name} ({len(part)} games)**", "",
                "| Rule | Budget | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |", "|---|---|---|---|---|---|---|---|"]
        for rule in rules[1:]:
            for n in [5000, 10000, 50000]:
                out.append(f"| `{rule}` | {n:,} " + versus("", at[n][rule], at[n]["pdcfr+"], part)[2:])
        out.append("")
    p = at[50000]
    worst = (p[BASE] - p["pdcfr+"]).sort_values(ascending=False)
    out += ["**The restart rule's largest losses and gains at 50,000** (log10 NashConv: rule, `pdcfr+`; and at 5,000)", ""]
    for g in list(worst.index[:5]) + list(worst.index[-5:]):
        out.append(f"- `{g}`: {p.loc[g, BASE]:.1f}, {p.loc[g, 'pdcfr+']:.1f}; at 5,000 {at[5000].loc[g, BASE]:.1f}, {at[5000].loc[g, 'pdcfr+']:.1f}")
    lost = [g for g in games if at[5000].loc[g, BASE] - at[5000].loc[g, "pdcfr+"] > 1]
    out += ["", f"Of the {len(lost)} games where the restart rule was 10 times or more behind `pdcfr+` at 5,000, it is "
            f"within 10 times at 50,000 on {sum(p.loc[g, BASE] - p.loc[g, 'pdcfr+'] <= 1 for g in lost)} and at the floor on "
            f"{sum(p.loc[g, BASE] <= FLOOR for g in lost)} (`pdcfr+` on {sum(p.loc[g, 'pdcfr+'] <= FLOOR for g in lost)}).", ""]


def big_games(out, chosen):
    path = e10.source("e11-big.csv")
    if not path.exists():
        return
    d = pd.read_csv(path)
    rules = ["pdcfr+", "pcfr+", BASE, chosen]
    out += ["## Bigger games", "", "2,000 iterations with checks counted; NashConv of the best of the answer and the last iterate.", "",
            "| Game | Budget | " + " | ".join(f"`{r}`" for r in rules) + " |", "|---|---|" + "---|" * len(rules)]
    for n in (562, 1000, 2000):
        sub = d[d.steps <= n + 5]
        last = sub.loc[sub.groupby(["game", "rule"]).steps.idxmax()]
        best = last.assign(best=np.minimum(last.nash_conv, last.nash_conv_last)).pivot_table(index="game", columns="rule", values="best")
        for g in e11.BIG:
            if g in best.index:
                out.append(f"| `{g}` | {n:,} | " + " | ".join(f"{best.loc[g, r]:.2e}" for r in rules) + " |")
    out.append("")


def main():
    out = ["# E11: guards against bad restarts, longer budgets and bigger games", ""]
    chosen, short = guards(out)
    long_runs(out, chosen, short)
    big_games(out, chosen)
    (RESULTS / "e11-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    for name in ("e11-guards.csv", "e11-long.csv", "e11-big.csv"):
        raw = RESULTS / name
        if raw.exists():
            with open(raw, "rb") as f, gzip.open(str(raw) + ".gz", "wb") as g:
                shutil.copyfileobj(f, g)


if __name__ == "__main__":
    main()
