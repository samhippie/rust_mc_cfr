"""Topic 29 stage 1's tables, from results/t29-*.csv(.gz) -> results/t29-tables.md

    python analysis/t29_tables.py

Every level is NashConv over the payoff range: the geometric mean of the readings in the last fifth of the passes.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import t29_games  # noqa: E402
import t29_runs  # noqa: E402
from t29_runs import ETA, ETAS, MARKS, RECIPES  # noqa: E402

RESULTS, OUT = ROOT / "results", ["# Topic 29, stage 1: mirror descent without a network", ""]
FAST, HELD, FADE = (0.4, 10, "hold"), (0.1, 100, "hold"), t29_runs.FADE
G = pd.read_csv(RESULTS / "t29-games.csv").set_index("game")
SHORT = {t29_games.SHOWN: " shown", "+noise:0.3:898": "+noise", "+skew:2:883+drop:0.25:838": "+skew+drop", "+skew:1:891": "+skew"}


def say(*lines):
    OUT.extend(lines)


def table(head, rows):
    say("| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows), "")


def short(game):
    for a, b in SHORT.items():
        game = game.replace(a, b)
    return f"`{game}`"


def label(r):
    return f"α {r[0]}, " + ("fading" if r[2] == "fade" else f"N = {r[1]}")


def read(name):
    d = pd.read_csv(RESULTS / name)
    d["recipe"] = list(zip(d.alpha, d.every, d.pull))
    return d


def geo(x):
    return np.exp(np.log(x).mean())


e = read("t29-exact.csv.gz")
L = e.set_index(["eta", "policy", "recipe", "budget", "game"]).sort_index()


def level(eta, recipe, budget, policy="last", column="level"):
    return L.loc[(eta, policy, recipe, budget), column]


s = read("t29-step.csv")
s = s[s.policy == "last"]
say("## Step size", "", "log10 of the level after 1,000 passes on the two games outside the list, mean over the six recipes.", "")
table(["Step size", *(f"`{g}`" for g in t29_games.STEP), "Both"], [[v, *(f"{np.log10(x[x.game == g].level).mean():.2f}" for g in t29_games.STEP), f"{np.log10(x.level).mean():.2f}"]
      for v, x in s[s.pull == "hold"].groupby("eta")])
say(f"Chosen: {ETA}.", "")

say("## P1a: is time a limit?", "", "α 0.1, N = 100. Level of the last policy at 300 passes over the level at 10,000.", "")
free = [g for g in G.index if G.group[g] != "step" and "hint2" not in g]
counted = [g for g in free if g not in t29_games.PILOT]
rows = []
for eta in ETAS:
    x = (level(eta, HELD, 300) / level(eta, HELD, 10_000))[counted]
    rows.append([f"{eta}" + (" (chosen)" if eta == ETA else ""), len(x), (x >= 2).sum(), (x < 1.25).sum(), f"{x.median():.1f}", f"{geo(x):.1f}", f"{x.min():.2f}, {short(x.idxmin())}"])
table(["Step size", "Games counted", "2x or more", "under 1.25x", "Median", "Geometric mean", "Least"], rows)

say("### Levels", "", f"Step size {ETA}, α 0.1, N = 100, last policy.", "")
order = [g for g in G.index if G.group[g] != "step"]
table(["Game", "Nodes", *(f"{m:,}" for m in MARKS), "300 over 10,000"], [[short(g) + ("" if g in counted or "hint2" in g else " (pilot)"), f"{G.nodes[g]:,}", *(f"{level(ETA, HELD, m)[g]:.1e}" for m in MARKS), f"{level(ETA, HELD, 300)[g] / level(ETA, HELD, 10_000)[g]:.1f}"] for g in order])
say("Geometric mean over the 18 games without a hint, by recipe and policy:", "")
for policy, name in (("last", "Last policy"), ("mean", "Mean of all passes"), ("recent", "Weight 0.99 on the past")):
    say(f"**{name}**", "")
    table(["Recipe", *(f"{m:,}" for m in MARKS), "300 over 10,000"], [[label(r), *(f"{geo(level(ETA, r, m, policy)[free]):.1e}" for m in MARKS), f"{geo(level(ETA, r, 300, policy)[free] / level(ETA, r, 10_000, policy)[free]):.1f}"] for r in [*RECIPES, FADE]])
say("How far single readings of the last policy lie from the level (typical factor, exp of the mean absolute log ratio of NashConv at the last pass to the level):", "")
table(["Recipe", *(f"{m:,}" for m in MARKS)], [[label(r), *(f"{np.exp(np.abs(np.log(level(ETA, r, m, column='at')[free] / level(ETA, r, m)[free])).mean()):.2f}" for m in MARKS)] for r in [*RECIPES, FADE]])

say("## P2's ruler: does the ranking of the six recipes repeat?", "", "Spearman between the last fifth and the fifth before it, 22 games, last policy; below it the same for the average with weight 0.99, and against the ranking at 10,000 passes.", "")
rank = lambda eta, m, column, policy: pd.DataFrame({r: level(eta, r, m, policy, column)[order] for r in RECIPES})  # noqa: E731
rows = []
for policy, name in (("last", "last policy"), ("recent", "weight 0.99")):
    for eta in ETAS:
        for m in MARKS:
            now, before, end = rank(eta, m, "level", policy), rank(eta, m, "before", policy), rank(eta, 10_000, "level", policy)
            a = pd.Series({g: spearmanr(now.loc[g], before.loc[g])[0] for g in order})
            b = pd.Series({g: spearmanr(now.loc[g], end.loc[g])[0] for g in order})
            rows.append([name, eta, f"{m:,}", f"{a.median():.2f}", f"{(a >= .7).sum()} of {len(a)}", f"{(a[t29_games.SIX] >= .7).sum()} of 6", f"{b.median():.2f}"])
table(["Policy", "Step size", "Passes", "Median Spearman", "Games at 0.7 or more", "of stage 2's six", "Median Spearman with the ranking at 10,000"], rows)
say(f"The best recipe's count, step size {ETA}, last policy:", "")
table(["Recipe", *(f"{m:,}" for m in MARKS)], [[label(r), *((rank(ETA, m, "level", "last").idxmin(axis=1).map(lambda x, r=r: x == r)).sum() for m in MARKS)] for r in RECIPES])

say("## P3: nearly exact against exact hints", "", "10,000 passes. A case counts if the exact hint ends at least 10 times below no hint.", "")
rows = []
for eta in ETAS:
    for base in ("leduc", "signal:seed=48"):
        for r in (HELD, FADE):
            none, near, exact = (level(eta, r, 10_000)[base + h] for h in ("", ":hint2=0.999", ":hint2=1"))
            at = {m: level(eta, r, m)[base + ":hint2=0.999"] / level(eta, r, m)[base + ":hint2=1"] for m in MARKS}
            rows.append([eta, f"`{base}`", label(r), f"{none:.1e}", f"{near:.1e}", f"{exact:.1e}", f"{none / exact:,.0f}", "yes" if none >= 10 * exact else "no", f"**{near / exact:,.0f}**", *(f"{at[m]:.1f}" for m in MARKS[:4])])
table(["Step size", "Game", "Recipe", "No hint", "0.999", "Exact", "No hint over exact", "Counts", "0.999 over exact", *(f"at {m:,}" for m in MARKS[:4])], rows)

say(f"The same ratio, 0.999 over exact, for the averages; step size {ETA}:", "")
rows = []
for policy, name in (("last", "last policy"), ("recent", "weight 0.99"), ("mean", "mean of all passes")):
    for base in ("leduc", "signal:seed=48"):
        x = {(r, m): level(ETA, r, m, policy)[base + ":hint2=0.999"] / level(ETA, r, m, policy)[base + ":hint2=1"] for r in (*RECIPES, FADE) for m in (300, 10_000)}
        rows.append([name, f"`{base}`", *(f"{x[r, m]:,.1f}" for r in (HELD, FADE, FAST) for m in (300, 10_000))])
table(["Policy", "Game", *(f"{label(r)}, {m:,}" for r in (HELD, FADE, FAST) for m in (300, 10_000))], rows)

say("## What the choice of pull is worth", "", f"Worst of the six recipes over the best one, per game, step size {ETA}, last policy; the 18 games without a hint.", "")
rows = []
for m in MARKS:
    x = rank(ETA, m, "level", "last").loc[free]
    means = np.log(x).mean()
    rows.append([f"{m:,}", f"{(x.max(axis=1) / x.min(axis=1)).median():.1f}", f"{np.exp(means.max() - means.min()):.1f}", f"{geo(level(ETA, HELD, m)[free] / level(ETA, FADE, m)[free]):.1f}"])
table(["Passes", "Median over games", "Between the recipes' means", "α 0.1, N = 100 held over fading"], rows)

say("## Hidden types (P5 at rung 1, no verdict yet)", "", f"Level with hidden types over the level with them shown, step size {ETA}.", "")
table(["Duel", *(f"{label(r)}, {m:,}" for r in (HELD, FAST) for m in (300, 10_000))],
      [[f"`{g}`", *(f"{level(ETA, r, m)[g] / level(ETA, r, m)[g + t29_games.SHOWN]:.2f}" for r in (HELD, FAST) for m in (300, 10_000))] for g in t29_games.DUELS])

if (RESULTS / "t29-sampled.csv.gz").exists():
    d = read("t29-sampled.csv.gz")
    say("## Rung 2: sampled play", "", f"Level from sampled play over the exact one, step size {ETA}, geometric mean over 4 seeds.", "")
    for policy, name in (("last", "Last policy"), ("recent", "Weight 0.99 on the past"), ("mean", "Mean of all passes")):
        rows = []
        for r in (HELD, FAST):
            for m in (150, 300, 1000, 3000):
                for k in (100, 1000, 10_000, 100_000):
                    x = d[(d.policy == policy) & (d.recipe == r) & (d.budget == m) & (d.batch == k)]
                    if len(x):
                        x = x.groupby("game")["level"].apply(geo) / level(ETA, r, m, policy)[t29_games.SIX]
                        rows.append([label(r), f"{m:,}", f"{k:,}", *(f"{x[g]:.2f}" for g in t29_games.SIX), f"**{geo(x):.2f}**", (x <= 1.5).sum()])
        say(f"**{name}**", "")
        table(["Recipe", "Passes", "Traversals a pass", *map(short, t29_games.SIX), "Mean", "Games within 1.5x"], rows)

(RESULTS / "t29-tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
print("wrote results/t29-tables.md")
