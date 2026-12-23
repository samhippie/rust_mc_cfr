"""Topic 29's tables, from results/t29-*.csv(.gz) -> results/t29-tables.md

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

say(f"The same ratio, 0.999 over exact, for the averages; step size {ETA}. The mean of all passes still carries the early ones, so it can't tell games or recipes apart and its small ratios are no limit on P3 (an average over the second half shows the harm in full, see the topic).", "")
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

if (RESULTS / "t29-learn.csv.gz").exists():
    import t29_learn_runs  # noqa: E402
    from t29_views import SIX  # noqa: E402

    say("# Stage 2: episodes, clipping and a network", "", "Rung 3 has a number per infoset and action, rung 4 a network of two hidden layers of 64. Levels are geometric means over 4 seeds.", "")
    d = pd.read_csv(RESULTS / "t29-rates.csv")
    d = d[(d.policy == "last") & (d.budget == 1000)]
    say("## Settings", "", "log10 of the level at 1,000 passes on the two games outside the list, mean over two recipes and two seeds, 10,000 episodes a pass.", "")
    for rung in (3, 4):
        x = np.log10(d[d.rung == rung].level).groupby([d.rate, d.epochs]).mean().unstack()
        say(f"**Rung {rung}**, chosen: rate {t29_learn_runs.RATES[rung][0]:.2g}, {t29_learn_runs.RATES[rung][1]} epochs", "")
        table(["Rate", *(f"{c} epochs" for c in x)], [[f"{r:.2g}", *(f"{v:.2f}" for v in row)] for r, row in zip(x.index, x.values)])
    d = pd.read_csv(RESULTS / "t29-batch.csv")
    d = d[(d.policy == "last") & (d.budget == 1000)]
    x = np.exp(np.log(d.level).groupby([d.rung, d.game, d.batch]).mean()).unstack()
    say(f"Level by episodes a pass (two recipes, 4 seeds); chosen for both rungs: {t29_learn_runs.BATCH:,}.", "")
    table(["Rung", "Game", *(f"{b:,}" for b in x), "2,000 over 10,000", "10,000 over 50,000"], [[r, f"`{g}`", *(f"{v:.1e}" for v in row), f"{row[0] / row[1]:.2f}", f"{row[1] / row[2]:.2f}"] for (r, g), row in zip(x.index, x.values)])

    d = pd.read_csv(RESULTS / "t29-learn.csv.gz")
    d["game"] = d.game.replace("leduc:ranks=3", "leduc")
    six, recipes = [g.replace("leduc:ranks=3", "leduc") for g in SIX], t29_learn_runs.RECIPES

    def learned(rung, budget, policy, seeds=(1, 2, 3, 4)):
        """Games by recipes"""
        x = d[(d.rung == rung) & (d.budget == budget) & (d.policy == policy) & d.seed.isin(seeds)]
        x = np.exp(np.log(x.level).groupby([x.game, x.alpha, x.every]).mean()).unstack([1, 2])
        return x.loc[six, recipes]

    def exact(budget, policy):
        return pd.DataFrame({r: level(ETA, (*r, "hold"), budget, policy)[six] for r in recipes})

    say("## P1: is the network the limit?", "", "α 0.1, N = 100. Ratios are to rung 1 at the same number of passes.", "")
    for policy, name in (("last", "Last policy"), ("recent", "Weight 0.99 on the past")):
        for m in (1000, 300):
            r = (0.1, 100)
            e1, l3, l4 = exact(m, policy)[r], learned(3, m, policy)[r], learned(4, m, policy)[r]
            x = d[(d.rung == 4) & (d.budget == m) & (d.policy == policy) & (d.alpha == 0.1) & (d.every == 100)].groupby("game")["level"]
            say(f"**{name}, {m:,} passes:** rung 4 within 2x on {(l4 / e1 <= 2).sum()} of 6, more than 4x worse on {(l4 / e1 > 4).sum()}; rung 3 within 2x on {(l3 / e1 <= 2).sum()}, more than 4x worse on {(l3 / e1 > 4).sum()}.", "")
            table(["Game", "Rung 1", "Rung 3", "Rung 4", "Rung 3 over 1", "Rung 4 over 1", "Rung 4 over 3", "Rung 4's seeds, over 1"],
                  [[short(g), f"{e1[g]:.1e}", f"{l3[g]:.1e}", f"{l4[g]:.1e}", f"{l3[g] / e1[g]:.2f}", f"**{l4[g] / e1[g]:.2f}**", f"{l4[g] / l3[g]:.2f}", f"{x.min()[g] / e1[g]:.2f} to {x.max()[g] / e1[g]:.2f}"] for g in six]
                  + [["Geometric mean", "", "", "", f"{geo(l3 / e1):.2f}", f"**{geo(l4 / e1):.2f}**", f"{geo(l4 / l3):.2f}", ""]])

    say("### The other recipes", "", "Geometric means over the six games, last policy, 1,000 passes. The prediction was made for α 0.1, N = 100.", "")
    e1, l3, l4 = exact(1000, "last"), learned(3, 1000, "last"), learned(4, 1000, "last")
    table(["Recipe", "Rung 1", "Rung 3 over 1", "Rung 4 over 1", "Games within 2x", "Games over 4x", "Rung 4's best recipe on"],
          [[f"α {r[0]}, N = {r[1]}", f"{geo(e1[r]):.1e}", f"{geo(l3[r] / e1[r]):.2f}", f"**{geo(l4[r] / e1[r]):.2f}**", (l4[r] / e1[r] <= 2).sum(), (l4[r] / e1[r] > 4).sum(), sum(b == r for b in l4.idxmin(axis=1))] for r in recipes])
    pick = {"the exact table (rung 1)": e1, "rung 3": l3}
    say("Rung 4's level with the recipe that is best at another rung, over rung 4's own best:", "")
    table(["Recipe picked by", *map(short, six)], [[n, *(f"{l4.loc[g, x.loc[g].idxmin()] / l4.loc[g].min():.2f}" for g in six)] for n, x in pick.items()] + [["always α 0.1, N = 100", *(f"{l4.loc[g, (0.1, 100)] / l4.loc[g].min():.2f}" for g in six)]])
    x = pd.concat([pd.read_csv(RESULTS / "t29-larger.csv"), pd.read_csv(RESULTS / "t29-learn.csv.gz")])
    x = x[(x.policy == "last") & (x.budget == 1000) & (x.alpha == 0.1) & (x.every == 100)]
    x["game"] = x.game.replace("leduc:ranks=3", "leduc")
    x = np.exp(np.log(x["level"]).groupby([x.game, x.rung, x.batch]).mean()).unstack().dropna()
    say("After the fact: a larger batch on the two games over 2x, α 0.1, N = 100, over rung 1.", "")
    table(["Game", "Rung", *(f"{c:,} episodes" for c in x)], [[short(g), r, *(f"{v / e1.loc[g, (0.1, 100)]:.2f}" for v in row)] for (g, r), row in zip(x.index, x.values)])

    say("## P2: do recipes rank alike?", "", "Spearman over the six recipes, at the same number of passes.", "")
    row = lambda a, b: [spearmanr(a.loc[g], b.loc[g])[0] for g in six]  # noqa: E731
    for policy, name in (("last", "Last policy"), ("recent", "Weight 0.99 on the past")):
        for m in (1000, 300):
            one, three, four = exact(m, policy), learned(3, m, policy), learned(4, m, policy)
            rows = {"Rung 1 and rung 4": row(one, four), "Rung 1 and rung 3": row(one, three), "Rung 3 and rung 4": row(three, four),
                    "Rung 4, seeds 1 and 2 against 3 and 4": row(learned(4, m, policy, (1, 2)), learned(4, m, policy, (3, 4))), "Rung 3, the same": row(learned(3, m, policy, (1, 2)), learned(3, m, policy, (3, 4)))}
            say(f"**{name}, {m:,} passes**", "")
            table(["Between", *map(short, six), "Median"], [[k, *(f"{x:.2f}" for x in v), f"**{np.median(v):.2f}**"] for k, v in rows.items()])

    say("## Levels by recipe", "", "Last policy, 1,000 passes.", "")
    for g in six:
        table([short(g), *(f"α {a}, N = {n}" for a, n in recipes)], [[f"Rung {k}", *(f"{v:.1e}" for v in x.loc[g])] for k, x in ((1, exact(1000, "last")), (3, learned(3, 1000, "last")), (4, learned(4, 1000, "last")))])
    x = d[(d.policy == "last") & (d.budget == 1000)].groupby(["game", "rung"]).spread.mean().unstack()
    say("The advantages' spread in payoffs of [-1, 1], over the last fifth, mean over recipes and seeds. A pull that is not divided by it is this much weaker in payoffs.", "")
    table(["Game", "Rung 3", "Rung 4"], [[short(g), f"{x[3][g]:.2f}", f"{x[4][g]:.2f}"] for g in six])
    t = pd.read_csv(RESULTS / "t29-together.csv")
    t["game"] = t.game.replace("leduc:ranks=3", "leduc")
    x = t[(t.policy == "last")].set_index(["budget", "game"]).level
    say("Rung 1 with both players updating at once over rung 1 in turns, α 0.1, N = 100: " + "; ".join(f"{short(g)} {x[1000][g] / exact(1000, 'last')[(0.1, 100)][g]:.3f}" for g in six) + ".", "")

(RESULTS / "t29-tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
print("wrote results/t29-tables.md")
