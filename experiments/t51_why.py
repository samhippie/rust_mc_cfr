"""Topic 51 after the stop: where the spread between draws comes from. Prints only spreads and counts, never an effect or a level

    python experiments/t51_why.py          -> results/t51-tables.md

First five draws. Spreads are standard deviations of ln between draws (sample, 4 degrees of freedom), so each is uncertain: the true one lies between 0.65 and 2.37 times it (90%).
"""
import json
import math
import sys

sys.dont_write_bytecode = True
sys.argv.append("v1")                                                       # it is about the first version only

import t51_runs as R                                                        # first
import t51_tables as T

import numpy as np
import pandas as pd
import scipy.stats as st


def sd(x):
    return float(np.std(np.asarray(x, float), ddof=1))


def reach(s, n=20):
    return math.exp(1.96 * s / math.sqrt(n))


def main():
    from t51_report import NAMES, grid
    draws = R.S.draws()[:R.FIRST]
    runs = T.read(draws, ["practice", "table", "games"])
    e, out = T.effects(runs), ["# Topic 51: stopped after the first five draws", "", "Written by `experiments/t51_why.py`. **Only spreads were looked at, no effect.** *Spread:* standard deviation of ln between the five draws. "
                               "*Chance's reach:* exp(1.96 × spread / √20). The plan stops the topic if it is over 1.5.", ""]
    lo, hi = math.sqrt(4 / st.chi2.ppf(.95, 4)), math.sqrt(4 / st.chi2.ppf(.05, 4))
    rows = []
    for n, say in (("P1", "Five cards over three"), ("P2", "Three raises over one")):
        for m in ("lag", "raw"):
            x = e[n][m]
            s = sd(x)
            rest = [sd(x.drop(d)) for d in x.index]
            rows.append([f"{n}. {say}", m, f"{s:.2f}", f"**{reach(s):.2f}**", "**over 1.5**" if reach(s) > 1.5 else "fine", f"{reach(lo * s):.2f} to {reach(hi * s):.2f}", f"{min(rest):.2f} to {max(rest):.2f}", math.ceil((1.96 * s / math.log(1.5)) ** 2)])
    out += ["## The spreads the plan asks for", ""] + grid(["", "Measure", "Spread", "Chance's reach, 20 draws", "", "Reach, 90% band from the spread's own uncertainty", "Spread without one of the draws", "Draws needed for 1.5"], rows)
    x = runs[runs.arm == "practice"].assign(ln=lambda d: np.log(d.raw), ex=lambda d: np.log(d.exact))
    each = x.groupby(["draw", "cards", "raises"])[["ln", "ex"]].mean()
    seeds = x.pivot_table(index=["draw", "cards", "raises"], columns="seed", values="ln")
    rows = []
    for k in T.SHAPES:
        y, z = each.xs(k, level=["cards", "raises"]), seeds.xs(k, level=["cards", "raises"])
        rows.append([NAMES[k], f"{sd(y.ln):.2f}", f"{sd(y.ex):.2f}", f"{sd(y.ln - y.ex):.2f}", f"{np.corrcoef(y.ln, y.ex)[0, 1]:+.2f}", f"{math.sqrt(((z[1] - z[2]) ** 2 / 2).mean()):.2f}"])
    out += ["## Where it comes from", "", "Network at equal practice, by shape. All are spreads of ln.", ""] + grid(["Shape", "Network's error, between draws", "Exact update's error, between draws", "Lag, between draws", "Correlation of the two errors", "Network's error, between the two seeds of a draw"], rows)
    pairs = [("Five cards over three, 1 raise", (5, 1), (3, 1)), ("Five cards over three, 3 raises", (5, 3), (3, 3)), ("Three raises over one, 3 cards", (3, 3), (3, 1)), ("Three raises over one, 5 cards", (5, 3), (5, 1))]
    rows, w = [], {m: T.logs(runs, m, "practice") for m in ("lag", "raw")}
    for name, a, b in pairs:
        s = [sd(w[m][a] - w[m][b]) for m in ("lag", "raw")]
        rows.append([name, *(f"{v:.2f}, reach {reach(v):.2f}" for v in s)])
    out += ["Each half of P1 and P2 alone, and the two predictions the plan sets no limit for:", ""] + grid(["", "Spread of the lag", "Spread of the raw error"], rows + [[n, *(f"{sd(e[n][m]):.2f}, reach {reach(sd(e[n][m])):.2f}" for m in ("lag", "raw"))] for n in ("P3", "P4")])
    kinds = pd.read_csv(R.RESULTS / "t51-traits.csv")
    alike = [(k, x) for k, x in kinds[kinds.draw.isin(draws) & (kinds.cards == 3)].groupby(["raises", "kind"]).draw.apply(list).items() if len(x) > 1]
    off = max(abs(each.ex[x[0], 3, k[0]] - each.ex[x[1], 3, k[0]]) for k, x in alike)
    luck = math.sqrt(np.mean([(each.ln[x[0], 3, k[0]] - each.ln[x[1], 3, k[0]]) ** 2 / 2 for k, x in alike]))
    out += [f"Among the five draws {len({tuple(x) for _, x in alike})} pairs have the same three-card games but for the cards' names ({', '.join(' and '.join(map(str, x)) for x in sorted({tuple(x) for _, x in alike}))}). The exact update's errors there are equal to {off:.0e}, as they must be. "
            f"The network's differ with a spread of {luck:.2f} (mean of two seeds each).", ""]
    low = sum(math.exp(v) < T.FLOOR for v in each.ex)
    out += [f"Games with an exact level under 10⁻⁶ of the payoff range: {low} of {len(each)}.", ""]
    x = pd.read_csv(R.S.DRAWS, keep_default_na=False)
    g, t = pd.read_csv(R.S.TREES), pd.read_csv(R.RESULTS / "t51-traits.csv")
    y = g[(g.cards == 3) & (g.raises == 1)].merge(x[["seed", "bets", "table", "dropped"]], on="seed")
    y["bets"] = [b if "-" in b else f"{b}-{b}" for b in y.bets.astype(str)]
    y["first"] = y.bets.str[0]
    known = y[y.cfr_last.notna()]
    out += ["## The games", "", f"{len(x)} seeds looked at for 20 draws: {int(x.dropped.str.contains('tree of').sum())} had a tree that was there already, {int(x.dropped.str.startswith('settled').sum())} were settled. {int(x[x.dropped == ''].table.sum())} of the 20 have a random table.", "",
            f"Different trees among all {len(y)} seeds with three cards and one raise: {y.tree.nunique()}. Of the {known.tree.nunique()} tested, unsettled: {known[known.cfr_last > 1e-12].tree.nunique()}, all with a first bet of {', '.join(sorted(known[known.cfr_last > 1e-12]['first'].unique()))}. "
            f"New unsettled trees among the last 150 seeds: {int((x.dropped.iloc[-150:] == '').sum())}.", ""]
    n = t[t.raises == 1].groupby("cards").kind.nunique()
    k3 = t[(t.cards == 3) & (t.raises == 1)]
    out += [f"But for the cards' names, the 20 three-card games are **{n[3]}** ({', '.join(f'bets {k} {v} times' for k, v in k3.bets.value_counts().sort_index().items())}), and all of them are the ordinary game where the higher card wins: {int(k3.ranking.sum())} of 20. The 20 five-card games are {n[5]}, of which {int(t[(t.cards == 5) & (t.raises == 1)].ranking.sum())} follow a ranking.", ""]
    out += [f"{R.S.spent() / 60:.1f} core-minutes in all."]
    (R.RESULTS / "t51-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    R.G.idle()
    main()
