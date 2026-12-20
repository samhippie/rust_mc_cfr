"""Summarise results/audit-chaos-STEPS.csv: per rule, how far rounding alone moves the score"""
import sys
import pandas as pd, numpy as np
steps = sys.argv[1] if len(sys.argv) > 1 else "1000"
d = pd.read_csv(f"results/audit-chaos-{steps}.csv")
d["rule"] = d.rule.str.replace(r"pdcfr\+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse", "UCF", regex=True)
g = d.groupby(["game", "rule"]).score
spread = (g.max() - g.min()).rename("spread").reset_index()
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
summ = spread.groupby("rule").spread.agg(games="count", moved=lambda s: int((s > 0).sum()), over_0p01=lambda s: int((s > 0.01).sum()),
                                         over_0p1=lambda s: int((s > 0.1).sum()), over_1=lambda s: int((s > 1).sum()), median="median", mean="mean", max="max")
print(summ.to_string())
# mean score per shift, per rule (does the rule's mean over games move with the shift?)
print(d.groupby(["rule", "shift"]).score.mean().unstack().round(3).to_string())
wide = spread.pivot(index="game", columns="rule", values="spread")
print(wide[wide.max(axis=1) > 0.1].round(2).to_string())
# replicas of one rule against each other: what "rule A vs rule B" statistics look like when A and B
# are the same rule a rounding apart
import itertools
for rule in sorted(d.rule.unique()):
    w = d[d.rule == rule].pivot(index="game", columns="shift", values="score")
    stats = []
    for i, j in itertools.combinations(w.columns, 2):
        x = w[j] - w[i]
        stats.append((x.mean(), int((x < -0.1).sum()), int((x > 0.1).sum())))
    s = pd.DataFrame(stats, columns=["mean_diff", "ahead_0p1", "behind_0p1"])
    print(f"{rule[:60]:60s} replica pairs: |mean diff| max {s.mean_diff.abs().max():.3f}, sd of game-mean {w.mean().std():.3f}; "
          f"games ahead by >0.1: max {s.ahead_0p1.max()}, behind: max {s.behind_0p1.max()}; per-game sd median {w.std(axis=1).median():.3f} mean {w.std(axis=1).mean():.3f}")
