"""Summarise results/audit-diverge-STEPS.csv: when two runs a rounding apart part, and
whether a decision (pace shrink, restart) came first"""
import sys
import numpy as np, pandas as pd
d = pd.read_csv(f"results/audit-diverge-{sys.argv[1] if len(sys.argv) > 1 else '1000'}.csv.gz")
d["rule"] = d.rule.str.replace("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse", "UCF", regex=False)
rows = []
for (g, r), x in d.groupby(["game", "rule"], sort=False):
    x = x.reset_index(drop=True)
    first = lambda th: int(x.step[x.gap > th].iloc[0]) if (x.gap > th).any() else None
    dec = x[(x.paced_down_a != x.paced_down_b) | (x.restarts_a != x.restarts_b)]
    rows.append(dict(game=g, rule=r, gap_1e_14=first(1e-14), gap_1e_10=first(1e-10), gap_1e_6=first(1e-6), gap_1e_2=first(1e-2),
                     first_decision_split=int(dec.step.iloc[0]) if len(dec) else None, gap_at_500=x.gap[499], gap_end=x.gap.iloc[-1]))
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string())
