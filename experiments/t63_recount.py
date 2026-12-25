"""Topic 63: a second count from the raw run files, sharing no code with t63_lib, t63_verdict or t63_tables

    python experiments/t63_recount.py step1|step2

Reads every CSV of F:/.../t63/runs itself, takes logs to base 10 with pandas, medians beside means, and compares with the table file.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent / "results"
RAW = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t63/runs")

if __name__ == "__main__":
    what = sys.argv[1]
    d = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("*.csv"))])
    d = d[(d.rule == "dcfr:2:0.5:1") & (d.batch.astype(str) == "1000/hold:10")]
    d["b"] = np.floor(np.log10(d.touches)).astype(int)
    d = d[(d.touches / 10.0**d.b < 1.001) & d.b.isin([6, 7, 8])].drop_duplicates(["game", "estimator", "seed", "b"])
    assert d.seed.isin([1, 2, 3, 4]).all()
    d["l"] = np.log10(d.nash_conv)
    d["way"] = np.where(d.estimator.str.startswith("os"), "one", "every")
    g = d.groupby(["game", "b", "way"]).l.agg(["mean", "median", "count"]).unstack("way")
    t = pd.read_csv(HERE / f"t63-{what}-table.csv")
    worst = 0
    for _, r in t.iterrows():
        x = g.loc[r.game]
        assert (x["count"] == 4).all().all(), r.game
        mean, med = 10 ** (x["mean"].one - x["mean"].every), 10 ** (x["median"].one - x["median"].every)
        for b in (6, 7, 8):
            worst = max(worst, abs(mean[b] / r[f"ratio_1e{b}"] - 1))
        print(f"{r.kind:9} {r.game:55} {mean[6]:8.3g} {mean[7]:8.3g} {mean[8]:8.3g}   by medians at 1e8 {med[8]:.3g}")
    print(f"largest difference from the table: {worst:.2%} (three digits kept there)")
    if what == "step1":
        k = 10 ** (g["mean"].one - g["mean"].every).unstack("b")[8]
        print("over 4:", int((k[t.game[t.kind == "fails"]] > 4).sum()), "of the 8; controls", int((k[t.game[t.kind == "control"]] > 4).sum()), "of", int((t.kind == "control").sum()))
