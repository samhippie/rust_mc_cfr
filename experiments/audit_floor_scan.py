"""Audit: how often recorded NashConvs sit at or below the rounding floor, and how often negative.
Reads every results/*.csv.gz with a nash_conv column (skips t11-*). Prints counts."""
import glob, gzip, sys, os
import pandas as pd
import numpy as np
rows = []
for path in sorted(glob.glob("results/*.csv.gz")):
    name = os.path.basename(path)
    if name.startswith("t11-") or "events" in name:
        continue
    try:
        d = pd.read_csv(path, usecols=lambda c: c in ("game", "rule", "steps", "nash_conv", "nash_conv_last"))
    except Exception as e:
        continue
    if "nash_conv" not in d:
        continue
    nc = d.nash_conv.astype(float)
    ncl = d.nash_conv_last.astype(float) if "nash_conv_last" in d else nc
    best = np.fmin(nc, ncl)
    rows.append(dict(file=name, rows=len(d), neg_avg=int((nc < 0).sum()), neg_last=int((ncl < 0).sum()),
                     below_1e15=int((best < 1e-15).sum()), in_1e15_1e13=int(((best >= 1e-15) & (best < 1e-13)).sum()),
                     min_best=float(best.min())))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(out[(out.neg_avg + out.neg_last + out.below_1e15) > 0].to_string())
print("totals", out[["rows", "neg_avg", "neg_last", "below_1e15", "in_1e15_1e13"]].sum().to_dict())
