"""Audit: which recorded final scores lie inside the evaluation's rounding noise

Rounding noise of a NashConv evaluation, measured by payoff shifts (audit-noise-*.csv), has a
standard deviation of up to about 1.4e-16 x the payoff range. This takes the mixed-set files'
final checkpoints, each game's payoff range (examples/audit_shift.rs ranges) and counts the
scores within 3 such deviations of 0 but above the 1e-15 floor: there the score is noise."""
import sys
import numpy as np, pandas as pd
from audit_common import *

K = float(sys.argv[1]) if len(sys.argv) > 1 else 4.2e-16

if __name__ == "__main__":
    lower_priority()
    files = ["t15-mixed", "t16-mixed", "e19-mixed", "t09-mixed"]
    frames = {f: pd.read_csv(RESULTS / f"{f}.csv.gz") for f in files}
    games = sorted(set().union(*[set(d.game) for d in frames.values()]))
    path = RESULTS / "audit-mixed-ranges.csv"
    if not path.exists():
        run(BIN / "examples" / "audit_shift.exe", "ranges", 1, 2, "cfr", ",".join(games), out=path)
    r = pd.read_csv(path)
    print(f"{len(r)} games; range: median {r['range'].median():.3g}, max {r['range'].max():.3g}; "
          f"games where 3 x 1.4e-16 x range > 1e-15: {int((4.2e-16 * r['range'] > 1e-15).sum())}")
    for f, d in frames.items():
        last = d.sort_values("steps", kind="stable").groupby("run_id").tail(1).merge(r, on="game")
        best = np.fmin(last.nash_conv, last.nash_conv_last)
        noise = K * last["range"]
        inside = (best < noise) & (best > 1e-15)
        print(f"{f}: {len(last)} final scores; inside the noise but above the floor: {int(inside.sum())} "
              f"({inside.mean():.1%}); at the floor: {int((best <= 1e-15).sum())}; "
              f"of these on games whose noise exceeds the floor: {int(((best <= 1e-15) & (noise > 1e-15)).sum())}")
