"""What does pokesim e10's drift follow? (E16, on `POKESIM_DRIFT` output)

    python analysis/e16_drift.py results/e16-e10/drift-P25.csv

The driver's drift check records, for the infosets whose realisation plan moved most in
100 iterations, their behaviour strategies at each of W iterations. Here: how far each
moved in each quarter of the window (two-iteration means, so a cycle of period two cancels),
whether the quarters' moves point the same way (cosine between consecutive ones) and slow
down (ratio of consecutive lengths), and where the drifting infosets are reached.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(path):
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    name = str(path)
    base, ext = (name[:-7], ".csv.gz") if name.endswith(".csv.gz") else (name[:-4], ".csv")
    t = pd.read_csv(path)
    info = pd.read_csv(base + ".infosets" + ext)
    x = t.drop(columns="step").to_numpy()
    mid = 0.5 * (x[1:] + x[:-1])
    n = len(mid) - 1
    cols = [c.split(":")[0] for c in t.columns[1:]]
    owner = np.array([int(c) for c in cols])
    marks = [round(n * q / 4) for q in range(5)]
    rows = []
    for _, r in info.iterrows():
        c = np.flatnonzero(owner == r.infoset)
        moves = [mid[b, c] - mid[a, c] for a, b in zip(marks, marks[1:])]
        lengths = [np.abs(m).sum() for m in moves]
        cos = [float(m1 @ m2 / max(np.linalg.norm(m1) * np.linalg.norm(m2), 1e-300)) for m1, m2 in zip(moves, moves[1:])]
        ratio = [l2 / max(l1, 1e-300) for l1, l2 in zip(lengths, lengths[1:])]
        at_zero = int(((mid[-1, c] < 1e-9) & (mid[marks[2], c] > mid[-1, c])).sum())
        rows.append(dict(infoset=int(r.infoset), player=int(r.player), actions=int(r.actions), cf_reach=r.cf_reach, own_reach=r.own_reach,
                         plan_move=r.own_reach * r.move100, immediate=r.immediate, held=r.held,
                         first=lengths[0], last=lengths[-1], cos_mean=np.mean(cos), cos_min=np.min(cos),
                         slowdown=np.exp(np.mean(np.log(np.maximum(ratio, 1e-12)))), at_zero=at_zero,
                         min_share=mid[-1, c].min()))
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    w = d.immediate / d.immediate.sum()
    print(f"{len(d)} drifting infosets; weighted by immediate regret:")
    print(f"  cosine between consecutive quarters' moves: mean {np.average(d.cos_mean, weights=w):.3f}, "
          f"share of regret where any is below 0.5: {w[d.cos_min < 0.5].sum():.0%}")
    print(f"  length of a quarter's move over the one before (geometric mean): {np.exp(np.average(np.log(np.maximum(d.slowdown, 1e-12)), weights=w)):.3f}")
    print(f"  share of regret at infosets with an action that reached 0 in the second half: {w[d.at_zero > 0].sum():.0%}")
    print(f"  cf reach: weighted median {d.cf_reach.iloc[np.argsort(d.cf_reach.values)][np.cumsum(w.values[np.argsort(d.cf_reach.values)]) >= 0.5].iloc[0]:.2e}; "
          f"own reach: weighted median {d.own_reach.iloc[np.argsort(d.own_reach.values)][np.cumsum(w.values[np.argsort(d.own_reach.values)]) >= 0.5].iloc[0]:.2e}")
    print("\nThe 15 holding most immediate regret:")
    print(d.sort_values("immediate", ascending=False).head(15)[["infoset", "player", "actions", "cf_reach", "own_reach", "immediate", "first", "last", "cos_mean", "cos_min", "slowdown", "min_share"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return d


if __name__ == "__main__":
    main(sys.argv[1])
