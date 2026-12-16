"""A stand-in for sharpness from a short run, against the LP's and against what it predicts

    python analysis/trace_sharpness.py

analysis/sharpness.py measures an equilibrium's sharpness exactly, but needs an LP, so only
for small games. `lab trace` gives a stand-in from a short run of PDCFR+ on any game: along
the run, each checkpoint's NashConv over its distance (the largest gap in a sequence's
probability) to where the run ends. A strategy's NashConv is at least the sharpness times
its distance to the equilibria, so the smallest ratio along the way bounds the sharpness
from above, as far as the run's end stands in for an equilibrium. This runs 1,000
iterations on E4's 192 mixed games, takes the stand-in from the average strategy's
checkpoints between 1% and 50% of the run, and asks:

- how well it ranks the games against the LP's sharpness (where that exists);
- how well each of them, and simply the short run's own NashConv, predicts PDCFR+'s result
  after 5,000 iterations (E9).

Writes results/trace-1000.csv.gz (reused if there) and results/trace-sharpness.md.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402

RESULTS = ROOT / "results"
TRACE = RESULTS / "trace-1000.csv.gz"
STEPS = 1000
WINDOW = (0.01, 0.5)


def traces():
    if not TRACE.exists():
        games = sorted(e5.mixed_games().index)
        parts = []
        for start in range(0, len(games), 48):
            part = RESULTS / "trace-part.csv"
            subprocess.run([e5.LAB, "trace", "--games", ",".join(games[start:start + 48]), "--steps", str(STEPS),
                            "--points", "8", "--jobs", e5.JOBS, "--out", str(part)], check=True, cwd=ROOT)
            parts.append(pd.read_csv(part))
            part.unlink()
        pd.concat(parts, ignore_index=True).to_csv(TRACE, index=False)
    return pd.read_csv(TRACE)


def stand_in(run):
    """log10 of the least (NashConv - the end's) / (payoff range * distance) in the window,
    over the average's checkpoints well clear of the end; and log10 of the end's NashConv
    over the payoff range"""
    run = run.sort_values("steps")
    span, end = run.payoff_range.iloc[0], run.reference_nash_conv.iloc[0]
    w = run[(run.steps >= WINDOW[0] * STEPS) & (run.steps <= WINDOW[1] * STEPS)]
    ok = (w.nash_conv > 3 * end) & (w.distance > 0)
    ratio = ((w.nash_conv - end) / span / w.distance)[ok]
    return pd.Series({"stand_in": np.log10(ratio.min()) if len(ratio) else np.nan,
                      "short_run": np.log10(max(end / span, 1e-16))})


def rank_r2(columns, target):
    x = np.column_stack([np.ones(len(target))] + [c.rank().values for c in columns])
    y = target.rank().values
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    t = traces()
    p = t.groupby("game").apply(stand_in, include_groups=False)
    span = t.groupby("game").payoff_range.first()
    e9 = pd.read_csv(RESULTS / "e9-full.csv.gz")
    e9 = e9[e9.rule == "pdcfr+"]
    last = e9.loc[e9.groupby("game").steps.idxmax()].set_index("game")
    p["score"] = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last) / span, 1e-16))
    lp = pd.read_csv(RESULTS / "sharpness.csv").set_index("game")
    p["lp"] = np.log10(lp.sharpness)
    p = p.dropna(subset=["stand_in", "score"])
    small, big = p[p.lp.notna()], p[p.lp.isna()]
    corr = lambda a, b: a.rank().corr(b.rank())  # noqa: E731

    out = ["# A stand-in for sharpness from a short run", "",
           f"{len(p)} mixed games, {STEPS} iterations of `pdcfr+` (`lab trace`). The stand-in is the least NashConv "
           f"over distance to the run's end, over the payoff range, among the average's checkpoints from "
           f"{WINDOW[0]:.0%} to {WINDOW[1]:.0%} of the run. The LP's sharpness exists for {len(small)} of them "
           f"(at most 400 sequences a player). The score is `pdcfr+`'s log NashConv over the payoff range after "
           "5,000 iterations (E9).", "",
           f"**Against the LP's sharpness** ({len(small)} games): rank correlation {corr(small.stand_in, small.lp):+.2f}; "
           f"the short run's own NashConv, {corr(small.short_run, small.lp):+.2f}.", "",
           "**Rank correlation with the score at 5,000 iterations**", "",
           "| Games | Number | LP sharpness | Stand-in | Short run's NashConv |", "|---|---|---|---|---|"]
    for name, part in [("with an LP", small), ("too big for the LP", big), ("all", p)]:
        lp_corr = f"{corr(part.lp, part.score):+.2f}" if part.lp.notna().all() and len(part) else "-"
        out.append(f"| {name} | {len(part)} | {lp_corr} | {corr(part.stand_in, part.score):+.2f} | {corr(part.short_run, part.score):+.2f} |")
    out += ["", "**Share of the score's rank variance explained** (rank regression)", "",
            "| Games | Number | LP sharpness | Stand-in | Short run's NashConv | Short run's and stand-in |", "|---|---|---|---|---|---|"]
    undone = p[p.short_run > -12]
    for name, part in [("with an LP", small), ("with an LP, not done at 1,000", small[small.short_run > -12]),
                       ("all", p), ("all, not done at 1,000", undone)]:
        lp_r2 = f"{rank_r2([part.lp], part.score):.2f}" if part.lp.notna().all() else "-"
        out.append(f"| {name} | {len(part)} | {lp_r2} | {rank_r2([part.stand_in], part.score):.2f} | "
                   f"{rank_r2([part.short_run], part.score):.2f} | {rank_r2([part.short_run, part.stand_in], part.score):.2f} |")
    out.append("")
    (RESULTS / "trace-sharpness.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
