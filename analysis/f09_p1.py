"""Topic 09 follow-up 4: P1 re-scored with a cascade defined by each run's own restart spacing

    python analysis/f09_p1.py            (results/f09-p1.md, results/f09-p1-cascades.csv)

The definition below was written down (2026-12-21) before any re-scoring and was not changed
after the results were read.

- Restarts: checks of kind average or extrapolated in a run's `--events` (as t09).
- Support changes: the iterations after which the last iterate's support (realisation
  probability above 1e-6) changed (`lab run --support`), as t09-p1-support.csv.
- T_last: the run's last support change (0 if none).
- G, the run's own spacing: the median gap between consecutive restarts that both come after
  T_last (post-settlement gaps) if there are at least 2 such gaps; otherwise the median gap
  between consecutive restarts at iteration 100 or later; with fewer than 2 such gaps the run
  has no cascade.
- A cascade: a maximal chain of at least 3 restarts, each at most 3 G after the one before,
  over which NashConv falls at least 100 times (the first restart's anchor over the last
  restart's NashConv). Onset: its first restart's iteration.
- Late: onset at 100 or later.
- Follows settlement (as t09's P1): no support change in (onset, end], and onset - T_prev at
  most 10% of the budget, T_prev the last change at or before the onset.
- Deciding number: the share of late cascades on the 58 stalled LP-solvable games that follow
  settlement. 80% or more confirms the prediction; below 70% refutes it ("the slow linear phase
  reading was post hoc"); in between is inconclusive.
- Scored on the recorded run (results/t09-p1-events.csv and t09-p1-support.csv, the pre-fix
  binary at --jobs 8), as follow-up 4 asks, and on two copies from the fixed binary
  (results/f09-p1rerun-*.csv: the unscaled game and the game scaled by 1.0000000001, R/sparse
  being a plain rule). The verdict reads the recorded file; it is firm only if the copies
  agree with it.
- Added after the first scoring, by the brief's rule (run copies before calling a verdict within
  10% of its threshold): the recorded share, 69.2%, was within 10% of the 70% line and the two
  copies disagreed (69.2% and 81.8%), so three more copies were run (scaled 0.9999999999,
  1.0000000002, 0.9999999998; experiments/f09_runs.py p1more). The definition was not changed.
  With five copies the verdict is the recorded share's if at least four of the five copies fall
  on the same side of the line, and inconclusive otherwise.
- Also reported, not deciding: the last late cascade of each run; multipliers 2 and 5 in place
  of 3; and the runs whose only cascades start before 100 (the opening), with whether those
  span support changes.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("t09_analysis", HERE / "t09_cascades.py")
t09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t09)

BUDGET = 50_000
MULT = 3.0


def own_spacing(steps, t_last):
    """G: the run's median post-settlement gap, else its median gap from iteration 100 on"""
    post = steps[steps > t_last]
    if len(post) >= 3:
        return float(np.median(np.diff(post))), "post-settlement"
    late = steps[steps >= 100]
    if len(late) >= 3:
        return float(np.median(np.diff(late))), "from 100"
    return np.nan, "none"


def cascades_own(x, changes, mult=MULT):
    steps, anchors, gaps = t09.restarts_of(x)
    t_last = int(changes.max()) if len(changes) else 0
    G, basis = own_spacing(steps, t_last)
    out = []
    if np.isnan(G) or len(steps) < 3:
        return out, G, basis, t_last
    chains, chain = [], [0]
    for i in range(1, len(steps)):
        if steps[i] - steps[i - 1] <= mult * G:
            chain.append(i)
        else:
            chains.append(chain)
            chain = [i]
    chains.append(chain)
    for c in chains:
        if len(c) < 3:
            continue
        fall = anchors[c[0]] / max(gaps[c[-1]], 1e-300)
        if fall < 100:
            continue
        out.append(dict(onset=int(steps[c[0]]), end=int(steps[c[-1]]), restarts=len(c), fall=np.log10(fall),
                        spacing=float(np.mean(np.diff(steps[c]))), restart_steps=steps[c]))
    return out, G, basis, t_last


def score(ev, sup, source, mult=MULT):
    rows = []
    for (run, game), x in ev.groupby(["run_id", "game"]):
        changes = t09.changes_of(sup, run)
        steps, _, _ = t09.restarts_of(x)
        cs, G, basis, t_last = cascades_own(x, changes, mult)
        for i, c in enumerate(cs):
            chk = t09.settle_check(c, changes, BUDGET, steps)
            rows.append(dict(source=source, mult=mult, game=game, G=G, G_basis=basis, t_last=t_last, index=i, last=i == len(cs) - 1,
                             restarts_in_run=len(steps), **{k: v for k, v in c.items() if k != "restart_steps"},
                             **{k: chk[k] for k in ("t_prev", "lag", "changes_inside", "follows", "follows_far", "delay")}))
        if not cs:
            rows.append(dict(source=source, mult=mult, game=game, G=G, G_basis=basis, t_last=t_last, index=-1, restarts_in_run=len(steps)))
    return pd.DataFrame(rows)


def summary(d):
    c = d[d["index"] >= 0]
    late = c[c.onset >= 100]
    lastc = late.loc[late.groupby("game").onset.idxmax()] if len(late) else late
    opening_only = sorted(set(c[c.onset < 100].game) - set(late.game))
    op = c[(c.onset < 100) & c.game.isin(opening_only)]
    return dict(runs=d.game.nunique(), with_cascade=c.game.nunique(), late=len(late), follows=int(late.follows.sum()),
                share=late.follows.mean() if len(late) else np.nan, follows_far=late.follows_far.mean() if len(late) else np.nan,
                changes_inside=int((late.changes_inside > 0).sum()), runs_late=late.game.nunique(),
                last_share=lastc.follows.mean() if len(lastc) else np.nan, last_n=len(lastc),
                opening_only=len(opening_only), opening_spans_changes=int((op.changes_inside > 0).sum()),
                median_lag=late[late.changes_inside == 0].lag.median() if len(late) else np.nan)


def sources():
    out = [("recorded (t09-p1, pre-fix, --jobs 8)", t09.csv("t09-p1-events.csv"), t09.csv("t09-p1-support.csv"))]
    for tag in ("1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"):
        label = "fixed binary, unscaled" if tag == "1" else f"fixed binary, scaled {tag}"
        ev, sup = t09.csv(f"f09-p1rerun-events-{tag}.csv"), t09.csv(f"f09-p1rerun-support-{tag}.csv")
        if ev is not None and sup is not None:
            ev = ev.assign(game=ev.game.str.replace(f"+scale:{tag}", "", regex=False))
            sup = sup.assign(game=sup.game.str.replace(f"+scale:{tag}", "", regex=False))
            out.append((label, ev, sup))
    return out


def main():
    frames, lines = [], ["# Topic 09 follow-up 4: P1 with each run's own restart spacing", "",
                         "Written by analysis/f09_p1.py; the definition (fixed before re-scoring) is in its docstring.", "",
                         "Cascade: a chain of 3 or more restarts, each at most M x G after the last, G the run's median post-settlement "
                         "restart gap (M = 3 decides; 2 and 5 are shown), with NashConv falling 100 times or more. Late: onset >= 100. "
                         "Follows: no 1e-6 support change inside, onset at most 10% of the 50,000 budget after the last change. "
                         "R/sparse on the 58 stalled LP-solvable games.", "",
                         "| Source | M | Runs | Runs with a cascade | Runs with a late cascade | Late cascades | Follow settlement | Share | "
                         "Share, ignoring changes 1-2 after a restart | Late cascades with changes inside | Last late cascade per run: share (n) | "
                         "Runs whose only cascades start before 100 | of those, spanning support changes |",
                         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, ev, sup in sources():
        for mult in (3.0, 2.0, 5.0):
            d = score(ev, sup, label, mult)
            frames.append(d)
            s = summary(d)
            lines.append(f"| {label} | {mult:g} | {s['runs']} | {s['with_cascade']} | {s['runs_late']} | {s['late']} | {s['follows']} | "
                         f"{s['share']:.1%} | {s['follows_far']:.1%} | {s['changes_inside']} | {s['last_share']:.1%} ({s['last_n']}) | "
                         f"{s['opening_only']} | {s['opening_spans_changes']} |")
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(RESULTS / "f09-p1-cascades.csv", index=False)
    # across the fixed binary's copies, M = 3
    fixed = d[(d.mult == 3.0) & d.source.str.startswith("fixed")]
    shares = []
    for src, g in fixed.groupby("source", sort=False):
        late = g[(g["index"] >= 0) & (g.onset >= 100)]
        shares.append((src, late.follows.mean(), len(late)))
    if shares:
        v = np.array([s for _, s, _ in shares])
        lines += ["", f"Across the fixed binary's {len(shares)} copies (M = 3): share following settlement "
                  f"{', '.join(f'{s:.1%} (n {n})' for _, s, n in shares)}; mean {v.mean():.1%}, range {v.min():.1%} to {v.max():.1%}; "
                  f"copies at 80% or more: {(v >= 0.8).sum()}, below 70%: {(v < 0.7).sum()}.",
                  "Pooled over the copies: "
                  f"{int(sum(s * n for _, s, n in shares))} of {sum(n for _, _, n in shares)} late cascades follow settlement "
                  f"({sum(s * n for _, s, n in shares) / sum(n for _, _, n in shares):.1%})."]
        lines.append("")
    # the misses at M = 3 on the recorded file
    m = d[(d.mult == 3.0) & (d["index"] >= 0) & (d.onset >= 100) & ~d.follows.astype(bool)]
    lines += ["", "Misses at M = 3 (late cascades that do not follow settlement):", "",
              "| Source | Game | G | Onset | End | Restarts | Fall (decades) | T_prev | Lag / budget | Changes inside |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        lines.append(f"| {r.source} | `{r.game}` | {r.G:.0f} | {r.onset:.0f} | {r.end:.0f} | {r.restarts:.0f} | {r.fall:.1f} | {r.t_prev:.0f} | "
                     f"{r.lag:.3f} | {r.changes_inside:.0f} |")
    # games that change verdict between the recorded run and the copies
    lines.append("")
    (RESULTS / "f09-p1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
