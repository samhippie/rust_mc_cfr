"""Topic 09 follow-up 1: P5 and UCF against UC on rounding copies (the sensitive games)

    python analysis/f09_sens.py           (results/f09-sens.md, results/f09-p5.csv, results/f09-ucf-uc.csv)

Runs: experiments/f09_runs.py sens (UNDO, UC, the plain pace and UCF on E18's seven sensitive games
and duel:seed=53, 50,000, five copies: the game scaled by 1, 1 +- 1e-10, 1 +- 2e-10).

P5, unchanged from analysis/t09_cascades.py: a restart (kind average or extrapolated) is followed
by stability if the iterate's NashConv at every check within 50 iterations after it (before any
next restart) is at most 10 times the restart's NashConv; the outcome is the next restart within
1,000 iterations; restarts in the last 1,000 of the 50,000 iterations are left out. Pooled over
UNDO, UC and the plain pace, as t09 pooled them (UCF shown apart). Per copy: accuracy, base rate
(share of restarts with the next soon), their difference, balanced accuracy. Band: 20,000 draws,
each taking one copy at random for every (game, rule), pooling the restarts; 5-95%.

Follow-up 1's prediction: P5 stays refuted, accuracy within +-5 points of the base rate.

UCF against UC: for each game and copy, whether the two rules restart at exactly the same
iterations (and end at the same NashConv), from the same copy's runs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
SCALES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
UC = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}"
PACE = f"pdcfr+/gainp:10:0.6/pace:0.1{T}"
UCF = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001{T}"
NAMES = {UNDO: "UNDO", UC: "UC", PACE: "plain pace", UCF: "UCF"}
DRAWS = 20_000


def events(tag):
    frames = []
    for k in SCALES:
        p = RESULTS / f"f09-{tag}-events-{k}.csv"
        if not p.exists():
            continue
        e = pd.read_csv(p)
        if k != "1":
            e = e.assign(game=e.game.str.replace(f"+scale:{k}", "", regex=False))
        frames.append(e.assign(copy=k))
    return pd.concat(frames, ignore_index=True)


def restarts_of(x):
    r = x[x.kind.isin(["average", "extrapolated"])].sort_values("step")
    gap = np.where(r.kind == "average", r.average, r.extrapolated)
    return r.step.values.astype(np.int64), gap


def p5_rows(e):
    rows = []
    for (copy, game, rule), x in e.groupby(["copy", "game", "rule"]):
        x = x.sort_values("step")
        steps, gaps = restarts_of(x)
        st, it = x.step.values, x.iterate.values
        for i, s in enumerate(steps):
            if s > 50_000 - 1000:
                continue
            nxt = steps[i + 1] if i + 1 < len(steps) else np.inf
            window = (st > s) & (st <= min(s + 50, nxt))
            worst = np.nanmax(it[window]) if window.any() else np.nan
            if np.isnan(worst):
                continue
            rows.append(dict(copy=copy, game=game, rule=rule, step=int(s), nc=gaps[i], worst50=worst, stable=bool(worst <= 10 * gaps[i]),
                             next_gap=nxt - s, soon=bool(nxt - s <= 1000)))
    return pd.DataFrame(rows)


def stats(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    acc = (tp + tn) / n
    base_rate = (tp + fn) / n
    tpr = tp / np.maximum(tp + fn, 1)
    tnr = tn / np.maximum(tn + fp, 1)
    return acc, base_rate, acc - base_rate, (tpr + tnr) / 2


def counts(d):
    s, o = d.stable.astype(bool), d.soon.astype(bool)
    return np.array([(s & o).sum(), (s & ~o).sum(), (~s & ~o).sum(), (~s & o).sum()], dtype=float)


def band(d, rules, rng):
    """5-95% of accuracy - base rate and of balanced accuracy over draws of one copy per (game, rule)"""
    d = d[d.rule.isin(rules)]
    cells = {}
    for (game, rule, copy), g in d.groupby(["game", "rule", "copy"]):
        cells.setdefault((game, rule), []).append(counts(g))
    tot = np.zeros((DRAWS, 4))
    for key, cs in cells.items():
        cs = np.array(cs)
        tot += cs[rng.integers(0, len(cs), DRAWS)]
    acc, br, diff, bal = stats(*tot.T)
    return np.percentile(diff, [5, 95]), np.percentile(bal, [5, 95]), np.percentile(acc, [5, 95])


def main():
    e = events("sens")
    d = p5_rows(e)
    d.to_csv(RESULTS / "f09-p5.csv", index=False)
    rng = np.random.default_rng(9)
    out = ["# Topic 09 follow-up 1: P5 and UCF against UC on five rounding copies", "",
           "Written by analysis/f09_sens.py (definitions in its docstring). Runs: experiments/f09_runs.py sens, "
           "results/f09-sens-{run,events,support}-K.csv.", "",
           "## P5: stability over 50 iterations after a restart against the next restart within 1,000", "",
           "| Rules | Copy | Restarts | Stable | Base rate (soon) | Accuracy | Accuracy - base rate | Balanced accuracy | Soon if stable | Soon if not |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    groups = [("UNDO, UC and plain pace pooled", [UNDO, UC, PACE]), ("UNDO", [UNDO]), ("UC", [UC]), ("plain pace", [PACE]), ("UCF", [UCF])]
    summary = []
    for label, rules in groups:
        for copy in SCALES:
            g = d[(d["copy"] == copy) & d.rule.isin(rules)]
            if not len(g):
                continue
            acc, br, diff, bal = stats(*counts(g))
            out.append(f"| {label} | {copy} | {len(g)} | {g.stable.mean():.0%} | {br:.1%} | {acc:.1%} | {diff * 100:+.1f} | {bal:.1%} | "
                       f"{g[g.stable].soon.mean():.0%} | {g[~g.stable].soon.mean():.0%} |")
        (lo, hi), (blo, bhi), (alo, ahi) = band(d, rules, rng)
        summary.append(f"| {label} | {d[d.rule.isin(rules)].groupby('copy').size().min()}-{d[d.rule.isin(rules)].groupby('copy').size().max()} | "
                       f"{alo:.1%} to {ahi:.1%} | {lo * 100:+.1f} to {hi * 100:+.1f} | {blo:.1%} to {bhi:.1%} |")
    out += ["", "Bands over copies (20,000 draws of one copy per game and rule; 5-95%):", "",
            "| Rules | Restarts per copy | Accuracy | Accuracy - base rate (points) | Balanced accuracy |", "|---|---|---|---|---|"] + summary
    # per game and rule: restarts and accuracy per copy
    out += ["", "Per run, restarts (accuracy) in each copy:", "", "| Rule | Game | " + " | ".join(SCALES) + " |", "|---|---|" + "---|" * len(SCALES)]
    for (rule, game), g in d.groupby(["rule", "game"]):
        cells = []
        for k in SCALES:
            h = g[g["copy"] == k]
            cells.append(f"{len(h)} ({(h.stable == h.soon).mean():.0%})" if len(h) else "0")
        out.append(f"| {NAMES[rule]} | `{game}` | " + " | ".join(cells) + " |")
    # UCF against UC
    rows = []
    runs = pd.concat([pd.read_csv(RESULTS / f"f09-sens-run-{k}.csv").assign(copy=k) for k in SCALES
                      if (RESULTS / f"f09-sens-run-{k}.csv").exists()], ignore_index=True)
    runs["game"] = [g.split("+scale:")[0] for g in runs.game]
    for (copy, game), x in e.groupby(["copy", "game"]):
        a = x[x.rule == UCF]
        b = x[x.rule == UC]
        sa, _ = restarts_of(a)
        sb, _ = restarts_of(b)
        first = next((i for i, (u, v) in enumerate(zip(sa, sb)) if u != v), None)
        ra = runs[(runs["copy"] == copy) & (runs.game == game) & (runs.rule == UCF)]
        rb = runs[(runs["copy"] == copy) & (runs.game == game) & (runs.rule == UC)]
        la, lb = ra.loc[ra.steps.idxmax()], rb.loc[rb.steps.idxmax()]
        rows.append(dict(copy=copy, game=game, ucf_restarts=len(sa), uc_restarts=len(sb), same_restarts=bool(len(sa) == len(sb) and first is None),
                         first_differing=None if first is None else int(min(sa[first], sb[first])),
                         ucf_nc=min(la.nash_conv, la.nash_conv_last), uc_nc=min(lb.nash_conv, lb.nash_conv_last),
                         same_nc=bool(la.nash_conv == lb.nash_conv and la.nash_conv_last == lb.nash_conv_last)))
    u = pd.DataFrame(rows)
    u.to_csv(RESULTS / "f09-ucf-uc.csv", index=False)
    out += ["", "## UCF against UC: the same restart iterations?", "",
            f"Of {len(u)} (game, copy) pairs, UCF and UC restart at exactly the same iterations in {int(u.same_restarts.sum())}, and end at "
            f"exactly the same NashConv (answer and last iterate) in {int(u.same_nc.sum())}.", "",
            "| Game | Copy | UCF restarts | UC restarts | Same iterations | First differing restart | UCF log10 NC | UC log10 NC |", "|---|---|---|---|---|---|---|---|"]
    for _, r in u.iterrows():
        out.append(f"| `{r.game}` | {r['copy']} | {r.ucf_restarts} | {r.uc_restarts} | {r.same_restarts} | {'' if pd.isna(r.first_differing) else int(r.first_differing)} | "
                   f"{np.log10(max(r.ucf_nc, 1e-300)):.2f} | {np.log10(max(r.uc_nc, 1e-300)):.2f} |")
    (RESULTS / "f09-sens.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
