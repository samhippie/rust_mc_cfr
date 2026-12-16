"""E8: choosing sampled prediction's guess from the probed noise. Writes results/e8-tables.md

E6 found `/predict` fails where outcome sampling's regrets are noisiest. The rule tested here:
probe the game (`lab probe`, os:0.6/predict, after 10,000 traversals of plain CFR: Phase 6's
variance-to-signal ratio), then run `dcfr:2:0.5:1/predict` if the ratio is below T and
`/predict/guess:base:0.3` otherwise. T is chosen on the selection games of E7 (E6's ladder and
E5's panel, seeds 1-5) and tested on E5's held-out games (seeds 11-15) without the two that are
also on the ladder. No new runs but the ladder's probe (results/e8-probe.csv).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e5  # noqa: E402
import e7  # noqa: E402

RESULTS = ROOT / "results"
NAMES = ["default", "predict", "guess:base:0.3"]


def ratio(delta):
    return f"{10 ** delta:.2f}"


def boot(x, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def noise():
    frames = [pd.read_csv(RESULTS / "probe-variance.csv"), pd.read_csv(RESULTS / "e8-probe.csv")]
    p = pd.concat(frames)
    p = p[(p.estimator == "os:0.6/predict") & (p.warm == 10_000)]
    # the ladder's probe wins where a game is in both
    p = p.drop_duplicates("game", keep="last")
    return np.log10(p.set_index("game").variance / p.set_index("game").signal)


def table(scores):
    p = scores.pivot_table(index="game", columns="name", values="score")
    p = p[p["default"] > -12]
    return p.sub(p["default"], axis=0)


def chosen(d, vs, t):
    """Per game, the log ratio to the default of what the rule picks at threshold t (log10)"""
    use = vs.reindex(d.index) < t
    return d["predict"].where(use, d["guess:base:0.3"])


def main():
    vs = noise()
    sel = table(e7.selection_scores())[NAMES]
    sel = sel[sel.index.isin(vs.index)]
    _, held = e5.panel_and_held_out()
    held = [g for g in held if g not in e7.selection_games()]
    test = table(e5.scores(e7.source("e5-confirm.csv"), e7.REFERENCES, held, seeds=range(11, 16)))[NAMES]

    out = ["# E8: choosing the guess from the probed noise", ""]
    lines = ["**The probe's variance-to-signal ratio against `/predict`'s ratio to `/guess:base:0.3`**, "
             "selection games (positive: the baseline's guess was better)", "",
             "| Game | Variance / signal | `/predict` over `/guess:base:0.3` |", "|---|---|---|"]
    for g in sel.assign(vs=vs).sort_values("vs").index:
        lines.append(f"| `{g}` | {10 ** vs[g]:.0f} | {ratio(sel.loc[g, 'predict'] - sel.loc[g, 'guess:base:0.3'])} |")
    rho = (sel.predict - sel["guess:base:0.3"]).rank().corr(vs.reindex(sel.index).rank())
    lines.append(f"\nRank correlation over the {len(sel)} games: {rho:+.2f}. On the held-out games: "
                 f"{(test.predict - test['guess:base:0.3']).rank().corr(vs.reindex(test.index).rank()):+.2f}.\n")
    out.append("\n".join(lines))

    # thresholds halfway between the selection games' ratios, and the two extremes
    cuts = np.sort(vs.reindex(sel.index).values)
    candidates = np.concatenate([[cuts[0] - 1], (cuts[1:] + cuts[:-1]) / 2, [cuts[-1] + 1]])
    means = [chosen(sel, vs, t).mean() for t in candidates]
    best = candidates[int(np.argmin(means))]
    out.append(f"Chosen threshold, by the lowest geometric mean on the selection games: variance/signal "
               f"{10 ** best:.0f} (`/predict` below it).\n")

    lines = [f"**Held out: {len(test)} games, seeds 11-15** (ratio to the default; the two games also on E6's "
             "ladder left out)", "", "| Choice | Geo. mean | 95% interval | Worst | Selection games |",
             "|---|---|---|---|---|"]
    rows = [("always `/predict`", test.predict, sel.predict),
            ("always `/guess:base:0.3`", test["guess:base:0.3"], sel["guess:base:0.3"]),
            (f"by the probe (T {10 ** best:.0f})", chosen(test, vs, best), chosen(sel, vs, best)),
            ("the better of the two, known afterwards", test[["predict", "guess:base:0.3"]].min(axis=1),
             sel[["predict", "guess:base:0.3"]].min(axis=1))]
    for name, x, s in rows:
        lo, hi = boot(x)
        lines.append(f"| {name} | {ratio(x.mean())} | {ratio(lo)}–{ratio(hi)} | {ratio(x.max())} | {ratio(s.mean())} |")
    picks = (vs.reindex(test.index) < best)
    lines.append(f"\nThe probe picks `/predict` on {picks.sum()} of the {len(test)} held-out games.\n")
    out.append("\n".join(lines))
    lines = ["**Other thresholds** (geometric mean, and worst, of the ratio to the default)", "",
             "| Threshold | Selection games | Held out | Held out, worst |", "|---|---|---|---|"]
    for t in [10, 30, 100, 300, 1000, 3000, 10000, 20000]:
        x = chosen(test, vs, np.log10(t))
        lines.append(f"| {t} | {ratio(chosen(sel, vs, np.log10(t)).mean())} | {ratio(x.mean())} | {ratio(x.max())} |")
    out.append("\n".join(lines) + "\n")
    (RESULTS / "e8-tables.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote results/e8-tables.md")


if __name__ == "__main__":
    main()
