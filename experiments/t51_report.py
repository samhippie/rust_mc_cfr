"""Topic 51: writes the tables; started by `t51_tables.py tables`, which says what the numbers are"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import t51_runs as R                                                        # first
import t51_tables as T

ARMS = ["practice", "table", "games", "plain", "share"]
NAMES = {(3, 1): "3 cards, 1 raise", (5, 1): "5 cards, 1 raise", (3, 3): "3 cards, 3 raises", (5, 3): "5 cards, 3 raises"}
SAYS = {"P1": "Five cards over three", "P2": "Three raises over one", "P3": "P1's ratio, network over table", "P4": f"{R.S.EQUAL:,} games over {R.GAMES[3, 1]:,}, smallest shape"}
STORED = {"P1": "rank correlation with the lag +0.59; 2.1 times in one fit", "P2": "+0.18; 1.9 times in one fit", "P3": "", "P4": "5 times more games a pass: 0.63 to 0.83, two games", "P5": "four picked games, pull 0.1: factors 1.7 to 4.8"}


def grid(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def ratio(x, by=T.band):
    low, high = by(x)
    return f"{math.exp(np.mean(x)):.2f} ({math.exp(low):.2f} to {math.exp(high):.2f})"


def hole_rows(draws):
    out = []
    for s in draws:
        for arm in ("practice", "games", "plain", "share"):
            for k in R.ARMS[arm]:
                d = pd.read_csv(R.HOLES / f"{s}-{k[0]}-{k[1]}-{arm}.csv")
                out += [dict(draw=s, cards=k[0], raises=k[1], arm=arm) | r for r in d.to_dict("records")]
    d = pd.DataFrame(out)
    return d.assign(ln=np.log(d.as_is / d.exact))


def equal_games(d):
    """The equal-games arm; on the largest shape `practice` stands for it"""
    return pd.concat([d[d.arm == "games"], d[(d.arm == "practice") & (d.cards == 5) & (d.raises == 3)].assign(arm="games")])


def tables():
    """Reads every run and writes the files"""
    if not T.test():
        raise SystemExit("the analysis fails its own test")
    draws = R.S.draws()
    if missing := [j[0].stem for j in R.jobs(draws) if not j[0].exists()]:
        raise SystemExit(f"{len(missing)} parts are missing, nothing is opened")
    runs, holes, traits = T.read(draws, ARMS), hole_rows(draws), pd.read_csv(R.S.TRAITS)
    out, stored, by_draw = build(runs, holes, traits)
    here = R.RESULTS / R.S.PREFIX
    runs.to_csv(f"{here}-runs.csv.gz", index=False)
    holes.to_csv(f"{here}-holes.csv.gz", index=False)
    by_draw.to_csv(f"{here}-effects.csv.gz")
    Path(f"{here}-verdicts.json").write_text(json.dumps(stored, indent=1))
    out += [f"{R.S.spent() / 60:.1f} core-minutes in all."]
    Path(f"{here}-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def build(runs, holes, traits):
    """The text, what the recount compares with, and the effects by draw; reads and writes nothing"""
    draws, out = sorted(set(runs.draw)), []
    e, stored, by_draw = T.effects(runs), {}, {}
    table = traits[traits.cards == 3].groupby("draw").table.first()
    kinds = traits[(traits.cards == 3) & (traits.raises == 1)].set_index("draw").kind
    out += ["# Topic 51, tables", "", "Written by `experiments/t51_tables.py tables`; how every number is made is described there. *Raw error:* the network's NashConv over the payoff range, geometric mean over passes 801 to 1,000. "
            "*Lag:* that over the exact update's in the same game. *Practice:* 43 games an infoset and pass. *Band:* 90%, over the draws.", "", "## Verdicts", ""]
    rows = []
    for n, x in e.items():
        values, bands = [math.exp(x[m].mean()) for m in ("lag", "raw")], [tuple(map(math.exp, T.band(x[m]))) for m in ("lag", "raw")]
        word = T.judge(n, values, bands)
        stored[n] = dict(values=values, bands=bands, verdict=word, draws=[len(x[m]) for m in ("lag", "raw")])
        by_draw |= {f"{n} {m}": x[m] for m in ("lag", "raw")}
        rows.append([f"**{n}.** {SAYS[n]}", ratio(x["lag"]), ratio(x["raw"]), "at {} {}, at {} {}".format(*(("least", T.LINES[n][0], "most", T.LINES[n][1]) if T.LINES[n][0] > 1 else ("most", T.LINES[n][0], "least", T.LINES[n][1]))), f"**{word}**", STORED[n]])
    net = holes[holes.who == "net"]
    mean = {a: net[net.arm == a].groupby("draw").ln.mean() for a in ("plain", "share")}
    gone, some, word = T.protection(mean["plain"], mean["share"])
    stored["P5"] = dict(plain=math.exp(mean["plain"].mean()), share=math.exp(mean["share"].mean()), gone=gone, band=some, verdict=word)
    by_draw |= {f"P5 {a}": x for a, x in mean.items()}
    rows.append(["**P5.** The share's part of the mean ln hole factor", f"{100 * gone:.0f}% gone ({100 * some[0]:.0f}% to {100 * some[1]:.0f}%)", f"factors {ratio(mean['plain'])} without, {ratio(mean['share'])} with it", f"at least 50%, at most 20%; only if the factor without it is at least {T.ENOUGH}", f"**{word}**", STORED["P5"]])
    out += grid(["", "Lag", "Raw error", "Holds, against", "Verdict", "Stored games"], rows)
    small = runs[(runs.arm == "practice") & (runs.seed == 1) & (runs.exact < T.FLOOR)]
    out += [f"Games without a lag, because the exact update is under 10⁻⁶ of the payoff range: {len(small)}" + (" (" + ", ".join(f"{r.draw} with {NAMES[r.cards, r.raises]}" for r in small.itertuples()) + ")" if len(small) else "") + ". P3 and P4 compare runs on the same game, so lag and raw error are one number there.", ""]
    far = {n: [math.exp(1.96 * x[m].std(ddof=1) / math.sqrt(len(x[m]))) for m in ("lag", "raw")] for n, x in e.items()}
    line = {n: max(T.LINES[n][0], 1 / T.LINES[n][0]) for n in e}
    out += ["Chance's reach by the spread of all these draws (lag, raw error): " + ", ".join(f"{n} {a:.2f} and {b:.2f}{f', **over its line of {line[n]:.2f}: chance alone could have hidden it**' if max(a, b) > line[n] else ''}" for n, (a, b) in far.items()) + ".", ""]
    out += ["### With and without a random table, and by kind", "", "*By kind:* the band if whole kinds of three-card games are redrawn, not single draws (t51_traits.py). No verdict uses it.", ""]
    rows = []
    for n, x in e.items():
        for m in ("lag", "raw"):
            y = x[m]
            t = table.reindex(y.index)
            low, high = T.band_by(y, kinds.reindex(y.index))
            rows.append([n, m, f"{ratio(y[t])}, {int(t.sum())}", f"{' and '.join(f'{math.exp(v):.2f}' for v in y[~t])}" or "none", f"{math.exp(low):.2f} to {math.exp(high):.2f}", f"{int((y > 0).sum())} of {len(y)}", f"{math.exp(y.min()):.2f} to {math.exp(y.max()):.2f}", f"{y.std(ddof=1):.2f}"])
    t = table.reindex(mean["plain"].index)
    for a, y in mean.items():
        rows.append(["P5", f"hole factor, {a}", f"{ratio(y[t])}, {int(t.sum())}", " and ".join(f"{math.exp(v):.2f}" for v in y[~t]) or "none", "{:.2f} to {:.2f}".format(*map(math.exp, T.band_by(y, kinds.reindex(y.index)))), f"{int((y > 0).sum())} of {len(y)}", f"{math.exp(y.min()):.2f} to {math.exp(y.max()):.2f}", f"{y.std(ddof=1):.2f}"])
    out += grid(["", "", "With a table, draws", "Without, each draw", "Band by kind", "Draws above 1", "Lowest and highest draw", "Spread of ln between draws"], rows)
    k = traits[traits.raises == 1].groupby("cards").kind.nunique()
    out += [f"Different games but for the cards' names: {k[3]} among the {len(draws)} with three cards, {k[5]} among the {len(draws)} with five (either number of raises).", ""]

    # levels
    out += ["## Errors by shape and arm", "", f"Geometric means over {len(draws)} draws and two seeds.", ""]
    rows, g = [], runs.assign(lag=runs.raw / runs.exact, gauge=runs.raw / runs.average)
    geo = lambda x: math.exp(np.log(x).mean())                              # noqa: E731
    for k in T.SHAPES:
        for arm in ARMS:
            y = g[(g.cards == k[0]) & (g.raises == k[1]) & (g.arm == arm)]
            if len(y):
                rows.append([NAMES[k], arm, f"{R.games_of(arm, k):,}", f"{geo(y.exact):.2e}", f"{geo(y.raw):.2e}", f"{geo(y.average):.2e}", f"{geo(y[y.exact >= T.FLOOR].lag):.2f}", f"{y.seconds.mean():.0f}"])
    out += grid(["Shape", "Arm", "Games a pass", "Exact update", "Raw error", "Averaged weights", "Lag", "Seconds a run"], rows)

    # holes
    out += ["## How common are holes?", "", f"{R.S.EQUAL:,} games a pass on every shape{' (49,880 on the largest)' if R.S.VERSION == 1 else ''}, pull 0.1. *Hole factor:* the error after pass 1,000 over that with exact play at the rare places.", ""]
    rows, stored["common"] = [], {}
    for who in ("net", "avg"):
        for k in T.SHAPES:
            y = equal_games(holes[holes.who == who]).query("cards == @k[0] and raises == @k[1]")
            z = y.groupby("draw").ln.mean()
            n = int((y.ln >= math.log(T.FACTOR)).sum())
            if who == "net":
                stored["common"][f"{k[0]}{k[1]}"] = [n, len(y)]
            rows.append(["network" if who == "net" else "averaged weights", NAMES[k], f"{n} of {len(y)}", int((z >= math.log(T.FACTOR)).sum()), ratio(z), f"{math.exp(y.ln.max()):.1f}", f"{y.rare.mean():.0f} of {R.S.INFOSETS[k]}"])
    out += grid(["", "Shape", f"Runs with a factor of at least {T.FACTOR}", "Draws, mean of both seeds", "Mean factor (band)", "Largest", "Rare places, mean"], rows)
    out += ["The other arms (rare counts by their own games a pass, so not comparable between shapes):", ""]
    rows = []
    for arm in ("practice", "plain", "share"):
        for k in R.ARMS[arm]:
            y = net[(net.arm == arm) & (net.cards == k[0]) & (net.raises == k[1])]
            rows.append([arm, NAMES[k], f"{int((y.ln >= math.log(T.FACTOR)).sum())} of {len(y)}", ratio(y.groupby("draw").ln.mean()), f"{y.rare.mean():.0f} of {R.S.INFOSETS[k]}"])
    out += grid(["Arm", "Shape", f"Runs with a factor of at least {T.FACTOR}", "Mean factor (band)", "Rare places, mean"], rows)

    # exploring: the gauge
    out += ["## Exploring: the gauge", "", "The last network's error over that of its averaged weights, geometric mean over the readings after pass 800. No line was set.", ""]
    lg = np.log(g.gauge).groupby([g.arm, g.cards, g.raises, g.draw]).mean()
    rows = [[arm] + [ratio(lg[arm, k[0], k[1]]) if k in R.ARMS[arm] else "" for k in T.SHAPES] for arm in ARMS]
    out += grid(["Arm", *NAMES.values()], rows)
    f = lambda arm: {k: lg[arm, k[0], k[1]] for k in R.ARMS[arm]}           # noqa: E731
    p, t, m = f("practice"), f("table"), f("games") | {(5, 3): lg["practice", 5, 3]}
    rows = []
    for name, x in (("network, equal practice", p), ("network, equal games", m), ("table, equal practice", t)):
        rows.append([name, ratio((x[5, 1] - x[3, 1] + x[5, 3] - x[3, 3]) / 2), ratio((x[3, 3] - x[3, 1] + x[5, 3] - x[5, 1]) / 2)])
    out += grid(["How the gauge changes", "Five cards over three", "Three raises over one"], rows)
    out += [f"More games ({R.S.EQUAL:,} over equal practice): " + ", ".join(f"{NAMES[k]} {ratio(m[k] - p[k])}" for k in R.SMALLER) + ".", ""]

    # exploring: mixing
    out += ["## Exploring: how often exact play mixes", "", f"Solutions with a NashConv of at most {traits.nash_conv.max():.0e} of the payoff range. *Share:* of play at places where no action has 98%.", ""]
    rows = []
    for k in T.SHAPES:
        y = traits[(traits.cards == k[0]) & (traits.raises == k[1])]
        rows.append([NAMES[k], f"{int((y.mix_places > 0).sum())} of {len(y)}", f"{y.mix_share.median():.2f} ({y.mix_share.min():.2f} to {y.mix_share.max():.2f})", f"{y.mix_places.median():.0f} of {R.S.INFOSETS[k]}"])
    out += grid(["Shape", "Games that mix", "Share, median and range", "Mixing places reached, median"], rows)
    y = g[g.arm == "practice"].copy()
    y = np.log(y[["raw", "lag", "gauge"]].where(y.exact >= T.FLOOR, np.nan).assign(raw=y.raw, gauge=y.gauge)).groupby([y.draw, y.cards, y.raises]).mean().join(traits.set_index(["draw", "cards", "raises"]).mix_share)
    rows, i = [], T.redrawn(len(draws))[:2000]
    for what in ("lag", "raw", "gauge"):
        wide, mix = y[what].unstack([1, 2])[T.SHAPES].to_numpy(), y.mix_share.unstack([1, 2])[T.SHAPES].to_numpy()

        def both(a, b):
            ok = np.isfinite(a)
            inside = np.mean([T.ranks(a[ok[:, c], c], b[ok[:, c], c]) for c in range(4)])
            return T.ranks(a[ok], b[ok]), inside
        z = np.array([both(wide[j], mix[j]) for j in i])
        lo, hi = np.nanquantile(z, (.05, .95), axis=0)
        one = both(wide, mix)
        rows.append([what, *(f"{one[c]:+.2f} ({lo[c]:+.2f} to {hi[c]:+.2f})" for c in (0, 1)), *(f"{T.ranks(wide[np.isfinite(wide[:, c]), c], mix[np.isfinite(wide[:, c]), c]):+.2f}" for c in range(4))])
    out += ["Rank correlation of the share with what the network does at equal practice, bands over the draws:", ""] + grid(["", f"All {4 * len(draws)} games", "Mean of the four shapes", *NAMES.values()], rows)
    return out, stored, pd.DataFrame(by_draw).rename_axis("draw").join(table).join(kinds)
