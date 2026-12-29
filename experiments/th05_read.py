"""Reads the runs of topic T5 by the lines of topics/theory/batch-01/T5.md. Runs nothing, takes a few seconds.

    python th05_read.py HALF              every line: what was measured, its band, the answer. Beside them families, other players, prices
    python th05_read.py look odds 4000    how often each line says yes, no or neither if the truth is as in the look half: its base games are drawn
                                          again, as many as the test half has. And the main line if the true gain were another one

What counts: trees that aren't a used game or a twin (`fresh`), with somebody free. BANDS: mean and t band, where trees grown from the same base
game count as one draw (cluster-robust, degrees of freedom: base games less one). The main line's band is 98%, all others 95%.
Everything is in shares of what can be won (th05_free.py, POINTS). A player counts in the trees where at least 1% of the payoff range can be won from
them (AT_LEAST), and waste where the beginner does. STRANGERS: the four players who err and aren't the partner of any run.
"""

import sys
from typing import Callable, NamedTuple

import th_pool as P
import th05_free as F
import numpy as np
import pandas as pd
from scipy import stats

STRANGERS = ["beginner", "slips", "guesser", "ahead"]
PLAYERS = ["even"] + STRANGERS
AT_LEAST = 0.01


class Line(NamedTuple):
    name: str
    values: dict                                                 # {what: a number for each tree, NaN where there is none}
    yes: Callable                                                # from the ends of the bands, lo and hi, [value, ...]
    no: Callable
    level: float = 0.95


def fresh(half):
    """The trees that count, in the order of the table"""
    d = F.trees_of(half)
    return d[d.used_twin.isna() & d.pool_twins.isna()]


def table(half):
    """{column: tree x arm}, fresh trees only"""
    r = pd.read_csv(P.RESULTS / f"th05-play-{half}.csv.gz")
    r = r[r.tree.isin(fresh(half).index)]
    t = {k: r.pivot(index="tree", columns="arm", values=k) for k in r.columns[2:]}
    for k in PLAYERS:
        t[f"can_{k}"] = t[f"win_{k}"]["can be won"]
        t[f"win_{k}"] = t[f"win_{k}"].where(t[f"can_{k}"] >= AT_LEAST)
    t["waste"] = t["waste"].where(t["win_beginner"]["can be won"] >= AT_LEAST)               # the beginner is who it's measured against
    return {k: v if v.ndim == 1 else v.drop(columns="can be won") for k, v in t.items()}


def gain(t, arm, first, players=STRANGERS):
    """tree x player: how much more `arm` wins than `first`"""
    return pd.DataFrame({k: t[f"win_{k}"][arm] - t[f"win_{k}"][first] for k in players})


def near(t, arm, end, players=PLAYERS[:3], within=0.01):
    """1 for a tree where all three wins of `arm` are within a point of those of `end`. No forecast counts as a miss"""
    off = pd.concat([(t[f"win_{k}"][arm] - t[f"win_{k}"][end]).abs() for k in players], axis=1)
    return (t["error"][arm].notna() & ~(off > within).any(axis=1)).astype(float)


def over(waste, line=0.01):
    """1 for a tree that wastes a point or more, 0 for less, NaN where the waste isn't counted"""
    return (waste >= line).astype(float).where(waste.notna())


def lines(t):
    waste = t["waste"]
    more = lambda arm, first: gain(t, arm, first).mean(axis=1)                               # the mean over the strangers there is something to win from
    lost = gain(t, "CFR+ 1000 again", "CFR+ 1000", PLAYERS).min(axis=1) < -0.01
    partner = gain(t, "CFR+ 1000 partner", "CFR+ 1000")
    return [
        Line("MAIN. The second run wins 2 points more from strangers", {"gain": more("CFR+ 1000 again", "CFR+ 1000")},
             lambda lo, hi: lo[0] > 0.02, lambda lo, hi: hi[0] < 0.02, 0.98),
        Line("2. It never harms: trees that lose a point to any of the five, under 2%", {"harmed": lost.astype(float)},
             lambda lo, hi: hi[0] < 0.02, lambda lo, hi: lo[0] > 0.02),
        Line("3. Exact answers gain as well (half prediction, 10,000 passes)", {"gain": more("half 10000 again", "half 10000")},
             lambda lo, hi: lo[0] > 0.02, lambda lo, hi: hi[0] < 0.02),
        Line("4. A third of the trees waste a point or more", {"wasteful": over(waste["CFR+ 1000"])},
             lambda lo, hi: lo[0] > 1 / 3, lambda lo, hi: hi[0] < 0.15),
        Line("5. All rules waste alike: within a point of CFR+", {k: waste[k] - waste["CFR+ 10000"] for k in ("half 10000", "DCFR 10000", "UC", "RSHALF")},
             lambda lo, hi: ((lo > -0.01) & (hi < 0.01)).all(0), lambda lo, hi: ((lo > 0.01) | (hi < -0.01)).any(0)),
        Line("6. Linear programs waste 2 points more than CFR+", {k: waste[k] - waste["CFR+ 10000"] for k in ("corner", "inside")},
             lambda lo, hi: (lo > 0.02).all(0), lambda lo, hi: (hi < 0.02).any(0)),
        Line("7. The partner leans: more from beginner and slips, less from the one ahead", {k: partner[k] for k in ("beginner", "slips", "ahead")},
             lambda lo, hi: (lo[0] > 0) & (lo[1] > 0) & (hi[2] < 0), lambda lo, hi: (hi[0] < 0) | (hi[1] < 0) | (lo[2] > 0)),
        Line("8. The end is foretold after 30 passes: half prediction, 75% of the trees", {"right": near(t, "half told 30", "half 10000")},
             lambda lo, hi: lo[0] > 0.75, lambda lo, hi: hi[0] < 0.5),
        Line("9. The same for CFR+", {"right": near(t, "CFR+ told 30", "CFR+ 10000 last")}, lambda lo, hi: lo[0] > 0.75, lambda lo, hi: hi[0] < 0.5),
    ]


def ends(values, base, level, weight=None):
    """(mean, lo, hi) of a number for each tree, base games drawn as a whole. weight: [draw, base game] how often each one was drawn"""
    ok = values.notna().to_numpy()
    code, names = pd.factorize(base[values.index].to_numpy())
    n = np.bincount(code, ok, len(names))
    s = np.bincount(code, np.where(ok, values.to_numpy(float), 0.0), len(names))
    w = np.ones((1, len(names))) if weight is None else weight
    N, C = w @ n, w @ (n > 0)
    m = w @ s / N
    spread = (w * (s - m[:, None] * n) ** 2).sum(1) * C / (C - 1)
    h = stats.t.ppf((1 + level) / 2, C - 1) * np.sqrt(spread) / N
    return m, m - h, m + h


def answer(line, base, weight=None, change=lambda x: x):
    got = [ends(change(v), base, line.level, weight) for v in line.values.values()]
    lo, hi = np.array([g[1] for g in got]), np.array([g[2] for g in got])
    yes = line.yes(lo, hi)
    return got, np.where(yes, 1, np.where(line.no(lo, hi), -1, 0))


def show(got, unit=100):
    return ", ".join(f"{k} {unit * m[0]:.2f} ({unit * lo[0]:.2f} to {unit * hi[0]:.2f})" for k, (m, lo, hi) in got)


def read(half):
    t, d = table(half), fresh(half)
    trees = t["error"].index
    base, family = d.base[trees], d.family[trees]
    say = lambda x, level=0.95: show([("", ends(x, base, level))]).strip()
    print(f"{half}: {len(trees)} fresh trees with somebody free, from {base.nunique()} base games. Everything in points. Trees where a player counts: "
          + ", ".join(f"{k} {int(t[f'win_{k}']['CFR+ 1000'].notna().sum())}" for k in PLAYERS) + "\n")
    for line in lines(t):
        got, a = answer(line, base)
        print(f"{line.name}\n    {({1: 'YES', 0: 'UNDECIDED', -1: 'NO'})[int(a[0])]}: {show(zip(line.values, got))}, {100 * line.level:.0f}% bands")

    print("\nBESIDE THE LINES")
    for arm, first in (("CFR+ 1000 again", "CFR+ 1000"), ("CFR+ 1000 again alone", "CFR+ 1000"), ("CFR+ 1000 program", "CFR+ 1000"), ("half 10000 again", "half 10000"),
                       ("CFR+ 1000 partner", "CFR+ 1000"), ("CFR+ 10000 partner", "CFR+ 10000"), ("half 10000 partner", "half 10000"), ("CFR+ 10000", "CFR+ 1000")):
        g = gain(t, arm, first, PLAYERS)
        print(f"{arm} less {first}. Mean over strangers {say(g[STRANGERS].mean(axis=1))}")
        for k in PLAYERS:
            print(f"    {k:9}{int(g[k].notna().sum()):4} trees  {say(g[k]):32} better by a point {(g[k] > .01).mean():4.0%}, worse {(g[k] < -.01).mean():4.0%}, worst {100 * g[k].min():6.1f}")
    g = gain(t, "CFR+ 1000 again", "CFR+ 10000").mean(axis=1)
    print(f"Second run (3 x 1,000 passes) less CFR+ after 10,000: {say(g)}. Gain in trees where the first answer wastes a point: "
          f"{say(gain(t, 'CFR+ 1000 again', 'CFR+ 1000').mean(axis=1)[t['waste']['CFR+ 1000'] >= .01])}")
    x = gain(t, "CFR+ 1000 again", "CFR+ 1000").mean(axis=1)
    one = x.groupby(base).mean()
    print(f"Main line with one number for each base game: {show([('', ends(one, pd.Series(one.index, one.index), .98))]).strip()}. "
          f"Quarters of the trees: {', '.join(f'{100 * q:.2f}' for q in x.quantile([.25, .5, .75]))}. Under a tenth of a point in {(x < .001).mean():.0%}")
    r = pd.concat([(t[f"win_{k}"]["CFR+ 1000 again"] - t[f"win_{k}"]["CFR+ 1000"]) * t[f"can_{k}"] for k in STRANGERS], axis=1).mean(axis=1)
    print(f"The same gain as a share of the payoff range, in percent: {say(r)}")
    told = pd.read_csv(P.RESULTS / f"th05-told-{half}.csv.gz").set_index("tree").loc[trees]
    none = told.inside_waste < 1e-6                              # if any solution is dominated, so is every one with the largest support
    print(f"Told beforehand: no solution is dominated in {none.sum()} trees, so nothing can be gained there. Largest gain {100 * x[none].max():.2f}, largest waste "
          f"{100 * t['waste']['CFR+ 1000'][none].max():.2f}. Elsewhere the mean gain is {100 * x[~none].mean():.2f}. The choice among solutions decides, against even play: "
          f"median {100 * (told.pick_even - told.worst_even).median():.0f}, mean {100 * (told.pick_even - told.worst_even).mean():.0f}")
    path = (d.free_path0 + d.free_path1)[trees] > 0
    for name, part in (("family", family), ("free where play gets to", path)):
        print(pd.DataFrame({"trees": x.groupby(part).size(), "main gain": 100 * x.groupby(part).mean(), "wasteful %": 100 * over(t["waste"]["CFR+ 1000"]).groupby(part).mean(),
                            "waste": 100 * t["waste"]["CFR+ 1000"].groupby(part).mean(), "partner, ahead": 100 * gain(t, "CFR+ 1000 partner", "CFR+ 1000")["ahead"].groupby(part).mean()})
              .rename_axis(name).round(2).to_string())
    arms = [a for a in t["error"] if "told" not in a and "now" not in a]
    print(pd.DataFrame({"error, median": t["error"][arms].median(), "90%": t["error"][arms].quantile(.9), **{k: 100 * t[f"win_{k}"][arms].mean() for k in PLAYERS},
                        "waste": 100 * t["waste"][arms].mean(), "median": 100 * t["waste"][arms].median(), "wasteful %": 100 * over(t["waste"][arms]).mean(),
                        "back, 90%": t["back"][arms].quantile(.9), "back, max": t["back"][arms].max()}).to_string(float_format=lambda v: f"{v:.3g}"))
    for rule, end in (("half", "half 10000"), ("CFR+", "CFR+ 10000 last")):
        for passes in F.EARLY:
            told, now = near(t, f"{rule} told {passes}", end), near(t, f"{rule} now {passes}", end)
            print(f"{rule} after {passes} passes: end foretold {told.mean():.0%}, already there {now.mean():.0%}, foretold where it isn't {told[now == 0].mean():.0%} of {int((now == 0).sum())}")
    for rule in ("CFR+", "half"):
        for passes in (1000, 10_000):
            r = np.log10(t["error"][f"{rule} {passes} partner"].clip(1e-9)) - np.log10(t["error"][f"{rule} {passes}"].clip(1e-9))
            print(f"price of the partner, {rule} {passes}: error times " + " ".join(f"{10 ** e[0]:.2f}" for e in ends(r, base, .95)) + f", ten times worse in {(r > 1).mean():.0%}")
    s = pd.read_csv(P.RESULTS / f"th05-sums-{half}.csv.gz")
    s = {k: s[s.tree.isin(trees)].pivot(index="tree", columns="pass", values=k) for k in ("error", "sums", "account")}
    a, b = F.SUMS[0], F.SUMS[-1]
    settled, grow, stands = s["error"][b] < 1e-6, s["sums"][b] / s["sums"][a], (s["account"][b] / s["account"][a]).between(0.5, 2)
    print(f"CFR+ from pass {a} to {b}: {settled.sum()} trees settle, account within 2 times in {stands[settled].mean():.0%} of them ({stands[~settled].mean():.0%} of the others). "
          f"Sums grew by under 1% in {(grow < 1.01).sum()}, over 1.5 times in {(grow > 1.5).sum()} (there the account {stands[grow > 1.5].mean():.0%})")


def odds(half, draws):
    t, d, there = table(half), fresh(half), fresh("test")
    base, rng, bases = d.base[t["error"].index], np.random.default_rng(939_050), there.base.nunique()
    count = base.nunique()
    weight = rng.multinomial(bases, np.full(count, 1 / count), draws).astype(float)
    tell = lambda a: f"{(a == 1).mean():6.1%} yes {(a == -1).mean():6.1%} no {(a == 0).mean():6.1%} neither"
    print(f"{draws} draws of {bases} base games (the test half has {len(there)} fresh trees with somebody free) out of the {count} of `{half}`")
    for line in lines(t):
        print(f"  {tell(answer(line, base, weight)[1])}   {line.name}")
    line = lines(t)[0]
    now = float(line.values["gain"].mean())
    print("the main line if the true gain were another one, in points, everything in proportion:")
    for truth in (0, 1, 1.5, 2, 2.5, 3, 4):
        print(f"  {truth:4}: {tell(answer(line, base, weight, lambda x: x * truth / 100 / now)[1])}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4) or sys.argv[1] not in ("look", "test", "large") or sys.argv[2:3] not in ([], ["odds"]):
        sys.exit(__doc__)
    odds(sys.argv[1], int(sys.argv[3])) if sys.argv[2:] else read(sys.argv[1])
