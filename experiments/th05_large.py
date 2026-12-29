"""Topic T5, the 34 larger trees (5,000 to 20,000 nodes) in which somebody is free: does the second run's gain hold there?

The line stands in topics/theory/batch-01/T5.md, "Larger games", and in LINE below, both set before anything ran here.

    python th05_large.py play            first answers and second runs: results/th05-play-large.csv.gz, plans in HOME. Through th_slot.py. Refused before
                                         the opening. Goes on where it was stopped
    python th05_large.py read            the line, and beside it the share of the linear program's gain that the second run gets, players and families
    python th05_large.py odds 4000       how often the line says what if the mean gain is so and so: look trees of the same three families with over
                                         1,013 nodes, 28 base games drawn with replacement, their gains in proportion

Arms, all as in th05_free.py: CFR+ 1000, without and with the partner, half 10000, and the second answers after both. Nothing else runs here.
"""

import sys

import th_games as G
import th_pool as P
import th05_free as F
import th05_read as R
import numpy as np
import pandas as pd
from scipy import stats

FIRST = [("CFR+ 1000", F.RULES["CFR+"], 0.0, 0, [500, 1000]), ("CFR+ 1000 partner", F.RULES["CFR+"], F.SHARE, 1000 // F.PART, [500, 1000]),
         ("half 10000", F.HALF, 0.0, 0, [10_000]), ("beginner", G.RULES["cfr"], 0.0, 0, [10])]
FAMILIES = ["signal", "leduc", "duel"]


def gains(t, arm="CFR+ 1000 again", first="CFR+ 1000"):
    return R.gain(t, arm, first).mean(axis=1)


def LINE(t):
    """Yes: at least 2 points with the band above 1. No: the band below 2"""
    return R.Line("10. The gain holds in larger games (5,000 to 20,000 nodes)", {"gain": gains(t)},
                  lambda lo, hi: ((lo[0] + hi[0]) / 2 >= 0.02) & (lo[0] > 0.01), lambda lo, hi: hi[0] < 0.02)


def share(got, most, base):
    """(what is got over the most that can be got, its 95% band). Both are summed over the trees, base games count as one draw"""
    ok = (got.notna() & most.notna()).to_numpy()
    code, names = pd.factorize(base[got.index].to_numpy())
    a, b = (np.bincount(code, np.where(ok, v.to_numpy(float), 0.0), len(names)) for v in (got, most))
    r, C = a.sum() / b.sum(), len(names)
    h = stats.t.ppf(0.975, C - 1) * np.sqrt(((a - r * b) ** 2).sum() * C / (C - 1)) / b.sum()
    return r, r - h, r + h


def measure(half, trees, done):
    """th05_free.measure with these arms only"""
    data, plays, lines = [P.load(t) for t in trees], {}, {}
    out = F.run([game for game, _ in data], [(i, rule, part, until, 0, at) for i in range(len(trees)) for _, rule, part, until, at in FIRST], f"play-{half}")
    for i, (tree, (game, s)) in enumerate(zip(trees, data)):
        r = {arm: out[i * len(FIRST) + j] for j, (arm, *_) in enumerate(FIRST)}
        w = F.Erring(game, s, dict(even=game.plans(game.uniform()), beginner=F.average(game, r["beginner"][10]), slips=F.slips(game, s)))
        arms = {a: F.average(game, r[a][1000], r[a][500]) for a in ("CFR+ 1000", "CFR+ 1000 partner")} | {"half 10000": F.last(game, F.HALF, r["half 10000"][10_000], 10_000)}
        lines[tree] = {a: dict(error=game.nash_conv(x) / game.range, **{f"win_{foe}": v for foe, v in w.win(x).items()}, waste=w.waste(x, "beginner")) for a, x in arms.items()}
        plays |= {f"{tree}|{a}|{p}": x[p] for a, x in arms.items() for p in (0, 1)}
    F.keep(f"plays-{half}-{trees[0]}", plays, lines, done)


def play(chunk=5):
    trees = F.trees_of("large").index
    P.check_open(trees)
    first, second = (P.Lines(F.HOME / f"{name}-large.jsonl") for name in ("play", "again"))
    for step, done in ((measure, first), (F.measure_again, second)):
        left = [t for t in trees if t not in done]
        for part in range(0, len(left), chunk):
            step("large", left[part:part + chunk], done)
            print(f"{step.__name__}: {min(part + chunk, len(left))} of {len(left)} trees", flush=True)
    F.save("th05-play-large", [dict(tree=t, arm=a, **(first[t].get(a, {}) | second[t].get(a, {}))) for t in trees for a in first[t] | second[t]])


def read(half="large", keep=None):
    t, d = R.table(half), R.fresh(half)
    if keep is not None:
        d = d[keep(d)]
        t = {k: v.loc[d.index.intersection(v.index)] for k, v in t.items()}
    trees = t["error"].index
    base, family = d.base[trees], d.family[trees]
    line = LINE(t)
    got, a = R.answer(line, base)
    print(f"{len(trees)} fresh trees with somebody free, {base.nunique()} base games, {int(d.nodes[trees].min())} to {int(d.nodes[trees].max())} nodes\n{line.name}\n"
          f"    {({1: 'YES', 0: 'UNDECIDED', -1: 'NO'})[int(a[0])]}: {R.show(zip(line.values, got))}, 95% band\nBESIDE THE LINE")
    for arm, first in (("CFR+ 1000 again", "CFR+ 1000"), ("half 10000 again", "half 10000")):
        most = gains(t, "CFR+ 1000 program") if arm.startswith("CFR+") else None
        print(f"{arm} less {first}: {R.show([('', R.ends(gains(t, arm, first), base, .95))]).strip()}" +
              ("" if most is None else ", the program's gain " + R.show([("", R.ends(most, base, .95))]).strip() + ", share of it " + "{:.0%} ({:.0%} to {:.0%})".format(*share(gains(t, arm, first), most, base))))
        g = R.gain(t, arm, first, R.PLAYERS)
        for k in R.PLAYERS:
            print(f"    {k:9}{int(g[k].notna().sum()):4} trees  {R.show([('', R.ends(g[k], base, .95))]):30} better by a point {(g[k] > .01).mean():4.0%}, worse {(g[k] < -.01).mean():4.0%}, worst {100 * g[k].min():6.2f}")
    print(f"CFR+ 1000 partner less CFR+ 1000, from the one ahead: {R.show([('', R.ends(R.gain(t, 'CFR+ 1000 partner', 'CFR+ 1000')['ahead'], base, .95))]).strip()}")
    print(pd.DataFrame({"trees": gains(t).groupby(family).size(), "gain": 100 * gains(t).groupby(family).mean(), "program's": 100 * gains(t, "CFR+ 1000 program").groupby(family).mean()}).round(2).to_string())
    arms = list(t["error"])
    print(pd.DataFrame({"error, median": t["error"][arms].median(), "90%": t["error"][arms].quantile(.9), "waste": 100 * t["waste"][arms].mean(), "wasteful %": 100 * R.over(t["waste"][arms]).mean(),
                        "back, median": t["back"][arms].median(), "back, max": t["back"][arms].max()}).to_string(float_format=lambda v: f"{v:.3g}"))
    print("tree by tree, points:\n" + pd.DataFrame({"nodes": d.nodes[trees], "waste": 100 * t["waste"]["CFR+ 1000"], "gain": 100 * gains(t), "program's": 100 * gains(t, "CFR+ 1000 program")}).sort_values("nodes").round(2).to_string())


def odds(draws):
    t, d = R.table("look"), R.fresh("look")
    some = d.index[d.family.isin(FAMILIES) & (d.nodes > 1013)]
    base, there = d.base[some], R.fresh("large")
    x, rng, names = gains(t)[some], np.random.default_rng(939_061), base.nunique()
    weight = rng.multinomial(there.base.nunique(), np.full(names, 1 / names), draws).astype(float)
    line, mean = LINE({k: v.loc[some] for k, v in t.items()}), float(x.mean())
    print(f"{len(some)} look trees, {names} base games, mean gain {100 * mean:.2f}. {there.base.nunique()} base games drawn {draws} times")
    mix = there.family.value_counts(normalize=True)
    print(f"mean gain in the family mix of the larger trees: {100 * sum(mix[f] * x[d.family[some] == f].mean() for f in mix.index):.2f}")
    for truth in (0, 1, 1.5, 2, 2.5, 3, 4):
        a = R.answer(line, base, weight, lambda v: v * truth / 100 / mean)[1]
        print(f"  {truth:4}: {(a == 1).mean():6.1%} yes {(a == -1).mean():6.1%} no {(a == 0).mean():6.1%} undecided")


if __name__ == "__main__":
    if sys.argv[1:] == ["play"]:
        play()
    elif sys.argv[1:] == ["read"]:
        read()
    elif sys.argv[1:2] == ["odds"] and len(sys.argv) == 3:
        odds(int(sys.argv[2]))
    else:
        sys.exit(__doc__)
