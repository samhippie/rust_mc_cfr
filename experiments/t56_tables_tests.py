"""Topic 56: the analysis (t56_tables.py) on made-up numbers. Writes HOME/analysis-tested.json, which `t56_tables.py tables` asks for, if everything holds

    python experiments/t56_tables_tests.py

Whatever t56_tables.py gets from arrays is worked out here once more by plain loops over games, pairs, subsets and redrawings.
"""

import itertools
import json
import math
import random
import sys

sys.dont_write_bytecode = True

import numpy as np

import t56_tables as T

FAMILIES, NAMES = ["duel"] * 4 + ["signal"] * 4, [f"g{k}" for k in range(8)]
SHAPES = [0, 0, 1, 1, 2, 3, 4, 4]                                           # which games are built alike, as among the real ones
bad = []


def say(what, ok, found=""):
    print(f"{'ok  ' if ok else 'FAIL'} {what}{f': {found}' if found != '' else ''}", flush=True)
    if not ok:
        bad.append(what)


# ---------------------------------------------------------------- the same numbers by loops


def sign(x):
    return int(x > 0) - int(x < 0)


def value(E, g, a, b):
    return sum(math.log(E[g][a][s] / E[g][b][s]) for s in (0, 1)) / 2


def counts(E, g, a, b, ratio=1.25):
    r = [E[g][a][s] / E[g][b][s] for s in (0, 1)]
    return (r[0] - 1) * (r[1] - 1) > 0 and (math.sqrt(r[0] * r[1]) >= ratio or math.sqrt(r[0] * r[1]) <= 1 / ratio)


def one_game(E, g, helpers):
    """Share of right pairs of game g, predicted from this list of games"""
    n = right = 0
    for a in range(8):
        for b in range(a + 1, 8):
            if counts(E, g, a, b):
                n += 1
                s = sign(sum(value(E, h, a, b) for h in helpers)) * sign(value(E, g, a, b))
                right += {1: 1, 0: 0.5, -1: 0}[s]
    return right / n if n else None


def mean(x):
    x = [y for y in x if y is not None]
    return sum(x) / len(x)


def slow_share(E):
    return mean([one_game(E, g, [h for h in range(8) if h != g]) for g in range(8)])


def slow_curve(E, k):
    return mean([None if one_game(E, g, [0]) is None else mean([one_game(E, g, s) for s in itertools.combinations([h for h in range(8) if h != g], k)]) for g in range(8)])


def slow_redrawn(E, times):
    out = []
    for row in times:
        bag = [g for g, n in enumerate(row) for _ in range(n)]
        out.append(mean([one_game(E, g, [h for h in bag if h != g]) for g in bag]))
    return out


def slow_shapes(E, times=None):
    """From games of other shapes only: the share, or the share of every redrawing"""
    bags = [list(range(8))] if times is None else [[g for g, n in enumerate(row) for _ in range(n)] for row in times]
    return [mean([one_game(E, g, [h for h in bag if SHAPES[h] != SHAPES[g]]) for g in bag]) for bag in bags]


def slow_ceiling(E, by_seed):
    out = []
    for g in range(8):
        n = right = 0
        for a in range(8):
            for b in range(a + 1, 8):
                for s in (0, 1):
                    r = E[g][a][s] / E[g][b][s]
                    if r >= 1.25 or r <= 0.8:
                        n += 1
                        guess = E[g][a][1 - s] - E[g][b][1 - s] if by_seed else sum(value(E, h, a, b) for h in range(8) if h != g)
                        right += sign(guess) == sign(r - 1)
        out.append(right / n if n else None)
    return mean(out)


def slow_switch(E, k):
    high = [[0.4, 4, 0.003, 0.05][k] == r[k] for r in T.RECIPES]
    e = [mean([math.log(x) for r in range(8) if high[r] for x in E[g][r]]) - mean([math.log(x) for r in range(8) if not high[r] for x in E[g][r]]) for g in range(8)]
    return sum(sign(sum(e) - x) == sign(x) for x in e), math.exp(sum(e) / 8)


def made(effect, noise, rng):
    """Errors from ln effects, games x recipes, with noise by seed"""
    return np.exp(np.asarray(effect)[:, :, None] - 5 + noise * rng.standard_normal((8, 8, 2)))


# ---------------------------------------------------------------- the design

rng = np.random.default_rng(1)
plan = [(0.1, 1, 0.001, 0), (0.4, 1, 0.001, 5), (0.1, 4, 0.001, 5), (0.4, 4, 0.001, 0), (0.1, 1, 0.003, 5), (0.4, 1, 0.003, 0), (0.1, 4, 0.003, 0), (0.4, 4, 0.003, 5)]
say("the eight recipes are those of the plan's table", [(a, b, c, round(100 * d)) for a, b, c, d in T.RECIPES] == plan)
z = np.where(T.HIGH, 1, -1)
say("the fourth switch is the product of the other three; every two switches meet equally often", (z[:, 3] == z[:, 0] * z[:, 1] * z[:, 2]).all() and (z.T @ z == 8 * np.eye(4)).all())

# ---------------------------------------------------------------- by loops

for k, noise in enumerate((0.05, 0.3, 0.3, 0.8)):
    common = 0.35 * rng.standard_normal(8)
    E = made(common + 0.35 * rng.standard_normal((8, 8)), noise, rng)
    m, times = T.everything(E, FAMILIES, NAMES, SHAPES), T.redrawn(FAMILIES, 40, 9)
    pairs = [(m["share"], slow_share(E)), (m["ceiling"], slow_ceiling(E, True)), (m["same_pairs"], slow_ceiling(E, False))]
    pairs += [(m["curve"][str(n)], slow_curve(E, n)) for n in (1, 2, 4, 7)] + list(zip(T.shares_redrawn(E, times), slow_redrawn(E, times)))
    pairs += [(x[i], y) for j, x in enumerate((a["right"], a["effect"]) for a in m["switches"]) for i, y in enumerate(slow_switch(E, j))]
    pairs += [(m["families"][f]["own"], mean([one_game(E, g, [h for h in r if h != g]) for g in r])) for f, r in (("duel", range(4)), ("signal", range(4, 8)))]
    pairs += [(m["families"][f]["other_family"], mean([one_game(E, g, o) for g in r])) for f, r, o in (("duel", range(4), range(4, 8)), ("signal", range(4, 8), range(4)))]
    pairs += [(m["share"], m["curve"]["7"]), (m["other_shapes"]["share"], slow_shapes(E)[0])] + list(zip(T.shares_redrawn(E, times, T.apart(SHAPES)), slow_shapes(E, times)))
    say(f"made-up set {k + 1}, noise {noise}: share {m['share']:.3f}, band {m['band'][0]:.2f} to {m['band'][1]:.2f}, {len(pairs)} numbers against loops", max(abs(a - b) for a, b in pairs) < 1e-12, f"largest difference {max(abs(a - b) for a, b in pairs):.0e}")

# ---------------------------------------------------------------- recipes that agree everywhere

order = np.linspace(0, 2.1, 8)                                              # neighbours 1.35 times apart
E = made(np.tile(order, (8, 1)) + 0.5 * rng.standard_normal((8, 1)), 0.01, rng)
m = T.everything(E, FAMILIES, NAMES, SHAPES)
say("agree everywhere: all right from 1, 2, 4 and 7 games, band and ceiling at 1, step 2", all(x == 1 for x in (*m["curve"].values(), m["ceiling"], *m["band"], m["same_pairs"])) and m["verdict"] == "step 2" and not m["band_spans_line"] and all(g["counting"] == 28 for g in m["games"]))
say("agree everywhere: the shuffled recipes still give one half", abs(m["chance"] - 0.5) < 0.02 and m["chance_as_high"] == 0, f"{m['chance']:.3f}, {m['chance_band'][0]:.2f} to {m['chance_band'][1]:.2f}")

# ---------------------------------------------------------------- pure chance

xs = [T.everything(made(0.6 * rng.standard_normal((8, 8)), 0.02, rng), FAMILIES, NAMES, SHAPES) for _ in range(40)]
more = [T.share(made(0.6 * rng.standard_normal((8, 8)), 0.02, rng)) for _ in range(2000)]
say("pure chance: the mean share of 2,000 sets is one half", abs(np.mean(more) - 0.5) < 0.01, f"{np.mean(more):.3f}, single sets {np.quantile(more, 0.05):.2f} to {np.quantile(more, 0.95):.2f}")
say("pure chance: the ceiling stays high, most verdicts are `stop`", np.mean([x["ceiling"] for x in xs]) > 0.97 and sum(x["verdict"] == "stop" for x in xs) >= 39, f"{np.mean([x['ceiling'] for x in xs]):.3f}, {sum(x['verdict'] == 'stop' for x in xs)} of 40")
say("pure chance: the middle of the bands lies at one half too, so no game predicts itself", abs(np.mean([np.mean(x["band"]) for x in xs]) - 0.5) < 0.03, f"{np.mean([np.mean(x['band']) for x in xs]):.3f}")


def with_itself(E, times):
    v, use = T.ratios(E).mean(2), T.counting(T.ratios(E))
    guess = np.repeat((times @ v)[:, None], 8, 1) - v[None] * (times[:, :, None] > 0)       # only one copy taken out: a game drawn twice predicts itself
    return T.weighted(T.by_game(T.hits(guess, v[None]), use[None]), times)


E = made(0.6 * rng.standard_normal((8, 8)), 0.02, rng)
times = T.redrawn(FAMILIES)
a, b = np.nanmean(with_itself(E, times)), np.nanmean(T.shares_redrawn(E, times))
say("the rule matters: letting a game drawn twice predict itself lifts the redrawn mean of a chance set", a - b > 0.05, f"{b:.2f} without, {a:.2f} with")
say("redrawings: four and four, 10,000, the same every time", (times[:, :4].sum(1) == 4).all() and (times[:, 4:].sum(1) == 4).all() and len(times) == 10_000 and (times == T.redrawn(FAMILIES)).all())
one = np.array([[4, 0, 0, 0, 0, 0, 0, 4]])                                  # the narrowest redrawing: two different games are left
say("a redrawing of one duel and one signal game: each is predicted from the other alone", abs(T.shares_redrawn(E, one)[0] - (one_game(E, 0, [7]) + one_game(E, 7, [0])) / 2) < 1e-12)

# ---------------------------------------------------------------- near the line

base = np.tile(order, (8, 1))
base[6:] = -0.75 * order                                                    # two games the other way round: always wrong, the other six always right
E = made(base, 0.0, rng)
m = T.everything(E, FAMILIES, NAMES, SHAPES)
say("six games right, two the other way round: exactly 0.75, which is `at least`", m["share"] == 0.75 and m["verdict"] == "step 2" and m["band_spans_line"], f"{m['share']}, band {m['band'][0]:.2f} to {m['band'][1]:.2f}")
E2 = E.copy()
E2[0, [0, 1]] = E2[0, [1, 0]]                                               # in one game two neighbours change places: one pair of 28 is wrong there
m = T.everything(E2, FAMILIES, NAMES, SHAPES)
say("one pair of one game the other way round: just under the line, `stop`", abs(m["share"] - (5 + 27 / 28) / 8) < 1e-12 and m["verdict"] == "stop" and m["band_spans_line"], f"{m['share']:.4f}")
base[6] = order
E3 = made(base, 0.0, rng)
m = T.everything(E3, FAMILIES, NAMES, SHAPES)
say("seven games right, one the other way round: 0.875", m["share"] == 0.875 and m["verdict"] == "step 2", m["share"])

# ---------------------------------------------------------------- pairs that don't count, games without one

base = np.tile(order, (8, 1))
base[3] = 0.001 * np.arange(8)[::-1]
m = T.everything(made(base, 0.0, rng), FAMILIES, NAMES, SHAPES)
say("a game without a counting pair drops out and is named; the others stay at 1", m["dropped"] == ["g3"] and m["share"] == 1 and m["games"][3]["share"] != m["games"][3]["share"] and m["games"][3]["counting"] == 0)
E = made(np.tile(order, (8, 1)), 0.0, rng)
E[2, 0] = np.exp(-5) * np.array([9.0, 0.9])                                 # against recipe 2 one seed says worse, the other better
d = T.ratios(E)
say("a pair whose seeds disagree doesn't count, however large its mean", abs(d[2, 0].mean()) > 0.7 and not T.counting(d)[2, 0] and not counts(E, 2, 0, 1) and T.everything(E, FAMILIES, NAMES, SHAPES)["disagree"] > 0)
E = np.ones((8, 8, 2))
E[:, 0], E[:, 1] = 1.2499, 1.0
E[0, 0], E[1, 0] = 1.2501, 1 / 1.2501
use = T.counting(T.ratios(E))[:, 0]
say("the threshold of 1.25 holds both ways", use.tolist() == [True, True] + [False] * 6)

# ---------------------------------------------------------------- a dull reason: one switch is always better

e = np.where(T.HIGH[:, 2], 0.8, 0.0)[None] + 0.12 * rng.standard_normal((8, 8))
m = T.everything(made(e, 0.02, rng), FAMILIES, NAMES, SHAPES)
right = {x["switch"]: x["right"] for x in m["switches"]}
say("only the rate matters: the share is high, and the switch's own row shows why", m["share"] > 0.75 and right["rate"] == 8 and m["switches"][2]["effect"] > 1.9, f"share {m['share']:.2f}, switches {right}")
e = np.where(T.HIGH[:, 0], 0.5, 0.0)[None] * np.array([1, 1, 1, 1, -1, -1, -1, -1])[:, None]
m = T.everything(made(e, 0.02, rng), FAMILIES, NAMES, SHAPES)
f = m["families"]
say("the pull helps in one family and harms in the other: right within a family, wrong across", f["duel"]["own"] == f["signal"]["own"] == 1 and f["duel"]["other_family"] == f["signal"]["other_family"] == 0, f"share {m['share']:.2f}")

# ---------------------------------------------------------------- games built alike (amendment 16)

own = 0.6 * np.random.default_rng(4).standard_normal((400, 5, 8))
sets = [T.everything(made(x[SHAPES], 0.02, rng), FAMILIES, NAMES, SHAPES) if k < 20 else made(x[SHAPES], 0.02, rng) for k, x in enumerate(own)]
a, b = np.mean([T.share(E) for E in sets[20:]]), np.mean([T.share(E, may=T.apart(SHAPES)) for E in sets[20:]])
say("pure chance but for twins, which are the same: the share is lifted, from other shapes it stays at one half", abs(a - 0.58) < 0.02 and abs(b - 0.5) < 0.03, f"{a:.3f} and {b:.3f} over 380 sets")
# expected: a twin game's seven helpers add up with variances 1 (its twin), 4 + 4 (two pairs of twins) and 1 + 1, so it is right in 1/2 + asin(1 / sqrt(11)) / pi = 60% of its pairs; the two games without
# a twin in 50%; over eight games 57%, and a little more because only clear pairs count
say("the same: middle of the bands from other shapes, and their chance level", abs(np.mean([np.mean(m["other_shapes"]["band"]) for m in sets[:20]]) - 0.5) < 0.06 and abs(np.mean([m["other_shapes"]["chance"] for m in sets[:20]]) - 0.5) < 0.02,
    f"{np.mean([np.mean(m['other_shapes']['band']) for m in sets[:20]]):.3f}, {np.mean([m['other_shapes']['chance'] for m in sets[:20]]):.3f}")
z = np.array([1, 1, 1, 1, 0.1, 0.1, 1, 1])[:, None] * order
z[:2] = -8 * order                                                          # two duels that are alike and opposed to all the others, and far steeper
m = T.everything(made(z, 0.0, rng), FAMILIES, NAMES, SHAPES)
alone = [mean([one_game(made(z, 0.0, rng), g, [h for h in range(8) if (h != g if every else SHAPES[h] != SHAPES[g])]) for g in range(8)]) for every in (True, False)]
say("twins that only agree with each other: they are right from all others and wrong from other shapes", m["games"][0]["share"] == 1 and m["other_shapes"]["games"][0] == 0 and abs(m["share"] - alone[0]) < 1e-12 and abs(m["other_shapes"]["share"] - alone[1]) < 1e-12, f"{m['share']:.2f}, {m['other_shapes']['share']:.2f}")
told = []
for _ in range(20):                                                         # something common, something of every shape: both shares lie around the line
    E = made(0.4 * rng.standard_normal(8) + (0.45 * rng.standard_normal((5, 8)))[SHAPES], 0.02, rng)
    told.append((T.everything(E, FAMILIES, NAMES, SHAPES)["other_side"], (slow_share(E) >= 0.75) != (slow_shapes(E)[0] >= 0.75)))
say("`other side` is said exactly when loops find the two shares on different sides", all(a == b for a, b in told) and 0 < sum(a for a, _ in told) < 20, f"in {sum(a for a, _ in told)} of 20 sets")
say("without twins the number is the share itself", T.from_other_shapes(E, T.redrawn(FAMILIES), range(8))["share"] == T.share(E) and T.from_other_shapes(E, T.redrawn(FAMILIES), range(8))["band"] == T.band(T.shares_redrawn(E, T.redrawn(FAMILIES))))

# ---------------------------------------------------------------- the seeds

say("nothing but noise between seeds: ceiling near one half", abs(np.mean([T.everything(np.exp(-5 + 0.5 * rng.standard_normal((8, 8, 2))), FAMILIES, NAMES, SHAPES)["ceiling"] for _ in range(30)]) - 0.5) < 0.05)

print(f"{len(bad)} failed")
if bad:
    sys.exit("; ".join(bad))
import t56_games
(t56_games.HOME / "analysis-tested.json").write_text(json.dumps(T.fingerprint()))
