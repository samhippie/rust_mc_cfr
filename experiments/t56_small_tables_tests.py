"""Topic 56, step 2: the analysis (t56_small_tables.py) on made-up numbers. Writes HOME/small-analysis-tested.json if everything holds

    python experiments/t56_small_tables_tests.py

What the analysis gets from arrays is worked out here once more by plain loops; then cases on both sides of every line of the plan's table and of amendment 26.
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

import t56_games as S
import t56_small_tables as Z

S.G.idle()
S.pin(int(os.environ.get("T56_CORES", "22").split(",")[0]))

T = Z.T
FAMILIES = ["duel"] * 4 + ["signal"] * 4
UNIFORM = [0, 5, 5, 0, 5, 0, 0, 5]                                          # the plan's table: % of uniform play in the copy
bad = []


def say(what, ok, found=""):
    print(f"{'ok  ' if ok else 'FAIL'} {what}{f': {found}' if found != '' else ''}", flush=True)
    if not ok:
        bad.append(what)


def sign(x):
    return int(x > 0) - int(x < 0)


def value(E, g, a, b):
    return sum(math.log(E[g][a][s] / E[g][b][s]) for s in (0, 1)) / 2


def slow_game(small, large, g, bag, same):
    """bag: the small games the prediction rests on, one as often as it was drawn"""
    n = right = 0
    for a in range(8):
        for b in range(a + 1, 8):
            r = [large[g][a][s] / large[g][b][s] for s in (0, 1)]
            size = math.sqrt(r[0] * r[1])
            if (r[0] - 1) * (r[1] - 1) > 0 and not 0.8 < size < 1.25 and (not same or UNIFORM[a] == UNIFORM[b]):
                n += 1
                right += {1: 1, 0: 0.5, -1: 0}[sign(sum(value(small, h, a, b) for h in bag)) * sign(size - 1)]
    return right / n if n else None


def mean(x):
    x = [y for y in x if y is not None]
    return sum(x) / len(x) if x else math.nan


def bags(row):
    return [g for g, n in enumerate(row) for _ in range(n)]


def slow(small, large, same=False, ts=(1,) * 8, tl=(1,) * 8):
    return mean([slow_game(small, large, g, bags(ts), same) for g in bags(tl)])


def slow_forward(small, large, same):
    classes, below = [dict(recipe_pairs=0, pairs=0, fit=0) for _ in range(4)], 0
    for a in range(8):
        for b in range(a + 1, 8):
            if same and UNIFORM[a] != UNIFORM[b]:
                continue
            x = sum(value(small, g, a, b) for g in range(8)) / 8
            win = math.exp(abs(x))
            if win < 1.25:
                below += 1
                continue
            c = classes[0 if win < 1.5 else 1 if win < 2 else 2 if win < 3 else 3]
            c["recipe_pairs"] += 1
            for g in range(8):
                c["pairs"] += 1
                c["fit"] += sign(x) == sign(value(large, g, a, b))
    return classes, below


def made(effect, noise, rng):
    return np.exp(np.asarray(effect)[:, :, None] - 5 + noise * rng.standard_normal((8, 8, 2)))


def whole(many, few, large):
    return Z.everything({"decides": dict(many=many, few=few, early=few)}, {"decides": large}, FAMILIES)


rng = np.random.default_rng(2)
say("12 of the 28 pairs have the same share of uniform play", Z.SAME.sum() == 12 and all(Z.SAME[p] == (UNIFORM[a] == UNIFORM[b]) for p, (a, b) in enumerate(T.PAIRS)))

# ---------------------------------------------------------------- by loops

for k, noise in enumerate((0.05, 0.3, 0.7)):
    common = 0.3 * rng.standard_normal(8)
    large, many, few = (made(common + 0.4 * rng.standard_normal((8, 8)), noise, rng) for _ in range(3))
    m, ts, tl = whole(many, few, large)["decides"], T.redrawn(FAMILIES, 30, 5), T.redrawn(FAMILIES, 30, 6)
    pairs = []
    for name, E in (("many", many), ("few", few)):
        for same, key in ((False, "share"), (True, "same_share")):
            pairs.append((m[name][key], slow(E, large, same)))
            pairs += list(zip(Z.redraws(E, large, (ts, tl), Z.SAME if same else None), (slow(E, large, same, a, b) for a, b in zip(ts, tl))))
        own = mean([slow_game(E, large, g, range(4) if g < 4 else range(4, 8), False) for g in range(8)])
        other = mean([slow_game(E, large, g, range(4, 8) if g < 4 else range(4), False) for g in range(8)])
        pairs += [(m[name]["own_family"], own), (m[name]["other_family"], other)]
        for j, x in enumerate(m["switches"][name]):
            high = [r[j] == max(q[j] for q in T.RECIPES) for r in T.RECIPES]
            e, f = ([mean([math.log(y) for r in range(8) if high[r] for y in Q[g][r]]) - mean([math.log(y) for r in range(8) if not high[r] for y in Q[g][r]]) for g in range(8)] for Q in (E, large))
            pairs += [(x["small"]["effect"], math.exp(sum(e) / 8)), (x["large"]["effect"], math.exp(sum(f) / 8)), (x["right"], sum(sign(sum(e)) == sign(y) for y in f))]
    for name, E in (("many", many), ("few", few)):
        for key, same in (("all", False), ("same", True)):
            seen = m[name]["forward"][key]
            classes, below = slow_forward(E, large, same)
            pairs += [(x[k], y[k]) for x, y in zip(seen["classes"], classes) for k in ("recipe_pairs", "pairs", "fit")] + [(seen["below_all"], below)]
    pairs += [(m["difference"][a]["value"], slow(few, large, b) - slow(many, large, b)) for a, b in (("all", False), ("same", True))]
    pairs = [(a, b) for a, b in pairs if not (a != a and b != b)]
    say(f"made-up set {k + 1}, noise {noise}: {len(pairs)} numbers against loops", max(abs(a - b) for a, b in pairs) < 1e-12, f"largest difference {max(abs(a - b) for a, b in pairs):.0e}")

draws = [T.redrawn(FAMILIES, seed=T.SEED + s) for s in (5, 6)]
say("small and large games are redrawn independently", abs(np.corrcoef(draws[0][:, 0], draws[1][:, 0])[0, 1]) < 0.03 and not (draws[0] == draws[1]).all())

# ---------------------------------------------------------------- the lines, from the numbers alone

cases = [((0.55, 0.70), "few"), ((0.56, 0.70), "between"), ((0.54, 0.69), "between"), ((0.70, 0.85), "few"), ((0.70, 0.84), "before"), ((0.70, 0.10), "before"), ((0.69, 0.69), "between"), ((0.69, 0.80), "between"), ((0.59, 0.59), "stop"),
         ((0.60, 0.59), "between"), ((0.59, 0.60), "between"), ((0.10, 0.59), "stop"), ((0.59, 0.71), "between"), ((0.45, 0.60), "between"), ((0.86, 0.86), "before")]
say(f"first line: {len(cases)} pairs of numbers on both sides of 0.70, 0.60 and 0.15", all(Z.first_line(*x) == y for x, y in cases), [x for x, y in cases if Z.first_line(*x) != y] or "all as in the plan's table")
cases = [((0.15, (0.01, 0.3)), "few"), ((0.7 - 0.55, (0.001, 0.3)), "few"), ((0.149, (0.01, 0.3)), "open"), ((0.15, (0.0, 0.3)), "open"), ((0.30, (-0.01, 0.5)), "open"), ((0.05, (0.01, 0.1)), "same"), ((0.051, (0.01, 0.1)), "open"),
         ((-0.05, (-0.2, 0.1)), "same"), ((-0.051, (-0.2, 0.1)), "open"), ((0.0, (0.0, 0.0)), "same"), ((-0.3, (-0.5, -0.1)), "open"), ((0.75 - 0.70, (-0.1, 0.2)), "same")]
say(f"second line: {len(cases)} differences on both sides of 0.15, of a band above 0, and of -0.05 and 0.05", all(Z.second_line(*x) == y for x, y in cases), [x for x, y in cases if Z.second_line(*x) != y] or "all as in amendment 26")

# ---------------------------------------------------------------- the lines, from errors

order = np.linspace(0, 2.1, 8)


def wrong(n, among=None):
    """The order with n neighbouring swaps, so that exactly n of the 28 pairs are the other way round. among: only swaps of recipes with the same share, or only of recipes with another one"""
    place = list(range(8))                                                  # recipes from best to worst
    while n:
        for i in range(7):
            a, b = place[i], place[i + 1]
            if a < b and n and (among is None or (UNIFORM[a] == UNIFORM[b]) == among):
                place[i], place[i + 1], n = b, a, n - 1
                break
        else:
            raise ValueError("no such order")
    e = np.empty(8)
    e[place] = order
    return np.tile(e, (8, 1))


large = made(np.tile(order, (8, 1)), 0, rng)
for a, b, line in ((13, 8, "few"), (12, 8, "between"), (14, 9, "between"), (8, 8, "before"), (9, 9, "between"), (12, 12, "stop"), (11, 12, "between"), (12, 11, "between"), (8, 3, "few"), (8, 4, "before")):
    m = whole(made(wrong(a), 0, rng), made(wrong(b), 0, rng), large)["decides"]
    say(f"first line from errors, {a} and {b} of 28 pairs the other way round", m["first"] == line and abs(m["many"]["share"] - (28 - a) / 28) < 1e-12 and abs(m["few"]["share"] - (28 - b) / 28) < 1e-12, f"many {m['many']['share']:.3f}, few {m['few']['share']:.3f}: {m['first']}")


def swapped(pairs):
    """The order with these pairs of recipes (a, b) the other way round, by exchanging the two values"""
    e = order.copy()
    for a, b in pairs:
        e[[a, b]] = e[[b, a]]
    return np.tile(e, (8, 1))


seen = {}
for name, many, few in (("equal", [], []), ("one pair of neighbours with the same share", [(1, 2)], []), ("two of them", [(1, 2), (5, 6)], []), ("the other way round", [], [(1, 2), (5, 6)]), ("two others", [(0, 1), (3, 4)], [])):
    M, F = made(swapped(many), 0, rng), made(swapped(few), 0, rng)
    m = whole(M, F, large)["decides"]
    d = m["difference"]["same"]
    by_hand = slow(F, large, True) - slow(M, large, True)
    seen[name] = d["value"], m["second"], m["first"]
    say(f"second line from errors, {name}", abs(d["value"] - by_hand) < 1e-12 and m["second"] == Z.second_line(by_hand, d["band"]) and abs(d["band"][0] - d["band"][1]) < 1e-12, f"{d['value']:+.3f}: {m['second']} (first line {m['first']})")
say("so 2 of 12 pairs, +0.167, are over the line although the first says `before`, one, +0.083, is in between, and pairs of another share leave the number at 0",
    seen["two of them"] == (seen["two of them"][0], "few", "before") and abs(seen["two of them"][0] - 1 / 6) < 1e-12 and seen["one pair of neighbours with the same share"][1] == "open" and seen["the other way round"][1] == "open"
    and seen["equal"][1] == "same" and seen["two others"][0] == 0 and seen["two others"][1] == "same")
x = np.tile(order, (8, 1))
x[[0, 1, 4]] = 6 * swapped([(1, 2), (5, 6)])[:3]                            # only three small games of `many` are wrong there, but strongly: whether they are drawn decides
m = whole(made(x, 0, rng), made(np.tile(order, (8, 1)), 0, rng), large)["decides"]
say("the same difference with a band that touches 0 isn't over the line", m["difference"]["same"]["value"] >= 0.15 and m["difference"]["same"]["band"][0] <= 0 and m["second"] == "open", f"{m['difference']['same']['value']:+.3f}, band from {m['difference']['same']['band'][0]:+.3f}: {m['second']}")

# ---------------------------------------------------------------- forward, on both sides of every edge

for win, where in ((1.249, None), (1.25, 0), (1.499, 0), (1.5, 1), (1.999, 1), (2.0, 2), (2.999, 2), (3.0, 3), (9.0, 3)):
    e = np.zeros((8, 8))
    e[:, 1] = math.log(win)                                                 # recipe 2 is worse than each of the seven others by this much, the others are equal
    l = 0.001 * e / math.log(win)                                           # in the large games the same, but far too little to count
    l[6:] *= -1                                                             # and the other way round in two of them
    f = Z.forward(made(e, 0, rng), made(l, 0, rng))
    s = Z.forward(made(e, 0, rng), made(l, 0, rng), Z.SAME)
    n = [c["recipe_pairs"] for c in f["classes"]], [c["recipe_pairs"] for c in s["classes"]]
    ok = n == ([7 * (i == where) for i in range(4)], [3 * (i == where) for i in range(4)]) and f["below_all"] == 28 - 7 * (where is not None) and s["below_all"] == 12 - 3 * (where is not None)
    if where is not None:
        ok &= (f["classes"][where]["pairs"], f["classes"][where]["fit"], s["classes"][where]["pairs"], s["classes"][where]["fit"]) == (56, 42, 24, 18)
    say(f"forward: a win of {win:g} times, class {where}, six of eight large games fit although no pair counts there", ok, n)

# ---------------------------------------------------------------- the rest

flat = np.tile(order, (8, 1))
flat[5] = np.where(np.array(UNIFORM) == 5, 1.0, 0.0)                        # in one large game only the share matters: no counting pair with the same share
m = whole(large, large, made(flat, 0, rng))["decides"]
say("a large game without a counting pair of the same share drops out there and stays in the other number", m["many"]["same_share_games"][5] != m["many"]["same_share_games"][5] and m["many"]["games"][5] == m["many"]["games"][5] and m["many"]["same_share"] == 1)
xs = [whole(made(0.6 * rng.standard_normal((8, 8)), 0.02, rng), made(0.6 * rng.standard_normal((8, 8)), 0.02, rng), made(0.6 * rng.standard_normal((8, 8)), 0.02, rng))["decides"] for _ in range(12)]
y = [Z.mean(Z.by_large(*(made(0.6 * rng.standard_normal((8, 8)), 0.02, rng) for _ in range(2)), pairs)) for pairs in (None, Z.SAME) for _ in range(1500)]
say("pure chance: one half for all pairs and for those with the same share", abs(mean(y[:1500]) - 0.5) < 0.015 and abs(mean(y[1500:]) - 0.5) < 0.015, f"{mean(y[:1500]):.3f} and {mean(y[1500:]):.3f} over 1,500 sets")
say("pure chance: the shuffled level is one half too", abs(mean([x["many"]["chance"] for x in xs]) - 0.5) < 0.02, f"{mean([x['many']['chance'] for x in xs]):.3f}")

print(f"{len(bad)} failed")
if bad:
    sys.exit("; ".join(bad))
(S.HOME / "small-analysis-tested.json").write_text(json.dumps(Z.fingerprint()))
