"""Topic 63, last step: the verdicts of A1, A2 and B1 by the lines of amendments 10 to 12. `test` was run before there was any result

    python experiments/t63_verdict2.py test

An error under 10^-12 of the payoff range (E4's level for "exact") counts as 10^-12: with /delay an average may well be exact, and a fall has to be a number.
"""

import math
import random
import sys

import t63_lib as T
from t63_verdict import made_up

FLOOR = 1e-12
A1_GAMES = ["duel:seed=39", "duel:seed=73", "duel:seed=976+reveal:0.1"]


def level(errors, span):
    """Errors by seed over the range, floored"""
    if len(errors) != 4 or any(not (math.isfinite(e) and e > -1e-15 * span) for e in errors.values()):
        raise ValueError(f"four errors wanted: {errors}")
    return {s: max(e / span, FLOOR) for s, e in errors.items()}


def a1(before, after):
    """game -> errors by seed over the range (from `level`), without and with the delay, one path. The fall in all is the geometric mean over the three games"""
    if set(before) != set(A1_GAMES) or set(after) != set(A1_GAMES):
        raise ValueError("A1 is about three games")
    fall = T.geo(T.geo(before[g].values()) / T.geo(after[g].values()) for g in A1_GAMES)
    return ("holds" if fall >= 10 else "against" if fall < 3 else "between"), fall


def a2(settled, unsettled):
    """The two ratios of the three-stage games at 10^8 nodes. Holds if both rows do; against if either row is"""
    if not (settled > 0 and unsettled > 0):
        raise ValueError("a ratio is missing")
    rows = ("holds" if settled >= 6 else "against" if settled <= 3 else "between"), ("holds" if unsettled <= 3 else "against" if unsettled >= 6 else "between")
    return ("holds" if rows == ("holds", "holds") else "against" if "against" in rows else "between"), rows


def b1(loss2, loss1, plain2, plain1):
    """Errors by seed of one path: with the loss at alpha 2 and 1, plain dice at alpha 2 and 1. How much more the error falls where the loss is"""
    x = (T.geo(loss2.values()) / T.geo(loss1.values())) / (T.geo(plain2.values()) / T.geo(plain1.values()))
    return ("holds" if x >= 3 else "against" if x <= 1.5 else "between"), x


def redrawn(f, *groups, n=4000, low=.05, high=.95):
    """f of the groups (each errors by seed, or game -> errors by seed) with the seeds of every single one redrawn"""
    rng = random.Random(63)

    def again(g):
        if isinstance(next(iter(g.values())), dict):
            return {k: again(v) for k, v in g.items()}
        return dict(enumerate(rng.choices(list(g.values()), k=len(g))))

    x = sorted(f(*map(again, groups)) for _ in range(n))
    return x[round(low * (n - 1))], x[round(high * (n - 1))]


def test():
    n = 0

    def same(got, want):
        nonlocal n
        n += 1
        assert got == want, (n, got, want)

    e = lambda size, wobble=.2, span=1: level(T.errors([dict(r, nash_conv=repr(float(r["nash_conv"]) * span)) for r in made_up(size, wobble)[0]], 10**8), span)  # noqa: E731   0.001 x size, through rows
    three = lambda a, b, c: {g: e(x) for g, x in zip(A1_GAMES, (a, b, c))}  # noqa: E731
    one = three(1, 1, 1)
    for falls, want in (((10.01,) * 3, "holds"), ((9.99,) * 3, "between"), ((3.01,) * 3, "between"), ((2.99,) * 3, "against"), ((1000, 1.01, 1), "holds"), ((100, 9.9, 1), "between"), ((.1, .1, .1), "against")):
        verdict, fall = a1(one, three(*(1 / x for x in falls)))
        same(verdict, want)
        assert abs(fall / T.geo(falls) - 1) < 1e-9
        n += 1
    same(a1(one, {g: level({s: 0.0 for s in range(4)}, 2.0) for g in A1_GAMES})[0], "holds")                       # exact zeros are floored, not lost
    same(round(math.log10(a1(one, {g: level({s: -1e-20 for s in range(4)}, 2.0) for g in A1_GAMES})[1]), 6), 9.0)
    same(level({1: 4.0, 2: 0.0, 3: 2e-13, 4: 2e-11}, 2.0), {1: 2.0, 2: 1e-12, 3: 1e-12, 4: 1e-11})
    for s, u, want in ((6.01, 2.99, ("holds", ("holds", "holds"))), (5.99, 2.99, ("between", ("between", "holds"))), (3.01, 1, ("between", ("between", "holds"))), (2.99, 1, ("against", ("against", "holds"))),
                       (20, 3.01, ("between", ("holds", "between"))), (20, 5.99, ("between", ("holds", "between"))), (20, 6.01, ("against", ("holds", "against"))), (2, 7, ("against", ("against", "against"))),
                       (6, 3, ("holds", ("holds", "holds"))), (3, 3, ("against", ("against", "holds"))), (6, 6, ("against", ("holds", "against")))):
        same(a2(s, u), want)
    for loss, plain, want in ((3.01, 1, "holds"), (2.99, 1, "between"), (1.51, 1, "between"), (1.49, 1, "against"), (6.02, 2, "holds"), (5.98, 2, "between"), (1.51, .5, "holds"), (2, 2, "against"), (10, 10, "against")):
        verdict, x = b1(e(1), e(1 / loss), e(1), e(1 / plain))
        same(verdict, want)
        assert abs(x / (loss / plain) - 1) < 1e-9
        n += 1
    low, high = redrawn(lambda *g: a1(*g)[1], one, three(.1, .1, .1))
    assert 7 < low < 10 < high < 14
    low, high = redrawn(lambda *g: b1(*g)[1], e(1), e(.25), e(1), e(1))
    assert 2.5 < low < 4 < high < 6.4
    n += 2
    for f in (lambda: a1({g: one[g] for g in A1_GAMES[:2]}, one), lambda: a2(float("nan"), 1), lambda: level({1: 1.0, 2: 1.0, 3: 1.0}, 1), lambda: level({1: 1.0, 2: 1.0, 3: 1.0, 4: float("nan")}, 1), lambda: level({1: 1.0, 2: 1.0, 3: 1.0, 4: -.1}, 1)):
        try:
            f()
        except ValueError:
            n += 1
        else:
            raise AssertionError("a gap went through")
    print(f"{n} tests passed")


if __name__ == "__main__":
    if sys.argv[1:] != ["test"]:
        sys.exit(__doc__)
    T.settle()
    test()
