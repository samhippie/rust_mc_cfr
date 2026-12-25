"""Topic 63: the verdicts of P1 and P2, by the plan's lines and amendments 3, 5 and 7. `test` tries them on made-up numbers; it was run before there was any result

    python experiments/t63_verdict.py test
"""

import sys

import t63_lib as T

P1_LINE, P2_CAUSE, P2_NEVER = 4, 3, 1.5


def p1(eight, controls):
    """eight, controls: game -> ratio at 10^8 nodes. Returns (verdict, how many of the 8 are over 4, how many controls, those between 3 and 5)"""
    if len(eight) != 8 or not controls:
        raise ValueError("P1 needs all eight games and the controls")
    if any(not v > 0 for v in [*eight.values(), *controls.values()]):
        raise ValueError("a ratio is missing")
    n, c = (sum(v > P1_LINE for v in x.values()) for x in (eight, controls))
    verdict = "step 2" if n >= 5 else "cured" if n <= 2 else "step 2 with those"
    if c >= 3:                                                              # amendment 5
        verdict = "stop: today's rule fails differently"
    return verdict, n, c, sorted(g for x in (eight, controls) for g, v in x.items() if 3 <= v <= 5)


def p2(pairs):
    """pairs: game -> (ratio as stored, ratio without the loss), for the games with an added loss that still fail. In all = geometric mean of the falls"""
    if not pairs:
        return "nothing to judge", None
    fall = T.geo(a / b for a, b in pairs.values())
    if len(pairs) == 1:
        return "one game, no verdict", fall                                 # amendment 7
    return ("the loss is one cause" if fall >= P2_CAUSE else "the loss was never the cause" if fall < P2_NEVER else "by game"), fall


def made_up(ratio, wobble=0.0, seeds=T.SEEDS):
    """Rows as the program writes them, for one game: every move's error 0.001, one path's `ratio` times that at 10^8 nodes and far away from it before"""
    one, every = [], []
    for s in seeds:
        z = (1 + wobble) ** (1 if s % 2 else -1)
        for b, f in ((10**6, 0.5), (10**7, 100), (10**8, 1)):
            one.append(dict(seed=str(s), touches=str(b + s), nash_conv=repr(0.001 * ratio * f * z)))
            every.append(dict(seed=str(s), touches=str(b + 7 * s), nash_conv=repr(0.001 / z)))
    return one, every


def through(ratios):
    """The whole way from rows to a ratio"""
    out = {}
    for g, r in ratios.items():
        one, every = made_up(r, 0.2)
        out[g] = T.ratio(T.errors(one, 10**8), T.errors(every, 10**8))
    return out


def test():
    names, near = [f"g{i}" for i in range(8)], [f"c{i}" for i in range(8)]
    eight = lambda k, hi=4.01, lo=3.99: through({g: hi if i < k else lo for i, g in enumerate(names)})  # noqa: E731
    controls = lambda k: through({g: 4.01 if i < k else 3.99 for i, g in enumerate(near)})              # noqa: E731
    n = 0

    def same(got, want):
        nonlocal n
        n += 1
        assert got == want, (n, got, want)

    for k, want in ((0, "cured"), (2, "cured"), (3, "step 2 with those"), (4, "step 2 with those"), (5, "step 2"), (8, "step 2")):
        same(p1(eight(k), controls(0))[:3], (want, k, 0))
        same(p1(eight(k), controls(2))[:3], (want, k, 2))
        same(p1(eight(k), controls(3))[0], "stop: today's rule fails differently")
    same(p1(eight(5, 4.0 + 1e-9), controls(0))[1], 5)
    same(p1({g: 4.0 for g in names}, {"c": 1.0})[1], 0)                     # exactly 4 is not over 4
    same(p1(eight(4, 50, 2.9), {"c": 1.0})[3], [])
    same(p1({**{g: 9.0 for g in names[:7]}, "g7": 3.0}, {"c": 5.0, "d": 5.01, "e": 2.99})[3], ["c", "g7"])
    fall = lambda *x: {f"g{i}": (2.0 * r, 2.0) for i, r in enumerate(x)}  # noqa: E731
    same(p2(fall(3.01, 3.01))[0], "the loss is one cause")
    same(p2(fall(2.99, 2.99))[0], "by game")
    same(p2(fall(1.51, 1.51, 1.51))[0], "by game")
    same(p2(fall(1.49, 1.49, 1.49))[0], "the loss was never the cause")
    same(p2(fall(9.1, 1.0))[0], "the loss is one cause")                   # in all, not each
    same(p2(fall(8.9, 1.0))[0], "by game")
    same(p2(fall(100, 0.01))[0], "the loss was never the cause")
    same(p2(fall(50))[0], "one game, no verdict")
    same(p2({})[0], "nothing to judge")
    for r in (0.5, 3.99, 4.01, 60.0):                                      # from rows to ratios, and the band around it
        one, every = (T.errors(x, 10**8) for x in made_up(r, 0.2))
        assert abs(T.ratio(one, every) / r - 1) < 1e-12
        low, high = T.band(one, every)
        assert low < r < high < 2 * r
        assert T.band(*(T.errors(x, 10**8) for x in made_up(r)))[0] > r * (1 - 1e-9)
        n += 3
    broken = [lambda: T.errors(made_up(2, seeds=(1, 2, 3))[0], 10**8), lambda: T.errors(made_up(2)[0] + made_up(2)[0], 10**8), lambda: T.errors(made_up(2)[0], 10**9),
              lambda: T.errors(made_up(2)[0], 5 * 10**6), lambda: p1({g: 5.0 for g in names[:7]}, {"c": 1.0}), lambda: p1({**{g: 5.0 for g in names[:7]}, "g7": float("nan")}, {"c": 1.0}),
              lambda: T.ratio({1: 0.0}, {1: 1.0}), lambda: p1({g: 5.0 for g in names}, {})]
    for f in broken:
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
    test()
