"""Tests of th51_f3.py, the stake in front of a lab game. Trial seeds only (1,019,500 to 1,019,599).    python experiments/th51_f3_tests.py [names of tests]"""
import sys

import numpy as np

import th51_f3 as F
import th51_games as D
import th_games as G
from th50_games import rank

NAMES = ["signal:seed=1019506", "duel:seed=1019507", "leduc:rounds=1:ranks=3:cap=2:suits=2:table=1019590", "leduc:rounds=1:ranks=4:cap=1:suits=1+skew:1:1019591", "kuhn"]


def games():
    for k, name in enumerate(NAMES):
        yield name, G.Game.lab(name), np.random.default_rng([1_019_592, k]), F.stakes(1_019_592 + k)


def ones():
    """All stakes 1: the value of the base game, and the same error for any strategies of the base game played at every card"""
    for name, g, rng, (p, _) in games():
        full = F.staked(g, p, np.ones(len(p)))
        a, b = G.solve(g), G.solve(full)
        sigma = [side.share(np.r_[1.0, rng.dirichlet(np.ones(side.n - 1))]) for side in g.side]
        gap = abs(g.nash_conv(g.plans(sigma)) - full.nash_conv(full.plans(F.spread(g, full, sigma))))
        assert abs(a.value - b.value) < 1e-12 * g.range and gap < 1e-12 * g.range and full.range == g.range, (name, a.value, b.value, gap)
        print(f"  {name}: value {a.value:+.6f}, staked {b.value:+.6f}; error of strategies by lot the same to {gap:.0e}")


def full_passes():
    """Full passes can't tell `raw` from `dealt`: errors and average strategies of four rules, stakes of 1 and uneven ones. Ties are broken by a little noise"""
    for name, _, _, (p, s) in games():
        worst, least, g = 0.0, np.inf, G.Game.lab(name + "+noise:0.05:1019593")
        for worth in (np.ones(len(p)), s):
            full = F.staked(g, p, worth)
            q = np.where(full.mover == 1, D.raw(full), full.prob)
            new = D.dealt(full, q)
            for rule in ("cfr", "plus", "dcfr", "pdcfr+"):
                a, b = G.run(full, G.RULES[rule], 40), G.run(new, G.RULES[rule], 40)
                least = min(least, a.errors()[0] / full.range)
                worst = max(worst, abs(a.errors()[0] - b.errors()[0]) / full.range, *(abs(u - v).max() for u, v in zip(a.average(), b.average())))
        assert worst < 1e-10, (name, worst)
        print(f"  {name}: largest weight {(full.prob[:8] / q[:8]).max():.1f}, 4 rules, 40 passes, two sets of stakes: errors (over the range) and average strategies differ by at most {worst:.0e}; smallest error {least:.0e}")


def seen():
    """Player 2 can't tell the stake: each of its sets holds the same nodes of the base game below every card. Each set of player 1 lies below one card alone"""
    for name, g, _, (p, s) in games():
        full, n = F.staked(g, p, s), len(g.nodes)
        kind, info = full.nodes["kind"], full.nodes["info"]
        card, place = (np.arange(1, len(full.nodes)) - 1) // n, (np.arange(1, len(full.nodes)) - 1) % n
        for k, owner in enumerate(full.owner):
            h = np.flatnonzero((kind[1:] >= 2) & (info[1:] == k))
            below = [set(place[h[card[h] == c]]) for c in range(len(p))]
            old = {frozenset(np.flatnonzero((g.nodes["kind"] == 2 + owner) & (g.nodes["info"] == g.nodes["info"][place[h[0]]])))}
            assert (all({frozenset(b)} == old for b in below) if owner else sum(map(bool, below)) == 1 and {frozenset(max(below, key=len))} == old), (name, k)
        assert full.side[0].m == len(p) * g.side[0].m and full.side[1].m == g.side[1].m
        print(f"  {name}: player 1 has {full.side[0].m} sets ({g.side[0].m} a card), player 2 {full.side[1].m}, as in the base game")


def ignored():
    """The base game's solution, played alike at every card, solves the staked game, whose value and rotations are the base game's: nobody has to look at the stake"""
    for name, g, rng, (p, s) in games():
        full, a = F.staked(g, p, s), G.solve(g, inner=True)
        b, copied = G.solve(full, inner=True), F.spread(g, full, a.sigma)
        used = F.spread(g, full, a.used)
        error = full.nash_conv(full.plans(copied)) / full.range
        sigma = [side.share(np.r_[1.0, rng.dirichlet(np.ones(side.n - 1))]) for side in g.side]
        same = abs(g.nash_conv(g.plans(sigma)) - full.nash_conv(full.plans(F.spread(g, full, sigma)))) / full.range
        reached = [np.r_[True, np.repeat(np.bincount(side.info[1:], u[1:], side.m) > 0, side.count)] for side, u in zip(full.side, used)]
        assert error < 1e-13 and same < 1e-13 and abs(a.value - b.value) < 1e-12 * full.range and rank(g, a.used) == rank(full, used) == rank(full, b.used), (name, error, same, rank(g, a.used), rank(full, b.used))
        print(f"  {name}: error of the copied solution {error:.0e} of the range, value {a.value:+.6f} and {b.value:+.6f}, rotations {rank(g, a.used)}, {rank(full, used)}, {rank(full, b.used)}; "
              f"used actions as copied: {all((u == v)[r].all() for u, v, r in zip(b.used, used, reached))}")


def file():
    """The lab's program reads the staked tree as this code does: 30 full passes of plain CFR, regrets added in its order, as exact ties in Leduc hang on the last digit"""
    for name, g, _, (p, s) in games():
        full = F.staked(g, p, s)
        path = F.HOME / "f3-test.tree"
        full.save(path)
        a = G.lab_run([f"file:{path}"], "cfr", 30, [30])[f"file:{path}"][-1][1]
        b = G.run(full, G.RULES["cfr"], 30, exact=True).errors()[0]
        path.unlink()
        assert abs(a - b) < 1e-9 * b, (name, a, b)
        print(f"  {name}: error after 30 passes {a:.10f}, here {b:.10f}")


if __name__ == "__main__":
    for test in [globals()[n] for n in sys.argv[1:]] or [ones, full_passes, seen, ignored, file]:
        print(f"{test.__name__}: {' '.join(test.__doc__.split())}")
        test()
