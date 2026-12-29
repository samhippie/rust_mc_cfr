"""Tests of topic 6's code on answers known beforehand:   python experiments/th06_tests.py      (through th_slot.py, about 20 core-seconds)

By hand: four matrix games with none, one and two rotations, one of them without a rotation although both players must mix. Kuhn poker (value -1/18). From
critique 4 (section 3.4): the lead of PCFR+ over DCFR on duels with 16 types a side, as they are and with nothing to sort. No tree of the pool is run."""
import sys
sys.dont_write_bytecode = True
import io
import numpy as np
import pandas as pd
import th_games as G
import th06_sort as S
import th06_lead as L
import th06_theory as T

NONE = [[0, 0, 2], [0, 0, -1], [1, -2, 0]]                       # row 1 at least 1/3, column 2 at least 1/3, the third moves unused
ONE = [[2, -1], [-1, 1]]                                         # both players (2/5, 3/5), value 1/5
TWO = [[0, -1, 2], [1, 0, -1], [-1, 1, 0]]                       # everything mixes
MUST = [[0, 0, 3, -1], [0, 0, -1, 3], [-3, 1, 0, 0], [1, -3, 0, 0]]    # value 0, all shares of the first two moves between 1/4 and 3/4: must mix, no rotation


def near(a, b, off=1e-12):
    assert np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= off), (a, b)


def last(game, rule, passes):
    """The last strategy's error after so many passes, as a share of the range"""
    return G.run(game, rule, passes).errors()[1] / game.range


def by_hand():
    for A, value, rotations, must in ((NONE, 0, 0, 0), (ONE, 0.2, 1, 1), (TWO, None, 2, 1), (MUST, 0, 0, 1)):
        game = G.Game.matrix(A)
        s = G.solve(game, inner=True)
        assert G._shares(game, s.used)[0] - s.free[0] == rotations, A
        assert S.must_mix(game, s) == must, A
        if value is not None:
            near(s.value, value)
        plus, dcfr, ahead = (last(game, G.RULES[r], n) for r, n in (("plus", 1000), ("dcfr", 1000), ("pcfr+", 1000)))
        assert (max(plus, dcfr) <= S.SOLVED) == (rotations == 0) and ahead <= S.SOLVED, (A, plus, dcfr, ahead)
        assert rotations == 0 or min(plus, dcfr) > 1e-6
    one = G.solve(G.Game.matrix(ONE), inner=True)
    near(one.sigma[0][1:], [0.4, 0.6]), near(one.sigma[1][1:], [0.4, 0.6])


def kuhn():
    game = G.Game.lab("kuhn")
    s = G.solve(game, inner=True)
    near(s.value, -1 / 18)
    assert s.free == [1, 0] and G._shares(game, s.used)[0] - s.free[0] == 2 and S.must_mix(game, s) == 1


def reader():
    runs = pd.DataFrame({"pass": [1, 10, 100, 1000], "average": [1, 1e-2, 1e-4, 1e-6], "last": [1, 1e-11, 1e-9, 1e-12]})
    assert S.first_solved(runs) == 1000 and S.first_solved(runs[:3]) == np.inf and S.first_solved(runs.assign(last=0.0)) == 1
    assert S.first_below(runs, 1e-3) == 10 and S.first_below(runs, 1e-13) == np.inf
    near(S.band(0, 114), (0, 1 - 0.01 ** (1 / 114)), 1e-9), near(S.band(114, 114), (0.01 ** (1 / 114), 1), 1e-9)
    assert S.verdict([(109, 121, 0.9, True), (4, 96, 0.05, False)]) == "YES" and S.verdict([(108, 121, 0.9, True)]) == "UNDECIDED"
    assert S.verdict([(90, 121, 0.9, True)]) == "NO" and S.verdict([(20, 96, 0.05, False), (121, 121, 0.9, True)]) == "NO"


def orders():
    """Versions of trees that aren't the pool's: strategies, value, losses and strengths are what was ordered"""
    for name in ("kuhn", "leduc:ranks=3:cap=1", "duel:seed=900101:stages=1:actions=3:types=4"):
        game = G.Game.lab(name)
        s = G.solve(game, inner=True)
        rotations, (sigma, loss) = G._shares(game, s.used)[0] - s.free[0], L.as_it_is(game, s)
        here = L.Order(game, sigma, s.used)
        near(here.planted(game.end_value, loss) / game.range, game.end_value / game.range, 1e-11)       # an order for what is there changes nothing
        near(here.strengths(game.end_value)[:rotations], G.couplings(game, s.x, [game.reach(p, s.x) for p in (0, 1)]), 1e-9 * game.range)
        for version, (u, strategies, miss) in L.versions(game, s, rotations).items():
            made = L.paid(game, u)
            x = game.plans(strategies)
            assert made.nash_conv(x) <= 1e-12 * game.range, (name, version)
            for p in (0, 1):                                     # the losses of unused moves where the player goes
                go = ~s.used[p] & (s.x[p][game.side[p].above] > 0) & (L.per_visit(game, x, p) > 0)
                near((made.losses(p, x) * L.per_visit(made, x, p))[go], loss[p][go], 1e-10 * game.range)
            h = L.Order(made, strategies, s.used).strengths(u)
            if version in ("P", "PH") and miss < 1e-3:
                assert h[len(h[h > 1e-9 * h[0]]) - 1] >= 0.99 * h[0] / 4, (name, version)
            less = L.without(made, [~v for v in s.used])
            y = [v[k] for v, k in zip(x, less.old)]
            assert less.nash_conv(y) <= 1e-12 * game.range and abs(less.value(y) - made.value(x)) <= 1e-12 * game.range, (name, version)
            for p in (0, 1):                                     # what is left: used moves, and all of them where play can get to
                come = s.used[p] & (L.per_visit(game, x, p) > 0) & (x[p][game.side[p].above] > 0)
                assert s.used[p][less.old[p]].all() and np.isin(np.flatnonzero(come), less.old[p]).all(), (name, version)


def critic():
    """Lead of PCFR+ over DCFR at pass 1,000, medians over four duels: critique 4 has -0.1 -> +8.0, -0.5 -> +7.9 and -0.5 -> 0.0.
    With its floor of 1e-15 payoffs for errors. With ours (1e-16 of the range) the first lead ends at +9.3: that far down the floor is all that differs"""
    for edge, before, after in ((0.0025, -0.1, 8.0), (0.025, -0.5, 7.9), (0.25, -0.5, 0.0)):
        leads = []
        for seed in (900101, 900102, 900105, 900106):
            game = G.Game.lab(f"duel:seed={seed}:stages=1:actions=3:types=16:edge={edge}")
            s = G.solve(game, inner=True)
            files = [g.save(L.OUT / f"test-{k}.tree") for k, g in enumerate((game, L.without(game, [~u for u in s.used])))]
            got = pd.read_csv(io.StringIO(G.lab("run", "--games", ",".join(f"file:{f.as_posix()}" for f in files), "--algos", "pcfr+,dcfr", "--est", "full", "--steps", 1000,
                                                "--points", 25, "--jobs", 1)), comment="#")
            got = got[got.steps >= 800].assign(e=lambda d: np.log10(np.maximum(np.minimum(d.nash_conv, d.nash_conv_last), 1e-15)))
            level = got.groupby(["game", "rule"]).e.mean().unstack()
            ahead = next(c for c in level if c.startswith("pcfr+"))
            other = next(c for c in level if c != ahead)
            leads.append([(level[other] - level[ahead])[f"file:{f.as_posix()}"] for f in files])
        found = np.median(leads, axis=0)
        print(f"  edge {edge}: {found[0]:+.1f} -> {found[1]:+.1f}, critique 4 has {before:+.1f} -> {after:+.1f}")
        assert abs(found[0] - before) <= 0.3 and abs(found[1] - after) <= 0.6, (edge, found)


def shut():
    """A changed tree of the test half is refused before anything runs"""
    if S.P.OPEN.exists():
        return
    for call in (lambda: L.main("test", 1), lambda: S.P.check_open(["duel-033"])):
        try:
            call()
        except SystemExit as e:
            assert "Refused" in str(e)
        else:
            raise AssertionError("the closed half was not refused")


if __name__ == "__main__":
    t = pd.read_csv(S.RESULTS / "th06-forecasts.csv")
    assert (t.half == "test").any()
    for test in (by_hand, kuhn, reader, orders, critic, shut):
        test()
        print("passed:", test.__name__, flush=True)
