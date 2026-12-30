"""Tests of topic T51's code, and attempts to break its statements by numbers. About 40 core-seconds in all. Prints one line each and stops at the first that fails.

    python experiments/th51_tests.py [NAME ...]          all of them, or those named

Generator seeds 1,019,500 to 1,019,599, sampling seeds 1,019,600 to 1,019,699.
"""
import io
import sys

import numpy as np
import pandas as pd

import th02_games as W
import th51_games as D
import th_games as G

G.TREES = G.Path("F:/claude-hdd-scratch/theory/T51/trees")
FILE = "F:/claude-hdd-scratch/theory/T51/test.tree"
GAMES = ["kuhn", "leduc:cap=1+skew:1:1019501", "duel:seed=1019502", "liars-dice:sides=3:dice=1-1+skew:1:1019503", "goofspiel:3:order=random+noise:0.1:1019504"]


def lots(game, rng):
    """Draws far from the dealt ones"""
    return D.even_out(game, np.where(game.mover == 1, game.prob * np.exp(rng.normal(size=len(game.prob))), 0.0))


def sample(game, weight, passes, seed):
    """External sampling by hand, plain CFR: (regret sums, sums of the average). weight: what a payoff below each edge is multiplied by on the way"""
    rng, first = np.random.default_rng(seed), np.cumsum(game.nodes["edges"].astype(int)) - game.nodes["edges"]
    kind, count, value, child, step, prob = (a.tolist() for a in (game.nodes["kind"], game.nodes["edges"], game.nodes["value"], game.child, game.step, game.prob))
    R, X = [[0.0] * s.n for s in game.side], [[0.0] * s.n for s in game.side]

    def play(p, at):
        r = [max(v, 0.0) for v in R[p][at:at + n_of[p][at]]]
        return [v / sum(r) for v in r] if sum(r) > 0 else [1 / len(r)] * len(r)

    n_of = [{int(a): int(b) for a, b in zip(s.start, s.count)} for s in game.side]

    def go(h, p, w):
        k, e = kind[h], int(first[h])
        if k == 0:
            return (value[h] if p == 0 else -value[h]) * w
        edges = range(e, e + count[h])
        if k == 1:
            j = min(int(np.searchsorted(np.cumsum(prob[e:e + count[h]]), rng.random())), count[h] - 1)
            return go(child[e + j], p, w * weight[e + j])
        q, at = k - 2, step[e]
        s = play(q, at)
        if q == p:
            v = [go(child[f], p, w) for f in edges]
            mean = sum(a * b for a, b in zip(s, v))
            for j, a in enumerate(v):
                R[p][at + j] += a - mean
            return mean
        for j, a in enumerate(s):
            X[q][at + j] += a
        j = min(int(np.searchsorted(np.cumsum(s), rng.random())), len(s) - 1)
        return go(child[e + j], p, w)
    for _ in range(passes):
        for p in (0, 1):
            go(0, p, 1.0)
    return [np.array(v) for v in R], [np.array(v) for v in X]


def exact():
    """Drawing by q with weights p / q on the old tree = plain sampling on the new one: regrets and average, traversal by traversal"""
    for k, name in enumerate(GAMES):
        g, rng = G.Game.lab(name), np.random.default_rng([1_019_500, k])
        q, luck = lots(g, rng), g.mover == 1
        new, old = D.dealt(g, q), G.Game(g.nodes, g.child, np.where(luck, q, 0.0), g.owner, g.tags, "drawn by q")
        a, b = sample(new, [1.0] * len(q), 300, 1_019_600), sample(old, np.where(luck, g.prob / np.where(luck, q, 1), 1.0).tolist(), 300, 1_019_600)
        gap = max(abs(u - v).max() / abs(v).max() for x, y in zip(a, b) for u, v in zip(x, y))
        assert gap < 1e-11, (name, gap)
        print(f"  {name}: largest weight {(g.prob[luck] / q[luck]).max():.1f}, regrets and averages after 300 sampled passes differ by {gap:.0e}")


def full():
    """Full passes can't tell: errors and average strategies of four rules. Exact ties are broken first: in Leduc the last digit decides them, and then runs differ"""
    worst = 0.0
    for k, name in enumerate(GAMES):
        g = G.Game.lab(name + "+noise:0.05:1019505")
        new = D.dealt(g, lots(g, np.random.default_rng([1_019_510, k])))
        for rule in ("cfr", "plus", "dcfr", "pdcfr+"):
            a, b = G.run(g, G.RULES[rule], 40), G.run(new, G.RULES[rule], 40)
            worst = max(worst, abs(a.errors()[0] - b.errors()[0]) / a.errors()[0], *(abs(u - v).max() for u, v in zip(a.average(), b.average())))
    assert worst < 1e-9, worst
    print(f"  {len(GAMES)} trees, 4 rules, 40 passes: errors and average strategies differ by at most {worst:.0e}")


def bets(p, k=30.0):
    """Matching pennies with a bet on a hidden card: the rare card (chance p) pays row 0 k / p more, the common one k / (1 - p) less. The mean is the plain game"""
    def table(extra):
        return G.Decision(0, "a", {i: G.Decision(1, "b", {j: G.End((1.0 if i == j else -1.0) + extra * (i == 0)) for j in (0, 1)}) for i in (0, 1)})
    return G.Game.from_tree(G.Chance([(p, table(k / p)), (1 - p, table(-k / (1 - p)))]), "bets")


def run(game, est="es", rule="cfr", batch="1", nodes=1_000_000, seeds=32):
    game.save(FILE)
    d = pd.read_csv(io.StringIO(G.lab("run", "--games", f"file:{FILE}", "--algos", rule, "--est", est, "--batch", batch, "--touches", nodes, "--first", nodes, "--points", 1, "--seeds",
                                      f"1019600-{1_019_600 + seeds - 1}", "--jobs", 1)), comment="#")
    d = d[d.touches >= nodes * 0.9]
    return np.log(d.nash_conv.to_numpy())


def hand():
    """By hand: drawing the rare card with q, row 0 less row 1 has the second moment k^2 (1/q + 1/(1 - q)) + 4 m, column 0 less column 1 has 4 m, with
    m = p^2/q + (1-p)^2/(1-q). The error goes as the sum of both roots. As dealt q = p. Best is q = 1/2, but for the small second part"""
    for p in (0.01, 0.1):
        g = bets(p)
        s, luck = G.solve(g, inner=True), g.mover == 1
        q = np.where(luck, 0.5, 0.0)
        slope = D.Slope(g, s.sigma, np.random.default_rng(1_019_520))
        found, _ = D.best(slope, 1e6, keep=0.0)
        old, new = run(g, seeds=100), run(D.dealt(g, q), seeds=100)
        size = lambda q, k=30.0: np.sqrt(k * k * (1 / q + 1 / (1 - q)) + 4 * (p * p / q + (1 - p) ** 2 / (1 - q))) + 2 * np.sqrt(p * p / q + (1 - p) ** 2 / (1 - q))
        gain, by_hand, told = np.exp(old.mean() - new.mean()), size(p) / size(0.5), slope.at(slope.chance, 1e6)[0] / slope.at(np.where(luck, 0.5, slope.chance), 1e6)[0]
        band = np.exp(2 * np.sqrt(old.var(ddof=1) / len(old) + new.var(ddof=1) / len(new)))
        assert abs(found[luck] - 0.5).max() < 0.03 and abs(told / by_hand - 1) < 0.03 and 1 / band < gain / by_hand < band, (found[luck], told, by_hand, gain, band)
        print(f"  p = {p}: best draws found {found[luck].round(3)}, gain by hand {by_hand:.2f}, told {told:.2f}, by the lab's runs {gain:.2f} (times or over {band:.2f})")


def pennies(p, stakes, see):
    """A card of chance p[c] and stake s[c], then matching pennies for that stake. see: does everybody see the card?"""
    def table(c):
        key = c if see else ""
        return G.Decision(0, ("a", key), {i: G.Decision(1, ("b", key), {j: G.End(stakes[c] * (1.0 if i == j else -1.0)) for j in (0, 1)}) for i in (0, 1)})
    return G.Game.from_tree(G.Chance([(float(p[c]), table(c)) for c in range(len(p))]), "pennies")


def laws():
    """The two laws in closed form: nobody sees the card: q ~ p s, gain = root mean square / mean of s. Everybody sees it: q ~ (p s)^(2/3)"""
    rng = np.random.default_rng(1_019_530)
    for see in (False, True):
        for _ in range(4):
            p, s = rng.dirichlet(np.ones(10)), np.exp(1.5 * rng.normal(size=10))
            g = pennies(p, s, see)
            slope = D.Slope(g, G.solve(g, inner=True).sigma, rng, draws=4000)
            b, start = p * s, slope.chance.copy()
            q, seen = D.best(slope, 1e9, rounds=6, keep=0.0)
            want, gain = (b ** (2 / 3), (np.sqrt(p) * s).sum() / (b ** (2 / 3)).sum() ** 1.5) if see else (b, np.sqrt(p @ s ** 2) / b.sum())
            want, r = want / want.sum(), D.bound(slope, start, 1e9)[0]
            assert abs(np.log(q[g.mover == 1] / want)).max() < (0.12 if see else 0.02) and abs(seen[0] / min(seen) / gain - 1) < 0.02 and gain <= np.sqrt(r) * 1.01, (see, q[g.mover == 1] / want, gain, seen, r)
            print(f"  {'seen by both' if see else 'hidden'}: gain by the law {gain:.3f}, found {seen[0] / min(seen):.3f}, never more than {np.sqrt(r):.2f}; after one step {seen[0] / seen[1]:.3f}")


def slopes():
    """The forecast against T2's own code on rewritten trees, and what each card causes against differences"""
    for k, name in enumerate(GAMES):
        g, rng = G.Game.lab(name), np.random.default_rng([1_019_540, k])
        s = G.solve(g, inner=True)
        q, luck = lots(g, rng), g.mover == 1
        for base in (False, True):
            slope = D.Slope(g, s.sigma, rng, lps=100, base=base, draws=2000)
            full = np.where(luck, q, slope.chance)
            new = D.dealt(g, q)
            e, cause, work, _ = slope.at(full, 1e6)
            f = W.tell(new, s.sigma, "esb" if base else "es", int(1e6 / W.visits(new, W.beyond(new, s.sigma))), 200, rng)
            ratio, one = e / (f[0] - f[1] + f[2]), int(np.argmax(np.where(luck, cause, 0)))
            slope.lps = 0                                        # (linear programs jump, so differences are taken without them)
            _, cause, work, rate = slope.at(full, 1e6)
            other, h = np.flatnonzero((g.source == g.source[one]) & (np.arange(len(q)) != one))[0], 0.02 * q[one]
            up, down = full.copy(), full.copy()
            up[[one, other]] += h, -h
            down[[one, other]] += -h, h
            if min(up[other], down[other]) > 0:
                slope_by = (slope.at(up, 1e6)[0] - slope.at(down, 1e6)[0]) / 2 / h
                want = -(cause[one] / q[one] - cause[other] / q[other]) + rate * (work[one] / q[one] - work[other] / q[other])
                assert abs(slope_by - want) < 0.12 * (abs(cause[one] / q[one]) + abs(cause[other] / q[other])), (name, base, slope_by, want)
            assert abs(np.log(ratio)) < 0.2, (name, base, ratio, f, e)
            print(f"  {name}{', perfect baseline' if base else ''}: forecast over T2's {ratio:.3f}, slope {slope_by:.3g}, foretold {want:.3g}")


def broken():
    """Tries to break the bound: the work for the same error, by any dealing, over that by dealing as it comes, is at least 1 / r. And the speed 1 / K^2 is concave"""
    rng, closest, bent = np.random.default_rng(1_019_550), np.inf, -np.inf
    for k in range(24):
        kind = ("nobody", "one", "both")[k % 3]
        g, p, _ = D.built(kind, rng.uniform(0, 2), rng, cards=6)
        slope, N = D.Slope(g, G.solve(g, inner=True).sigma, rng, lps=0), 10 ** rng.uniform(3, 6)
        r, luck = D.bound(slope, slope.chance, N)[0], g.mover == 1
        start = slope.at(slope.chance, N)[0]
        good = D.best(slope, N, keep=0.0)[0][luck]
        for j in range(12):
            mix = rng.random() ** 2
            q = np.where(luck, 0, slope.chance)
            q[luck] = (1 - mix) * good + mix * rng.dirichlet(np.ones(6))
            low, high = N / 100, N * 100                         # the work at which q has the error that N nodes dealt as they come have
            for _ in range(20):
                mid = np.sqrt(low * high)
                low, high = (mid, high) if slope.at(q, mid)[0] > start else (low, mid)
            closest = min(closest, high / N * r)
            a, b = slope.chance.copy(), slope.chance.copy()      # concave: the speed half way is at least the mean of the speeds
            a[luck], b[luck] = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))
            speed = [slope.at(v, 1e12)[0] ** -2 for v in (a, b, (a + b) / 2)]
            bent = max(bent, (speed[0] + speed[1]) / 2 / speed[2])
    assert closest > 0.97 and bent < 1.01, (closest, bent)
    print(f"  24 built games, 288 dealings: work saved over the bound at most {1 / closest:.3f} (a proof says 1), mean speed over speed half way at most {bent:.4f} (1)")


if __name__ == "__main__":
    for test in [globals()[n] for n in sys.argv[1:]] or [exact, full, hand, laws, slopes, broken]:
        print(f"{test.__name__}: {' '.join(test.__doc__.split())}")
        test()
