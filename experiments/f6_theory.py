"""What follow-up F6 foretells about a small change, from the easy game's solutions and the change alone (topics/theory/side-2/F6.md).

    t = Told(change)          change(size): the game with a change of that size, size 0: the easy game in the same tree
    t.width                   what the players can still win from each other by the change while both play solutions of the easy game (size 1, share of the range), see `width`
    t.slide                   size x passes that the longest slide takes
    t.h(size)                 strength of the weakest rotation among those that shrink with the size, or None
No run is looked at. With sums=(R, S) of a run of the easy game (`easy_run`) its regret sums take the place of guessed ones.

GUESSED SUMS. A place's sum is taken in proportion to the chance that luck and the other player let play get there, and as large as makes the easy game's strongest rotation EDGE.
A place where the easy game has nothing at stake (it never comes up, or all its moves are worth the same against anything) gets the change's own scale: that sum times the size.
"""
import sys
import warnings

sys.dont_write_bytecode = True
warnings.simplefilter("ignore")

import numpy as np
import th_games as G

HALF = G.Rule(alpha=2.3, floor=True, theta=0.5, gamma=5)
ETA = 1e-4                                                                  # the size at which the changed game is solved, once for all sizes, and again at a tenth of it for the powers
EDGE = 0.7


def easy_run(g, most=1000, error=1e-7):
    """(sums by sequence, passes) of half prediction on the easy game, when its last strategy's error is first under `error`"""
    s = G.State(g, HALF)
    for t in range(1, most + 1):
        s.step()
        if t % 10 == 0 and g.nash_conv(g.plans(s.current())) < error * g.range:
            break
    return [np.maximum(R, 0) for R in s.R], t


def stakes(g):
    """Per player, for each information set: does it matter there what the player does, against anything the other may do"""
    A, out = g.A.toarray(), []
    for p, side in enumerate(g.side):
        M = side.regrets((A if p == 0 else -A.T).copy(), side.uniform)
        out.append(np.array([abs(M[a:a + n]).max() for a, n in zip(side.start, side.count)]) > 1e-9 * g.range)
    return out


def most(g, s, p, c):
    """(value, plan): the plan of player p with the most c @ plan among those that solve g. s: solve(g, inner=True)"""
    H, A = G._optimal(g, p, s.used)
    n, N = g.side[p].n, H.shape[1]
    low, high = np.r_[np.zeros(n), np.full(N - n, -np.inf)], np.r_[np.where(s.used[p], np.inf, 0.0), np.full(N - n, np.inf)]
    r = G._program(np.r_[-c, np.zeros(N - n)], -A, np.zeros(A.shape[0]), H, np.eye(1, H.shape[0])[0], low, high)
    return -float(r.fun), np.maximum(r.x[:n], 0)


def width(g, s, B, goal, stake):
    """How much of the change's payoff B (by sequences) the players can still win from each other while both play solutions of the easy game g: a nearly worst such pair, found by
    taking turns. goal: the solution that the change picks. At places without a stake in g a player answers at once, so only what is misplaced elsewhere counts"""
    if s.free == [0, 0]:
        return 0.0
    gain = lambda p, other: B @ other if p == 0 else -(B.T @ other)
    size, players = abs(B).max(), (0, 1)
    on = [np.r_[False, np.repeat(k, side.count)] for k, side in zip(stake, g.side)]

    def worst(p, other):                                                    # the solution that does worst against `other`, by what p does where there is a stake
        c = gain(p, other) * on[p]
        return most(g, s, p, -c)[1] if s.free[p] and abs(c).max() > 1e-9 * size else goal[p]

    def mixed(p, slow, fast):
        a, b = g.side[p].share(slow), g.side[p].share(fast)
        return g.side[p].plan(np.where(on[p] | (np.arange(len(a)) == 0), a, b))

    def climb(slow):
        best, slow = 0.0, [mixed(p, slow[p], goal[p]) for p in players]
        for _ in range(2):
            moved = [abs(gain(1 - p, slow[p] - goal[p])[s.used[1 - p]]).max() > 1e-9 * size for p in players]     # does it change what a solution of the other gets
            if not any(moved):
                break
            x = [slow[p] if stake[p].all() else mixed(p, slow[p], most(g, s, p, gain(p, slow[1 - p]))[1] if moved[1 - p] else goal[p]) for p in players]
            top = [most(g, s, p, gain(p, x[1 - p])) for p in players]
            e = top[0][0] + top[1][0]
            if e <= best * (1 + 1e-6):
                break
            best, slow = e, [mixed(p, worst(p, top[1 - p][1]), goal[p]) for p in players]
        return best
    best = climb([worst(p, goal[1 - p]) for p in players])
    if best <= 1e-9 * size and min(s.free) > 0:                             # nobody loses against the goal itself: begin at corners
        rng = np.random.default_rng(0)
        best = max(climb([most(g, s, p, rng.standard_normal(g.side[p].n) * on[p])[1] for p in players]) for _ in range(2))
    return best if best > 1e-9 * size else 0.0


def moves_freely(g, s, stake):
    """Rival: per player, can its play change between solutions at a place that has a stake and that the play of both reaches"""
    out, rng = [], np.random.default_rng(1)
    for p, side in enumerate(g.side):
        here = stake[p] & (g.reach(p, s.x) > 1e-12) & (s.x[p][side.parent] > 0)
        c = rng.uniform(1, 2, side.n) * np.r_[False, np.repeat(here, side.count)]
        out.append(bool(s.free[p] and here.any() and most(g, s, p, c)[0] + most(g, s, p, -c)[0] > 1e-7))
    return out


class Told:
    def __init__(self, change, run=None):
        g0, g1, g2 = change(0), change(ETA), change(ETA / 10)
        self.s0 = s0 = G.solve(g0, inner=True)
        self.range, self.nodes = g0.range, len(g0.nodes)
        s1, s2 = G.solve(g1, inner=True), G.solve(g2, inner=True)
        stake = stakes(g0)
        # sums at the easy game's solution, and which places have the change's own scale
        weight = [g0.reach(p, s0.x) for p in (0, 1)]
        for p in (0, 1):                                                    # a place that comes up only because of the change
            w = g1.reach(p, s1.x)
            weight[p] = np.where(weight[p] > 1e-12, weight[p], w / ETA)
        S = [w.copy() for w in weight]
        usual = [np.where(k, w, 0) for w, k in zip(S, stake)]
        h0 = G.couplings(g0, s0.x, usual)
        self.scale = scale = h0[0] / EDGE if len(h0) else g0.range          # sums = scale x weight. h goes like 1 / scale
        self.free, self.stake = s0.free, [int(k.sum()) for k in stake]

        def sums(size):
            out = []
            for p in (0, 1):
                v = scale * S[p] * np.where(stake[p], 1.0, size)
                if run is not None:
                    own = np.add.reduceat(run[p][1:], g0.side[p].start - 1)
                    v = np.where(stake[p] & (own > 0), own, v)
                out.append(v)
            return out
        h1, h2 = G.couplings(g1, s1.x, sums(ETA)), G.couplings(g2, s2.x, sums(ETA / 10))
        self.counts, n = (len(h0), len(h1), len(h2)), min(len(h1), len(h2))
        power = np.round(2 * np.log10(h1[:n] / h2[:n])) / 2
        self.weak = [(float(h1[i]), float(power[i])) for i in range(n) if power[i] > 0]
        self.width = width(g0, s0, (g1.A - g0.A) / ETA, s1.x, stake) / self.range
        self.moves = moves_freely(g0, s0, stake)
        # moves that solutions of the easy game use and the changed game's doesn't
        self.slide = 0.0
        now = sums(ETA)
        for p, side in enumerate(g0.side):
            a = np.flatnonzero(s0.used[p] & ~s1.used[p])
            a = a[(a > 0)]
            a = a[stake[p][side.info[a]] & (s1.x[p][side.above[a]] > 0) & (s1.loss[p][a] > 1e-9 * ETA * self.range)]
            if len(a):
                have = now[p][side.info[a]] * s0.sigma[p][a] if run is None else run[p][a]
                self.slide = max(self.slide, float((have / s1.loss[p][a]).max() * ETA))

    def h(self, size):
        return min((a * (size / ETA) ** b for a, b in self.weak), default=None)


def wait(t, arm, size, error):
    """Extra passes that the change costs, by the theory: 0 if size x width is under the error. Else 1 / size for a slide, or if that is more the time of the weakest rotation:
    half prediction 2 ln(size x width / error) / h^2, but its average is there after 0.3 / error at the latest. The pull 22 / h, UC 6 / h (22, 6 and 0.3 settled on the trial)"""
    if size * t.width <= error:
        return 0.0
    w, h = 1 / size, t.h(size)
    if h is not None and h < 1:
        w = max(w, min(2 * np.log(size * t.width / error) / h ** 2, 0.3 / error) if arm == "half" else {"pull": 22, "uc": 6}[arm] / h)
    return w


def long(more, easy):
    """Is a run long: at least three times the easy game's passes, and 100 more"""
    return more >= max(2 * easy, 100)
