"""Where will a run be so many passes from now? Theorem 3 of topics/theory/batch-01/reading-4.md as a program for whole trees (tried
up to some 5,000 nodes). At clock c, so many passes after pass T0, a player's play is the ONE plan x with the most

    H.x + c G(x) - sum over its places of rho_I |x_I|            G(x): what x wins against a perfect opponent

H: the sums its next play is made from at T0, by sequence. rho_I: the length of their positive part at place (information set) I.

    import th_games as G, th_slow as S                           # nothing but numpy and scipy
    state = G.run(game, rule, 300)
    H, rho = S.start(state)                                      # pairs, as everywhere in th_games
    w = S.Slide(game, 0)                                         # player 0's program
    r = w.at(H[0], rho[0], 5000)                                 # its play 5,000 passes later: a Place, see there
    r = w.end(H[0], rho[0], s)                                   # clock without end: the most H.x - sum of rho |x| among the plans that
                                                                 # solve the game exactly. s = G.solve(game, inner=True)
    f = S.forecast(game, H, rho, 1e5)                            # both players, clock by clock: f.clock, f.error (NashConv), f.h, f.x
    S.arrival(game, H, rho, 1e-6 * game.range)                   # the clock at which that error gets to a line, inf if not in time

WHAT IT RESTS ON. The theorem holds as long as (1) every move that the opponent uses after T0 is a best reply to the present play,
(2) no place that play gets to has only sums <= 0 unless all are 0, (3) no used move's sum is cut. rho is read at T0 and taken as
fixed. In a run it grows if a rotation doesn't die down: compare f.h with `edge(theta)`. Above it the forecast is too early.
It tells where a sliding player is, on 1,873-node poker trees to the pass. It doesn't tell the run's error: that also has the turns
that haven't died down yet, and what the pair loses while the other player slides or turns slowly itself, which breaks (1).
WALLS. Rules with a floor forget what pushed a move below 0. `forecast` therefore starts afresh at each of its marks with the sums
rho_I x_I / |x_I| (floor=True). With floor=False it is the single maximum from T0, right for rules that keep negative sums.
PLACES WITHOUT SUMS (all H <= 0) play evenly in a run and take up whatever comes. Here they get tiny even sums, 1e-8 of the largest.

HOW. For given payoffs U the inner maximum has a closed recursion (`soft`): at a place whose moves are worth U with all that follows,
its worth is the number c with |(U - c)+| = rho_I, and the shares go by (U - c)+. The opponent's average play since T0 is the plan y
for which soft(H + c A y) is smallest. `saddle` finds both together by Newton steps with a barrier (interior point, dense matrices).
Trees with more than `SMALL` sequences start with those the state uses and take in others until none of the rest is wanted.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs, dtrtrs

import th_games as G

SMALL = 700                                                      # sequences of both players together
TINY = 1e-8


@dataclass
class Place:
    """Where a player's play is, by the program. x: the plan, sigma: the strategies. worth: G(x). gap: no plan is better than x by
    more than this, in units of the sums (a check on the whole tree, by other means than the solver's). other: the opponent's average
    play since T0, a plan (where several will do, one in the middle; at clock without end only the direction means something).
    sums: what H has become, U - c by sequence; below 0 the move isn't used. steps: of the solver"""
    x: np.ndarray
    sigma: np.ndarray
    worth: float
    gap: float
    other: np.ndarray
    sums: np.ndarray
    steps: int


def start(state):
    """(H, rho): the sums that the next plays of a th_games.State are made from, and their lengths"""
    R, _ = state.begin()
    H = [R[p] + state.rule.theta * state.m[p] for p in (0, 1)]
    return H, [length(side, np.maximum(v, 0.0)) for side, v in zip(state.game.side, H)]


def edge(theta):
    """With players in turn, the largest h of the end-of-run law at which a rotation dies down (reading 4, 4.4)"""
    return 2 / (1 + 2 * theta)


def length(side, w):
    return np.sqrt(side.sums(w * w))


# ------------------------------------------------------------------------------------------------ the closed recursion


def soft(side, U, rho):
    """(top, sigma, sums): the most U.x - sum of rho_I |x_I| over all plans x, the strategies that get it, and U - c by sequence"""
    if not hasattr(side, "pad"):                                 # each place's sequences side by side, filled up with number n
        side.pad = np.full((side.m, int(side.count.max(initial=1))), side.n)
        side.pad[np.arange(side.pad.shape[1]) < side.count[:, None]] = np.arange(1, side.n)
    u, c = np.append(np.array(U, float), -np.inf), np.zeros(side.m)
    for k, _ in reversed(side.levels):
        v, r2 = u[side.pad[k]], rho[k] ** 2
        top = v.max(1)
        d = np.sort(top[:, None] - v, axis=1)                    # how far below the best, smallest first
        there = np.isfinite(d)
        d = np.where(there, d, 0.0)
        d1, d2, j = np.cumsum(d, 1), np.cumsum(d * d, 1), np.arange(1, d.shape[1] + 1)
        n = np.maximum(((j * d * d - 2 * d * d1 + d2 < r2[:, None]) & there).sum(1), 1)          # so many moves are used
        a, b = d1[np.arange(len(n)), n - 1], d2[np.arange(len(n)), n - 1]
        c[k] = top - (a + np.sqrt(np.maximum(a * a - n * (b - r2), 0.0))) / n
        np.add.at(u, side.parent[k], c[k])
    sums = u[:-1]
    top = float(sums[0])
    sums[1:] -= np.repeat(c, side.count)
    sums[0] = 0.0
    return top, side.share(np.where(rho[side.info] > 0, np.maximum(sums, 0.0), sums >= 0)), sums        # info[0] is -1: no matter


# ------------------------------------------------------------------------------------------------ the solver


class Part:
    """Some sequences of a player (`closed`), numbered anew. Moves 0, 1, ... are its sequences 1, 2, ..."""

    def __init__(self, side, on):
        self.seq = np.flatnonzero(on)
        new, place = np.cumsum(on) - 1, side.info[self.seq[1:]]
        self.start = np.flatnonzero(np.diff(place, prepend=-1))
        self.places = place[self.start]
        self.info = np.cumsum(np.diff(place, prepend=-1) != 0) - 1
        self.parent = new[side.parent[self.places]]
        self.n, self.m, self.ref = len(self.seq), len(self.start), None

    def add(self, w):
        return np.add.reduceat(w, self.start, axis=0) if self.m else np.zeros((0, *w.shape[1:]))

    def even(self):
        x, w = np.ones(self.n), 1.0 / self.add(np.ones(self.n - 1))
        for i, a in enumerate(self.start):                       # above comes first
            x[1 + a:1 + (self.start[i + 1] if i + 1 < self.m else self.n - 1)] = x[self.parent[i]] * w[i]
        return x

    def directions(self, z, free=None):
        """N, whose columns are the ways a plan can move: a bit more of one move, less of its place's largest (`ref`), both going on
        by the refs. Taken from the present z, small plans lose no digits. free: moves without a sign, which come first as refs;
        then the plan's size is one more direction. Returns whether N is new"""
        w = z[1:] if free is None else np.where(free, 1e200 + 1e200 * (z[1:] > 0), 0.0) + z[1:]
        big = np.maximum.reduceat(w, self.start) if self.m else w
        if self.ref is not None and (w[self.ref] >= 0.1 * big).all():
            return False
        hit = np.flatnonzero(w == big[self.info])
        self.ref = hit[np.unique(self.info[hit], return_index=True)[1]]
        C = np.eye(self.n)                                       # column s: the sequence s and what follows it by the refs
        for i in range(self.m - 1, -1, -1):
            C[:, self.parent[i]] += C[:, 1 + self.ref[i]]
        rest = np.setdiff1d(np.arange(self.n - 1), self.ref)
        self.N = C[:, 1 + rest] - C[:, 1 + self.ref[self.info[rest]]]
        if free is not None:
            self.N = np.c_[self.N, C[:, 0]]
        return True


def saddle(P, B, H, rho, free=None, end=1e-13, most=200):
    """(z, nu, steps, mu): the pair of plans z on the parts P that is the most over z[0] and the least over z[1] of
        H[0].z[0] - sum rho[0] |z[0] at each place| + z[0] B z[1] - H[1].z[1] + sum rho[1] |z[1] at each place|
    by a primal-dual interior point method (Mehrotra's steps, kept near the central path). nu: how hard z >= 0 pushes back, by move.
    mu: the last barrier. free: moves of player 1 whose weight may have any sign; then its plan has any size, too, and z[1] is a set of
    multipliers"""
    z = [p.even() for p in P]
    hold = [np.ones(P[0].n - 1, bool), np.ones(P[1].n - 1, bool) if free is None else ~free]
    many = max(sum(int(h.sum()) for h in hold), 1)
    size = max(max(r.max(initial=0.0) for r in rho), 1e-300)
    rounding = 4e-15 * max(abs(H[0]).max(), abs(H[1]).max(), (abs(B) @ z[1]).max(), (z[0] @ abs(B)).max())

    def pull(z, nu):
        """What is left of the payoffs after rho |z| and the barrier, along the directions N: 0 at the end"""
        out = []
        for p, u, r, v, w in zip(P, (H[0] + B @ z[1], H[1] - z[0] @ B), rho, z, nu):
            t = v[1:]
            force = u[1:] - (r / np.sqrt(p.add(t * t)))[p.info] * t
            out.append((p.N[1:].T @ force + p.N[0] * u[0], p.N[1:].T @ w))
        return out

    def barrier(z, nu):
        return sum(float(v[1:] @ w) for v, w in zip(z, nu)) / many

    nu = []
    for p, u, r, v, h in zip(P, (H[0] + B @ z[1], H[1] - z[0] @ B), rho, z, hold):
        f = u[1:] - (r / np.sqrt(p.add(v[1:] ** 2)))[p.info] * v[1:]
        most_f = max(abs(f - (p.add(f) / p.add(np.ones(p.n - 1)))[p.info]).max(initial=0.0), size)
        nu.append(np.where(h, most_f * v[1:].mean() / v[1:], 0.0))
    K, last = None, math.inf
    for step in range(most):
        if any([P[0].directions(z[0]), P[1].directions(z[1], free)]):
            K = P[0].N.T @ B @ P[1].N
        M, now = [], []
        for p, r, v, w in zip(P, rho, z, nu):
            t, N = v[1:], p.N[1:]
            n = np.sqrt(p.add(t * t))
            unit, q = t / n[p.info], r / n
            Y, Z = p.add(unit[:, None] * N) * np.sqrt(q)[:, None], N * np.sqrt(q[p.info] + w / t)[:, None]
            M.append(Z.T @ Z - Y.T @ Y)                          # the curvature of rho |x| and of the barrier
            now.append((t, N, unit, q))
        mu, d = barrier(z, nu), [m.shape[0] for m in M]
        L0 = dpotrf(M[0] + np.diag(1e-14 * np.diagonal(M[0])), lower=1)[0] if d[0] else M[0]
        W = dtrtrs(L0, K, lower=1)[0] if d[0] and d[1] else np.zeros(d)
        S = M[1] + W.T @ W
        S[np.diag_indices(d[1])] += 1e-13 * np.diagonal(S) + 1e-15 * np.diagonal(S).max(initial=1e-300)
        scale = [np.sqrt(np.diagonal(m) + 1e-300) for m in (M[0], S)]
        far = lambda z, nu: max((np.maximum(abs(a + b) - rounding, 0.0) / s).max(initial=0.0) for (a, b), s in zip(pull(z, nu), scale))
        off = far(z, nu)
        if mu <= end * size and (off <= 1e-10 * math.sqrt(size) or off > 0.3 * last):
            break
        last = off
        L1, bad = dpotrf(S, lower=1) if d[1] else (S, 0)
        while bad:
            S[np.diag_indices(d[1])] *= 1 + 1e-9
            L1, bad = dpotrf(S, lower=1)

        def solve(b0, b1):
            y = dtrtrs(L0, b0, lower=1)[0] if d[0] else b0
            u1 = dpotrs(L1, b1 - W.T @ y, lower=1)[0] if d[1] else b1
            return P[0].N @ (dtrtrs(L0, y + W @ u1, lower=1, trans=1)[0] if d[0] else b0), P[1].N @ u1

        def room(dz, dn):
            """How much of the step keeps everything above 0"""
            s = 1.0
            for v, w, dv, dw, h in zip(z, nu, dz, dn, hold):
                for value, change in ((v[1:][h], dv[1:][h]), (w[h], dw[h])):
                    down = change < 0
                    s = min(s, float((value[down] / -change[down]).min(initial=1.0)))
            return s

        a = [g for g, _ in pull(z, nu)]
        dz = solve(*a)
        dn = [np.where(h, -w - w / v[1:] * dv[1:], 0.0) for h, v, w, dv in zip(hold, z, nu, dz)]
        s = room(dz, dn)
        ahead = max(barrier([v + s * dv for v, dv in zip(z, dz)], [w + s * dw for w, dw in zip(nu, dn)]), 0.0)
        goal = min(ahead / mu, 1.0) ** 3
        for part, bend in ((goal, s), (max(goal, 0.1), 0.0), (0.5, 0.0), (1.0, 0.0)):              # with the second order, without, more and more back to the path
            right, fix = [], []
            for p, b, (t, N, unit, q), r, dv, dw, h in zip(P, a, now, rho, dz, dn, hold):
                e, g = np.where(h, (part * mu - (bend > 0) * dv[1:] * dw) / t, 0.0), 0.99 * bend * dv[1:]
                bent = r[p.info] * ((t + g) / np.sqrt(p.add((t + g) ** 2))[p.info] - unit) - q[p.info] * (g - unit * p.add(unit * g)[p.info])
                fix.append(e)
                right.append(b + N.T @ (e - bent))
            ez = solve(*right)
            en = [np.where(h, e - w - w / v[1:] * dv[1:], 0.0) for h, e, v, w, dv in zip(hold, fix, z, nu, ez)]
            u = min(1.0, 0.995 * room(ez, en))
            while True:
                new = [v + u * dv for v, dv in zip(z, ez)], [w + u * dw for w, dw in zip(nu, en)]
                near = far(*new) <= max(math.sqrt(0.1 * barrier(*new)), (1 - 0.1 * u) * off)
                if near or part < 1 or u < 1e-6:
                    break
                u /= 2
            if near:
                break
        z, nu = new
    return z, nu, step, mu


# ------------------------------------------------------------------------------------------------ one player, whole trees


def closed(side, on):
    """`on` and the sequences above them. Where they lead to a place without any, its first move"""
    on = np.r_[True, on[1:]]
    for _, s in reversed(side.levels):
        np.logical_or.at(on, side.above[s], on[s])
    for k, s in side.levels:
        none = np.add.reduceat(on[s], side.start[k] - s.start, dtype=int) == 0
        on[side.start[k][on[side.parent[k]] & none]] = True
    return on


def even_out(side, H, rho):
    """Places without sums get tiny even ones, see the top"""
    tiny = TINY * (rho.max(initial=0.0) or 1.0)
    none = rho < tiny
    return np.where(np.r_[False, none[side.info[1:]]], tiny * np.sqrt(side.uniform), np.r_[0.0, H[1:]]), np.where(none, tiny, rho)


def wanted(side, g, on, tol):
    """`on` and the moves outside it with which a perfect player, paid g after each sequence, does better by more than tol"""
    (u, v), (_, have) = side.values(g), side.values(np.where(on, g, -np.inf))
    on = on.copy()
    for k, s in side.levels:
        i = side.info[s]
        on[s] |= on[side.above[s]] & (u[s] > have[i] + tol) & (np.isfinite(have[i]) | (u[s] == v[i]))
    return on


class Slide:
    """The program of player p. `on`: the sequences of both players that it works with, kept from one call to the next"""

    def __init__(self, game, p, on=None):
        self.own, self.foe, self.p, self.game = game.side[p], game.side[1 - p], p, game
        self.A = (game.A if p == 0 else -game.AT).tocsr()
        small = self.own.n + self.foe.n <= SMALL
        self.on = [np.ones(side.n, bool) for side in (self.own, self.foe)] if small else on

    def at(self, H, rho, clock):
        H, rho = even_out(self.own, H, rho)
        if self.on is None:
            self.on = [self.own.plan(soft(self.own, H, rho)[1]) > 0, np.eye(1, self.foe.n)[0] > 0]
        return self._solve(H, rho, self.on, clock)

    def end(self, H, rho, s):
        H, rho = even_out(self.own, H, rho)
        used = [s.used[self.p], s.used[1 - self.p]]
        every = [used[0], used[1] if self.on is None else self.on[1] | used[1]]
        return self._solve(H, rho, every, None, used[1], s.value if self.p == 0 else -s.value)

    def _solve(self, H, rho, on, clock, free=None, value=0.0):
        own, foe, size, at_end = self.own, self.foe, rho.max(initial=0.0), clock is None
        c = 1.0 if at_end else clock
        tol = 1e-11 * self.game.size if at_end else max(1e-10 * size / c, 1e-14 * self.game.size)
        for _ in range(50):
            on = [closed(own, on[0]), closed(foe, on[1])]
            P = Part(own, on[0]), Part(foe, on[1])
            B = c * self.A[P[0].seq][:, P[1].seq].toarray()
            B[0, 0] -= value
            z, _, steps, _ = saddle(P, B, (H[P[0].seq], np.zeros(P[1].n)), (rho[P[0].places], np.zeros(P[1].m)),
                                    None if free is None else free[P[1].seq[1:]])
            y, x = np.zeros(foe.n), np.zeros(own.n)
            x[P[0].seq], y[P[1].seq] = z
            U = H + c * (self.A @ y)
            U[0] -= value * y[0]
            if at_end:
                U[~on[0]] -= 1e6 * size                          # what a move costs that no solution uses
            top, sigma, sums = soft(own, U, rho)
            # The solver's own shares have more digits than the closed form's, which knows what isn't used and what is out of the way
            mine = on[0] if at_end else on[0] | (own.plan(sigma) > 0) & (sums > 1e-9 * size)
            weak = np.r_[False, (rho < 1e-6 * size)[own.info[1:]]]
            sigma = np.where(x[own.above] > 1e-9, own.share(np.where((sums > 0) | weak, x, 0.0)), sigma)
            x = own.plan(sigma)
            more = [mine, wanted(foe, -(self.A.T @ x), on[1], tol)]
            if all((a == b).all() for a, b in zip(on, more)):
                break
            on = more
        if not at_end:
            self.on = on
        worth = -float(foe.values(-(self.A.T @ x))[0][0])
        gap = top - (H @ x - rho @ length(own, x) + (0.0 if at_end else c * worth))
        return Place(x, sigma, worth, float(gap), y, sums, steps)


# ------------------------------------------------------------------------------------------------ both players, clock by clock


class Forecast:
    """Both players from the state (H, rho) on, each against a perfect opponent. `look(clock)`: the pair of Place then. `go(clock)`:
    the same, entered in the lists clock, x (pairs of plans), error (their NashConv) and h (`largest`), and from there it goes on"""

    def __init__(self, game, H, rho, floor=True, turns=True):
        self.game, self.floor, self.turns, self.base = game, floor, turns, 0.0
        self.H, self.rho = map(list, zip(*(even_out(side, h, r) for side, h, r in zip(game.side, H, rho))))
        used = [side.plan(soft(side, h, r)[1]) > 0 for side, h, r in zip(game.side, self.H, self.rho)]
        self.slides = [Slide(game, p, [used[p], used[1 - p]]) for p in (0, 1)]
        self.clock, self.x, self.error, self.h = [], [], [], []

    def look(self, clock):
        return [w.at(H, r, clock - self.base) for w, H, r in zip(self.slides, self.H, self.rho)]

    def go(self, clock):
        now = self.look(clock)
        x = [q.x for q in now]
        self.clock.append(clock)
        self.x.append(x)
        self.error.append(self.game.nash_conv(x))
        self.h.append(largest(self.game, x, self.rho) if self.turns else math.nan)
        if self.floor:
            self.H, self.base = [np.maximum(q.sums, 0.0) for q in now], clock
        return now


def largest(game, x, rho):
    """The largest h between the used moves of the plans x, with sums of the lengths rho. Places without sums don't count"""
    sigma = game.strategies(x)
    S = [np.where(r > 2 * TINY * r.max(initial=0.0), r / length(side, s), 0.0) for side, s, r in zip(game.side, sigma, rho)]
    K = G.coupling(game, x, S)
    return float(np.linalg.norm(K, 2)) if K.size else 0.0


def marks(limit, first=10.0, per=4):
    """first, ... , limit in equal steps of the logarithm, at least `per` to a factor of 10"""
    n = max(math.ceil(per * math.log10(limit / first)), 1)
    return [first * (limit / first) ** (i / n) for i in range(n + 1)]


def forecast(game, H, rho, limit, first=10.0, per=4, floor=True, turns=True):
    f = Forecast(game, H, rho, floor, turns)
    for c in marks(limit, first, per):
        f.go(c)
    return f


def arrival(game, H, rho, lines, limit=1e6, first=10.0, per=4, floor=True, turns=False):
    """(clocks, f): when the error of the forecast gets to each line (one number or several), to about 2%. inf: not before limit"""
    f, lines = Forecast(game, H, rho, floor, turns), np.atleast_1d(np.asarray(lines, float))
    out, last = np.full(len(lines), math.inf), 1.0
    for c in marks(limit, first, per):
        now = game.nash_conv([q.x for q in f.look(c)])
        for i in np.flatnonzero(np.isinf(out) & (now <= lines)):
            low, high = max(last, 1.0), c
            while high > 1.03 * low:
                middle = math.sqrt(low * high)
                there = game.nash_conv([q.x for q in f.look(middle)]) <= lines[i]
                low, high = (low, middle) if there else (middle, high)
            out[i] = high
        if np.isfinite(out).all():
            break
        f.go(c)
        last = c
    return out, f
