"""Where will a run be so many passes from now? Theorem 3 of topics/theory/batch-01/reading-4.md as a program for whole trees (tried
up to some 5,000 nodes). At clock c, so many passes after pass T0, a player's play is the ONE plan x with the most

    H.x + c G(x) - sum over its places of rho_I |x_I|            G(x): what x wins against a perfect opponent

H: the regret sums at T0, by sequence. rho_I: the length of their positive part at place (information set) I.

    import th_games as G, th_slow as S                           # nothing but numpy and scipy
    state = G.run(game, rule, 300)
    H, rho = S.start(state)                                      # pairs, as everywhere in th_games
    w = S.Slide(game, 0)                                         # player 0's program
    r = w.at(H[0], rho[0], 5000)                                 # its play 5,000 passes later: a Place, see there
    r = w.end(H[0], rho[0], s)                                   # clock without end: the most H.x - sum of rho |x| among the plans that
                                                                 # solve the game exactly. s = G.solve(game, inner=True)
    f = S.forecast(game, H, rho, 1e5)                            # both players, clock by clock: f.clock, f.error (NashConv), f.h, f.x
    S.arrival(game, H, rho, 1e-6 * game.range)                   # the clock at which that error gets to a line, inf if not in time
    c = S.Course(game, H, rho, 1e5, 1e-9 * game.range)           # both players, each against what the other really plays then: the
    c.reaches(1e-6 * game.range, rule.theta)                     # run's own error, as long as c.high < S.edge(rule.theta)

WHAT IT RESTS ON. The theorem holds as long as (1) every move that the opponent uses after T0 is a best reply to the present play,
(2) no place that play gets to has only sums <= 0 unless all are 0, (3) no used move's sum is cut. rho is read at T0 and taken as
fixed. In a run it grows if a rotation doesn't die down: compare f.h with `edge(theta)`. Above it the forecast is too early.
It tells where a sliding player is, on 1,873-node poker trees to the pass. It doesn't tell the run's error: that also has the turns
that haven't died down yet, and what the pair loses while the other player slides or turns slowly itself, which breaks (1).
BOTH PLAYERS. `Course` lets both move, in long steps that are solved for their end: each step is one program with both lengths in it,
and the players meet each other's plays at its end. No perfect opponent is needed, so (1) isn't either. Such steps damp every
rotation at once. A run does it by exp(-theta h^2) a pass, so `reaches` adds the wait for the slowest one that is left at the end.
WALLS. Rules with a floor forget what pushed a move below 0. `forecast` therefore starts afresh at each of its marks with the sums
rho_I x_I / |x_I| (floor=True). With floor=False it is the single maximum from T0, right for rules that keep negative sums.
PLACES WITHOUT SUMS (all H <= 0) play evenly in a run and take up whatever comes. Here they get tiny even sums, 1e-8 of the largest.

HOW. For given payoffs U the inner maximum has a closed recursion (`soft`): at a place whose moves are worth U with all that follows,
its worth is the number c with |(U - c)+| = rho_I, and the shares go by (U - c)+. The opponent's average play since T0 is the plan y
for which soft(H + c A y) is smallest. `saddle` finds both together by Newton steps with a barrier (interior point, dense matrices).
Trees with more than `SMALL` sequences start with those the state uses and take in others until none of the rest is wanted.
"""

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs, dtrtrs

import th_games as G

SMALL = 700                                                      # sequences of both players together
TINY = 1e-8
ROUND = 1e-15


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
    """(H, rho): the sums that the later plays of a th_games.State are made from, and their lengths. Two things matter at passes below
    some 30. Later passes discount these sums, so they are given times what that will leave of them (also with a small alpha; with
    alpha <= 1 nothing is left in the end, then they are given as they are, and no clock below is the right one). And the prediction,
    theta times the last regrets, is left out: the next play has it, but it doesn't stay"""
    R, _ = state.begin()
    a, t, left = state.rule.alpha, state.t, 1.0
    if a is not None and a > 1:
        s = np.arange(t + 1.0, t + 2001)
        left = math.exp(-np.log1p(s ** -a).sum() - (t + 2000.5) ** (1 - a) / (a - 1))
    H = [left * r for r in R]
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


class Cones:
    """At each place of a Part the pair (t, z), (r, -w): t >= |z| stands for the length of the plan there, w for r z / |z|, |w| <= r.
    Both move together by Nesterov and Todd's scaling W: W (t, z) = W^-1 (r, -w) = L. W^2 = b (2 q q' - J), J = diag(1, -1, -1, ...)"""

    def __init__(self, p, t, z, r, w):
        nz, nw = np.sqrt(p.add(z * z)), np.sqrt(p.add(w * w))
        shrink = np.minimum(1.0, (1 - ROUND) * r / np.maximum(nw, 1e-300))                       # so that rounding keeps it inside
        t, w, nw = np.maximum(t, (1 + ROUND) * nz), shrink[p.info] * w, shrink * nw
        self.p, self.t, self.z, self.r, self.w = p, t, z, r, w
        self.xj, self.sj = np.sqrt((t - nz) * (t + nz)), np.sqrt((r - nw) * (r + nw))            # how far inside
        i = p.info
        g = np.sqrt((1 + (t * r - p.add(z * w)) / (self.xj * self.sj)) / 2)
        self.b = self.sj / self.xj
        self.q0, self.q = (r / self.sj + t / self.xj) / (2 * g), -(w / self.sj[i] + z / self.xj[i]) / (2 * g)[i]
        self.top = 2 * self.q0 ** 2 - 1
        self.k = (2 * self.q0 / self.top)[i] * self.q            # W^2's first column over its corner
        self.v0 = np.sqrt((self.q0 + 1) / 2)                     # W = sqrt(b) (2 v v' - J)
        self.v = self.q / (2 * self.v0)[i]
        self.L = self.scaled(t, z)

    def scaled(self, a0, a, back=False):
        """W (a0, a), or W^-1 (a0, a)"""
        v = -self.v if back else self.v
        c, f = 2 * (self.v0 * a0 + self.p.add(v * a)), np.sqrt(self.b) ** (-1 if back else 1)
        return f * (c * self.v0 - a0), f[self.p.info] * (c[self.p.info] * v + a)

    def rows(self, N):
        """Y with N' C N = sum b |N at the place|^2 - Y'Y, C the curvature that the cones add"""
        return self.p.add(self.q[:, None] * N) * np.sqrt(2 * self.b / self.top)[:, None]

    def pushed(self, mu, last=None):
        """(first, h): W (what is missing in L). last: the step (dt, dz, dw) whose second order is to be made up for"""
        (l0, l), i = self.L, self.p.info
        d0, d = mu - l0 * l0 - self.p.add(l * l), -2 * l0[i] * l
        if last is not None:
            (a0, a), (b0, b) = self.scaled(last[0], last[1]), self.scaled(np.zeros(self.p.m), -last[2], True)
            d0, d = d0 - a0 * b0 - self.p.add(a * b), d - a0[i] * b - b0[i] * a
        e0 = (l0 * d0 - self.p.add(l * d)) / (self.xj * self.sj)
        f0, f = self.scaled(e0, (d - e0[i] * l) / l0[i])
        return f0, f - self.k * f0[i]

    def step(self, dz, first, h):
        """(dt, dw) that go with dz"""
        i, along = self.p.info, self.p.add(self.q * dz)
        return first / (self.b * self.top) - self.p.add(self.k * dz), self.b[i] * (dz - (2 / self.top * along)[i] * self.q) - h

    def room(self, dt, dz, dw):
        """The largest u up to 1 with both pairs, u of a step further, still inside"""
        u = 1.0
        for a0, a, d0, d, inside in ((self.t, self.z, dt, dz, self.xj), (self.r, self.w, 0.0 * dt, dw, self.sj)):
            A, B, C = d0 * d0 - self.p.add(d * d), a0 * d0 - self.p.add(a * d), inside ** 2      # A u^2 + 2 B u + C > 0
            D = B * B - A * C
            with np.errstate(all="ignore"):
                hit = np.where(D >= 0, np.where(B < 0, C / (-B + np.sqrt(np.abs(D))), np.where(A < 0, (B + np.sqrt(np.abs(D))) / -A, np.inf)), np.inf)
            u = min(u, float(hit.min(initial=1.0)))
        return u


class Bend:
    """The same with w = r z / |z| exactly: more digits near the end, but no way there"""

    def __init__(self, p, t, z, r, w):
        n = np.sqrt(p.add(z * z))
        self.p, self.b, self.unit, self.w = p, r / n, z / n[p.info], (r / n)[p.info] * z

    def rows(self, N):
        return self.p.add(self.unit[:, None] * N) * np.sqrt(self.b)[:, None]

    def pushed(self, mu, last=None):
        return 0.0, 0.0

    def step(self, dz, first, h):
        return self.p.add(self.unit * dz), 0.0 * dz

    def room(self, dt, dz, dw):
        return 1.0


def saddle(P, B, H, rho, free=None, end=1e-13, most=100):
    """(z, nu, steps, mu): the pair of plans z on the parts P that is the most over z[0] and the least over z[1] of
        H[0].z[0] - sum rho[0] |z[0] at each place| + z[0] B z[1] - H[1].z[1] + sum rho[1] |z[1] at each place|
    by a primal-dual interior point method for cones (Mehrotra's steps). nu: how hard z >= 0 pushes back, by move. mu: the last barrier.
    A player has a rho > 0 at all its places or at none. free: moves of player 1 whose weight may have any sign; then its plan has any
    size, too, and z[1] is a set of multipliers"""
    z = [p.even() for p in P]
    hold = [np.ones(P[0].n - 1, bool), np.ones(P[1].n - 1, bool) if free is None else ~free]
    size = max(max(r.max(initial=0.0) for r in rho), 1e-300)
    bent = [bool((r > 0).any()) for r in rho]
    many = max(sum(int(h.sum()) for h in hold) + sum(p.m for p, b in zip(P, bent) if b), 1)
    t = [1.5 * np.sqrt(p.add(v[1:] ** 2)) for p, v in zip(P, z)]
    w, nu = [np.zeros(p.n - 1) for p in P], []
    for p, u, v, h in zip(P, (H[0] + B @ z[1], H[1] - z[0] @ B), z, hold):
        most_f = max(abs(u[1:] - (p.add(u[1:]) / p.add(np.ones(p.n - 1)))[p.info]).max(initial=0.0), size)
        nu.append(np.where(h, most_f * v[1:].mean() / v[1:], 0.0))
    K, before, way, kept = None, math.inf, Cones, None
    for step in range(most + 20):
        if any([P[0].directions(z[0]), P[1].directions(z[1], free)]):
            K = P[0].N.T @ B @ P[1].N
        U = H[0] + B @ z[1], H[1] - z[0] @ B
        cones = [way(p, a, v[1:], r, c) if b else None for p, a, v, r, c, b in zip(P, t, z, rho, w, bent)]
        w = [c.w if c else x for c, x in zip(cones, w)]
        gap = sum(float(v[1:] @ x) for v, x in zip(z, nu))
        if way is Cones:
            gap += sum(float(r @ a - v[1:] @ c) for r, a, v, c, b in zip(rho, t, z, w, bent) if b)
        mu, M = gap / many, []
        for p, v, x, c in zip(P, z, nu, cones):
            N = p.N[1:]
            Z = N * np.sqrt(x / v[1:] + (c.b[p.info] if c else 0.0))[:, None]
            Y = c.rows(N) if c else None
            M.append(Z.T @ Z - Y.T @ Y if c else Z.T @ Z)
        d = [m.shape[0] for m in M]
        L0, bad = dpotrf(M[0] + np.diag(1e-14 * np.diagonal(M[0])), lower=1) if d[0] else (M[0], 0)
        W = dtrtrs(L0, K, lower=1)[0] if d[0] and d[1] else np.zeros(d)
        S = M[1] + W.T @ W
        S[np.diag_indices(d[1])] += 1e-14 * np.diagonal(S) + (0.0 if free is None else 1e-15 * np.diagonal(S).max(initial=1e-300))
        if free is not None and abs(K).max(initial=0.0) <= 1e-13 * abs(B).max(initial=0.0):      # nothing here depends on the multipliers
            S[np.diag_indices(d[1])] += np.diagonal(M[1]) == 0   # of the moves without a sign. So they stay (leduc-038)
        off = max((abs(p.N[1:].T @ (u[1:] - c + x) + p.N[0] * u[0]) / np.sqrt(np.diagonal(m) + 1e-300)).max(initial=0.0)
                  for p, u, c, x, m in zip(P, U, w, nu, (M[0], S)))
        if way is Cones and any(bent) and (mu <= 1e-9 * size or step == most - 1):
            way, before, kept, many = Bend, math.inf, (z, nu, step, mu), sum(int(h.sum()) for h in hold)
            continue
        if mu <= end * size and (off <= 1e-10 * math.sqrt(size) or off > 0.3 * before):
            break
        if way is Bend and step > kept[2] + 15:                  # it went astray
            return kept
        before = off
        L1, bad = dpotrf(S, lower=1) if d[1] else (S, 0)
        for _ in range(100 if bad else 0):
            S[np.diag_indices(d[1])] *= 1 + 1e-9
            L1, bad = dpotrf(S, lower=1)
            if not bad:
                break
        if bad:
            raise FloatingPointError("saddle: the matrix of the second player's steps isn't positive")

        def solve(goal, last):
            """The step (dz, dt, dw, dnu) to the point of the path with barrier `goal`, with the second order of the step `last`"""
            e = [np.where(h, (goal - (0.0 if last is None else last[0][q][1:] * last[3][q])) / v[1:], 0.0) for q, (h, v) in enumerate(zip(hold, z))]
            f = [c.pushed(goal, last and (last[1][q], last[0][q][1:], last[2][q])) if c else (0.0, 0.0) for q, c in enumerate(cones)]
            b = [p.N[1:].T @ (u[1:] - c + a[1] + g) + p.N[0] * u[0] for p, u, c, a, g in zip(P, U, w, f, e)]
            y = dtrtrs(L0, b[0], lower=1)[0] if d[0] else b[0]
            u1 = dpotrs(L1, b[1] - W.T @ y, lower=1)[0] if d[1] else b[1]
            dz = P[0].N @ (dtrtrs(L0, y + W @ u1, lower=1, trans=1)[0] if d[0] else b[0]), P[1].N @ u1
            bend = [c.step(v[1:], *a) if c else (np.zeros(p.m), np.zeros(p.n - 1)) for p, c, v, a in zip(P, cones, dz, f)]
            return dz, [a for a, _ in bend], [a for _, a in bend], [np.where(h, g - x - x / v[1:] * dv[1:], 0.0) for h, g, v, x, dv in zip(hold, e, z, nu, dz)]

        def room(s):
            u = min([c.room(s[1][q], s[0][q][1:], s[2][q]) for q, c in enumerate(cones) if c], default=1.0)
            for h, v, x, dv, dx in zip(hold, z, nu, s[0], s[3]):
                for value, change in ((v[1:][h], dv[1:][h]), (x[h], dx[h])):
                    down = change < 0
                    u = min(u, float((value[down] / -change[down]).min(initial=1.0)))
            return u

        s = solve(0.0, None)
        u = room(s)
        s = solve(min((1 - u) ** 2, 1.0) * (1 - u) * mu, s)
        u = min(1.0, 0.99 * room(s))
        z, t, w, nu = ([a + u * da for a, da in zip(old, new)] for old, new in zip((z, t, w, nu), s))
        if not all(np.isfinite(v).all() for v in (*z, *nu)):
            if kept:
                return kept
            raise FloatingPointError("saddle: the numbers ran away")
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


def turns(game, x, rho):
    """The h of all rotations between the used moves of the plans x, with sums of the lengths rho, largest first. Places without sums
    don't count, nor does an h below 1e-9 of the largest: a direction in which nothing turns"""
    sigma = game.strategies(x)
    S = [np.where(r > 2 * TINY * r.max(initial=0.0), r / length(side, s), 0.0) for side, s, r in zip(game.side, sigma, rho)]
    K = G.coupling(game, x, S)
    h = np.linalg.svd(K, compute_uv=False) if K.any() else np.zeros(0)
    return h[h > 1e-9 * h.max(initial=0.0)]


def largest(game, x, rho):
    return float(turns(game, x, rho).max(initial=0.0))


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


# ------------------------------------------------------------------------------------------------ both players at once


class Both:
    """Both players from the state (H, rho) on, each meeting what the other plays then. `go(d)`: d passes further, in one implicit step:
        H0 + d A y - ... and H1 - d A'x - ..., x and y being the plays at the END of the step
    is one saddle point problem, of the same kind as above with both lengths in it. Turns that a run damps slowly are damped at once
    here, all else is followed. x, sigma: the plays, H: the sums (0 where cut), clock: passes since the start"""

    def __init__(self, game, H, rho):
        self.game, self.clock, self.steps = game, 0.0, 0
        self.H, self.rho = map(list, zip(*(even_out(side, h, r) for side, h, r in zip(game.side, H, rho))))
        self.size = max(r.max(initial=0.0) for r in self.rho)
        got = [soft(side, h, r) for side, h, r in zip(game.side, self.H, self.rho)]
        self.H, self.sigma = [np.maximum(g[2], 0.0) for g in got], [g[1] for g in got]
        self.x = game.plans(self.sigma)
        small = sum(side.n for side in game.side) <= SMALL
        self.on = [np.ones(side.n, bool) if small else x > 0 for side, x in zip(game.side, self.x)]

    def ahead(self, d):
        """(sums, strategies, plans) after d more passes"""
        side, A = self.game.side, self.game.A.tocsr()
        for _ in range(50):
            self.on = [closed(q, on) for q, on in zip(side, self.on)]
            P = [Part(q, on) for q, on in zip(side, self.on)]
            z, _, steps, _ = saddle(P, d * A[P[0].seq][:, P[1].seq].toarray(), [H[p.seq] for H, p in zip(self.H, P)],
                                    [r[p.places] for r, p in zip(self.rho, P)])
            self.steps += steps
            x = [np.zeros(q.n) for q in side]
            x[0][P[0].seq], x[1][P[1].seq] = z
            got = [soft(q, H + d * self.game.gradient(p, x[1 - p]), r) for p, (q, H, r) in enumerate(zip(side, self.H, self.rho))]
            more = [on | (q.plan(s) > 0) & (sums > 1e-9 * self.size) for q, on, (_, s, sums) in zip(side, self.on, got)]
            if all((a == b).all() for a, b in zip(self.on, more)):
                break
            self.on = more
        sigma = []
        for q, v, r, (_, s, sums) in zip(side, x, self.rho, got):
            weak = np.r_[False, (r < 1e-6 * self.size)[q.info[1:]]]
            sigma.append(np.where(v[q.above] > 1e-9, q.share(np.where((sums > 0) | weak, v, 0.0)), s))
        return [np.maximum(sums, 0.0) for _, _, sums in got], sigma, self.game.plans(sigma)

    def change(self, new):
        """The largest change of a share, weighed by how much the player itself goes there"""
        return max(float((abs(b - a) * np.maximum(u[q.above], v[q.above])).max())
                   for q, a, b, u, v in zip(self.game.side, self.sigma, new[1], self.x, new[2]))

    def go(self, d, most=math.inf):
        """One step of d passes, or of fewer if a share would change by more than `most`. Returns the change"""
        while (c := self.change(new := self.ahead(d))) > most and d > 1:
            d = max(1.0, d * max(0.25, 0.7 * most / c))
        (self.H, self.sigma, self.x), self.clock = new, self.clock + d
        return d, c

    def error(self):
        return self.game.nash_conv(self.x)


class Course:
    """The way of both players from the state (H, rho) on, step by step up to `limit` or an error of `stop`, as lists: clock, error
    (NashConv), h (all rotations, largest first), and used (which moves both players come to use, a mark to compare). In a step no
    share changes by more than twice `step`, and steps grow at most by `grow`. After `seconds` of the processor's time it gives up
    (TimeoutError).
    settled: the clock from which the used moves stay the same. high: the largest h on the way, to compare with `edge`, without the
    first ten passes, in which plays made from the sums alone still settle"""

    def __init__(self, game, H, rho, limit, stop=0.0, step=0.06, first=3.0, grow=1.5, seconds=math.inf):
        self.at, self.clock, self.error, self.h, self.used = Both(game, H, rho), [], [], [], []
        d, end = first, time.process_time() + seconds
        self._enter()
        while self.clock[-1] < limit and self.error[-1] > stop:
            if time.process_time() > end:
                raise TimeoutError(f"no end after {seconds:g} s, at clock {self.clock[-1]:.0f}")
            d, c = self.at.go(min(d, limit - self.clock[-1] + 1e-9), 2 * step)
            self._enter()
            d *= min(grow, step / max(c, 1e-12))
        self.settled = self.clock[max((i + 1 for i, u in enumerate(self.used) if u != self.used[-1]), default=0)]
        self.high = max(float(h.max(initial=0.0)) for c, h in zip(self.clock, self.h) if c >= min(10.0, self.clock[-1]))

    def _enter(self):
        game, b = self.at.game, self.at
        here = [(x > 0) & (game.reach(p, b.x)[side.info] > 0) for p, (side, x) in enumerate(zip(game.side, b.x))]
        self.clock.append(b.clock)
        self.error.append(b.error())
        self.h.append(turns(game, b.x, b.rho))
        self.used.append(b"".join(np.packbits(v[1:]).tobytes() for v in here))

    def reaches(self, lines, theta=None):
        """When the error is first at each of the lines, inf: not on this way. theta: the rule's prediction. Then the error that is
        left when the used moves are settled dies down no faster than the slowest rotation there, by the factor exp(-theta h^2) a pass"""
        clock, e = np.array(self.clock), np.maximum(self.error, 1e-300)
        slow = 0.0
        if theta is not None and len(self.h[-1]):
            slow = theta * self.h[-1][-1] ** 2
        out, start = [], np.interp(self.settled, clock, e)
        for line in np.atleast_1d(lines):
            k = np.flatnonzero(e <= line)
            t = math.inf
            if len(k) and k[0] == 0:
                t = 0.0
            elif len(k):                                         # between two points on a straight line of the two logarithms
                a, b, part = max(clock[k[0] - 1], 1.0), max(clock[k[0]], 1.0), math.log(e[k[0] - 1] / line) / math.log(e[k[0] - 1] / e[k[0]])
                t = a * (b / a) ** part
            if slow and t >= self.settled and start > line:
                t = max(t, self.settled + math.log(start / line) / slow)
            out.append(t)
        return np.array(out)
