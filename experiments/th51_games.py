"""Topic T51 of the theory branch: what a sampled run gains if it draws some cards more often than they come. No rule runs here.
Plan and result: topics/theory/side-1/T51.md in the docs repository, proofs: T51-proofs.md. Tests: th51_tests.py. Runs: th51_run.py. Reading: th51_read.py.

    dealt(game, q)                  the same game with the chances q at its draws and payoffs times p / q: plain sampling on it IS drawing by q with weights
    raw(game)                       q in proportion to p x (standard deviation of the payoffs below, everybody playing evenly): needs no solution
    Slope(game, sigma, rng)         .at(q, N): T2's forecast of the error after N visited nodes with normal luck, and what each card causes of it
    best(slope, N, where)           the q with the smallest forecast. where: "first" (the opening deal alone), "all" draws, "moves" (the opponent's moves, too)
    bound(slope, q, N)              the most that any other dealing can save
    built(kind, dial, rng)          a table game with cards of uneven stakes; kind: who sees the card

q is an array with one chance for each edge of the tree, like game.prob. What it holds at the players' moves is not used, except by Slope.
The forecast (T2): error = pull - free + price. Its slope: d error = trace(G dS), with S the second moments of what one traversal reports.
"""
import numpy as np

import th02_games as W
import th_games as G

KEEP = 0.1                                                       # so much of every draw stays as dealt: no weight above 10, at most 5.4% lost


# ------------------------------------------------------------------------------------------------ the rewritten game


def dealt(game, q, name="drawn"):
    """Chances q instead of p at every draw, and all payoffs below times p / q (change (b) of critique 3, P1: a full pass can't tell)"""
    luck = game.mover == 1
    if (q[luck & (game.prob > 0)] <= 0).any():
        raise ValueError("a branch that comes must be drawn")
    weight = W.down(game, np.where(luck & (game.prob > 0), game.prob / np.where(q > 0, q, 1.0), 1.0))
    nodes = game.nodes.copy()
    nodes["value"] *= weight
    return G.Game(nodes, game.child, np.where(luck, q, 0.0), game.owner, game.tags, name)


def even_out(game, w, keep=KEEP, p=None):
    """Chances in proportion to w at every node, but `keep` of each stays as in p (as dealt). Where all w are 0: p"""
    p = game.prob if p is None else p
    total = np.bincount(game.source, w, len(game.nodes))[game.source]
    q = np.where(total > 0, (1 - keep) * w / np.where(total > 0, total, 1.0) + keep * p, p)
    return q / np.maximum(np.bincount(game.source, q, len(game.nodes)), 1e-300)[game.source]


def opening(game):
    """Yes for the edges of draws that come before anybody has moved (a set with one move is no move)"""
    moved = np.zeros(len(game.nodes), bool)
    for _, _, e in game.floors:
        moved[game.child[e]] = moved[game.source[e]] | ((game.mover[e] >= 2) & (game.nodes["edges"][game.source[e]] > 1))
    return (game.mover == 1) & ~moved[game.source]


def raw(game, keep=KEEP):
    """What somebody without the solution can do: p x the standard deviation of the payoffs below, all moves alike"""
    chance = W.edges(game, game.uniform())
    m, s = W.up(game, chance, game.nodes["value"]), W.up(game, chance, game.nodes["value"] ** 2)
    return even_out(game, np.where(game.mover == 1, game.prob * np.sqrt(np.maximum(s - m ** 2, 0.0))[game.child], 0.0), keep)


# ------------------------------------------------------------------------------------------------ the slope of the forecast


class Slope:
    """The parts of the forecast that don't depend on q, for one game at one solution. The luck is drawn once and used for every q"""

    def __init__(self, game, sigma, rng, draws=600, lps=200, base=False):
        """base: a baseline that holds the solution's values, so that only the leads at the player's own decisions are luck (T2's call "esb")"""
        self.game, self.sigma = game, W.beyond(game, sigma)
        self.chance, self.x = W.edges(game, self.sigma), game.plans(self.sigma)
        self.z = [rng.normal(size=(side.n, draws)) for side in game.side]
        self.lps, self.V, self.right, self.used = lps, [], [], G._sorted(game, game.plans(sigma))[0]
        self.open = G.freedom(game, self.used) or [1, 1]         # has a player several perfect plans?
        end, worth = np.flatnonzero(game.nodes["kind"] == 0), W.up(game, self.chance, game.nodes["value"])
        for p, side in enumerate(game.side):                     # V: what a traversal reports on average once it is at a node, by sequence
            V, e = np.zeros((len(game.nodes), side.n)), game.back[p]
            if base:
                V[game.source[e], game.step[e]] = (1.0, -1.0)[p] * (worth[game.child[e]] - worth[game.source[e]])
            else:
                V[end, game.end_seq[p]] = (1.0, -1.0)[p] * game.end_value
            self.right.append(np.bincount(game.step[e], W.reaches(game, self.chance, p)[0][game.source[e]] * V[game.source[e], game.step[e]], side.n)
                              if base else game.gradient(p, self.x[1 - p]))
            for nodes, row, e in reversed(game.floors):
                f = np.where(game.mover[e] == 2 + p, 1.0, self.chance[e])
                np.add.at(V, nodes[row], f[:, None] * V[game.child[e]])
            self.V.append(V)
        self.moves = [self._worse(p) for p in (0, 1)]

    def _worse(self, p):
        """(D, reach, gap, g): a row of D for each worse move: how the most played move's lead over it depends on the payoffs reported"""
        side, s = self.game.side[p], self.sigma[p]
        after = np.eye(side.n)                                   # a row for each sequence: what the own play does from there on
        for _, q in side.levels:
            after[:, q] += after[:, side.above[q]] * s[q]
        lead = np.zeros(side.n, int)
        for k in range(side.m):
            at = slice(side.start[k], side.start[k] + side.count[k])
            lead[at] = side.start[k] + np.argmax(s[at])
        D, g = after[lead] - after, self.right[p]
        gap, reach = D @ g, self.x[p][side.above]
        keep = (gap > W.DUST * self.game.range) & (reach > 0) & (np.arange(side.n) > 0)
        return D[keep], reach[keep], gap[keep], g

    def reach(self, p, q):
        """(P^2 / Q at each node, Q): P what luck and the other do, Q the chance with which a traversal of p gets there. q may also hold other chances for the
        players' moves: those with which they are drawn in the opponent's traversals"""
        g = self.game
        P, Q = (W.down(g, np.where(g.mover == 2 + p, 1.0, c)) for c in (self.chance, q))
        return np.divide(P ** 2, Q, out=np.zeros(len(P)), where=Q > 0), Q

    def second(self, p, over):
        """The second moments of what one traversal reports, by pairs of sequences"""
        g, V = self.game, self.V[p]
        kind, own = g.nodes["kind"], g.mover == 2 + p
        w = np.where((kind == 0) | (kind == 2 + p), over, 0.0)
        w[g.child[own]] -= over[g.source[own]]
        return (V * w[:, None]).T @ V

    def matrix(self, p, S, T):
        """(player p's part of the forecast after T traversals, its slope by S)"""
        side, x = self.game.side[p], self.x[p]
        D, reach, gap, g = self.moves[p]
        val, vec = np.linalg.eigh(S / T)
        keep = val > val.max() * 1e-12
        z, vec, val = self.z[p], vec[:, keep], np.sqrt(val[keep])
        luck, back = (vec * val) @ (vec.T @ z), (vec / val) @ vec.T                     # the root that moves least with S, so that all q share their luck
        error, H = 0.0, np.zeros((side.n, side.n))
        for sign in (1, -1):                                     # each luck and its mirror image
            y = self.answers(side, g[:, None] + sign * luck) - x[:, None]
            error += float((y * (g[:, None] + sign * luck)).sum()) / z.shape[1] / 2
            H += sign * y @ z.T @ back / z.shape[1] / 2
        if self.lps and self.open[p]:
            y = self.freely(p, luck[:, :self.lps])
            error -= float((y * luck[:, :self.lps]).sum()) / self.lps
            H -= y @ z[:, :self.lps].T @ back / self.lps
        s = np.maximum(np.einsum("ij,ij->i", D @ S, D), 1e-300)
        tau, price = .64 * (T * gap ** 2 / s) ** .95, W.PRICE * reach / gap
        error += float((price * s / T * -np.expm1(-tau)).sum())
        H = (H + H.T) / 4 + (D * (price * (-np.expm1(-tau) - .95 * tau * np.exp(-tau)))[:, None]).T @ D
        return error, H / T

    @staticmethod
    def answers(side, g):
        """The best plan against each column of g. Of equally good moves the first"""
        u, v = side.values(g)
        y, rank = np.ones(u.shape), np.arange(side.n) - np.r_[0, np.repeat(side.start, side.count)]
        for k, q in side.levels:
            pick = np.zeros((k.stop - k.start, u.shape[1]), int)
            for j in range(rank[q].max(), -1, -1):
                rows = np.arange(q.start, q.stop)[rank[q] == j]
                pick[side.info[rows] - k.start] = np.where(u[rows] == v[side.info[rows]], j, pick[side.info[rows] - k.start])
            y[q] = (pick[side.info[q] - k.start] == rank[q][:, None]) * y[side.above[q]]
        return y

    def freely(self, p, luck):
        """The perfect plan that each luck favours most, less the own plan. 0 where it wins nothing"""
        game, side, x = self.game, self.game.side[p], self.x[p]
        H, M = G._optimal(game, p, self.used)
        n, N, open_ = side.n, H.shape[1], ~self.used[1 - p]
        low, high, one = np.r_[np.zeros(n), np.full(N - n, -np.inf)], np.r_[np.where(self.used[p], np.inf, 0.0), np.full(N - n, np.inf)], np.eye(1, H.shape[0])[0]
        out = np.zeros(luck.shape)
        for j, a in enumerate(luck.T):
            if not a.any():                                      # no luck at all: nothing to win by it
                continue
            y = G._program(np.r_[-a / abs(a).max(), np.zeros(N - n)], -M[open_], np.zeros(open_.sum()), H, one, low, high).x[:n] - x
            out[:, j] = y * (y @ a > 0)
        return out

    def at(self, q, N, who=(True, True)):
        """(forecast after N visited nodes, what each branch of each draw causes of it, the nodes that a pair of traversals visits below each branch,
        what a node more a pair costs). cause = - d error / d log q with as many traversals. who: whose part of the error counts"""
        g, both = self.game, [self.reach(p, q) for p in (0, 1)]
        cost = sum(Q.sum() for _, Q in both)
        error, whole, cause, work = 0.0, 0.0, np.zeros(len(g.child)), np.zeros(len(g.child))
        for p, (over, Q) in enumerate(both):
            if not who[p]:
                continue
            S = self.second(p, over)
            part, H = self.matrix(p, S, N / cost)
            error, whole = error + part, whole + float((H * S).sum())
            form = ((self.V[p] @ H) * self.V[p]).sum(1)          # trace(H M) at each node, M the second moments of what is reported from there
            t, tree = np.where(g.nodes["kind"] == 0, form, 0.0), np.ones(len(g.nodes))
            for nodes, row, e in reversed(g.floors):
                own, c = g.mover[e] == 2 + p, g.child[e]
                f = np.where(own, 1.0, self.chance[e] ** 2 / np.where(q[e] > 0, q[e], 1.0))
                t[nodes] = np.bincount(row, f * t[c] - own * form[c], len(nodes)) + np.where(g.nodes["kind"][nodes] == 2 + p, form[nodes], 0.0)
                tree[nodes] += np.bincount(row, np.where(own, 1.0, q[e]) * tree[c], len(nodes))
            e = np.flatnonzero((g.mover != 2 + p) & (q > 0))
            cause[e] += over[g.source[e]] * self.chance[e] ** 2 / q[e] * t[g.child[e]]
            work[e] += Q[g.source[e]] * q[e] * tree[g.child[e]]
        return error, np.maximum(cause, 0.0), work, whole / cost


def step(slope, q, N, mask, keep=KEEP, who=(True, True)):
    """(the forecast at q, a better q). At the best one cause = q x (a number for each draw) + rate x work. One step is exact if the luck of all cards adds up
    in one decision, and leaves a quarter of the way (in logarithms) if each card has decisions of its own (T51-proofs.md)"""
    g = slope.game
    error, cause, work, rate = slope.at(q, N, who)
    e = np.flatnonzero(mask & (q > 0))
    at, B, n = np.unique(g.source[e], return_inverse=True)[1], cause[e] * q[e], rate * work[e] / q[e]
    m = at.max() + 1
    least = np.full(m, np.inf)
    np.minimum.at(least, at, n)
    low, high = -least, np.bincount(at, np.sqrt(B), m) ** 2 + 1e-300                         # the level at which the chances add up to 1
    for _ in range(100):
        mid = (low + high) / 2
        big = np.bincount(at, np.sqrt(B / np.maximum(mid[at] + n, 1e-300)), m) > 1
        low, high = np.where(big, mid, low), np.where(big, high, mid)
    want = np.zeros(len(q))
    want[e] = np.sqrt(B / np.maximum(high[at] + n, 1e-300))
    return error, np.where(mask, even_out(g, want, keep, slope.chance), q)


def best(slope, N, where="all", rounds=5, keep=KEEP, who=(True, True), start=None):
    """(the best q met, the forecasts on the way, the first of them as dealt). where: "first" (the opening deal), "all" draws, "moves" (and the opponent's moves).
    A step that makes the forecast worse is taken back half way (in logarithms), up to `rounds` looks in all"""
    g = slope.game
    mask = {"first": opening(g), "all": g.mover == 1, "moves": g.mover > 0}[where]
    q, seen = slope.chance.copy() if start is None else start, []
    top, new = step(slope, q, N, mask, keep, who)
    seen.append(top)
    for _ in range(rounds):
        if abs(np.log(np.where(q > 0, new, 1) / np.where(q > 0, q, 1))).max() < 0.02:
            break
        error, after = step(slope, new, N, mask, keep, who)
        seen.append(error)
        if error < top:
            q, top, new = new, error, after
        else:
            new = even_out(g, np.sqrt(q * new), 0.0)
    return q, seen


def bound(slope, q, N, where="first"):
    """The most that any other chances at these draws can save, in visited nodes for the same error: the largest (part of the error a branch causes) / (part of
    the work it gets). A theorem for the opening deal, if no player has an open choice (T51-proofs.md, 2). (bound, the edge)"""
    g, (_, cause, work, _) = slope.game, slope.at(q, N)
    e = np.flatnonzero(opening(g) if where == "first" else g.mover == 1)
    e = e[g.source[e] == 0]                                      # the deal at the root
    if not len(e):
        return 1.0, -1
    r = cause[e] / cause[e].sum() / (work[e] / work[e].sum())
    return float(r.max()), int(e[r.argmax()])


# ------------------------------------------------------------------------------------------------ built games


def built(kind, dial, rng, cards=16, moves=3):
    """Chance deals one of `cards` cards, some more often than others. Each has a table of its own (normal numbers) times a stake. Both then move at once.
    kind: "nobody", "one" (player 0) or "both" see the card. dial: how uneven the stakes are (standard deviation of their logarithm)"""
    p = np.exp(0.7 * rng.normal(size=cards))
    p /= p.sum()
    stake = np.exp(dial * rng.normal(size=cards))
    stake /= p @ stake
    A = rng.normal(size=(cards, moves, moves)) * stake[:, None, None]

    def table(c):
        see = ((), ()) if kind == "nobody" else ((c,), ()) if kind == "one" else ((c,), (c,))
        return G.Decision(0, ("a", *see[0]), {i: G.Decision(1, ("b", *see[1]), {j: G.End(float(A[c, i, j])) for j in range(moves)}) for i in range(moves)})
    return G.Game.from_tree(G.Chance([(float(p[c]), table(c)) for c in range(cards)]), f"{kind}-{dial}"), p, stake
