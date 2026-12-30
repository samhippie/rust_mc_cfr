"""T50, dealt or chosen: the twins. One base game, in which player 0 (the hider) holds a secret that player 1 (the seeker) doesn't see.

    net(kids)                  a base game: kids[s] is the tree after secret s, PRICES TAKEN OFF, so that every used secret is worth 0 to the hider at
                               the solution. Trees are nested tuples: ("end", payoff) | (0 or 1, key, [tree, ...]) | ("chance", [(prob, tree), ...])
    dear(kids, p, M)           all payoffs of secret 0 times M, its share divided by M. The later play and the beliefs at the solution stay
    twin(kids, p, how)         how = "dealt": chance deals the secret with shares p. "chosen": the hider picks it. "split": the hider first says
                               whether it takes secret 0, then which of the others (the same game as "chosen", written with one decision more)

    stash(seed, m)             matrix-like: 4 secrets with 2 moves each, the seeker looks at one of 5 places without seeing anything. m = 0..3 pinned mixes
    bet(seed, corner)          real later play: 4 units, the seeker is dealt one of 4 hands, one betting round. corner: m = 3, else 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import th_games as G


# ------------------------------------------------------------------ twins

def scaled(t, f):
    if t[0] == "end":
        return ("end", t[1] * f)
    if t[0] == "chance":
        return ("chance", [(q, scaled(x, f)) for q, x in t[1]])
    return (t[0], t[1], [scaled(x, f) for x in t[2]])


def shifted(t, c):
    if t[0] == "end":
        return ("end", t[1] - c)
    if t[0] == "chance":
        return ("chance", [(q, shifted(x, c)) for q, x in t[1]])
    return (t[0], t[1], [shifted(x, c) for x in t[2]])


def dear(kids, p, M):
    q = np.r_[p[0] / M, p[1:]]
    return [scaled(kids[0], M)] + list(kids[1:]), q / q.sum()


def grow(t):
    if t[0] == "end":
        return G.End(float(t[1]))
    if t[0] == "chance":
        return G.Chance([(q, grow(x)) for q, x in t[1]])
    return G.Decision(t[0], t[1], {j: grow(x) for j, x in enumerate(t[2])})


def twin(kids, p, how, name="twin"):
    below = [grow(t) for t in kids]
    if how == "dealt":
        root = G.Chance([(float(q), x) for q, x in zip(p, below)])
    elif how == "chosen":
        root = G.Decision(0, "pick", dict(enumerate(below)))
    else:
        root = G.Decision(0, "rare or not", {0: below[0], 1: G.Decision(0, "which", dict(enumerate(below[1:], 1)))})
    return G.Game.from_tree(root, name)


def rank(game, used):
    """rotations: the rank of the coupling on the used actions, every entry measured by all terms that cancel in it (critique 2's repair)"""
    sigma = [side.share(u.astype(float)) * u for u, side in zip(used, game.side)]
    K, size = G.coupling(game, game.plans(sigma)), abs(game.A).toarray()
    if not K.any():
        return 0
    for p, side in enumerate(game.side):
        u, v = side.values(size, sigma[p])
        u[1:] += np.repeat(v, side.count, axis=0)
        size = u[np.flatnonzero(used[p])[1:]].T
    rows = np.maximum(size.max(1, keepdims=True), 1e-300)
    columns = np.maximum((size / rows).max(0, keepdims=True), 1e-300)
    return int((np.linalg.svd(K / rows / columns, compute_uv=False) > 1e-11).sum())


# ------------------------------------------------------------------ builder 1: matrix-like

def stash(seed, m, n=4, k=5):
    """-> (kids, p, y). Rows (secret s, move i), columns the k places. Net payoffs d[s, i] with d y = 0 for all rows (the seeker's mix y makes every row
    worth 0) and sum p[s] r[s, i] d[s, i] = 0 (the hider's mix makes every column worth 0). The two rows of a secret differ within a space of
    k - 1 - m dimensions, the same for all secrets. All rows and columns are used. The tree is the same for every m."""
    rng = np.random.default_rng([seed, 50])
    p, r, y = rng.dirichlet(np.full(n, 4.0)), rng.dirichlet(np.full(2, 4.0), n), rng.dirichlet(np.full(k, 4.0))
    base = np.linalg.svd(y[None])[2][1:]                                    # k - 1 directions at right angles to y
    base = np.linalg.qr(rng.normal(size=(k - 1, k - 1)))[0] @ base
    inner = rng.normal(size=(n, k - 1))
    mean = rng.normal(size=(n, k - 1))
    inner[:, k - 1 - m:] = 0                                                 # within a secret: only the first k - 1 - m directions
    mean -= p @ mean / (p @ p) * p[:, None]                                  # sum p mean = 0
    d = np.array([[mean[s] + r[s, 1] * inner[s], mean[s] - r[s, 0] * inner[s]] for s in range(n)]) @ base
    d /= d.max() - d.min()
    kids = [(0, ("move", s), [(1, "look", [("end", x) for x in d[s, i]]) for i in range(2)]) for s in range(n)]
    return kids, p, y


# ------------------------------------------------------------------ builder 2: a unit is sent, the other side holds a hand, one betting round

def units(u, r, ante=1.0, bet=2.0):
    """kids[s]: the seeker is dealt hand o with chance r[o]. Hider: check or bet. After a check the seeker checks or bets, after a bet it folds or calls,
    after check and bet the hider folds or calls. A showdown pays the hider u[s, o] times what each has put in (u: how the unit fares against the hand)"""
    def play(s, o):
        end = lambda x: ("end", x)
        called = (1, (o, "after bet"), [end(ante), end((ante + bet) * u[s, o])])
        checked = (1, (o, "after check"), [end(ante * u[s, o]), (0, (s, "after check, bet"), [end(-ante), end((ante + bet) * u[s, o])])])
        return (0, (s, "first"), [checked, called])
    return [("chance", [(r[o], play(s, o)) for o in range(len(r))]) for s in range(len(u))]


def worths(game, s, n):
    """what each secret is worth to the hider in the dealt twin against the seeker's plan s.x[1], best play afterwards. Units: the secret being there"""
    v = game.values(0, s.x)[1]
    first = [game.side[0].keys.index((k, "first")) for k in range(n)]
    return v[first]


def bet(seed, corner, n=4, hands=5, least=0.05, tries=400, turns=2):
    """-> (kids, p, y = None), prices taken off so that every unit is worth 0. Drawn again until the solution uses all units (each at least `least`)
    and the chosen twin has at least `turns` rotations (with one alone there is no spread)"""
    rng = np.random.default_rng([seed, 51])
    for _ in range(tries):
        u, r = rng.uniform(-1, 1, (n, hands)), rng.dirichlet(np.full(hands, 4.0))
        p = rng.dirichlet(np.full(n, 4.0))
        kids = units(u, r)
        if p.min() < least:
            continue
        g = twin(kids, p, "dealt")
        s = G.solve(g, inner=True)
        c = worths(g, s, n) / p
        if corner:                                                           # another price near by: the right pick jumps to a corner
            c = c + 0.3 * rng.normal(size=n)
            g = twin([shifted(t, x) for t, x in zip(kids, c)], p, "chosen")
            s = G.solve(g)
            p = s.sigma[0][[g.side[0].find("pick", k) for k in range(n)]]
            if p.min() < least:
                continue
            c = c + s.value
        kids = [shifted(t, x) for t, x in zip(kids, c)]
        g = twin(kids, p, "chosen")
        if rank(g, G.solve(g, inner=True).used) < turns:
            continue
        low, high = twin(kids, p, "dealt").low, twin(kids, p, "dealt").high
        return [scaled(t, 1 / (high - low)) for t in kids], p, None
    return None


def counts(kids, p):
    """(rotations if dealt, if chosen, pinned mixes m, pinned mixes m2 of the pick among the secrets other than secret 0). By Theorem 2 of critique 2 the
    pick's pinned mixes are the rotations lost when chance makes it"""
    dealt, chosen = twin(kids, p, "dealt"), twin(kids, p, "chosen")
    part = G.Game.from_tree(G.Decision(0, "rare or not", {0: grow(kids[0]), 1: G.Chance([(float(q), grow(t)) for q, t in zip(p[1:] / p[1:].sum(), kids[1:])])}))
    a, b, c = (rank(g, G.solve(g, inner=True).used) if all(side.m for side in g.side) else 0 for g in (dealt, chosen, part))
    return a, b, b - a, b - c
