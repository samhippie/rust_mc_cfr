"""T52: one round of betting with hands that win by rank, by luck or after a public card. Builds the games, counts rotations in several ways, finds the smallest spread.

    tree = betting(cap, size)          check or bet, then fold, call or raise, up to `cap` bets. size(path): the bet as a share of the pot, path such as "xb"
    game = poker(tree, u, weight)      hand i of player 0 meets hand j of player 1 with chance weight[i, j] and wins u[i, j] times the pot at a showdown
    c = count(game)                    solution, rotations from the coupling and from either player's set of best plans, margins, flags
    best_spread(K)                     largest over smallest rotation with the best regret sums

An end is ("end", pot, fixed): it pays player 0 pot * u + fixed. The builder of trees is that of critique 2 (batch-01/critique-2-scripts/common.py), rewritten.
"""
import sys
import warnings

import th_games as G

import numpy as np
from scipy.optimize import minimize

sys.setrecursionlimit(10000)

# ---------------------------------------------------------------- betting trees


def betting(cap, size, ante=1.0):
    def node(who, put, owed, k, checked, path):
        """put: what each has matched. owed: what the mover must add to go on"""
        kids = []
        if owed > 0:
            kids += [("end", 0.0, -put if who == 0 else put), ("end", put + owed, 0.0)]                       # fold, call
        else:
            kids.append(("end", put, 0.0) if checked else node(1 - who, put, 0.0, k, True, path + "x"))       # check
        if k < cap:
            kids.append(node(1 - who, put + owed, size(path + "b") * 2 * (put + owed), k + 1, False, path + "b"))
        return (who, kids)
    return node(0, ante, 0.0, 0, False, "")


def places(cap, path="", k=0):
    """the paths at which `betting` asks for a size, in a fixed order"""
    if k == cap:
        return []
    here = [path + "b"] + places(cap, path + "b", k + 1)
    return here + (["xb"] + places(cap, "xb", 1) if path == "" else [])


def fold_first(a=1, b=1, f=2, P=3):
    """fold (-a) or bet, fold (+b) or raise, fold (-f) or call (showdown for P)"""
    return (0, [("end", 0.0, -float(a)), (1, [("end", 0.0, float(b)), (0, [("end", 0.0, -float(f)), ("end", float(P), 0.0)])])])


def small_tree(bet=1.0):
    """check or bet, then fold or call, ante 1"""
    return (0, [("end", 1.0, 0.0), (1, [("end", 0.0, 1.0), ("end", 1.0 + bet, 0.0)])])


def poker(tree, u, weight, name="poker"):
    u, W = np.asarray(u, float), np.asarray(weight, float)
    R0, R1 = u.shape
    kinds, kids_of, pot, fixed, number, seen = [], [], [], [], [], [0, 0]

    def walk(t):
        k = len(kinds)
        end = t[0] == "end"
        kinds.append(0 if end else 2 + t[0])
        kids_of.append([]), pot.append(t[1] if end else 0.0), fixed.append(t[2] if end else 0.0), number.append(-1 if end else seen[t[0]])
        if not end:
            seen[t[0]] += 1
            for x in t[1]:
                kids_of[k].append(walk(x))
        return k
    walk(tree)
    m, kinds, num = len(kinds), np.array(kinds), np.array(number)
    pairs = np.argwhere(W > 0)
    D, edges = len(pairs), np.array([len(k) for k in kids_of])
    flat = np.array([x for k in kids_of for x in k], int)
    nodes = np.zeros(1 + D * m, G.NODE)
    nodes["info"] = G.NONE
    nodes[0] = (1, D, G.NONE, 0.0)
    at = 1 + m * np.arange(D)
    nodes["kind"][1:], nodes["edges"][1:] = np.tile(kinds, D), np.tile(edges, D)
    info = np.where(kinds[None] == 2, num[None] * R0 + pairs[:, :1], seen[0] * R0 + num[None] * R1 + pairs[:, 1:])
    nodes["info"][1:] = np.where(kinds[None] >= 2, info, G.NONE).ravel()
    nodes["value"][1:] = np.where(kinds[None] == 0, np.array(pot)[None] * u[pairs[:, 0], pairs[:, 1]][:, None] + np.array(fixed)[None], 0.0).ravel()
    child = np.r_[at, (at[:, None] + flat[None]).ravel()]
    prob = np.r_[W[pairs[:, 0], pairs[:, 1]] / W.sum(), np.zeros(D * len(flat))]
    owner = np.r_[np.zeros(seen[0] * R0, "u1"), np.ones(seen[1] * R1, "u1")]
    g = G.Game(nodes, child, prob, owner, None, name)
    g.hands, g.places = (R0, R1), tuple(seen)
    return g


def shares(game, s, p):
    """[place][hand] -> shares of the actions, for reading"""
    side, R = game.side[p], game.hands[p]
    out = {}
    for k in range(side.m):
        n = side.number[k] - (0 if p == 0 else game.places[0] * game.hands[0])
        out.setdefault(n // R, {})[n % R] = s.sigma[p][side.start[k]:side.start[k] + side.count[k]]
    return out


def deck(R, removal=1.0):
    """chance of each pair of ranks: 1 card a rank and nothing put back (removal 1), c cards a rank (1/c), independent hands (0)"""
    W = np.ones((R, R))
    W[np.diag_indices(R)] -= removal
    return W / W.sum()


def by_rank(a, b=None):
    a = np.asarray(a, float)
    return np.sign(a[:, None] - np.asarray(a if b is None else b, float)[None])


# ---------------------------------------------------------------- counting


def _numeric_rank(M, sizes):
    """(rank, smallest singular value that counts, largest that doesn't), every entry measured by the terms that cancel in it"""
    rows = np.maximum(sizes.max(1, keepdims=True), 1e-300)
    columns = np.maximum((sizes / rows).max(0, keepdims=True), 1e-300)
    h = np.linalg.svd(M / rows / columns, compute_uv=False)
    n = int((h > 1e-11).sum())
    return n, float(h[n - 1]) if n else 1.0, float(h[n]) if n < len(h) else 0.0


def coupling_rank(game, used):
    """as `freedom` of the toolkit with the repair of critique 2 (an entry is measured with its decision's average)"""
    sigma = [side.share(u.astype(float)) * u for u, side in zip(used, game.side)]
    K, size = G.coupling(game, game.plans(sigma)), abs(game.A).toarray()
    if not K.any():
        return 0, 1.0, 0.0
    for p, side in enumerate(game.side):
        u, v = side.values(size, sigma[p])
        u[1:] += np.repeat(v, side.count, axis=0)
        size = u[np.flatnonzero(used[p])[1:]].T
    return _numeric_rank(K, size)


def loose(game, used, p):
    """dimension of player p's set of best plans, from the equations a best plan must meet (plan rows, and equal worth of all actions the other
    uses, with that player's worths as unknowns). It never forms the coupling"""
    H, _ = G._optimal(game, p, used)
    n, H = game.side[p].n, H.tocsc()
    keep = np.r_[np.flatnonzero(used[p]), n + np.flatnonzero(np.diff(H.indptr)[n:])]
    M = H[:, keep].toarray()
    M /= np.maximum(abs(M).max(1, keepdims=True), 1e-300)
    M /= np.maximum(abs(M).max(0, keepdims=True), 1e-300)
    h = np.linalg.svd(M, compute_uv=False)
    k = int((h > 1e-11 * h[0]).sum())
    return len(keep) - k, float(h[k - 1] / h[0]), float(h[k] / h[0]) if k < len(h) else 0.0


def count(game, sides=True):
    """-> dictionary. `ok` is False, with a reason, if the count can't be trusted"""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        s = G.solve(game, inner=True)
    why = ["open action"] if any("could not be told" in str(w.message) for w in said) else []
    n, kept, dropped = coupling_rank(game, s.used)
    mixes = G._shares(game, s.used)
    out = dict(rotations=n, mixes=mixes, kept=kept, dropped=dropped, nash_conv=s.nash_conv / game.size, solution=s)
    if sides:
        free = [loose(game, s.used, p) for p in (0, 1)]
        out["sides"] = [m - f[0] for m, f in zip(mixes, free)]
        out["side_gap"] = [min(f[1] for f in free), max(f[2] for f in free)]
        why += ["sides differ"] if out["sides"] != [n, n] else []
    reach = [np.r_[0.0, np.repeat(game.reach(p, s.x), side.count)] for p, side in enumerate(game.side)]
    share = min(float(s.sigma[p][s.used[p]].min()) for p in (0, 1))
    here = [(reach[p] > 0) & s.used[p][side.above] & ~s.used[p] for p, side in enumerate(game.side)]
    loss = min((float((s.loss[p][h] / reach[p][h]).min()) for p, h in enumerate(here) if h.any()), default=1.0) / game.size
    out |= dict(least_share=share, least_loss=loss)
    why += ["no clear gap in the rank"] if kept < 1e-9 or dropped > 1e-12 else []
    why += ["share or loss near 0"] if share < 1e-9 or loss < 1e-11 else []
    why += ["not solved"] if s.nash_conv > 1e-12 * game.size else []
    out |= dict(ok=not why, why=why)
    return out


def own_card(game, s, tree):
    """cards on which both players mix in front of a fold: the number of hands i for which the sum of (fold payment x change of i's play for player 0 x change
    of i's play for player 1) isn't 0 for all changes on used actions. That's what taking a pair of equal cards out of the deck adds to the coupling"""
    R = game.hands[0]
    d = poker(tree, np.zeros((R, R)), np.eye(R))
    x = game.plans([side.share(u.astype(float)) * u for u, side in zip(s.used, game.side)])
    K = abs(G.coupling(d, x))
    hand = [side.number[side.info[np.flatnonzero(v > 0)[1:]]] % R for side, v in zip(d.side, x)]                # both have R hands, so the number of a set gives its hand
    return len({int(hand[0][a]) for a in np.flatnonzero(K.max(1) > 1e-12 * K.max())}) if K.any() else 0


# ---------------------------------------------------------------- the spread


def best_spread(game, s, n, rounds=(8, 40, 200), sums=None):
    """(smallest spread found, spread with equal row norms). Regret sums belong to a place with a hand, so all actions there share one factor. K has rank n.
    log(largest / smallest) is convex in the logs of the factors if K on the mixes is square and invertible (topic 30). Else this is a lowest value found"""
    x = s.x
    K = G.coupling(game, x)
    on = [np.flatnonzero(v > 0)[1:] for v in x]
    sets = [game.side[p].info[on[p]] for p in (0, 1)]
    keep = [np.flatnonzero(abs(K).max(1) > 1e-13 * abs(K).max()), np.flatnonzero(abs(K).max(0) > 1e-13 * abs(K).max())]
    K = K[np.ix_(*keep)]
    sets = [np.unique(q[k], return_inverse=True)[1] for q, k in zip(sets, keep)]
    U, h, Vt = np.linalg.svd(K, full_matrices=False)
    A, B = U[:, :n] * np.sqrt(h[:n]), Vt[:n].T * np.sqrt(h[:n])
    m = [q.max() + 1 for q in sets]

    def svd(z):
        P, Q = np.exp(z[:m[0]])[sets[0]][:, None] * A, np.exp(z[m[0]:])[sets[1]][:, None] * B
        q0, r0 = np.linalg.qr(P)
        q1, r1 = np.linalg.qr(Q)
        a, h, b = np.linalg.svd(r0 @ r1.T)
        return q0 @ a, h, q1 @ b.T

    def f(z, q):
        a, h, b = svd(z)
        l = np.log(np.maximum(h, 1e-300))
        up, down = q * (l - l[0]), -q * (l - l[-1])
        w = np.exp(up) / np.exp(up).sum() - np.exp(down) / np.exp(down).sum()
        g = np.r_[np.bincount(sets[0], (a * a) @ w, m[0]), np.bincount(sets[1], (b * b) @ w, m[1])]
        mean = z - z.mean()
        value = l[0] - l[-1] + (np.log(np.exp(up).sum()) + np.log(np.exp(down).sum())) / q
        return value + 1e-6 * mean @ mean, g + 2e-6 * mean
    z = np.r_[-np.log(np.sqrt(np.bincount(sets[0], (K * K).sum(1)))), np.zeros(m[1])]
    h = svd(z)[1]
    even = float(h[0] / h[-1])
    if n == 1:
        return 1.0, 1.0
    low = even
    for q in rounds:
        z = minimize(f, z, (q,), "L-BFGS-B", jac=True, options=dict(maxiter=150)).x
        h = svd(z)[1]
        low = min(low, float(h[0] / h[-1]))
    return low, even
