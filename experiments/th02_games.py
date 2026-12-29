"""Topic T2 of the theory branch: one game written in many ways, and what a sampled run's error should be, from the solution alone. No rule runs here.
Plan: topics/theory/batch-01/T2.md in the docs repository. Forecasts: th02_tell.py. Runs: th02_run.py. Reading: th02_read.py. Tests: th02_tests.py.

    ways(game, sigma, lot)          {name: (game, its solution)}: the same game as other trees. A full pass can't tell them apart (critique 3, P1)
    tell(game, sigma, call, T)      the error foretold after T traversals a player, in three parts: all of the luck's pull, the part of it that
                                    costs nothing, the price of the worse moves. Foretold: first - second + third
    rivals(game, sigma)             (noise sum, count, differences) of the wiki and of draft D
    visits(game, sigma, path)       nodes that one traversal of each player visits together
    floor_price(game, sigma)        what a floor at 0 costs: kappa at each decision on the played path (reading 5)
    first_bets(game, sigma, lot)    bets on the hidden cards, and the size at which luck first favours a losing move

Payoffs are in the game's own units, errors are NashConv: what both players together could win. sigma: strategies as in th_games. Where a player's own
plan doesn't go, `beyond` puts a best reply. Calls: "es" every move tried, no baseline; "esb" with a perfect one; "osb" one path (0.6 uniform), perfect one.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

import th_games as G

PRICE = 0.5646534                                                # what a worse move costs plain regret matching, times variance / gap (critique 5)
EXPLORE = 0.6                                                    # one path: how much of the own choice is uniform
DUST = 1e-7                                                      # payoffs of `duel` are single precision: differences up to this share of the range are none


# ------------------------------------------------------------------------------------------------ down and up a tree


def edges(game, sigma):
    """Each edge's chance: luck's, or the mover's under sigma"""
    p = game.prob.copy()
    for q in (0, 1):
        p[game.back[q]] = sigma[q][game.step[game.back[q]]]
    return p


def up(game, chance, ends):
    """Every node's mean of `ends` (a number at each node, read at the ends)"""
    v = np.where(game.nodes["kind"] == 0, ends, 0.0)
    for nodes, row, e in reversed(game.floors):
        v[nodes] = np.bincount(row, chance[e] * v[game.child[e]], len(nodes))
    return v


def down(game, factor):
    """Every node's product of `factor` along its edges"""
    w = np.ones(len(game.nodes))
    for _, _, e in game.floors:
        w[game.child[e]] = w[game.source[e]] * factor[e]
    return w


def reaches(game, chance, p, path=False):
    """(what luck and the other do, what p does, p's chance to be sampled there, the chance with which each edge is sampled) to get to each node"""
    mine = game.mover == 2 + p
    width = game.nodes["edges"][game.source]
    pick = np.where(mine, EXPLORE / width + (1 - EXPLORE) * chance if path else 1.0, chance)
    return down(game, np.where(mine, 1.0, chance)), down(game, np.where(mine, chance, 1.0)), down(game, np.where(mine, pick, 1.0)), pick


def visits(game, sigma, path=False):
    chance = edges(game, sigma)
    return sum(float(other @ tried) for other, _, tried, _ in (reaches(game, chance, p, path) for p in (0, 1)))


# ------------------------------------------------------------------------------------------------ the forecast


def moves_part(game, sigma, call):
    """Per worse move: (own reach, square, gap). A traversal reports how much the best move is ahead of it there: gap is the mean, square the mean square"""
    chance, sign, path, base = edges(game, sigma), (1.0, -1.0), call[0] == "o", call[-1] == "b"
    worth, out = up(game, chance, game.nodes["value"]), []
    step = worth[game.child] - worth[game.source]
    for p in (0, 1):
        other, own, tried, pick = reaches(game, chance, p, path)
        side, var, e = game.side[p], np.zeros(len(worth)), game.back[p]
        if not base:                                             # with a perfect baseline nothing below a move is left to chance
            for nodes, row, f in reversed(game.floors):
                w = np.where(game.mover[f] == 2 + p, chance[f] ** 2, chance[f])
                new = np.where(game.mover[f] == 2 + p, 0.0, step[f] ** 2)
                var[nodes] = np.bincount(row, w * (var[game.child[f]] + new), len(nodes))
        # the best move of each place: the most played one
        best = np.zeros(side.m, int)
        order = np.lexsort((sigma[p][1:], side.info[1:]))
        best[side.info[1:][order]] = 1 + order                   # the last of each set in rising order
        first = np.cumsum(game.nodes["edges"].astype(int)) - game.nodes["edges"]
        nodes, seq = game.source[e], game.step[e]
        lead = first[nodes] + best[side.info[seq]] - side.start[side.info[seq]]
        d = (worth[game.child[lead]] - worth[game.child[e]]) * sign[p]
        gap = np.bincount(seq, other[nodes] * d, side.n)
        square = np.bincount(seq, other[nodes] / tried[nodes] * (var[game.child[lead]] / pick[lead] + var[game.child[e]] / pick[e] + d ** 2) * (e != lead), side.n)
        reach = side.plan(sigma[p])[side.above]
        keep = (square > 0) & (gap > 0)
        out.append((reach[keep], square[keep], gap[keep]))
    return tuple(np.concatenate(v) for v in zip(*out))


def beyond(game, sigma):
    """sigma with a best reply at the places where the player's own plan doesn't go. A run learns there, too: its regrets don't ask for its own reach"""
    x, out = game.plans(sigma), []
    for p, side in enumerate(game.side):
        off = np.r_[False, np.repeat(x[p][side.parent] < 1e-9, side.count)]
        out.append(np.where(off, game.best_response(p, x)[1], sigma[p]))
    return out


def sampled(game, sigma, call, T, draws, rng):
    """Per player (what T traversals report on average for each of its sequences, a column a draw; a column for what is right), both at rest at sigma"""
    chance, path, base = edges(game, sigma), call[0] == "o", call[-1] == "b"
    worth, x, out = up(game, chance, game.nodes["value"]), game.plans(sigma), []
    rank = np.arange(len(game.child)) - (np.cumsum(game.nodes["edges"].astype(int)) - game.nodes["edges"])[game.source]
    end = np.flatnonzero(game.nodes["kind"] == 0)
    for p, sign in ((0, 1.0), (1, -1.0)):
        other, _, tried, pick = reaches(game, chance, p, path)
        side, count = game.side[p], np.zeros((len(worth), draws), np.int64)
        count[0] = T
        for nodes, _, e in game.floors:
            whole = np.zeros(len(e), bool) if path else game.mover[e] == 2 + p
            count[game.child[e[whole]]] = count[game.source[e[whole]]]
            left, mass = count[nodes], np.ones(len(nodes))
            place = np.zeros(len(worth), int)
            place[nodes] = np.arange(len(nodes))
            for k in range(int(rank[e].max()) + 1):              # one move after the other: how many of those left take it
                f = e[(rank[e] == k) & ~whole]
                i = place[game.source[f]]
                last = rank[f] == game.nodes["edges"][game.source[f]] - 1
                share = np.where(last, 1.0, np.clip(pick[f] / np.maximum(mass[i], 1e-300), 0.0, 1.0))
                got = rng.binomial(left[i], share[:, None])
                count[game.child[f]], left[i], mass[i] = got, left[i] - got, mass[i] - pick[f]
        if base:
            e = game.back[p]
            at, seq, pay = game.source[e], game.step[e], sign * (worth[game.child[e]] - worth[game.source[e]])
            right = np.bincount(seq, other[at] * pay, side.n)
        else:
            at, seq, pay = end, game.end_seq[p], sign * game.end_value
            right = game.gradient(p, x[1 - p])
        out.append((sp.csr_matrix((pay / tried[at] / T, (seq, np.arange(len(at)))), shape=(side.n, len(at))) @ count[at].astype(float), right))
    return out


def pulls(game, sigma, call, T, draws, rng, fixed=(False, False)):
    """(what best answers win that trust T traversals' payoffs, what of it the luckiest perfect plan wins), over sigma, both players together.
    Where perfect play leaves a choice open, following the luck costs nothing. fixed: the player has one perfect plan only"""
    x, all_of_it, free = game.plans(sigma), 0.0, 0.0
    used, _, _ = G._sorted(game, x)
    for p, (g, right) in enumerate(sampled(game, sigma, call, T, draws, rng)):
        all_of_it += float((game.side[p].values(g)[0][0] - x[p] @ g).mean())
        luck = g - right[:, None]
        if fixed[p] or abs(luck[used[p]]).max(initial=0) <= DUST * abs(g).max():
            continue
        H, M = G._optimal(game, p, used)
        n, N, open_ = game.side[p].n, H.shape[1], ~used[1 - p]
        low, high, one = np.r_[np.zeros(n), np.full(N - n, -np.inf)], np.r_[np.where(used[p], np.inf, 0.0), np.full(N - n, np.inf)], np.eye(1, H.shape[0])[0]
        for z in luck.T:
            size = abs(z).max()
            free += max(0.0, -G._program(np.r_[-z / size, np.zeros(N - n)], -M[open_], np.zeros(open_.sum()), H, one, low, high).fun * size - x[p] @ z) / draws
    return all_of_it, free


def tell(game, sigma, call, T, draws=32, rng=None, fixed=(False, False)):
    """The forecast's parts: (all of the pull, its free part, price of the worse moves). Foretold is the first less the second plus the third"""
    sigma = beyond(game, sigma)
    reach, square, gap = moves_part(game, sigma, call)
    paid = 1 - np.exp(-0.64 * (T * gap ** 2 / square) ** 0.95)   # the share of its price that a move has cost by now (draft C, one decision simulated)
    return *pulls(game, sigma, call, T, draws, rng or np.random.default_rng(0), fixed), float(reach @ (PRICE / T * square / gap * paid))


# ------------------------------------------------------------------------------------------------ the rivals


def rivals(game, sigma):
    """Sums over all places with a choice of the root of the chance to be there: times the spread of the final payoff given place and move (the wiki's
    noise sum, in payoffs); alone (the count); times the spread of the advantage that a traversal reports (draft D)"""
    chance = edges(game, sigma)
    mean, second, sums = up(game, chance, game.nodes["value"]), up(game, chance, game.nodes["value"] ** 2), np.zeros(3)
    for p in (0, 1):
        other, var, side, e = reaches(game, chance, p)[0], np.zeros(len(mean)), game.side[p], game.back[p]
        for nodes, row, f in reversed(game.floors):
            own = game.mover[f] == 2 + p
            var[nodes] = np.bincount(row, np.where(own, chance[f] ** 2, chance[f]) * (var[game.child[f]] + np.where(own, 0.0, (mean[game.child[f]] - mean[game.source[f]]) ** 2)), len(nodes))
        at, to, seq, q = game.source[e], game.child[e], game.step[e], chance[e]
        add = lambda w: np.bincount(seq, other[at] * w, side.n)[1:]
        weight = np.maximum(add(np.ones(len(e))), 1e-300)
        spread = lambda m, s: np.sqrt(np.maximum(add(s) / weight - (add(m) / weight) ** 2, 0.0))
        d = mean[to] - mean[at]
        there = np.sqrt(weight) / np.repeat(side.count, side.count) * (np.repeat(side.count, side.count) > 1) * (weight > 1e-200)
        sums += [there @ spread(mean[to], second[to]), there.sum(), there @ spread(d, d ** 2 + (1 - 2 * q) * var[to] + var[at])]
    return tuple(map(float, sums))


# ------------------------------------------------------------------------------------------------ the same game as another tree


def unpack(game):
    """The tree as nested tuples: a number, ("c", chances, children) or (player, (number of the set,), children)"""
    kind, count, info, value = (game.nodes[c].tolist() for c in ("kind", "edges", "info", "value"))
    first, child, prob = (np.cumsum(game.nodes["edges"].astype(int)) - game.nodes["edges"]).tolist(), game.child.tolist(), game.prob.tolist()

    def go(h):
        kids = [go(c) for c in child[first[h]:first[h] + count[h]]]
        return value[h] if not kind[h] else ("c", tuple(prob[first[h]:first[h] + count[h]]), kids) if kind[h] == 1 else (kind[h] - 2, (info[h],), kids)
    return go(0)


def pack(x, name):
    nodes, child, prob, number, owner = [], [], [], {}, []

    def go(x):
        here = len(nodes)
        if isinstance(x, float):
            nodes.append((0, 0, G.NONE, x))
            return here
        who, what, kids = x
        k = G.NONE if who == "c" else number.setdefault((who, what), len(number))
        if len(number) > len(owner):
            owner.append(who)
        nodes.append((1 if who == "c" else 2 + who, len(kids), k, 0.0))
        at = len(child)
        child.extend([0] * len(kids))
        prob.extend(what if who == "c" else [0.0] * len(kids))
        for j, kid in enumerate(kids):
            child[at + j] = go(kid)
        return here
    go(x)
    return G.Game(np.array(nodes, G.NODE), np.array(child), np.array(prob, float), np.array(owner, "u1"), None, name, [key for _, key in number])


def lift(new, old, sigma):
    """The old solution on the new tree: the same play at every copy of a place, all moves alike at the places that are new"""
    out = []
    for p, side in enumerate(new.side):
        at, s = {n: k for k, n in enumerate(old.side[p].keys)}, side.uniform.copy()
        for k, key in enumerate(side.keys):
            if key[0] in at:
                j = old.side[p].start[at[key[0]]]
                s[side.start[k]:side.start[k] + side.count[k]] = sigma[p][j:j + side.count[k]]
        out.append(s)
    return out


def label(x, player, tag):
    """`player` knows `tag`, too"""
    return x if isinstance(x, float) else (x[0], x[1] + (tag,) if x[0] == player else x[1], [label(k, player, tag) for k in x[2]])


def signal(x, player, chances):
    """A draw that only `player` sees and that means nothing"""
    return ("c", tuple(chances), [label(x, player, j) for j in range(len(chances))])


def word(x, player, m, heard):
    """At the start `player` chooses one of m words that change nothing"""
    kids = [label(x, player, j) for j in range(m)]
    return (player, ("word",), [label(k, 1 - player, j) for j, k in enumerate(kids)] if heard else kids)


def thrice(x, m=3, waiting=(0, 1)):
    """The first move of each player's first choice comes m times, in a decision of its own that the other doesn't see"""
    if isinstance(x, float):
        return x
    who, what, kids = x
    if who == "c" or who not in waiting or len(kids) < 2:
        return who, what, [thrice(k, m, waiting) for k in kids]
    kids = [thrice(k, m, tuple(p for p in waiting if p != who)) for k in kids]
    return who, what, [(who, ("which", *what), [label(kids[0], who, j) for j in range(m)]), *kids[1:]]


def shift(game, what, rng):
    """An amount for each end that no full pass sees: normal numbers, one for each outcome of
    presents   draws before anybody has chosen (known to both players or not, they are the same for every move)
    luck       draws after a choice, with mean 0 at each such draw
    bets       (move, hidden history) at the first choice on the way, mean 0 for the mover, as long as nobody has chosen before
    None if the tree has no such thing"""
    kind, wide = game.nodes["kind"], game.nodes["edges"] > 1
    chosen = down(game, np.where((game.mover >= 2) & wide[game.source], 0.0, 1.0)) == 0
    luck = down(game, np.where(game.mover == 1, game.prob, 1.0))
    add, z = np.zeros(len(game.child)), rng.normal(size=len(game.child))
    if what == "bets":
        for p in (0, 1):
            e = game.back[p]
            at, seq = game.source[e], game.step[e]
            late = np.bincount(game.side[p].info[seq], chosen[at], game.side[p].m)[game.side[p].info[seq]] > 0
            e, at, seq = (v[~late & wide[at]] for v in (e, at, seq))
            total = np.bincount(seq, luck[at], game.side[p].n)
            add[e] = z[e] - (np.bincount(seq, luck[at] * z[e], game.side[p].n) / np.where(total > 0, total, 1.0))[seq]
    else:
        e = np.flatnonzero((game.mover == 1) & wide[game.source] & (chosen[game.source] == (what == "luck")))
        add[e] = z[e] - np.bincount(game.source[e], game.prob[e] * z[e], len(kind))[game.source[e]]
    if abs(add).max() < 1e-9:
        return None
    out = np.zeros(len(kind))
    for _, _, e in game.floors:
        out[game.child[e]] = out[game.source[e]] + add[e]
    return np.where(kind == 0, out, 0.0)


def shifted(game, amount, name):
    nodes = game.nodes.copy()
    nodes["value"] += amount
    return G.Game(nodes, game.child, game.prob, game.owner, game.tags, name)


def ways(game, sigma, lot, sizes=(3, 10, 30)):
    """{name: (game, solution)}. `presents 3`: as large as makes the noise sum three times what it was"""
    x, start = unpack(game), rivals(game, sigma)[0]
    out = {"as it is": (game, sigma)}
    for k, what in enumerate(("presents", "luck", "bets")):
        z = shift(game, what, np.random.default_rng([lot, k]))
        if z is None:
            continue
        if rivals(shifted(game, 1e6 * game.range * z, ""), sigma)[0] < 1e3 * start:      # everybody sees them: they are no noise for the noise sum
            continue
        for size in sizes:
            low, high = 0.0, 1.0
            while rivals(shifted(game, high * z, ""), sigma)[0] < size * start:
                low, high = high, 2 * high
            for _ in range(30):
                mid = (low + high) / 2
                low, high = (mid, high) if rivals(shifted(game, mid * z, ""), sigma)[0] < size * start else (low, mid)
            out[f"{what} {size}"] = shifted(game, high * z, f"{what} {size}"), sigma
    three = (0.6, 0.3, 0.1)
    for name, y in (("a signal", signal(x, 1, (0.5, 0.5))), ("two signals", signal(signal(x, 0, three), 1, three)),
                    ("a word", word(x, 0, 3, False)), ("a word heard", word(x, 0, 3, True)), ("a move thrice", thrice(x))):
        new = pack(y, name)
        out[name] = new, lift(new, game, sigma)
    return out


# ------------------------------------------------------------------------------------------------ what a floor costs


def resting(xi, p):
    """The mean of W at rest, W <- max(W - xi, 0), xi with chances p and a mean above 0 (reading 5: kappa = 2 q E[xi] E[W])"""
    if xi.min() >= 0:
        return 0.0
    d, v = p @ xi, p @ (xi - p @ xi) ** 2
    if d / np.sqrt(v) < 0.02:
        return (v + d * d) / (2 * d)
    top = 7 * v / d - 2 * xi.min()
    n = int(min(6000, max(400, top / (np.sqrt(v) / 12))))
    step, grid, rows, cols, vals = top / n, np.arange(n + 1) * top / n, [], [], []
    for x, q in zip(xi, p):
        to = np.clip(grid - x, 0, top) / step
        low = np.minimum(to.astype(int), n - 1)
        rows += [low, low + 1]
        cols += [np.arange(n + 1)] * 2
        vals += [q * (1 - to + low), q * (to - low)]
    M = (sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1)) - sp.identity(n + 1)).tolil()
    M[0, :] = 1.0                                                # the balance equations, the first replaced by "sums to 1"
    return float(spsolve(M.tocsc(), np.eye(1, n + 1)[0]) @ grid)


def on_the_path(game, sigma):
    """For each decision that a player's own play reaches: (player, place, chance to be there, the histories' shares of it, xi by worse move and history).
    xi: how much better the played move is than the other one in this hidden history, with the best play afterwards against the other's strategy"""
    x = game.plans(sigma)
    for p, sign in ((0, 1.0), (1, -1.0)):
        both = [None, None]
        both[p], both[1 - p] = game.best_response(p, x)[1], sigma[1 - p]
        chance, side = edges(game, both), game.side[p]
        worth, other = sign * up(game, chance, game.nodes["value"]), reaches(game, chance, p)[0]
        e = game.back[p][::-1]
        seq = game.step[e]
        for k in np.flatnonzero((side.count > 1) & (x[p][side.parent] > 0.5)):
            by = [e[seq == side.start[k] + j] for j in range(side.count[k])]
            w = other[game.source[by[0]]]
            on = w > 1e-12 * w.sum()
            if on.any():
                best = int(np.argmax(sigma[p][side.start[k]:side.start[k] + side.count[k]]))
                yield p, k, w.sum(), w[on] / w.sum(), [(worth[game.child[by[best]]] - worth[game.child[f]])[on] for j, f in enumerate(by) if j != best]


def floor_price(game, sigma):
    """Per decision on the played path the sum of kappa over the worse moves. CFR+ that draws every move against exact baselines then has the error
    2/3 * sum over decisions of sqrt(kappa / T) after T traversals a player, if the solution is pure on the path (reading 5)"""
    out = []
    for _, _, q, w, xi in on_the_path(game, sigma):
        out.append(sum(2 * q * (w @ d) * resting(d, w) for d in map(lambda d: np.where(abs(d) < DUST * game.range, 0.0, d), xi) if w @ d > 0))
    return np.array(out)


def first_bets(game, sigma, lot):
    """(amount for each end, edge): bets as in `shift`, and the size from which on luck sometimes favours a losing move of the played path that it never
    favoured before. None without bets, or if luck favours one already"""
    z = shift(game, "bets", np.random.default_rng([lot, 2]))
    if z is None or floor_price(game, sigma).sum() > 0:
        return None
    both = [list(on_the_path(g, sigma)) for g in (game, shifted(game, z, "bets"))]
    size = np.inf
    for a, b in zip(*both):
        for d, moved in zip(a[4], b[4]):
            slope = moved - d
            falls = slope < -DUST * game.range
            size = min(size, (d[falls] / -slope[falls]).min(initial=np.inf))
    return (z, float(size)) if 1e-9 < size < np.inf else None
