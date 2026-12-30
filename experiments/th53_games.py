"""Topic T53, the games: a base game with a signal put in front of it. Plan and result: topics/theory/side-2/T53.md in the docs repository.

    signalled(base, who, k, shift)     chance picks one of k signals, all alike, player `who` sees it, then the base game is played. shift: by signal and own last move, what is added to that player's payoffs
    save(game, twins, path)            the tree file for the sampler and the lab, and beside it the map (path + ".map"): each place's joint place, each node's twin
"""
from pathlib import Path

import numpy as np

import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/T53")
G.TREES = HOME / "trees"


def signalled(base, who, k, shift=None, name="signalled"):
    """(game, twins). twins = (joint place of each place, twin of each node)"""
    n, m = len(base.nodes), len(base.owner)
    kind, info = base.nodes["kind"], np.where(base.nodes["kind"] >= 2, base.nodes["info"], 0).astype(int)
    mine = base.owner == who
    number = np.where(mine, np.cumsum(mine) - 1, k * mine.sum() + np.cumsum(~mine) - 1)          # the informed player's places come first, signal by signal
    ends = np.flatnonzero(kind == 0)
    nodes = [np.array([(1, k, G.NONE, 0.0)], G.NODE)]
    for c in range(k):
        part = base.nodes.copy()
        new = np.where(mine[info], number[info] + c * mine.sum(), number[info])
        part["info"] = np.where(kind >= 2, new, G.NONE)
        if shift is not None:
            part["value"][ends] += (1 if who == 0 else -1) * shift[c][base.end_seq[who]]
        nodes.append(part)
    first = 1 + n * np.arange(k)
    owner = np.r_[np.full(k * mine.sum(), who), np.full((~mine).sum(), 1 - who)].astype("u1")
    game = G.Game(np.concatenate(nodes), np.concatenate([first, *(f + base.child for f in first)]), np.concatenate([np.full(k, 1 / k), *[base.prob] * k]), owner, None, name)
    joint = np.r_[np.tile(np.arange(mine.sum()), k), mine.sum() + np.arange((~mine).sum())]
    return game, (joint, np.r_[0, np.tile(1 + np.arange(n), k)])


def shifts(base, who, k, tilt, seed, place=None):
    """tilt x the spread of the base game's payoffs x normal numbers, one for each signal and own last move, their mean over the signals taken out. With a place (of the player's own numbering) only its moves count"""
    side = base.side[who]
    z = np.random.default_rng([seed, 53]).normal(size=(k, side.n))
    z -= z.mean(0)
    z[:, 0] = 0
    if place is not None:
        z[:, side.info != place] = 0
    return tilt * base.end_value.std() * z


def save(game, twins, path):
    game.save(path)
    np.concatenate(twins).astype("<u4").tofile(f"{path}.map")
    return path


def table(seed, cards, moves):
    """Each player is dealt one of `cards` cards, then both move once, unseen. Payoffs normal, chances of the cards uneven"""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(cards) * 3, 2)
    A = rng.normal(size=(cards, cards, moves, moves))
    D = G.Decision
    return G.Game.from_tree(G.Chance([(p[0][i] * p[1][j], D(0, i, {a: D(1, j, {b: G.End(A[i, j, a, b]) for b in range(moves)}) for a in range(moves)})) for i in range(cards) for j in range(cards)]), f"cards{cards}x{moves}-{seed}")


SHAPES = [(3, 1, 2), (3, 2, 1), (3, 2, 2), (4, 1, 1), (4, 1, 2), (4, 2, 1), (5, 1, 1), (5, 2, 1)]                     # ranks, raises, suits: all one-round Leduc of 60 to 600 nodes, as in T51's F3
SEED, STEP, LAST = dict(trial=1_039_010, test=1_030_000), 24, dict(trial=1_039_699, test=1_035_999)
DIALS, SIGNALS = (0.0, 0.03, 0.1, 0.3), 16


def plan(j):
    """Game j of 24: family, what names it, who sees the signal, whether it counts at one place only"""
    if j < 12:
        cards, moves, who = 3 + j % 3, 2 + j // 3 % 2, j // 6
        return f"cards{cards}x{moves}", who, (j % 3 + j // 3 + who) % 2 == 1
    return ("signal", "duel", "leduc")[(j - 12) // 4], j % 2, j // 2 % 2 == 1


def base(j, seed):
    family = plan(j)[0]
    if family.startswith("cards"):
        return table(seed, int(family[5]), int(family[7]))
    if family != "leduc":
        return G.Game.lab(f"{family}:seed={seed}")
    ranks, cap, suits = SHAPES[(seed // STEP + j) % len(SHAPES)]
    shape = f"leduc:rounds=1:ranks={ranks}:cap={cap}:suits={suits}"
    return G.Game.lab(f"{shape}:table={seed}" if np.random.default_rng([seed, 4]).random() < 0.5 else f"{shape}+skew:1:{seed}")


def one_place(g, x, who, seed):
    """By lot, one of the player's places with two moves or more that its own solution comes to with 0.1 or more and where the game can end without another move of the player's"""
    s = g.side[who]
    own = np.array([x.x[who][s.parent[i]] for i in range(s.m)])
    return int(np.random.default_rng([seed, 5]).choice(np.flatnonzero((own >= 0.1) & (s.count > 1) & np.isin(np.arange(s.m), s.info[g.end_seq[who]]))))


def signal_game(g, x, j, seed, k, tilt):
    """Game j with a signal of k values on the dial `tilt`"""
    _, who, one = plan(j)
    return signalled(g, who, k, shifts(g, who, k, tilt, seed, one_place(g, x, who, seed) if one else None), f"{g.name}+signal{k}:{tilt}")


# ------------------------------------------------------------------ three games whose signal is their own

OWN = {"hint": "a noisy hint of the other's rank", "types": "the player's type in a duel", "ranks": "the rank within a group of four neighbours"}


def own_names(half):
    s = dict(trial=1_039_800, test=1_036_900)[half]
    return dict(hint=f"leduc:rounds=1:ranks=5:cap=1:suits=1:table={s}:hint1=0.4", types=f"duel:seed={s + 1}:types=8:stages=1:actions=3", ranks=f"leduc:rounds=1:ranks=12:cap=1:suits=1+skew:1:{s + 2}")


def own_signal(kind, name):
    """(game, twins) as `signalled` gives them, for player 0. Joined, the player doesn't tell apart the hints, the types, or the ranks of a group"""
    g = G.Game.lab(name)
    kinds, edges, info = g.nodes["kind"], g.nodes["edges"].astype(int), g.nodes["info"].astype(int)
    first = np.cumsum(edges) - edges
    n = len(kinds)
    label = [None] * n                                           # what a node is but for the signal
    if kind == "hint":
        base = G.Game.lab(name.rpartition(":hint1")[0])
        f = np.cumsum(base.nodes["edges"].astype(int)) - base.nodes["edges"]
        todo = [(0, 0)]
        while todo:
            h, b = todo.pop()
            extra = kinds[h] == 1 and base.nodes["kind"][b] != 1
            label[h] = ("hint" if extra else "node", b)
            todo += [(int(g.child[first[h] + a]), b if extra else int(base.child[f[b] + a])) for a in range(edges[h])]
        place = {h: int(base.nodes["info"][label[h][1]]) for h in range(n) if kinds[h] == 2}
    else:
        deals = g.child[:edges[0]]
        number = {i: r for r, i in enumerate(dict.fromkeys(info[deals]))}                       # player 0 moves first, so its first place tells its type or rank
        second = info[g.child[first[deals]]]                                                    # and the other's first place, after player 0's first move, the other's
        place, label[0] = {}, "root"
        for d, h in enumerate(deals):
            mine = 0 if kind == "types" else number[info[h]] // 4
            for o in range((deals[d + 1] if d + 1 < len(deals) else n) - h):
                label[h + o] = (mine, second[d], o)
                if kinds[h + o] == 2:
                    place[h + o] = (mine, o)
    m = len(g.owner)
    of = [("other", i) for i in range(m)]
    for h, x in place.items():
        of[info[h]] = ("own", x)
    number = {x: j for j, x in enumerate(dict.fromkeys(of))}
    seen = {}
    twin = np.array([seen.setdefault(x, h) for h, x in enumerate(label)])
    return g, (np.array([number[x] for x in of]), twin)
