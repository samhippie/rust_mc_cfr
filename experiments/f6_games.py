"""Games of follow-up F6 (topics/theory/side-2/F6.md): easy games whose solutions are known, and small changes of them.

    e = easy("both", seed)            # a table, range 1, two strong rotations. "both": both players free (2, 2), "one": player 1 free (2, 0), "none": one solution
    g = changed(e, "noise", size)     # the changed game (th_games.Game). size 0: the easy game in the same tree
KINDS says for each kind which easy games it is made on. SIZE: the largest change of a payoff over the payoff range, or the chance of the rare card.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/F6")
USED = {"both": (5, 5), "one": (5, 3), "none": (3, 3)}                       # moves that solutions use. Rank of the coupling 2, so freedom (2, 2), (2, 0), (0, 0)
STRONG = (1.0, 0.5)                                                         # the easy game's rotations before scaling
EXTRA, LOSS = 2, (0.2, 0.5)                                                 # losing moves a player, and what they lose against the solution in the middle
KINDS = {
    "noise": ("both", "one", "none"),                                       # every payoff
    "price": ("both", "one"),                                               # one move that solutions use costs its owner `size` (player 1, who is free in "one")
    "twist": ("both",),                                                     # a weak rotation between the two free sides, still at the solution in the middle: nothing to slide
    "unused": ("both", "one"),                                              # payoffs of moves that no solution uses
    "seen-1": ("both", "one"),                                              # a rare card with a table of its own, seen by player 1 alone
    "seen-2": ("both", "one"),                                              # by player 2 alone
    "seen-both": ("both",),                                                 # by both
    "apart": ("both",),                                                     # an open coin: heads the easy table, tails one in which all payoffs are 0 but for the change
}


def easy(kind, seed):
    """dict: A (range 1), x, y (a solution, all used moves above 0), used (pair of masks), D (pair: orthonormal free directions, columns)"""
    rng = np.random.default_rng([seed, 6])
    n = USED[kind]
    share = [0.5 / k + 0.5 * rng.dirichlet(np.ones(k)) for k in n]
    turn = []
    for x in share:
        q, _ = np.linalg.qr(np.c_[np.ones(len(x)), x, rng.standard_normal((len(x), len(x) - 1))][:, [1] + list(range(2, len(x) + 1))])
        turn.append(q[:, 1:])                                               # at right angles to the solution
    core = (turn[0][:, :2] * STRONG) @ turn[1][:, :2].T
    A = rng.standard_normal([k + EXTRA for k in n])
    A[:n[0], :n[1]] = core
    loss = rng.uniform(*LOSS, (2, EXTRA))
    A[n[0]:, :n[1]] -= (A[n[0]:, :n[1]] @ share[1] + loss[0])[:, None]
    A[:n[0], n[1]:] -= share[0] @ A[:n[0], n[1]:] - loss[1]
    scale = A.max() - A.min()
    A /= scale
    D = []
    for p in (0, 1):                                                        # directions d of player p's plan with sum 0 and d A = 0 on what the other uses
        M = np.vstack([np.ones(n[p]), (core if p == 0 else core.T).T])
        _, s, v = np.linalg.svd(M)
        D.append(v[int((s > 1e-9).sum()):].T)
    return dict(kind=kind, seed=seed, A=A, x=np.r_[share[0], np.zeros(EXTRA)], y=np.r_[share[1], np.zeros(EXTRA)],
                used=[np.arange(k + EXTRA) < k for k in n], D=D, rng=rng)


def _bounded(Z):
    return Z / abs(Z).max()


def direction(e, kind):
    """(Z, sees): the change at size 1 on the table, or the rare card's table and who sees it"""
    rng = np.random.default_rng([e["seed"], 60 + list(KINDS).index(kind)])
    A, (I, J) = e["A"], e["used"]
    if kind == "noise":
        return _bounded(rng.uniform(-1, 1, A.shape)), None
    if kind == "price":
        Z = np.zeros(A.shape)
        Z[rng.integers(I.sum())] = -1
        return Z, None
    if kind == "unused":
        Z = rng.uniform(-1, 1, A.shape)
        Z[np.ix_(I, J)] = 0
        return _bounded(Z), None
    if kind == "twist":
        Z = np.zeros(A.shape)
        q, _ = np.linalg.qr(rng.standard_normal((2, 2)))
        Z[np.ix_(I, J)] = e["D"][0] @ q @ e["D"][1].T
        x, y = e["x"], e["y"]                                                # 0 at the solution in the middle, for whoever moves away from it alone
        Z = Z - (Z @ y)[:, None] - (x @ Z)[None, :] + x @ Z @ y
        Z[~I], Z[:, ~J] = 0, 0
        return _bounded(Z), None
    Z = rng.uniform(-0.5, 0.5, A.shape)
    return Z, {"seen-1": (True, False), "seen-2": (False, True), "seen-both": (True, True), "apart": (True, True)}[kind]


def table_tree(cases, sees, name):
    """Chance deals case k with cases[k] = (chance, table). sees[p]: player p sees the case"""
    def one(k, M):
        r, c = M.shape
        return G.Decision(0, ("row", k if sees[0] else 0), {i: G.Decision(1, ("col", k if sees[1] else 0), {j: G.End(float(M[i, j])) for j in range(c)}) for i in range(r)})
    return G.Game.from_tree(G.Chance([(p, one(k, M)) for k, (p, M) in enumerate(cases)]), name)


def changed(e, kind, size):
    Z, sees = direction(e, kind)
    name = f"f6:{e['kind']}:{kind}:{size:g}:{e['seed']}"
    if kind == "apart":
        return table_tree([(0.5, e["A"]), (0.5, size * Z)], (True, True), name)
    if sees is None:
        return G.Game.matrix(e["A"] + size * Z, name)
    return table_tree([(1 - size, e["A"]), (size, Z)], sees, name)
