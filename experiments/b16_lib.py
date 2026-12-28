"""Batch 16, the coordinator's look-aheads (topics 105, 106, 108), beside b12_lib and b13_lib, written from the plans' words, before any of the batch's results. Checked against the draft's `learned` by b16_check.py.
A look-ahead goes on as some player x, but at every real decision where a move leads x's own mix by more than `bar` (payoffs of range 2) it takes that move. A move is worth the payoff if the game ends before x's next own place, else a guess V at that place
(x's own learned values; the empty place at the showdown counts as a place), weighed by the exact chances against the target q. With V None the worth is exact: how the game really ends if x goes on as x."""
import json, zipfile
import numpy as np
import b12_lib as L, b13_lib as M


def mind(g, inputs, stem, t, who="avg"):
    """play and values of both runs of a part after pass t: [(q, V), (q, V)]; averaged weights, or with who="net" the latest"""
    at = M._Read(zipfile.ZipFile(stem + ".pt")).load()["at"]; w = (at[t] if t in at else at[str(t)])["avg" if who == "avg" else "weights"]; return [M.net(g, inputs, w, r) for r in (0, 1)]


def inputs(path): return np.array(json.load(open(path))["inputs"], float)


def raised(q, ok, e):
    if e == 1: return np.where(ok, q, 0.)
    z = np.where(ok & (q > 0), np.exp(e * np.log(np.where(q > 0, q, 1.))), 0.); return z / z.sum(1, keepdims=True)


def judged(g, x, V, q):
    """-> worth of every move for its own seat, and whether the target ever lets x come there. Ending by ending: an ending stands for x's move k with the weight of everything the others do and of what x does after it"""
    cx, foe, root = g.chances(x), [c.prod(1) for c in g.chances(q)], g.n * g.A; num, den = np.zeros(root + 1), np.zeros(root + 1)
    for p in (0, 1):
        w = g.way[p]; later = np.ones(g.N); aim = g.pay * (1 - 2 * p)
        for k in range(w.shape[1] - 1, -1, -1):
            z = g.luck * foe[1 - p] * later; num += np.bincount(w[:, k], z * aim, root + 1); den += np.bincount(w[:, k], z, root + 1); on = w[:, k] < root; later = later * cx[p][:, k]
            if V is not None: aim = np.where(on, np.append(V, 0.)[np.where(on, w[:, k] // g.A, g.n)], aim)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)[:-1].reshape(g.n, g.A), (np.where(g.ok, den[:-1].reshape(g.n, g.A), 0) > 0).any(1)


def leaps(g, x, V, q, bar):
    """x with its leaps -> the plan, where it leaps"""
    x = np.where(g.ok, x, 0.); w, met = judged(g, x, V, q); best = np.where(g.ok, w, -np.inf); lead = best.max(1) - (x * w).sum(1); go = np.flatnonzero(g.free & met & (lead > bar + 1e-15)); b = x.copy(); b[go] = 0; b[go, best[go].argmax(1)] = 1; return b, go


def wins(g, b, q):
    """what b wins from q, both seats added, share of the payoff range: the same measure as b12_lib's error"""
    x, y = ([c.prod(1) for c in g.chances(z)] for z in (b, q)); return ((g.luck * g.pay * x[0] * y[1]).sum() - (g.luck * g.pay * y[0] * x[1]).sum()) / 2


def attack(g, x, V, q, bar=.08): return wins(g, leaps(g, x, V, q, bar)[0], q)
