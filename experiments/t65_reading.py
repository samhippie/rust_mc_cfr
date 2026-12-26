"""Topic 65: the reading of forced moves, one function for card networks and for the bot, and what a reading says

MODEL (as in randbats9, learn/evidence/2026-12-25/switch_score.py, lines 50 to 75, plus products). Ridge regression of the gain (forced move minus the player's own play). Each input is standardized with the weighted
mean and spread of the half it is fitted on and cut at 4; then come the squares and, new here, all products of two different inputs, none of them standardized again. Weights scaled to mean 1, penalty 300 on everything
but the constant: 1 + 39 + 39 + 741 columns.
READING. Fitted on one half, the tenth of the other half's weight with the highest forecast; both ways round; the mean of the two losses (loss = minus gain).
RANGES of that loss: under 0.01, 0.01 to 0.13, 0.13 or more. ODDS of a range: its share among readings of networks with the fault over its share among those without. Under 2 to 1 either way: it says nothing.
"""

import math

import numpy as np

INPUTS, PENALTY, CUT, PART = 39, 300.0, 4.0, 0.1
LIMITS, ENOUGH = (0.01, 0.13), 2.0
RANGES = ("under 0.01", "0.01 to 0.13", "0.13 or more")
SIDES = ("for the fault", "nothing", "against the fault")
THEN = {"for the fault": "a hint that good switches hide among the dropped ones: the ML session's planned question to the user about an attack on the finished bot gets its reason",
        "nothing": "'no sign, weak evidence' stays, and nobody asks for more pairs",
        "against the fault": "this line of work ends for the bot, until an attack says otherwise"}


# ---------------------------------------------------------------- the model


def columns(X, centre, spread, products=True, kind=np.float64):
    Z = np.clip((X - centre) / spread, -CUT, CUT).astype(kind)
    n, k = Z.shape
    M = np.empty((n, 1 + 2 * k + (k * (k - 1) // 2 if products else 0)), kind, order="F")
    M[:, 0], M[:, 1:k + 1], M[:, k + 1:2 * k + 1], at = 1, Z, Z * Z, 2 * k + 1
    for i in range(k - 1 if products else 0):
        M[:, at:at + k - 1 - i] = Z[:, i:i + 1] * Z[:, i + 1:]
        at += k - 1 - i
    return M


def fit(X, gain, w, products=True, kind=np.float64):
    """What `columns` needs, and the coefficients"""
    centre, spread = np.average(X, 0, w), np.sqrt(np.cov(X.T, aweights=w).diagonal()) + 1e-9
    root = np.sqrt(w / w.mean())
    M = columns(X, centre, spread, products, kind) * root[:, None].astype(kind)
    A, b = (M.T @ M).astype(float), (M.T @ (root * gain).astype(kind)).astype(float)
    A[np.arange(1, len(A)), np.arange(1, len(A))] += PENALTY
    return centre, spread, np.linalg.solve(A, b)


def top(forecast, w):
    """Positions of the tenth of the weight with the highest forecast"""
    o = np.argsort(-forecast)
    c = np.cumsum(w[o])
    return o[c <= PART * c[-1]]


def one_way(X, gain, w, on, products=True, kind=np.float64):
    """Fitted on the rows `on` (a mask), read on all others: the rows of their best tenth"""
    centre, spread, b = fit(X[on], gain[on], w[on], products, kind)
    other = np.flatnonzero(~on)
    return other[top(columns(X[other], centre, spread, products, kind) @ b.astype(kind), w[other])]


def loss(gain, w, rows):
    return -float(w[rows] @ gain[rows] / w[rows].sum())


def reading(X, gain, w, second, products=True, kind=np.float64):
    """second: mask of the second half. Returns the mean loss of both tenths, [fitted on the first and read on the second, the other way round], and their rows"""
    rows = [one_way(X, gain, w, ~second, products, kind), one_way(X, gain, w, second, products, kind)]
    each = [loss(gain, w, r) for r in rows]
    return sum(each) / 2, each, rows


def interval(gain, w, game, rows):
    """Loss of these rows and half of its 95% interval with games as draws, as in switch_score.py"""
    x, w, g = -gain[rows], w[rows], np.unique(game[rows], return_inverse=True)[1]
    a, b = np.bincount(g, x * w), np.bincount(g, w)
    m, n = a.sum() / b.sum(), len(b)
    return float(m), 1.96 * math.sqrt(((a - m * b) ** 2).sum() * n / (n - 1)) / float(b.sum())


# ---------------------------------------------------------------- what a loss says


def range_of(x):
    return 0 if x < LIMITS[0] else 1 if x < LIMITS[1] else 2


def odds(with_fault, without):
    return math.nan if with_fault == without == 0 else math.inf if without == 0 else with_fault / without


def side(o):
    """nan: no reading fell there, which says nothing either"""
    return "for the fault" if o >= ENOUGH else "against the fault" if o <= 1 / ENOUGH else "nothing"


def both(place, pair):
    """Amendment 8: the split by place counts, but if the split by pair puts the range on another side of 2 to 1, it says nothing"""
    return place if place == pair else "nothing"


def verdict(x, half, says):
    """x, half: the bot's number and half of its interval. says: what each of the three ranges says, from the committed table"""
    r = range_of(x)
    crossed = [l for l in LIMITS if x - half < l <= x + half]
    out = dict(range=RANGES[r], says=says[r], then=THEN[says[r]], crossed=crossed)
    if (r == 0 and says[r] == "against the fault") or (r == 2 and says[r] == "for the fault"):
        out["then"] = "the table turns the plan's reading round: no action, ask the analysis session"
    return out


def table(rows):
    """rows: dicts with run, fault (bool) and loss, one a draw. Every run counts once, however many draws it has. Returns one dict a range"""
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], (bool(r["fault"]), np.zeros(3)))[1][range_of(r["loss"])] += 1
    share = {f: [v / v.sum() for g, v in runs.values() if g == f] for f in (True, False)}
    n = {f: len(share[f]) for f in share}
    mean = {f: np.mean(share[f], 0) if n[f] else np.full(3, math.nan) for f in share}
    out = []
    for i, name in enumerate(RANGES):
        a, b = float(mean[True][i]), float(mean[False][i])
        o = odds(a, b)
        out.append(dict(range=name, runs_with=n[True] * a if n[True] else 0.0, runs_without=n[False] * b if n[False] else 0.0, of_with=n[True], of_without=n[False], share_with=a, share_without=b, odds=o, side=side(o)))
    return out
