"""Topic 36, second code: largest supports, F1 and the smallest gap per visit, written apart from t36_traits.py

    python experiments/t36_check.py hand                  small games worked out by hand, and the duels of the pilot's section 2
    python experiments/t36_check.py own reference|down|more    my values for the chosen games -> F:/.../t36/check/NAME.json, one file a game
    python experiments/t36_check.py compare reference|down|more    these beside the stored tables
    python experiments/t36_check.py plans                 F2 and the gap at 20 other optimal plans of six games
    python experiments/t36_check.py lists                 the two exploring games' supports, action by action
    python experiments/t36_check.py free                  which actions some optimal plans play and others don't, and what cutting them changes -> results/t36-free.csv
    python experiments/t36_check.py outcomes              solved by 10,000 and stuck at 50,000 again from the raw curves, beside t36-down.csv.gz
    python experiments/t36_check.py runs                  six of the removals run again with the lab's binary

How it works. Everything about the game is kept in exact fractions (a tree's numbers are floats, so they are fractions). Each player's optimal
plans are a linear program: plan x, a value w per infoset of the opponent, and a loss t >= 0 per action of the opponent. `lp` solves it with
HiGHS and then solves again for the exact residuals, blown up, until they are below 1e-15. A sequence is *played* once some optimal
plan plays it and *losing* once it loses against some optimal plan of the opponent; every sequence that is neither gets its own two
programs (largest weight over the optimal plans, largest loss over the opponent's). `proof` then takes one plan of each player that plays all of
its support and checks, in fractions, that inside the supports nothing loses and that every first step outside does. That is
strict complementarity, so the supports are the largest ones, whatever the programs said on the way.
"""
import csv
import ctypes
import gzip
import json
import math
import os
import struct
import subprocess
import sys
import time
from fractions import Fraction as Q
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, null_space
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parent.parent
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t36")
OWN = HOME / "check"
TWO = ["leduc:cap=1+mistake:15:1:1876", "signal:seed=1777+skew:2:8787"]
DEBUG = False
EDGE = 0.03                                                                  # a loss with a multiplier above this holds the centre back
SURE_LOSS, SURE_WEIGHT = 1e-12, 1e-9                                        # losses per chance visit over the range; weights


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    assert k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


# ---------------------------------------------------------------- the game in sequence form


GRID = 260                                                                  # numbers inside the programs are whole multiples of 2^-260
ONE = 1 << GRID


def grid(v):
    v = Q(v)
    return v.numerator * ONE // v.denominator


class Seqs:
    """One player's sequences: 0 is the empty one. up[I] the infoset's parent sequence, acts[I] its sequences, at[j] sequence j's infoset,
    below[j] the infosets right after j, seen[I] {opponent's sequence: chance's part of the reach}"""

    def __init__(s):
        s.up, s.acts, s.at, s.below, s.seen = [], [], [None], [[]], []


class Game:
    def __init__(s, path, span=None, cut=()):
        """cut: (the file's infoset, the action's place in it) left out"""
        b = Path(path).read_bytes()
        magic, name, n, e, m = struct.unpack_from("<8s4Q", b, 0)
        assert magic == b"CFRTREE1"
        pos, nodes = 40 + name, []
        first = 0
        for k, edges, info, value in struct.iter_unpack("<BIId", b[pos:pos + 17 * n]):
            nodes.append((k, first, edges, info, value))
            first += edges
        pos += 17 * n
        kids = struct.unpack_from(f"<{e}I", b, pos)
        prob = struct.unpack_from(f"<{e}d", b, pos + 4 * e)
        who = b[pos + 12 * e:pos + 12 * e + m]
        assert first == e and len(b) == pos + 12 * e + 9 * m
        s.p, s.U, number = (Seqs(), Seqs()), {}, {}
        s.act = [[None], [None]]                                                # an action's place in the file's infoset
        s.file = [[], []]                                                       # the file's number of each player's infosets
        s.nodes, ends = n, []
        stack = [(0, 0, 0, Q(1))]
        while stack:
            x, a, c, w = stack.pop()
            k, at, edges, info, value = nodes[x]
            if k == 0:
                ends.append(value)
                s.U[a, c] = s.U.get((a, c), 0) + w * Q(value)
            elif k == 1:
                assert abs(sum(prob[at:at + edges]) - 1) < 1e-12
                stack += [(kids[at + j], a, c, w * Q(prob[at + j])) for j in range(edges)]
            else:
                p = k - 2
                me, mine, other = s.p[p], (a, c)[p], (a, c)[1 - p]
                assert who[info] == p
                left = [j for j in range(edges) if (info, j) not in cut]
                assert left
                if info not in number:
                    number[info] = len(me.up)
                    s.file[p].append(info)
                    me.up.append(mine)
                    me.below[mine].append(number[info])
                    me.acts.append(list(range(len(me.at), len(me.at) + len(left))))
                    me.at += [number[info]] * len(left)
                    me.below += [[] for _ in left]
                    s.act[p] += left
                    me.seen.append({})
                i = number[info]
                assert me.up[i] == mine and len(me.acts[i]) == len(left)           # perfect recall
                me.seen[i][other] = me.seen[i].get(other, 0) + w
                for j, q in zip(left, me.acts[i]):
                    stack.append((kids[at + j], *((q, c) if p == 0 else (a, q)), w))
        s.span = Q(span if span is not None else max(ends) - min(ends))
        s.unit = Q(2) ** math.frexp(float(s.span))[1]                          # a power of two, so that scaling is exact
        s.n = [len(x.at) for x in s.p]
        s.of = [[] for _ in range(2)]                                          # of[p][j]: [(opponent's sequence, p's payoff / unit)]
        for p in (0, 1):
            s.of[p] = [[] for _ in range(s.n[p])]
        for (a, c), v in s.U.items():
            s.of[0][a].append((c, v / s.unit))
            s.of[1][c].append((a, -v / s.unit))
        s.big = [[Q(2) ** math.frexp(float(sum(x.values())))[1] for x in me.seen] for me in s.p]    # chance's reach of an infoset, about
        s.fine = [[[(i, grid(v)) for i, v in row] for row in rows] for rows in s.of]
        s.program = [Face(s, p) for p in (0, 1)]

    def order(s, p):
        """Infosets, parents first"""
        out, todo = [], list(s.p[p].below[0])
        while todo:
            i = todo.pop()
            out.append(i)
            todo += [k for j in s.p[p].acts[i] for k in s.p[p].below[j]]
        return out

    def losses(s, p, y):
        """Player p's best play against the opponent's plan y (fractions): V per infoset, value and loss per sequence, over `unit`"""
        me, y = s.p[p], [grid(v) for v in y]
        val = [sum(v * y[i] for i, v in row) for row in s.fine[p]]
        V = {}
        for i in reversed(s.order(p)):
            for j in me.acts[i]:
                val[j] += sum(V[k] for k in me.below[j])
            V[i] = max(val[j] for j in me.acts[i])
        val[0] += sum(V[k] for k in me.below[0])
        one = ONE * ONE
        return {i: Q(v, one) for i, v in V.items()}, [Q(v, one) for v in val], [Q(0)] + [Q(V[me.at[j]] - val[j], one) for j in range(1, s.n[p])]

    def reach(s, p, i, y):
        return sum((c * y[o] for o, c in s.p[p].seen[i].items()), Q(0))


# ---------------------------------------------------------------- linear programs


def dot(rows, z):
    """Both on the grid"""
    return [sum(a * z[k] for k, a in row) >> GRID for row in rows]


def two(v):
    """The power of two just below v"""
    return 2.0 ** (math.frexp(v)[1] - 1)


def lp(c, table, b, low, high=None, good=1e-15, most=6, limit=None):
    """min c z with rows z = b, low <= z (None: free) and z <= high where high isn't None. Fractions in, fractions out: z, the
    largest violation left, and the gap to the dual bound. Each round solves for what is left, blown up. table: Table(rows)"""
    n, high = len(c), high or [None] * len(c)
    c, b, low, high = [grid(v) for v in c], [grid(v) for v in b], [None if v is None else grid(v) for v in low], [None if v is None else grid(v) for v in high]
    z, y, sp, sd = [0] * n, [0] * len(b), 1.0, 1.0
    out = None
    f = lambda v: v / ONE                                                       # a correctly rounded float
    for turn in range(most):
        rb = [bi - v for bi, v in zip(b, dot(table.rows, z))]
        rc = [ci - v for ci, v in zip(c, dot(table.cols, y))]
        if turn:
            less = [max(l - x, 0) for l, x in zip(low, z) if l is not None]
            more = [max(x - h, 0) for h, x in zip(high, z) if h is not None]
            vp = f(max(map(abs, rb + less + more)))
            # what a reduced cost of the wrong sign, or one off its bound, is worth
            slack = f(sum(r * (x - l) if r > 0 and l is not None else r * (x - h) if r < 0 and h is not None else abs(r) << GRID for r, x, l, h in zip(rc, z, low, high)) >> GRID)
            vd = f(max([0] + [abs(r) for r, l, h in zip(rc, low, high) if (r > 0 and l is None) or (r < 0 and h is None)]))
            if out is None or max(vp, vd, abs(slack)) < out[3]:
                out = z, vp, max(vd, abs(slack)), max(vp, vd, abs(slack))
            if out[3] <= good:
                break
            sp = min(two(1 / vp) if vp else math.inf, sp * 2 ** 20)
            sd = min(two(1 / vd) if vd else math.inf, sd * 2 ** 20)
        bounds = [(None if l is None else f(l - x) * sp, None if h is None else f(h - x) * sp) for l, h, x in zip(low, high, z)]
        for how in ("highs", "highs-ds", "highs-ipm"):
            res = linprog([f(r) * sd for r in rc], A_eq=table.A, b_eq=[f(r) * sp for r in rb], bounds=bounds, method=how,
                          options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10) | (dict(time_limit=limit) if limit else {}))
            if res.status == 0 or limit:
                break
        if res.status:
            if out is None:
                raise RuntimeError(f"linear program: {res.message}")
            break
        z = [x + grid(float(v) / sp) for x, v in zip(z, res.x)]
        z = [l if l is not None and abs(x - l) < ONE >> 83 else x for x, l in zip(z, low)]
        y = [x + grid(float(v) / sd) for x, v in zip(y, res.eqlin.marginals)]
    return [Q(v, ONE) for v in out[0]], out[1], out[2]


class Table:
    """Rows of (column, fraction), on the grid, by row and by column, and as floats"""

    def __init__(s, rows, n):
        s.rows, s.cols = [[(k, grid(a)) for k, a in row] for row in rows], [[] for _ in range(n)]
        for r, row in enumerate(s.rows):
            for k, a in row:
                s.cols[k].append((r, a))
        s.A = csc_matrix(([a / ONE for row in s.rows for _, a in row], ([r for r, row in enumerate(s.rows) for _ in row], [k for row in s.rows for k, _ in row])), (len(rows), n))


class Face:
    """Player p's optimal plans as a program. Columns: p's plan x, the opponent's value w per infoset (free), the opponent's loss t per
    sequence but the empty one. Row for an opponent's sequence i at infoset I, all over 2^k near chance's reach of I:
    (p's payoff at i) + (values right after i) - (value at I) - t = 0"""

    def __init__(s, g, p):
        me, op = g.p[p], g.p[1 - p]
        s.g, s.p, n = g, p, g.n[p]
        s.x, s.w, s.t = 0, n, n + len(op.up) - 1                               # column of x_j, w_I, t_i (i >= 1)
        s.size = n + len(op.up) + g.n[1 - p] - 1
        s.rows, s.b = [[(0, Q(1))]], [Q(1)]
        for i, up in enumerate(me.up):
            s.rows.append([(up, Q(-1))] + [(j, Q(1)) for j in me.acts[i]])
            s.b.append(Q(0))
        big = g.big[1 - p]
        for i in range(1, g.n[1 - p]):
            I = op.at[i]
            row = [(j, -v / big[I]) for j, v in g.of[1 - p][i]]                 # of[1-p] is the opponent's payoff: the sign turns
            row += [(s.w + k, big[k] / big[I]) for k in op.below[i]]            # w is stored over big too
            s.rows.append(row + [(s.w + I, Q(-1)), (s.t + i, Q(-1))])
            s.b.append(Q(0))
        s.low = [Q(0)] * n + [None] * len(op.up) + [Q(0)] * (g.n[1 - p] - 1)
        s.table = Table(s.rows, s.size)
        s.value = [Q(0)] * s.size                                               # minus p's value, to be minimised
        for j, v in g.of[1 - p][0]:
            s.value[j] += v
        for k in op.below[0]:
            s.value[s.w + k] -= big[k]

    def solve(s, c, zero=()):
        """zero: columns fixed at 0"""
        high = [None] * s.size
        for k in zero:
            high[k] = Q(0)
        z, vp, vd = lp(c, s.table, s.b, s.low, high)
        return z, z[:s.g.n[s.p]], vp, vd

    def zeros(s, lose, played):
        """What makes a plan optimal: it doesn't play what loses, and the opponent loses nothing where it plays"""
        return [j for j in lose] + [s.t + i for i in played if i]


def grown(g, p, lose):
    """lose, and everything after it"""
    me, out = g.p[p], set(lose)
    for i in g.order(p):
        if me.up[i] in out:
            out |= set(me.acts[i])
    return out


# ---------------------------------------------------------------- largest supports


def supports(g):
    """[S1, S2], a plan of each that plays all of it, and notes"""
    note = dict(programs=0, doubtful=[], worst=0.0)

    def solve(p, c, zero=()):
        z, x, vp, vd = g.program[p].solve(c, zero)
        note["programs"] += 1
        note["worst"] = max(note["worst"], vp, vd)
        return z, x

    plans = [[solve(p, g.program[p].value)[1]] for p in (0, 1)]
    played, lose = [set(), set()], [set(), set()]

    def learn(p, x):
        """An optimal plan of p shows what it plays, and what loses for the opponent"""
        played[p] |= {j for j, v in enumerate(x) if v > SURE_WEIGHT}
        q = 1 - p
        loss = g.losses(q, x)[2]
        lose[q] |= {j for j in range(1, g.n[q]) if loss[j] / g.big[q][g.p[q].at[j]] > SURE_LOSS}
        lose[q].update(grown(g, q, lose[q]))
        note["doubtful"] += [("weight", p, j, float(v)) for j, v in enumerate(x) if 1e-14 < v <= SURE_WEIGHT]
        note["doubtful"] += [("loss", q, j, float(v)) for j in range(1, g.n[q]) if 1e-15 < (v := loss[j] / g.big[q][g.p[q].at[j]]) <= SURE_LOSS]

    for p in (0, 1):
        learn(p, plans[p][0])
    V = [g.losses(1 - p, plans[p][0])[1][0] for p in (0, 1)]                    # what the opponent gets against each: minus the values
    note["value_gap"] = float(V[0] + V[1])
    while True:
        assert not played[0] & lose[0] and not played[1] & lose[1], (sorted(played[0] & lose[0]), sorted(played[1] & lose[1]))
        open_ = [(p, j) for p in (0, 1) for j in range(1, g.n[p]) if j not in played[p] and j not in lose[p]]
        if not open_:
            break
        p, j = open_[0]
        q = 1 - p
        F, H = g.program[p], g.program[q]
        c = [Q(0)] * F.size
        c[j] = Q(-1)
        x = solve(p, c, F.zeros(lose[p], played[q]))[1]
        if x[j] > SURE_WEIGHT:
            plans[p].append(x)
            learn(p, x)
            continue
        # no optimal plan plays it: then it, or a step before it, loses against some optimal plan of the opponent
        line, k = [], j
        while k:
            line.append(k)
            k = g.p[p].up[g.p[p].at[k]]
        best = None
        for k in line:
            c = [Q(0)] * H.size
            c[H.t + k] = Q(-1)
            y = solve(q, c, H.zeros(lose[q], played[p]))[1]
            v = g.losses(p, y)[2][k] / g.big[p][g.p[p].at[k]]
            if best is None or v > best[0]:
                best = v, k, y
        if best[0] <= SURE_LOSS:
            raise RuntimeError(f"undecided: player {p + 1}, sequence {j}: weight {float(x[j]):.2e}, loss {float(best[0]):.2e}")
        plans[q].append(best[2])
        learn(q, best[2])
    S = [sorted(x) for x in played]
    inner = [[sum(x) / len(plans[p]) for x in zip(*plans[p])] for p in (0, 1)]
    inner = [[v if j in played[p] else Q(0) for j, v in enumerate(inner[p])] for p in (0, 1)]
    return S, inner, note


def proof(g, S, plan):
    """In fractions: the largest loss inside the supports, the smallest loss at a first step outside, both per chance's reach over the range,
    the smallest weight inside, and the worst error of the plans. Strictly complementary if the first is noise and the others aren't"""
    inside, outside, weight, error = 0.0, math.inf, math.inf, 0.0
    for p in (0, 1):
        me, x, s = g.p[p], plan[p], set(S[p])
        weight = min([weight] + [float(x[j]) for j in s])
        error = max([error, abs(float(x[0] - 1))] + [abs(float(sum(x[j] for j in me.acts[i]) - x[me.up[i]])) for i in range(len(me.up))])
        assert all(x[j] == 0 for j in range(g.n[p]) if j not in s)
        loss = g.losses(p, plan[1 - p])[2]
        for i, up in enumerate(me.up):
            if up in s:
                assert set(me.acts[i]) & s
                for j in me.acts[i]:
                    v = float(loss[j] / sum(me.seen[i].values()) * g.unit / g.span)
                    if j in s:
                        inside = max(inside, v)
                    else:
                        outside = min(outside, v)
    return dict(inside=inside, outside=outside, weight=weight, error=error)


# ---------------------------------------------------------------- flatness and the centre


def directions(g, p, S):
    """Orthonormal basis (rows: all of p's sequences) of the changes of p's plan on S"""
    me, s = g.p[p], set(S)
    col = {j: k for k, j in enumerate(S)}
    C = [np.eye(len(S))[col[0]]]
    for i, up in enumerate(me.up):
        if up in s:
            r = np.zeros(len(S))
            r[col[up]] = -1
            for j in me.acts[i]:
                if j in s:
                    r[col[j]] = 1
            C.append(r)
    N = null_space(np.array(C), rcond=1e-10)
    out = np.zeros((g.n[p], N.shape[1]))
    out[S] = N
    return out


def flat(g, S):
    """F1's parts, and each player's free directions inside its set of optimal plans"""
    A = np.zeros(g.n)
    for (a, c), v in g.U.items():
        A[a, c] = float(v / g.unit)
    N = [directions(g, p, S[p]) for p in (0, 1)]
    M = N[0].T @ A @ N[1]
    out = dict(free1=N[0].shape[1], free2=N[1].shape[1], F1=None, zeros=0, kept=0, cut=None)
    if min(M.shape) == 0:
        return out, N
    u, v, wt = np.linalg.svd(M)
    out["top_over_span"] = float(v[0]) * float(g.unit / g.span)
    if out["top_over_span"] <= 1e-12:                                           # all of it is rounding: no coupling at all. Added after the first comparison,
        return out | dict(zeros=len(v)), N                                      # where leduc removal 1 came out with the ratio of two rounding errors
    keep = v > 1e-12 * v[0]
    r = int(keep.sum())
    out |= dict(F1=float(v[r - 1] / v[0]), zeros=len(v) - r, kept=r, top=float(v[0] * float(g.unit)), cut=float(v[r] / v[0]) if r < len(v) else None,
                next=[float(x / v[0]) for x in v[max(0, r - 3):r]])
    return out, [N[0] @ u[:, r:], N[1] @ wt[r:].T]


def snapped(g, p, S, x, rounds=4):
    """The plan nearest to x on S_p against which the opponent loses nothing on its own support, with exact residuals"""
    me, op, q = g.p[p], g.p[1 - p], 1 - p
    s, so = set(S[p]), set(S[q])
    mine = [j for j in S[p] if j]
    col = {j: k for k, j in enumerate(mine)}
    info = [i for i, up in enumerate(op.up) if up in so]
    val = {i: len(mine) + k for k, i in enumerate(info)}
    rows, b = [], []
    for i, up in enumerate(me.up):
        if up in s:
            rows.append([(col[j], Q(1)) for j in me.acts[i] if j in s] + ([(col[up], Q(-1))] if up else []))
            b.append(Q(0) if up else Q(1))
    big = g.big[q]
    for i in S[q]:
        if i:
            I = op.at[i]
            rows.append([(col[j], v / big[I]) for j, v in g.of[q][i] if j in col] + [(val[k], big[k] / big[I]) for k in op.below[i]] + [(val[I], Q(-1))])
            b.append(-sum((v / big[I] for j, v in g.of[q][i] if j == 0), Q(0)))
    B = np.zeros((len(rows), len(mine) + len(info)))
    for r, row in enumerate(rows):
        for k, a in row:
            B[r, k] += float(a)
    V = g.losses(q, x)[0]
    z = [x[j] for j in mine] + [V[i] / big[i] for i in info]
    # directions below 1e-12 are the free ones: x isn't moved along them
    inv = np.linalg.pinv(B, rcond=1e-12)
    rows, b, z = [[(k, grid(a)) for k, a in row] for row in rows], [grid(v) for v in b], [grid(v) for v in z]
    for _ in range(rounds):
        left = [bi - v for bi, v in zip(b, dot(rows, z))]
        z = [a + grid(float(d)) for a, d in zip(z, inv @ np.array([r / ONE for r in left]))]
    left = max((abs((bi - v) / ONE) for bi, v in zip(b, dot(rows, z))), default=0.0)
    z = [Q(v, ONE) for v in z]
    out = [Q(0)] * g.n[p]
    out[0] = Q(1)
    for j, v in zip(mine, z):
        out[j] = v
    return out, left


def centre(g, p, S, x, own, slack):
    """An optimal plan of p in the middle: the largest sum of the logs of its weights on S_p over the *optimal* plans, so the opponent may
    lose nothing below 0 outside its support either. With `slack` the logs of those losses count too (the limit of the central path), which
    keeps the plan off every edge. own: the dimension of p's optimal set. Returns the plan, the opponent's sequences whose limit it lies on, and the
    error left. x: any inner plan"""
    q = 1 - p
    me, op, F = g.p[p], g.p[q], g.program[p]
    s, so, m = set(S[p]), set(S[q]), len(S[p])
    col = {j: k for k, j in enumerate(S[p])}
    n = m + len(op.up)
    E, right = [[(0, Q(1))]], [Q(1)]                                             # what stays: the plan's sums and the ties on S_q
    for i, up in enumerate(me.up):
        if up in s:
            E.append([(col[up], Q(-1))] + [(col[j], Q(1)) for j in me.acts[i] if j in s])
            right.append(Q(0))
    T, out = [], []                                                             # t_i as functions of x and w
    for i in range(1, g.n[q]):
        row = [(m + k - F.w if k >= F.w else col[k], a) for k, a in F.rows[1 + len(me.up) + i - 1][:-1] if k >= F.w or k in col]
        if i in so:
            E.append(row)
            right.append(Q(0))
        else:
            T.append(row)
            out.append(i)
    free = own + sum(up not in so for up in op.up)
    if own == 0:
        return x, [], 0.0, None
    E, T, right = Table(E, n), Table(T, n), [grid(v) for v in right]
    u, v, wt = np.linalg.svd(E.A.toarray(), full_matrices=True)
    rank = n - free
    assert v[rank - 1] > 1e-9 and (rank == len(v) or v[rank] < 1e-12), (v[rank - 1], v[rank:][:3])
    Z, back = wt[rank:].T, (wt[:rank].T / v[:rank]) @ u[:, :rank].T
    X, R = Z[:m], T.A @ Z
    V, _, loss = g.losses(q, x)
    for i in g.order(q):                                                        # values above the best play's below an unplayed step, so that every loss is above 0
        if op.up[i] not in so:
            a = op.up[i]
            more = loss[a] / (2 * len(op.below[a]))
            assert more > 0
            V[i] += more
            for k in op.acts[i]:
                loss[k] += more
            if i == op.below[a][-1]:
                loss[a] /= 2

    def exact(z):
        """The point moved back onto the ties, its weights and its losses, on the grid until the last step"""
        for _ in range(2):
            z = [a + grid(float(d)) for a, d in zip(z, back @ np.array([(b - a) / ONE for a, b in zip(dot(E.rows, z), right)]))]
        return z, np.array([a / ONE for a in z[:m]]), np.array([a / ONE for a in dot(T.rows, z)])

    z, f, t = exact([grid(x[j]) for j in S[p]] + [grid(-V[i] / g.big[q][i]) for i in range(len(op.up))])  # w is what p gets: minus V
    assert min(f.min(), t.min(initial=1)) > 0
    mu, end, lam, before, tick = 1.0, 1.0 if slack else 1e-14, 1 / t, math.inf, time.time()
    for turn in range(400):
        G = X / f[:, None]
        r1, r3 = -G.sum(axis=0) - R.T @ lam, lam * t - mu
        H = G.T @ G + (R * (lam / t)[:, None]).T @ R
        rhs = -r1 - R.T @ (r3 / t)
        scale = 1 / np.sqrt(np.diag(H))
        H, rhs = H * scale[:, None] * scale, rhs * scale
        try:
            L, how = cho_factor(H), "chol"
            dv = cho_solve(L, rhs)
            dv += cho_solve(L, rhs - H @ dv)
        except np.linalg.LinAlgError:                                           # rounding made it indefinite: leave the directions out that it can't tell
            ev, U = eigh(H)
            big, how = ev > 1e-15 * ev[-1], "eigh"
            dv = U[:, big] @ ((U[:, big].T @ rhs) / ev[big])
        dv = scale * dv
        dt, dx, step = R @ dv, X @ dv, 1.0
        dl = -(r3 + lam * dt) / t
        for a, d in ((f, dx), (t, dt), (lam, dl)):
            if (d < 0).any():
                step = min(step, 0.95 * (-a[d < 0] / d[d < 0]).min())
        while True:
            new = exact([a + grid(float(d)) for a, d in zip(z, step * (Z @ dv))])
            if min(new[1].min(), new[2].min(initial=1)) > 0:
                break
            step /= 2
        # how far the full step moves a weight or a loss that isn't on an edge, relative to it
        far = lam < EDGE
        size = max(np.abs(dx / f).max(), np.abs(dt / t)[far].max(initial=0))
        if DEBUG:
            print(turn, f"mu {mu:.1e} r1 {np.abs(r1).max():.1e} r3 {np.abs(r3).max(initial=0):.1e} f {f.min():.1e} t {t.min(initial=9):.1e} lam {lam.max(initial=0):.1e} step {step:.1e} size {size:.1e} {how} {time.time() - tick:.1f} s", flush=True)
        (z, f, t), lam = new, np.maximum(lam + step * dl, 1e-300)
        if mu > end:
            mu = max(mu * 0.1, end) if size < 0.3 else mu
            continue
        if size < 1e-10 or size < 1e-6 and size > 0.1 * before:                 # as good as rounding allows
            break
        before = size
    plan = [Q(0)] * g.n[p]
    for j, a in zip(S[p], z):
        plan[j] = Q(a, ONE)
    edge = [] if slack else [i for i, a in zip(out, lam) if a >= EDGE]
    return plan, edge, float(size), None if slack else (float(lam[lam >= EDGE].min(initial=math.inf)), float(lam[lam < EDGE].max(initial=0)))


# ---------------------------------------------------------------- flatness by reach


def pieces(g, p, S, plan):
    """Rows w_{I,a} over p's sequences: weight 1 on the played action a at I and p's own probabilities below it, minus the mean of that over
    I's played actions. With each row its x_I / (c_I span): p's own reach of I over the others'"""
    me, s, x = g.p[p], set(S[p]), plan[p]
    after = [[j] for j in range(g.n[p])]                                        # j and every sequence below it
    for i in reversed(g.order(p)):
        for j in me.acts[i]:
            after[me.up[i]] += after[j]
    rows, weight, names, skipped = [], [], [], 0
    for i, up in enumerate(me.up):
        if up not in s:
            continue
        c = g.reach(p, i, plan[1 - p])
        if c == 0:
            skipped += 1
            continue
        u = {}
        for a in me.acts[i]:
            if a in s:
                u[a] = np.zeros(g.n[p])
                for j in after[a]:
                    u[a][j] = float(x[j] / x[a])
        mean = sum(float(x[a] / x[up]) * v for a, v in u.items())
        for a, v in u.items():
            rows.append(v - mean)
            weight.append(float(x[up] / c / g.span))
            names.append((i, a))
    return np.array(rows).reshape(len(rows), g.n[p]), np.array(weight), names, skipped


def by_reach(g, S, plan):
    """F2: smallest over largest singular value of T1^(1/2) K T2^(1/2)"""
    A = np.zeros(g.n)
    for (a, c), v in g.U.items():
        A[a, c] = float(v)
    (W1, t1, _, k1), (W2, t2, _, k2) = (pieces(g, p, S, plan) for p in (0, 1))
    out = dict(F2=None, F2_max=None, F2_kept=0, F2_cut=None, F2_left_out=k1 + k2)
    if not len(W1) or not len(W2):
        return out
    v = np.linalg.svd(np.sqrt(t1)[:, None] * (W1 @ A @ W2.T) * np.sqrt(t2), compute_uv=False)
    if v[0] < 1e-13:
        return out
    r = int((v > 1e-12 * v[0]).sum())
    return out | dict(F2=float(v[r - 1] / v[0]), F2_max=float(v[0]), F2_kept=r, F2_cut=float(v[r] / v[0]) if r < len(v) else None)


# ---------------------------------------------------------------- gaps


def gaps(g, S, plan):
    """{(p, j): loss per visit over the range} for every first step outside the supports, against the opponent's plan"""
    out, skipped = {}, 0
    for p in (0, 1):
        me, s, loss = g.p[p], set(S[p]), g.losses(p, plan[1 - p])[2]
        for i, up in enumerate(me.up):
            if up in s:
                reach = g.reach(p, i, plan[1 - p])
                for j in me.acts[i]:
                    if j not in s:
                        if reach == 0:
                            skipped += 1
                        else:
                            out[p, j] = float(loss[j] * g.unit / reach / g.span)
    return out, skipped


def after(g, p, j, most):
    """Every pure way for p to go on after sequence j, as lists of sequences; None if there are more than `most`"""
    ways = [[]]
    for i in g.p[p].below[j]:
        here = []
        for a in g.p[p].acts[i]:
            rest = after(g, p, a, most)
            if rest is None:
                return None
            here += [[a] + r for r in rest]
        ways = [w + h for w in ways for h in here]
        if len(ways) > most:
            return None
    return ways


def bounds(g, S, p, j, most=64):
    """The smallest and the largest loss per visit of p's sequence j over all optimal plans of the opponent"""
    q, me = 1 - p, g.p[p]
    H, i = g.program[q], me.at[j]
    zero = set(H.zeros([k for k in range(g.n[q]) if k not in set(S[q])], S[p]))
    # the cone over the optimal plans, cut where the infoset's reach is chance's: the loss is then per visit
    scale = sum(me.seen[i].values())
    table = Table(H.rows[1:] + [[(o, c / scale) for o, c in me.seen[i].items()]], H.size)
    b = [Q(0)] * (len(table.rows) - 1) + [Q(1)]
    unit = float(g.big[p][i] / scale * g.unit / g.span)

    def solve(sign, more=()):
        c = [Q(0)] * H.size
        c[H.t + j] = Q(sign)
        high = [Q(0) if k in zero or k in more else None for k in range(H.size)]
        try:
            z, vp, vd = lp(c, table, b, H.low, high, good=1e-12, most=3, limit=2.0)
            return float(z[H.t + j]) * unit if max(vp, vd) < 1e-8 else math.nan
        except RuntimeError as e:
            return None if "infeasible" in str(e).lower() else math.nan          # nan: not found in the time it has

    top, ways = solve(-1), after(g, p, j, most)
    low = [v for w in ways if (v := solve(1, {H.t + k for k in w})) is not None] if ways is not None else []
    return float(min(low)) if low and not any(map(math.isnan, low)) else None, None if top is None or math.isnan(top) else top


def measure(path, span=None, wide=True):
    start = time.time()
    g = Game(path, span)
    S, inner, note = supports(g)
    f, K = flat(g, S)
    out = dict(nodes=g.nodes, seqs1=g.n[0], seqs2=g.n[1], span=float(g.span), value=float(-g.losses(1, inner[0])[1][0] * g.unit), played1=len(S[0]), played2=len(S[1]), S1=S[0], S2=S[1], **f,
               set1=K[0].shape[1], set2=K[1].shape[1], programs=note["programs"], worst=note["worst"], value_gap=note["value_gap"], doubtful=note["doubtful"][:40])
    clock = [time.time() - start]
    out["proof"] = proof(g, S, [snapped(g, p, S, inner[p])[0] for p in (0, 1)])
    # the middle of each player's optimal plans: of the weights alone, and of the weights and the opponent's losses
    for slack, name in ((False, ""), (True, "_slack")):
        plans, edge, fits = [], [], []
        for p in (0, 1):
            x, left = snapped(g, p, S, inner[p])
            x, on, err, lams = centre(g, p, S, x, K[p].shape[1], slack)
            if lams:
                out[f"multipliers{p + 1}"] = lams
            x, left = snapped(g, p, S, x)
            plans.append(x)
            edge.append(on)                                                     # sequences of player 2 - p
            fits.append((left, err))
        out["fit" + name], out["newton" + name] = max(a for a, _ in fits), max(b for _, b in fits)
        out["proof" + name + "_centre"] = proof(g, S, plans)
        by, out["skipped"] = gaps(g, S, plans)
        on = {(1 - p, i) for p in (0, 1) for i in edge[p]}
        real = {k: v for k, v in by.items() if v > 1e-13 and k not in on}
        out |= {"unplayed": len(by) + out["skipped"], "ties" + name: len([k for k, v in by.items() if v <= 1e-13 and k not in on]), "edge" + name: len([k for k in by if k in on]), "edge_max" + name: max((abs(by[k]) for k in by if k in on), default=None),
                "tie_max" + name: max((abs(v) for k, v in by.items() if v <= 1e-13 and k not in on), default=None), "gap" + name: min(real.values(), default=None),
                "gap_at" + name: min(real, key=real.get, default=None), "gaps" + name: sorted(real.values())[:8]}
    out |= by_reach(g, S, plans)                                                # `plans` is the middle with the losses here
    clock.append(time.time() - start)
    if wide and by:
        rows, near = {}, sorted(by.items(), key=lambda x: x[1])
        out["bounds_all"] = len(near) <= 12                                     # otherwise gap_low is over the 12 smallest only; gap_high holds either way
        for (p, j), v in near[:12]:
            rows[p, j] = bounds(g, S, p, j) if K[1 - p].shape[1] else (v, v)
        low = [a for a, _ in rows.values() if a is not None]
        out |= dict(gap_low=min(low, default=None), gap_high=min((b for _, b in rows.values() if b is not None), default=None), gap_low_missing=len(rows) - len(low), gap_at_bounds=rows.get(out["gap_at_slack"]))
    out["seconds"] = time.time() - start
    if DEBUG:
        print(clock)
    return out


# ---------------------------------------------------------------- games worked out by hand


def write(path, root, infosets):
    """root: ("end", v) | ("chance", [(q, node)...]) | (player 0 or 1, infoset, [nodes]) -> a tree file"""
    nodes, kids, prob = [], [], []

    def add(x):
        me = len(nodes)
        nodes.append(None)
        if x[0] == "end":
            nodes[me] = (0, 0, 0xFFFFFFFF, x[1])
            return me
        below = [c for _, c in x[1]] if x[0] == "chance" else x[2]
        at = len(kids)
        kids.extend([0] * len(below))
        prob.extend([q for q, _ in x[1]] if x[0] == "chance" else [0.0] * len(below))
        nodes[me] = (1, len(below), 0xFFFFFFFF, 0.0) if x[0] == "chance" else (2 + x[0], len(below), x[1], 0.0)
        for k, c in enumerate(below):
            kids[at + k] = add(c)
        return me

    add(root)
    # edges lie in the order of the nodes, which preorder adding gives: a node's edges are reserved before any child's
    with open(path, "wb") as f:
        f.write(struct.pack("<8s4Q", b"CFRTREE1", 1, len(nodes), len(kids), len(infosets)) + b"h")
        f.write(b"".join(struct.pack("<BIId", k, e, i, v) for k, e, i, v in nodes) + struct.pack(f"<{len(kids)}I", *kids) + struct.pack(f"<{len(kids)}d", *prob))
        f.write(bytes(infosets) + struct.pack(f"<{len(infosets)}Q", *range(len(infosets))))
    return path


def matrix_game(m, one=0, two=1):
    return 0, one, [(1, two, [("end", float(v)) for v in row]) for row in m]


def hand():
    OWN.mkdir(parents=True, exist_ok=True)
    f, bad = OWN / f"hand-{os.getpid()}.tree", 0

    def say(ok, text):
        nonlocal bad
        bad += not ok
        print("ok  " if ok else "FAIL", text, flush=True)

    def near(a, b, tol=1e-9): return a is not None and abs(a - b) <= tol * max(abs(b), 1e-300)

    # a, b and a losing row; the column player's R and R' are the same against a and b, so its optimal plans are 1/2, s, 1/2 - s.
    # Row c gives -2gs + (2g - h)(1/2 - s) against value 0: it loses 2gs - (2g - h)(1/2 - s), h/4 at the centre s = 1/4.
    # Directions: the row player (1, -1)/sqrt 2, the column player's two; one singular value, so F1 = 1 without a zero.
    for g_, h in ((0.25, 0.75), (1e-7, 3e-7), (0.25, 0.375)):
        write(f, matrix_game([[1, -1, -1], [-1, 1, 1], [0, -2 * g_, 2 * g_ - h]]), [0, 1])
        r = measure(f)
        v = max(1.0, 2 * g_) + 1.0
        a, b = (h - 2 * g_) / 2 / v, g_ / v                                     # s = 0 and s = 1/2
        say(near(r["gap"], h / 4 / v) and near(r["F1"], 1) and r["zeros"] == 0 and (r["set1"], r["set2"]) == (0, 1) and (r["played1"], r["played2"]) == (3, 4) and near(r["value"] + 1, 1),
            f"a line, g {g_}, h {h}: gap {r['gap']:.6e}, by hand {h / 4 / v:.6e}; optimal plans have {r['set1']} and {r['set2']} dimensions; F1 {r['F1']:.6f}")
        say(abs(r["gap_low"] - max(a, 0)) < 1e-14 and near(r["gap_high"], b), f"    its bounds over the line {r['gap_low']:.3e} to {r['gap_high']:.3e}, by hand {max(a, 0):.3e} to {b:.3e}")
    # the same with h = -1/4: the middle of the line isn't optimal any more. The row loses 5/4 s - 3/8, so s runs from 0.3 to 0.5. The weights
    # alone put the centre on the edge at 0.3. With the loss, 1/s - 1/(1/2 - s) + 1/(s - 0.3) = 0: 3 s^2 - 1.6 s + 0.15 = 0
    write(f, matrix_game([[1, -1, -1], [-1, 1, 1], [0, -0.5, 0.75]]), [0, 1])
    r = measure(f)
    at = (1.6 + math.sqrt(2.56 - 1.8)) / 6
    say(r["gap"] is None and r["edge"] == 1 and near(r["gap_slack"], (1.25 * at - 0.375) / 2) and r["proof"]["inside"] < 1e-15 and r["proof"]["outside"] > 1e-3 and r["played1"] == 3,
        f"the middle of the line cut off: gap {r['gap']}, {r['edge']} on the edge; with the losses' logs {r['gap_slack']:.6f}, by hand {(1.25 * at - 0.375) / 2:.6f}")
    # chance picks one of two matching pennies, the second worth e; the row player also has a choice between two equal actions after winning the first.
    # Per game the singular value is 1/2 * 2 * worth, so F1 = e. Both see which game it is.
    for e in (0.5, 1e-3, 1e-6):
        write(f, ("chance", [(0.5, matrix_game([[1, -1], [-1, 1]])), (0.5, matrix_game([[e, -e], [-e, e]], 2, 3))]), [0, 1, 0, 1])
        r = measure(f)
        say(near(r["F1"], e) and r["zeros"] == 0 and r["gap"] is None and (r["free1"], r["free2"]) == (2, 2), f"two games, one worth {e}: F1 {r['F1']:.9e}, free {r['free1']} and {r['free2']}")
    # matching pennies where both have every action twice: a square of 3 by 3 directions with rank 1, so 2 zeros, and lines of 2 dimensions
    write(f, matrix_game([[1, 1, -1, -1]] * 2 + [[-1, -1, 1, 1]] * 2), [0, 1])
    r = measure(f)
    say(r["zeros"] == 2 and r["kept"] == 1 and (r["set1"], r["set2"]) == (2, 2) and near(r["F1"], 1), f"every action twice: {r['zeros']} zeros, {r['set1']} and {r['set2']} dimensions")
    # after `in`, which loses 0.1 a visit, a second choice: the gap is the loss with the better one below, per visit of the first infoset only
    write(f, (0, 0, [("end", 0.0), (1, 1, [(0, 2, [("end", -0.1), ("end", -0.7)]), (0, 2, [("end", -0.1), ("end", 0.3)])])]), [0, 1, 0])
    r = measure(f)
    say(r["played1"] == 2 and near(r["gap"], 0.1) and r["F1"] is None, f"best play below: gap {r['gap']:.6f}, by hand 0.1; player 1 has no direction, F1 {r['F1']}; player 2 plays {r['played2'] - 1} of 2")
    # F2 by hand. Two public games worth 1 and e, reached with 0.9 and 0.1: the singular values are 2 x worth over the range 2, however rare.
    # F1 sees the rarity: 0.1 e / 0.9
    for e in (0.5, 1e-4):
        write(f, ("chance", [(0.9, matrix_game([[1, -1], [-1, 1]])), (0.1, matrix_game([[e, -e], [-e, e]], 2, 3))]), [0, 1, 0, 1])
        r = measure(f)
        say(near(r["F2"], e) and near(r["F2_max"], 1) and r["F2_kept"] == 2 and near(r["F1"], e / 9), f"a rare game worth {e}: F2 {r['F2']:.9g}, largest {r['F2_max']:.9g}, kept {r['F2_kept']}; F1 {r['F1']:.6g}")
    # the row player picks the game: reach 1/2 for its own infoset and for the other's, which cancel; its first choice has no pull
    write(f, (0, 0, [matrix_game([[1, -1], [-1, 1]], 1, 2), matrix_game([[0.25, -0.25], [-0.25, 0.25]], 3, 4)]), [0, 0, 1, 0, 1])
    r = measure(f)
    say(near(r["F2"], 0.25) and near(r["F2_max"], 1) and r["F2_kept"] == 2, f"a chosen game: F2 {r['F2']:.9g}, largest {r['F2_max']:.9g}, kept {r['F2_kept']}")
    # one shot, 2 and 3 equally likely types, each pair worth V times matching pennies: everyone plays 1/2, K is V/6 times [[1, -1], [-1, 1]], so the
    # singular values are sqrt 6 / range x 2 / 6 x those of V, and V has 4 and 2. The third type has nothing at stake
    V, types = [[3, 1, 0], [1, 3, 0]], []
    for a in range(2):
        for b in range(3):
            types.append((1 / 6, matrix_game([[V[a][b], -V[a][b]], [-V[a][b], V[a][b]]], a, 2 + b)))
    write(f, ("chance", types), [0, 0, 1, 1, 1])
    r = measure(f)
    say(near(r["F2"], 0.5) and near(r["F2_max"], 4 / 3 / math.sqrt(6)) and r["F2_kept"] == 2, f"types: F2 {r['F2']:.9g}, by hand 0.5; largest {r['F2_max']:.9g}, by hand {4 / 3 / math.sqrt(6):.9g}; kept {r['F2_kept']}")
    # a game where F2 does depend on the plan. Half the time a plain game worth 0.1 (singular value 0.1). Otherwise the row player picks one worth 1
    # with s or one worth 1/2, unseen by the other, and plays 1/2 + d in the first and 1/2 - 2 d s / (1 - s) in the second: all of these are optimal.
    # An infoset with probabilities q, 1 - q has rows of length sqrt(q^2 + (1 - q)^2), so the other singular value is
    # sqrt(2 s (q^2 + (1 - q)^2) + 2 (1 - s) / 4 (r^2 + (1 - r)^2)), and with d the pick itself pulls: its two sides differ by
    # D = (2q - 1) - (2r - 1) / 2, which adds (s^2 + (1 - s)^2) D^2 / 2 under the root (left out in my first version of this sum)
    write(f, ("chance", [(0.5, (0, 0, [matrix_game([[1, -1], [-1, 1]], 1, 3), matrix_game([[0.5, -0.5], [-0.5, 0.5]], 2, 3)])), (0.5, matrix_game([[0.1, -0.1], [-0.1, 0.1]], 4, 5))]), [0, 0, 0, 1, 0, 1])
    g = Game(f)
    S, _, _ = supports(g)
    for pick, d in ((0.5, 0.0), (0.3, 0.1), (0.7, 0.05)):
        q, r_ = 0.5 + d, 0.5 - 2 * d * pick / (1 - pick)
        way = [{0: (pick, 1 - pick), 1: (q, 1 - q), 2: (r_, 1 - r_), 4: (0.5, 0.5)}, {3: (0.5, 0.5), 5: (0.5, 0.5)}]
        plan = [[Q(1)] + [Q(0)] * (n - 1) for n in g.n]
        for p in (0, 1):
            for i in g.order(p):
                for j, v in zip(g.p[p].acts[i], way[p][g.file[p][i]]):
                    plan[p][j] = plan[p][g.p[p].up[i]] * Q(v)
        D = (2 * q - 1) - (2 * r_ - 1) / 2
        got, by = by_reach(g, S, plan), 0.1 / math.sqrt(2 * pick * (q * q + (1 - q) ** 2) + (1 - pick) / 2 * (r_ * r_ + (1 - r_) ** 2) + (pick * pick + (1 - pick) ** 2) * D * D / 2)
        say(near(got["F2"], by) and got["F2_kept"] == 2 and proof(g, S, plan)["inside"] < 1e-15, f"F2 that depends on the plan: {got['F2']:.9g}, by hand {by:.9g}")
    hand_free(f, say, near)
    f.unlink()
    import t36_games as G
    for game, F, gap, share, played in (("duel:seed=2768", 0.00033, None, 0.415, 12), ("duel:seed=1505", 1.0, 1.7e-7, 0.0011, 8)):
        raw = G.export(game)
        raw.save(f)
        r = measure(f, raw.range)
        f.unlink()
        say(float(f"{r['F1']:.2g}") == F and (gap is None and r["gap"] is None or gap is not None and float(f"{r['gap']:.2g}") == gap) and r["played1"] + r["played2"] - 2 == played,
            f"{game}: F1 {r['F1']:.6g} (pilot {F}), gap {r['gap']} (pilot {gap}), {r['played1'] + r['played2'] - 2} played (pilot {played}); proof {r['proof']}")
    print("all as worked out" if not bad else f"{bad} FAILED")
    return bad


# ---------------------------------------------------------------- the chosen games


def table(name):
    with gzip.open(ROOT / "results" / name, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def reference():
    """Both exploring games, and the 1st, 6th, ... 26th of the others in the file's order. Only the names are read here"""
    names = list(dict.fromkeys(r["game"] for r in table("t36-reference.csv.gz")))
    others = [g for g in names if g not in TWO and g not in SKIP]
    return [(g, 0) for g in TWO + others[:26:5]]


SKIP = ["leduc:ranks=4:cap=1+skew:1:2880", "signal:seed=3066+noise:0.03:8102"]  # exploring games by the plan, not solved ones


def down():
    rows = table("t36-down.csv.gz")
    return [(g, n) for g in TWO for n in sorted({int(r["n"]) for r in rows if r["game"] == g} - {0})[::7]]


def more():
    """14 further signal removals the coordinator named, those of them that `down` ran"""
    there = {int(r["n"]) for r in table("t36-down.csv.gz") if r["game"] == TWO[1]}
    return [(TWO[1], n) for n in (7, 11, 12, 13, 18, 19, 20, 24, 27, 33, 34, 1076, 1087, 2377) if n in there]


CHOSEN = dict(reference=reference, down=down, more=more)


def own_path(game, n):
    return OWN / f"{game.replace(':', '_').replace('+', '-').replace('=', '')}-{n}.json"


def own_one(job):
    game, n = job
    idle()
    import t36_games as G
    p = own_path(game, n)
    if p.exists():
        return f"{game} {n}: there"
    raw = G.removed(game, n) if n else G.base(game)
    f = OWN / f"{os.getpid()}.tree"
    raw.save(f)
    try:
        r = measure(f, raw.range)
    except Exception as e:
        return f"{game} {n}: FAILED {type(e).__name__}: {e}"
    finally:
        f.unlink()
    p.with_suffix(".tmp").write_text(json.dumps(dict(game=game, n=n, **r)))
    p.with_suffix(".tmp").replace(p)
    return line(json.loads(p.read_text()))


def line(r):
    f = lambda v: "none" if v is None else f"{v:.6g}"
    a, b, c = r["proof"], r["proof_centre"], r["proof_slack_centre"]
    return (f"{r['game']} {r['n']}: played {r['played1']}/{r['seqs1']} {r['played2']}/{r['seqs2']}, free {r['free1']} {r['free2']}, optimal plans' dimensions {r['set1']} {r['set2']}, F1 {f(r['F1'])}, "
            f"zeros {r['zeros']} (next {f(r['cut'])}), F2 {f(r['F2'])}, largest {f(r['F2_max'])}, kept {r['F2_kept']} (next {f(r['F2_cut'])}), gap {f(r['gap'])} ({r['edge']} on an edge, {r['ties']} ties), with losses {f(r['gap_slack'])} ({r['ties_slack']} ties), any plan [{f(r.get('gap_low'))}, {f(r.get('gap_high'))}], "
            f"skipped {r['skipped']}\n    proof: inside {a['inside']:.0e}, outside {a['outside']:.1e}, weight {a['weight']:.1e}; centre {b['inside']:.0e} {b['outside']:.1e} {b['weight']:.1e}; "
            f"with losses {c['inside']:.0e} {c['outside']:.1e} {c['weight']:.1e}; errors {r['newton']:.0e} {r['newton_slack']:.0e}; {r['programs']} programs, {r['seconds']:.0f} s")


def own(which):
    from concurrent.futures import ProcessPoolExecutor

    from t34_runs import room, training
    now = training() or 0
    if now > 24.7:
        sys.exit(f"training at {now:.1f} s an iteration: not started")
    OWN.mkdir(parents=True, exist_ok=True)
    jobs, failed = CHOSEN[which](), 0
    print(len(jobs), "games", flush=True)
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:               # t36_games asks t36_traits for the `unused` removal, whose programs fail after mine
        for k in range(0, len(jobs), 2):
            room()                                                              # waits while the training is slowed down
            for text in pool.map(own_one, jobs[k:k + 2]):
                failed += "FAILED" in text
                print(text, flush=True)
    return failed


def compare(which):
    """My values beside the stored ones. `centre` is my middle of the optimal plans with the losses' logs, `edge` the one of the weights alone"""
    stored = {(r["game"], int(r.get("n") or 0)): r for r in table(dict(reference="t36-reference.csv.gz", down="t36-down-traits.csv.gz", more="t36-down-traits.csv.gz")[which])}
    num = lambda v: None if v in ("", "nan", None) else float(v)
    off = lambda a, b: 0.0 if a is None and b is None else math.inf if a is None or b is None else abs(a / b - 1)
    worst, bad = dict(F1=0.0, F2=0.0, F2_max=0.0, gap=0.0, weight=0.0, top=0.0), 0
    for g, n in CHOSEN[which]():
        m, s = json.loads(own_path(g, n).read_text()), stored[g, n]
        whole = dict(played1=m["played1"] - 1, played2=m["played2"] - 1, free1=m["free1"], free2=m["free2"], dim1=m["set1"], dim2=m["set2"], F1_zeros=m["zeros"], F1_kept=m["kept"], F2_kept=m["F2_kept"], unplayed=m["unplayed"], ties=m["ties_slack"])
        wrong = {k: (v, s["wide_" + k]) for k, v in whole.items() if v != int(float(s["wide_" + k]))}
        real = dict(F1=(m["F1"], num(s["wide_F1"])), F2=(m["F2"], num(s["wide_F2"])), F2_max=(m["F2_max"], num(s["wide_F2_max"])), gap=(m["gap_slack"], num(s["wide_gap"])), weight=(m["proof_slack_centre"]["weight"], num(s["wide_weight"])),
                    top=(m["top_over_span"] if m["F1"] else None, num(s["wide_F1_max"])))
        rel = {k: off(*v) for k, v in real.items()}
        worst = {k: max(v, rel[k]) for k, v in worst.items()}
        bad += bool(wrong) or max(rel.values()) > 1e-6
        f = lambda v: "none" if v is None else f"{v:.7g}"
        print(f"{g} {n}: F1 {f(real['F1'][0])} / {f(real['F1'][1])}, zeros {m['zeros']} / {s['wide_F1_zeros']}, F2 {f(m['F2'])} / {f(real['F2'][1])}, largest {f(m['F2_max'])} / {f(real['F2_max'][1])}, kept {m['F2_kept']} / {s['wide_F2_kept']}, gap {f(real['gap'][0])} / {f(real['gap'][1])} (weights alone {f(m['gap'])}, {m['edge']} on an edge; "
              f"any optimal plan {f(0.0 if m['edge'] else m.get('gap_low'))} to {f(m.get('gap_high'))}), played {whole['played1']} {whole['played2']} / {s['wide_played1']} {s['wide_played2']}, "
              f"relative differences {' '.join(f'{k} {v:.0e}' for k, v in rel.items())}{'  DIFFERS ' + str(wrong) if wrong or max(rel.values()) > 1e-6 else ''}")
    print(f"{which}: {len(CHOSEN[which]())} games, {bad} differ; largest relative differences {worst}")
    return bad


# ---------------------------------------------------------------- how much they depend on the plan

SIX = [(TWO[0], 0), (TWO[1], 0), (TWO[1], 12), (TWO[1], 13), (TWO[1], 18), (TWO[1], 2377)]


def others(job):
    """F2 and the smallest gap at 20 other plans inside the optimal sets: the middle and a random corner, the corner's weight 0.1 to 0.9"""
    game, n = job
    done = OWN / f"plans-{own_path(game, n).name}"
    if done.exists():
        return json.loads(done.read_text())
    idle()
    import t36_games as G
    raw, f = G.removed(game, n) if n else G.base(game), OWN / f"plans-{os.getpid()}.tree"
    raw.save(f)
    g = Game(f, raw.range)
    f.unlink()
    S, inner, _ = supports(g)
    K = flat(g, S)[1]
    mid = [snapped(g, p, S, centre(g, p, S, snapped(g, p, S, inner[p])[0], K[p].shape[1], True)[0])[0] for p in (0, 1)]
    rng, rows = np.random.default_rng(36), []
    out = [[j for j in range(g.n[p]) if j not in set(S[p])] for p in (0, 1)]

    def row(plan, share):
        by = gaps(g, S, plan)[0]
        check = proof(g, S, plan)
        r = by_reach(g, S, plan)
        return dict(share=share, F2=r["F2"], F2_max=r["F2_max"], kept=r["F2_kept"], gap=min((v for v in by.values() if v > 1e-13), default=None), inside=check["inside"], outside=check["outside"], weight=check["weight"])

    for k in range(20):
        plan, share = [], float(rng.uniform(0.1, 0.9))
        for p in (0, 1):
            F, c = g.program[p], [Q(0)] * g.program[p].size
            for j in S[p]:
                c[j] = Q(float(rng.normal()))
            corner = F.solve(c, F.zeros(out[p], S[1 - p]))[1]
            plan.append(snapped(g, p, S, [(1 - Q(share)) * a + Q(share) * (b if j in set(S[p]) else 0) for j, (a, b) in enumerate(zip(mid[p], corner))])[0])
        rows.append(row(plan, share))
    r = dict(game=game, n=n, middle=row(mid, 0.0), others=rows)
    done.write_text(json.dumps(r))
    return r


def plans():
    from concurrent.futures import ProcessPoolExecutor

    from t34_runs import training
    assert (training() or 0) <= 24.7
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:               # t36_games asks t36_traits for the `unused` removal, whose programs fail after mine
        for r in pool.map(others, SIX):
            print(f"{r['game']} {r['n']}")
            for k in ("F2", "F2_max", "gap"):
                if r["middle"][k] is None:
                    print(f"    {k:6s} none: every action is played")
                    continue
                v = sorted(x[k] for x in r["others"])
                print(f"    {k:6s} middle {r['middle'][k]:.4g}; 20 others: smallest {v[0]:.4g}, median {(v[9] + v[10]) / 2:.4g}, largest {v[-1]:.4g}; spread {max(abs(x / r['middle'][k] - 1) for x in v):.0e}")
            print(f"    kept {sorted({x['kept'] for x in r['others']})}, losses inside at most {max(x['inside'] for x in r['others']):.0e}, outside at least {min(x['outside'] for x in r['others']):.0e}, "
                  f"weights at least {min(x['weight'] for x in r['others']):.0e}", flush=True)


def lists():
    """The supports as lists, as far as that goes. The tables only hold counts, but the removal `unused` cuts actions that t36_traits.py calls
    unused out of the tree. Named by the lab's infoset number and the action's letter, everything left must be in my largest supports. More
    may be cut than I would cut: t36_games says that this list comes from a UCF run, so from one equilibrium and not from all of them"""
    import t36_games as G
    bad = 0
    for game in TWO:
        n = next(r["n"] for r in G.removals(game) if r["kind"] == "unused")
        raw, cut, f = G.base(game), G.removed(game, n), OWN / f"lists-{os.getpid()}.tree"
        cut.save(f)
        left = Game(f, raw.range)
        raw.save(f)
        g = Game(f, raw.range)
        f.unlink()
        S = supports(g)[0]

        def names(r, h, some):
            """{(player, infoset's number, letter)} for the sequences in some[p]"""
            return {(p, int(r.ids[h.file[p][h.p[p].at[j]]]), r.acts[h.file[p][h.p[p].at[j]]][j - h.p[p].acts[h.p[p].at[j]][0]]) for p in (0, 1) for j in some[p] if j}

        # an infoset behind an action the other never plays goes with that action
        seen = [[j for j in S[p] if j and set(g.p[p].seen[g.p[p].at[j]]) & set(S[1 - p])] for p in (0, 1)]
        mine, theirs = names(raw, g, seen), names(cut, left, [range(k) for k in left.n])
        bad += not theirs <= mine
        print(f"{game}, removal {n}: {len(mine)} actions that I find played, where the other's played actions lead to (of {len(S[0]) + len(S[1]) - 2}); the cut tree has {len(theirs)}. "
              f"In the cut tree but not mine: {sorted(theirs - mine)}. Mine but cut: {sorted(mine - theirs)}")
    return bad


# ---------------------------------------------------------------- free actions

PLAIN = "leduc:cap=1"
THREE = [TWO[0], PLAIN, TWO[1]]
CALL = (54, "c")                                                               # P2 with 2, after c
CLASSES = ("free", "always played", "never played", "not reached by its player")


def share(g, S, p, j, sign, x):
    """The smallest (sign 1) or largest (-1) share of sequence j at its infoset over p's optimal plans that reach it. A ratio's extreme r is where
    the best of weight(j) - r weight(parent) over all optimal plans is 0: start from a plan's share and take the better plan's until that holds"""
    F, u = g.program[p], g.p[p].up[g.p[p].at[j]]
    zero, r = F.zeros([k for k in range(g.n[p]) if k not in set(S[p])], S[1 - p]), x[j] / x[u]
    for _ in range(60):
        c = [Q(0)] * F.size
        c[j], c[u] = Q(sign), -sign * r
        x = F.solve(c, zero)[1]
        if sign * (x[j] - r * x[u]) >= -1e-15 or x[u] < 1e-11:
            return float(r)
        r = x[j] / x[u]
    return math.nan


def without(g, S, p, gone, aim=None):
    """p's optimal plan with the sequences `gone` at 0 that has the largest weight on sequence `aim`; None if there is no such plan. First their
    weight is made as small as it goes, which always has an answer (HiGHS can fail on a program without one instead of saying so)"""
    F = g.program[p]
    zero = F.zeros([k for k in range(g.n[p]) if k not in set(S[p])], S[1 - p])
    gone = [j for j in gone if j in set(S[p])]
    x = None
    if gone:
        c = [Q(0)] * F.size
        for j in gone:
            c[j] = Q(1)
        x = F.solve(c, zero)[1]
        least = float(sum(x[j] for j in gone))
        if least > 1e-12:
            if least < SURE_WEIGHT:
                print("doubtful: smallest weight", least, "of", p, gone, flush=True)
            return None
    c = [Q(0)] * F.size
    if aim is not None:
        c[aim] = Q(-1)
    _, x, vp, vd = F.solve(c, zero + gone)
    assert max(vp, vd) < 1e-12, (vp, vd, p, gone)
    return x


def kind_of(g, S, mid, by, p, j):
    """One action's class and figures. mid: both players' centres, by: the gaps there"""
    me, s = g.p[p], set(S[p])
    i = me.at[j]
    u, rest = me.up[i], [k for k in me.acts[i] if k != j]
    out = dict(own=float(mid[p][u]), others=float(g.reach(p, i, mid[1 - p])), met=any(o in set(S[1 - p]) for o in me.seen[i]), choices=len(me.acts[i]), played=len(s & set(me.acts[i])),
               spare=True, centre=None, low=None, high=None, reach0=None, reach1=None, gap=None)
    if u not in s:
        return out | {"class": CLASSES[3]}
    out["centre"] = float(mid[p][j] / mid[p][u])
    if j not in s:
        return out | {"class": CLASSES[2], "low": 0.0, "high": 0.0, "gap": by.get((p, j))}
    if out["played"] == 1:
        return out | {"class": CLASSES[1], "low": 1.0, "high": 1.0, "reach0": 0.0, "spare": without(g, S, p, [j]) is not None, "reach1": float(without(g, S, p, [], u)[u])}
    for name, gone, sign in (("reach0", [j], 1), ("reach1", rest, -1)):
        x = without(g, S, p, gone, u)
        assert x is None or abs(g.losses(1 - p, x)[1][0] + g.losses(p, mid[1 - p])[1][0]) < 1e-12    # it is optimal: the other gets no more than the value
        if name == "reach0":
            out["spare"] = x is not None                                       # some optimal plan doesn't play it, whether it gets there or not
        out[name] = float(x[u]) if x else 0.0                                  # the infoset's largest weight with the action never (0) or always (1) taken there
    out["low"] = 0.0 if out["reach0"] > SURE_WEIGHT else share(g, S, p, j, 1, mid[p])
    out["high"] = 1.0 if out["reach1"] > SURE_WEIGHT else share(g, S, p, j, -1, mid[p])
    out["doubt"] = [k for k in ("reach0", "reach1") if 1e-13 < out[k] <= SURE_WEIGHT] + [k for k, v in (("low", out["low"]), ("high", 1 - out["high"])) if 0 < v < 1e-9]
    return out | {"class": CLASSES[0] if out["reach0"] > SURE_WEIGHT else CLASSES[1]}


def middle(g):
    S, inner, _ = supports(g)
    K = flat(g, S)[1]
    mid = [snapped(g, p, S, centre(g, p, S, snapped(g, p, S, inner[p])[0], K[p].shape[1], True)[0])[0] for p in (0, 1)]
    return S, [k.shape[1] for k in K], mid


def worst_new(g, mid, p, gone, h, S2, most=5000):
    """h is the game g without some actions, `gone` those of player p, S2 h's supports. The largest loss in the full game, over the range, of a plan of
    the other player q that is optimal in h. In the full game's own terms: q plays nothing outside its support in h, p loses nothing on its own, and
    p's losses t >= 0 stay for all actions but `gone`, whose losses may be negative. What p gains by playing one of those, j, and then a fixed way to go
    on is minus the losses of all these steps. So one program for every pure way to go on after j, and the best of them is the largest gain with j.
    Returns the loss of a plan for the best ways of all j together, from the tree, and the sum of the largest gains, which no plan can pass"""
    q, me = 1 - p, g.p[p]
    H, n = g.program[q], g.program[q].size
    best = g.losses(p, mid[q])[1][0]
    at = [{(g.file[r][g.p[r].at[j]], g.act[r][j]): j for j in range(1, g.n[r])} for r in (0, 1)]
    to = [[0] + [at[r][h.file[r][h.p[r].at[j]], h.act[r][j]] for j in range(1, h.n[r])] for r in (0, 1)]    # h's sequences in g
    zero = [to[q][j] for j in range(h.n[q]) if j not in set(S2[q])] + [H.t + to[p][j] for j in S2[p] if j]
    here = {h.file[q][i] for i in range(len(h.p[q].up))}
    zero += [j for j in range(1, g.n[q]) if g.file[q][g.p[q].at[j]] in here and j not in set(to[q])]        # q's own cut actions
    low = list(H.low)
    for j in gone:
        low[H.t + j] = None
    high = [None] * n
    for k in zero:
        high[k] = Q(0)

    def solve(ways):
        """ways: [(j, how p goes on)] -> the largest sum of the gains, q's plan"""
        c = [Q(0)] * n
        for j, way in ways:
            for k in way:
                c[H.t + k] += g.big[p][me.at[k]]
            while j:
                c[H.t + j] += g.big[p][me.at[j]]
                j = me.up[me.at[j]]
        z, vp, vd = lp(c, H.table, H.b, low, high)
        assert vp < 1e-12 and vd < 1e-9, (vp, vd)
        return -sum(a * b for a, b in zip(c, z)) + Q(vd), z[:g.n[q]]          # with the gap to the dual bound, so nothing is larger

    left = h.losses(p, h.program[q].solve(h.program[q].value)[1])[1][0]        # what p gets in h
    total, plan, tops, count = Q(0), None, [], 0
    for j in gone:
        ways = after(g, p, j, most)
        assert ways is not None, "too many ways to go on"
        some = [(*solve([(j, way)]), way) for way in ways]
        count += len(ways)
        top = max(some, key=lambda x: x[0])
        tops.append((j, top[2]))
        total += max(top[0], 0)
        loss = g.losses(p, top[1])[1][0]
        if plan is None or loss > plan:
            plan = loss
    if len(gone) > 1:
        plan = max(plan, g.losses(p, solve([(j, w) for j, w in tops])[1])[1][0])
    scale = float(g.unit / g.span)
    return float(plan - best) * scale, float(left + total - best) * scale, count


def spots(raw, g):
    """{(the lab's infoset number, the action's letter): (player, sequence)}"""
    out = {}
    for p in (0, 1):
        for j in range(1, g.n[p]):
            f = g.file[p][g.p[p].at[j]]
            out[int(raw.ids[f]), raw.acts[f][g.act[p][j]]] = p, j
    assert len(out) == sum(g.n) - 2
    return out


def switching(game):
    """{(infoset, letter): dict(rule: flips), where} from the stored table"""
    out = {}
    for r in table("t36-moves.csv.gz"):
        if r["game"] == game:
            x = out.setdefault((int(r["infoset"]), r["action"]), dict(where=r["where"], rules={}, windows=0))
            x["rules"][r["rule"]] = x["rules"].get(r["rule"], 0) + int(r["flips"])
            x["windows"] += 1
    return out


def opened(game, n=0, cut=(), keep=None):
    """The game's tree by t36_games, and my reading of it. cut: (infoset, letter) to leave out"""
    import t36_games as G
    raw, f = keep or (G.removed(game, n) if n else G.base(game)), OWN / f"free-{os.getpid()}.tree"
    raw.save(f)
    at = {int(i): k for k, i in enumerate(raw.ids)}
    g = Game(f, raw.range, {(at[i], raw.acts[at[i]].index(a)) for i, a in cut})
    f.unlink()
    return raw, g


def hand_free(f, say, near):
    """Three small games for the classes, the joint cuts and the new optimal plans; numbers are the infosets' and the actions' places"""
    def look(root, infosets):
        g = Game(write(f, root, infosets))
        S, dims, mid = middle(g)
        by = gaps(g, S, mid)[0]
        at = {(g.file[p][g.p[p].at[j]], g.act[p][j]): (p, j) for p in (0, 1) for j in range(1, g.n[p])}
        return g, S, dims, mid, at, {x: kind_of(g, S, mid, by, *pj) for x, pj in at.items()}

    def new(g, mid, at, *gone):
        p = at[gone[0]][0]
        h = Game(f, g.span, set(gone))
        r = worst_new(g, mid, p, [at[x][1] for x in gone], h, supports(h)[0])
        assert near(r[0], r[1], 1e-5) or abs(r[0]) < 1e-9 > abs(r[1]), r
        return r[0]
    # the line with s from 0.3 to 0.5: the column player plays 1/2, s, 1/2 - s. So L is always 1/2, R from 0.3 to 0.5, and R' from 0 to 0.2 is free.
    # Without R' the row player still has to play its two good rows half and half: nothing new
    g, S, dims, mid, at, k = look(matrix_game([[1, -1, -1], [-1, 1, 1], [0, -0.5, 0.75]]), [0, 1])
    c = [k[1, a] for a in range(3)]
    say([x["class"] for x in c] == ["always played"] * 2 + ["free"] and all(near(a, b, 1e-12) for x, y in zip(c, ((0.5, 0.5), (0.3, 0.5), (0, 0.2))) for a, b in zip((x["low"], x["high"]), y) if b)
        and c[2]["low"] == 0 and k[0, 2]["class"] == "never played", f"shares on the line: {[(x['class'], round(x['low'], 9), round(x['high'], 9)) for x in c]}")
    say(abs(new(g, mid, at, (1, 2))) < 1e-9 and largest(g, S, 1, [at[1, 2][1], at[1, 1][1]])[0] == [(at[1, 2][1],)], "    without R' the row player has no new plan; R and R' can't both go")
    # the row player gets 0 for its first row and 0 or -1 for its second. The column player may play anything, the row player only row 1.
    # Without column 2 any row plan is optimal, and the second row loses 1, the whole range. Both columns are free, but not together
    g, S, dims, mid, at, k = look(matrix_game([[0, 0], [0, -1]]), [0, 1])
    fits, never = largest(g, S, 1, [at[1, 1][1], at[1, 0][1]])
    say(all((k[1, a]["class"], k[1, a]["low"], k[1, a]["high"]) == ("free", 0, 1) for a in (0, 1)) and k[0, 0]["class"] == "always played" and dims == [0, 1] and near(new(g, mid, at, (1, 1)), 1)
        and abs(new(g, mid, at, (1, 0))) < 1e-9 and len(fits) == 2 and fits[0] == (at[1, 1][1],) and never == [{at[1, 0][1], at[1, 1][1]}], "two free columns, one a threat: cutting it lets a plan in that loses 1; both together can't go")
    # out for 0, or in and then matching pennies: out and in are free. After `in` both sides are always 1/2, yet a plan that stays out plays neither.
    # Without one of them the other player may guess the other one always, which loses 1 of the range 2 in the full game
    g, S, dims, mid, at, k = look((0, 0, [("end", 0.0), matrix_game([[1, -1], [-1, 1]], 1, 2)]), [0, 0, 1])
    say([k[x]["class"] for x in ((0, 0), (0, 1), (1, 0), (1, 1))] == ["free", "free", "always played", "always played"] and all(near(k[1, a]["low"], 0.5) and near(k[1, a]["high"], 0.5) for a in (0, 1))
        and without(g, S, 0, [at[1, 0][1]]) is not None and near(new(g, mid, at, (1, 0)), 0.5), "in or out: 1/2 whenever it comes in, and still an optimal plan without one side; cutting that side lets in a plan that loses 1/2")
    # a threat nobody carries out: player 1 stays out for 0; after `in` player 2 gives it -1 or -2 or +1. Player 2's infoset isn't reached: it may play
    # the third action up to 1/2 (against -1) or 2/3 (against -2). All three are free although nothing there is ever seen; none reaches 1 but the first two
    g, S, dims, mid, at, k = look((0, 0, [("end", 0.0), (1, 1, [("end", -1.0), ("end", -2.0), ("end", 1.0)])]), [0, 1])
    c = [k[1, a] for a in range(3)]
    say([x["class"] for x in c] == ["free"] * 3 and [x["met"] for x in c] == [False] * 3 and [round(x["high"], 9) for x in c] == [1, 1, round(2 / 3, 9)] and k[0, 1]["class"] == "never played", "an infoset the other never comes to: all three actions free")


def largest(g, S, p, X):
    """The largest subsets of X (sequences of p, the most wanted first) that some optimal plan leaves at 0 together, and the smallest sets that none does"""
    from itertools import combinations
    if without(g, S, p, X):
        return [tuple(X)], []
    never = []
    for k in range(1, min(len(X), 3) + 1):                                      # what holds a clash clashes too; those of four and more show up below
        never += [set(c) for c in combinations(X, k) if not any(n <= set(c) for n in never) and without(g, S, p, c) is None]
    for k in range(len(X), -1, -1):
        fits = [c for c in combinations(X, k) if not any(n <= set(c) for n in never) and without(g, S, p, c) is not None]
        if fits:
            return fits, never


def joint(game, raw, g, S, dims, mid, gone):
    """The game without `gone` ({(infoset, letter)}): its value, the dimensions of both optimal sets, and what new optimal plans of each player lose in the full game"""
    at = spots(raw, g)
    _, h = opened(game, cut=gone, keep=raw)
    S2, dims2, mid2 = middle(h)
    mine = [[at[x][1] for x in gone if at[x][0] == p] for p in (0, 1)]
    out = dict(cut=sorted(gone), value=float(g.losses(0, mid[1])[1][0] * g.unit), value_cut=float(h.losses(0, mid2[1])[1][0] * h.unit), dims=dims, dims_cut=dims2,
               infosets=[len(x.up) for x in g.p], infosets_cut=[len(x.up) for x in h.p], played=[len(s) - 1 for s in S], played_cut=[len(s) - 1 for s in S2], proof=proof(h, S2, mid2))
    for q in (0, 1):
        start = time.time()
        loss, top, ways = worst_new(g, mid, 1 - q, mine[1 - q], h, S2) if mine[1 - q] else (0.0, 0.0, 0)
        out[f"new{q + 1}"] = dict(loss=loss, bound=top, ways=ways, seconds=time.time() - start)
    return out


def alone(game, raw, g, mid, x):
    """The game's value without one action: what each player surely gets there with a plan of the cut game, counted on the tree in fractions, over the
    range and against the full game's value. Two numbers that agree leave no doubt, whatever the programs did"""
    h = opened(game, cut={x}, keep=raw)[1]
    plan = [h.program[p].solve(h.program[p].value)[1] for p in (0, 1)]
    full = (-g.losses(1, mid[0])[1][0], g.losses(0, mid[1])[1][0])
    cut_ = (-h.losses(1, plan[0])[1][0], h.losses(0, plan[1])[1][0])
    return dict(action=x, least=float((cut_[0] - full[1]) * g.unit / g.span), most=float((cut_[1] - full[0]) * g.unit / g.span))


def free_one(game):
    idle()
    done = OWN / f"free-{own_path(game, 0).name}"
    if done.exists():
        return json.loads(done.read_text())
    start = time.time()
    import t36_games as G
    raw, g = opened(game)
    S, dims, mid = middle(g)
    by, at, sw = gaps(g, S, mid)[0], spots(raw, g), switching(game)
    assert not set(sw) - set(at)
    rows = []
    for (i, a), (p, j) in sorted(at.items()):
        if game != TWO[1] or j in set(S[p]) or (i, a) in sw:                    # the signal game: only what is played or switches
            where = G.spoken(raw.labels[g.file[p][g.p[p].at[j]]])
            assert (i, a) not in sw or sw[i, a]["where"] == where, (sw[i, a], where)
            rows.append(dict(game=game, infoset=i, action=a, player=p + 1, where=where) | kind_of(g, S, mid, by, p, j) | dict(rules=sw.get((i, a), {}).get("rules", {}), windows=sw.get((i, a), {}).get("windows", 0)))
    out = dict(game=game, played=[len(s) - 1 for s in S], dims=dims, value=float(g.losses(0, mid[1])[1][0] * g.unit), span=float(g.span), proof=proof(g, S, mid), rows=rows, X=[], fits=[], never=[], cuts=[])
    name = {x: k for k, x in at.items()}
    best = set()
    for p in (0, 1):
        X = sorted((x for x in rows if x["class"] == "free" and x["rules"] and x["player"] == p + 1), key=lambda x: -sum(x["rules"].values()))
        X = [at[x["infoset"], x["action"]][1] for x in X]
        fits, never = largest(g, S, p, X) if X else ([()], [])
        out["X"].append([name[p, j] for j in X]), out["fits"].append([[name[p, j] for j in c] for c in fits]), out["never"].append([sorted(name[p, j] for j in c) for c in never])
        best |= {name[p, j] for j in fits[0]}
    # random corners of the optimal sets must keep to the ranges
    rng, seen = np.random.default_rng(36), 0
    for p in (0, 1):
        F, no = g.program[p], [j for j in range(g.n[p]) if j not in set(S[p])]
        for _ in range(60):
            c = [Q(0)] * F.size
            for j in S[p]:
                c[j] = Q(float(rng.normal()))
            x = F.solve(c, F.zeros(no, S[1 - p]))[1]
            for r in rows:
                q, j = at[r["infoset"], r["action"]]
                u = g.p[p].up[g.p[p].at[j]] if q == p else None
                if u is not None and x[u] > 1e-6:
                    assert r["low"] - 1e-8 <= x[j] / x[u] <= r["high"] + 1e-8, (r, float(x[j] / x[u]))
                    seen += 1
    out["corners"] = seen
    for gone in [best] + ([{CALL}] if "leduc" in game and {CALL} != best else []):
        if gone:
            out["cuts"].append(joint(game, raw, g, S, dims, mid, gone))
    out["alone"] = [alone(game, raw, g, mid, (x["infoset"], x["action"])) for x in rows if x["rules"] and x["played"] > 1 and x["class"] in CLASSES[:2]]
    out["seconds"] = time.time() - start
    done.write_text(json.dumps(out))
    return out


def rate_one(n):
    """What one of Leduc's removals takes away, and the game's value after it by my own programs"""
    idle()
    done = OWN / f"rate-{n}.json"
    if done.exists():
        return json.loads(done.read_text())
    import t36_games as G
    was, now = G.base(TWO[0]), G.removed(TWO[0], n)
    left = {int(i): a for i, a in zip(now.ids, now.acts)}
    gone = [(int(i), a) for i, acts in zip(was.ids, was.acts) if int(i) in left for a in acts if a not in left[int(i)]]
    h = opened(TWO[0], keep=now)[1]
    x = [h.program[p].solve(h.program[p].value)[1] for p in (0, 1)]
    v = [float(h.losses(p, x[1 - p])[1][0] * h.unit) for p in (0, 1)]          # what each gets at best against the other's plan
    r = dict(n=n, gone=gone, value=v[0], error=v[0] + v[1], span=float(h.span))
    done.write_text(json.dumps(r))
    return r


def free():
    from concurrent.futures import ProcessPoolExecutor

    from t34_runs import training
    assert (training() or 0) <= 24.7
    kinds = {}
    for r in table("t36-down.csv.gz"):
        if r["game"] == TWO[0] and r["kind"] in ("action", "history"):
            kinds.setdefault(int(r["n"]), (r["kind"], r["what"], []))
            if r["rule"] == "UCF":
                kinds[int(r["n"])][2].append("unsolved" if r["stuck"] == "True" else "solved" if r["to11"] and float(r["to11"]) <= 10000 else "between")
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:
        big = [pool.submit(free_one, g) for g in (THREE[2], THREE[0], THREE[1])]
        small = [pool.submit(rate_one, n) for n in sorted(kinds)]
        got, rate = {r["game"]: r for r in (x.result() for x in big)}, [x.result() for x in small]
    keep = ["game", "infoset", "action", "player", "where", "class", "low", "high", "centre", "own", "others", "met", "reach0", "reach1", "gap", "spare", "choices", "played", "switches", "flips", "windows"]
    with open(ROOT / "results/t36-free.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keep, extrasaction="ignore")
        w.writeheader()
        for game in THREE:
            r = got[game]
            some = [x for x in r["rows"] if x["class"] == "free" or x["rules"]]
            for x in some:
                w.writerow(x | dict(switches=" ".join(x["rules"]), flips=sum(x["rules"].values())))
            print(f"\n{game}: value {r['value']:.9g}, range {r['span']:.6g}, played {r['played']}, dimensions {r['dims']}, {r['corners']} shares at random corners inside their ranges, {r['seconds']:.0f} s; proof {r['proof']}")
            for c in CLASSES:
                at = [x for x in r["rows"] if x["class"] == c]
                print(f"    {c}: {len(at)} actions, {sum(bool(x['rules']) for x in at)} switch, {sum(x['met'] for x in at)} where the other's equilibria come")
            print("    doubtful:", [(x["infoset"], x["action"], x["doubt"], x["low"], x["high"], x["reach0"], x["reach1"]) for x in r["rows"] if x.get("doubt")])
            print("    switching:")
            for x in sorted((x for x in some if x["rules"]), key=lambda x: -sum(x["rules"].values())):
                print("   ", x["infoset"], x["action"], x["where"], x["rules"], x["class"], *(f"{k} {x[k]:.4g}" if x[k] is not None else f"{k} -" for k in ("low", "high", "centre", "own", "others", "reach0", "reach1", "gap")), "" if x["met"] else "not met")
            for p in (0, 1):
                print(f"    P{p + 1}: X {r['X'][p]}; largest that fit {len(r['fits'][p])}: {r['fits'][p][:6]}; clashes {r['never'][p]}")
            print("    value moves without one action (player 1's, over the range):", {f"{x['action'][0]}{x['action'][1]}": (x["least"], x["most"]) for x in r["alone"]})
            for c in r["cuts"]:
                print("    cut", {k: v for k, v in c.items()})
    seq = {(x["infoset"], x["action"]): x for x in got[TWO[0]]["rows"]}
    v, only = got[TWO[0]]["value"], []
    print("\nremovals of actions and histories:", len(rate))
    for r in rate:
        kind, what, ends = kinds[r["n"]]
        at = [seq[tuple(x)] for x in r["gone"]]
        r |= dict(classes=[x["class"] for x in at], moved=(r["value"] - v) / r["span"], ends=ends, major=next((e for e in ("solved", "unsolved") if 2 * ends.count(e) > len(ends)), "between"))
        if set(r["classes"]) == {"free"}:
            only.append(r["n"])
        print(r["n"], kind, what, "| took", [(x["infoset"], x["action"], x["class"], "-" if x["centre"] is None else float(f"{x['centre']:.3g}"), "met" if x["met"] else "not met", "switches" if x["rules"] else "") for x in at],
              f"| value moves by {r['moved']:.3e} of the range (error {r['error']:.0e})", "|", (ends, r["major"]) if r["n"] in only else "")
    (OWN / "rate-all.json").write_text(json.dumps(rate))
    print("only free:", only)


# ---------------------------------------------------------------- the outcomes


def part(game, n, kind, copy, rule="UCF"):
    """Where t36_runs.py keeps a run's curve: a hash of the job's fields but `what`, and of its length"""
    import hashlib
    job = [("game", game), ("set", "down"), ("n", n), ("kind", kind), ("e", 0.0), ("copy", copy), ("rule", rule), 50000]
    return HOME / "parts" / f"{hashlib.sha256(repr(job).encode()).hexdigest()[:20]}.csv.gz"


def curve(rows, span):
    """rows: dicts with steps, nash_conv, nash_conv_last -> solved by 10,000, stuck at 50,000, the level at the end"""
    best = sorted((int(r["steps"]), min(float(r["nash_conv"]), float(r["nash_conv_last"])) / span) for r in rows)
    first = next((n for n, v in best if v <= 1e-11), None)
    n, v = best[-1]
    assert n == 50000 or v <= 1e-11                                             # a curve ends early only when it is solved
    return first is not None and first <= 10000, v > 1e-11, math.log10(max(v, 1e-16)), first


def outcomes():
    spans, bad, seen = {}, 0, 0
    for g in TWO:
        f = OWN / f"span-{os.getpid()}.tree"
        subprocess.run([LAB(), "export", g, str(f)], check=True, capture_output=True, creationflags=0x40)
        spans[g] = float(Game(f).span)
        f.unlink()
    stored = {}
    for r in table("t36-down.csv.gz"):
        if r["rule"] == "UCF":
            stored.setdefault((r["game"], int(r["n"])), {})[int(r["copy"])] = r
    out = []
    for g, n in down():
        for copy, r in sorted(stored[g, n].items()):
            with gzip.open(part(g, n, r["kind"], copy), "rt") as f:
                rows = list(csv.DictReader(f))
            solved, stuck, end, first = curve(rows, spans[g])
            assert abs(float(rows[0]["range"]) / spans[g] - 1) < 1e-12, (rows[0]["range"], spans[g])
            to11 = float(r["to11"]) if r["to11"] else None
            same = (stuck == (r["stuck"] == "True"), solved == (to11 is not None and to11 <= 10000), abs(end - float(r["end"])) < 1e-6, first == to11)
            bad, seen = bad + (not all(same)), seen + 1
            out.append((g, n, copy, solved, stuck, end))
            if not all(same):
                print("DIFFERS", g, n, copy, solved, stuck, end, first, "stored", r["stuck"], r["to11"], r["end"])
    print(f"{seen} curves of {len(down())} removals: {bad} differ from t36-down.csv.gz; {sum(x[3] for x in out)} solved by 10,000, {sum(x[4] for x in out)} stuck, {sum(not x[3] and not x[4] for x in out)} neither")
    return bad


def LAB():
    import t17_runs
    return t17_runs.LAB


def runs():
    """Copy 1 of the first, middle and last removal of each game: the lab's UCF to 50,000, beside the stored curve"""
    import t17_runs
    import t36_games as G
    from t34_runs import training
    assert (training() or 0) <= 24.7
    stored = {(r["game"], int(r["n"])): r for r in table("t36-down.csv.gz") if r["rule"] == "UCF" and r["copy"] == "1"}
    bad = 0
    for g in TWO:
        ns = [n for x, n in down() if x == g]
        for n in (ns[0], ns[len(ns) // 2], ns[-1]):
            raw, f = G.removed(g, n), OWN / f"run-{os.getpid()}.tree"
            # copy 1, written out here: every payoff times its own 1 + 1e-13 u, one u from default_rng(1) for each node of the file, end or not
            raw.nd["v"] *= 1 + 1e-13 * np.random.default_rng(1).uniform(-1, 1, len(raw.nd))
            raw.save(f)
            q = subprocess.run([LAB(), "run", "--jobs", "1", "--games", f"file:{f}", "--algos", t17_runs.RULES["UCF"], "--est", "full", "--steps", "50000", "--at", "10000,50000"],
                               capture_output=True, text=True, creationflags=0x40)
            f.unlink()
            assert not q.returncode, q.stderr[-400:]
            mine = {int(r["steps"]): r for r in csv.DictReader(x for x in q.stdout.splitlines() if not x.startswith("#"))}
            with gzip.open(part(g, n, stored[g, n]["kind"], 1), "rt") as h:
                theirs = {int(r["steps"]): r for r in csv.DictReader(h)}
            last = max(theirs)
            text, level = [], lambda r: math.log10(max(min(float(r["nash_conv"]), float(r["nash_conv_last"])) / raw.range, 1e-16))
            for at in (10000, 50000):
                a, b = level(mine[at]), level(theirs[at]) if at in theirs else None
                if b is None:                                                   # the stored run ended early, at 1e-12
                    ok = a <= -11 and level(theirs[last]) <= -11
                    text.append(f"at {at}: {a:.6f}; the stored one ended at {last} with {level(theirs[last]):.6f}")
                else:
                    ok = abs(a - b) < 1e-6
                    text.append(f"at {at}: {a:.6f}, stored {b:.6f}")
                bad += not ok
                text[-1] = ("" if ok else "DIFFERS ") + text[-1]
            stuck = level(mine[50000]) > -11
            bad += stuck != (stored[g, n]["stuck"] == "True")
            print(f"{g} {n} ({stored[g, n]['kind']}): {'; '.join(text)}; stuck {stuck}, stored {stored[g, n]['stuck']}", flush=True)
    print("all agree" if not bad else f"{bad} DIFFER")
    return bad


if __name__ == "__main__":
    idle()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "hand":
        sys.exit(hand())
    elif what == "own" and sys.argv[2:] and sys.argv[2] in CHOSEN:
        sys.exit(own(sys.argv[2]))
    elif what == "compare" and sys.argv[2:] and sys.argv[2] in CHOSEN:
        sys.exit(compare(sys.argv[2]))
    elif what in ("outcomes", "runs", "plans", "lists", "free"):
        sys.exit(dict(outcomes=outcomes, runs=runs, plans=plans, lists=lists, free=free)[what]())
    else:
        sys.exit(__doc__)
