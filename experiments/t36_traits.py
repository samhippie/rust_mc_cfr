"""Topic 36: flatness, gaps and the rest at the equilibria of a tree file's game (amendments 5 to 7)

    python experiments/t36_traits.py check          tests -> results/t36-traits-check.txt (about a minute)
    python experiments/t36_traits.py sweep [N]      the equilibria of N other games of topic 17, without UCF: does the algebra hold? -> results/t36-traits-sweep.csv
    python experiments/t36_traits.py reference      30 solved, the 2 exploring and 4 stuck games as they are -> results/t36-reference.csv.gz
    python experiments/t36_traits.py down           every changed game of results/t36-down.csv.gz (its outcomes aren't read) -> results/t36-down-traits.csv.gz

    traits(path, work, span=None, seed=1) -> dict       unused(path, work=None) -> [(infoset number in the file, action index)]

`path` is the game itself. UCF runs on copy `seed` of it (every payoff times its own 1 + 1e-13 u); the equilibria are the file's own. Give
seed=None for a file that is a copy already: ties are then taken up to 1e-11 and weights up to 1e-9 count as none (COPIED). `span`: the payoff range of the ORIGINAL game.

THE EQUILIBRIA. x_p is a player's plan (the products of its own probabilities, one a sequence).
  Every linear program is solved by HiGHS only for its basis. The equations of that basis are solved again, refined with residuals summed
  without rounding, so a vertex is right to double precision. nc: NashConv in the full game over the file's range.
  wide  Every sequence that some equilibrium of its player plays, and none else. Found with proof: a sequence is in if an equilibrium plan was
        found that plays it, and out if an equilibrium plan of the opponent was found against which it loses. One of the two always exists.
        Its plans are the analytic centres of the two sets of equilibrium plans: the largest sum of the logs of the plan's weights and of what the
        opponent's never played sequences lose. So they depend on the game alone, not on UCF and not on the way the set was found.
  near  Per player the equilibrium plan with the least total absolute change from UCF's end point. In a direction that is free, it keeps UCF's
        own weight, however small. So its smallest shares can be UCF's leftovers.
  UCF's end point: the best of its last iterates. A run that stops early (1e-12 of `span`): the last 50. One that reaches 50,000: the
  iterates at the last 5 multiples of 500. `level`: log10 of the better of the run's answer and last iterate; `level_end`: of the end point.

FLATNESS, on the sequences S_1 and S_2 that the two plans play.
  F1  Singular values of N_1^T A N_2 over `span`. N_p: an orthonormal basis of the directions in which p's plan can move on S_p with its flow kept
      (dx_0 = 0, and at every infoset the changes add up to that of the parent). A: the payoffs with chance's probability in. In a one-shot game
      N_p N_p^T takes the plain mean out of every infoset, which is the pilot's measure.
  F2  Singular values of T_1^(1/2) K T_2^(1/2), K topic 18's coupling (t18_map's docstring: K = W_1 A W_2^T, the change of the regret at (I, a)
      with the opponent's regrets at (J, b), before the weights), T_p = diag(x_I / (c_I span)): x_I the player's own reach of infoset I, c_I its
      counterfactual reach (chance times the opponent's plan). So it is topic 18's H if every infoset's regret sum were its reach times the range,
      the same sum per visit everywhere. The squares are the gains of one round trip: a change of the shares at J moves the regret PER VISIT at I
      by K x_J / c_I, and back the same way. If two infosets meet only each other, how rarely they do so cancels. In a one-shot game x_I = 1 and
      c_I is the chance of I's type: K is A with each infoset's mean taken out, weighted by the shares played (F1: the plain mean), and with n_1
      and n_2 equally likely types the whole is (n_1 n_2)^(1/2) K. Where all shares are even, F1 and F2 have the same ratios.
  F3  Topic 18's H itself: T_p = diag(x_I / S_I), S_I the sum of UCF's positive regrets at its end point.
  Infosets with weight 0 (F2: the opponent never lets the player get there; F3: a sum of 0) are left out and counted (`_left_out`).
  For each: `_max` and `_min`, the largest singular value and the smallest above 1e-12 of it, `F1` and so on their ratio, `_low` the five smallest kept,
  `_kept` how many. `_zeros`: min(free1, free2) - kept, free_p the number of directions of N_p. `_zeros_due`: the same with the rank that the
  equilibrium sets give, free_p - dim_p, dim_p the dimension of p's equilibrium plans on S_p against S_q (from the ranks of their equations, not
  from A's singular values; `ranks_agree`: both players give the same rank). `_cut`: last kept over first dropped; `_unclear`: under 100.
  Empty where nothing is coupled at all: no free direction for one player, or a largest value under 1e-13.

GAPS. For each unplayed action at an infoset I that its own player and the opponent both reach: its loss against the opponent's plan with best play
  below it, over c_I and `span`. `gap`: the smallest above 1e-13; `ties`: how many at or below; `under6`, `under5`: how many of the others are
  below 1e-6 and 1e-5; `gap_raw`: the smallest loss before dividing by c_I, ties left out. `unplayed_unreached`: actions skipped because the
  opponent never lets the player get there.
  In `near` the opponent's plan often lies on the edge of its set of equilibrium plans. There an action that no equilibrium plays is exactly as good (a
  tie), and just beside the edge its gap is as small as UCF's last digits. So in `near` the gap also says where on the set UCF stopped.

OTHERS. share, weight: the smallest probability of a played action and the smallest weight in a plan. mixed: infosets with two played actions or
  more; mixed_reach: the smallest c_I above 0 among them; mixed_unreached: those with c_I = 0. unique1, unique2: one equilibrium plan only.
  moved, moved_max: total and largest change of the plans from UCF's end point to near.

`down`: the tree of t36_games.removed (n = 0: base), over the range of the unchanged game. `free`: wide's free1 and free2; with a 0 among them
nothing can move for one player, and F1 to F3 are empty. For the kinds `action` and `history`, what the removed action was in `wide` of the
UNCHANGED game (a history has several infosets, one for each hand and so on):
  cut_infosets how many; cut_played: played at one of them or more (cut_played_at: at how many); cut_prob: its largest probability at an
  infoset its own player reaches; cut_gap: if it isn't played, its smallest loss per visit over infosets that both reach, as in GAPS; cut_own,
  cut_other: infosets that its own player never gets to, and others where the opponent never lets it; cut_gap_off: the smallest loss per visit
  at the former, 0 if it would be the best action there.
"""
import functools
import io
import json
import math
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from scipy.optimize._highspy import _core as hc
from scipy.sparse.linalg import splu

import t22_solve as T
import t34_runs
from t17_runs import LAB, RESULTS, RULES

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t36/traits")
IDLE = T.BELOW_NORMAL = 0x40                                             # the training on this machine comes first
HELD = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}


# ------------------------------------------------------------------ linear programs with an exact last step

def split(a):
    c = 134217729.0 * a
    h = c - (c - a)
    return h, a - h


def residual(M, b, hi, lo):
    """b - M (hi + lo) for a csr matrix, every row summed without rounding"""
    v, x = M.data, hi[M.indices]
    p = v * x
    (vh, vl), (xh, xl) = split(v), split(x)
    e = ((vh * xh - p) + vh * xl + vl * xh) + vl * xl
    t = np.column_stack([-p, -e, -v * lo[M.indices]]).ravel().tolist()
    at = (3 * M.indptr).tolist()
    return np.array([math.fsum([c, *t[i:j]]) for c, i, j in zip(b.tolist(), at, at[1:])])


def solve(K, b, rounds=12):
    """K z = b for square K, refined with exact residuals until it stands still (z good to double precision unless K is singular)"""
    lu = splu(K.tocsc())
    K = K.tocsr()
    hi = lu.solve(b)
    lo, last = np.zeros(len(b)), np.inf
    for _ in range(rounds):
        d = lu.solve(residual(K, b, hi, lo))
        size = np.abs(d).max(initial=0.0)
        if not np.isfinite(size) or size == 0 or size > 0.5 * last:
            break
        last = size
        s = hi + (lo + d)
        hi, lo = s, (hi - s) + (lo + d)
        if size < 1e-28:
            break
    return hi, last


def program(cost, M, rl, ru, lo, up, feas=1e-10):
    """min cost z, rl <= M z <= ru, lo <= z <= up, by HiGHS. Its basis is solved again exactly. Returns z and the rows' multipliers"""
    M = M.tocsc()
    assert (len(cost), len(lo), len(up), len(rl), len(ru)) == (M.shape[1],) * 3 + (M.shape[0],) * 2
    M.eliminate_zeros()
    M.sort_indices()
    n, m = M.shape[1], M.shape[0]
    big = lambda a: np.clip(a, -hc.kHighsInf, hc.kHighsInf)  # noqa: E731
    h = hc._Highs()
    for k, v in (("output_flag", False), ("threads", 1), ("parallel", "off"), ("primal_feasibility_tolerance", feas), ("dual_feasibility_tolerance", 1e-10), ("small_matrix_value", 1e-12), ("solver", "simplex")):
        h.setOptionValue(k, v)
    lp = hc.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_, lp.row_upper_ = cost, big(lo), big(up), big(rl), big(ru)
    a = lp.a_matrix_
    a.format_, a.num_col_, a.num_row_ = hc.MatrixFormat.kColwise, n, m
    a.start_, a.index_, a.value_ = M.indptr.astype(np.int32), M.indices.astype(np.int32), M.data
    h.passModel(lp)
    h.run()
    if h.getModelStatus() != hc.HighsModelStatus.kOptimal:                 # the presolve takes rows that contradict each other in the last digits for infeasible
        h.clearSolver()
        h.setOptionValue("presolve", "off")
        h.run()
    if h.getModelStatus() != hc.HighsModelStatus.kOptimal:
        raise T.LPFailed(h.modelStatusToString(h.getModelStatus()))
    B = hc.HighsBasisStatus
    basis = h.getBasis()
    cs, rs = np.array([int(s) for s in basis.col_status]), np.array([int(s) for s in basis.row_status])
    C, R = np.flatnonzero(cs == int(B.kBasic)), np.flatnonzero(rs != int(B.kBasic))
    assert len(C) == len(R)
    z = np.where(cs == int(B.kUpper), up, np.where(cs == int(B.kLower), lo, 0.0))
    z[C] = 0.0
    side = np.where((rs[R] == int(B.kUpper)) | ~np.isfinite(rl[R]), ru[R], rl[R])
    M = M.tocsr()
    rest = M[R]
    rest = rest @ sp.diags((z != 0).astype(float))
    rest.eliminate_zeros()
    K = M[R][:, C]
    b = residual(rest, side, z, np.zeros(n)) if rest.nnz else side
    z[C], e1 = solve(K, b)
    y = np.zeros(m)
    y[R], e2 = solve(K.T, cost[C])
    return z, y, dict(iters=int(h.getInfo().simplex_iteration_count), err=max(e1, e2))


# ------------------------------------------------------------------ the game

# What counts as nothing: a weight in a plan, a loss per visit when supports are settled, a loss per visit in `gaps`, what `near` may give away over the
# range, a row's violation in a linear program. In a file that is a copy, the exact ties are off by 1e-13, and the weights that make up for it by 1e-13 over the flatness
EXACT = dict(zero=1e-12, tie=1e-12, same=1e-13, loss=1e-15, feas=1e-10)
COPIED = dict(zero=1e-9, tie=1e-11, same=1e-11, loss=1e-13, feas=1e-8)
CUT, NONE = 1e-12, 1e-13                                                   # singular values against the largest; a largest one that is none


class Tree(T.Game):
    """T.Game of a tree file, with the chance of every pair of sequences and the players' flow constraints"""

    def __init__(self, path, work, copied=False):
        super().__init__(str(path), path)
        self.tol = COPIED if copied else EXACT
        b = bytearray(Path(path).read_bytes())
        name, n = np.frombuffer(b, "<u8", 2, 8).tolist()
        nodes = np.frombuffer(b, T.NODE, n, 40 + name)
        nodes["value"] = 1.0
        ones = Path(work) / f"ones-{os.getpid()}.tree"
        ones.write_bytes(b)
        self.C = T.Game("ones", ones).A
        ones.unlink()
        self.flow = [sp.csr_matrix((np.r_[1.0, np.ones(s.n - 1), -np.ones(s.m)], (np.r_[0, 1 + s.seq_inf[1:], 1 + np.arange(s.m)], np.r_[np.arange(s.n), s.parent])), shape=(s.m + 1, s.n)) for s in self.side]
        self.scale = T.SCALE / np.abs(self.A.data).max()
        self.gain = [(-self.A.T * self.scale).tocsr(), (self.A * self.scale).tocsr()]    # gain[p] x: what p's plan x gives the opponent's sequences

    def reach(self, p, y):
        """How often chance and the opponent's plan y let player p get to each of its infosets"""
        a = self.side[p]
        u = self.C @ y if p == 0 else self.C.T @ y
        V = np.zeros(a.m)
        for k0, k1, s0, s1, off, par in reversed(a.levels):
            V[k0:k1] = u[s0 + off]
            u += np.bincount(par, weights=V[k0:k1], minlength=a.n)
        return V

    def loss(self, p, y):
        """What each sequence of p loses against y with best play below it, in units of the payoffs"""
        u, V = self.side[p].values(self.gradient(p, y))
        out = np.zeros(self.side[p].n)
        out[1:] = V[self.side[p].seq_inf[1:]] - u[1:]
        return out


# ------------------------------------------------------------------ equilibria

def clean(G, p, x, zero=None):
    """A plan without its rounding: weights that count as none go, and the flow is made exact again"""
    a = G.side[p]
    x = np.where(x > (zero or G.tol["zero"]), x, 0.0)
    return a.plan(a.behaviour(x, np.zeros(a.n)))


def both(G):
    """One equilibrium, from the linear program on the whole game: player 1's plan from the program, player 2's from its multipliers"""
    a, b = G.side
    M = sp.vstack([sp.hstack([G.flow[0], sp.csr_matrix((a.m + 1, b.m + 1))]), sp.hstack([-G.gain[0], G.flow[1].T])])
    z, y, _ = program(np.eye(1, M.shape[1], a.n)[0], M, np.r_[1.0, np.zeros(a.m + b.n)], np.r_[1.0, np.zeros(a.m), np.full(b.n, np.inf)], np.r_[np.zeros(a.n), np.full(b.m + 1, -np.inf)], np.full(M.shape[1], np.inf), G.tol["feas"])
    return [clean(G, 0, z[:a.n]), clean(G, 1, y[a.m + 1:])]


def possible(G, p, y):
    """The sequences of p that lose nothing against the equilibrium plan y, all the way down"""
    a, r = G.side[p], G.reach(p, y)
    ok = np.r_[True, G.loss(p, y)[1:] <= G.tol["tie"] * G.range * r[a.seq_inf[1:]]]
    for _, _, s0, s1, _, _ in a.levels:
        ok[s0:s1] &= ok[a.seq_parent[s0:s1]]
    return ok


def face(G, p, can, tight, extra=0):
    """The equilibrium plans of p as a system: its sequences `can` (columns, then the opponent's values v, then `extra` free places), the flow
    rows, and one row a sequence of the opponent: what it leaves on the table, 0 on `tight`, 0 or more elsewhere. No value of the game is needed:
    if one equilibrium plan of the opponent plays exactly `tight`, and `can` loses nothing against one, these are all equilibrium plans"""
    a, b = G.side[p], G.side[1 - p]
    cols = np.flatnonzero(can)
    rows = np.r_[True, can[a.parent]]
    E, H, F = G.flow[p][rows][:, cols], G.gain[p][:, cols], G.flow[1 - p].T
    M = sp.vstack([sp.hstack([E, sp.csr_matrix((E.shape[0], b.m + 1 + extra))]), sp.hstack([-H, F, sp.csr_matrix((b.n, extra))])]).tocsr()
    first = np.eye(1, E.shape[0])[0]
    return cols, M, np.r_[first, np.zeros(b.n)], np.r_[first, np.where(tight, 0.0, np.inf)]


def widest(G, pair, rounds=40, cap=1e-2):
    """For both players: the sequences that some equilibrium plays, and an equilibrium plan that plays them all. A sequence is settled when a plan
    is found that plays it, or an equilibrium of the opponent against which it loses; one of the two exists for every sequence (strict
    complementarity). Each program raises as many unsettled ones as it can, on both counts, up to `cap`, which falls tenfold a round: with a high
    cap a few take all there is to share out"""
    on, can, pts = [x > 0 for x in pair], [possible(G, p, pair[1 - p]) | (pair[p] > 0) for p in (0, 1)], [[x] for x in pair]
    for n in range(rounds):
        ask = [can[p] & ~on[p] for p in (0, 1)]
        if not any((ask[p] & on[p][G.side[p].seq_parent]).any() for p in (0, 1)):
            break
        for p in (0, 1):
            q, a, b = 1 - p, G.side[p], G.side[1 - p]
            u, t = np.flatnonzero(can[p] & ~on[p]), np.flatnonzero(can[q] & ~on[q])
            k = len(u) + len(t)
            if not k:
                continue
            cols, M, rl, ru = face(G, p, can[p], on[q], k)
            top = sp.csr_matrix((np.ones(k), (np.arange(k), M.shape[1] - k + np.arange(k))), shape=(k, M.shape[1]))
            what = sp.vstack([sp.csr_matrix((np.ones(len(u)), (np.arange(len(u)), np.searchsorted(cols, u))), shape=(len(u), M.shape[1])), M[M.shape[0] - b.n + t]])
            N = sp.vstack([M, what - top])
            z, _, _ = program(np.r_[np.zeros(M.shape[1] - k), -np.ones(k)], N, np.r_[rl, np.zeros(k)], np.r_[ru, np.full(k, np.inf)], np.r_[np.zeros(len(cols)), np.full(b.m + 1, -np.inf), np.zeros(k)],
                              np.r_[np.full(len(cols) + b.m + 1, np.inf), np.full(k, max(cap / 10 ** n, 1e-6))], G.tol["feas"])
            x = np.zeros(a.n)
            x[cols] = z[:len(cols)]
            x = clean(G, p, x)
            pts[p].append(x)
            on[p] |= x > 0
            can[q] &= possible(G, q, x) | on[q]
    left = sum(int((can[p] & ~on[p] & on[p][G.side[p].seq_parent]).sum()) for p in (0, 1))
    return on, [np.mean(v, axis=0) for v in pts], dict(rounds=n, unsettled=left)


def svd(M, **k):
    try:
        return np.linalg.svd(M, **k)
    except np.linalg.LinAlgError:                                          # the fast routine gives up now and then; the old one doesn't
        return scipy.linalg.svd(M, lapack_driver="gesvd", **k)


def null(M):
    """An orthonormal basis of M's null space, and how clear the cut is: the last singular value kept over the first dropped"""
    _, s, V = svd(M, full_matrices=True)
    r = int((s > CUT * s[0]).sum())
    return V[r:].T, (s[r - 1] / max(s[r], 1e-300) if r < len(s) else np.inf)


def tangent(G, p, on, tight):
    """The directions in which p's plan can move on the support `on` while the opponent's sequences `tight` stay equally good: the columns are
    p's sequences `on` and the opponent's values at the infosets that `tight` opens. Their number is the dimension of the equilibrium set there"""
    a, b = G.side[p], G.side[1 - p]
    cols, M, _, _ = face(G, p, on, tight)
    keep = np.r_[np.ones(M.shape[0] - b.n, bool), tight]
    v = np.r_[np.ones(len(cols), bool), True, tight[b.parent]]
    N, cut = null(M[keep][:, v].toarray())
    return cols, N, cut


def centre(G, p, on, x, steps=200):
    """The analytic centre of p's equilibrium plans: the plan with the largest sum of logs of its weights and of what the opponent's unplayed
    sequences leave on the table. Every equilibrium set has one, and it doesn't depend on how the set was found. From the plan x inside, by Newton"""
    a, b = G.side[p], G.side[1 - p]
    cols, M, rl, _ = face(G, p, on[p], on[1 - p])
    m = M.shape[0] - b.n
    # values with something left on the table at every unplayed sequence: each hands half of what it has to the infosets below it
    g = G.gain[p] @ x
    u, V = b.values(g)
    slack = np.r_[0.0, V[b.seq_inf[1:]] - u[1:]]
    kids = np.bincount(b.parent, minlength=b.n)
    for k0, k1, s0, s1, off, par in b.levels:
        more = np.where(on[1 - p][par], 0.0, slack[par] / 2 / kids[par])
        V[k0:k1] += more
        slack[s0:s1] += np.repeat(more, b.lens[k0:k1])
    z = np.r_[x[cols], u[0], V]
    tight = np.r_[np.ones(m, bool), on[1 - p]]
    D = M.toarray()
    N, cut = null(D[tight])
    if N.shape[1]:
        B = np.vstack([N[:len(cols)], D[~tight] @ N])
        val = lambda z: np.r_[z[:len(cols)], M[np.flatnonzero(~tight)] @ z]  # noqa: E731
        for n in range(steps):
            s = val(z)
            assert s.min() > 0, s.min()
            Bs = B / s[:, None]
            grad = Bs.sum(axis=0)
            step = np.linalg.solve(Bs.T @ Bs, grad)
            dec = grad @ step
            ds = B @ step
            t = min(1.0, 0.9 / max(np.max(-ds / s), 1e-300))
            while np.log1p(t * ds / s).sum() < 0.1 * t * dec and t > 1e-12:
                t /= 2
            z = z + N @ (t * step)
            if dec < 1e-13:
                break
        fix = np.linalg.pinv(D[tight], rcond=CUT)
        T0 = M[np.flatnonzero(tight)].tocsr()
        for _ in range(2):
            z = z + fix @ residual(T0, rl[tight], z, np.zeros(len(z)))
    else:
        n = 0
    y = np.zeros(a.n)
    y[cols] = z[:len(cols)]
    return clean(G, p, y), dict(newton=n + 1 if N.shape[1] else 0, cut=cut)


def nearest(G, p, on, mid, x0):
    """The equilibrium plan of p with the least sum of absolute changes from the plan x0. `mid`: any equilibrium plan of p. The program is solved for
    the change, in units of `size`. If x0 is so close that HiGHS's tolerance hides a broken row, the size of the change is the next unit"""
    a, b = G.side[p], G.side[1 - p]
    n = int(on[p].sum())
    cols, M, rl, ru = face(G, p, on[p], on[1 - p])
    k, I = M.shape[1], sp.identity(n)
    N = sp.vstack([sp.hstack([M, sp.csr_matrix((M.shape[0], 2 * n))]), sp.hstack([I, sp.csr_matrix((n, k - n)), -I, I])])
    worst = lambda v: b.values(G.gradient(1 - p, v))[0][0] / G.range  # noqa: E731
    u, V = b.values(G.gain[p] @ x0)
    base = np.r_[x0[cols], u[0], V]
    off = residual(M, rl, base, np.zeros(k))
    value, size, best = worst(mid[p]), 1.0, None
    for _ in range(4):
        # in small units the rounding of the payoffs makes ties contradict each other: they get 2e-14 of room (entries go up to 100)
        room = np.r_[np.zeros(M.shape[0] - b.n), np.full(b.n, 2e-14 if size < 1 else 0.0)] / size
        try:
            z, _, _ = program(np.r_[np.zeros(k), np.ones(2 * n)], N, np.r_[off / size - room, np.zeros(n)], np.r_[np.where(np.isfinite(ru), off / size + room, np.inf), np.zeros(n)],
                              np.r_[-x0[cols] / size, np.full(b.m + 1, -np.inf), np.zeros(2 * n)], np.full(N.shape[1], np.inf), G.tol["feas"])
        except T.LPFailed:
            if best is None:
                raise
            break
        x = np.zeros(a.n)
        x[cols] = x0[cols] + size * z[:n]
        # leftovers of UCF's below G.tol["zero"] go too, unless some of them keep the opponent from an action
        zero = G.tol["zero"]
        while (loss := worst(y := clean(G, p, x, zero)) - value) > G.tol["loss"] and zero > 1e-16:
            zero /= 10
        if best is None or loss < best[0]:
            best = loss, y
        size = np.abs(size * z[:n]).max()
        if loss <= G.tol["loss"] or not 0 < size < 1e-3:
            break
    return best[1]


# ------------------------------------------------------------------ UCF's end point

def nudge(path, seed, out):
    """Copy `seed` of a tree file: every payoff times its own 1 + 1e-13 u (t21_half.copy's draw)"""
    b = bytearray(Path(path).read_bytes())
    name, n = np.frombuffer(b, "<u8", 2, 8).tolist()
    np.frombuffer(b, T.NODE, n, 40 + name)["value"] *= 1 + 1e-13 * np.random.default_rng(seed).uniform(-1, 1, n)
    Path(out).write_bytes(b)


def run_lab(*a):
    p = subprocess.run([LAB, *a], capture_output=True, text=True, creationflags=IDLE)
    if p.returncode:
        raise RuntimeError(p.stderr[-400:])
    return p.stdout


def from_cycle(what, d, n, w):
    """The strategies after iterations n - w + 1 to n (one row each, infoset by infoset), and the sums of the positive regrets"""
    run_lab("cycle", *what, "--steps", str(n - w), "--window", str(w), "--out", str(d / "cycle.csv"))
    a, i = pd.read_csv(d / "cycle.csv", usecols=["step", "infoset", "instant", "regret"]), pd.read_csv(d / "cycle.infosets.csv", usecols=["step", "scale"])
    inf = a.infoset.values.reshape(w, -1)[0]
    R, m, t = np.maximum(a.regret.values.reshape(w, -1), 0.0), a.instant.values.reshape(w, -1), a.step.values.reshape(w, -1)[:, :1] ** 2.3
    # what the next iteration plays is the match of discount x regrets + scale x the last regrets (t22_runs.read_cycle)
    v = np.maximum(R * (t / (t + 1.0)) + i.scale.values.reshape(w, -1)[:, inf] * m, 0.0)
    at = np.flatnonzero(np.r_[True, inf[1:] != inf[:-1]])
    tot = np.add.reduceat(v, at, axis=1)[:, inf]
    return np.where(tot > 0, v / np.where(tot > 0, tot, 1.0), 1.0 / np.bincount(inf)[inf]), np.add.reduceat(R, at, axis=1)


def from_diag(f, infosets, keep=5):
    """The same from the last `keep` records of `lab run --diag`"""
    lines = f.read_text().splitlines()[1:][-keep * infosets:]
    x = pd.read_csv(io.StringIO("\n".join(lines)), header=None, usecols=[3, 12, 15])
    sigma = np.array(";".join(x[15].astype(str)).split(";"), float)
    return sigma.reshape(len(x) // infosets, -1), x[12].values.reshape(-1, infosets)


def ending(G, path, work, span, seed=1, rule="UCF", steps=50_000, stop=1e-12, window=50):
    """The end point of a run on copy `seed` (None: the file as it is): plans, regret sums per infoset, and the run's own scores"""
    d = Path(work) / f"run-{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    tree = d / "game.tree"
    nudge(path, seed, tree) if seed is not None else tree.write_bytes(Path(path).read_bytes())
    what = ["--jobs", "1", "--games", f"file:{tree.as_posix()}", "--algos", RULES.get(rule, rule)]
    run_lab("run", *what, "--est", "full", "--steps", str(steps), "--points", "32", "--at", str(steps), "--stop", repr(stop * span), "--out", str(d / "curve.csv"), "--events", str(d / "events.csv"),
            "--diag", str(d / "diag.csv"), "--diag-every", "500")
    r = pd.read_csv(d / "curve.csv").iloc[-1]
    if r.steps < steps:
        # iterations played: the work less the restart checks, which count as iterations (t22_runs.ucf_states)
        ev = pd.read_csv(d / "events.csv")
        ev, n = ev[ev.work <= r.steps], int(r.steps)
        if len(ev):
            x = ev.iloc[-1]
            n -= int(x.work - x.step) + int(np.isfinite(x.average)) + int(np.isfinite(x.extrapolated)) + int(x.kind != "check")
        sigma, sums = from_cycle(what, d, n, min(window, n - 1)) if n > 1 else from_cycle(what, d, 2, 1)
    else:
        n = 0
        sigma, sums = from_diag(d / "diag.csv", sum(a.m for a in G.side))
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    m = sum(a.m for a in G.side)
    lens = np.zeros(m, int)
    for a in G.side:
        lens[a.ids] = a.lens
    first = np.cumsum(lens) - lens
    best = None
    for k in range(len(sigma) - 1, -1, -1):
        plans = [a.plan(np.r_[1.0, sigma[k, np.repeat(first[a.ids] - a.start, a.lens) + np.arange(1, a.n)]]) for a in G.side]
        nc = G.nash_conv(plans) * G.range / span
        if n > 1 and k == len(sigma) - 1:
            assert abs(nc - r.nash_conv_last / span) <= 1e-12 + 1e-6 * nc, (path, n, nc, r.nash_conv_last / span)
        if best is None or nc < best["nc"]:
            best = dict(nc=nc, plans=plans, sums=[sums[k, a.ids] for a in G.side])
    log = lambda v: math.log10(max(v / span, 1e-16))  # noqa: E731
    return dict(best, work=int(r.steps), level=log(min(r.nash_conv, r.nash_conv_last)), last=log(r.nash_conv_last))


# ------------------------------------------------------------------ the traits

def coupling(G, on, plans):
    """Topic 18's K = W_0 A W_1^T on the supports `on` at the equilibrium `plans` (t18_map's docstring), the own reach x_I of every row and
    column, and their infosets"""
    W, own, inf = [], [], []
    for p in (0, 1):
        a, x = G.side[p], plans[p]
        s = np.flatnonzero(on[p])[1:]
        col = np.full(a.n, -1)
        col[s] = np.arange(len(s))
        P = np.zeros((len(s), len(s)))
        up = s.copy()
        while (up > 0).any():                                              # P[(I, a), s] = x(s) / x(I, a) for s at or below (I, a)
            k = np.flatnonzero(up > 0)
            P[col[up[k]], k] = x[s[k]] / x[up[k]]
            up = np.where(up > 0, a.seq_parent[up], 0)
        k = a.seq_inf[s]
        _, first, inv = np.unique(k, return_index=True, return_inverse=True)
        share = x[s] / x[a.seq_parent[s]]
        W.append(P - np.add.reduceat(share[:, None] * P, first, axis=0)[inv])
        own.append(x[a.seq_parent[s]])
        inf.append(k)
    A = G.A[np.flatnonzero(on[0])[1:]][:, np.flatnonzero(on[1])[1:]]
    K = W[0] @ (A @ W[1].T)
    K[np.abs(K) < 1e-14 * np.abs(K).max(initial=0.0)] = 0.0                # couplings that cancel leave rounding, which a tiny sum of UCF's would blow up
    return K, own, inf


def spectrum(name, s, modes, expected):
    """What is reported of a list of singular values, of which `modes` could be above 0 and `expected` should be"""
    s = np.sort(s)[::-1]
    kept = int((s > CUT * s[0]).sum()) if len(s) and s[0] > NONE else 0
    if not kept:
        return {f"{name}_max": np.nan, f"{name}_min": np.nan, f"{name}": np.nan, f"{name}_kept": 0, f"{name}_zeros": modes, f"{name}_zeros_due": modes - expected, f"{name}_cut": np.nan, f"{name}_unclear": False, f"{name}_low": ""}
    cut = s[kept - 1] / s[kept] if kept < len(s) and s[kept] > 0 else np.inf
    return {f"{name}_max": s[0], f"{name}_min": s[kept - 1], f"{name}": s[kept - 1] / s[0], f"{name}_kept": kept, f"{name}_zeros": modes - kept, f"{name}_zeros_due": modes - expected, f"{name}_cut": cut,
            f"{name}_unclear": bool(cut < 100), f"{name}_low": " ".join(f"{v:.3e}" for v in s[:kept][::-1][:5])}


def flatness(G, on, plans, sums, span):
    """F1, F2 and F3 of the module's docstring on one pair of supports"""
    free, dim = [], []
    for p in (0, 1):
        a = G.side[p]
        E = G.flow[p][np.r_[True, on[p][a.parent]]][:, np.flatnonzero(on[p])].toarray()
        free.append(svd(E)[2][len(E):].T)                         # E has full row rank
        dim.append(tangent(G, p, on[p], on[1 - p])[1].shape[1])
    n = [N.shape[1] for N in free]
    modes, rank = min(n), n[0] - dim[0]
    out = dict(free1=n[0], free2=n[1], dim1=dim[0], dim2=dim[1], ranks_agree=rank == n[1] - dim[1])
    A = G.A[np.flatnonzero(on[0])][:, np.flatnonzero(on[1])]
    out |= spectrum("F1", svd(free[0].T @ (A @ free[1]), compute_uv=False) / span if modes else np.zeros(0), modes, rank)
    K, own, inf = coupling(G, on, plans)
    for name, S in (("F2", [G.reach(p, plans[1 - p]) * span for p in (0, 1)]), ("F3", sums)):
        w = [np.sqrt(np.divide(own[p], S[p][inf[p]], out=np.zeros(len(own[p])), where=S[p][inf[p]] > 0)) for p in (0, 1)]
        out |= spectrum(name, svd(w[0][:, None] * K * w[1], compute_uv=False) if modes else np.zeros(0), modes, rank)
        out[f"{name}_left_out"] = sum(len(np.unique(inf[p][w[p] == 0])) for p in (0, 1))
    return out


def gaps(G, on, plans, span):
    """What the unplayed actions lose per visit, at infosets that their own player and the opponent both reach"""
    each, raw, skipped = [], [], 0
    for p in (0, 1):
        a = G.side[p]
        r, l = G.reach(p, plans[1 - p])[a.seq_inf[1:]], G.loss(p, plans[1 - p])[1:] / span
        s = ~on[p][1:] & on[p][a.seq_parent[1:]]
        skipped += int((s & (r == 0)).sum())
        s &= r > 0
        each.append(l[s] / r[s])
        raw.append(l[s])
    g, w = np.concatenate(each), np.concatenate(raw)
    k = g > G.tol["same"]
    return dict(gap=g[k].min() if k.any() else np.nan, gap_raw=w[k].min() if k.any() else np.nan, unplayed=len(g), ties=int((~k).sum()), under6=int((g[k] < 1e-6).sum()), under5=int((g[k] < 1e-5).sum()),
                tie_max=g[~k].max() if (~k).any() else np.nan, unplayed_unreached=skipped)


def rest(G, on, plans):
    out, share, mixed, lost, cf = {}, [], 0, 0, []
    for p in (0, 1):
        a, x = G.side[p], plans[p]
        s = np.flatnonzero(on[p])[1:]
        share.append((x[s] / x[a.seq_parent[s]]).min(initial=1.0))
        k = np.bincount(a.seq_inf[s], minlength=a.m) > 1
        r = G.reach(p, plans[1 - p])[k]
        cf.append(r[r > 0].min(initial=np.inf))
        mixed += int(k.sum())
        lost += int((r == 0).sum())
        out[f"played{p + 1}"] = len(s)
    return out | dict(share=min(share), weight=min(x[o].min() for x, o in zip(plans, on)), mixed=mixed, mixed_unreached=lost, mixed_reach=min(cf), nc=G.nash_conv(plans))


def settle(G):
    """`wide`: supports and centres, and how it went"""
    on, inside, how = widest(G, both(G))
    mid = [centre(G, p, on, inside[p]) for p in (0, 1)]
    return on, [m[0] for m in mid], dict(how, newton=max(m[1]["newton"] for m in mid))


def equilibria(path, work, span=None, seed=1, end=None):
    """The tree, UCF's end point (`end`, if it is there already), and the supports and plans of `near` and `wide`"""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    t = [time.time()]
    G = Tree(path, work, copied=seed is None)
    span = span or G.range
    on, mid, how = settle(G)
    t.append(time.time())
    end = end or ending(G, path, work, span, seed)
    t.append(time.time())
    near = [nearest(G, p, on, mid, end["plans"][p]) for p in (0, 1)]
    how["seconds"], how["seconds_ucf"] = t[1] - t[0] + time.time() - t[2], t[2] - t[1]
    return G, span, end, dict(near=([x > 0 for x in near], near), wide=(on, mid)), how


def traits(path, work, span=None, seed=1, end=None):
    """All traits of the game in the tree file `path`, over the payoff range `span` (the file's own if None), as a flat dict"""
    G, span, end, eq, how = equilibria(path, work, span, seed, end)
    start = time.time()
    out = dict(nodes=G.nodes, seqs1=G.side[0].n - 1, seqs2=G.side[1].n - 1, span=span, level=end["level"], level_last=end["last"], level_end=math.log10(max(end["nc"], 1e-16)), work=end["work"])
    change = [np.abs(x - y) for x, y in zip(end["plans"], eq["near"][1])]
    out["moved"], out["moved_max"] = sum(c.sum() for c in change), max(c.max() for c in change)
    for name, (on, x) in eq.items():
        out |= {f"{name}_{k}": v for k, v in (flatness(G, on, x, end["sums"], span) | gaps(G, on, x, span) | rest(G, on, x)).items()}
    out["unique1"], out["unique2"] = out["wide_dim1"] == 0, out["wide_dim2"] == 0
    how["seconds"] += time.time() - start
    return out | how


def unused(path, work=None, span=None, seed=1, end=None):
    """(infoset number in the tree file, action index) of every action that `near` leaves unplayed at an infoset its own play reaches"""
    G, _, _, eq, _ = equilibria(path, work or HOME, span, seed, end)
    out = []
    for a, on in zip(G.side, eq["near"][0]):
        s = np.flatnonzero(~on & on[a.seq_parent])
        out += [(int(a.ids[k]), int(i - a.start[k])) for i, k in zip(s, a.seq_inf[s])]
    return sorted(out)


# ------------------------------------------------------------------ tests

def export(game, name=None):
    assert game not in HELD, "held back"
    f = HOME / f"{name or 'tree'}-{os.getpid()}.tree"
    run_lab("export", game, str(f))
    return f


def write(tree, out):
    """A tree file from nested tuples: a number (player 1's gain), ("c", [chances], [children]) or (player 1 or 2, infoset, [children])"""
    nodes, kids, chance, who = [], [], [], {}

    def put(x):
        at = len(nodes)
        nodes.append(None)
        if not isinstance(x, tuple):
            nodes[at] = (0, 0, 2**32 - 1, float(x))
            return at
        if x[0] == "c":
            nodes[at], pr = (1, len(x[2]), 2**32 - 1, 0.0), x[1]
        else:
            nodes[at], pr = (x[0] + 1, len(x[2]), x[1], 0.0), [0.0] * len(x[2])
            who[x[1]] = x[0] - 1
        mine = [put(y) for y in x[2]]
        order.append((at, mine, pr))
        return at

    order = []
    put(tree)
    for _, mine, pr in sorted(order, key=lambda o: o[0]):
        kids += mine
        chance += pr
    m = len(who)
    head = np.array([1, len(nodes), len(kids), m], "<u8").tobytes()
    Path(out).write_bytes(b"CFRTREE1" + head + b"x" + np.array(nodes, T.NODE).tobytes() + np.array(kids, "<u4").tobytes() + np.array(chance, "<f8").tobytes() + np.array([who[i] for i in range(m)], "u1").tobytes() +
                          np.arange(1, m + 1).astype("<u8").tobytes())


def by_hand():
    """Two pennies games, each with chance 1/2, told apart by both players. Left: stakes 1, and each player has its second coin side twice, so
    each has a line of equilibria. Right: stakes 0.3; player 2 has a third action that costs it 0.1 more than the value (0); after its first action
    player 1 chooses between two names for the same thing, a second line for it.
      wide: left 1/2, 1/4, 1/4 for both, right 1/2, 1/2 and 1/2, 1/2 below. dims 2 and 1, free 4 and 3, rank 2, one zero.
      F1 over the range 2: left 1/2 |u - mean u|^2 = 1/2 x 8/3 = 4/3. Right: player 1's direction is (1/2 of dx_1 on each name): the unit vector
      (1, 1/2, 1/2, -1) / sqrt(5/2), seen by A as (1/2, 1/2, -1) / sqrt(5/2) on the ends, player 2's (1, -1) / sqrt 2: 0.15 x 2 x 2 / sqrt 5 = 0.6 / sqrt 5.
      F2: left 1/2 |u|^2 / (1/2 x 2) = 3/2, right 0.15 x 2 / (1/2 x 2) = 0.3. Flatness 0.2. Gap: 0.1 / 2 = 0.05 a visit, 0.025 before dividing"""
    left = (1, 0, [(2, 1, [1, -1, -1]), (2, 1, [-1, 1, 1]), (2, 1, [-1, 1, 1])])
    same = lambda v: (1, 4, [v, v])  # noqa: E731
    right = (1, 2, [(2, 3, [same(0.3), same(-0.3), same(0.1)]), (2, 3, [-0.3, 0.3, 0.1])])
    return ("c", [0.5, 0.5], [left, right])


def check():
    from types import SimpleNamespace
    out, bad = [], []

    def say(x=""):
        print(x, flush=True)
        out.append(x)

    def close(what, a, b, rel=1e-5):
        ok = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= rel * abs(b)
        if not ok:
            bad.append(what)
        return f"{a:.6g} / {b:.6g}{'' if ok else '  DIFFERENT'}"

    pilot = Path("C:/Users/Sam/repos/claude-scratch/research_topics_3")
    q2, dial = pd.read_csv(pilot / "36-pilot-q2.csv").set_index("game"), pd.read_csv(pilot / "36-pilot-dial.csv").set_index("edge")
    say("1. One-shot duels, here / pilot (exact fractions): F1, smallest gap per visit, smallest share; then F2")
    for g, ref in [(f"duel:seed={k}", q2.loc[f"duel:seed={k}"]) for k in (2768, 3105, 5067, 1689, 1505)] + [(f"duel:seed=2768:edge={e}", dial.loc[e]) for e in (0.45, 1.0)]:
        f = export(g)
        G = Tree(f, HOME)
        on, x, _ = settle(G)
        q = flatness(G, on, x, [np.ones(a.m) for a in G.side], G.range) | gaps(G, on, x, G.range) | rest(G, on, x)
        one = q["F1_kept"] == 1 and q["free1"] == 1
        say(f"  {g:24s} {close(g, q['F1'], ref['s ratio'])}   {close(g, q['gap'], ref['smallest gap'])}   {close(g, q['share'], ref['smallest p'])}   F2 {q['F2']:.6g}   zeros {q['F1_zeros']}, nc {q['nc']:.1e}{'   (one direction)' if one else ''}")
        f.unlink()

    say()
    say("2. A game by hand (`by_hand`), here / by hand")
    f = HOME / f"hand-{os.getpid()}.tree"
    write(by_hand(), f)
    q = traits(f, HOME)
    for k, v in dict(wide_free1=4, wide_free2=3, wide_dim1=2, wide_dim2=1, wide_F1_zeros=1, wide_F1_zeros_due=1, wide_F1_max=4 / 3 / 2, wide_F1_min=0.6 / 5 ** 0.5 / 2, wide_F2_zeros=1, wide_F2_max=1.5, wide_F2_min=0.3, wide_gap=0.05, wide_gap_raw=0.025,
                     wide_share=0.25, wide_weight=0.25, near_gap=0.05, near_dim1=np.nan).items():
        say(f"  {k:20s} {close(k, q[k], v) if v == v else q[k]}")
    q = unused(f, HOME)
    say(f"  unused actions {q}, must hold (3, 2): player 2's third action at the fourth infoset")
    if (3, 2) not in q:
        bad.append("unused")
    f.unlink()

    say()
    say("3. F3's matrix at topic 18's settled states (R after 1,000,000 passes of pdcfr+, its pickles on F:), here / results/t18-p1.csv.gz: rank, h_max, h_min")
    import t18_map as M
    import t18_runs as R18
    p1 = pd.read_csv(RESULTS / "t18-p1.csv.gz", dtype={"copy": str}).set_index(["game", "copy"])
    for g in ("duel:seed=9", "duel:seed=10", "duel:seed=55", "duel:seed=932+reveal:0.7"):
        f = HOME / f"t18-{os.getpid()}.tree"
        subprocess.run([M.LAB, "export", g, str(f)], check=True, capture_output=True, creationflags=IDLE)
        G, eng = Tree(f, HOME), M.engine(g)
        f.unlink()
        x = pickle.loads(R18.part("p1raw", g, "1").read_bytes())
        R, m = x["states"][x["T"]]
        mine = []
        for V in (R, [a + b for a, b in zip(R, m)]):
            row = []
            for p, a in enumerate(G.side):
                ids, y = R18.infoset_ids(eng, p), np.zeros(a.n)
                for i, k in enumerate(ids):
                    s0 = eng.px[p].red[i] + 1
                    y[a.start[a.where[k]]:][:a.lens[a.where[k]]] = V[p][s0:s0 + a.lens[a.where[k]]]
                row.append(y)
            mine.append(row)
        last = [a.plan(np.r_[1.0, a.behaviour(np.maximum(v, 0), a.uniform())[1:]]) for a, v in zip(G.side, mine[1])]
        on, mid, _ = settle(G)
        near = [nearest(G, p, on, mid, last[p]) for p in (0, 1)]
        sup = [v > 0 for v in near]
        S = []
        for a, v, y in zip(G.side, near, mine[0]):                         # t18_map.fixed_point's sums: R's part along the equilibrium's strategy
            s = a.behaviour(v, a.uniform())
            S.append(np.add.reduceat((s * y)[1:], a.start - 1) / np.add.reduceat((s * s)[1:], a.start - 1))
        q, w = flatness(G, sup, near, S, G.range), p1.loc[(g, "1")]
        say(f"  {g:26s} {close(g, q['F3_kept'], w['rank'])}   {close(g, q['F3_max'], w['h_max'], 1e-3)}   {close(g, q['F3_min'], w['h_min'], 1e-3)}   played {sup[0].sum() - 1}, {sup[1].sum() - 1} / {w['support_p1']}, {w['support_p2']}")

    say()
    say("4. The exploring games. UCF's end from the run's log against `lab cycle`; K and H against t18_map.Local; then copies 1 to 3")
    for g in EXPLORING:
        f = export(g)
        G = Tree(f, HOME)
        d = HOME / "same"
        d.mkdir(exist_ok=True)
        what = ["--jobs", "1", "--games", f"file:{f.as_posix()}", "--algos", RULES["UCF"]]
        run_lab("run", *what, "--est", "full", "--steps", "3000", "--diag", str(d / "diag.csv"), "--diag-every", "500", "--out", str(d / "o.csv"))
        a, b = from_diag(d / "diag.csv", sum(s.m for s in G.side), 1), from_cycle(what, d, 2500, 1)
        for x in d.iterdir():
            x.unlink()
        d.rmdir()
        far = max(np.abs(a[0] - b[0]).max(), (np.abs(a[1] - b[1]) / np.maximum(b[1], 1e-300)).max())
        say(f"  {g}: strategies and sums at iteration 2,500, largest difference {far:.1e}")
        if far > 1e-12:
            bad.append("log")
        on, x, _ = settle(G)
        other, inside, _ = widest(G, both(G), cap=1e-5)
        far = max(np.abs(centre(G, p, other, inside[p])[0] - x[p]).max() for p in (0, 1))
        same = all((o == b).all() for o, b in zip(on, other))
        say(f"    wide by other linear programs (cap 1e-5): {'the same' if same else 'OTHER'} supports, centres at most {far:.1e} apart")
        if not same or far > 1e-6:
            bad.append("wide")
        rows, sets = {}, {}
        for k in (1, 2, 3):
            end = ending(G, f, HOME, G.range, k)
            nudge(f, k, c := HOME / f"copy-{os.getpid()}.tree")
            for label, path in ((f"UCF on copy {k}", f), (f"all on copy {k}", c)):
                rows[label] = traits(path, HOME, G.range, seed=k if path == f else None, end=end)
                sets[label] = equilibria(path, HOME, G.range, seed=k if path == f else None, end=end)[3]
            c.unlink()
            if k == 1:
                on, x = sets[label]["near"]
                eng = SimpleNamespace(px=[SimpleNamespace(**vars(s), red=s.start - 1) for s in G.side], A=G.A)
                shares = [s.behaviour(v, np.zeros(s.n)) for s, v in zip(G.side, x)]
                sup = [np.r_[False, o[1:]] for o in on]
                h = svd(M.Local(eng, sup, shares, end["sums"]).H, compute_uv=False)
                q = rows[label]
                say(f"    near, copy 1, against t18_map.Local: h_max {close('H', q['near_F3_max'], h[0], 1e-9)}, h_min {close('H', q['near_F3_min'], h[q['near_F3_kept'] - 1], 1e-6)}")
        f.unlink()
        t = pd.DataFrame(rows).T
        base = sets["UCF on copy 1"]
        for w in ("wide", "near"):
            t[f"{w} differs"] = [sum(int((x != y).sum()) for x, y in zip(sets[r][w][0], base[w][0])) for r in t.index]
        for cols in (["level", "level_end", "moved", "wide differs", "wide_played1", "wide_played2", "wide_dim1", "wide_dim2", "wide_F1", "wide_F2", "wide_F3", "wide_gap", "wide_share", "wide_nc"],
                     ["near differs", "near_played1", "near_played2", "near_dim1", "near_dim2", "near_F1", "near_F2", "near_F3", "near_gap", "near_ties", "near_under6", "near_share", "near_nc", "unsettled"]):
            say(t[cols].map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)).to_string())
    say()
    say(f"{'all as it should be' if not bad else 'WRONG: ' + ', '.join(sorted(set(bad)))}")
    (RESULTS / "t36-traits-check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def structure(game):
    """The equilibria alone, with a uniform plan as the point to be near to"""
    f = export(game, "sweep")
    try:
        t = time.time()
        G = Tree(f, HOME)
        on, mid, how = settle(G)
        near = [nearest(G, p, on, mid, a.plan(a.uniform())) for p, a in enumerate(G.side)]
        row = dict(game=game, nodes=G.nodes, seqs=G.side[0].n + G.side[1].n - 2, **how)
        for w, o, x in (("wide", on, mid), ("near", [v > 0 for v in near], near)):
            q = flatness(G, o, x, [np.ones(a.m) for a in G.side], G.range) | gaps(G, o, x, G.range) | rest(G, o, x)
            row |= {f"{w}_{k}": q[k] for k in ("nc", "dim1", "dim2", "ranks_agree", "F1", "F1_zeros", "F1_zeros_due", "F1_cut", "F2", "F2_zeros", "F2_cut", "gap", "ties", "tie_max", "weight")}
        return row | dict(seconds=time.time() - t)
    except Exception as e:                                                 # noqa: BLE001
        return dict(game=game, failed=f"{type(e).__name__}: {e}"[:300])
    finally:
        f.unlink(missing_ok=True)


# ------------------------------------------------------------------ the reference games

EXPLORING = ["leduc:ranks=4:cap=1+skew:1:2880", "signal:seed=1777+skew:2:8787"]
STUCK = ["leduc:cap=1+mistake:15:1:1876", "signal:seed=3066+noise:0.03:8102", "signal:seed=7858", "leduc:bets=2-2+mistake:15:0.5:8216"]


def solved(most=10_005):
    """The 15 games of either family nearest in nodes to the exploring game, among topic 17's confirmed ones that UCF solved in both stored copies at
    the checkpoint of 10,000 (a restart check may step over it) or before"""
    c, r = pd.read_csv(RESULTS / "t17-classes.csv"), pd.read_csv(RESULTS / "t17-confirm.csv.gz")
    r = r[(r.rule == "UCF") & (np.minimum(r.nash_conv, r.nash_conv_last) / r.range <= 1e-11)]
    first = r.groupby(["game", "seed"]).steps.min().unstack()
    c = c[c.confirmed & c.game.isin(first[(first[[2, 3]] <= most).all(axis=1)].index) & ~c.game.isin(HELD)]
    return pd.concat(c[c.family == f].assign(off=lambda d: (d.nodes - n).abs()).sort_values(["off", "game"]).head(15) for f, n in (("leduc", 9577), ("signal", 3781))).game.tolist()


def one(job):
    game, kind = job
    part = HOME / "parts" / f"{t34_runs.hashlib.sha256(game.encode()).hexdigest()[:16]}.json"
    if not part.exists():
        f = export(game, "ref")
        q = traits(f, HOME / f"work-{os.getpid()}")
        f.unlink()
        part.parent.mkdir(exist_ok=True)
        part.write_text(json.dumps(dict(game=game, family=game[:6].strip(":+"), kind=kind) | {k: v.item() if hasattr(v, "item") else v for k, v in q.items()}))
    return json.loads(part.read_text())


def many(fn, jobs, n=2, hours=np.inf):
    """fn over jobs, n at a time, each started only when the training has room, and none after `hours` core-hours"""
    t34_runs.LOAD["jobs"] = 2                                              # then room() waits instead of taking jobs away
    todo, out, t = list(jobs), [], time.time()
    with ProcessPoolExecutor(n, initializer=T.lower_priority) as pool:
        busy = set()
        while todo or busy:
            if todo and (time.time() - t) * n > 3600 * hours:
                print(f"STOPPED EARLY: {hours} core-hours used, {len(todo)} jobs not started", flush=True)
                todo = []
            while todo and len(busy) < n:
                t34_runs.room()
                busy.add(pool.submit(fn, todo.pop(0)))
            done, busy = wait(busy, return_when=FIRST_COMPLETED)
            out += [d.result() for d in done]
            if len(out) % 10 == 0:
                print(f"  {len(out)} of {len(jobs)}, {time.time() - t:.0f} s, training at {t34_runs.training() or 0:.1f} s", flush=True)
    print(f"{fn.__name__}: {len(jobs)} games, {time.time() - t:.0f} s with {n} at a time", flush=True)
    return pd.DataFrame(out)


def reference():
    games = [(g, "solved") for g in solved()] + [(g, "exploring") for g in EXPLORING] + [(g, "stuck") for g in STUCK]
    many(one, games).sort_values(["kind", "family", "nodes"]).to_csv(RESULTS / "t36-reference.csv.gz", index=False)


@functools.lru_cache(maxsize=4)
def unchanged(game):
    """The game without a removal: its Raw, and Tree, supports and plans of `wide`"""
    import t36_games
    r, f = t36_games.base(game), HOME / f"base-{os.getpid()}.tree"
    G = Tree(r.save(f), HOME)
    f.unlink()
    return r, G, *settle(G)[:2]


def taken(game, r, span):
    """What the actions that the changed tree `r` lacks were in `wide` of the unchanged game (cut_ in the docstring)"""
    was, G, on, plans = unchanged(game)
    left = dict(zip(r.ids.tolist(), r.acts))
    at = [(k, was.acts[k].index(a)) for k, i in enumerate(was.ids.tolist()) if i in left for a in was.acts[k] if a not in left[i]]
    rows = []
    for k, j in at:
        p = int(was.who[k])
        a, x, y = G.side[p], plans[p], plans[1 - p]
        i = a.where[k]
        s, own, c = a.start[i] + j, x[a.parent[i]], G.reach(p, y)[i]
        rows.append((bool(on[p][s]), x[s] / own if own else np.nan, own > 0, c > 0, G.loss(p, y)[s] / (c * span) if c else np.nan))
    played, prob, mine, lets, gap = map(np.array, zip(*rows))
    low = lambda v: v.min() if len(v) and not played.any() else np.nan  # noqa: E731
    return at, dict(cut_infosets=len(at), cut_played=bool(played.any()), cut_played_at=int(played.sum()), cut_prob=prob[mine].max() if mine.any() else np.nan, cut_gap=low(gap[mine & lets]),
                    cut_own=int((~mine).sum()), cut_other=int((mine & ~lets).sum()), cut_gap_off=low(gap[~mine & lets]))


def changed(job):
    import t36_games
    game, n, kind, what, nodes, seqs = job
    part = HOME / "down" / f"{t34_runs.hashlib.sha256(f'{game} {n}'.encode()).hexdigest()[:16]}.json"
    if not part.exists():
        f = HOME / f"down-{os.getpid()}.tree"
        try:
            assert game not in HELD, "held back"
            r = t36_games.removed(game, n) if n else t36_games.base(game)
            assert (len(r.nd), r.sequences()) == (nodes, seqs), "not the tree that UCF ran on"
            q = dict(game=game, n=n, kind=kind, what=what)
            if kind in ("action", "history"):
                at, cut = taken(game, r, r.range)
                b = t36_games.base(game)
                assert {(int(b.ids[k]), b.acts[k][j]) for k, j in at} == t36_games.dropped(game, q), "other actions than the description says"
                q |= cut
            q |= traits(r.save(f), HOME / f"work-{os.getpid()}", r.range)
            q["free"] = f"{q['wide_free1']} {q['wide_free2']}"
        except Exception as e:                                             # noqa: BLE001
            return dict(game=game, n=n, kind=kind, what=what, failed=f"{type(e).__name__}: {e}"[:300])
        finally:
            f.unlink(missing_ok=True)
        part.parent.mkdir(exist_ok=True)
        part.write_text(json.dumps({k: v.item() if hasattr(v, "item") else v for k, v in q.items()}))
    return json.loads(part.read_text())


def down():
    keys = ["game", "n", "kind", "what", "nodes", "sequences"]             # and nothing of how UCF did
    u = pd.read_csv(RESULTS / "t36-down.csv.gz", usecols=keys)[keys].drop_duplicates()
    assert not u.duplicated(["game", "n"]).any()
    d = many(changed, list(u.itertuples(index=False, name=None)), 5, hours=0.5).sort_values(["game", "n"])
    if "failed" in d:
        print(d[d.failed.notna()][["game", "n", "kind", "what", "failed"]].to_string())
    if len(d) == len(u):
        d.to_csv(RESULTS / "t36-down-traits.csv.gz", index=False)
    print(f"{len(d)} of {len(u)} games")


def sweep(n):
    c = pd.read_csv(RESULTS / "t17-classes.csv")
    c = c[~c.game.isin(HELD) & (c.seqs <= 1801) & (c.nodes <= 60_000)].sample(n, random_state=36)
    d = many(structure, c.game)
    d.to_csv(RESULTS / "t36-traits-sweep.csv", index=False)
    if "failed" in d:
        print(d[d.failed.notna()][["game", "failed"]].to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    T.lower_priority()
    HOME.mkdir(parents=True, exist_ok=True)
    if what == "check":
        check()
    elif what == "sweep":
        sweep(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    elif what == "reference":
        reference()
    elif what == "down":
        down()
    else:
        sys.exit(__doc__)
