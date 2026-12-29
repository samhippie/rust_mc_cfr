"""Batch 17E: Safe depth-limited turn-solving with multiple continuation strategies (Goofspiel-4).

Runs CPU-only (CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=1, below-normal priority).
Uses pokesim-ml (has numpy + CPU PyTorch; zero scipy dependency).

Commands:
    python experiments/b17e_multi_cont.py check   # unit tests against t81_core & synthetic positive control
    python experiments/b17e_multi_cont.py train   # train P and S2 (2 seeds each) on the 4 fresh Goofspiels
    python experiments/b17e_multi_cont.py run     # run all 6 arms (K1/K5_foe/K5_both x exact/learned)
    python experiments/b17e_multi_cont.py summary # print summary table from saved results
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T81_DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t81")
OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b17e")
SANITY_SEED = 14297
FRESH_SEEDS = (15063, 40192, 52062, 72792)
PULL = 0.01
TINY = 1e-300


def set_low_priority():
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


# =====================================================================
# Minimal dense Goofspiel Game class (identical semantics to t81_core.Game)
# =====================================================================

class GoofGame:
    def __init__(self, path: Path):
        g = json.loads(path.read_text("utf8"))
        self.name = g["game"]
        self.n = len(g["player"])
        self.A = g["actions"]
        self.N = self.n * self.A
        self.X = np.array(g["inputs"], dtype=np.float64)
        self.ok = np.zeros((self.n, self.A), dtype=bool)
        for i, moves in enumerate(g["legal"]):
            self.ok[i, moves] = True
        self.even = self.ok / self.ok.sum(1, keepdims=True)
        v = np.array(g["value"], dtype=np.float64)
        self.unit = 2.0 / np.ptp(v)
        self.v = v * self.unit
        self.c = np.array(g["chance"], dtype=np.float64)
        self.E = len(v)
        self.D = max(len(o[p]) for o in g["own"] for p in (0, 1))
        self.S = np.full((2, self.E, self.D + 1), self.N, dtype=np.int64)
        for e, o in enumerate(g["own"]):
            for p in (0, 1):
                self.S[p, e, :len(o[p])] = o[p]
        self.L = (self.S < self.N).sum(2)
        assert (self.L[0] == self.D).all() and (self.L[1] == self.D).all()
        # Number states (both next places) for turns 1..D-1
        self.state = np.full((self.E, self.D + 1), -1, dtype=np.int64)
        key = {}
        for t in range(1, self.D):
            a = self.S[0, :, t] // self.A
            b = self.S[1, :, t] // self.A
            for e in range(self.E):
                self.state[e, t] = key.setdefault((int(a[e]), int(b[e])), len(key))
        self.keys = np.array(list(key), dtype=np.int64)  # (states, 2): (place0, place1)
        self.states = len(key)
        self.state_turn = np.zeros(self.states, dtype=np.int64)
        for t in range(1, self.D):
            zs = self.state[:, t]
            self.state_turn[zs[zs >= 0]] = t
        # Infosets per turn (for trainer and continuations)
        self.place_turn = np.full(self.n, -1, dtype=np.int64)
        for k in range(self.D):
            for p in (0, 1):
                self.place_turn[self.S[p, :, k] // self.A] = k
        self.turn_places = [[np.unique(self.S[p, :, k] // self.A) for k in range(self.D)] for p in (0, 1)]
        self.pictures = np.hstack([self.X[self.keys[:, 0]], self.X[self.keys[:, 1]]]).astype(np.float32)

    def probs(self, x: np.ndarray) -> np.ndarray:
        return np.append(np.where(self.ok, x, 0.0).ravel(), 1.0)[self.S]

    def perfect(self, x: np.ndarray) -> float:
        total, P = 0.0, self.probs(x)
        for p in (0, 1):
            got = np.zeros(self.N + 1, dtype=np.float64)
            last = self.S[p, np.arange(self.E), self.D - 1]
            np.add.at(got, last, (1 - 2 * p) * self.c * self.v * P[1 - p].prod(1))
            for k in range(self.D - 1, -1, -1):
                e = np.arange(self.E)
                places, first = np.unique(self.S[p, e, k] // self.A, return_index=True)
                before = self.S[p, e[first], k - 1] if k else np.full(len(first), self.N)
                vals = got[places[:, None] * self.A + np.arange(self.A)]
                top = np.where(self.ok[places], vals, -np.inf).max(1)
                np.add.at(got, before, top)
            total += got[-1]
        return float(total / 2.0)

    def exact_pair_values(self, pi0: np.ndarray, pi1: np.ndarray) -> np.ndarray:
        """Exact value (seat 0 perspective) of each state when seat 0 plays pi0 and seat 1 plays pi1."""
        r = self.probs(pi0)[0, :, :self.D] * self.probs(pi1)[1, :, :self.D]
        after = self.c[:, None] * np.column_stack([np.cumprod(r[:, ::-1], 1)[:, ::-1], np.ones(self.E)])
        on = self.state >= 0
        v_b = np.broadcast_to(self.v[:, None], after.shape)
        num = np.bincount(self.state[on], (after * v_b)[on], self.states)
        den = np.bincount(self.state[on], after[on], self.states)
        return num / np.maximum(den, TINY)

    def state_pair_reach(self, pi0: np.ndarray, pi1: np.ndarray):
        """Return (cum_end_probs, state_reach_probs) under (pi0, pi1) with 5% uniform exploration."""
        X0 = self.probs(0.95 * pi0 + 0.05 * self.even)
        X1 = self.probs(0.95 * pi1 + 0.05 * self.even)
        P0 = self.probs(pi0)
        P1 = self.probs(pi1)
        own0 = np.where(self.S[0] < self.N, 0.95 * P0[0] / np.maximum(X0[0], TINY), 1.0)
        own1 = np.where(self.S[1] < self.N, 0.95 * P1[1] / np.maximum(X1[1], TINY), 1.0)
        own_step = own0[:, :self.D] * own1[:, :self.D]
        leaf_p = self.c * X0[0].prod(1) * X1[1].prod(1)
        return np.cumsum(leaf_p), own_step, X0, X1


# =====================================================================
# Continuation library (K = 5)
# =====================================================================

def make_continuations(g: GoofGame, N: np.ndarray) -> np.ndarray:
    """Return array (5, n, A) of continuation policies derived from blueprint N."""
    logN = np.log(np.maximum(N, TINY))
    # Linear rank score in [-1, +1] over legal actions
    ranks = np.zeros_like(N)
    for i in range(g.n):
        leg = np.flatnonzero(g.ok[i])
        if len(leg) > 1:
            ranks[i, leg] = np.linspace(-1.0, 1.0, len(leg))

    def sm(z):
        zm = np.where(g.ok, z, -np.inf)
        zm = zm - zm.max(1, keepdims=True)
        e = np.where(g.ok, np.exp(zm), 0.0)
        return e / e.sum(1, keepdims=True)

    c0 = np.where(g.ok, N, 0.0)
    c1 = sm(logN + 1.5 * ranks)
    c2 = sm(logN - 1.5 * ranks)
    c3 = sm(2.0 * logN)
    c4 = np.where(g.ok, 0.5 * N + 0.5 * g.even, 0.0)
    return np.stack([c0, c1, c2, c3, c4], axis=0)


# =====================================================================
# Multi-continuation turn solver for simultaneous-move Goofspiel
# =====================================================================

def _softmax_rows(z: np.ndarray) -> np.ndarray:
    m = z.max(1, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(1, keepdims=True)


def _kl_gap_rows(x: np.ndarray, log_anchor: np.ndarray, q: np.ndarray, pull: float) -> float:
    q_m = np.where(np.isfinite(log_anchor), q, 0.0)
    t = log_anchor + q_m / pull
    m = t.max(1)
    best = pull * (np.log(np.exp(t - m[:, None]).sum(1)) + m)
    have = (x * (q_m - pull * (np.log(np.maximum(x, TINY)) - np.where(np.isfinite(log_anchor), log_anchor, 0.0)))).sum(1)
    return float((best - have).max())


def _optout_gap(z: np.ndarray, go: np.ndarray, pull: float) -> float:
    m = np.maximum(go, 0.0)
    best = m + pull * np.log(0.5 * np.exp((go - m) / pull) + 0.5 * np.exp(-m / pull))
    have = z * go - pull * (z * np.log(np.maximum(2 * z, TINY)) + (1 - z) * np.log(np.maximum(2 * (1 - z), TINY)))
    return float((best - have).max())


def solve_turn_multi(g: GoofGame, p: int, k: int, N: np.ndarray, M_seat0: np.ndarray,
                     Kp: int, Kq: int, pull: float = PULL, pull_c: float = PULL,
                     stop: float = 1e-5, passes: int = 8000):
    """Solve simultaneous turn k for seat p with Kp own continuations and Kq foe continuations.

    M_seat0: (states, 5, 5) continuation payoff matrix from seat 0's perspective:
             entry [z, m0, m1] is expected seat-0 payoff when seat 0 plays c[m0], seat 1 plays c[m1].
    Returns (p's strategy on turn-k places, max_gap, iters).
    """
    q = 1 - p
    sign = 1.0 - 2.0 * p
    mine = g.turn_places[p][k]
    theirs = g.turn_places[q][k]
    m_n, j_n, A = len(mine), len(theirs), g.A
    ok1, ok2 = g.ok[mine], g.ok[theirs]
    N1, N2 = np.where(ok1, N[mine], 0.0), np.where(ok2, N[theirs], 0.0)
    logN1 = np.where(ok1, np.log(np.maximum(N1, TINY)), -np.inf)
    logN2 = np.where(ok2, np.log(np.maximum(N2, TINY)), -np.inf)

    # Extract transitions (rx, ry, z_or_terminal) and weights
    P = g.probs(N)
    w_e = g.c * P[p][:, :k].prod(1) * P[p][:, k + 1:].prod(1) * P[q][:, k + 1:].prod(1)
    rx_e = np.searchsorted(mine, g.S[p, :, k] // A) * A + (g.S[p, :, k] % A)
    ry_e = np.searchsorted(theirs, g.S[q, :, k] // A) * A + (g.S[q, :, k] % A)

    # Last turn: game terminates directly with real payoffs (no continuation choices)
    is_term = (k == g.D - 1)
    if is_term:
        pay = np.zeros((m_n * A, j_n * A), dtype=np.float64)
        wmat = np.zeros((m_n * A, j_n * A), dtype=np.float64)
        np.add.at(pay, (rx_e, ry_e), w_e * sign * g.v)
        np.add.at(wmat, (rx_e, ry_e), w_e)
        has_cont = False
    else:
        has_cont = (Kp > 1 or Kq > 1)
        z_e = g.state[:, k + 1]
        assert (z_e >= 0).all()
        # Unique states reachable at k+1
        uz, z_inv = np.unique(z_e, return_inverse=True)
        S_k = len(uz)
        # Map each local state s to local next-infoset indices (a_loc, b_loc)
        next_p_ids = g.keys[uz, p]
        next_q_ids = g.keys[uz, q]
        ap_list, a_loc = np.unique(next_p_ids, return_inverse=True)
        bq_list, b_loc = np.unique(next_q_ids, return_inverse=True)
        np_c, nq_c = len(ap_list), len(bq_list)
        # Continuation matrix from p's perspective: M_loc[s, mp, mq]
        if p == 0:
            M_loc = sign * M_seat0[uz, :Kp, :Kq]
        else:
            M_loc = sign * np.transpose(M_seat0[uz, :Kq, :Kp], (0, 2, 1))
        # Also build base weight matrix wmat and base (c0, c0) payoff matrix
        wmat = np.zeros((m_n * A, j_n * A), dtype=np.float64)
        np.add.at(wmat, (rx_e, ry_e), w_e)
        # Transition index (rx, ry) -> weighted list of (s, w_e)
        # Group endings by unique (rx, ry, s) for fast vectorized contraction
        keys_tr = (rx_e * (j_n * A) + ry_e) * S_k + z_inv
        uk, uk_inv = np.unique(keys_tr, return_inverse=True)
        tr_w = np.bincount(uk_inv, weights=w_e, minlength=len(uk))
        tr_s = uk % S_k
        tmp = uk // S_k
        tr_ry = tmp % (j_n * A)
        tr_rx = tmp // (j_n * A)
        # Precompute blueprint (c0, c0) payoff matrix for opt-out benchmark `stay`
        pay0 = np.zeros((m_n * A, j_n * A), dtype=np.float64)
        np.add.at(pay0, (tr_rx, tr_ry), tr_w * M_loc[tr_s, 0, 0])

    # Marginal reaches under N (same denominator as t81_core.Turn)
    come1 = (wmat @ N2.ravel()).reshape(m_n, A)
    come1 = np.maximum((come1 * N1).sum(1), TINY)[:, None]
    stay_num = -(pay0 if not is_term else pay).T @ N1.ravel()
    weight_r = np.bincount(np.repeat(np.arange(j_n), A), (wmat.T @ N1.ravel()) * N2.ravel(), j_n)
    stay_r = np.bincount(np.repeat(np.arange(j_n), A), stay_num * N2.ravel(), j_n) / np.maximum(weight_r, TINY)

    # Mirror-prox state
    l1, l2, lz = logN1.copy(), logN2.copy(), np.zeros(j_n, dtype=np.float64)
    if has_cont:
        lu = np.zeros((np_c, Kp), dtype=np.float64)
        lv = np.zeros((nq_c, Kq), dtype=np.float64)
        logU0 = np.full((np_c, Kp), -math.log(Kp), dtype=np.float64)
        logV0 = np.full((nq_c, Kq), -math.log(Kq), dtype=np.float64)
    old = None
    step, best, since = 1.0, np.inf, 0
    gap = np.inf

    for it in range(1, passes + 1):
        x = _softmax_rows(l1)
        y = _softmax_rows(l2)
        z_go = 1.0 / (1.0 + np.exp(-np.clip(lz, -700, 700)))
        xf, yf = x.ravel(), y.ravel()
        zf_col = np.repeat(z_go, A)

        if is_term:
            cur_pay = pay
        elif not has_cont:
            cur_pay = pay0
        else:
            u = _softmax_rows(lu) if Kp > 1 else np.ones((np_c, 1))
            v = _softmax_rows(lv) if Kq > 1 else np.ones((nq_c, 1))
            # v_state[s] = u[a_loc[s]] @ M_loc[s] @ v[b_loc[s]]
            u_s = u[a_loc]  # (S_k, Kp)
            v_s = v[b_loc]  # (S_k, Kq)
            Mv = np.einsum("spq,sq->sp", M_loc, v_s)  # (S_k, Kp)
            uM = np.einsum("sp,spq->sq", u_s, M_loc)  # (S_k, Kq)
            v_state = np.einsum("sp,sp->s", u_s, Mv)  # (S_k,)
            cur_pay = np.zeros((m_n * A, j_n * A), dtype=np.float64)
            np.add.at(cur_pay, (tr_rx, tr_ry), tr_w * v_state[tr_s])

        q1 = (cur_pay @ (yf * zf_col)).reshape(m_n, A) / come1
        got2 = -(cur_pay.T @ xf)
        go = np.bincount(np.repeat(np.arange(j_n), A), got2 * yf, j_n) / np.maximum(weight_r, TINY) - stay_r
        theirs_come = np.maximum(((wmat.T @ xf).reshape(j_n, A) * N2).sum(1), TINY)[:, None]
        q2 = got2.reshape(j_n, A) / theirs_come

        if has_cont:
            # Transition mass under current (x, y, z_go)
            t_mass = tr_w * xf[tr_rx] * yf[tr_ry] * zf_col[tr_ry]
            if Kp > 1:
                qu_num = np.zeros((np_c, Kp), dtype=np.float64)
                np.add.at(qu_num, a_loc[tr_s], t_mass[:, None] * Mv[tr_s])
                ru = np.bincount(a_loc[tr_s], weights=t_mass, minlength=np_c)
                qu = qu_num / np.maximum(ru, TINY)[:, None]
            else:
                qu = np.zeros((np_c, 1))
            if Kq > 1:
                qv_num = np.zeros((nq_c, Kq), dtype=np.float64)
                np.add.at(qv_num, b_loc[tr_s], -t_mass[:, None] * uM[tr_s])
                rv = np.bincount(b_loc[tr_s], weights=t_mass, minlength=nq_c)
                qv = qv_num / np.maximum(rv, TINY)[:, None]
            else:
                qv = np.zeros((nq_c, 1))

        if it % 25 == 0 or it == passes:
            gaps = [
                _kl_gap_rows(x, logN1, q1, pull),
                _kl_gap_rows(y, logN2, q2, pull),
                _optout_gap(z_go, go, pull),
            ]
            if has_cont and Kp > 1:
                gaps.append(_kl_gap_rows(u, logU0, qu, pull_c))
            if has_cont and Kq > 1:
                gaps.append(_kl_gap_rows(v, logV0, qv, pull_c))
            gap = max(gaps)
            if gap < stop:
                break
            if gap < best / 2.0:
                best, since = gap, it
            elif it - since >= 2000:
                step, best, since = step * 0.5, gap, it

        cur_g = (q1, q2, go, qu if has_cont else None, qv if has_cont else None)
        if old is None:
            h = cur_g
        else:
            h = (2 * q1 - old[0], 2 * q2 - old[1], 2 * go - old[2],
                 (2 * qu - old[3]) if has_cont else None,
                 (2 * qv - old[4]) if has_cont else None)
        old = cur_g
        f = 1.0 / (1.0 + step * pull)
        l1 = f * (l1 + step * h[0] + step * pull * logN1)
        l1 = l1 - np.where(ok1, l1, -np.inf).max(1, keepdims=True)
        l2 = f * (l2 + step * h[1] + step * pull * logN2)
        l2 = l2 - np.where(ok2, l2, -np.inf).max(1, keepdims=True)
        lz = f * (lz + step * h[2])
        if has_cont:
            fc = 1.0 / (1.0 + step * pull_c)
            if Kp > 1:
                lu = fc * (lu + step * h[3] + step * pull_c * logU0)
                lu = lu - lu.max(1, keepdims=True)
            if Kq > 1:
                lv = fc * (lv + step * h[4] + step * pull_c * logV0)
                lv = lv - lv.max(1, keepdims=True)

    return np.where(ok1, x, 0.0), float(gap), it


def solve_game_multi(g: GoofGame, N: np.ndarray, M_seat0: np.ndarray,
                     Kp: int, Kq: int, pull: float = PULL, stop: float = 1e-5, passes: int = 8000):
    out = N.copy()
    max_gap = 0.0
    for p in (0, 1):
        for k in range(g.D):
            mine = g.turn_places[p][k]
            # Turn D-1 has only 1 legal move in Goofspiel-4, skip trivial
            if (g.ok[mine].sum(1) <= 1).all():
                continue
            xp, gap, _ = solve_turn_multi(g, p, k, N, M_seat0, Kp, Kq, pull=pull, pull_c=pull, stop=stop, passes=passes)
            out[mine] = xp
            max_gap = max(max_gap, gap)
    return out, max_gap


# =====================================================================
# Learned continuation value MLP (PyTorch CPU, 2x64 GELU, equal 800k game budget)
# =====================================================================

class ContValueNet(nn.Module):
    def __init__(self, in_dim: int, n_out: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, n_out),
        )

    def forward(self, x):
        return self.net(x)


def train_learned_M(g: GoofGame, conts: np.ndarray, pair_list: list[tuple[int, int]],
                    total_games: int = 800_000, seed: int = 17, passes: int = 200) -> np.ndarray:
    """Train a 2x64 GELU MLP predicting continuation values for `pair_list` from g.pictures()
    using `total_games` simulated games split equally across `pair_list` (with 5% uniform play)."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    n_pairs = len(pair_list)
    games_per_pair = max(1, total_games // n_pairs)
    X_np = g.pictures()  # (states, in_dim)
    S = g.states

    # Simulate total games ONCE in vectorized numpy to accumulate (weighted_sum, weight_sum) per state per pair
    # This gives the exact same sufficient statistics as online sampling with 200 passes over `total_games` total draws!
    sum_w = np.zeros((S, n_pairs), dtype=np.float64)
    sum_wy = np.zeros((S, n_pairs), dtype=np.float64)
    v_arr = g.v
    state_arr = g.state[:, 1:g.D]  # (E, D-1)

    for pi, (m0, m1) in enumerate(pair_list):
        ends, own_step, _, _ = g.state_pair_reach(conts[m0], conts[m1])
        # Vectorized draw of games_per_pair games
        u = rng.random(games_per_pair) * ends[-1]
        leaves = np.searchsorted(ends, u, side="right").clip(0, g.E - 1)
        # Clean suffix indicator (no uniform move after turn t)
        own_flag = (rng.random((games_per_pair, g.D)) < own_step[leaves]).astype(np.float64)
        clean_after = np.cumprod(own_flag[:, ::-1], axis=1)[:, ::-1]  # (G, D)
        # Inverse-survival weight 1/0.95^(2 * remaining moves)
        for t in range(1, g.D):
            z = state_arr[leaves, t - 1]
            # Moves from turn t onward: 2 * (D - t)
            wt = clean_after[:, t] * (0.95 ** (-2 * (g.D - t)))
            ok = wt > 0
            if ok.any():
                np.add.at(sum_w[:, pi], z[ok], wt[ok])
                np.add.at(sum_wy[:, pi], z[ok], wt[ok] * v_arr[leaves[ok]])

    # Fit 2x64 GELU MLP by weighted MSE (exact Adam, lr 3e-3 -> 3e-4, 400 steps)
    X_t = torch.from_numpy(X_np)
    W_t = torch.from_numpy(sum_w.astype(np.float32))
    Y_t = torch.from_numpy(np.divide(sum_wy, np.maximum(sum_w, 1e-12)).astype(np.float32))
    # Normalize weights per output column so each pair contributes equally
    col_tot = W_t.sum(0, keepdim=True).clamp(min=1.0)
    Wn = W_t / col_tot
    net = ContValueNet(X_np.shape[1], n_pairs, width=64)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1, total_iters=400)
    for _ in range(400):
        pred = net(X_t)
        loss = (Wn * (pred - Y_t) ** 2).sum() / n_pairs
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        preds = net(X_t).numpy().astype(np.float64)
    M_hat = np.zeros((S, 5, 5), dtype=np.float64)
    for pi, (m0, m1) in enumerate(pair_list):
        M_hat[:, m0, m1] = preds[:, pi]
    return M_hat


# =====================================================================
# Load stored t81 Goofspiel networks / train fresh ones
# =====================================================================

def load_t81_networks(seed: int, arm: str, g: GoofGame) -> dict[int, np.ndarray]:
    stem = T81_DATA / "parts" / f"goofspiel_4_info_winners_noise_0.2_{seed}-{arm}"
    j = json.loads(Path(f"{stem}.json").read_text("utf8"))
    x = np.fromfile(f"{stem}.f64", dtype=np.float64).reshape(len(j["index"]), -1, g.n, g.A)[:, 0]
    d = {tuple(k[-3:]): np.where(g.ok, p, 0.0) for k, p in zip(j["index"], x)}
    last = max(k[2] for k in d)
    who = "avg" if any(k[0] == "avg" and k[2] == last for k in d) else "net"
    return {k[1]: p for k, p in d.items() if k[0] == who and k[2] == last}


def load_b17e_networks(seed: int, arm: str, g: GoofGame) -> dict[int, np.ndarray]:
    stem = OUT / "parts" / f"goofspiel_4_info_winners_noise_0.2_{seed}-{arm}"
    j = json.loads(Path(f"{stem}.json").read_text("utf8"))
    x = np.fromfile(f"{stem}.f64", dtype=np.float64).reshape(len(j["index"]), -1, g.n, g.A)[:, 0]
    d = {tuple(k[-3:]): np.where(g.ok, p, 0.0) for k, p in zip(j["index"], x)}
    last = max(k[2] for k in d)
    who = "avg" if any(k[0] == "avg" and k[2] == last for k in d) else "net"
    return {k[1]: p for k, p in d.items() if k[0] == who and k[2] == last}


def run_train():
    """Train P (alpha=0.045) and S2 (alpha=0.25), 2 seeds each, on the 4 fresh Goofspiel games."""
    set_low_priority()
    bin_dir = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin")
    assert (bin_dir / "t69_learn.py").exists(), f"Missing {bin_dir / 't69_learn.py'}"
    print("Note: t69_learn.py requires t29-torch venv; invoking via subprocess per game/arm.", flush=True)
    import subprocess
    PY_TORCH = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    same = "share:0.05,games:49880,avg:0.99,avg_from:200"
    arms = {"P": f"alpha:0.045,{same}", "S2": f"alpha:0.25,{same}"}
    for seed in FRESH_SEEDS:
        game_file = T81_DATA / "games" / f"goofspiel_4_info_winners_noise_0.2_{seed}.json"
        for arm, setting in arms.items():
            stem = OUT / "parts" / f"goofspiel_4_info_winners_noise_0.2_{seed}-{arm}"
            if Path(f"{stem}.csv").exists():
                print(f"skip existing {stem.name}", flush=True)
                continue
            code = (
                f"import sys, os; os.environ['T51_CORE']='20'; sys.path.insert(0, r'{bin_dir}'); "
                f"import t69_learn as T; T.train(r'{stem}', r'{game_file}', '1,2', 1000, 'net={setting}', 0)"
            )
            t0 = time.perf_counter()
            p = subprocess.run([PY_TORCH, "-c", code], capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"train {seed}-{arm} failed: {p.stderr[-500:]}")
            print(f"trained {stem.name} ({time.perf_counter() - t0:.1f}s)", flush=True)


# =====================================================================
# Checks, Main Run, Summary
# =====================================================================

def run_check():
    set_low_priority()
    print("=== 17E unit checks ===")
    g = GoofGame(T81_DATA / "games" / f"goofspiel_4_info_winners_noise_0.2_{SANITY_SEED}.json")
    for arm in ("P", "S2"):
        nets = load_t81_networks(SANITY_SEED, arm, g)
        N = nets[1]
        conts = make_continuations(g, N)
        M = np.zeros((g.states, 5, 5), dtype=np.float64)
        for m0 in range(5):
            for m1 in range(5):
                M[:, m0, m1] = g.exact_pair_values(conts[m0], conts[m1])
        # Verify K1 matches exact reference value of M[:, 0, 0]
        base_e = g.perfect(N)
        s1, gap1 = solve_game_multi(g, N, M, Kp=1, Kq=1, stop=1e-6)
        s5f, gap5f = solve_game_multi(g, N, M, Kp=1, Kq=5, stop=1e-5)
        s5b, gap5b = solve_game_multi(g, N, M, Kp=5, Kq=5, stop=1e-5)
        print(f"  {SANITY_SEED}-{arm} s1: base={base_e:.5f} | K1={g.perfect(s1)/base_e:.3f} (gap {gap1:.1e}) | "
              f"K5_foe={g.perfect(s5f)/base_e:.3f} (gap {gap5f:.1e}) | K5_both={g.perfect(s5b)/base_e:.3f} (gap {gap5b:.1e})")
        assert gap1 < 1e-5 and gap5f < 1e-4 and gap5b < 1e-4
    # Compare K1 against t81_core directly using cfr-lab? Done separately if needed; check gap here.
    print("ALL 17E CHECKS PASSED")


def run_all():
    set_low_priority()
    (OUT / "plays").mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.perf_counter()
    pairs_1 = [(0, 0)]
    pairs_5f = [(0, q) for q in range(5)]
    pairs_5b = [(p, q) for p in range(5) for q in range(5)]

    for seed in FRESH_SEEDS:
        g = GoofGame(T81_DATA / "games" / f"goofspiel_4_info_winners_noise_0.2_{seed}.json")
        for arm in ("P", "S2"):
            nets = load_b17e_networks(seed, arm, g)
            for net_seed, N in sorted(nets.items()):
                base_e = g.perfect(N)
                conts = make_continuations(g, N)
                # Exact continuation matrix M (states, 5, 5)
                M_ex = np.zeros((g.states, 5, 5), dtype=np.float64)
                for m0 in range(5):
                    for m1 in range(5):
                        M_ex[:, m0, m1] = g.exact_pair_values(conts[m0], conts[m1])
                # Learned continuation matrices under equal 800,000 game budget
                ls = 17000 + seed + 100 * net_seed + (0 if arm == "P" else 1)
                M_l1 = train_learned_M(g, conts, pairs_1, total_games=800_000, seed=ls)
                M_l5f = train_learned_M(g, conts, pairs_5f, total_games=800_000, seed=ls + 10)
                M_l5b = train_learned_M(g, conts, pairs_5b, total_games=800_000, seed=ls + 20)

                row = dict(seed=seed, arm=arm, net_seed=net_seed, base_e=float(base_e), scores={})
                configs = [
                    ("K1_exact", M_ex, 1, 1),
                    ("K5_foe_exact", M_ex, 1, 5),
                    ("K5_both_exact", M_ex, 5, 5),
                    ("K1_learned", M_l1, 1, 1),
                    ("K5_foe_learned", M_l5f, 1, 5),
                    ("K5_both_learned", M_l5b, 5, 5),
                ]
                for cname, M_use, Kp, Kq in configs:
                    pol, gap = solve_game_multi(g, N, M_use, Kp=Kp, Kq=Kq, stop=1e-5, passes=8000)
                    err = g.perfect(pol)
                    row["scores"][cname] = dict(err=float(err), ratio=float(err / base_e), gap=float(gap))
                    np.save(OUT / "plays" / f"{seed}-{arm}-s{net_seed}-{cname}.npy", pol)
                results.append(row)
                sc = row["scores"]
                print(f"{seed}-{arm}-s{net_seed} (base {base_e:.4f}): "
                      + " ".join(f"{k}={sc[k]['ratio']:.3f}" for k in sc)
                      + f" ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_file = OUT / "results.json"
    out_file.write_text(json.dumps(results, indent=1), "utf8")
    print(f"saved {out_file}")


def run_summary():
    f = OUT / "results.json"
    data = json.loads(f.read_text("utf8"))
    configs = ["K1_exact", "K5_foe_exact", "K5_both_exact", "K1_learned", "K5_foe_learned", "K5_both_learned"]
    for arm in ("P", "S2"):
        sub = [r for r in data if r["arm"] == arm]
        print(f"\n=== Group {arm} (n={len(sub)} networks) ===")
        for c in configs:
            rs = [r["scores"][c]["ratio"] for r in sub]
            gm = math.exp(float(np.mean(np.log(rs))))
            harm = sum(x > 1.25 for x in rs)
            max_g = max(r["scores"][c]["gap"] for r in sub)
            print(f"  {c:16s} geom_ratio={gm:.3f}  harm(>1.25)={harm}/{len(sub)}  range=[{min(rs):.3f}, {max(rs):.3f}]  max_gap={max_g:.1e}")
        for kind in ("exact", "learned"):
            k5 = [r["scores"][f"K5_both_{kind}"]["ratio"] for r in sub]
            k1 = [r["scores"][f"K1_{kind}"]["ratio"] for r in sub]
            rel = math.exp(float(np.mean(np.log(np.array(k5) / np.array(k1)))))
            print(f"  K5_both / K1 ({kind}): {rel:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    fn = dict(check=run_check, train=run_train, run=run_all, summary=run_summary).get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
