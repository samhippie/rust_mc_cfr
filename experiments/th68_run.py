"""Topic T68: First Truly Single-Visit Multi-Step Sparse Context Game
(C = 1,024 Contextualized 3-Card Kuhn Poker).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file. Every arm runs directly via unmodified t94_trainer.learn
with touch=1 and dummy exact_policies (NO T.run()).

Subcommands:
  - select:    generate & verify C=1,024 contextualized 3-card Kuhn Poker games (cfr-lab venv)
  - calibrate: calibrate table_every100 LR in {0.003333, 0.01, 0.03, 0.10} on trial seed (t29-torch venv)
  - train:     run all 4 arms via unmodified t94_trainer.learn with touch=1 (t29-torch venv)
  - read:      independent float64 parity checks, df=7 paired 95% t-CIs, G_valid,
               P0/P1/P2 verdicts, disjoint R0-R4b partition, sparsity & CB dominance
               diagnostics, and JSON summary export (cfr-lab venv)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/theory/t68")

# Game constants
C_CONTEXTS = 1024
H_SLOTS = 4          # 0: P0 root, 1: P1 after C, 2: P1 after B, 3: P0 after CB
N_CARDS = 3
DEALS = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))
N_DEALS = len(DEALS)  # 6
PATHS = ("CC", "CBC", "CBF", "BC", "BF")
N_PATHS = len(PATHS)  # 5
INFOSETS_PER_CTX = H_SLOTS * N_CARDS  # 12
LEAVES_PER_CTX = N_DEALS * N_PATHS    # 30
NI = C_CONTEXTS * INFOSETS_PER_CTX    # 12,288
ACTIONS = 2
L_LEAVES = C_CONTEXTS * LEAVES_PER_CTX  # 30,720
Z_DIM = 4
D_DIM = 4
FEAT_DIM = Z_DIM + D_DIM + N_CARDS + H_SLOTS + 1  # 16
EXPECTED_RANGE = 2.0

# Selection thresholds (T68.md pre-sweep amendment for M2-normalized [-1, 1] scale)
NC_UNIFORM_MIN = 0.10
NC_CONST_BEST_MIN = 0.06
REACH_TOL = 1e-10
PAYOFF_BOUND_TOL = 1e-12

# Seed reservations (T68.md)
MAIN_SEED_START = 1251000
MAIN_SEED_MAX = 1251399
MAIN_COUNT = 8
TRIAL_SEED_START = 1251900
TRIAL_SEED_MAX = 1251999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1251801, 1251802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"
DEFAULT_CALIBRATION_JSON = HOME / "trial" / "calibration.json"

# Locked hyperparameters (T68.md)
LOCKED_PASSES = 400
LOCKED_GAMES = 64
LOCKED_NOISE = 1
LOCKED_TOUCH = 1
LOCKED_ALPHA = 0.10
LOCKED_END = 0.1
LOCKED_CLIP = 0.2
LOCKED_NORM = 1.0
LOCKED_AVG = 0.99
LOCKED_AVG_FROM = 100
LOCKED_ROUNDS = 2
LOCKED_WIDTH = 64
LOCKED_NET_RATE = 0.001
TABLE_LR_GRID = (0.003333, 0.01, 0.03, 0.10)

SAVE_CKPTS = (100, 200, 300, 400)

FLOOR_PRIMARY = 1e-9
FLOOR_SENS = 1e-12

BAND_LO = 0.85
BAND_HI = 1.15
WINS_HELPS_MIN = 6
WINS_HURTS_MAX = 2
LEARN_FRAC_MAX = 0.50
LEARN_GAMES_MIN = 7
SPARSE_CB_MIN = 0.15

VISIT_BINS = (
    ("v_0", lambda v: v == 0),
    ("v_1", lambda v: v == 1),
    ("v_2_5", lambda v: (v >= 2) & (v <= 5)),
    ("v_6p", lambda v: v >= 6),
)


def build_arms(table_rate: float) -> tuple[dict, ...]:
    arms = (
        dict(
            name="table_every100",
            kind="table",
            width=LOCKED_WIDTH,
            ref="own",
            decay=None,
            every=100,
            share=0.05,
            rate=float(table_rate),
        ),
        dict(
            name="net_every100_s05",
            kind="net",
            width=LOCKED_WIDTH,
            ref="own",
            decay=None,
            every=100,
            share=0.05,
            rate=LOCKED_NET_RATE,
        ),
        dict(
            name="net_ema99_s05",
            kind="net",
            width=LOCKED_WIDTH,
            ref="ema",
            decay=0.99,
            every=1,
            share=0.05,
            rate=LOCKED_NET_RATE,
        ),
        dict(
            name="net_ema99_s01",
            kind="net",
            width=LOCKED_WIDTH,
            ref="ema",
            decay=0.99,
            every=1,
            share=0.01,
            rate=LOCKED_NET_RATE,
        ),
    )
    for a in arms:
        if a["ref"] == "ema":
            assert a["every"] == 1, f"EMA arm {a['name']} must have every=1"
    return arms


MANIFEST_COLS = [
    "base_idx",
    "base_seed",
    "game_name",
    "json_path",
    "c_contexts",
    "ni",
    "l_leaves",
    "max_abs_payoff",
    "value_min",
    "value_max",
    "payoff_range",
    "reach_uniform_sum",
    "nc_unif",
    "nc_const_best",
    "br1_const_best",
    "br0_const_best",
    "unique_inputs",
    "strict_dom_min_frac",
]


# ----------------------------------------------------------------------------
# Pure-numpy/scipy Contextualized 3-Card Kuhn Poker game builder & evaluators
# ----------------------------------------------------------------------------

def _infoset_idx(c: int, h: int, k: int) -> int:
    return c * INFOSETS_PER_CTX + h * N_CARDS + k


def build_payoff_arrays_from_params(z, u_cards, u_b):
    """Build per-context ante, bet, card strengths, and raw payoff tables.

    Shapes:
      z:       (C, 4)
      u_cards: (3, 4)  orthonormal rows
      u_b:     (4,)    unit norm
    Returns dict with:
      a_c: (C,), b_c: (C,), v: (C, 3), max_abs_payoff: float,
      norm_a: (C,), norm_b: (C,),
      pay_CC, pay_CBC, pay_CBF, pay_BC, pay_BF: each (C, 3, 3) (diagonal unused/0)
    """
    import numpy as np

    c_cnt = z.shape[0]
    v = z @ u_cards.T                           # (C, 3)
    a_c = np.ones(c_cnt, dtype=np.float64)      # (C,)
    b_c = np.exp(0.75 * (z @ u_b))              # (C,)
    max_abs_payoff = float(np.max(a_c + b_c))

    delta = v[:, :, None] - v[:, None, :]       # (C, c0, c1)
    th = np.tanh(3.0 * delta)                   # (C, c0, c1)
    pot_cc = a_c[:, None, None]
    pot_big = (a_c + b_c)[:, None, None]

    pay_cc = (pot_cc * th) / max_abs_payoff
    pay_cbc = (pot_big * th) / max_abs_payoff
    pay_bc = pay_cbc.copy()
    pay_cbf = np.broadcast_to((-a_c / max_abs_payoff)[:, None, None], (c_cnt, 3, 3)).copy()
    pay_bf = np.broadcast_to((a_c / max_abs_payoff)[:, None, None], (c_cnt, 3, 3)).copy()

    return dict(
        a_c=a_c,
        b_c=b_c,
        v=v,
        max_abs_payoff=max_abs_payoff,
        norm_a=a_c / max_abs_payoff,
        norm_b=b_c / max_abs_payoff,
        pay_CC=pay_cc,
        pay_CBC=pay_cbc,
        pay_CBF=pay_cbf,
        pay_BC=pay_bc,
        pay_BF=pay_bf,
    )


def build_kuhn_game(seed: int, c_contexts: int = C_CONTEXTS) -> tuple[dict, dict]:
    """Deterministically generate a C-context 3-card Kuhn Poker game."""
    import numpy as np

    rng = np.random.default_rng(seed)

    # Context features: z_c ~ Uniform(S^3), d_c ~ N(0,1)^4 / 2
    z_raw = rng.standard_normal((c_contexts, Z_DIM))
    z = z_raw / np.linalg.norm(z_raw, axis=1, keepdims=True)
    d = rng.standard_normal((c_contexts, D_DIM)) / 2.0

    # Shared game rule parameters: orthonormal u_0, u_1, u_2 in R^4 + unit u_b in S^3
    g_u = rng.standard_normal((Z_DIM, N_CARDS))
    q_mat, _ = np.linalg.qr(g_u, mode="reduced")  # (4, 3)
    u_cards = q_mat.T.copy()                       # (3, 4), orthonormal rows
    # Random sign flip so orientation is uniform on O(3)
    signs = rng.choice([-1.0, 1.0], size=(N_CARDS, 1))
    u_cards *= signs
    u_b_raw = rng.standard_normal(Z_DIM)
    u_b = u_b_raw / np.linalg.norm(u_b_raw)

    pays = build_payoff_arrays_from_params(z, u_cards, u_b)
    v = pays["v"]
    p_cc = pays["pay_CC"]
    p_cbc = pays["pay_CBC"]
    p_cbf = pays["pay_CBF"]
    p_bc = pays["pay_BC"]
    p_bf = pays["pay_BF"]

    # Build JSON structures matching t29_learn.Game schema
    ni = c_contexts * INFOSETS_PER_CTX
    l_leaves = c_contexts * LEAVES_PER_CTX
    player = []
    before = []
    legal = [[0, 1]] * ni
    inputs = []

    eye3 = np.eye(N_CARDS, dtype=np.float64).tolist()
    eye4 = np.eye(H_SLOTS, dtype=np.float64).tolist()
    z_list = z.tolist()
    d_list = d.tolist()

    for c in range(c_contexts):
        zc = z_list[c]
        dc = d_list[c]
        for h in range(H_SLOTS):
            p_h = 0 if h in (0, 3) else 1
            p_sign = 1.0 if p_h == 0 else -1.0
            oh_h = eye4[h]
            for k in range(N_CARDS):
                player.append(p_h)
                if h == 3:
                    # P0 after CB: previous own slot is P0 root Check (action 0) with card k
                    prev_slot = _infoset_idx(c, 0, k) * ACTIONS + 0
                else:
                    prev_slot = -1
                before.append(prev_slot)
                inputs.append(zc + dc + eye3[k] + oh_h + [p_sign])

    p_deal = 1.0 / float(N_DEALS * c_contexts)
    chance = [p_deal] * l_leaves
    value = []
    own = []

    for c in range(c_contexts):
        for c0, c1 in DEALS:
            s_p0_c = _infoset_idx(c, 0, c0) * ACTIONS + 0
            s_p0_b = _infoset_idx(c, 0, c0) * ACTIONS + 1
            s_p1_cc = _infoset_idx(c, 1, c1) * ACTIONS + 0
            s_p1_cb = _infoset_idx(c, 1, c1) * ACTIONS + 1
            s_p1_bf = _infoset_idx(c, 2, c1) * ACTIONS + 0
            s_p1_bc = _infoset_idx(c, 2, c1) * ACTIONS + 1
            s_p0_cbf = _infoset_idx(c, 3, c0) * ACTIONS + 0
            s_p0_cbc = _infoset_idx(c, 3, c0) * ACTIONS + 1

            # 5 action paths: CC, CBC, CBF, BC, BF
            own.append([[s_p0_c], [s_p1_cc]])
            value.append(float(p_cc[c, c0, c1]))

            own.append([[s_p0_c, s_p0_cbc], [s_p1_cb]])
            value.append(float(p_cbc[c, c0, c1]))

            own.append([[s_p0_c, s_p0_cbf], [s_p1_cb]])
            value.append(float(p_cbf[c, c0, c1]))

            own.append([[s_p0_b], [s_p1_bc]])
            value.append(float(p_bc[c, c0, c1]))

            own.append([[s_p0_b], [s_p1_bf]])
            value.append(float(p_bf[c, c0, c1]))

    val_arr = np.asarray(value, dtype=np.float64)
    vmin = float(val_arr.min())
    vmax = float(val_arr.max())
    payoff_range = float(vmax - vmin)
    assert vmin >= -1.0 - PAYOFF_BOUND_TOL and vmax <= 1.0 + PAYOFF_BOUND_TOL, (
        f"Payoff out of [-1, 1]: [{vmin}, {vmax}]"
    )

    unique_inputs = len({tuple(row) for row in inputs})
    assert unique_inputs == ni, f"Expected {ni} unique inputs, got {unique_inputs}"

    # Check strict dominance fraction for min-strength card at CB (max-strength is always 100%)
    k_max = np.argmax(v, axis=1)
    k_min = np.argmin(v, axis=1)
    strict_dom_min = np.zeros(c_contexts, dtype=bool)
    for c in range(c_contexts):
        km = int(k_min[c])
        opps = [j for j in range(N_CARDS) if j != km]
        # Fold (-a_c) strictly dominates Call iff pay_CBC < pay_CBF for ALL opponent cards
        strict_dom_min[c] = bool(np.all(p_cbc[c, km, opps] < p_cbf[c, km, opps]))

    game_dict = dict(
        game=f"t68:seed={seed}:C={c_contexts}",
        base_seed=int(seed),
        c_contexts=int(c_contexts),
        actions=ACTIONS,
        player=player,
        legal=legal,
        before=before,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
    )
    meta = dict(
        seed=int(seed),
        c_contexts=int(c_contexts),
        ni=ni,
        l_leaves=l_leaves,
        max_abs_payoff=pays["max_abs_payoff"],
        value_min=vmin,
        value_max=vmax,
        payoff_range=payoff_range,
        unique_inputs=unique_inputs,
        strict_dom_min_frac=float(strict_dom_min.mean()),
        z=z,
        u_cards=u_cards,
        u_b=u_b,
        v=v,
        k_max=k_max,
        k_min=k_min,
        strict_dom_min=strict_dom_min,
        **{k: pays[k] for k in ("pay_CC", "pay_CBC", "pay_CBF", "pay_BC", "pay_BF")},
    )
    return game_dict, meta


def extract_payoffs_from_game(game_dict: dict) -> dict:
    """Reconstruct exact (C, 3, 3) normalized payoff arrays directly from serialized JSON."""
    import numpy as np

    c_cnt = int(game_dict["c_contexts"])
    val = np.asarray(game_dict["value"], dtype=np.float64).reshape(c_cnt, N_DEALS, N_PATHS)
    p_cc = np.zeros((c_cnt, 3, 3), dtype=np.float64)
    p_cbc = np.zeros((c_cnt, 3, 3), dtype=np.float64)
    p_cbf = np.zeros((c_cnt, 3, 3), dtype=np.float64)
    p_bc = np.zeros((c_cnt, 3, 3), dtype=np.float64)
    p_bf = np.zeros((c_cnt, 3, 3), dtype=np.float64)
    for d_idx, (c0, c1) in enumerate(DEALS):
        p_cc[:, c0, c1] = val[:, d_idx, 0]
        p_cbc[:, c0, c1] = val[:, d_idx, 1]
        p_cbf[:, c0, c1] = val[:, d_idx, 2]
        p_bc[:, c0, c1] = val[:, d_idx, 3]
        p_bf[:, c0, c1] = val[:, d_idx, 4]
    return dict(
        c_contexts=c_cnt,
        pay_CC=p_cc,
        pay_CBC=p_cbc,
        pay_CBF=p_cbf,
        pay_BC=p_bc,
        pay_BF=p_bf,
    )


def per_context_nash_conv(payoffs: dict, policy) -> "np.ndarray":
    """Exact per-context half-NashConv (C,) from serialized Kuhn Poker payoffs and policy (NI, 2).

    Matches t29_learn.Game.nash_conv(policy) via exact identity:
      (1/C) * sum_c nash_conv_c(pi_c) == game.nash_conv(pi).
    """
    import numpy as np

    c_cnt = int(payoffs["c_contexts"])
    pol = np.asarray(policy, dtype=np.float64).reshape(c_cnt, H_SLOTS, N_CARDS, ACTIONS)
    p0_c = pol[:, 0, :, 0]    # (C, 3) P0 Check at root
    p0_b = pol[:, 0, :, 1]    # (C, 3) P0 Bet at root
    p1_cc = pol[:, 1, :, 0]   # (C, 3) P1 Check after C
    p1_cb = pol[:, 1, :, 1]   # (C, 3) P1 Bet after C
    p1_bf = pol[:, 2, :, 0]   # (C, 3) P1 Fold after B
    p1_bc = pol[:, 2, :, 1]   # (C, 3) P1 Call after B
    p0_cbf = pol[:, 3, :, 0]  # (C, 3) P0 Fold after CB
    p0_cbc = pol[:, 3, :, 1]  # (C, 3) P0 Call after CB

    # P0 sequence realization weights (C, 3)
    x_cc_or_cb = p0_c
    x_cbc = p0_c * p0_cbc
    x_cbf = p0_c * p0_cbf
    x_b = p0_b

    p_cc = payoffs["pay_CC"]
    p_cbc = payoffs["pay_CBC"]
    p_cbf = payoffs["pay_CBF"]
    p_bc = payoffs["pay_BC"]
    p_bf = payoffs["pay_BF"]

    # Mask out same-card deals (diagonal is already 0, mask explicitly for clarity)
    offdiag = (1.0 - np.eye(N_CARDS, dtype=np.float64))[None, :, :]  # (1, 3, 3)

    # P0's context-aware BR against fixed P1: max over {B, CBC, CBF} per (c, c0)
    ev0_b = np.sum(offdiag * (p1_bf[:, None, :] * p_bf + p1_bc[:, None, :] * p_bc), axis=2)
    ev0_cbc = np.sum(offdiag * (p1_cc[:, None, :] * p_cc + p1_cb[:, None, :] * p_cbc), axis=2)
    ev0_cbf = np.sum(offdiag * (p1_cc[:, None, :] * p_cc + p1_cb[:, None, :] * p_cbf), axis=2)
    br0_c = np.maximum(ev0_b, np.maximum(ev0_cbc, ev0_cbf)).sum(axis=1) / float(N_DEALS)

    # P1's context-aware BR against fixed P0: min P0 payoff at h=1 (C vs B) and h=2 (F vs C)
    ev1_cc = np.sum(offdiag * (x_cc_or_cb[:, :, None] * p_cc), axis=1)
    ev1_cb = np.sum(offdiag * (x_cbc[:, :, None] * p_cbc + x_cbf[:, :, None] * p_cbf), axis=1)
    ev1_bf = np.sum(offdiag * (x_b[:, :, None] * p_bf), axis=1)
    ev1_bc = np.sum(offdiag * (x_b[:, :, None] * p_bc), axis=1)
    # BR1 = -min_y E[u0] = max_y E[-u0]
    br1_c = (np.maximum(-ev1_cc, -ev1_cb) + np.maximum(-ev1_bf, -ev1_bc)).sum(axis=1) / float(N_DEALS)

    return 0.5 * (br0_c + br1_c)


def nash_conv_np(payoffs: dict, policy) -> float:
    return float(per_context_nash_conv(payoffs, policy).mean())


def uniform_reach_sum(payoffs: dict, game_dict: dict) -> float:
    """Compute exact sum_l chance[l] * pi0(l) * pi1(l) under uniform policy."""
    import numpy as np

    c_cnt = int(game_dict["c_contexts"])
    ni = c_cnt * INFOSETS_PER_CTX
    chance = np.asarray(game_dict["chance"], dtype=np.float64)
    own = game_dict["own"]
    total = 0.0
    for ell, (s0, s1) in enumerate(own):
        total += chance[ell] * (0.5 ** (len(s0) + len(s1)))
    return float(total)


def solve_nc_const_best(payoffs: dict) -> dict:
    """Exact context-blind baseline nc_const_best via two HiGHS LPs.

    LP 1 (P0 context-blind, 9 + 6C vars):
      Minimize context-aware P1 best-response gain BR1(pi0_const)
      over context-invariant P0 sequence vars (x_B[k], x_CBC[k], x_CBF[k]), k=0..2.
    LP 2 (P1 context-blind, 12 + 3C vars):
      Minimize context-aware P0 best-response gain BR0(pi1_const)
      over context-invariant P1 behavioral vars (y_CC[k], y_CB[k], y_BF[k], y_BC[k]), k=0..2.
    Returns exact nc_const_best = 0.5 * (BR1* + BR0*) and optimal constant strategies.
    """
    import numpy as np
    from scipy import sparse
    from scipy.optimize import linprog

    c_cnt = int(payoffs["c_contexts"])
    p_cc = payoffs["pay_CC"]
    p_cbc = payoffs["pay_CBC"]
    p_cbf = payoffs["pay_CBF"]
    p_bc = payoffs["pay_BC"]
    p_bf = payoffs["pay_BF"]
    inv_norm = 1.0 / float(N_DEALS * c_cnt)

    # --- LP 1: P0 constant strategy ---
    # Var layout: [x_B(0..2), x_CBC(0..2), x_CBF(0..2), w1_C(c, c1), w1_B(c, c1)]
    n_p0 = 9
    n_w1c = c_cnt * 3
    n_w1b = c_cnt * 3
    n_vars1 = n_p0 + n_w1c + n_w1b

    c_obj1 = np.zeros(n_vars1, dtype=np.float64)
    c_obj1[n_p0:] = inv_norm

    rows, cols, data = [], [], []
    row_idx = 0
    # 4 inequality blocks per (c, c1):
    #   -EV_CC - w1_C <= 0
    #   -EV_CB - w1_C <= 0
    #   -EV_BF - w1_B <= 0
    #   -EV_BC - w1_B <= 0
    # Vectorized index construction via (c, c1, c0) for c0 != c1
    cc_idx = np.arange(c_cnt, dtype=np.int64)
    for c1 in range(3):
        opps = [c0 for c0 in range(3) if c0 != c1]
        w1c_col = n_p0 + cc_idx * 3 + c1
        w1b_col = n_p0 + n_w1c + cc_idx * 3 + c1

        # Block 1: -sum_{c0!=c1} (x_CBC[c0] + x_CBF[c0]) * p_cc[c, c0, c1] - w1_C[c, c1] <= 0
        r_base = row_idx + cc_idx
        for c0 in opps:
            vals = -p_cc[:, c0, c1]
            rows.append(r_base); cols.append(np.full(c_cnt, 3 + c0)); data.append(vals)
            rows.append(r_base); cols.append(np.full(c_cnt, 6 + c0)); data.append(vals)
        rows.append(r_base); cols.append(w1c_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

        # Block 2: -sum_{c0!=c1} (x_CBC[c0]*p_cbc + x_CBF[c0]*p_cbf) - w1_C <= 0
        r_base = row_idx + cc_idx
        for c0 in opps:
            rows.append(r_base); cols.append(np.full(c_cnt, 3 + c0)); data.append(-p_cbc[:, c0, c1])
            rows.append(r_base); cols.append(np.full(c_cnt, 6 + c0)); data.append(-p_cbf[:, c0, c1])
        rows.append(r_base); cols.append(w1c_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

        # Block 3: -sum_{c0!=c1} x_B[c0]*p_bf - w1_B <= 0
        r_base = row_idx + cc_idx
        for c0 in opps:
            rows.append(r_base); cols.append(np.full(c_cnt, c0)); data.append(-p_bf[:, c0, c1])
        rows.append(r_base); cols.append(w1b_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

        # Block 4: -sum_{c0!=c1} x_B[c0]*p_bc - w1_B <= 0
        r_base = row_idx + cc_idx
        for c0 in opps:
            rows.append(r_base); cols.append(np.full(c_cnt, c0)); data.append(-p_bc[:, c0, c1])
        rows.append(r_base); cols.append(w1b_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

    a_ub1 = sparse.csc_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(row_idx, n_vars1),
    )
    b_ub1 = np.zeros(row_idx, dtype=np.float64)

    a_eq1 = np.zeros((3, n_vars1), dtype=np.float64)
    for k in range(3):
        a_eq1[k, k] = 1.0
        a_eq1[k, 3 + k] = 1.0
        a_eq1[k, 6 + k] = 1.0
    b_eq1 = np.ones(3, dtype=np.float64)
    bounds1 = [(0.0, 1.0)] * n_p0 + [(None, None)] * (n_w1c + n_w1b)

    res1 = linprog(
        c_obj1,
        A_ub=a_ub1,
        b_ub=b_ub1,
        A_eq=sparse.csc_matrix(a_eq1),
        b_eq=b_eq1,
        bounds=bounds1,
        method="highs",
    )
    if not res1.success:
        raise RuntimeError(f"LP1 failed: {res1.message}")
    br1_star = float(res1.fun)
    x_b = np.clip(res1.x[0:3], 0.0, 1.0)
    x_cbc = np.clip(res1.x[3:6], 0.0, 1.0)
    x_cbf = np.clip(res1.x[6:9], 0.0, 1.0)

    # --- LP 2: P1 constant strategy ---
    # Var layout: [y_CC(0..2), y_CB(0..2), y_BF(0..2), y_BC(0..2), w0(c, c0)]
    n_p1 = 12
    n_w0 = c_cnt * 3
    n_vars2 = n_p1 + n_w0

    c_obj2 = np.zeros(n_vars2, dtype=np.float64)
    c_obj2[n_p1:] = inv_norm

    rows, cols, data = [], [], []
    row_idx = 0
    for c0 in range(3):
        opps = [c1 for c1 in range(3) if c1 != c0]
        w0_col = n_p1 + cc_idx * 3 + c0

        # EV_B - w0 <= 0
        r_base = row_idx + cc_idx
        for c1 in opps:
            rows.append(r_base); cols.append(np.full(c_cnt, 6 + c1)); data.append(p_bf[:, c0, c1])
            rows.append(r_base); cols.append(np.full(c_cnt, 9 + c1)); data.append(p_bc[:, c0, c1])
        rows.append(r_base); cols.append(w0_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

        # EV_CBC - w0 <= 0
        r_base = row_idx + cc_idx
        for c1 in opps:
            rows.append(r_base); cols.append(np.full(c_cnt, 0 + c1)); data.append(p_cc[:, c0, c1])
            rows.append(r_base); cols.append(np.full(c_cnt, 3 + c1)); data.append(p_cbc[:, c0, c1])
        rows.append(r_base); cols.append(w0_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

        # EV_CBF - w0 <= 0
        r_base = row_idx + cc_idx
        for c1 in opps:
            rows.append(r_base); cols.append(np.full(c_cnt, 0 + c1)); data.append(p_cc[:, c0, c1])
            rows.append(r_base); cols.append(np.full(c_cnt, 3 + c1)); data.append(p_cbf[:, c0, c1])
        rows.append(r_base); cols.append(w0_col); data.append(np.full(c_cnt, -1.0))
        row_idx += c_cnt

    a_ub2 = sparse.csc_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(row_idx, n_vars2),
    )
    b_ub2 = np.zeros(row_idx, dtype=np.float64)

    a_eq2 = np.zeros((6, n_vars2), dtype=np.float64)
    for k in range(3):
        a_eq2[k, k] = 1.0
        a_eq2[k, 3 + k] = 1.0
        a_eq2[3 + k, 6 + k] = 1.0
        a_eq2[3 + k, 9 + k] = 1.0
    b_eq2 = np.ones(6, dtype=np.float64)
    bounds2 = [(0.0, 1.0)] * n_p1 + [(None, None)] * n_w0

    res2 = linprog(
        c_obj2,
        A_ub=a_ub2,
        b_ub=b_ub2,
        A_eq=sparse.csc_matrix(a_eq2),
        b_eq=b_eq2,
        bounds=bounds2,
        method="highs",
    )
    if not res2.success:
        raise RuntimeError(f"LP2 failed: {res2.message}")
    br0_star = float(res2.fun)
    y_cc = np.clip(res2.x[0:3], 0.0, 1.0)
    y_cb = np.clip(res2.x[3:6], 0.0, 1.0)
    y_bf = np.clip(res2.x[6:9], 0.0, 1.0)
    y_bc = np.clip(res2.x[9:12], 0.0, 1.0)

    # Convert to full (NI, 2) policy for exact cross-check
    pol = np.zeros((c_cnt, H_SLOTS, N_CARDS, ACTIONS), dtype=np.float64)
    for k in range(3):
        p0_chk = float(x_cbc[k] + x_cbf[k])
        p0_b = float(x_b[k])
        tot0 = p0_chk + p0_b
        pol[:, 0, k, 0] = p0_chk / tot0 if tot0 > 0 else 0.5
        pol[:, 0, k, 1] = p0_b / tot0 if tot0 > 0 else 0.5
        pol[:, 3, k, 0] = float(x_cbf[k] / p0_chk) if p0_chk > 1e-12 else 0.5
        pol[:, 3, k, 1] = float(x_cbc[k] / p0_chk) if p0_chk > 1e-12 else 0.5
        tot1c = float(y_cc[k] + y_cb[k])
        pol[:, 1, k, 0] = float(y_cc[k]) / tot1c if tot1c > 0 else 0.5
        pol[:, 1, k, 1] = float(y_cb[k]) / tot1c if tot1c > 0 else 0.5
        tot1b = float(y_bf[k] + y_bc[k])
        pol[:, 2, k, 0] = float(y_bf[k]) / tot1b if tot1b > 0 else 0.5
        pol[:, 2, k, 1] = float(y_bc[k]) / tot1b if tot1b > 0 else 0.5

    pol_flat = pol.reshape(c_cnt * INFOSETS_PER_CTX, ACTIONS)
    nc_check = nash_conv_np(payoffs, pol_flat)
    nc_lp = 0.5 * (br1_star + br0_star)

    return dict(
        nc_const_best=nc_lp,
        br1_const_best=br1_star,
        br0_const_best=br0_star,
        nc_check=nc_check,
        policy=pol_flat,
        n_vars_lp1=n_vars1,
        n_vars_lp2=n_vars2,
    )


def compute_sparsity_diagnostics(payoffs: dict, meta_info: dict, policy, seen_counts) -> dict:
    """Compute context-level nash_conv_c(pi_c) stratified by min_CB_visits(c),
    and Round-2 CB strictly-dominant action error stratified by per-infoset v(I).
    """
    import numpy as np

    c_cnt = int(payoffs["c_contexts"])
    pol = np.asarray(policy, dtype=np.float64).reshape(c_cnt, H_SLOTS, N_CARDS, ACTIONS)
    vis = np.asarray(seen_counts, dtype=np.int64).reshape(c_cnt, H_SLOTS, N_CARDS)
    nc_c = per_context_nash_conv(payoffs, policy)

    # Round-2 CB visits: shape (C, 3)
    cb_vis = vis[:, 3, :]
    cb_vis_flat = cb_vis.reshape(-1)
    min_cb_vis = cb_vis.min(axis=1)  # (C,)

    cb_v_le1_frac = float(np.mean(cb_vis_flat <= 1))
    cb_v_0_frac = float(np.mean(cb_vis_flat == 0))
    cb_v_1_frac = float(np.mean(cb_vis_flat == 1))
    cb_v_mean = float(np.mean(cb_vis_flat))

    # Context-level nash_conv_c stratified by min_CB_visits(c)
    ctx_strata = {}
    for bname, fn in VISIT_BINS:
        m = fn(min_cb_vis)
        ctx_strata[bname] = dict(
            count=int(m.sum()),
            frac=float(m.mean()),
            nc_mean=float(nc_c[m].mean()) if m.any() else None,
        )

    # Per-infoset CB error for max-strength card (Call always strictly dominant)
    # and min-strength card (Fold reported overall and restricted to strictly-dominant contexts)
    k_max = np.asarray(meta_info["k_max"], dtype=np.int64)
    k_min = np.asarray(meta_info["k_min"], dtype=np.int64)
    strict_dom_min = np.asarray(meta_info["strict_dom_min"], dtype=bool)
    cc_idx = np.arange(c_cnt, dtype=np.int64)

    err_max_call = 1.0 - pol[cc_idx, 3, k_max, 1]
    vis_max = vis[cc_idx, 3, k_max]

    err_min_fold = 1.0 - pol[cc_idx, 3, k_min, 0]
    vis_min = vis[cc_idx, 3, k_min]

    max_call_strata = {}
    min_fold_all_strata = {}
    min_fold_sdom_strata = {}
    for bname, fn in VISIT_BINS:
        m_max = fn(vis_max)
        max_call_strata[bname] = dict(
            count=int(m_max.sum()),
            err_mean=float(err_max_call[m_max].mean()) if m_max.any() else None,
        )
        m_min = fn(vis_min)
        min_fold_all_strata[bname] = dict(
            count=int(m_min.sum()),
            err_mean=float(err_min_fold[m_min].mean()) if m_min.any() else None,
        )
        m_min_sd = m_min & strict_dom_min
        min_fold_sdom_strata[bname] = dict(
            count=int(m_min_sd.sum()),
            err_mean=float(err_min_fold[m_min_sd].mean()) if m_min_sd.any() else None,
        )

    return dict(
        nc_mean=float(nc_c.mean()),
        cb_v_mean=cb_v_mean,
        cb_v_0_frac=cb_v_0_frac,
        cb_v_1_frac=cb_v_1_frac,
        cb_v_le1_frac=cb_v_le1_frac,
        ctx_nc_by_min_cb_visits=ctx_strata,
        cb_max_call_err_overall=float(err_max_call.mean()),
        cb_min_fold_err_overall=float(err_min_fold.mean()),
        cb_min_fold_err_sdom_overall=(
            float(err_min_fold[strict_dom_min].mean()) if strict_dom_min.any() else None
        ),
        cb_max_call_err_by_visits=max_call_strata,
        cb_min_fold_err_all_by_visits=min_fold_all_strata,
        cb_min_fold_err_sdom_by_visits=min_fold_sdom_strata,
        strict_dom_min_count=int(strict_dom_min.sum()),
    )


def infer_card_order_from_game(game_dict: dict) -> dict:
    """Recover k_max, k_min, strict_dom_min directly from serialized payoff arrays."""
    import numpy as np

    pays = extract_payoffs_from_game(game_dict)
    c_cnt = pays["c_contexts"]
    p_cbc = pays["pay_CBC"]
    p_cbf = pays["pay_CBF"]
    k_max = np.zeros(c_cnt, dtype=np.int64)
    k_min = np.zeros(c_cnt, dtype=np.int64)
    strict_dom_min = np.zeros(c_cnt, dtype=bool)
    for c in range(c_cnt):
        for k in range(3):
            opps = [j for j in range(3) if j != k]
            if np.all(p_cbc[c, k, opps] > 0.0):
                k_max[c] = k
            if np.all(p_cbc[c, k, opps] < 0.0):
                k_min[c] = k
                strict_dom_min[c] = bool(np.all(p_cbc[c, k, opps] < p_cbf[c, k, opps]))
    return dict(k_max=k_max, k_min=k_min, strict_dom_min=strict_dom_min)


# ----------------------------------------------------------------------------
# Verdicts, G_valid, and exact disjoint R0-R4b rule table (18 cases)
# ----------------------------------------------------------------------------

def classify_verdict(ci_lo: float, ci_hi: float, wins: int) -> str:
    if ci_hi < BAND_LO and wins >= WINS_HELPS_MIN:
        return "HELPS"
    if ci_lo > BAND_HI and wins <= WINS_HURTS_MAX:
        return "HURTS"
    return "UNDECIDED"


def map_combined_outcome(g_valid: bool, p0: str, p1: str) -> dict[str, str]:
    """Exhaustive, pairwise-disjoint rule table on (G_valid, P0, P1) (2 x 3 x 3 = 18 cases)."""
    valid = {"HELPS", "HURTS", "UNDECIDED"}
    if p0 not in valid or p1 not in valid:
        raise ValueError(f"Invalid verdict pair: p0={p0!r}, p1={p1!r}")
    if not g_valid:
        return dict(row="R0", label="GATE FAILED")
    if p1 == "HURTS":
        return dict(row="R3", label="REF_EMA99 HURTS IN SINGLE-VISIT MULTI-STEP")
    if p0 == "HELPS" and p1 == "HELPS":
        return dict(row="R1", label="NET + REF_EMA99 BOTH WIN IN SINGLE-VISIT MULTI-STEP")
    if p0 == "HELPS" and p1 == "UNDECIDED":
        return dict(row="R2", label="NET WINS; REF_EMA99 SAFE/UNDECIDED")
    if p0 != "HELPS" and p1 == "HELPS":
        return dict(row="R4a", label="REF_EMA99 RESCUES NET OVER TABLE")
    return dict(row="R4b", label="NET DID NOT BEAT TABLE")


def paired_log_ratio_stats(vals_num, vals_den, floor: float = FLOOR_PRIMARY) -> dict:
    """Paired df=n-1 95% t-CI on log(num / den), where wins = sum(num < den)."""
    import numpy as np
    from scipy import stats

    a = np.asarray(vals_num, dtype=np.float64)
    b = np.asarray(vals_den, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    n = len(a)
    a_c = np.maximum(a, floor)
    b_c = np.maximum(b, floor)
    ratios = a_c / b_c
    logs = np.log(ratios)
    mean_log = float(logs.mean())
    std_log = float(logs.std(ddof=1))
    se_log = std_log / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    geo_mean = math.exp(mean_log)
    ci_lo = math.exp(mean_log - t_crit * se_log)
    ci_hi = math.exp(mean_log + t_crit * se_log)
    if se_log == 0.0:
        p_val = 1.0 if mean_log == 0.0 else 0.0
    else:
        p_val = float(2.0 * stats.t.sf(abs(mean_log / se_log), df=n - 1))
    wins = int(np.sum(a < b))
    verdict = classify_verdict(ci_lo, ci_hi, wins)
    return dict(
        n=n,
        geo_mean_ratio=geo_mean,
        arith_mean_ratio=float(ratios.mean()),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        mean_log=mean_log,
        se_log=se_log,
        p_two_sided=p_val,
        wins=wins,
        verdict=verdict,
        per_game_ratios=[float(x) for x in ratios],
    )


def geo_mean(vals, floor: float = FLOOR_PRIMARY) -> float:
    return float(math.exp(sum(math.log(max(float(v), floor)) for v in vals) / len(vals)))


# ----------------------------------------------------------------------------
# Subcommand: select (cfr-lab venv)
# ----------------------------------------------------------------------------

def cmd_select(args) -> None:
    import numpy as np

    if args.mode == "trial":
        seed_start, seed_max, need = TRIAL_SEED_START, TRIAL_SEED_MAX, TRIAL_COUNT
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_TRIAL_DIR
        manifest_path = Path(args.manifest) if args.manifest else DEFAULT_TRIAL_MANIFEST
    else:
        seed_start, seed_max, need = MAIN_SEED_START, MAIN_SEED_MAX, MAIN_COUNT
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_MAIN_DIR
        manifest_path = Path(args.manifest) if args.manifest else DEFAULT_MAIN_MANIFEST

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = []
    scanned = 0
    rejects: dict[str, int] = {}
    t0 = time.time()
    for s in range(seed_start, seed_max + 1):
        scanned += 1
        gdict, meta = build_kuhn_game(s, c_contexts=C_CONTEXTS)
        pays = extract_payoffs_from_game(gdict)
        unif = np.full((NI, ACTIONS), 0.5, dtype=np.float64)
        nc_unif = nash_conv_np(pays, unif)
        if nc_unif < NC_UNIFORM_MIN:
            rejects["nc_unif"] = rejects.get("nc_unif", 0) + 1
            continue
        reach_sum = uniform_reach_sum(pays, gdict)
        assert abs(reach_sum - 1.0) < REACH_TOL, f"Bad reach_sum={reach_sum}"

        cb_res = solve_nc_const_best(pays)
        nc_const_best = cb_res["nc_const_best"]
        assert abs(nc_const_best - cb_res["nc_check"]) < 1e-9, (
            f"LP cross-check mismatch: {nc_const_best} vs {cb_res['nc_check']}"
        )
        if nc_const_best < NC_CONST_BEST_MIN:
            rejects["nc_const_best"] = rejects.get("nc_const_best", 0) + 1
            continue

        accepted.append((gdict, meta, nc_unif, reach_sum, cb_res))
        if len(accepted) >= need:
            break

    if len(accepted) < need:
        raise RuntimeError(
            f"Found only {len(accepted)}/{need} accepted seeds in [{seed_start}, {seed_max}] "
            f"(rejects={rejects})"
        )

    rows = []
    for base_idx, (gdict, meta, nc_unif, reach_sum, cb_res) in enumerate(accepted):
        game_name = f"t68_g{base_idx}_s{meta['seed']}"
        json_path = out_dir / f"{game_name}.json"
        json_path.write_text(json.dumps(gdict), encoding="utf-8")
        rows.append(
            dict(
                base_idx=base_idx,
                base_seed=meta["seed"],
                game_name=game_name,
                json_path=str(json_path),
                c_contexts=meta["c_contexts"],
                ni=meta["ni"],
                l_leaves=meta["l_leaves"],
                max_abs_payoff=f"{meta['max_abs_payoff']:.12f}",
                value_min=f"{meta['value_min']:.12f}",
                value_max=f"{meta['value_max']:.12f}",
                payoff_range=f"{meta['payoff_range']:.12f}",
                reach_uniform_sum=f"{reach_sum:.12f}",
                nc_unif=f"{nc_unif:.12f}",
                nc_const_best=f"{cb_res['nc_const_best']:.12f}",
                br1_const_best=f"{cb_res['br1_const_best']:.12f}",
                br0_const_best=f"{cb_res['br0_const_best']:.12f}",
                unique_inputs=meta["unique_inputs"],
                strict_dom_min_frac=f"{meta['strict_dom_min_frac']:.6f}",
            )
        )

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)

    print(
        f"[select:{args.mode}] scanned={scanned}, accepted={len(accepted)}, "
        f"rejects={rejects}, wall_s={time.time() - t0:.2f}"
    )
    for r in rows:
        print(
            f"  {r['game_name']} range={r['payoff_range']} "
            f"[{r['value_min']}, {r['value_max']}] reach={r['reach_uniform_sum']} "
            f"nc_unif={r['nc_unif']} nc_const={r['nc_const_best']} "
            f"sdom_min={r['strict_dom_min_frac']}"
        )
    print(f"[select:{args.mode}] wrote {manifest_path}")


# ----------------------------------------------------------------------------
# Training worker via unmodified t94_trainer.learn (t29-torch venv)
# ----------------------------------------------------------------------------

def _run_one_task(task: dict) -> dict:
    """Worker: run one (game, arm) config via unmodified t94_trainer.learn with touch=1."""
    import torch
    import t29_learn as L
    import t94_trainer as T

    out_path = Path(task["out_path"])
    if out_path.exists() and not task["force"]:
        return dict(status="skipped", out_path=str(out_path), wall_s=0.0, core_s=0.0)

    t_wall0 = time.time()
    t_cpu0 = time.process_time()
    arm = task["arm_cfg"]
    if arm["ref"] == "ema":
        assert arm["every"] == 1, f"EMA arm {arm['name']} must have every=1"
    seeds = list(task["seeds"])
    passes = int(task["passes"])

    parts = [
        f"kind:{arm['kind']}",
        f"width:{arm['width']}",
        f"noise:{LOCKED_NOISE}",
        f"games:{LOCKED_GAMES}",
        f"rate:{arm['rate']}",
        f"end:{LOCKED_END}",
        f"norm:{LOCKED_NORM}",
        f"ref:{arm['ref']}",
        f"every:{arm['every']}",
        f"alpha:{LOCKED_ALPHA}",
        f"share:{arm['share']}",
        f"clip:{LOCKED_CLIP}",
        f"avg:{LOCKED_AVG}",
        f"avg_from:{LOCKED_AVG_FROM}",
        f"touch:{LOCKED_TOUCH}",
        f"rounds:{LOCKED_ROUNDS}",
    ]
    if arm["decay"] is not None:
        parts.append(f"decay:{arm['decay']}")
    _, o = T.options(f"{arm['name']}=" + ",".join(parts))
    if o["ref"] == "ema":
        assert o["every"] == 1, f"Parsed options for {arm['name']} must have every==1, got {o['every']}"

    game = L.Game(task["json_path"])
    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    if passes not in marks:
        marks.append(passes)
    keep_at = tuple(t for t in SAVE_CKPTS if t <= passes)
    if passes not in keep_at:
        keep_at = tuple(sorted(set(keep_at) | {passes}))

    # Dummy exact_policies & mixed — NO T.run()! (Critic M3)
    dummy_pol = torch.full((game.NI, game.A), 1.0 / game.A, dtype=torch.float64)
    exact = {t: dummy_pol for t in marks}
    mixed = torch.zeros(game.NI, dtype=torch.bool)

    keep = {}
    kept_avg = {}
    kept_seen = {}
    rows, _ = T.learn(
        game,
        seeds,
        passes,
        o,
        exact,
        mixed,
        keep=keep,
        kept_avg=kept_avg,
        kept_seen=kept_seen,
        keep_at=keep_at,
    )

    curve_by_seed: dict[str, list[dict]] = {str(s): [] for s in seeds}
    for r in rows:
        s, t_pass, level = int(r[0]), int(r[1]), float(r[2])
        ema_level = float(r[11]) if len(r) > 11 and r[11] is not None else None
        curve_by_seed[str(s)].append(dict(t=t_pass, raw_nc=level, ema_nc=ema_level))

    wall_s = time.time() - t_wall0
    core_s = time.process_time() - t_cpu0

    payload = dict(
        base_idx=task["base_idx"],
        base_seed=task["base_seed"],
        arm=arm["name"],
        arm_cfg=arm,
        game_name=task["game_name"],
        json_path=task["json_path"],
        seeds=seeds,
        passes=passes,
        keep_at=list(keep_at),
        curve_by_seed=curve_by_seed,
        policies_last={str(t): keep[t].tolist() for t in keep_at if t in keep},
        policies_avg={str(t): kept_avg[t].tolist() for t in keep_at if t in kept_avg},
        seen_counts={str(t): kept_seen[t].tolist() for t in keep_at if t in kept_seen},
        wall_s=wall_s,
        core_s=core_s,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(out_path)
    return dict(status="done", out_path=str(out_path), wall_s=wall_s, core_s=core_s)


def _quick_metrics(payload: dict) -> dict:
    seeds = [str(s) for s in payload["seeds"]]
    p_final = int(payload["passes"])
    ema_final, raw_final, best_ema, best_t = [], [], [], []
    for s in seeds:
        c = payload["curve_by_seed"][s]
        fp = [pt for pt in c if pt["t"] == p_final]
        if fp:
            ema_final.append(fp[0]["ema_nc"])
            raw_final.append(fp[0]["raw_nc"])
        grid = [pt for pt in c if pt["t"] >= LOCKED_AVG_FROM and pt["ema_nc"] is not None]
        if grid:
            bp = min(grid, key=lambda pt: pt["ema_nc"])
            best_ema.append(bp["ema_nc"])
            best_t.append(bp["t"])

    # Quick CB v(I) <= 1 fraction (pure Python so t29-torch needs no numpy)
    cb_le1 = []
    if str(p_final) in payload.get("seen_counts", {}):
        seen_all = payload["seen_counts"][str(p_final)]
        for row in seen_all:
            n_cb = 0
            n_le1 = 0
            for c in range(C_CONTEXTS):
                base = c * INFOSETS_PER_CTX + 3 * N_CARDS
                for k in range(N_CARDS):
                    n_cb += 1
                    if row[base + k] <= 1:
                        n_le1 += 1
            cb_le1.append(n_le1 / float(n_cb))

    return dict(
        ema_t400_gm=geo_mean(ema_final) if ema_final else None,
        raw_t400_gm=geo_mean(raw_final) if raw_final else None,
        best_ema_nc_gm=geo_mean(best_ema) if best_ema else None,
        best_t_list=best_t,
        ema_t400_by_seed=ema_final,
        best_ema_nc_by_seed=best_ema,
        cb_v_le1_mean=float(sum(cb_le1) / len(cb_le1)) if cb_le1 else None,
        wall_s=payload["wall_s"],
        core_s=payload["core_s"],
    )


def cmd_calibrate(args) -> None:
    manifest_rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    assert len(manifest_rows) == 1, f"Calibration expects 1 trial game, got {len(manifest_rows)}"
    row = manifest_rows[0]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_json = Path(args.out_json)
    cal_json.parent.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    passes = int(args.passes)
    workers = int(args.workers)

    tasks = []
    for lr in TABLE_LR_GRID:
        lr_tag = f"{lr:g}".replace(".", "p")
        arm_cfg = dict(
            name=f"table_cal_lr_{lr_tag}",
            kind="table",
            width=LOCKED_WIDTH,
            ref="own",
            decay=None,
            every=100,
            share=0.05,
            rate=float(lr),
        )
        tasks.append(dict(
            base_idx=int(row["base_idx"]),
            base_seed=int(row["base_seed"]),
            game_name=row["game_name"],
            json_path=row["json_path"],
            arm_cfg=arm_cfg,
            seeds=seeds,
            passes=passes,
            out_path=str(out_dir / f"{row['game_name']}__{arm_cfg['name']}.json"),
            force=bool(args.force),
        ))

    t0 = time.time()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_run_one_task, tasks):
            results.append(res)
            print(f"[calibrate] {res['status']} {Path(res['out_path']).name} wall_s={res['wall_s']:.2f} core_s={res['core_s']:.2f}", flush=True)

    table_summary = []
    for task in tasks:
        payload = json.loads(Path(task["out_path"]).read_text(encoding="utf-8"))
        qm = _quick_metrics(payload)
        table_summary.append(dict(lr=task["arm_cfg"]["rate"], arm=task["arm_cfg"]["name"], **qm))
        print(
            f"  lr={task['arm_cfg']['rate']:g}: ema_t400_gm={qm['ema_t400_gm']:.6f} "
            f"best_ema_gm={qm['best_ema_nc_gm']:.6f} cb_v<=1={qm['cb_v_le1_mean']:.4f} "
            f"core_s={qm['core_s']:.2f}"
        )

    best = min(table_summary, key=lambda x: x["ema_t400_gm"])
    out = dict(
        trial_game=row["game_name"],
        trial_seed=int(row["base_seed"]),
        passes=passes,
        seeds=seeds,
        grid=list(TABLE_LR_GRID),
        results=table_summary,
        best_lr=best["lr"],
        best_ema_t400_gm=best["ema_t400_gm"],
        best_best_ema_gm=best["best_ema_nc_gm"],
        wall_s_total=time.time() - t0,
    )
    cal_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[calibrate] BEST table LR = {best['lr']:g} (ema_t400_gm={best['ema_t400_gm']:.6f}) -> {cal_json}")


def cmd_train(args) -> None:
    manifest_rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    passes = int(args.passes)
    workers = int(args.workers)

    if args.table_rate is not None:
        table_rate = float(args.table_rate)
    elif args.cal_json:
        table_rate = float(json.loads(Path(args.cal_json).read_text(encoding="utf-8"))["best_lr"])
    else:
        raise ValueError("Provide either --table-rate or --cal-json")

    arms = build_arms(table_rate)
    if args.arms:
        want = set(args.arms.split(","))
        arms = tuple(a for a in arms if a["name"] in want)

    tasks = []
    for row in manifest_rows:
        for arm_cfg in arms:
            tasks.append(dict(
                base_idx=int(row["base_idx"]),
                base_seed=int(row["base_seed"]),
                game_name=row["game_name"],
                json_path=row["json_path"],
                arm_cfg=arm_cfg,
                seeds=seeds,
                passes=passes,
                out_path=str(out_dir / f"{row['game_name']}__{arm_cfg['name']}.json"),
                force=bool(args.force),
            ))

    t0 = time.time()
    core_total = 0.0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_run_one_task, tasks):
            core_total += res["core_s"]
            print(f"[train] {res['status']} {Path(res['out_path']).name} wall_s={res['wall_s']:.2f} core_s={res['core_s']:.2f}", flush=True)

    print(
        f"[train] DONE {len(tasks)} tasks wall_s={time.time() - t0:.2f} "
        f"core_s={core_total:.2f} ({core_total / 3600.0:.4f} core-hr)"
    )


# ----------------------------------------------------------------------------
# Subcommand: read (cfr-lab venv)
# ----------------------------------------------------------------------------

def _read_one_endpoint(
    manifest_rows: list[dict],
    per_game_arm: dict,
    endpoint_key: str,
    nc_unifs: list[float],
    nc_consts: list[float],
    cb_v_le1_by_arm: dict[str, list[float]],
) -> dict:
    n = len(manifest_rows)
    arm_names = ["table_every100", "net_every100_s05", "net_ema99_s05", "net_ema99_s01"]
    vals = {a: [per_game_arm[g][a][endpoint_key] for g in range(n)] for a in arm_names}

    learn_hits = 0
    per_game_learn = []
    for g in range(n):
        best_net = min(vals["net_ema99_s05"][g], vals["net_every100_s05"][g])
        baseline = min(nc_unifs[g], nc_consts[g])
        ratio = best_net / baseline
        ok = bool(best_net < LEARN_FRAC_MAX * baseline)
        if ok:
            learn_hits += 1
        per_game_learn.append(dict(
            base_idx=g,
            game_name=manifest_rows[g]["game_name"],
            best_net=best_net,
            baseline=baseline,
            ratio=ratio,
            ok=ok,
        ))

    cb_e100_mean = float(sum(cb_v_le1_by_arm["net_every100_s05"]) / len(cb_v_le1_by_arm["net_every100_s05"]))
    cb_ema_mean = float(sum(cb_v_le1_by_arm["net_ema99_s05"]) / len(cb_v_le1_by_arm["net_ema99_s05"]))
    g_learn_ok = learn_hits >= LEARN_GAMES_MIN
    g_sparse_ok = (cb_e100_mean >= SPARSE_CB_MIN) and (cb_ema_mean >= SPARSE_CB_MIN)
    g_valid = bool(g_learn_ok and g_sparse_ok)

    p0 = paired_log_ratio_stats(vals["net_every100_s05"], vals["table_every100"], floor=FLOOR_PRIMARY)
    p1 = paired_log_ratio_stats(vals["net_ema99_s05"], vals["net_every100_s05"], floor=FLOOR_PRIMARY)
    p2 = paired_log_ratio_stats(vals["net_ema99_s01"], vals["net_ema99_s05"], floor=FLOOR_PRIMARY)
    p0_sens = paired_log_ratio_stats(vals["net_every100_s05"], vals["table_every100"], floor=FLOOR_SENS)
    p1_sens = paired_log_ratio_stats(vals["net_ema99_s05"], vals["net_every100_s05"], floor=FLOOR_SENS)
    p2_sens = paired_log_ratio_stats(vals["net_ema99_s01"], vals["net_ema99_s05"], floor=FLOOR_SENS)

    rule = map_combined_outcome(g_valid, p0["verdict"], p1["verdict"])

    return dict(
        endpoint=endpoint_key,
        arm_geo_means={a: geo_mean(vals[a]) for a in arm_names},
        arm_per_game={a: vals[a] for a in arm_names},
        g_valid=g_valid,
        g_learn_ok=g_learn_ok,
        g_learn_hits=learn_hits,
        g_sparse_ok=g_sparse_ok,
        cb_v_le1_mean_net_every100_s05=cb_e100_mean,
        cb_v_le1_mean_net_ema99_s05=cb_ema_mean,
        per_game_learn=per_game_learn,
        P0=p0,
        P1=p1,
        P2=p2,
        sensitivity_floor_1e12=dict(P0=p0_sens, P1=p1_sens, P2=p2_sens),
        rule=rule,
    )


def _aggregate_sparsity_across_runs(diag_list: list[dict]) -> dict:
    import numpy as np

    ctx_agg = {}
    for bname, _ in VISIT_BINS:
        tot_cnt = sum(d["ctx_nc_by_min_cb_visits"][bname]["count"] for d in diag_list)
        weighted = [
            d["ctx_nc_by_min_cb_visits"][bname]["nc_mean"] * d["ctx_nc_by_min_cb_visits"][bname]["count"]
            for d in diag_list
            if d["ctx_nc_by_min_cb_visits"][bname]["count"] > 0
        ]
        ctx_agg[bname] = dict(
            total_count=tot_cnt,
            mean_count_per_run=tot_cnt / len(diag_list),
            nc_mean=(sum(weighted) / tot_cnt) if tot_cnt > 0 else None,
        )

    def _agg_err(key: str) -> dict:
        out = {}
        for bname, _ in VISIT_BINS:
            tot_cnt = sum(d[key][bname]["count"] for d in diag_list)
            weighted = [
                d[key][bname]["err_mean"] * d[key][bname]["count"]
                for d in diag_list
                if d[key][bname]["count"] > 0
            ]
            out[bname] = dict(
                total_count=tot_cnt,
                mean_count_per_run=tot_cnt / len(diag_list),
                err_mean=(sum(weighted) / tot_cnt) if tot_cnt > 0 else None,
            )
        return out

    sdom_vals = [d["cb_min_fold_err_sdom_overall"] for d in diag_list if d["cb_min_fold_err_sdom_overall"] is not None]
    return dict(
        n_runs=len(diag_list),
        nc_mean=float(np.mean([d["nc_mean"] for d in diag_list])),
        cb_v_mean=float(np.mean([d["cb_v_mean"] for d in diag_list])),
        cb_v_0_frac=float(np.mean([d["cb_v_0_frac"] for d in diag_list])),
        cb_v_1_frac=float(np.mean([d["cb_v_1_frac"] for d in diag_list])),
        cb_v_le1_frac=float(np.mean([d["cb_v_le1_frac"] for d in diag_list])),
        ctx_nc_by_min_cb_visits=ctx_agg,
        cb_max_call_err_overall=float(np.mean([d["cb_max_call_err_overall"] for d in diag_list])),
        cb_min_fold_err_overall=float(np.mean([d["cb_min_fold_err_overall"] for d in diag_list])),
        cb_min_fold_err_sdom_overall=float(np.mean(sdom_vals)) if sdom_vals else None,
        cb_max_call_err_by_visits=_agg_err("cb_max_call_err_by_visits"),
        cb_min_fold_err_all_by_visits=_agg_err("cb_min_fold_err_all_by_visits"),
        cb_min_fold_err_sdom_by_visits=_agg_err("cb_min_fold_err_sdom_by_visits"),
    )


def cmd_read(args) -> None:
    import numpy as np

    manifest_rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    runs_dir = Path(args.runs_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cal_data = json.loads(Path(args.cal_json).read_text(encoding="utf-8")) if args.cal_json else None
    arm_names = ["table_every100", "net_every100_s05", "net_ema99_s05", "net_ema99_s01"]

    per_game_arm: dict[int, dict[str, dict]] = {}
    diag_by_arm: dict[str, list[dict]] = {a: [] for a in arm_names}
    cb_v_le1_by_arm: dict[str, list[float]] = {a: [] for a in arm_names}
    nc_unifs, nc_consts = [], []
    max_parity_err = 0.0
    max_ctx_identity_err = 0.0
    total_core_s = 0.0
    total_wall_s = 0.0

    for g_idx, row in enumerate(manifest_rows):
        g_dict = json.loads(Path(row["json_path"]).read_text(encoding="utf-8"))
        pays = extract_payoffs_from_game(g_dict)
        card_info = infer_card_order_from_game(g_dict)
        nc_unifs.append(float(row["nc_unif"]))
        nc_consts.append(float(row["nc_const_best"]))
        per_game_arm[g_idx] = {}

        for arm_name in arm_names:
            p_path = runs_dir / f"{row['game_name']}__{arm_name}.json"
            payload = json.loads(p_path.read_text(encoding="utf-8"))
            total_core_s += float(payload["core_s"])
            total_wall_s += float(payload["wall_s"])
            p_final = int(payload["passes"])
            seeds = [str(s) for s in payload["seeds"]]

            # Independent float64 check of kept_avg[t=400] and parity against trainer curve
            pol_avg_400 = np.asarray(payload["policies_avg"][str(p_final)], dtype=np.float64)
            seen_400 = np.asarray(payload["seen_counts"][str(p_final)], dtype=np.int64)
            assert pol_avg_400.shape == (len(seeds), NI, ACTIONS)
            assert seen_400.shape == (len(seeds), NI, )

            ema_t400_seeds = []
            raw_t400_seeds = []
            best_ema_seeds = []
            best_t_seeds = []
            for r_idx, s in enumerate(seeds):
                curve = payload["curve_by_seed"][s]
                fp = [pt for pt in curve if pt["t"] == p_final][0]
                nc_indep = nash_conv_np(pays, pol_avg_400[r_idx])
                parity_err = abs(nc_indep - float(fp["ema_nc"]))
                max_parity_err = max(max_parity_err, parity_err)

                diag = compute_sparsity_diagnostics(pays, card_info, pol_avg_400[r_idx], seen_400[r_idx])
                ctx_err = abs(diag["nc_mean"] - nc_indep)
                max_ctx_identity_err = max(max_ctx_identity_err, ctx_err)
                diag_by_arm[arm_name].append(diag)
                cb_v_le1_by_arm[arm_name].append(diag["cb_v_le1_frac"])

                ema_t400_seeds.append(nc_indep)
                raw_t400_seeds.append(float(fp["raw_nc"]))
                grid = [pt for pt in curve if pt["t"] >= LOCKED_AVG_FROM and pt["ema_nc"] is not None]
                bp = min(grid, key=lambda pt: pt["ema_nc"])
                best_ema_seeds.append(float(bp["ema_nc"]))
                best_t_seeds.append(int(bp["t"]))

            per_game_arm[g_idx][arm_name] = dict(
                ema_t400=geo_mean(ema_t400_seeds),
                raw_t400=geo_mean(raw_t400_seeds),
                best_ema_nc=geo_mean(best_ema_seeds),
                ema_t400_by_seed=ema_t400_seeds,
                best_ema_nc_by_seed=best_ema_seeds,
                best_t_by_seed=best_t_seeds,
                cb_v_le1_mean=float(np.mean([diag_by_arm[arm_name][-len(seeds) + i]["cb_v_le1_frac"] for i in range(len(seeds))])),
            )

    assert max_parity_err < 1e-6, f"Parity check failed: max_parity_err={max_parity_err}"
    assert max_ctx_identity_err < 1e-10, f"Context identity failed: max_ctx_identity_err={max_ctx_identity_err}"

    ep_t400 = _read_one_endpoint(manifest_rows, per_game_arm, "ema_t400", nc_unifs, nc_consts, cb_v_le1_by_arm)
    ep_best = _read_one_endpoint(manifest_rows, per_game_arm, "best_ema_nc", nc_unifs, nc_consts, cb_v_le1_by_arm)

    summary = dict(
        topic="T68",
        batch="Theory Batch 28",
        n_games=len(manifest_rows),
        train_seeds=list(DEFAULT_TRAIN_SEEDS),
        game_spec=dict(
            C=C_CONTEXTS,
            NI=NI,
            A=ACTIONS,
            L=L_LEAVES,
            feat_dim=FEAT_DIM,
            passes=LOCKED_PASSES,
            games_per_pass=LOCKED_GAMES,
            noise=LOCKED_NOISE,
            touch=LOCKED_TOUCH,
            avg=LOCKED_AVG,
            avg_from=LOCKED_AVG_FROM,
            alpha=LOCKED_ALPHA,
            clip=LOCKED_CLIP,
            norm=LOCKED_NORM,
            end=LOCKED_END,
            rounds=LOCKED_ROUNDS,
        ),
        calibration=cal_data,
        baselines=dict(
            nc_unif_per_game=nc_unifs,
            nc_const_best_per_game=nc_consts,
            nc_unif_gm=geo_mean(nc_unifs),
            nc_const_best_gm=geo_mean(nc_consts),
        ),
        parity_checks=dict(
            max_trainer_vs_numpy_err=max_parity_err,
            max_ctx_identity_err=max_ctx_identity_err,
        ),
        endpoints=dict(
            ema_t400=ep_t400,
            best_ema_nc=ep_best,
        ),
        sparsity_diagnostics_by_arm={
            a: _aggregate_sparsity_across_runs(diag_by_arm[a]) for a in arm_names
        },
        compute=dict(
            total_core_s=total_core_s,
            total_core_hr=total_core_s / 3600.0,
            total_wall_s=total_wall_s,
        ),
        per_game_arm=per_game_arm,
    )

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[read] wrote {out_json}")
    print(f"[read] parity_err={max_parity_err:.3e}, ctx_identity_err={max_ctx_identity_err:.3e}")
    print(f"[read] compute: core_s={total_core_s:.2f} ({total_core_s / 3600.0:.4f} core-hr)")
    print(f"[read] baselines: nc_unif_gm={summary['baselines']['nc_unif_gm']:.6f}, nc_const_best_gm={summary['baselines']['nc_const_best_gm']:.6f}")
    for ep_name, ep in (("ema_t400", ep_t400), ("best_ema_nc", ep_best)):
        print(f"\n=== Endpoint: {ep_name} ===")
        print(f"  G_valid={ep['g_valid']} (learn={ep['g_learn_hits']}/8, cb_v<=1 e100={ep['cb_v_le1_mean_net_every100_s05']:.4f}, ema={ep['cb_v_le1_mean_net_ema99_s05']:.4f})")
        for a, gm in ep["arm_geo_means"].items():
            print(f"  {a:20s}: GM = {gm:.6f}")
        for pid in ("P0", "P1", "P2"):
            p = ep[pid]
            print(f"  {pid}: GM={p['geo_mean_ratio']:.4f} 95%CI=[{p['ci_lo']:.4f}, {p['ci_hi']:.4f}] wins={p['wins']}/8 verdict={p['verdict']}")
        print(f"  RULE: {ep['rule']['row']} -> {ep['rule']['label']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select")
    p_sel.add_argument("--mode", choices=("trial", "main"), required=True)
    p_sel.add_argument("--out-dir", default=None)
    p_sel.add_argument("--manifest", default=None)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    p_cal.add_argument("--out-dir", default=str(HOME / "trial" / "cal_runs"))
    p_cal.add_argument("--out-json", default=str(DEFAULT_CALIBRATION_JSON))
    p_cal.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_TRAIN_SEEDS))
    p_cal.add_argument("--passes", type=int, default=LOCKED_PASSES)
    p_cal.add_argument("--workers", type=int, default=4)
    p_cal.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--manifest", required=True)
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--cal-json", default=None)
    p_tr.add_argument("--table-rate", type=float, default=None)
    p_tr.add_argument("--arms", default=None)
    p_tr.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_TRAIN_SEEDS))
    p_tr.add_argument("--passes", type=int, default=LOCKED_PASSES)
    p_tr.add_argument("--workers", type=int, default=4)
    p_tr.add_argument("--force", action="store_true")

    p_rd = sub.add_parser("read")
    p_rd.add_argument("--manifest", default=str(DEFAULT_MAIN_MANIFEST))
    p_rd.add_argument("--runs-dir", default=str(HOME / "main" / "runs"))
    p_rd.add_argument("--cal-json", default=str(DEFAULT_CALIBRATION_JSON))
    p_rd.add_argument("--out-json", default=str(RESULTS_DIR / "th68-summary.json"))

    args = parser.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "calibrate":
        cmd_calibrate(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
