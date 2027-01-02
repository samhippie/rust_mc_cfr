"""Topic T71: What Triggers a Dropped-Move Hole at P_target = 0.01?
(Feature Proximity x Look-Alike Count M x Sampling Noise).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py) or th63_run.py.
Every config runs directly via unmodified t94_trainer.learn.

Subcommands:
  - select: generate & verify controlled equal-push rare-target Bayesian 3x3 bases (cfr-lab venv)
  - train:  run all 10 configs per base (8 neural + 2 table_ctrl) via t94_trainer.learn (t29-torch venv)
  - read:   independent float64 evaluation, df=7 paired 95% t-CIs, D1-D4 verdicts,
            disjoint 81/81 R1-R6 partition, table_ctrl invariance, hole diagnostics (cfr-lab venv)

CLI:
    python th71_run.py select --mode {trial,main}
    python th71_run.py train  --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th71_run.py read   --runs-dir DIR --main-manifest PATH --out-prefix PATH
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import itertools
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
HOME = Path("F:/claude-hdd-scratch/theory/T71")

# Game constants (T71 equal-push rare-target construction)
M_VALUES = (1, 16)
PROX_VALUES = ("far", "near")
PROX_PARAMS = {
    "far": (0.0, 1.0),
    "near": (math.sqrt(0.97), math.sqrt(0.03)),
}
EXPECTED_COS = {
    "far": 0.0,
    "near": 0.97,
}
P_TARGET = 0.01
P_OPP_TOTAL = 0.99
ACTIONS = 3
FEAT_DIM = 17
EXPECTED_RANGE = 2.0
DOM_MARGIN_MIN = 0.40
OPP_A0_MIN = 0.70
OPP_A2_MAX = 0.05
TARGET_A2_MIN = 0.999999
NC_UNIF_TOL = 1e-14

# Seed reservations (topics/theory/used-games.md & T71.md)
MAIN_SEED_START = 1255000
MAIN_SEED_MAX = 1255399
MAIN_COUNT = 8
TRIAL_SEED_START = 1255900
TRIAL_SEED_MAX = 1255999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1255801, 1255802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"

# Shared locked hyperparameters
LOCKED_WIDTH = 64
LOCKED_PASSES = 600
LOCKED_ALPHA = 0.10
LOCKED_SHARE = 0.05
LOCKED_CLIP = 0.2
LOCKED_AVG = 0.99
LOCKED_AVG_FROM = 200
LOCKED_EMA_DECAY = 0.99
LOCKED_EVERY = 1
LOCKED_REF = "ema"
LOCKED_END = 0.1
LOCKED_NET_RATE = 0.001
LOCKED_TABLE_RATE = 0.003333
LOCKED_NOISY_GAMES = 256
LOCKED_EXACT_GAMES = 50000

KEEP_CKPTS = (200, 300, 400, 500, 600)

FLOOR_PRIMARY = 1e-6
FLOOR_SENS = 1e-9
NLL_FLOOR = 1e-12

BAND_LO = 0.80
BAND_HI = 1.25
MIN_DIRECTIONAL_BASES = 6

CONFIGS = (
    # 8 neural factorial cells
    dict(name="far_M1_n0", prox="far", m=1, kind="net", noise=0, games=LOCKED_EXACT_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="far_M16_n0", prox="far", m=16, kind="net", noise=0, games=LOCKED_EXACT_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="near_M1_n0", prox="near", m=1, kind="net", noise=0, games=LOCKED_EXACT_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="near_M16_n0", prox="near", m=16, kind="net", noise=0, games=LOCKED_EXACT_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="far_M1_n1", prox="far", m=1, kind="net", noise=1, games=LOCKED_NOISY_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="far_M16_n1", prox="far", m=16, kind="net", noise=1, games=LOCKED_NOISY_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="near_M1_n1", prox="near", m=1, kind="net", noise=1, games=LOCKED_NOISY_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    dict(name="near_M16_n1", prox="near", m=16, kind="net", noise=1, games=LOCKED_NOISY_GAMES, rate=LOCKED_NET_RATE, norm=1.0, is_ctrl=False),
    # 2 tabular equal-push controls (Critic B2)
    dict(name="table_near_M1", prox="near", m=1, kind="table", noise=0, games=LOCKED_EXACT_GAMES, rate=LOCKED_TABLE_RATE, norm=0.0, is_ctrl=True),
    dict(name="table_near_M16", prox="near", m=16, kind="table", noise=0, games=LOCKED_EXACT_GAMES, rate=LOCKED_TABLE_RATE, norm=0.0, is_ctrl=True),
)
CONFIG_BY_NAME = {c["name"]: c for c in CONFIGS}
NEURAL_CONFIG_NAMES = tuple(c["name"] for c in CONFIGS if not c["is_ctrl"])

MANIFEST_COLS = [
    "base_idx",
    "base_seed",
    "prox",
    "m",
    "game_name",
    "json_path",
    "ni",
    "l_leaves",
    "alpha_feat",
    "beta_feat",
    "payoff_range",
    "dom_margin_min",
    "ne_p0_opp_a0",
    "ne_p0_opp_a2",
    "ne_p0_target_a2",
    "ne_value",
    "ne_nc",
    "nc_uniform",
]


# ----------------------------------------------------------------------------
# Pure-numpy/scipy game construction, LP solver, and metric helpers
# ----------------------------------------------------------------------------

def balanced_pm1_antipodal_pairs() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return the 35 antipodal pairs (u, -u) from the C(8,4)=70 balanced {+-1}^8 vectors."""
    pairs = []
    for ones in itertools.combinations(range(8), 4):
        if 0 not in ones:
            continue
        u = tuple(1 if j in ones else -1 for j in range(8))
        neg_u = tuple(-x for x in u)
        pairs.append((u, neg_u))
    assert len(pairs) == 35
    return pairs


def solve_reduced_bayesian_ne(u_target, u_opp, p_target: float = P_TARGET):
    """Solve the reduced M=1 zero-sum Bayesian game (P0: 2 states x 3 actions, P1: 3 actions).

    Returns (pi0_target[3], pi0_opp[3], pi1[3], game_value, nash_conv_check).
    """
    import numpy as np
    from scipy.optimize import linprog

    p_opp = 1.0 - p_target
    pure_p0 = np.zeros((9, 3), dtype=np.float64)
    for a_t in range(3):
        for a_o in range(3):
            pure_p0[a_t * 3 + a_o, :] = p_target * u_target[a_t, :] + p_opp * u_opp[a_o, :]

    c_p0 = np.zeros(10, dtype=np.float64)
    c_p0[9] = -1.0
    a_ub_p0 = np.hstack([-pure_p0.T, np.ones((3, 1), dtype=np.float64)])
    b_ub_p0 = np.zeros(3, dtype=np.float64)
    a_eq_p0 = np.zeros((1, 10), dtype=np.float64)
    a_eq_p0[0, :9] = 1.0
    b_eq_p0 = np.array([1.0], dtype=np.float64)
    bounds_p0 = [(0.0, None)] * 9 + [(None, None)]
    res_p0 = linprog(c_p0, A_ub=a_ub_p0, b_ub=b_ub_p0, A_eq=a_eq_p0, b_eq=b_eq_p0, bounds=bounds_p0, method="highs")
    if not res_p0.success:
        raise RuntimeError(f"P0 LP failed: {res_p0.message}")
    x_joint = np.maximum(res_p0.x[:9], 0.0)
    x_joint /= x_joint.sum()
    val_p0 = float(res_p0.x[9])

    pi0_mat = x_joint.reshape(3, 3)
    pi0_target = pi0_mat.sum(axis=1)
    pi0_opp = pi0_mat.sum(axis=0)
    pi0_target /= pi0_target.sum()
    pi0_opp /= pi0_opp.sum()

    c_p1 = np.zeros(4, dtype=np.float64)
    c_p1[3] = 1.0
    a_ub_p1 = np.hstack([pure_p0, -np.ones((9, 1), dtype=np.float64)])
    b_ub_p1 = np.zeros(9, dtype=np.float64)
    a_eq_p1 = np.zeros((1, 4), dtype=np.float64)
    a_eq_p1[0, :3] = 1.0
    b_eq_p1 = np.array([1.0], dtype=np.float64)
    bounds_p1 = [(0.0, None)] * 3 + [(None, None)]
    res_p1 = linprog(c_p1, A_ub=a_ub_p1, b_ub=b_ub_p1, A_eq=a_eq_p1, b_eq=b_eq_p1, bounds=bounds_p1, method="highs")
    if not res_p1.success:
        raise RuntimeError(f"P1 LP failed: {res_p1.message}")
    pi1 = np.maximum(res_p1.x[:3], 0.0)
    pi1 /= pi1.sum()
    val_p1 = float(res_p1.x[3])

    ev_t = u_target @ pi1
    ev_o = u_opp @ pi1
    br_p0 = p_target * float(ev_t.max()) + p_opp * float(ev_o.max())
    u_curr = p_target * float(pi0_target @ ev_t) + p_opp * float(pi0_opp @ ev_o)
    ev_p1 = p_target * (pi0_target @ u_target) + p_opp * (pi0_opp @ u_opp)
    br_p1 = float(ev_p1.min())
    nc = ((br_p0 - u_curr) + (u_curr - br_p1)) / 2.0
    assert abs(val_p0 - val_p1) < 1e-8, f"LP duality gap {abs(val_p0 - val_p1)}"
    return pi0_target, pi0_opp, pi1, 0.5 * (val_p0 + val_p1), float(nc)


def try_sample_base_game(base_seed: int):
    """Deterministically generate and verify a candidate base game at P_target = 0.01."""
    import numpy as np

    rng = np.random.default_rng(base_seed)
    u_opp_raw = rng.uniform(-1.0, 1.0, size=(3, 3))
    r0 = rng.uniform(-1.0, 0.0, size=3)
    r1 = rng.uniform(-1.0, 0.0, size=3)
    r2 = np.maximum(r0, r1) + rng.uniform(0.55, 1.05, size=3)
    u_target_raw = np.vstack([r0, r1, r2])

    vmin = float(min(u_opp_raw.min(), u_target_raw.min()))
    vmax = float(max(u_opp_raw.max(), u_target_raw.max()))
    if vmax <= vmin:
        return None
    u_opp = 2.0 * (u_opp_raw - vmin) / (vmax - vmin) - 1.0
    u_target = 2.0 * (u_target_raw - vmin) / (vmax - vmin) - 1.0

    dom_margin = float(np.min(u_target[2, :] - np.maximum(u_target[0, :], u_target[1, :])))
    if dom_margin < DOM_MARGIN_MIN:
        return None

    pi0_t, pi0_o, pi1, val, nc = solve_reduced_bayesian_ne(u_target, u_opp, P_TARGET)
    if nc > 1e-9:
        return None
    if float(pi0_o[0]) < OPP_A0_MIN:
        return None
    if float(pi0_o[2]) > OPP_A2_MAX:
        return None
    if float(pi0_t[2]) < TARGET_A2_MIN:
        return None

    v_base = rng.choice(np.array([-1.0, 1.0]), size=8)
    c0 = rng.choice(np.array([-1.0, 1.0]), size=8)
    pairs = balanced_pm1_antipodal_pairs()
    perm = rng.permutation(len(pairs))
    u_seq = []
    for idx in perm[:8]:  # 8 antipodal pairs = 16 balanced {+-1}^8 vectors
        u_pos, u_neg = pairs[int(idx)]
        u_seq.append([float(x) for x in u_pos])
        u_seq.append([float(x) for x in u_neg])
    assert len(u_seq) == 16

    return dict(
        base_seed=int(base_seed),
        u_target=u_target.tolist(),
        u_opp=u_opp.tolist(),
        v_base=v_base.tolist(),
        c0=c0.tolist(),
        u_seq=u_seq,
        payoff_range=float(max(u_opp.max(), u_target.max()) - min(u_opp.min(), u_target.min())),
        dom_margin_min=dom_margin,
        ne_p0_opp_a0=float(pi0_o[0]),
        ne_p0_opp_a2=float(pi0_o[2]),
        ne_p0_target_a2=float(pi0_t[2]),
        ne_value=float(val),
        ne_nc=float(nc),
    )


def build_game_dict(base: dict, prox: str, m: int) -> dict:
    """Build a margin-invariant D=17 t29_learn.Game JSON dict for (prox, m)."""
    assert prox in PROX_VALUES
    assert m in M_VALUES
    alpha, beta = PROX_PARAMS[prox]
    s8 = math.sqrt(8.0)

    ni = m + 2
    p1_idx = m + 1
    u_t = base["u_target"]
    u_o = base["u_opp"]
    v_base = [float(x) for x in base["v_base"]]
    c0 = [float(x) for x in base["c0"]]
    u_seq = base["u_seq"]

    inputs = []
    # State i=0: rare target t_0
    base_part = [alpha * v_base[k] / s8 for k in range(8)]
    id0 = [beta * c0[k] / s8 for k in range(8)]
    inputs.append([0.0] + base_part + id0)
    # States i=1..M: opposite-need look-alikes o_k
    for i in range(m):
        ui = u_seq[i]
        idi = [beta * (c0[k] * float(ui[k])) / s8 for k in range(8)]
        inputs.append([0.0] + base_part + idi)
    # P1 single infoset: disjoint [1, 0, ..., 0]
    inputs.append([1.0] + [0.0] * 16)

    player = [0] * (m + 1) + [1]
    legal = [[0, 1, 2] for _ in range(ni)]
    before = [-1] * ni

    chance = []
    value = []
    own = []
    p_each_opp = P_OPP_TOTAL / float(m)
    for i in range(m + 1):
        pi = P_TARGET if i == 0 else p_each_opp
        mat = u_t if i == 0 else u_o
        for a0 in range(ACTIONS):
            for a1 in range(ACTIONS):
                chance.append(pi)
                value.append(float(mat[a0][a1]))
                own.append([[i * ACTIONS + a0], [p1_idx * ACTIONS + a1]])

    return dict(
        game=f"t71:seed={base['base_seed']}:{prox}:M={m}",
        base_seed=int(base["base_seed"]),
        prox=prox,
        m=int(m),
        alpha_feat=float(alpha),
        beta_feat=float(beta),
        p_target=P_TARGET,
        p_opp_total=P_OPP_TOTAL,
        actions=ACTIONS,
        player=player,
        legal=legal,
        before=before,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
        u_target=u_t,
        u_opp=u_o,
        v_base=v_base,
        c0=c0,
    )


def nash_conv_np(game_dict: dict, policy) -> float:
    """Independent float64 numpy NashConv (over payoff range 2.0) for 1-stage Bayesian games."""
    import numpy as np

    pol = np.asarray(policy, dtype=np.float64)
    m = int(game_dict["m"])
    u_t = np.asarray(game_dict["u_target"], dtype=np.float64)
    u_o = np.asarray(game_dict["u_opp"], dtype=np.float64)
    p_target = float(game_dict["p_target"])
    p_each_opp = float(game_dict["p_opp_total"]) / float(m)

    pi1 = pol[m + 1]
    ev_t = u_t @ pi1
    ev_o = u_o @ pi1

    p0_curr = p_target * float(pol[0] @ ev_t)
    p0_br = p_target * float(ev_t.max())
    p1_ev = p_target * (pol[0] @ u_t)

    for i in range(1, m + 1):
        p0_curr += p_each_opp * float(pol[i] @ ev_o)
        p0_br += p_each_opp * float(ev_o.max())
        p1_ev = p1_ev + p_each_opp * (pol[i] @ u_o)

    p1_br = float(p1_ev.min())
    return float(((p0_br - p0_curr) + (p0_curr - p1_br)) / 2.0)


def cond_expl_target_np(u_target, pi0_target, pi1) -> float:
    """Exact T63 cond_expl_target = max_a (U_target pi1)_a - pi0(t_0)^T U_target pi1."""
    import numpy as np

    ut = np.asarray(u_target, dtype=np.float64)
    p0 = np.asarray(pi0_target, dtype=np.float64)
    p1 = np.asarray(pi1, dtype=np.float64)
    ev = ut @ p1
    return float(ev.max() - float(p0 @ ev))


def verify_geometric_invariants(game_dict: dict) -> None:
    """Verify all exact T71 margin-invariant orthogonal {+-1}^8 geometric invariants."""
    import numpy as np

    x = np.asarray(game_dict["inputs"], dtype=np.float64)
    m = int(game_dict["m"])
    prox = game_dict["prox"]
    alpha, beta = PROX_PARAMS[prox]
    exp_cos = EXPECTED_COS[prox]
    s8 = math.sqrt(8.0)

    assert x.shape == (m + 2, FEAT_DIM), f"Bad input shape {x.shape}"
    # P_target and sum P_opp
    ch = game_dict["chance"]
    p_t_sum = ch[0]
    assert abs(p_t_sum - P_TARGET) < 1e-15, f"P_target={p_t_sum}"
    p_o_sum = sum(ch[i * 9] for i in range(1, m + 1))
    assert abs(p_o_sum - P_OPP_TOTAL) < 1e-14, f"sum P_opp={p_o_sum}"

    # P1 disjoint [1, 0, ..., 0]
    p1_vec = x[m + 1]
    expected_p1 = np.zeros(FEAT_DIM, dtype=np.float64)
    expected_p1[0] = 1.0
    assert np.allclose(p1_vec, expected_p1, atol=1e-15), f"Bad P1 vector {p1_vec}"
    for i in range(m + 1):
        assert abs(x[i, 0]) < 1e-15, f"P0[{i}] overlaps P1 dim 0"
        assert abs(float(np.dot(x[i], p1_vec))) < 1e-15, f"P0[{i}] not orthogonal to P1"

    # Unit norm, exact cosine, orthogonal IDs, and exact linear separator margin beta
    x0 = x[0]
    id0 = x0[9:17]
    assert abs(float(np.linalg.norm(x0)) - 1.0) < 1e-12, f"||x(t0)|| = {np.linalg.norm(x0)}"

    c0 = np.asarray(game_dict["c0"], dtype=np.float64)
    sep = np.zeros(FEAT_DIM, dtype=np.float64)
    sep[9:17] = c0 / s8
    sep_t0 = float(np.dot(sep, x0))
    assert abs(sep_t0 - beta) < 1e-12, f"sep.x(t0) = {sep_t0} != beta={beta}"

    for i in range(1, m + 1):
        xi = x[i]
        idi = xi[9:17]
        assert abs(float(np.linalg.norm(xi)) - 1.0) < 1e-12, f"||x(o{i})|| = {np.linalg.norm(xi)}"
        dot_id = float(np.dot(id0, idi))
        assert abs(dot_id) < 1e-12, f"id0.id({i}) = {dot_id}"
        cos_sim = float(np.dot(x0, xi) / (np.linalg.norm(x0) * np.linalg.norm(xi)))
        assert abs(cos_sim - exp_cos) < 1e-12, f"cos(t0, o{i}) = {cos_sim} != {exp_cos}"
        sep_oi = float(np.dot(sep, xi))
        assert abs(sep_oi) < 1e-12, f"sep.x(o{i}) = {sep_oi} != 0"

    if m == 16:
        mean_id = x[1 : m + 1, 9:17].mean(axis=0)
        assert float(np.max(np.abs(mean_id))) < 1e-12, f"mean_id max abs = {np.max(np.abs(mean_id))}"

    # All M+2 inputs unique
    uniq = {tuple(row.tolist()) for row in x}
    assert len(uniq) == m + 2, f"Expected {m + 2} unique inputs, got {len(uniq)}"


# ----------------------------------------------------------------------------
# Verdict & verified 81/81 disjoint R1-R6 partition
# ----------------------------------------------------------------------------

def classify_contrast_verdict(ci_lo: float, ci_hi: float, n_worse: int, n_better: int) -> str:
    """W = WORSE if CI_lo > 1.25 and >=6/8 worse; B = BETTER if CI_hi < 0.80 and >=6/8 better; else F."""
    if ci_lo > BAND_HI and n_worse >= MIN_DIRECTIONAL_BASES:
        return "W"
    if ci_hi < BAND_LO and n_better >= MIN_DIRECTIONAL_BASES:
        return "B"
    return "F"


def map_combined_outcome(d1: str, d2: str, d3: str, d4: str) -> dict[str, str]:
    valid = {"W", "B", "F"}
    assert d1 in valid and d2 in valid and d3 in valid and d4 in valid
    if d1 == "W":
        if d2 == "W" or d4 == "W":
            return dict(row="R1", label="PROXIMITY AND LOOK-ALIKE COUNT BOTH DRIVE RARE HOLES")
        if d3 == "W":
            return dict(row="R2", label="PROXIMITY + NOISE DRIVE RARE HOLES (COUNT INVARIANT)")
        return dict(row="R3", label="PROXIMITY ALONE DRIVES RARE HOLES (COUNT INVARIANT)")
    if d2 == "W" or d4 == "W":
        return dict(row="R4", label="LOOK-ALIKE COUNT DRIVES RARE HOLES WITHOUT PROXIMITY PENALTY")
    if d3 == "W":
        return dict(row="R5", label="SAMPLING NOISE ALONE DRIVES RARE-TARGET ERROR")
    return dict(row="R6", label="NO FACTOR WORSENED RARE-TARGET ERROR (ALL FLAT OR BETTER)")


def paired_log_ratio_stats(vals_num, vals_den, floor: float = FLOOR_PRIMARY) -> dict:
    """Paired df=n-1 95% t-CI on log(num / den), where n_worse = sum(num > den), n_better = sum(num < den)."""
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
    n_worse = int(np.sum(a > b))
    n_better = int(np.sum(a < b))
    verdict = classify_contrast_verdict(ci_lo, ci_hi, n_worse, n_better)
    return dict(
        n=n,
        geo_mean_ratio=geo_mean,
        arith_mean_ratio=float(ratios.mean()),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        mean_log=mean_log,
        se_log=se_log,
        p_two_sided=p_val,
        n_worse=n_worse,
        n_better=n_better,
        verdict=verdict,
        per_base_ratios=[float(x) for x in ratios],
    )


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
    for s in range(seed_start, seed_max + 1):
        scanned += 1
        base = try_sample_base_game(s)
        if base is not None:
            accepted.append(base)
            if len(accepted) >= need:
                break

    if len(accepted) < need:
        raise RuntimeError(f"Found only {len(accepted)}/{need} accepted base seeds in [{seed_start}, {seed_max}]")

    rows = []
    for base_idx, base in enumerate(accepted):
        nc_unifs = []
        for prox in PROX_VALUES:
            for m in M_VALUES:
                gdict = build_game_dict(base, prox, m)
                verify_geometric_invariants(gdict)
                unif = np.full((m + 2, ACTIONS), 1.0 / ACTIONS, dtype=np.float64)
                nc_u = nash_conv_np(gdict, unif)
                nc_unifs.append(nc_u)
                game_name = f"t71_b{base_idx}_s{base['base_seed']}_{prox}_M{m}"
                json_path = out_dir / f"{game_name}.json"
                json_path.write_text(json.dumps(gdict), encoding="utf-8")
                rows.append(
                    dict(
                        base_idx=base_idx,
                        base_seed=base["base_seed"],
                        prox=prox,
                        m=m,
                        game_name=game_name,
                        json_path=str(json_path),
                        ni=m + 2,
                        l_leaves=9 * (m + 1),
                        alpha_feat=f"{gdict['alpha_feat']:.15f}",
                        beta_feat=f"{gdict['beta_feat']:.15f}",
                        payoff_range=f"{base['payoff_range']:.12f}",
                        dom_margin_min=f"{base['dom_margin_min']:.12f}",
                        ne_p0_opp_a0=f"{base['ne_p0_opp_a0']:.12f}",
                        ne_p0_opp_a2=f"{base['ne_p0_opp_a2']:.12f}",
                        ne_p0_target_a2=f"{base['ne_p0_target_a2']:.12f}",
                        ne_value=f"{base['ne_value']:.12f}",
                        ne_nc=f"{base['ne_nc']:.12e}",
                        nc_uniform=f"{nc_u:.16f}",
                    )
                )
        spread = max(nc_unifs) - min(nc_unifs)
        assert spread <= NC_UNIF_TOL, f"Base {base['base_seed']} nc_uniform spread {spread} > {NC_UNIF_TOL}"

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)

    print(f"[select:{args.mode}] scanned={scanned}, accepted={len(accepted)} bases -> {len(rows)} JSONs")
    for b in accepted:
        print(
            f"  seed={b['base_seed']} range={b['payoff_range']:.6f} dom_margin={b['dom_margin_min']:.4f} "
            f"opp_a0={b['ne_p0_opp_a0']:.4f} opp_a2={b['ne_p0_opp_a2']:.4f} tgt_a2={b['ne_p0_target_a2']:.6f} "
            f"nc_ne={b['ne_nc']:.2e}"
        )
    print(f"[select:{args.mode}] wrote {manifest_path}")


# ----------------------------------------------------------------------------
# Subcommand: train (t29-torch venv)
# ----------------------------------------------------------------------------

def _build_trainer_options(cfg: dict) -> dict:
    import t94_trainer as T

    parts = [
        f"kind:{cfg['kind']}",
        f"width:{LOCKED_WIDTH}",
        f"noise:{cfg['noise']}",
        f"games:{cfg['games']}",
        f"rate:{cfg['rate']}",
        f"end:{LOCKED_END}",
        f"norm:{cfg['norm']}",
        f"ref:{LOCKED_REF}",
        f"every:{LOCKED_EVERY}",
        f"decay:{LOCKED_EMA_DECAY}",
        f"alpha:{LOCKED_ALPHA}",
        f"share:{LOCKED_SHARE}",
        f"clip:{LOCKED_CLIP}",
        f"avg:{LOCKED_AVG}",
        f"avg_from:{LOCKED_AVG_FROM}",
        "touch:0",
    ]
    _, o = T.options(f"{cfg['name']}=" + ",".join(parts))
    return o


def _run_one_config(task: dict) -> dict:
    """Worker: run one (base_seed, config) via unmodified t94_trainer.learn."""
    import t29_learn as L
    import t94_trainer as T

    out_path = Path(task["out_path"])
    if out_path.exists() and not task["force"]:
        return dict(status="skipped", out_path=str(out_path), wall_s=0.0)

    t0 = time.time()
    cfg = CONFIG_BY_NAME[task["cfg_name"]]
    seeds = list(task["seeds"])
    passes = int(task["passes"])

    o = _build_trainer_options(cfg)
    game = L.Game(task["json_path"])
    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    if not marks or marks[-1] != passes:
        marks.append(passes)
    keep_at = tuple(t for t in KEEP_CKPTS if t <= passes)
    if passes not in keep_at:
        keep_at = tuple(sorted(set(keep_at) | {passes}))

    _, _, _, exact = T.run(game, alpha=o["alpha"], every=o["every"], passes=passes, keep=set(marks))
    mixed = T.mixed_infosets(game, exact[marks[-1]])

    keep = {}
    kept_avg = {}
    T.learn(
        game,
        seeds,
        passes,
        o,
        exact,
        mixed,
        keep=keep,
        kept_avg=kept_avg,
        keep_at=keep_at,
    )

    payload = dict(
        base_idx=task["base_idx"],
        base_seed=task["base_seed"],
        prox=cfg["prox"],
        m=cfg["m"],
        cfg_name=cfg["name"],
        is_ctrl=bool(cfg["is_ctrl"]),
        game_name=task["game_name"],
        json_path=task["json_path"],
        seeds=seeds,
        passes=passes,
        keep_at=list(keep_at),
        policies_last={str(t): keep[t].tolist() for t in keep_at if t in keep},
        policies_avg={str(t): kept_avg[t].tolist() for t in keep_at if t in kept_avg},
        wall_s=time.time() - t0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(out_path)
    return dict(status="done", out_path=str(out_path), wall_s=payload["wall_s"])


def cmd_train(args) -> None:
    manifest_rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    row_by_key = {(int(r["base_seed"]), r["prox"], int(r["m"])): r for r in manifest_rows}
    base_seeds = sorted({int(r["base_seed"]) for r in manifest_rows})

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    passes = int(args.passes)
    workers = int(args.workers)

    tasks = []
    for bs in base_seeds:
        for cfg in CONFIGS:
            row = row_by_key[(bs, cfg["prox"], cfg["m"])]
            out_path = out_dir / f"t71_b{row['base_idx']}_s{bs}__{cfg['name']}.json"
            tasks.append(
                dict(
                    base_idx=int(row["base_idx"]),
                    base_seed=bs,
                    cfg_name=cfg["name"],
                    game_name=row["game_name"],
                    json_path=row["json_path"],
                    seeds=seeds,
                    passes=passes,
                    out_path=str(out_path),
                    force=bool(args.force),
                )
            )

    t0 = time.time()
    print(f"[train] {len(tasks)} tasks, passes={passes}, seeds={seeds}, workers={workers}", flush=True)
    done = skipped = 0
    if workers <= 1:
        for i, task in enumerate(tasks, 1):
            res = _run_one_config(task)
            if res["status"] == "skipped":
                skipped += 1
            else:
                done += 1
            print(f"  [{i}/{len(tasks)}] b{task['base_idx']} {task['cfg_name']:16s} -> {res['status']} ({res['wall_s']:.2f}s)", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one_config, t): t for t in tasks}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                task = futs[fut]
                res = fut.result()
                if res["status"] == "skipped":
                    skipped += 1
                else:
                    done += 1
                print(f"  [{i}/{len(tasks)}] b{task['base_idx']} {task['cfg_name']:16s} -> {res['status']} ({res['wall_s']:.2f}s)", flush=True)

    print(f"[train] finished: done={done}, skipped={skipped}, wall={time.time() - t0:.2f}s", flush=True)


# ----------------------------------------------------------------------------
# Subcommand: read (cfr-lab venv)
# ----------------------------------------------------------------------------

def cmd_read(args) -> None:
    import numpy as np

    runs_dir = Path(args.runs_dir)
    manifest_rows = list(csv.DictReader(open(args.main_manifest, encoding="utf-8")))
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    games_by_key: dict[tuple[int, str, int], dict] = {}
    base_seeds = sorted({int(r["base_seed"]) for r in manifest_rows})
    base_idx_map = {int(r["base_seed"]): int(r["base_idx"]) for r in manifest_rows}
    for row in manifest_rows:
        bs, prox, m = int(row["base_seed"]), row["prox"], int(row["m"])
        games_by_key[(bs, prox, m)] = json.loads(Path(row["json_path"]).read_text(encoding="utf-8"))

    for bs in base_seeds:
        ncs = [
            nash_conv_np(games_by_key[(bs, p, m)], np.full((m + 2, ACTIONS), 1.0 / ACTIONS))
            for p in PROX_VALUES
            for m in M_VALUES
        ]
        assert max(ncs) - min(ncs) <= NC_UNIF_TOL, f"Base {bs} nc_uniform mismatch"

    def gm(vals, fl=FLOOR_PRIMARY):
        return float(math.exp(np.mean(np.log(np.maximum(vals, fl)))))

    game_rows = []
    # nested[cfg_name][base_seed] = per-base summary
    nested: dict[str, dict[int, dict]] = {c["name"]: {} for c in CONFIGS}
    # raw_runs[cfg_name] = list of per-run dicts (2*n_bases)
    raw_runs: dict[str, list[dict]] = {c["name"]: [] for c in CONFIGS}

    for bs in base_seeds:
        bidx = base_idx_map[bs]
        for cfg in CONFIGS:
            cname = cfg["name"]
            m = cfg["m"]
            prox = cfg["prox"]
            fpath = runs_dir / f"t71_b{bidx}_s{bs}__{cname}.json"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing run output: {fpath}")
            rec = json.loads(fpath.read_text(encoding="utf-8"))
            gdict = games_by_key[(bs, prox, m)]
            u_t = np.asarray(gdict["u_target"], dtype=np.float64)
            p_final = str(rec["passes"])
            keep_at = [int(t) for t in rec["keep_at"]]
            pols_avg = np.asarray(rec["policies_avg"][p_final], dtype=np.float64)
            pols_last = np.asarray(rec["policies_last"][p_final], dtype=np.float64)
            r_count = pols_avg.shape[0]

            ce_avg_list, ce_last_list, ce_best_list = [], [], []
            nc_avg_list, nc_last_list = [], []
            p_opt_avg_list, p_opt_last_list, nll_avg_list = [], [], []
            drop50_list, drop05_list = [], []

            for r in range(r_count):
                pa = pols_avg[r]
                pl = pols_last[r]
                ce_a = cond_expl_target_np(u_t, pa[0], pa[m + 1])
                ce_l = cond_expl_target_np(u_t, pl[0], pl[m + 1])
                nc_a = nash_conv_np(gdict, pa)
                nc_l = nash_conv_np(gdict, pl)
                p_opt_a = float(pa[0, 2])
                p_opt_l = float(pl[0, 2])
                nll_a = float(-math.log(max(p_opt_a, NLL_FLOOR)))
                d50 = 1 if p_opt_a < 0.50 else 0
                d05 = 1 if p_opt_a < 0.05 else 0

                # best_cond_expl_target over keep_at
                best_ce = min(
                    cond_expl_target_np(
                        u_t,
                        np.asarray(rec["policies_avg"][str(t)][r], dtype=np.float64)[0],
                        np.asarray(rec["policies_avg"][str(t)][r], dtype=np.float64)[m + 1],
                    )
                    for t in keep_at
                )

                ce_avg_list.append(ce_a)
                ce_last_list.append(ce_l)
                ce_best_list.append(best_ce)
                nc_avg_list.append(nc_a)
                nc_last_list.append(nc_l)
                p_opt_avg_list.append(p_opt_a)
                p_opt_last_list.append(p_opt_l)
                nll_avg_list.append(nll_a)
                drop50_list.append(d50)
                drop05_list.append(d05)

                rr = dict(
                    base_idx=bidx,
                    base_seed=bs,
                    cfg_name=cname,
                    prox=prox,
                    m=m,
                    noise=cfg["noise"],
                    is_ctrl=int(cfg["is_ctrl"]),
                    train_seed=rec["seeds"][r],
                    passes=rec["passes"],
                    cond_expl_target_ema=ce_a,
                    cond_expl_target_last=ce_l,
                    best_cond_expl_target_ema=best_ce,
                    nash_conv_ema=nc_a,
                    nash_conv_last=nc_l,
                    p_opt_target_ema=p_opt_a,
                    p_opt_target_last=p_opt_l,
                    nll_target_ema=nll_a,
                    drop_lt50=d50,
                    drop_lt05=d05,
                    wall_s=float(rec["wall_s"]),
                )
                raw_runs[cname].append(rr)
                game_rows.append(rr)

            nested[cname][bs] = dict(
                ce_ema_gm=gm(ce_avg_list, FLOOR_PRIMARY),
                ce_ema_gm_f9=gm(ce_avg_list, FLOOR_SENS),
                ce_ema_arith=float(np.mean(ce_avg_list)),
                ce_last_gm=gm(ce_last_list, FLOOR_PRIMARY),
                ce_best_gm=gm(ce_best_list, FLOOR_PRIMARY),
                nc_ema_gm=gm(nc_avg_list, FLOOR_PRIMARY),
                nc_last_gm=gm(nc_last_list, FLOOR_PRIMARY),
                p_opt_ema_mean=float(np.mean(p_opt_avg_list)),
                p_opt_ema_min=float(np.min(p_opt_avg_list)),
                nll_ema_mean=float(np.mean(nll_avg_list)),
                drop_lt50_rate=float(np.mean(drop50_list)),
                drop_lt05_rate=float(np.mean(drop05_list)),
            )

    # Write games CSV
    games_csv = Path(f"{out_prefix}-games.csv")
    with open(games_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(game_rows[0].keys()))
        w.writeheader()
        w.writerows(game_rows)

    def run_contrast(num_cfg: str, den_cfg: str, floor_key: str = "ce_ema_gm", floor: float = FLOOR_PRIMARY) -> dict:
        if len(base_seeds) < 2:
            a = [nested[num_cfg][bs][floor_key] for bs in base_seeds]
            b = [nested[den_cfg][bs][floor_key] for bs in base_seeds]
            ratio = max(a[0], floor) / max(b[0], floor)
            return dict(n=1, geo_mean_ratio=ratio, ci_lo=None, ci_hi=None, verdict="SINGLE_BASE")
        va = [nested[num_cfg][bs][floor_key] for bs in base_seeds]
        vb = [nested[den_cfg][bs][floor_key] for bs in base_seeds]
        return paired_log_ratio_stats(va, vb, floor)

    contrast_defs = (
        ("D1", "near_M1_n0", "far_M1_n0", "proximity (cos 0.97 vs 0.0) at M=1, noise=0"),
        ("D2", "near_M16_n0", "near_M1_n0", "look-alike count (M=16 vs M=1) at near, noise=0"),
        ("D3", "near_M1_n1", "near_M1_n0", "sampling noise (games=256 vs exact) at near, M=1"),
        ("D4", "near_M16_n1", "near_M1_n1", "look-alike count (M=16 vs M=1) at near, noise=1"),
    )
    contrasts = {}
    for cid, num_c, den_c, desc in contrast_defs:
        contrasts[cid] = dict(
            num=num_c,
            den=den_c,
            description=desc,
            primary_f6=run_contrast(num_c, den_c, "ce_ema_gm", FLOOR_PRIMARY),
            sens_f9=run_contrast(num_c, den_c, "ce_ema_gm_f9", FLOOR_SENS),
            secondary_nc=run_contrast(num_c, den_c, "nc_ema_gm", FLOOR_PRIMARY),
        )

    # Extra far M=16/M=1 ratios
    far_ratios = dict(
        far_M16_n0_over_far_M1_n0=run_contrast("far_M16_n0", "far_M1_n0", "ce_ema_gm", FLOOR_PRIMARY),
        far_M16_n1_over_far_M1_n1=run_contrast("far_M16_n1", "far_M1_n1", "ce_ema_gm", FLOOR_PRIMARY),
    )

    # Tabular equal-push control (Critic B2)
    table_ctrl = run_contrast("table_near_M16", "table_near_M1", "ce_ema_gm", FLOOR_PRIMARY)
    table_ctrl_nc = run_contrast("table_near_M16", "table_near_M1", "nc_ema_gm", FLOOR_PRIMARY)
    table_ctrl_pass = 0.99 <= table_ctrl["geo_mean_ratio"] <= 1.01

    # Cell summary table (all 10 configs)
    cell_summary = {}
    for cfg in CONFIGS:
        cname = cfg["name"]
        runs = raw_runs[cname]
        ces = [nested[cname][bs]["ce_ema_gm"] for bs in base_seeds]
        ces_f9 = [nested[cname][bs]["ce_ema_gm_f9"] for bs in base_seeds]
        ces_best = [nested[cname][bs]["ce_best_gm"] for bs in base_seeds]
        ncs = [nested[cname][bs]["nc_ema_gm"] for bs in base_seeds]
        p_opts = [r["p_opt_target_ema"] for r in runs]
        nlls = [r["nll_target_ema"] for r in runs]
        d50_cnt = sum(r["drop_lt50"] for r in runs)
        d05_cnt = sum(r["drop_lt05"] for r in runs)
        n_runs = len(runs)
        cell_summary[cname] = dict(
            prox=cfg["prox"],
            m=cfg["m"],
            noise=cfg["noise"],
            kind=cfg["kind"],
            is_ctrl=cfg["is_ctrl"],
            n_runs=n_runs,
            cond_expl_target_gm=gm(ces, FLOOR_PRIMARY),
            cond_expl_target_gm_f9=gm(ces_f9, FLOOR_SENS),
            cond_expl_target_median=float(np.median(ces)),
            best_cond_expl_target_gm=gm(ces_best, FLOOR_PRIMARY),
            nash_conv_ema_gm=gm(ncs, FLOOR_PRIMARY),
            p_opt_target_mean=float(np.mean(p_opts)),
            p_opt_target_min=float(np.min(p_opts)),
            nll_target_mean=float(np.mean(nlls)),
            nll_target_max=float(np.max(nlls)),
            drop_lt50_count=d50_cnt,
            drop_lt50_frac=float(d50_cnt / n_runs),
            drop_lt05_count=d05_cnt,
            drop_lt05_frac=float(d05_cnt / n_runs),
        )

    combined = None
    if len(base_seeds) >= 2:
        combined = map_combined_outcome(
            contrasts["D1"]["primary_f6"]["verdict"],
            contrasts["D2"]["primary_f6"]["verdict"],
            contrasts["D3"]["primary_f6"]["verdict"],
            contrasts["D4"]["primary_f6"]["verdict"],
        )

    out_obj = dict(
        topic="T71",
        p_target=P_TARGET,
        p_opp_total=P_OPP_TOTAL,
        n_bases=len(base_seeds),
        base_seeds=base_seeds,
        train_seeds=list(DEFAULT_TRAIN_SEEDS),
        primary_metric="cond_expl_target(passive_ema, t=600)",
        band=dict(lo=BAND_LO, hi=BAND_HI, min_directional_bases=MIN_DIRECTIONAL_BASES),
        floor_primary=FLOOR_PRIMARY,
        floor_sens=FLOOR_SENS,
        contrasts=contrasts,
        far_ratios=far_ratios,
        combined_outcome=combined,
        table_ctrl=dict(
            cond_expl_target=table_ctrl,
            nash_conv=table_ctrl_nc,
            in_band_099_101=bool(table_ctrl_pass),
        ),
        cell_summary=cell_summary,
    )
    summary_json = Path(f"{out_prefix}-summary.json")
    summary_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print(f"[read] n={len(base_seeds)} bases -> {games_csv}, {summary_json}")
    for cid in ("D1", "D2", "D3", "D4"):
        st = contrasts[cid]["primary_f6"]
        if st.get("ci_lo") is not None:
            print(
                f"  {cid} ({contrasts[cid]['num']} / {contrasts[cid]['den']}): "
                f"GM={st['geo_mean_ratio']:.4f} [{st['ci_lo']:.4f}, {st['ci_hi']:.4f}] "
                f"worse={st['n_worse']}/{st['n']} better={st['n_better']}/{st['n']} "
                f"p={st['p_two_sided']:.3e} -> {st['verdict']}"
            )
        else:
            print(f"  {cid} ({contrasts[cid]['num']} / {contrasts[cid]['den']}): ratio={st['geo_mean_ratio']:.4f}")
    if combined is not None:
        print(f"  Combined: {combined['row']} ({combined['label']})")
    print(
        f"  table_ctrl (near_M16 / near_M1): GM={table_ctrl['geo_mean_ratio']:.6f} "
        f"(pass={table_ctrl_pass})"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("select")
    ps.add_argument("--mode", choices=("trial", "main"), required=True)
    ps.add_argument("--out-dir", default=None)
    ps.add_argument("--manifest", default=None)

    pt = sub.add_parser("train")
    pt.add_argument("--manifest", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--passes", type=int, default=LOCKED_PASSES)
    pt.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_TRAIN_SEEDS))
    pt.add_argument("--workers", type=int, default=1)
    pt.add_argument("--force", action="store_true")

    pr = sub.add_parser("read")
    pr.add_argument("--runs-dir", required=True)
    pr.add_argument("--main-manifest", required=True)
    pr.add_argument("--out-prefix", required=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
