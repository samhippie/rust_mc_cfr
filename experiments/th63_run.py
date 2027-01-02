"""Topic T63: Look-Alike Count M in {1, 4, 16, 64} at Strictly Equal Total Gradient Push
(Closing Topic 101's Open Question).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file. Every arm runs directly via unmodified t94_trainer.learn.

Subcommands:
  - select: generate & verify controlled equal-push Bayesian 3x3 games via full-game LP (cfr-lab venv)
  - train:  run all 4 arms (14 arm x M configs per base) via unmodified t94_trainer.learn (t29-torch venv)
  - read:   independent float64 parity checks, df=7 paired 95% t-CIs, L1-L3 verdicts,
            disjoint R1-R6 partition, full M curve & secondaries, CSV/JSON exports (cfr-lab venv)

CLI:
    python th63_run.py select --mode {trial,main}
    python th63_run.py train  --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th63_run.py read   --runs-dir DIR --main-manifest PATH --trial-manifest PATH --out-prefix PATH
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
HOME = Path("F:/claude-hdd-scratch/theory/t63")

# Game constants
M_VALUES = (1, 4, 16, 64)
TABLE_M_VALUES = (1, 64)
P_TARGET = 0.10
P_OPP_TOTAL = 0.90
ACTIONS = 3
FEAT_DIM = 17
EXPECTED_RANGE = 2.0
DOM_MARGIN_MIN = 0.40
OPP_A0_MIN = 0.70
OPP_A2_MAX = 0.05
TARGET_A2_MIN = 0.999999
NC_UNIF_TOL = 1e-14

# Seed reservations (topics/theory/used-games.md)
MAIN_SEED_START = 1243000
MAIN_SEED_MAX = 1243399
MAIN_COUNT = 8
TRIAL_SEED_START = 1243900
TRIAL_SEED_MAX = 1243999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1243801, 1243802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"

# Shared hyperparameters
LOCKED_WIDTH = 64
LOCKED_PASSES = 600
LOCKED_ALPHA = 0.10
LOCKED_SHARE = 0.05
LOCKED_CLIP = 0.2
LOCKED_AVG = 0.99
LOCKED_AVG_FROM = 200
LOCKED_EMA_DECAY = 0.99
LOCKED_END = 0.1
LOCKED_NET_RATE = 0.001
LOCKED_TABLE_RATE = 0.003333
LOCKED_NOISY_GAMES = 128

KEEP_CKPTS = (200, 300, 400, 500, 600)

FLOOR_PRIMARY = 1e-6
FLOOR_SENS = 1e-9
DROP_THRESHOLD = 1e-3

BAND_LO = 0.80
BAND_HI = 1.25
WINS_HURTS_MAX = 2
WINS_HELPS_MIN = 6

ARMS = (
    dict(
        name="net_every100",
        kind="net",
        noise=0,
        games=50000,
        rate=LOCKED_NET_RATE,
        norm=1.0,
        ref="own",
        every=100,
        decay=None,
        m_values=M_VALUES,
    ),
    dict(
        name="net_ema99",
        kind="net",
        noise=0,
        games=50000,
        rate=LOCKED_NET_RATE,
        norm=1.0,
        ref="ema",
        every=1,
        decay=LOCKED_EMA_DECAY,
        m_values=M_VALUES,
    ),
    dict(
        name="net_noisy_ema99",
        kind="net",
        noise=1,
        games=LOCKED_NOISY_GAMES,
        rate=LOCKED_NET_RATE,
        norm=1.0,
        ref="ema",
        every=1,
        decay=LOCKED_EMA_DECAY,
        m_values=M_VALUES,
    ),
    dict(
        name="table_ctrl",
        kind="table",
        noise=0,
        games=50000,
        rate=LOCKED_TABLE_RATE,
        norm=0.0,
        ref="own",
        every=100,
        decay=None,
        m_values=TABLE_M_VALUES,
    ),
)
ARM_BY_NAME = {a["name"]: a for a in ARMS}
ARM_NAMES = tuple(a["name"] for a in ARMS)

MANIFEST_COLS = [
    "base_idx",
    "base_seed",
    "m",
    "game_name",
    "json_path",
    "ni",
    "l_leaves",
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
            continue  # canonical representative has u[0] == +1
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
    # Expected payoff matrix A of shape (9, 3) for P0's pure strategies (a0_t, a0_o) vs P1's a1
    # Row index k = a0_t * 3 + a0_o
    pure_p0 = np.zeros((9, 3), dtype=np.float64)
    for a_t in range(3):
        for a_o in range(3):
            pure_p0[a_t * 3 + a_o, :] = p_target * u_target[a_t, :] + p_opp * u_opp[a_o, :]

    # Maximin LP for P0: max v s.t. sum_k x_k A_{k,j} >= v, sum_k x_k = 1, x_k >= 0
    # Minimize -v s.t. -A^T x + v <= 0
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

    # Marginalize pure joint strategy to behavioral strategies pi0_target, pi0_opp
    pi0_mat = x_joint.reshape(3, 3)
    pi0_target = pi0_mat.sum(axis=1)
    pi0_opp = pi0_mat.sum(axis=0)
    pi0_target /= pi0_target.sum()
    pi0_opp /= pi0_opp.sum()

    # Minimax LP for P1: min w s.t. sum_j y_j A_{k,j} <= w, sum_j y_j = 1, y_j >= 0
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

    # Verify full-game NashConv (over payoff range 2.0)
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
    """Deterministically generate and test a candidate base game for seed base_seed.

    Returns dict with accepted matrices/features/NE stats, or None if rejected.
    """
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
    if float(pi0_o[2]) >= OPP_A2_MAX:
        return None
    if float(pi0_t[2]) < TARGET_A2_MIN:
        return None

    # Geometry-invariant constant-norm orthogonal {+-1}^8 feature base
    v_base = rng.choice(np.array([-1.0, 1.0]), size=8)
    c0 = rng.choice(np.array([-1.0, 1.0]), size=8)
    pairs = balanced_pm1_antipodal_pairs()
    perm = rng.permutation(len(pairs))
    u_seq = []
    for idx in perm[:32]:
        u_pos, u_neg = pairs[int(idx)]
        u_seq.append([float(x) for x in u_pos])
        u_seq.append([float(x) for x in u_neg])
    assert len(u_seq) == 64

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


def build_game_dict(base: dict, m: int) -> dict:
    """Build a t29_learn.Game JSON dict for look-alike count M."""
    assert m in M_VALUES
    ni = m + 2
    p1_idx = m + 1
    u_t = base["u_target"]
    u_o = base["u_opp"]
    v_base = [float(x) for x in base["v_base"]]
    c0 = [float(x) for x in base["c0"]]
    u_seq = base["u_seq"]

    inputs = []
    # State i=0: rare target
    id0 = [0.5 * c0[k] for k in range(8)]
    inputs.append([0.0] + v_base + id0)
    # States i=1..M: look-alikes (nested antipodal sequence)
    for i in range(m):
        ui = u_seq[i]
        idi = [0.5 * c0[k] * float(ui[k]) for k in range(8)]
        inputs.append([0.0] + v_base + idi)
    # P1 single infoset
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
        game=f"t63:seed={base['base_seed']}:M={m}",
        base_seed=int(base["base_seed"]),
        m=int(m),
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


def ce_target_np(u_target, pi0_target, pi1) -> float:
    """Conditional exploitability at target state i=0: max_a (U_target pi1)_a - pi0(0)^T U_target pi1."""
    import numpy as np

    ut = np.asarray(u_target, dtype=np.float64)
    p0 = np.asarray(pi0_target, dtype=np.float64)
    p1 = np.asarray(pi1, dtype=np.float64)
    ev = ut @ p1
    return float(ev.max() - float(p0 @ ev))


def verify_geometric_invariants(game_dict: dict) -> None:
    """Check all 6 exact geometric invariants from T63.md on a game dict."""
    import numpy as np

    x = np.asarray(game_dict["inputs"], dtype=np.float64)
    m = int(game_dict["m"])
    assert x.shape == (m + 2, FEAT_DIM), f"Bad input shape {x.shape}"

    x0 = x[0]
    id0 = x0[9:17]
    norm0_sq = float(np.dot(x0, x0))
    assert abs(norm0_sq - 10.0) < 1e-12, f"||x(0)||^2 = {norm0_sq}"

    for i in range(1, m + 1):
        xi = x[i]
        idi = xi[9:17]
        normi_sq = float(np.dot(xi, xi))
        assert abs(normi_sq - 10.0) < 1e-12, f"||x({i})||^2 = {normi_sq}"
        dot_id = float(np.dot(id0, idi))
        assert abs(dot_id) < 1e-12, f"id(0).id({i}) = {dot_id}"
        dist = float(np.linalg.norm(xi - x0))
        assert abs(dist - 2.0) < 1e-12, f"||x({i}) - x(0)|| = {dist}"
        cos_sim = float(np.dot(x0, xi) / (math.sqrt(norm0_sq) * math.sqrt(normi_sq)))
        assert abs(cos_sim - 0.80) < 1e-12, f"cos(x(0), x({i})) = {cos_sim}"

    if m in (4, 16, 64):
        mean_id = x[1 : m + 1, 9:17].mean(axis=0)
        assert float(np.max(np.abs(mean_id))) < 1e-12, f"mean_id max abs = {np.max(np.abs(mean_id))}"

    # All M+2 inputs unique
    uniq = {tuple(row.tolist()) for row in x}
    assert len(uniq) == m + 2, f"Expected {m + 2} unique inputs, got {len(uniq)}"


# ----------------------------------------------------------------------------
# Verdict & disjoint R1-R6 partition
# ----------------------------------------------------------------------------

def classify_verdict(ci_lo: float, ci_hi: float, wins: int) -> str:
    if ci_lo > BAND_HI and wins <= WINS_HURTS_MAX:
        return "MORE_HURTS"
    if ci_hi < BAND_LO and wins >= WINS_HELPS_MIN:
        return "MORE_HELPS"
    return "FLAT"


def map_combined_outcome(l1: str, l2: str, l3: str) -> dict[str, str]:
    valid = {"MORE_HURTS", "MORE_HELPS", "FLAT"}
    assert l1 in valid and l2 in valid and l3 in valid
    if {l1, l2} == {"MORE_HURTS", "MORE_HELPS"}:
        return dict(row="R3", label="MIXED / ANCHOR-DEPENDENT COUNT EFFECT")
    if (l1 == "MORE_HURTS" or l2 == "MORE_HURTS") and l1 != "MORE_HELPS" and l2 != "MORE_HELPS":
        return dict(row="R1", label="COUNT HURTS AT EQUAL PUSH")
    if (l1 == "MORE_HELPS" or l2 == "MORE_HELPS") and l1 != "MORE_HURTS" and l2 != "MORE_HURTS":
        return dict(row="R2", label="COUNT HELPS AT EQUAL PUSH")
    if l1 == "FLAT" and l2 == "FLAT" and l3 == "MORE_HURTS":
        return dict(row="R4", label="ONLY SAMPLING FRAGMENTATION HURTS")
    if l1 == "FLAT" and l2 == "FLAT" and l3 == "MORE_HELPS":
        return dict(row="R5", label="ONLY SAMPLING FRAGMENTATION HELPS")
    return dict(row="R6", label="PUSH ONLY — COUNT INVARIANT")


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
        for m in M_VALUES:
            gdict = build_game_dict(base, m)
            verify_geometric_invariants(gdict)
            unif = np.full((m + 2, ACTIONS), 1.0 / ACTIONS, dtype=np.float64)
            nc_u = nash_conv_np(gdict, unif)
            nc_unifs.append(nc_u)
            game_name = f"t63_b{base_idx}_s{base['base_seed']}_M{m}"
            json_path = out_dir / f"{game_name}.json"
            json_path.write_text(json.dumps(gdict), encoding="utf-8")
            rows.append(
                dict(
                    base_idx=base_idx,
                    base_seed=base["base_seed"],
                    m=m,
                    game_name=game_name,
                    json_path=str(json_path),
                    ni=m + 2,
                    l_leaves=9 * (m + 1),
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

def _run_one_config(task: dict) -> dict:
    """Worker: run one (base_seed, m, arm) via unmodified t94_trainer.learn."""
    import torch
    import t29_learn as L
    import t94_trainer as T

    out_path = Path(task["out_path"])
    if out_path.exists() and not task["force"]:
        return dict(status="skipped", out_path=str(out_path), wall_s=0.0)

    t0 = time.time()
    arm = ARM_BY_NAME[task["arm"]]
    seeds = list(task["seeds"])
    passes = int(task["passes"])

    parts = [
        f"kind:{arm['kind']}",
        f"width:{LOCKED_WIDTH}",
        f"noise:{arm['noise']}",
        f"games:{arm['games']}",
        f"rate:{arm['rate']}",
        f"end:{LOCKED_END}",
        f"norm:{arm['norm']}",
        f"ref:{arm['ref']}",
        f"every:{arm['every']}",
        f"alpha:{LOCKED_ALPHA}",
        f"share:{LOCKED_SHARE}",
        f"clip:{LOCKED_CLIP}",
        f"avg:{LOCKED_AVG}",
        f"avg_from:{LOCKED_AVG_FROM}",
        "touch:0",
    ]
    if arm["decay"] is not None:
        parts.append(f"decay:{arm['decay']}")
    _, o = T.options(f"{arm['name']}=" + ",".join(parts))

    game = L.Game(task["json_path"])
    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    keep_at = tuple(t for t in KEEP_CKPTS if t <= passes)
    if passes not in keep_at:
        keep_at = tuple(sorted(set(keep_at) | {passes}))

    _, _, _, exact = T.run(game, alpha=o["alpha"], every=o["every"], passes=passes, keep=set(marks))
    mixed = T.mixed_infosets(game, exact[marks[-1]])

    keep = {}
    kept_avg = {}
    rows, final_pol = T.learn(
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
        m=task["m"],
        arm=arm["name"],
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
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    passes = int(args.passes)
    workers = int(args.workers)

    tasks = []
    for row in manifest_rows:
        m = int(row["m"])
        for arm in ARMS:
            if m not in arm["m_values"]:
                continue
            out_path = out_dir / f"{row['game_name']}__{arm['name']}.json"
            tasks.append(
                dict(
                    base_idx=int(row["base_idx"]),
                    base_seed=int(row["base_seed"]),
                    m=m,
                    arm=arm["name"],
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
            print(f"  [{i}/{len(tasks)}] {task['game_name']} {task['arm']} -> {res['status']} ({res['wall_s']:.2f}s)", flush=True)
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
                print(f"  [{i}/{len(tasks)}] {task['game_name']} {task['arm']} -> {res['status']} ({res['wall_s']:.2f}s)", flush=True)

    print(f"[train] finished: done={done}, skipped={skipped}, wall={time.time() - t0:.2f}s", flush=True)


# ----------------------------------------------------------------------------
# Subcommand: read (cfr-lab venv)
# ----------------------------------------------------------------------------

def cmd_read(args) -> None:
    import numpy as np

    runs_dir = Path(args.runs_dir)
    main_manifest = list(csv.DictReader(open(args.main_manifest, encoding="utf-8")))
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # Load game dicts and check nc_uniform invariance
    games_by_key: dict[tuple[int, int], dict] = {}
    base_seeds = sorted({int(r["base_seed"]) for r in main_manifest})
    base_idx_map = {int(r["base_seed"]): int(r["base_idx"]) for r in main_manifest}
    for row in main_manifest:
        bs, m = int(row["base_seed"]), int(row["m"])
        gdict = json.loads(Path(row["json_path"]).read_text(encoding="utf-8"))
        games_by_key[(bs, m)] = gdict

    for bs in base_seeds:
        ncs = [nash_conv_np(games_by_key[(bs, m)], np.full((m + 2, ACTIONS), 1.0 / ACTIONS)) for m in M_VALUES]
        assert max(ncs) - min(ncs) <= NC_UNIF_TOL, f"Base {bs} nc_uniform mismatch"

    game_rows = []
    # nested[arm][m][base_seed] = metrics dict
    nested: dict[str, dict[int, dict[int, dict]]] = {a["name"]: {m: {} for m in a["m_values"]} for a in ARMS}

    for bs in base_seeds:
        bidx = base_idx_map[bs]
        for arm in ARMS:
            for m in arm["m_values"]:
                gname = f"t63_b{bidx}_s{bs}_M{m}"
                fpath = runs_dir / f"{gname}__{arm['name']}.json"
                if not fpath.exists():
                    raise FileNotFoundError(f"Missing run output: {fpath}")
                rec = json.loads(fpath.read_text(encoding="utf-8"))
                gdict = games_by_key[(bs, m)]
                u_t = np.asarray(gdict["u_target"], dtype=np.float64)
                p_final = str(rec["passes"])
                pols_avg = np.asarray(rec["policies_avg"][p_final], dtype=np.float64)
                pols_last = np.asarray(rec["policies_last"][p_final], dtype=np.float64)
                r_count = pols_avg.shape[0]

                ce_avg_list, ce_last_list = [], []
                nc_avg_list, nc_last_list = [], []
                p_opt_avg_list, p_opt_last_list = [], []
                dropped_avg_list = []

                for r in range(r_count):
                    pa = pols_avg[r]
                    pl = pols_last[r]
                    ce_avg_list.append(ce_target_np(u_t, pa[0], pa[m + 1]))
                    ce_last_list.append(ce_target_np(u_t, pl[0], pl[m + 1]))
                    nc_avg_list.append(nash_conv_np(gdict, pa))
                    nc_last_list.append(nash_conv_np(gdict, pl))
                    p_opt_avg_list.append(float(pa[0, 2]))
                    p_opt_last_list.append(float(pl[0, 2]))
                    dropped_avg_list.append(1.0 if float(pa[0, 2]) < DROP_THRESHOLD else 0.0)

                    game_rows.append(
                        dict(
                            base_idx=bidx,
                            base_seed=bs,
                            m=m,
                            arm=arm["name"],
                            train_seed=rec["seeds"][r],
                            passes=rec["passes"],
                            ce_target_ema=f"{ce_avg_list[-1]:.12e}",
                            ce_target_last=f"{ce_last_list[-1]:.12e}",
                            nash_conv_ema=f"{nc_avg_list[-1]:.12e}",
                            nash_conv_last=f"{nc_last_list[-1]:.12e}",
                            pi_target_a2_ema=f"{p_opt_avg_list[-1]:.12e}",
                            pi_target_a2_last=f"{p_opt_last_list[-1]:.12e}",
                            dropped_ema=int(dropped_avg_list[-1]),
                            wall_s=f"{rec['wall_s']:.3f}",
                        )
                    )

                def gm(vals, fl=FLOOR_PRIMARY):
                    return float(math.exp(np.mean(np.log(np.maximum(vals, fl)))))

                nested[arm["name"]][m][bs] = dict(
                    ce_ema_gm=gm(ce_avg_list, FLOOR_PRIMARY),
                    ce_ema_gm_f9=gm(ce_avg_list, FLOOR_SENS),
                    ce_ema_arith=float(np.mean(ce_avg_list)),
                    ce_last_gm=gm(ce_last_list, FLOOR_PRIMARY),
                    nc_ema_gm=gm(nc_avg_list, FLOOR_PRIMARY),
                    nc_last_gm=gm(nc_last_list, FLOOR_PRIMARY),
                    p_opt_ema_mean=float(np.mean(p_opt_avg_list)),
                    p_opt_last_mean=float(np.mean(p_opt_last_list)),
                    drop_rate_ema=float(np.mean(dropped_avg_list)),
                )

    # Write games CSV
    games_csv = Path(f"{out_prefix}-games.csv")
    with open(games_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(game_rows[0].keys()))
        w.writeheader()
        w.writerows(game_rows)

    # Primary contrasts L1, L2, L3 + floor/arith/nc sensitivity
    contrasts = {}
    summary_rows = []
    for cid, arm_name in (("L1", "net_every100"), ("L2", "net_ema99"), ("L3", "net_noisy_ema99")):
        v64 = [nested[arm_name][64][bs]["ce_ema_gm"] for bs in base_seeds]
        v1 = [nested[arm_name][1][bs]["ce_ema_gm"] for bs in base_seeds]
        st = paired_log_ratio_stats(v64, v1, FLOOR_PRIMARY)

        v64_f9 = [nested[arm_name][64][bs]["ce_ema_gm_f9"] for bs in base_seeds]
        v1_f9 = [nested[arm_name][1][bs]["ce_ema_gm_f9"] for bs in base_seeds]
        st_f9 = paired_log_ratio_stats(v64_f9, v1_f9, FLOOR_SENS)

        v64_ar = [nested[arm_name][64][bs]["ce_ema_arith"] for bs in base_seeds]
        v1_ar = [nested[arm_name][1][bs]["ce_ema_arith"] for bs in base_seeds]
        st_ar = paired_log_ratio_stats(v64_ar, v1_ar, FLOOR_PRIMARY)

        nc64 = [nested[arm_name][64][bs]["nc_ema_gm"] for bs in base_seeds]
        nc1 = [nested[arm_name][1][bs]["nc_ema_gm"] for bs in base_seeds]
        st_nc = paired_log_ratio_stats(nc64, nc1, FLOOR_PRIMARY)

        contrasts[cid] = dict(
            arm=arm_name,
            comparison="M=64 / M=1",
            primary_ce_target_ema=st,
            sens_floor_1e9=st_f9,
            sens_arith_mean=st_ar,
            secondary_nash_conv_ema=st_nc,
        )
        summary_rows.append(
            dict(
                contrast=cid,
                arm=arm_name,
                metric="ce_target_ema",
                ratio_gm=f"{st['geo_mean_ratio']:.6f}",
                ci_lo=f"{st['ci_lo']:.6f}",
                ci_hi=f"{st['ci_hi']:.6f}",
                wins_64_lt_1=f"{st['wins']}/{st['n']}",
                p_two_sided=f"{st['p_two_sided']:.6e}",
                verdict=st["verdict"],
            )
        )

    combined = map_combined_outcome(
        contrasts["L1"]["primary_ce_target_ema"]["verdict"],
        contrasts["L2"]["primary_ce_target_ema"]["verdict"],
        contrasts["L3"]["primary_ce_target_ema"]["verdict"],
    )

    # Table invariance control (M=64 / M=1)
    t64 = [nested["table_ctrl"][64][bs]["ce_ema_gm"] for bs in base_seeds]
    t1 = [nested["table_ctrl"][1][bs]["ce_ema_gm"] for bs in base_seeds]
    table_check = paired_log_ratio_stats(t64, t1, FLOOR_PRIMARY)
    tnc64 = [nested["table_ctrl"][64][bs]["nc_ema_gm"] for bs in base_seeds]
    tnc1 = [nested["table_ctrl"][1][bs]["nc_ema_gm"] for bs in base_seeds]
    table_nc_check = paired_log_ratio_stats(tnc64, tnc1, FLOOR_PRIMARY)
    summary_rows.append(
        dict(
            contrast="TABLE_CTRL",
            arm="table_ctrl",
            metric="ce_target_ema",
            ratio_gm=f"{table_check['geo_mean_ratio']:.6f}",
            ci_lo=f"{table_check['ci_lo']:.6f}",
            ci_hi=f"{table_check['ci_hi']:.6f}",
            wins_64_lt_1=f"{table_check['wins']}/{table_check['n']}",
            p_two_sided=f"{table_check['p_two_sided']:.6e}",
            verdict="INVARIANT" if abs(table_check["geo_mean_ratio"] - 1.0) < 1e-2 else "DRIFT",
        )
    )

    # Anchor ratio: net_ema99 / net_every100 across M
    ema_vs_every100 = {}
    for m in M_VALUES:
        va = [nested["net_ema99"][m][bs]["ce_ema_gm"] for bs in base_seeds]
        vb = [nested["net_every100"][m][bs]["ce_ema_gm"] for bs in base_seeds]
        ema_vs_every100[str(m)] = paired_log_ratio_stats(va, vb, FLOOR_PRIMARY)

    # Full curve across M
    curve = {}
    for arm in ARMS:
        curve[arm["name"]] = {}
        for m in arm["m_values"]:
            ces = [nested[arm["name"]][m][bs]["ce_ema_gm"] for bs in base_seeds]
            ncs = [nested[arm["name"]][m][bs]["nc_ema_gm"] for bs in base_seeds]
            pos = [nested[arm["name"]][m][bs]["p_opt_ema_mean"] for bs in base_seeds]
            drs = [nested[arm["name"]][m][bs]["drop_rate_ema"] for bs in base_seeds]
            curve[arm["name"]][str(m)] = dict(
                ce_target_ema_gm=float(math.exp(np.mean(np.log(np.maximum(ces, FLOOR_PRIMARY))))),
                ce_target_ema_median=float(np.median(ces)),
                nash_conv_ema_gm=float(math.exp(np.mean(np.log(np.maximum(ncs, FLOOR_PRIMARY))))),
                pi_target_a2_ema_mean=float(np.mean(pos)),
                drop_rate_ema_mean=float(np.mean(drs)),
            )

    summary_csv = Path(f"{out_prefix}-summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary_json = Path(f"{out_prefix}-summary.json")
    out_obj = dict(
        topic="T63",
        n_bases=len(base_seeds),
        base_seeds=base_seeds,
        primary_metric="ce_target(passive_ema, t=600)",
        band=dict(lo=BAND_LO, hi=BAND_HI, wins_hurts_max=WINS_HURTS_MAX, wins_helps_min=WINS_HELPS_MIN),
        floor_primary=FLOOR_PRIMARY,
        floor_sens=FLOOR_SENS,
        contrasts=contrasts,
        combined_outcome=combined,
        table_ctrl_ce_target=table_check,
        table_ctrl_nash_conv=table_nc_check,
        ema99_vs_every100_by_m=ema_vs_every100,
        curve=curve,
    )
    summary_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    # Console summary
    print(f"[read] n={len(base_seeds)} bases -> {games_csv}, {summary_csv}, {summary_json}")
    for cid in ("L1", "L2", "L3"):
        st = contrasts[cid]["primary_ce_target_ema"]
        print(
            f"  {cid} ({contrasts[cid]['arm']:16s} M=64/M=1): GM={st['geo_mean_ratio']:.4f} "
            f"[{st['ci_lo']:.4f}, {st['ci_hi']:.4f}] wins={st['wins']}/{st['n']} "
            f"p={st['p_two_sided']:.3e} -> {st['verdict']}"
        )
    print(f"  Combined: {combined['row']} ({combined['label']})")
    print(
        f"  table_ctrl M=64/M=1: ce_target GM={table_check['geo_mean_ratio']:.6f} "
        f"[{table_check['ci_lo']:.6f}, {table_check['ci_hi']:.6f}], "
        f"nc GM={table_nc_check['geo_mean_ratio']:.6f}"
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
    pr.add_argument("--trial-manifest", default=None)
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
