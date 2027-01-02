"""Topic T66: First Learnable Per-Pass Sparse Context Game (94% Unvisited/Pass, C=2,048 Contexts).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file. Every arm runs directly via unmodified t94_trainer.learn with touch=1.

Subcommands:
  - select:    generate & verify C=2,048 smooth-feature sparse context games (cfr-lab venv)
  - calibrate: calibrate table_every100 LR in {0.003333, 0.03, 0.10} on trial game (t29-torch venv)
  - train:     run all 4 arms via unmodified t94_trainer.learn with touch=1 (t29-torch venv)
  - read:      independent float64 parity checks, df=7 paired 95% t-CIs, G_learn,
               P0/P1/P2 verdicts, disjoint R0 + R1-R6 partition, secondaries (cfr-lab venv)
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
HOME = Path("F:/claude-hdd-scratch/theory/t66")

# Game constants
C_CONTEXTS = 2048
NI = 2 * C_CONTEXTS
ACTIONS = 3
L_LEAVES = C_CONTEXTS * ACTIONS * ACTIONS
FEAT_DIM = 9  # [player_bit (1)] + z(c) (8)
N_SIGNAL = 4
N_TOTAL_Z = 8
EXPECTED_RANGE = 2.0
DEFAULT_BETA = 2.0

# Selection thresholds (T66.md)
U0_INTERIOR_MIN = 0.15
NC_UNIFORM_MIN = 0.08
NC_CONST_BEST_MIN = 0.08
MEAN_TV_MIN = 0.10
RANGE_TOL = 1e-12
REACH_TOL = 1e-12

# Seed reservations (topics/theory/used-games.md)
MAIN_SEED_START = 1248000
MAIN_SEED_MAX = 1248399
MAIN_COUNT = 8
TRIAL_SEED_START = 1248900
TRIAL_SEED_MAX = 1248999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1248801, 1248802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"
DEFAULT_CALIBRATION_JSON = HOME / "trial" / "calibration.json"

# Shared locked hyperparameters
LOCKED_PASSES = 600
LOCKED_GAMES = 128
LOCKED_NOISE = 1
LOCKED_TOUCH = 1
LOCKED_ALPHA = 0.10
LOCKED_END = 0.1
LOCKED_CLIP = 0.2
LOCKED_NORM = 1.0
LOCKED_AVG = 0.99
LOCKED_AVG_FROM = 200
LOCKED_ROUNDS = 2
LOCKED_WIDTH = 64
LOCKED_NET_RATE = 0.001
TABLE_LR_GRID = (0.003333, 0.03, 0.10)

SAVE_CKPTS = (200, 300, 400, 500, 600)
MIX_CKPTS = (300, 400, 500, 600)

FLOOR_PRIMARY = 1e-9
FLOOR_SENS = 1e-12
LOW_MASS_THRESH = 1e-3

BAND_LO = 0.85
BAND_HI = 1.15
WINS_HELPS_MIN = 6
WINS_HURTS_MAX = 2
LEARN_FRAC_MAX = 0.50
LEARN_GAMES_MIN = 7


def build_arms(table_rate: float) -> tuple[dict, ...]:
    return (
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


MANIFEST_COLS = [
    "base_idx",
    "base_seed",
    "beta",
    "game_name",
    "json_path",
    "c_contexts",
    "ni",
    "l_leaves",
    "payoff_range",
    "reach_uniform_sum",
    "u0_min_ne_prob",
    "nc_uniform",
    "nc_const_best",
    "mean_tv",
    "unique_inputs",
]


# ----------------------------------------------------------------------------
# Pure-numpy/scipy game construction, 3x3 LP solver, and metric helpers
# ----------------------------------------------------------------------------

def solve_3x3_ne(mat):
    """Exact zero-sum 3x3 matrix game NE via HiGHS LP.

    Returns (pi0[3], pi1[3], val, nc_check).
    """
    import numpy as np
    from scipy.optimize import linprog

    a = np.asarray(mat, dtype=np.float64)
    assert a.shape == (3, 3)

    # P0 maximin: max v s.t. a^T x >= v, sum(x) = 1, x >= 0
    c0 = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    a_ub0 = np.hstack([-a.T, np.ones((3, 1), dtype=np.float64)])
    b_ub0 = np.zeros(3, dtype=np.float64)
    a_eq0 = np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    b_eq0 = np.array([1.0], dtype=np.float64)
    bounds0 = [(0.0, None)] * 3 + [(None, None)]
    r0 = linprog(c0, A_ub=a_ub0, b_ub=b_ub0, A_eq=a_eq0, b_eq=b_eq0, bounds=bounds0, method="highs")
    if not r0.success:
        raise RuntimeError(f"P0 LP failed: {r0.message}")
    pi0 = np.maximum(r0.x[:3], 0.0)
    pi0 /= pi0.sum()
    v0 = float(r0.x[3])

    # P1 minimax: min w s.t. a y <= w, sum(y) = 1, y >= 0
    c1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    a_ub1 = np.hstack([a, -np.ones((3, 1), dtype=np.float64)])
    b_ub1 = np.zeros(3, dtype=np.float64)
    a_eq1 = np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    b_eq1 = np.array([1.0], dtype=np.float64)
    bounds1 = [(0.0, None)] * 3 + [(None, None)]
    r1 = linprog(c1, A_ub=a_ub1, b_ub=b_ub1, A_eq=a_eq1, b_eq=b_eq1, bounds=bounds1, method="highs")
    if not r1.success:
        raise RuntimeError(f"P1 LP failed: {r1.message}")
    pi1 = np.maximum(r1.x[:3], 0.0)
    pi1 /= pi1.sum()
    v1 = float(r1.x[3])

    assert abs(v0 - v1) < 1e-8, f"LP duality gap {abs(v0 - v1)}"
    ev0 = a @ pi1
    ev1 = pi0 @ a
    nc = 0.5 * (float(ev0.max()) - float(ev1.min()))
    return pi0, pi1, 0.5 * (v0 + v1), float(nc)


def nash_conv_np(game_dict: dict, policy) -> float:
    """Independent float64 numpy NashConv (over payoff range 2.0) for contextual 3x3 game."""
    import numpy as np

    c = int(game_dict["c_contexts"])
    pol = np.asarray(policy, dtype=np.float64)
    assert pol.shape == (2 * c, ACTIONS), f"Bad policy shape {pol.shape}"
    mats = np.asarray(game_dict["value"], dtype=np.float64).reshape(c, ACTIONS, ACTIONS)
    pi0 = pol[:c]       # (C, 3)
    pi1 = pol[c:]       # (C, 3)
    # ev0[c, a0] = sum_a1 mats[c, a0, a1] * pi1[c, a1]
    ev0 = np.einsum("cij,cj->ci", mats, pi1)
    # ev1[c, a1] = sum_a0 pi0[c, a0] * mats[c, a0, a1]
    ev1 = np.einsum("ci,cij->cj", pi0, mats)
    br0 = ev0.max(axis=1)
    br1 = ev1.min(axis=1)
    return float(0.5 * np.mean(br0 - br1))


def policy_entropy_mean(policy) -> float:
    import numpy as np

    p = np.asarray(policy, dtype=np.float64)
    p_safe = np.maximum(p, 1e-300)
    return float((-p * np.log(p_safe)).sum(axis=1).mean())


def low_mass_rate(policy, thresh: float = LOW_MASS_THRESH) -> float:
    import numpy as np

    p = np.asarray(policy, dtype=np.float64)
    return float(np.mean(p < thresh))


def try_sample_game(seed: int, beta: float = DEFAULT_BETA) -> tuple[dict | None, dict]:
    """Deterministically generate and test a candidate C=2,048 smooth-feature sparse context game.

    Returns (game_dict_or_None, stats_dict).
    """
    import numpy as np

    rng = np.random.default_rng(seed)

    # 1. Context vectors z(c) in S^7 (norm 1)
    z_raw = rng.standard_normal((C_CONTEXTS, N_TOTAL_Z))
    norms = np.linalg.norm(z_raw, axis=1, keepdims=True)
    z = z_raw / norms

    # 2. Base payoff matrix U_0 = U_rps + 0.25 * G_0
    u_rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64)
    g0 = rng.standard_normal((ACTIONS, ACTIONS))
    u0 = u_rps + 0.25 * g0

    # Check U_0 strictly interior NE >= 0.15
    u0_pi0, u0_pi1, _, u0_nc = solve_3x3_ne(u0)
    u0_min_prob = float(min(u0_pi0.min(), u0_pi1.min()))
    if u0_min_prob < U0_INTERIOR_MIN or u0_nc > 1e-9:
        return None, dict(seed=seed, reason="u0_interior", u0_min_prob=u0_min_prob)

    # 3. Signal matrices W_1..W_4 Frobenius-normalized
    w_list = []
    for _ in range(N_SIGNAL):
        w = rng.standard_normal((ACTIONS, ACTIONS))
        w = w / np.linalg.norm(w, ord="fro")
        w_list.append(w)
    w_arr = np.stack(w_list, axis=0)  # (4, 3, 3)

    # 4. Raw payoff tensor U_raw(c) = U_0 + beta * sum_{k=1}^4 z_k(c) * W_k
    u_raw = u0[None, :, :] + beta * np.einsum("ck,kij->cij", z[:, :N_SIGNAL], w_arr)
    vmin = float(u_raw.min())
    vmax = float(u_raw.max())
    if vmax <= vmin:
        return None, dict(seed=seed, reason="degenerate_range")
    u_scaled = 2.0 * (u_raw - vmin) / (vmax - vmin) - 1.0
    payoff_range = float(u_scaled.max() - u_scaled.min())

    # 5. Build inputs and check uniqueness
    z_list = z.tolist()
    inputs = [[0.0] + row for row in z_list] + [[1.0] + row for row in z_list]
    unique_inputs = len({tuple(row) for row in inputs})
    if unique_inputs != NI:
        return None, dict(seed=seed, reason="duplicate_inputs", unique_inputs=unique_inputs)

    # 6. Build chance, value, own
    p_c = 1.0 / float(C_CONTEXTS)
    chance = [p_c] * L_LEAVES
    value = u_scaled.reshape(-1).tolist()
    own = []
    for c in range(C_CONTEXTS):
        p1_idx = C_CONTEXTS + c
        for a0 in range(ACTIONS):
            s0 = c * ACTIONS + a0
            for a1 in range(ACTIONS):
                s1 = p1_idx * ACTIONS + a1
                own.append([[s0], [s1]])

    game_dict = dict(
        game=f"t66:seed={seed}:C={C_CONTEXTS}:beta={beta}",
        base_seed=int(seed),
        beta=float(beta),
        c_contexts=C_CONTEXTS,
        actions=ACTIONS,
        player=[0] * C_CONTEXTS + [1] * C_CONTEXTS,
        legal=[[0, 1, 2]] * NI,
        before=[-1] * NI,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
    )

    # 7. Selection metrics
    unif = np.full((NI, ACTIONS), 1.0 / ACTIONS, dtype=np.float64)
    nc_uniform = nash_conv_np(game_dict, unif)
    if nc_uniform < NC_UNIFORM_MIN:
        return None, dict(seed=seed, reason="nc_uniform", nc_uniform=nc_uniform)

    u_mean = u_scaled.mean(axis=0)
    mean_pi0, mean_pi1, _, _ = solve_3x3_ne(u_mean)
    const_pol = np.vstack([
        np.tile(mean_pi0[None, :], (C_CONTEXTS, 1)),
        np.tile(mean_pi1[None, :], (C_CONTEXTS, 1)),
    ])
    nc_const_best = nash_conv_np(game_dict, const_pol)
    if nc_const_best < NC_CONST_BEST_MIN:
        return None, dict(seed=seed, reason="nc_const_best", nc_const_best=nc_const_best)

    # Exact per-context 3x3 LP for equilibrium diversity
    pi0_all = np.zeros((C_CONTEXTS, ACTIONS), dtype=np.float64)
    pi1_all = np.zeros((C_CONTEXTS, ACTIONS), dtype=np.float64)
    for c in range(C_CONTEXTS):
        p0_c, p1_c, _, _ = solve_3x3_ne(u_scaled[c])
        pi0_all[c] = p0_c
        pi1_all[c] = p1_c
    pi0_bar = pi0_all.mean(axis=0)
    pi1_bar = pi1_all.mean(axis=0)
    tv0 = 0.5 * np.abs(pi0_all - pi0_bar[None, :]).sum(axis=1)
    tv1 = 0.5 * np.abs(pi1_all - pi1_bar[None, :]).sum(axis=1)
    mean_tv = float(0.5 * (tv0 + tv1).mean())
    if mean_tv < MEAN_TV_MIN:
        return None, dict(seed=seed, reason="mean_tv", mean_tv=mean_tv)

    reach_sum = float(sum(chance) / (ACTIONS * ACTIONS))
    assert abs(payoff_range - EXPECTED_RANGE) < RANGE_TOL
    assert abs(reach_sum - 1.0) < REACH_TOL

    stats = dict(
        seed=int(seed),
        beta=float(beta),
        payoff_range=payoff_range,
        reach_uniform_sum=reach_sum,
        u0_min_ne_prob=u0_min_prob,
        nc_uniform=nc_uniform,
        nc_const_best=nc_const_best,
        mean_tv=mean_tv,
        unique_inputs=unique_inputs,
    )
    return game_dict, stats


# ----------------------------------------------------------------------------
# Verdicts, G_learn, and exact disjoint R0 + R1-R6 partition
# ----------------------------------------------------------------------------

def classify_verdict(ci_lo: float, ci_hi: float, wins: int) -> str:
    if ci_hi < BAND_LO and wins >= WINS_HELPS_MIN:
        return "HELPS"
    if ci_lo > BAND_HI and wins <= WINS_HURTS_MAX:
        return "HURTS"
    return "UNDECIDED"


def map_combined_outcome(g_learn: bool, p1: str, p2: str) -> dict[str, str]:
    valid = {"HELPS", "HURTS", "UNDECIDED"}
    assert p1 in valid and p2 in valid
    if not g_learn:
        return dict(row="R0", label="GATE FAILED")
    if p1 == "HELPS" and p2 == "HURTS":
        return dict(row="R1", label="EMA99 HELPS, S05 BEATS S01")
    if p1 == "HELPS" and p2 != "HURTS":
        return dict(row="R2", label="EMA99 HELPS, S01 HELPS OR FLAT")
    if p1 == "UNDECIDED" and p2 == "HURTS":
        return dict(row="R3", label="EMA99 FLAT, S05 BEATS S01")
    if p1 == "UNDECIDED" and p2 == "HELPS":
        return dict(row="R4", label="EMA99 FLAT, S01 HELPS")
    if p1 == "HURTS":
        return dict(row="R5", label="EMA99 HURTS")
    return dict(row="R6", label="ALL FLAT")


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


# ----------------------------------------------------------------------------
# Subcommand: select (cfr-lab venv)
# ----------------------------------------------------------------------------

def cmd_select(args) -> None:
    if args.mode == "trial":
        seed_start, seed_max, need = TRIAL_SEED_START, TRIAL_SEED_MAX, TRIAL_COUNT
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_TRIAL_DIR
        manifest_path = Path(args.manifest) if args.manifest else DEFAULT_TRIAL_MANIFEST
    else:
        seed_start, seed_max, need = MAIN_SEED_START, MAIN_SEED_MAX, MAIN_COUNT
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_MAIN_DIR
        manifest_path = Path(args.manifest) if args.manifest else DEFAULT_MAIN_MANIFEST

    beta = float(args.beta)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = []
    scanned = 0
    rejects: dict[str, int] = {}
    for s in range(seed_start, seed_max + 1):
        scanned += 1
        gdict, st = try_sample_game(s, beta=beta)
        if gdict is None:
            r = st.get("reason", "unknown")
            rejects[r] = rejects.get(r, 0) + 1
            continue
        accepted.append((gdict, st))
        if len(accepted) >= need:
            break

    if len(accepted) < need:
        raise RuntimeError(
            f"Found only {len(accepted)}/{need} accepted seeds in [{seed_start}, {seed_max}] "
            f"(beta={beta}, rejects={rejects})"
        )

    rows = []
    for base_idx, (gdict, st) in enumerate(accepted):
        game_name = f"t66_g{base_idx}_s{st['seed']}"
        json_path = out_dir / f"{game_name}.json"
        json_path.write_text(json.dumps(gdict), encoding="utf-8")
        rows.append(
            dict(
                base_idx=base_idx,
                base_seed=st["seed"],
                beta=f"{st['beta']:.6f}",
                game_name=game_name,
                json_path=str(json_path),
                c_contexts=C_CONTEXTS,
                ni=NI,
                l_leaves=L_LEAVES,
                payoff_range=f"{st['payoff_range']:.12f}",
                reach_uniform_sum=f"{st['reach_uniform_sum']:.12f}",
                u0_min_ne_prob=f"{st['u0_min_ne_prob']:.6f}",
                nc_uniform=f"{st['nc_uniform']:.12f}",
                nc_const_best=f"{st['nc_const_best']:.12f}",
                mean_tv=f"{st['mean_tv']:.6f}",
                unique_inputs=st["unique_inputs"],
            )
        )

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)

    print(f"[select:{args.mode}] scanned={scanned}, accepted={len(accepted)}, rejects={rejects}, beta={beta}")
    for r in rows:
        print(
            f"  {r['game_name']} range={r['payoff_range']} reach={r['reach_uniform_sum']} "
            f"u0_min={r['u0_min_ne_prob']} nc_unif={r['nc_uniform']} nc_const={r['nc_const_best']} "
            f"mean_tv={r['mean_tv']} uniq={r['unique_inputs']}"
        )
    print(f"[select:{args.mode}] wrote {manifest_path}")


# ----------------------------------------------------------------------------
# Training worker via unmodified t94_trainer.learn (t29-torch venv)
# ----------------------------------------------------------------------------

def _run_one_task(task: dict) -> dict:
    """Worker: run one (game, arm) config via unmodified t94_trainer.learn with touch=1."""
    import t29_learn as L
    import t94_trainer as T

    out_path = Path(task["out_path"])
    if out_path.exists() and not task["force"]:
        return dict(status="skipped", out_path=str(out_path), wall_s=0.0, core_s=0.0)

    t_wall0 = time.time()
    t_cpu0 = time.process_time()
    arm = task["arm_cfg"]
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

    game = L.Game(task["json_path"])
    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    if not marks:
        marks = [passes]
    keep_at = tuple(t for t in SAVE_CKPTS if t <= passes)
    if passes not in keep_at:
        keep_at = tuple(sorted(set(keep_at) | {passes}))

    # Dummy/exact reference policies matching t94_trainer.learn signature.
    # For ref != "exact", exact_policies is only read in diagnostic logging columns.
    _, _, _, exact = T.run(game, alpha=o["alpha"], every=o["every"], passes=passes, keep=set(marks))
    mixed = T.mixed_infosets(game, exact[marks[-1]])

    keep = {}
    kept_avg = {}
    rows, _ = T.learn(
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

    # Extract per-seed EMA and raw curves on the t % 7 == 0 or t % 100 == 0 grid
    curve_by_seed: dict[str, list[dict]] = {str(s): [] for s in seeds}
    for r in rows:
        # r = (seed, t, level, exact_at_mixed, exact_at_others, off_mixed, off_others, norm_bites, moved20, spread, step_mixed, average)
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
        wall_s=wall_s,
        core_s=core_s,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(out_path)
    return dict(status="done", out_path=str(out_path), wall_s=wall_s, core_s=core_s)


def _summarize_record_quick(payload: dict) -> dict:
    """Compute quick trial summary metrics from a training payload (using trainer's float64 curve)."""
    seeds = [str(s) for s in payload["seeds"]]
    p_final = int(payload["passes"])
    ema_t_final, raw_t_final, best_ema, best_t = [], [], [], []
    for s in seeds:
        c = payload["curve_by_seed"][s]
        final_pt = [pt for pt in c if pt["t"] == p_final]
        if final_pt:
            ema_t_final.append(final_pt[0]["ema_nc"])
            raw_t_final.append(final_pt[0]["raw_nc"])
        grid = [pt for pt in c if pt["t"] >= LOCKED_AVG_FROM and pt["ema_nc"] is not None]
        if grid:
            best_pt = min(grid, key=lambda pt: pt["ema_nc"])
            best_ema.append(best_pt["ema_nc"])
            best_t.append(best_pt["t"])

    def gm(vals):
        return float(math.exp(sum(math.log(max(v, FLOOR_PRIMARY)) for v in vals) / len(vals)))

    return dict(
        ema_t600_gm=gm(ema_t_final) if ema_t_final else None,
        raw_t600_gm=gm(raw_t_final) if raw_t_final else None,
        best_ema_nc_gm=gm(best_ema) if best_ema else None,
        best_t_list=best_t,
        ema_t600_by_seed=ema_t_final,
        best_ema_nc_by_seed=best_ema,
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
        out_path = out_dir / f"{row['game_name']}__{arm_cfg['name']}.json"
        tasks.append(
            dict(
                base_idx=int(row["base_idx"]),
                base_seed=int(row["base_seed"]),
                arm_cfg=arm_cfg,
                game_name=row["game_name"],
                json_path=row["json_path"],
                seeds=seeds,
                passes=passes,
                out_path=str(out_path),
                force=bool(args.force),
            )
        )

    t0 = time.time()
    print(f"[calibrate] {len(tasks)} table LR tasks on {row['game_name']}, passes={passes}, seeds={seeds}, workers={workers}", flush=True)
    if workers <= 1:
        for i, task in enumerate(tasks, 1):
            res = _run_one_task(task)
            print(f"  [{i}/{len(tasks)}] {task['arm_cfg']['name']} -> {res['status']} wall={res['wall_s']:.2f}s core={res['core_s']:.2f}s", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one_task, t): t for t in tasks}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                task = futs[fut]
                res = fut.result()
                print(f"  [{i}/{len(tasks)}] {task['arm_cfg']['name']} -> {res['status']} wall={res['wall_s']:.2f}s core={res['core_s']:.2f}s", flush=True)

    results = []
    for task in tasks:
        payload = json.loads(Path(task["out_path"]).read_text(encoding="utf-8"))
        q = _summarize_record_quick(payload)
        results.append(dict(rate=task["arm_cfg"]["rate"], name=task["arm_cfg"]["name"], **q))

    best = min(results, key=lambda r: r["ema_t600_gm"])
    cal_payload = dict(
        game_name=row["game_name"],
        base_seed=int(row["base_seed"]),
        nc_uniform=float(row["nc_uniform"]),
        nc_const_best=float(row["nc_const_best"]),
        passes=passes,
        seeds=seeds,
        grid=list(TABLE_LR_GRID),
        results=results,
        selected_table_rate=best["rate"],
        wall_total_s=time.time() - t0,
    )
    cal_json.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    print(f"[calibrate] wall={cal_payload['wall_total_s']:.2f}s selected_table_rate={best['rate']}")
    for r in results:
        print(f"  rate={r['rate']:<8g} ema_t600_gm={r['ema_t600_gm']:.6f} best_ema_nc_gm={r['best_ema_nc_gm']:.6f} wall={r['wall_s']:.2f}s")
    print(f"[calibrate] wrote {cal_json}")


# ----------------------------------------------------------------------------
# Subcommand: train (t29-torch venv)
# ----------------------------------------------------------------------------

def cmd_train(args) -> None:
    manifest_rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    passes = int(args.passes)
    workers = int(args.workers)

    if args.table_rate is not None:
        table_rate = float(args.table_rate)
    elif Path(args.calibration_json).exists():
        cal = json.loads(Path(args.calibration_json).read_text(encoding="utf-8"))
        table_rate = float(cal["selected_table_rate"])
    else:
        raise FileNotFoundError(
            f"Neither --table-rate nor calibration JSON {args.calibration_json} found."
        )

    arms = build_arms(table_rate)
    tasks = []
    for row in manifest_rows:
        for arm in arms:
            out_path = out_dir / f"{row['game_name']}__{arm['name']}.json"
            tasks.append(
                dict(
                    base_idx=int(row["base_idx"]),
                    base_seed=int(row["base_seed"]),
                    arm_cfg=arm,
                    game_name=row["game_name"],
                    json_path=row["json_path"],
                    seeds=seeds,
                    passes=passes,
                    out_path=str(out_path),
                    force=bool(args.force),
                )
            )

    t0 = time.time()
    print(f"[train] {len(tasks)} tasks, table_rate={table_rate}, passes={passes}, seeds={seeds}, workers={workers}", flush=True)
    done = skipped = 0
    total_core = 0.0
    if workers <= 1:
        for i, task in enumerate(tasks, 1):
            res = _run_one_task(task)
            total_core += res["core_s"]
            if res["status"] == "skipped":
                skipped += 1
            else:
                done += 1
            print(f"  [{i}/{len(tasks)}] {task['game_name']} {task['arm_cfg']['name']} -> {res['status']} wall={res['wall_s']:.2f}s core={res['core_s']:.2f}s", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one_task, t): t for t in tasks}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                task = futs[fut]
                res = fut.result()
                total_core += res["core_s"]
                if res["status"] == "skipped":
                    skipped += 1
                else:
                    done += 1
                print(f"  [{i}/{len(tasks)}] {task['game_name']} {task['arm_cfg']['name']} -> {res['status']} wall={res['wall_s']:.2f}s core={res['core_s']:.2f}s", flush=True)

    wall_total = time.time() - t0
    print(f"[train] finished: done={done}, skipped={skipped}, wall={wall_total:.2f}s, sum_core={total_core:.2f}s", flush=True)


# ----------------------------------------------------------------------------
# Subcommand: read (cfr-lab venv)
# ----------------------------------------------------------------------------

def cmd_read(args) -> None:
    import numpy as np

    runs_dir = Path(args.runs_dir)
    main_manifest = list(csv.DictReader(open(args.main_manifest, encoding="utf-8")))
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    arm_names = ("table_every100", "net_every100_s05", "net_ema99_s05", "net_ema99_s01")
    game_rows = []
    # nested[arm][base_seed] = aggregated per-game dict
    nested: dict[str, dict[int, dict]] = {name: {} for name in arm_names}
    base_meta: dict[int, dict] = {}
    base_seeds = []

    for row in main_manifest:
        bs = int(row["base_seed"])
        bidx = int(row["base_idx"])
        gname = row["game_name"]
        base_seeds.append(bs)
        gdict = json.loads(Path(row["json_path"]).read_text(encoding="utf-8"))
        nc_unif = float(row["nc_uniform"])
        nc_const = float(row["nc_const_best"])
        nc_min_base = min(nc_unif, nc_const)
        base_meta[bs] = dict(
            base_idx=bidx,
            game_name=gname,
            nc_uniform=nc_unif,
            nc_const_best=nc_const,
            nc_min_base=nc_min_base,
        )

        for arm_name in arm_names:
            fpath = runs_dir / f"{gname}__{arm_name}.json"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing run output: {fpath}")
            rec = json.loads(fpath.read_text(encoding="utf-8"))
            p_final = str(rec["passes"])
            pols_avg_final = np.asarray(rec["policies_avg"][p_final], dtype=np.float64)
            pols_last_final = np.asarray(rec["policies_last"][p_final], dtype=np.float64)
            r_count = pols_avg_final.shape[0]

            # 4-ckpt mix (300, 400, 500, 600), uniform 0.25 weights
            mix_avg = np.mean([np.asarray(rec["policies_avg"][str(t)], dtype=np.float64) for t in MIX_CKPTS], axis=0)
            mix_last = np.mean([np.asarray(rec["policies_last"][str(t)], dtype=np.float64) for t in MIX_CKPTS], axis=0)

            ema_t600_l, raw_t600_l, best_ema_l, best_t_l = [], [], [], []
            mix_avg_l, mix_last_l, ent_ema_l, low_ema_l = [], [], [], []

            for r in range(r_count):
                s = str(rec["seeds"][r])
                pa = pols_avg_final[r]
                pl = pols_last_final[r]
                nc_ema = nash_conv_np(gdict, pa)
                nc_raw = nash_conv_np(gdict, pl)
                nc_mix_a = nash_conv_np(gdict, mix_avg[r])
                nc_mix_l = nash_conv_np(gdict, mix_last[r])
                ent_a = policy_entropy_mean(pa)
                low_a = low_mass_rate(pa, LOW_MASS_THRESH)

                curve = rec["curve_by_seed"][s]
                grid = [pt for pt in curve if pt["t"] >= LOCKED_AVG_FROM and pt["ema_nc"] is not None]
                best_pt = min(grid, key=lambda pt: pt["ema_nc"])
                best_ema = float(best_pt["ema_nc"])
                best_t = int(best_pt["t"])

                ema_t600_l.append(nc_ema)
                raw_t600_l.append(nc_raw)
                best_ema_l.append(best_ema)
                best_t_l.append(best_t)
                mix_avg_l.append(nc_mix_a)
                mix_last_l.append(nc_mix_l)
                ent_ema_l.append(ent_a)
                low_ema_l.append(low_a)

                game_rows.append(
                    dict(
                        base_idx=bidx,
                        base_seed=bs,
                        game_name=gname,
                        arm=arm_name,
                        train_seed=rec["seeds"][r],
                        passes=rec["passes"],
                        ema_t600=f"{nc_ema:.12e}",
                        best_ema_nc=f"{best_ema:.12e}",
                        argmin_t=best_t,
                        raw_t600=f"{nc_raw:.12e}",
                        mix_avg_4ckpt=f"{nc_mix_a:.12e}",
                        mix_last_4ckpt=f"{nc_mix_l:.12e}",
                        entropy_ema_t600=f"{ent_a:.6f}",
                        low_mass_1e3_ema=f"{low_a:.6f}",
                        nc_uniform=f"{nc_unif:.12e}",
                        nc_const_best=f"{nc_const:.12e}",
                        ratio_to_const_ema=f"{nc_ema / nc_const:.6f}",
                        wall_s=f"{rec['wall_s']:.3f}",
                        core_s=f"{rec['core_s']:.3f}",
                    )
                )

            def gm(vals, fl=FLOOR_PRIMARY):
                return float(math.exp(np.mean(np.log(np.maximum(vals, fl)))))

            nested[arm_name][bs] = dict(
                ema_t600_gm=gm(ema_t600_l, FLOOR_PRIMARY),
                ema_t600_gm_f12=gm(ema_t600_l, FLOOR_SENS),
                ema_t600_arith=float(np.mean(ema_t600_l)),
                best_ema_nc_gm=gm(best_ema_l, FLOOR_PRIMARY),
                best_ema_nc_gm_f12=gm(best_ema_l, FLOOR_SENS),
                best_ema_nc_arith=float(np.mean(best_ema_l)),
                argmin_t_mean=float(np.mean(best_t_l)),
                raw_t600_gm=gm(raw_t600_l, FLOOR_PRIMARY),
                mix_avg_4ckpt_gm=gm(mix_avg_l, FLOOR_PRIMARY),
                mix_last_4ckpt_gm=gm(mix_last_l, FLOOR_PRIMARY),
                entropy_ema_mean=float(np.mean(ent_ema_l)),
                low_mass_1e3_mean=float(np.mean(low_ema_l)),
                ratio_to_const_ema=gm(ema_t600_l, FLOOR_PRIMARY) / nc_const,
            )

    games_csv = Path(f"{out_prefix}-games.csv")
    with open(games_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(game_rows[0].keys()))
        w.writeheader()
        w.writerows(game_rows)

    def eval_endpoint(metric_key: str, metric_f12: str, metric_ar: str) -> dict:
        def pair_stats(num_arm: str, den_arm: str) -> dict:
            vn = [nested[num_arm][bs][metric_key] for bs in base_seeds]
            vd = [nested[den_arm][bs][metric_key] for bs in base_seeds]
            st = paired_log_ratio_stats(vn, vd, FLOOR_PRIMARY)
            vn12 = [nested[num_arm][bs][metric_f12] for bs in base_seeds]
            vd12 = [nested[den_arm][bs][metric_f12] for bs in base_seeds]
            st12 = paired_log_ratio_stats(vn12, vd12, FLOOR_SENS)
            vna = [nested[num_arm][bs][metric_ar] for bs in base_seeds]
            vda = [nested[den_arm][bs][metric_ar] for bs in base_seeds]
            sta = paired_log_ratio_stats(vna, vda, FLOOR_PRIMARY)
            return dict(primary=st, sens_floor_1e12=st12, sens_arith_mean=sta)

        p0 = pair_stats("net_every100_s05", "table_every100")
        p1 = pair_stats("net_ema99_s05", "net_every100_s05")
        p2 = pair_stats("net_ema99_s01", "net_ema99_s05")

        learn_hits = sum(
            1 for bs in base_seeds
            if nested["net_every100_s05"][bs][metric_key] <= LEARN_FRAC_MAX * base_meta[bs]["nc_min_base"]
        )
        g_learn_cond1 = learn_hits >= LEARN_GAMES_MIN
        g_learn_cond2 = p0["primary"]["verdict"] == "HELPS"
        g_learn = bool(g_learn_cond1 and g_learn_cond2)
        outcome = map_combined_outcome(g_learn, p1["primary"]["verdict"], p2["primary"]["verdict"])
        return dict(
            g_learn=g_learn,
            g_learn_cond1_hits=learn_hits,
            g_learn_cond1_pass=g_learn_cond1,
            g_learn_cond2_p0_helps=g_learn_cond2,
            P0=p0,
            P1=p1,
            P2=p2,
            outcome=outcome,
        )

    ep_ema = eval_endpoint("ema_t600_gm", "ema_t600_gm_f12", "ema_t600_arith")
    ep_best = eval_endpoint("best_ema_nc_gm", "best_ema_nc_gm_f12", "best_ema_nc_arith")

    arm_summary = {}
    for arm_name in arm_names:
        arm_summary[arm_name] = dict(
            ema_t600_gm=float(math.exp(np.mean(np.log(np.maximum([nested[arm_name][bs]["ema_t600_gm"] for bs in base_seeds], FLOOR_PRIMARY))))),
            best_ema_nc_gm=float(math.exp(np.mean(np.log(np.maximum([nested[arm_name][bs]["best_ema_nc_gm"] for bs in base_seeds], FLOOR_PRIMARY))))),
            raw_t600_gm=float(math.exp(np.mean(np.log(np.maximum([nested[arm_name][bs]["raw_t600_gm"] for bs in base_seeds], FLOOR_PRIMARY))))),
            mix_avg_4ckpt_gm=float(math.exp(np.mean(np.log(np.maximum([nested[arm_name][bs]["mix_avg_4ckpt_gm"] for bs in base_seeds], FLOOR_PRIMARY))))),
            mix_last_4ckpt_gm=float(math.exp(np.mean(np.log(np.maximum([nested[arm_name][bs]["mix_last_4ckpt_gm"] for bs in base_seeds], FLOOR_PRIMARY))))),
            argmin_t_mean=float(np.mean([nested[arm_name][bs]["argmin_t_mean"] for bs in base_seeds])),
            entropy_ema_mean=float(np.mean([nested[arm_name][bs]["entropy_ema_mean"] for bs in base_seeds])),
            low_mass_1e3_mean=float(np.mean([nested[arm_name][bs]["low_mass_1e3_mean"] for bs in base_seeds])),
            ratio_to_const_ema_gm=float(math.exp(np.mean(np.log(np.maximum([nested[arm_name][bs]["ratio_to_const_ema"] for bs in base_seeds], FLOOR_PRIMARY))))),
        )

    summary_rows = []
    for ep_name, ep in (("ema_t600", ep_ema), ("best_ema_nc", ep_best)):
        for cid in ("P0", "P1", "P2"):
            st = ep[cid]["primary"]
            summary_rows.append(
                dict(
                    endpoint=ep_name,
                    contrast=cid,
                    ratio_gm=f"{st['geo_mean_ratio']:.6f}",
                    ci_lo=f"{st['ci_lo']:.6f}",
                    ci_hi=f"{st['ci_hi']:.6f}",
                    wins=f"{st['wins']}/{st['n']}",
                    p_two_sided=f"{st['p_two_sided']:.6e}",
                    verdict=st["verdict"],
                    g_learn=ep["g_learn"],
                    outcome=ep["outcome"]["row"],
                )
            )

    summary_csv = Path(f"{out_prefix}-summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary_json = Path(f"{out_prefix}-summary.json")
    out_obj = dict(
        topic="T66",
        n_games=len(base_seeds),
        base_seeds=base_seeds,
        band=dict(lo=BAND_LO, hi=BAND_HI, wins_helps_min=WINS_HELPS_MIN, wins_hurts_max=WINS_HURTS_MAX),
        floor_primary=FLOOR_PRIMARY,
        floor_sens=FLOOR_SENS,
        endpoints=dict(ema_t600=ep_ema, best_ema_nc=ep_best),
        arm_summary=arm_summary,
    )
    summary_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print(f"[read] n={len(base_seeds)} games -> {games_csv}, {summary_csv}, {summary_json}")
    for ep_name, ep in (("ema_t600", ep_ema), ("best_ema_nc", ep_best)):
        print(f"  Endpoint {ep_name}: G_learn={ep['g_learn']} (cond1={ep['g_learn_cond1_hits']}/{len(base_seeds)}, cond2_P0_HELPS={ep['g_learn_cond2_p0_helps']}) -> {ep['outcome']['row']} ({ep['outcome']['label']})")
        for cid in ("P0", "P1", "P2"):
            st = ep[cid]["primary"]
            print(f"    {cid}: GM={st['geo_mean_ratio']:.4f} [{st['ci_lo']:.4f}, {st['ci_hi']:.4f}] wins={st['wins']}/{st['n']} p={st['p_two_sided']:.3e} -> {st['verdict']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("select")
    ps.add_argument("--mode", choices=("trial", "main"), required=True)
    ps.add_argument("--beta", type=float, default=DEFAULT_BETA)
    ps.add_argument("--out-dir", default=None)
    ps.add_argument("--manifest", default=None)

    pc = sub.add_parser("calibrate")
    pc.add_argument("--manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    pc.add_argument("--out-dir", default=str(HOME / "trial" / "cal"))
    pc.add_argument("--out-json", default=str(DEFAULT_CALIBRATION_JSON))
    pc.add_argument("--passes", type=int, default=LOCKED_PASSES)
    pc.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_TRAIN_SEEDS))
    pc.add_argument("--workers", type=int, default=3)
    pc.add_argument("--force", action="store_true")

    pt = sub.add_parser("train")
    pt.add_argument("--manifest", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--passes", type=int, default=LOCKED_PASSES)
    pt.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_TRAIN_SEEDS))
    pt.add_argument("--workers", type=int, default=4)
    pt.add_argument("--table-rate", type=float, default=None)
    pt.add_argument("--calibration-json", default=str(DEFAULT_CALIBRATION_JSON))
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
    elif args.cmd == "calibrate":
        cmd_calibrate(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
