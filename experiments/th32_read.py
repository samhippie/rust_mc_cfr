"""Topic T32: Pre-registered two-domain reader and statistical analyzer for scheduled uniform share
(0.05 -> 0.01) across Part A (cyclic A=5, passes=1,200) and Part B (skewed S=8 ladders, passes=600).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Enforces exact float64 parity guards across BOTH domains:
  - Part A: <= 1e-12 exact parity (th_games vs t29_learn) on ALL saved checkpoints
    t in {600, 900, 1000, 1100, 1200} and exact uniform Kuhn mixture over {900, 1000, 1100, 1200},
    plus <= 1e-6 CSV parity across ALL saved checkpoints.
  - Part B: <= 1e-12 exact cond_expl(0..3) decomposition error, <= 1e-12 exact parity
    (th_games vs t29_learn) at t = 600, and <= 1e-6 CSV parity at t = 600.

Computes locked primary hypotheses (exact df = 7 paired 95% t-CIs, t_{0.975,7} = 2.3646):
  - CC1: Part A w1200, s05_to_s01 / s01_const  (< 0.85 SCHEDULE BEATS S01; > 1.15 SCHEDULE WORSE THAN S01)
  - CC2: Part A w1200, s05_to_s01 / s05_const  (< 0.85 SCHEDULE BEATS S05; > 1.15 SCHEDULE HURTS VS S05)
  - CC3: Part B cond_expl(3) at t=600, FLOOR=1e-17, s05_to_s01 / s05_const (< 0.50 SLASHES RARE BIAS; > 0.85 NO RELIEF)
  - CC4: Part B w600, s05_to_s01 / s05_const   (< 0.85 HELPS; > 1.15 HURTS)
  - Exhaustive mutually exclusive 9-row partition (R1-R9) of all 3^4 = 81 tuples of (CC1, CC2, CC3, CC4).

Exports locked compact filenames (Pre-Run Critic B4, M1):
  - results/th32-a-games.csv
  - results/th32-a-{per-game,contrasts,ratios}.csv
  - results/th32-b-games.csv
  - results/th32-b-{per-game,contrasts,ratios,policy-diag}.csv
  - results/th32-summary.json

CLI:
    python th32_read.py --manifest-a F:/claude-hdd-scratch/theory/T32/games_a/manifest.csv \
                        --runs-a F:/claude-hdd-scratch/theory/T32/runs_a \
                        --manifest-b F:/claude-hdd-scratch/theory/T32/games_b/manifest.csv \
                        --runs-b F:/claude-hdd-scratch/theory/T32/runs_b \
                        --out-dir code/rust_mc_cfr-lab/results
    python th32_read.py --trial --manifest-a ... --runs-a ... --manifest-b ... --runs-b ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th_games as G  # noqa: E402
import th32_games as G32  # noqa: E402

ARMS = ("s05_const", "s01_const", "s05_to_s01", "s05_step_s01")

FLOOR = 1e-17
FLOOR_SENS = 1e-12

PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)
EPOCH_A_T = tuple(range(100, 1201, 100))
EPOCH_B_T = tuple(range(100, 601, 100))

ALL_ARM_PAIRS = (
    ("s05_to_s01", "s01_const"),
    ("s05_to_s01", "s05_const"),
    ("s05_step_s01", "s01_const"),
    ("s05_step_s01", "s05_const"),
    ("s05_to_s01", "s05_step_s01"),
    ("s01_const", "s05_const"),
)

CC1_VALUES = ("SCHEDULE BEATS S01", "SCHEDULE WORSE THAN S01", "UNDECIDED")
CC2_VALUES = ("SCHEDULE BEATS S05", "SCHEDULE HURTS VS S05", "UNDECIDED")
CC3_VALUES = ("SLASHES RARE BIAS", "NO RELIEF", "UNDECIDED")
CC4_VALUES = ("HELPS", "HURTS", "UNDECIDED")


def paired_log_ratio_ci(log_num, log_den) -> dict:
    """Exact paired 95% t-CI on log(num / den), returned on ratio scale."""
    d = np.asarray(log_num, dtype=float) - np.asarray(log_den, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError(f"Need n >= 2 for paired t-CI, got {n}")
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    lo = math.exp(mean_d - t_crit * se_d)
    hi = math.exp(mean_d + t_crit * se_d)
    if se_d > 0.0:
        t_stat = mean_d / se_d
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    else:
        t_stat = math.copysign(math.inf, mean_d) if mean_d != 0.0 else 0.0
        p_val = 0.0 if mean_d != 0.0 else 1.0
    return dict(
        n=n,
        df=df,
        t_crit=t_crit,
        t_stat=t_stat,
        log_mean=mean_d,
        log_sd=sd_d,
        log_se=se_d,
        ratio=math.exp(mean_d),
        ci_lo=lo,
        ci_hi=hi,
        wins=int(np.sum(d < 0.0)),
        p_two_sided=p_val,
    )


def paired_arith_diff_ci(num_vals, den_vals) -> dict:
    """Exact paired 95% t-CI on arithmetic difference (num - den), plus ratio of means."""
    a = np.asarray(num_vals, dtype=float)
    b = np.asarray(den_vals, dtype=float)
    d = a - b
    n = len(d)
    if n < 2:
        raise ValueError(f"Need n >= 2 for paired t-CI, got {n}")
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    if se_d > 0.0:
        t_stat = mean_d / se_d
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    else:
        t_stat = math.copysign(math.inf, mean_d) if mean_d != 0.0 else 0.0
        p_val = 0.0 if mean_d != 0.0 else 1.0
    return dict(
        n=n,
        df=df,
        t_crit=t_crit,
        mean_num=mean_a,
        mean_den=mean_b,
        ratio_of_means=float(mean_a / max(mean_b, FLOOR)),
        mean_diff=mean_d,
        diff_ci_lo=mean_d - t_crit * se_d,
        diff_ci_hi=mean_d + t_crit * se_d,
        t_stat=t_stat,
        p_two_sided=p_val,
        wins=int(np.sum(d < 0.0)),
    )


def verdict_cc1(res: dict) -> str:
    """CC1 (Part A w1200, scheduled / s01_const)."""
    if res["ci_hi"] < 0.85:
        return "SCHEDULE BEATS S01"
    if res["ci_lo"] > 1.15:
        return "SCHEDULE WORSE THAN S01"
    return "UNDECIDED"


def verdict_cc2(res: dict) -> str:
    """CC2 (Part A w1200, scheduled / s05_const)."""
    if res["ci_hi"] < 0.85:
        return "SCHEDULE BEATS S05"
    if res["ci_lo"] > 1.15:
        return "SCHEDULE HURTS VS S05"
    return "UNDECIDED"


def verdict_cc3(res: dict) -> str:
    """CC3 (Part B cond_expl(3) at t=600, FLOOR=1e-17, scheduled / s05_const)."""
    if res["ci_hi"] < 0.50:
        return "SLASHES RARE BIAS"
    if res["ci_lo"] > 0.85:
        return "NO RELIEF"
    return "UNDECIDED"


def verdict_cc4(res: dict) -> str:
    """CC4 (Part B w600, scheduled / s05_const)."""
    if res["ci_hi"] < 0.85:
        return "HELPS"
    if res["ci_lo"] > 1.15:
        return "HURTS"
    return "UNDECIDED"


def map_combined_outcome(v_cc1: str, v_cc2: str, v_cc3: str, v_cc4: str) -> dict:
    """Mutually exclusive, collectively exhaustive 9-row partition (R1-R9) of all 3^4 = 81
    tuples of (CC1, CC2, CC3, CC4) (Pre-Run Critic B1)."""
    if v_cc1 not in CC1_VALUES:
        raise ValueError(f"Invalid CC1 verdict: {v_cc1!r}")
    if v_cc2 not in CC2_VALUES:
        raise ValueError(f"Invalid CC2 verdict: {v_cc2!r}")
    if v_cc3 not in CC3_VALUES:
        raise ValueError(f"Invalid CC3 verdict: {v_cc3!r}")
    if v_cc4 not in CC4_VALUES:
        raise ValueError(f"Invalid CC4 verdict: {v_cc4!r}")

    is_r1 = (
        v_cc1 == "SCHEDULE BEATS S01"
        and v_cc2 == "SCHEDULE BEATS S05"
        and v_cc3 == "SLASHES RARE BIAS"
        and v_cc4 == "HELPS"
    )
    matched = []
    if is_r1:
        matched.append(
            dict(
                row="R1",
                label="Strict Pareto dominance across all 4 axes",
            )
        )
    if (
        v_cc1 == "SCHEDULE BEATS S01"
        and v_cc2 != "SCHEDULE HURTS VS S05"
        and v_cc3 == "SLASHES RARE BIAS"
        and v_cc4 != "HURTS"
        and not is_r1
    ):
        matched.append(
            dict(
                row="R2",
                label=(
                    "Trade-off broken (two-domain winner): keeps 0.05's cyclic stability while "
                    "capturing 0.01's >= 2x rare-type cut — strong candidate for Batch 21"
                ),
            )
        )
    if (
        v_cc1 == "UNDECIDED"
        and v_cc2 != "SCHEDULE HURTS VS S05"
        and v_cc3 == "SLASHES RARE BIAS"
        and v_cc4 != "HURTS"
    ):
        matched.append(
            dict(
                row="R3",
                label=(
                    "Partial two-domain win: holds s05 on A=5 and slashes rare bias on S=8 "
                    "(s01 separation undecided)"
                ),
            )
        )
    if (
        v_cc1 != "SCHEDULE WORSE THAN S01"
        and v_cc2 != "SCHEDULE HURTS VS S05"
        and v_cc3 == "SLASHES RARE BIAS"
        and v_cc4 == "HURTS"
    ):
        matched.append(
            dict(
                row="R4",
                label=(
                    "Rare-vs-overall split on S=8: safe on A=5, cuts rare bias, "
                    "but hurts overall S=8 w600"
                ),
            )
        )
    if v_cc2 == "SCHEDULE HURTS VS S05" and v_cc3 == "SLASHES RARE BIAS":
        matched.append(
            dict(
                row="R5",
                label=(
                    "Trade-off persists: late decay still hurts cyclic A=5 while gaining "
                    "rare-type precision"
                ),
            )
        )
    if v_cc2 == "SCHEDULE HURTS VS S05" and v_cc3 != "SLASHES RARE BIAS":
        matched.append(
            dict(
                row="R6",
                label=(
                    "Schedule dominated by s05: hurts cyclic A=5 without delivering >= 2x "
                    "rare-type relief"
                ),
            )
        )
    if (
        v_cc1 != "SCHEDULE WORSE THAN S01"
        and v_cc2 != "SCHEDULE HURTS VS S05"
        and v_cc3 == "NO RELIEF"
    ):
        matched.append(
            dict(
                row="R7",
                label=(
                    "Late decay too slow to clear rare-type bias: safe on A=5, fails to wash "
                    "out 0.05's rare bias (compare s05_step_s01)"
                ),
            )
        )
    if v_cc1 == "SCHEDULE WORSE THAN S01" and v_cc2 != "SCHEDULE HURTS VS S05":
        matched.append(
            dict(
                row="R8",
                label="Unexpected cyclic regression vs s01",
            )
        )
    if (
        v_cc1 != "SCHEDULE WORSE THAN S01"
        and v_cc2 != "SCHEDULE HURTS VS S05"
        and v_cc3 == "UNDECIDED"
    ):
        matched.append(
            dict(
                row="R9",
                label="Inconclusive / partial separation at games = 128",
            )
        )

    assert len(matched) == 1, (
        f"R1-R9 partition violated for {(v_cc1, v_cc2, v_cc3, v_cc4)}: matched={matched}"
    )
    hit = matched[0]
    return dict(
        tuple=[v_cc1, v_cc2, v_cc3, v_cc4],
        row=hit["row"],
        label=hit["label"],
        summary=f"{hit['row']}: {hit['label']}",
    )


def _aggregate_window(raw: pd.DataFrame, group_cols: list[str], t_set: set[int], col_prefix: str) -> pd.DataFrame:
    sub = raw[raw["t"].isin(t_set)]
    expected_n = len(t_set)
    per_seed = (
        sub.groupby(group_cols, as_index=False)
        .agg(
            **{
                f"log_{col_prefix}": ("log_level", "mean"),
                f"n_{col_prefix}": ("t", "count"),
                f"spread_{col_prefix}": ("spread", "mean"),
                f"norm_bites_{col_prefix}": ("norm_bites", "mean"),
                f"moved20_{col_prefix}": ("moved20", "mean"),
            }
        )
    )
    if (per_seed[f"n_{col_prefix}"] != expected_n).any():
        bad = per_seed[per_seed[f"n_{col_prefix}"] != expected_n]
        raise ValueError(
            f"Window {col_prefix} expected {expected_n} checkpoints per (game,arm,seed), mismatch:\n{bad.head()}"
        )
    return per_seed


# ==============================================================================
# PART A: Cyclic A=5 (stages=2, actions=5, types=2, passes=1,200)
# ==============================================================================

def evaluate_saved_policies_a(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    runs_path = Path(runs_dir)
    csv_lookup: dict[tuple[str, str, int, int], float] = {}
    if raw_df is not None:
        sub = raw_df[raw_df["t"].isin(set(PART_A_SAVE_CKPTS))]
        for r in sub.itertuples():
            csv_lookup[(r.game, r.arm, int(r.train_seed), int(r.t))] = float(r.level)

    rows = []
    max_ckpt_parity_err = 0.0
    max_mix_parity_err = 0.0
    max_csv_parity_err = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing Part A saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G32.a_build_th_game(game_seed)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP solve error on {game_name}: {sol.nash_conv}"
        rng = float(g_th.range)
        assert abs(rng - 2.0) <= 1e-12

        for arm in ARMS:
            arm_block = payload["arms"][arm]
            for seed_str, sdata in arm_block["seeds"].items():
                train_seed = int(seed_str)
                ckpts_pol = sdata["ckpts"]
                t29_ckpt_nc = sdata["t29_ckpt_nc"]
                t29_mix_nc = float(sdata["t29_mix_nc"])

                sigmas_by_ck = {}
                th_ckpt_nc = {}
                for ck in PART_A_SAVE_CKPTS:
                    ck_str = str(ck)
                    sig = G32.a_map_t29_to_th_sigma(g_th, ckpts_pol[ck_str])
                    x_ck = g_th.plans(sig)
                    nc_ck = float(g_th.nash_conv(x_ck) / rng)
                    th_ckpt_nc[ck] = nc_ck
                    err_ck = abs(nc_ck - float(t29_ckpt_nc[ck_str]))
                    max_ckpt_parity_err = max(max_ckpt_parity_err, err_ck)
                    if err_ck > 1e-12:
                        raise AssertionError(
                            f"Part A checkpoint t={ck} NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                            f"th={nc_ck:.15e}, t29={t29_ckpt_nc[ck_str]:.15e}, diff={err_ck:.3e}"
                        )
                    if (game_name, arm, train_seed, ck) in csv_lookup:
                        err_csv = abs(nc_ck - csv_lookup[(game_name, arm, train_seed, ck)])
                        max_csv_parity_err = max(max_csv_parity_err, err_csv)
                        if err_csv > 1e-6:
                            raise AssertionError(
                                f"Part A policy vs CSV t={ck} mismatch on {game_name}/{arm}/{train_seed}: "
                                f"diff={err_csv:.3e} > 1e-6"
                            )
                    sigmas_by_ck[ck] = sig

                sigmas_for_mix = [sigmas_by_ck[ck] for ck in PART_A_MIX_CKPTS]
                x_mix, sigma_mix = G32.a_kuhn_weighted_mix_plans(
                    g_th, sigmas_for_mix, G32.A_UNIFORM_MIX_WEIGHTS
                )
                nc_mix = float(g_th.nash_conv(x_mix) / rng)
                err_mix = abs(nc_mix - t29_mix_nc)
                max_mix_parity_err = max(max_mix_parity_err, err_mix)
                if err_mix > 1e-12:
                    raise AssertionError(
                        f"Part A uniform Kuhn mix mismatch on {game_name}/{arm}/{train_seed}: "
                        f"th={nc_mix:.15e}, t29={t29_mix_nc:.15e}, diff={err_mix:.3e}"
                    )

                dm_600 = G32.a_dropped_metrics(g_th, sol, sigmas_by_ck[600], sigma_thresh=0.02)
                dm_1200 = G32.a_dropped_metrics(g_th, sol, sigmas_by_ck[1200], sigma_thresh=0.02)
                dm_mix = G32.a_dropped_metrics(g_th, sol, sigma_mix, sigma_thresh=0.02)

                rows.append(
                    dict(
                        game=game_name,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        nc_t600=th_ckpt_nc[600],
                        nc_900=th_ckpt_nc[900],
                        nc_1000=th_ckpt_nc[1000],
                        nc_1100=th_ckpt_nc[1100],
                        nc_t1200=th_ckpt_nc[1200],
                        nc_mix=nc_mix,
                        log_t600=math.log(max(th_ckpt_nc[600], FLOOR)),
                        log_nc_900=math.log(max(th_ckpt_nc[900], FLOOR)),
                        log_nc_1000=math.log(max(th_ckpt_nc[1000], FLOOR)),
                        log_nc_1100=math.log(max(th_ckpt_nc[1100], FLOOR)),
                        log_t1200=math.log(max(th_ckpt_nc[1200], FLOOR)),
                        log_mix=math.log(max(nc_mix, FLOOR)),
                        dropped_1e3_t600=dm_600["dropped_1e3"],
                        dropped_1e2_t600=dm_600["dropped_1e2"],
                        dropped_1e3_s0_t600=dm_600["dropped_1e3_s0"],
                        dropped_1e3_s1_t600=dm_600["dropped_1e3_s1"],
                        dropped_1e3_mixed_t600=dm_600["dropped_1e3_mixed"],
                        min_prob_t600=dm_600["min_prob_on_lp_used"],
                        dropped_1e3_t1200=dm_1200["dropped_1e3"],
                        dropped_1e2_t1200=dm_1200["dropped_1e2"],
                        dropped_1e3_s0_t1200=dm_1200["dropped_1e3_s0"],
                        dropped_1e3_s1_t1200=dm_1200["dropped_1e3_s1"],
                        dropped_1e3_mixed_t1200=dm_1200["dropped_1e3_mixed"],
                        min_prob_t1200=dm_1200["min_prob_on_lp_used"],
                        dropped_1e3_mix=dm_mix["dropped_1e3"],
                        dropped_1e2_mix=dm_mix["dropped_1e2"],
                        dropped_1e3_s0_mix=dm_mix["dropped_1e3_s0"],
                        dropped_1e3_s1_mix=dm_mix["dropped_1e3_s1"],
                        dropped_1e3_mixed_mix=dm_mix["dropped_1e3_mixed"],
                        min_prob_mix=dm_mix["min_prob_on_lp_used"],
                        n_lp_used=dm_1200["n_lp_used"],
                    )
                )

    parity = dict(
        max_ckpt_parity_err=float(max_ckpt_parity_err),
        max_mix_parity_err=float(max_mix_parity_err),
        max_csv_parity_err=float(max_csv_parity_err),
    )
    return pd.DataFrame(rows), parity


def load_and_summarize_a(manifest_path: str | Path, runs_dir: str | Path):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)

    frames = []
    for r in manifest.itertuples():
        p = runs_path / f"{r.game}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing Part A run CSV for {r.game}: {p}")
        frames.append(pd.read_csv(p))

    raw = pd.concat(frames, ignore_index=True)
    for col in ("level", "spread", "norm_bites", "moved20", "share_t"):
        vals = raw[col].astype(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Part A non-finite values in column {col}")

    passes_vals = sorted(raw["passes"].unique().tolist())
    if passes_vals != [1200]:
        raise ValueError(f"Part A expected passes == 1200, got {passes_vals}")
    lam_vals = sorted(raw["lam"].unique().tolist())
    if len(lam_vals) != 1 or abs(lam_vals[0] - 0.95) > 1e-12:
        raise ValueError(f"Part A expected lam == 0.95, got {lam_vals}")
    if set(manifest["game"]) != set(raw["game"]):
        raise ValueError(f"Part A game mismatch: missing {set(manifest['game']) - set(raw['game'])}")

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "w600")
    ps_w1200 = _aggregate_window(raw, keys, set(W1200_CKPTS), "w1200")
    ps_cpu = (
        raw[raw["t"] == 1200]
        .groupby(keys, as_index=False)
        .agg(cpu_s_game=("cpu_s_game", "first"))
    )

    pol_per_seed, parity = evaluate_saved_policies_a(manifest, runs_dir, raw_df=raw)

    per_seed = (
        ps_w600.merge(ps_w1200, on=keys, how="inner")
        .merge(ps_cpu, on=keys, how="inner")
        .merge(pol_per_seed, on=keys, how="inner")
    )
    expected_rows = len(manifest) * len(ARMS) * raw["train_seed"].nunique()
    if len(per_seed) != expected_rows:
        raise ValueError(f"Part A incomplete per-seed grid: expected {expected_rows}, got {len(per_seed)}")

    # Verify exact t <= T/2 identity across s05_const, s05_to_s01, s05_step_s01 on w600 & t600
    piv_s_t600 = per_seed.pivot(index=["game", "train_seed"], columns="arm", values="nc_t600")
    max_t600_lin_diff = float(np.max(np.abs(piv_s_t600["s05_to_s01"] - piv_s_t600["s05_const"])))
    max_t600_step_diff = float(np.max(np.abs(piv_s_t600["s05_step_s01"] - piv_s_t600["s05_const"])))

    per_game = (
        per_seed.groupby(["game", "game_seed", "arm"], as_index=False)
        .agg(
            log_w600=("log_w600", "mean"),
            log_w1200=("log_w1200", "mean"),
            log_t600=("log_t600", "mean"),
            log_t1200=("log_t1200", "mean"),
            log_mix=("log_mix", "mean"),
            log_nc_900=("log_nc_900", "mean"),
            log_nc_1000=("log_nc_1000", "mean"),
            log_nc_1100=("log_nc_1100", "mean"),
            spread_w600=("spread_w600", "mean"),
            norm_bites_w600=("norm_bites_w600", "mean"),
            moved20_w600=("moved20_w600", "mean"),
            spread_w1200=("spread_w1200", "mean"),
            norm_bites_w1200=("norm_bites_w1200", "mean"),
            moved20_w1200=("moved20_w1200", "mean"),
            dropped_1e3_t600=("dropped_1e3_t600", "mean"),
            dropped_1e2_t600=("dropped_1e2_t600", "mean"),
            dropped_1e3_s0_t600=("dropped_1e3_s0_t600", "mean"),
            dropped_1e3_s1_t600=("dropped_1e3_s1_t600", "mean"),
            dropped_1e3_mixed_t600=("dropped_1e3_mixed_t600", "mean"),
            min_prob_t600=("min_prob_t600", "min"),
            dropped_1e3_t1200=("dropped_1e3_t1200", "mean"),
            dropped_1e2_t1200=("dropped_1e2_t1200", "mean"),
            dropped_1e3_s0_t1200=("dropped_1e3_s0_t1200", "mean"),
            dropped_1e3_s1_t1200=("dropped_1e3_s1_t1200", "mean"),
            dropped_1e3_mixed_t1200=("dropped_1e3_mixed_t1200", "mean"),
            min_prob_t1200=("min_prob_t1200", "min"),
            dropped_1e3_mix=("dropped_1e3_mix", "mean"),
            dropped_1e2_mix=("dropped_1e2_mix", "mean"),
            dropped_1e3_s0_mix=("dropped_1e3_s0_mix", "mean"),
            dropped_1e3_s1_mix=("dropped_1e3_s1_mix", "mean"),
            dropped_1e3_mixed_mix=("dropped_1e3_mixed_mix", "mean"),
            min_prob_mix=("min_prob_mix", "min"),
            n_lp_used=("n_lp_used", "first"),
            n_seeds=("train_seed", "nunique"),
            n_w600=("n_w600", "first"),
            n_w1200=("n_w1200", "first"),
            cpu_s_game=("cpu_s_game", "first"),
        )
    )
    for m in ("w600", "w1200", "t600", "t1200", "mix"):
        per_game[f"gm_{m}"] = np.exp(per_game[f"log_{m}"])

    arm_rank = {a: i for i, a in enumerate(ARMS)}
    per_game["arm_rank"] = per_game["arm"].map(arm_rank)
    per_game = per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)

    epoch_df = (
        raw[raw["t"].isin(set(EPOCH_A_T))]
        .groupby(["game", "arm", "t"], as_index=False)
        .agg(log_level=("log_level", "mean"))
    )
    epoch_traj = {}
    for arm in ARMS:
        sub_a = epoch_df[epoch_df["arm"] == arm]
        found_t = sorted(int(x) for x in sub_a["t"].unique())
        if found_t != list(EPOCH_A_T):
            raise ValueError(f"Part A missing epoch checkpoints for {arm}: got {found_t}")
        epoch_traj[arm] = {
            str(int(t)): float(math.exp(g["log_level"].mean()))
            for t, g in sub_a.groupby("t")
        }

    game_order = manifest.sort_values("seed")["game"].tolist()
    piv = {
        m: per_game.pivot(index="game", columns="arm", values=f"log_{m}").loc[game_order]
        for m in ("w600", "w1200", "t600", "t1200", "mix")
    }

    per_game_ratios = []
    for g in game_order:
        w6 = piv["w600"].loc[g]
        w12 = piv["w1200"].loc[g]
        t12 = piv["t1200"].loc[g]
        mx = piv["mix"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                s05_const_w600=float(math.exp(w6["s05_const"])),
                s01_const_w600=float(math.exp(w6["s01_const"])),
                s05_const_w1200=float(math.exp(w12["s05_const"])),
                s01_const_w1200=float(math.exp(w12["s01_const"])),
                s05_to_s01_w1200=float(math.exp(w12["s05_to_s01"])),
                s05_step_s01_w1200=float(math.exp(w12["s05_step_s01"])),
                s05_const_t1200=float(math.exp(t12["s05_const"])),
                s01_const_t1200=float(math.exp(t12["s01_const"])),
                s05_to_s01_t1200=float(math.exp(t12["s05_to_s01"])),
                s05_step_s01_t1200=float(math.exp(t12["s05_step_s01"])),
                s05_const_mix=float(math.exp(mx["s05_const"])),
                s01_const_mix=float(math.exp(mx["s01_const"])),
                s05_to_s01_mix=float(math.exp(mx["s05_to_s01"])),
                s05_step_s01_mix=float(math.exp(mx["s05_step_s01"])),
                cc1_s05_to_s01_over_s01_const_w1200=float(math.exp(w12["s05_to_s01"] - w12["s01_const"])),
                cc2_s05_to_s01_over_s05_const_w1200=float(math.exp(w12["s05_to_s01"] - w12["s05_const"])),
                step_over_s01_const_w1200=float(math.exp(w12["s05_step_s01"] - w12["s01_const"])),
                step_over_s05_const_w1200=float(math.exp(w12["s05_step_s01"] - w12["s05_const"])),
                s05_to_s01_over_s05_step_s01_w1200=float(math.exp(w12["s05_to_s01"] - w12["s05_step_s01"])),
                t30_rep_s01_over_s05_w1200=float(math.exp(w12["s01_const"] - w12["s05_const"])),
                s05_const_w1200_over_w600=float(math.exp(w12["s05_const"] - w6["s05_const"])),
                s01_const_w1200_over_w600=float(math.exp(w12["s01_const"] - w6["s01_const"])),
                s05_to_s01_w1200_over_w600=float(math.exp(w12["s05_to_s01"] - w6["s05_to_s01"])),
                s05_step_s01_w1200_over_w600=float(math.exp(w12["s05_step_s01"] - w6["s05_step_s01"])),
            )
        )

    contrast_rows = []
    contrasts = {}

    def add_c(key, kind, metric, num_a, den_a, log_num, log_den):
        res = paired_log_ratio_ci(log_num, log_den)
        contrasts[key] = res
        contrast_rows.append(
            dict(key=key, kind=kind, metric=metric, num=num_a, den=den_a, **res)
        )
        return res

    # Primary Part A contrasts (CC1, CC2 on w1200)
    cc1_res = add_c(
        "CC1_s05_to_s01_over_s01_const_w1200",
        "primary",
        "w1200",
        "s05_to_s01",
        "s01_const",
        piv["w1200"]["s05_to_s01"].values,
        piv["w1200"]["s01_const"].values,
    )
    cc2_res = add_c(
        "CC2_s05_to_s01_over_s05_const_w1200",
        "primary",
        "w1200",
        "s05_to_s01",
        "s05_const",
        piv["w1200"]["s05_to_s01"].values,
        piv["w1200"]["s05_const"].values,
    )
    # Remaining 4 pairs on w1200
    for num_a, den_a in ALL_ARM_PAIRS[2:]:
        add_c(
            f"{num_a}_over_{den_a}_w1200",
            "secondary",
            "w1200",
            num_a,
            den_a,
            piv["w1200"][num_a].values,
            piv["w1200"][den_a].values,
        )
    # All 6 pairs on w600, t1200, mix
    for m in ("w600", "t1200", "mix"):
        for num_a, den_a in ALL_ARM_PAIRS:
            add_c(
                f"{num_a}_over_{den_a}_{m}",
                "secondary",
                m,
                num_a,
                den_a,
                piv[m][num_a].values,
                piv[m][den_a].values,
            )
    # Within-arm horizon slopes and Kuhn-mix gains
    for arm in ARMS:
        add_c(
            f"{arm}_w1200_over_w600",
            "within_arm",
            "w1200_over_w600",
            f"{arm}(w1200)",
            f"{arm}(w600)",
            piv["w1200"][arm].values,
            piv["w600"][arm].values,
        )
        add_c(
            f"{arm}_t1200_over_t600",
            "within_arm",
            "t1200_over_t600",
            f"{arm}(t1200)",
            f"{arm}(t600)",
            piv["t1200"][arm].values,
            piv["t600"][arm].values,
        )
        add_c(
            f"{arm}_mix_over_t1200",
            "within_arm",
            "mix_over_t1200",
            f"{arm}(mix)",
            f"{arm}(t1200)",
            piv["mix"][arm].values,
            piv["t1200"][arm].values,
        )
        add_c(
            f"{arm}_mix_over_w1200",
            "within_arm",
            "mix_over_w1200",
            f"{arm}(mix)",
            f"{arm}(w1200)",
            piv["mix"][arm].values,
            piv["w1200"][arm].values,
        )

    arm_levels = {
        m: {arm: float(math.exp(piv[m][arm].mean())) for arm in ARMS}
        for m in ("w600", "w1200", "t600", "t1200", "mix")
    }

    diagnostics = {}
    for arm in ARMS:
        sub_g = per_game[per_game["arm"] == arm]
        sub_s = per_seed[per_seed["arm"] == arm]
        diagnostics[arm] = dict(
            spread_w600_mean=float(sub_g["spread_w600"].mean()),
            norm_bites_w600_mean=float(sub_g["norm_bites_w600"].mean()),
            moved20_w600_mean=float(sub_g["moved20_w600"].mean()),
            spread_w1200_mean=float(sub_g["spread_w1200"].mean()),
            norm_bites_w1200_mean=float(sub_g["norm_bites_w1200"].mean()),
            moved20_w1200_mean=float(sub_g["moved20_w1200"].mean()),
            dropped_1e3_t600_mean=float(sub_g["dropped_1e3_t600"].mean()),
            dropped_1e3_t600_max=float(sub_s["dropped_1e3_t600"].max()),
            dropped_1e2_t600_mean=float(sub_g["dropped_1e2_t600"].mean()),
            dropped_1e3_s0_t600_mean=float(sub_g["dropped_1e3_s0_t600"].mean()),
            dropped_1e3_s1_t600_mean=float(sub_g["dropped_1e3_s1_t600"].mean()),
            dropped_1e3_mixed_t600_mean=float(sub_g["dropped_1e3_mixed_t600"].mean()),
            min_prob_t600_min=float(sub_s["min_prob_t600"].min()),
            dropped_1e3_t1200_mean=float(sub_g["dropped_1e3_t1200"].mean()),
            dropped_1e3_t1200_max=float(sub_s["dropped_1e3_t1200"].max()),
            dropped_1e2_t1200_mean=float(sub_g["dropped_1e2_t1200"].mean()),
            dropped_1e3_s0_t1200_mean=float(sub_g["dropped_1e3_s0_t1200"].mean()),
            dropped_1e3_s1_t1200_mean=float(sub_g["dropped_1e3_s1_t1200"].mean()),
            dropped_1e3_mixed_t1200_mean=float(sub_g["dropped_1e3_mixed_t1200"].mean()),
            min_prob_t1200_min=float(sub_s["min_prob_t1200"].min()),
            dropped_1e3_mix_mean=float(sub_g["dropped_1e3_mix"].mean()),
            dropped_1e3_mix_max=float(sub_s["dropped_1e3_mix"].max()),
            dropped_1e2_mix_mean=float(sub_g["dropped_1e2_mix"].mean()),
            dropped_1e3_s0_mix_mean=float(sub_g["dropped_1e3_s0_mix"].mean()),
            dropped_1e3_s1_mix_mean=float(sub_g["dropped_1e3_s1_mix"].mean()),
            dropped_1e3_mixed_mix_mean=float(sub_g["dropped_1e3_mixed_mix"].mean()),
            min_prob_mix_min=float(sub_s["min_prob_mix"].min()),
        )

    total_trainer_cpu_s = float(per_game.groupby("game")["cpu_s_game"].first().sum())

    summary_a = dict(
        domain="a",
        passes=1200,
        lam=float(lam_vals[0]),
        stages=G32.A_STAGES,
        actions=G32.A_ACTIONS,
        k_types=G32.A_K_TYPES,
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        save_ckpts=list(PART_A_SAVE_CKPTS),
        mix_ckpts=list(PART_A_MIX_CKPTS),
        n_ckpts_w600=len(W600_CKPTS),
        n_ckpts_w1200=len(W1200_CKPTS),
        total_trainer_cpu_s=total_trainer_cpu_s,
        max_t600_lin_vs_s05_diff=max_t600_lin_diff,
        max_t600_step_vs_s05_diff=max_t600_step_diff,
        **parity,
        arm_levels=arm_levels,
        epoch_trajectory=epoch_traj,
        diagnostics=diagnostics,
        contrasts=contrasts,
        per_game_ratios=per_game_ratios,
    )
    return (
        manifest,
        per_game,
        pd.DataFrame(contrast_rows),
        pd.DataFrame(per_game_ratios),
        summary_a,
        cc1_res,
        cc2_res,
    )


# ==============================================================================
# PART B: Skewed Rare-Type S=8 Ladders (P_TYPE=(0.55,0.25,0.14,0.06), passes=600)
# ==============================================================================

def evaluate_saved_policies_b(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    runs_path = Path(runs_dir)
    t600_lookup = {}
    if raw_df is not None:
        sub600 = raw_df[raw_df["t"] == 600]
        for r in sub600.itertuples():
            t600_lookup[(r.game, r.arm, int(r.train_seed))] = float(r.level)

    rows = []
    max_decomp_err = 0.0
    max_t29_parity_err = 0.0
    max_csv_parity_err = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        stages = int(mrow.stages)
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing Part B saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G32.b_build_th_game(stages, game_seed, p_type=G32.B_P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP solve error on {game_name}: {sol.nash_conv}"

        for arm in ARMS:
            arm_obj = payload["arms"][arm]
            for seed_str, entry in arm_obj["seeds"].items():
                train_seed = int(seed_str)
                pol_t29 = entry["policy"]
                t29_t600_nc = float(entry["t29_t600_nc"])

                sigma = G32.b_map_t29_to_th_sigma(g_th, pol_t29, stages=stages)
                ce = G32.b_cond_expl_by_type(g_th, sigma, p_type=G32.B_P_TYPE)
                dm = G32.b_dropped_metrics(g_th, sol, sigma, sigma_thresh=0.02)

                max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                if ce["decomp_err"] > 1e-12:
                    raise AssertionError(
                        f"Part B cond_expl decomp err > 1e-12 on {game_name}/{arm}/{train_seed}: {ce['decomp_err']:.3e}"
                    )

                t29_err = abs(ce["nash_conv"] - t29_t600_nc)
                max_t29_parity_err = max(max_t29_parity_err, t29_err)
                if t29_err > 1e-12:
                    raise AssertionError(
                        f"Part B th_games vs t29_t600_nc parity FAILED on {game_name}/{arm}/{train_seed}: "
                        f"th={ce['nash_conv']:.15e}, t29={t29_t600_nc:.15e}, diff={t29_err:.3e}"
                    )

                if (game_name, arm, train_seed) in t600_lookup:
                    csv_nc = t600_lookup[(game_name, arm, train_seed)]
                    csv_err = abs(ce["nash_conv"] - csv_nc)
                    max_csv_parity_err = max(max_csv_parity_err, csv_err)
                    if csv_err > 1e-6:
                        raise AssertionError(
                            f"Part B policy vs CSV t=600 mismatch on {game_name}/{arm}/{train_seed}: "
                            f"diff={csv_err:.3e} > 1e-6"
                        )

                ce3 = float(ce["cond_expl"][3])
                rows.append(
                    dict(
                        game=game_name,
                        stages=stages,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        pol_nash_conv=ce["nash_conv"],
                        t29_t600_nc=t29_t600_nc,
                        t29_parity_err=t29_err,
                        decomp_err=ce["decomp_err"],
                        cond_expl_t0=ce["cond_expl"][0],
                        cond_expl_t1=ce["cond_expl"][1],
                        cond_expl_t2=ce["cond_expl"][2],
                        cond_expl_t3=ce3,
                        cond_expl_thin23=ce["cond_expl_thin23"],
                        cond_expl_common01=ce["cond_expl_common01"],
                        t3_lt_1e12=int(ce3 < 1e-12),
                        t3_lt_1e15=int(ce3 < 1e-15),
                        t3_eq_0=int(ce3 <= 0.0),
                        log_cond_expl_t0=math.log(max(ce["cond_expl"][0], FLOOR)),
                        log_cond_expl_t1=math.log(max(ce["cond_expl"][1], FLOOR)),
                        log_cond_expl_t2=math.log(max(ce["cond_expl"][2], FLOOR)),
                        log_cond_expl_t3=math.log(max(ce3, FLOOR)),
                        log_cond_expl_t3_f12=math.log(max(ce3, FLOOR_SENS)),
                        log_cond_expl_thin23=math.log(max(ce["cond_expl_thin23"], FLOOR)),
                        log_cond_expl_common01=math.log(max(ce["cond_expl_common01"], FLOOR)),
                        **dm,
                    )
                )

    parity = dict(
        max_cond_expl_decomp_err=float(max_decomp_err),
        max_t29_t600_parity_err=float(max_t29_parity_err),
        max_policy_vs_csv_t600_err=float(max_csv_parity_err),
    )
    return pd.DataFrame(rows), parity


def load_and_summarize_b(manifest_path: str | Path, runs_dir: str | Path):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)

    frames = []
    for r in manifest.itertuples():
        p = runs_path / f"{r.game}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing Part B run CSV for {r.game}: {p}")
        frames.append(pd.read_csv(p))

    raw = pd.concat(frames, ignore_index=True)
    for col in ("level", "spread", "norm_bites", "moved20", "share_t"):
        vals = raw[col].astype(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Part B non-finite values in column {col}")

    passes_vals = sorted(raw["passes"].unique().tolist())
    if passes_vals != [600]:
        raise ValueError(f"Part B expected passes == 600, got {passes_vals}")
    gpp_vals = sorted(raw["games_per_pass"].unique().tolist())
    if gpp_vals != [128]:
        raise ValueError(f"Part B expected games_per_pass == 128, got {gpp_vals}")
    lam_vals = sorted(raw["lam"].unique().tolist())
    if len(lam_vals) != 1 or abs(lam_vals[0] - 0.95) > 1e-12:
        raise ValueError(f"Part B expected lam == 0.95, got {lam_vals}")
    if set(manifest["game"]) != set(raw["game"]):
        raise ValueError(f"Part B game mismatch: missing {set(manifest['game']) - set(raw['game'])}")

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    keys = ["game", "stages", "game_seed", "arm", "train_seed"]
    ps_w300 = _aggregate_window(raw, keys, set(W300_CKPTS), "w300")
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "w600")
    ps_t600 = (
        raw[raw["t"] == 600]
        .groupby(keys, as_index=False)
        .agg(log_t600=("log_level", "mean"), nc_t600=("level", "first"), cpu_s_game=("cpu_s_game", "first"))
    )
    ps_t300 = (
        raw[raw["t"] == 300]
        .groupby(keys, as_index=False)
        .agg(log_t300=("log_level", "mean"), nc_t300=("level", "first"))
    )

    per_seed = (
        ps_w600.merge(ps_w300, on=keys, how="inner")
        .merge(ps_t600, on=keys, how="inner")
        .merge(ps_t300, on=keys, how="inner")
    )
    expected_rows = len(manifest) * len(ARMS) * raw["train_seed"].nunique()
    if len(per_seed) != expected_rows:
        raise ValueError(f"Part B incomplete per-seed grid: expected {expected_rows}, got {len(per_seed)}")

    # Verify exact t <= T/2 identity across s05_const, s05_to_s01, s05_step_s01 at t = 300
    piv_s_t300 = per_seed.pivot(index=["game", "train_seed"], columns="arm", values="nc_t300")
    max_t300_lin_diff = float(np.max(np.abs(piv_s_t300["s05_to_s01"] - piv_s_t300["s05_const"])))
    max_t300_step_diff = float(np.max(np.abs(piv_s_t300["s05_step_s01"] - piv_s_t300["s05_const"])))

    pol_per_seed, parity = evaluate_saved_policies_b(manifest, runs_dir, raw_df=raw)
    if len(pol_per_seed) != expected_rows:
        raise ValueError(f"Part B incomplete policy grid: expected {expected_rows}, got {len(pol_per_seed)}")

    per_game = (
        per_seed.groupby(["game", "stages", "game_seed", "arm"], as_index=False)
        .agg(
            log_w600=("log_w600", "mean"),
            log_w300=("log_w300", "mean"),
            log_t600=("log_t600", "mean"),
            log_t300=("log_t300", "mean"),
            spread_w600=("spread_w600", "mean"),
            norm_bites_w600=("norm_bites_w600", "mean"),
            moved20_w600=("moved20_w600", "mean"),
            spread_w300=("spread_w300", "mean"),
            norm_bites_w300=("norm_bites_w300", "mean"),
            moved20_w300=("moved20_w300", "mean"),
            n_seeds=("train_seed", "nunique"),
            n_w600=("n_w600", "first"),
            n_w300=("n_w300", "first"),
            cpu_s_game=("cpu_s_game", "first"),
        )
    )
    for m in ("w600", "w300", "t600", "t300"):
        per_game[f"gm_{m}"] = np.exp(per_game[f"log_{m}"])

    pol_per_game = (
        pol_per_seed.groupby(["game", "stages", "game_seed", "arm"], as_index=False)
        .agg(
            pol_nash_conv_mean=("pol_nash_conv", "mean"),
            cond_expl_t0_mean=("cond_expl_t0", "mean"),
            cond_expl_t1_mean=("cond_expl_t1", "mean"),
            cond_expl_t2_mean=("cond_expl_t2", "mean"),
            cond_expl_t3_mean=("cond_expl_t3", "mean"),
            cond_expl_t3_min=("cond_expl_t3", "min"),
            cond_expl_thin23_mean=("cond_expl_thin23", "mean"),
            cond_expl_common01_mean=("cond_expl_common01", "mean"),
            n_t3_lt_1e12_seeds=("t3_lt_1e12", "sum"),
            n_t3_lt_1e15_seeds=("t3_lt_1e15", "sum"),
            n_t3_eq_0_seeds=("t3_eq_0", "sum"),
            log_cond_expl_t0=("log_cond_expl_t0", "mean"),
            log_cond_expl_t1=("log_cond_expl_t1", "mean"),
            log_cond_expl_t2=("log_cond_expl_t2", "mean"),
            log_cond_expl_t3=("log_cond_expl_t3", "mean"),
            log_cond_expl_t3_f12=("log_cond_expl_t3_f12", "mean"),
            log_cond_expl_thin23=("log_cond_expl_thin23", "mean"),
            log_cond_expl_common01=("log_cond_expl_common01", "mean"),
            dropped_1e3=("dropped_1e3", "mean"),
            dropped_1e2=("dropped_1e2", "mean"),
            dropped_1e3_thin=("dropped_1e3_thin", "mean"),
            dropped_1e2_thin=("dropped_1e2_thin", "mean"),
            dropped_1e3_t3=("dropped_1e3_t3", "mean"),
            dropped_1e2_t3=("dropped_1e2_t3", "mean"),
            dropped_1e3_mixed=("dropped_1e3_mixed", "mean"),
            dropped_1e2_mixed=("dropped_1e2_mixed", "mean"),
            min_prob_on_lp_used=("min_prob_on_lp_used", "min"),
            n_lp_used=("n_lp_used", "first"),
            n_lp_used_thin=("n_lp_used_thin", "first"),
            n_lp_used_t3=("n_lp_used_t3", "first"),
        )
    )
    for k in ("t0", "t1", "t2", "t3", "thin23", "common01"):
        pol_per_game[f"gm_cond_expl_{k}"] = np.exp(pol_per_game[f"log_cond_expl_{k}"])
    pol_per_game["log_arith_cond_expl_t3"] = np.log(np.maximum(pol_per_game["cond_expl_t3_mean"], FLOOR))

    arm_rank = {a: i for i, a in enumerate(ARMS)}
    per_game["arm_rank"] = per_game["arm"].map(arm_rank)
    per_game = per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)
    pol_per_game["arm_rank"] = pol_per_game["arm"].map(arm_rank)
    pol_per_game = (
        pol_per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)
    )

    epoch_df = (
        raw[raw["t"].isin(set(EPOCH_B_T))]
        .groupby(["game", "arm", "t"], as_index=False)
        .agg(log_level=("log_level", "mean"))
    )
    epoch_traj = {}
    for arm in ARMS:
        sub_a = epoch_df[epoch_df["arm"] == arm]
        found_t = sorted(int(x) for x in sub_a["t"].unique())
        if found_t != list(EPOCH_B_T):
            raise ValueError(f"Part B missing epoch checkpoints for {arm}: got {found_t}")
        epoch_traj[arm] = {
            str(int(t)): float(math.exp(g["log_level"].mean()))
            for t, g in sub_a.groupby("t")
        }

    game_order = manifest.sort_values("seed")["game"].tolist()
    piv = {}
    for m in ("w600", "w300", "t600", "t300"):
        piv[m] = per_game.pivot(index="game", columns="arm", values=f"log_{m}").loc[game_order]
    for k in ("t0", "t1", "t2", "t3", "t3_f12", "thin23", "common01"):
        piv[f"ce_{k}"] = pol_per_game.pivot(index="game", columns="arm", values=f"log_cond_expl_{k}").loc[game_order]
    piv["ce_t3_arith"] = pol_per_game.pivot(index="game", columns="arm", values="cond_expl_t3_mean").loc[game_order]
    piv["ce_t3_log_arith"] = pol_per_game.pivot(
        index="game", columns="arm", values="log_arith_cond_expl_t3"
    ).loc[game_order]
    piv["ce_thin23_arith"] = pol_per_game.pivot(
        index="game", columns="arm", values="cond_expl_thin23_mean"
    ).loc[game_order]

    per_game_ratios = []
    for g in game_order:
        w6 = piv["w600"].loc[g]
        ce3 = piv["ce_t3"].loc[g]
        ce23 = piv["ce_thin23"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                s05_const_w600=float(math.exp(w6["s05_const"])),
                s01_const_w600=float(math.exp(w6["s01_const"])),
                s05_to_s01_w600=float(math.exp(w6["s05_to_s01"])),
                s05_step_s01_w600=float(math.exp(w6["s05_step_s01"])),
                s05_const_ce3=float(math.exp(ce3["s05_const"])),
                s01_const_ce3=float(math.exp(ce3["s01_const"])),
                s05_to_s01_ce3=float(math.exp(ce3["s05_to_s01"])),
                s05_step_s01_ce3=float(math.exp(ce3["s05_step_s01"])),
                cc3_s05_to_s01_over_s05_const_ce3=float(math.exp(ce3["s05_to_s01"] - ce3["s05_const"])),
                cc4_s05_to_s01_over_s05_const_w600=float(math.exp(w6["s05_to_s01"] - w6["s05_const"])),
                step_over_s05_const_ce3=float(math.exp(ce3["s05_step_s01"] - ce3["s05_const"])),
                step_over_s05_const_w600=float(math.exp(w6["s05_step_s01"] - w6["s05_const"])),
                s05_to_s01_over_s01_const_ce3=float(math.exp(ce3["s05_to_s01"] - ce3["s01_const"])),
                s05_to_s01_over_s01_const_w600=float(math.exp(w6["s05_to_s01"] - w6["s01_const"])),
                s05_to_s01_over_step_ce3=float(math.exp(ce3["s05_to_s01"] - ce3["s05_step_s01"])),
                s05_to_s01_over_step_w600=float(math.exp(w6["s05_to_s01"] - w6["s05_step_s01"])),
                t31_rep_s01_over_s05_w600=float(math.exp(w6["s01_const"] - w6["s05_const"])),
                t31_rep_s01_over_s05_ce3=float(math.exp(ce3["s01_const"] - ce3["s05_const"])),
                s05_to_s01_over_s05_const_thin23=float(math.exp(ce23["s05_to_s01"] - ce23["s05_const"])),
            )
        )

    total_trainer_cpu_s = float(per_game.groupby("game")["cpu_s_game"].first().sum())

    arm_levels = {
        m: {arm: float(math.exp(piv[m][arm].mean())) for arm in ARMS}
        for m in ("w600", "w300", "t600", "t300")
    }
    diagnostics = {}
    for win in ("w300", "w600"):
        diagnostics[win] = {}
        for arm in ARMS:
            sub_a = per_game[per_game["arm"] == arm]
            diagnostics[win][arm] = dict(
                spread_mean=float(sub_a[f"spread_{win}"].mean()),
                norm_bites_mean=float(sub_a[f"norm_bites_{win}"].mean()),
                moved20_mean=float(sub_a[f"moved20_{win}"].mean()),
            )

    policy_diagnostics = {}
    for arm in ARMS:
        sub_p = pol_per_game[pol_per_game["arm"] == arm]
        sub_s = pol_per_seed[pol_per_seed["arm"] == arm]
        arith_ce = [float(sub_s[f"cond_expl_t{t}"].mean()) for t in range(4)]
        arith_nc = float(sub_s["pol_nash_conv"].mean())
        arith_wsum = sum(G32.B_P_TYPE[t] * arith_ce[t] for t in range(4))
        policy_diagnostics[arm] = dict(
            dropped_1e3_mean=float(sub_p["dropped_1e3"].mean()),
            dropped_1e3_max=float(sub_s["dropped_1e3"].max()),
            dropped_1e2_mean=float(sub_p["dropped_1e2"].mean()),
            dropped_1e2_max=float(sub_s["dropped_1e2"].max()),
            dropped_1e3_thin_mean=float(sub_p["dropped_1e3_thin"].mean()),
            dropped_1e2_thin_mean=float(sub_p["dropped_1e2_thin"].mean()),
            dropped_1e3_t3_mean=float(sub_p["dropped_1e3_t3"].mean()),
            dropped_1e2_t3_mean=float(sub_p["dropped_1e2_t3"].mean()),
            dropped_1e3_mixed_mean=float(sub_p["dropped_1e3_mixed"].mean()),
            dropped_1e2_mixed_mean=float(sub_p["dropped_1e2_mixed"].mean()),
            min_prob_on_lp_used_min=float(sub_s["min_prob_on_lp_used"].min()),
            n_t3_lt_1e12_seeds=int(sub_s["t3_lt_1e12"].sum()),
            n_t3_lt_1e15_seeds=int(sub_s["t3_lt_1e15"].sum()),
            n_t3_eq_0_seeds=int(sub_s["t3_eq_0"].sum()),
            n_t3_lt_1e12_games=int((sub_p["cond_expl_t3_mean"] < 1e-12).sum()),
            min_cond_expl_t3=float(sub_s["cond_expl_t3"].min()),
            gm_cond_expl={
                f"t{t}": float(math.exp(sub_p[f"log_cond_expl_t{t}"].mean())) for t in range(4)
            }
            | {
                "thin23": float(math.exp(sub_p["log_cond_expl_thin23"].mean())),
                "common01": float(math.exp(sub_p["log_cond_expl_common01"].mean())),
            },
            arith_cond_expl={f"t{t}": arith_ce[t] for t in range(4)}
            | {
                "thin23": float(sub_s["cond_expl_thin23"].mean()),
                "common01": float(sub_s["cond_expl_common01"].mean()),
                "total_nc": arith_nc,
                "weighted_sum": float(arith_wsum),
                "thin23_share_of_nc": float(
                    (G32.B_P_TYPE[2] * arith_ce[2] + G32.B_P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)
                ),
                "t3_share_of_nc": float((G32.B_P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)),
            },
        )

    contrast_rows = []
    contrasts = {}
    for m in ("w600", "w300", "t600", "t300"):
        contrasts[m] = {}
        sub = piv[m]
        for num_a, den_a in ALL_ARM_PAIRS:
            cname = f"{num_a}_over_{den_a}"
            res = paired_log_ratio_ci(sub[num_a].values, sub[den_a].values)
            contrasts[m][cname] = res
            kind = "primary" if (m == "w600" and (num_a, den_a) == ("s05_to_s01", "s05_const")) else "secondary"
            contrast_rows.append(dict(metric=m, kind=kind, contrast=cname, num=num_a, den=den_a, **res))

    cond_expl_contrasts = {}
    for k in ("t0", "t1", "t2", "t3", "thin23", "common01"):
        cond_expl_contrasts[k] = {}
        sub = piv[f"ce_{k}"]
        for num_a, den_a in ALL_ARM_PAIRS:
            cname = f"{num_a}_over_{den_a}"
            res = paired_log_ratio_ci(sub[num_a].values, sub[den_a].values)
            cond_expl_contrasts[k][cname] = res
            kind = "primary" if (k == "t3" and (num_a, den_a) == ("s05_to_s01", "s05_const")) else "type_cond_expl"
            contrast_rows.append(
                dict(metric=f"cond_expl_{k}", kind=kind, contrast=cname, num=num_a, den=den_a, **res)
            )

    rare_sensitivity = {}
    for num_a, den_a in ALL_ARM_PAIRS:
        cname = f"{num_a}_over_{den_a}"
        f12_res = paired_log_ratio_ci(piv["ce_t3_f12"][num_a].values, piv["ce_t3_f12"][den_a].values)
        log_arith_res = paired_log_ratio_ci(
            piv["ce_t3_log_arith"][num_a].values, piv["ce_t3_log_arith"][den_a].values
        )
        arith_diff_res = paired_arith_diff_ci(
            piv["ce_t3_arith"][num_a].values, piv["ce_t3_arith"][den_a].values
        )
        thin23_arith_res = paired_arith_diff_ci(
            piv["ce_thin23_arith"][num_a].values, piv["ce_thin23_arith"][den_a].values
        )
        rare_sensitivity[cname] = dict(
            floor_1e12_gm=f12_res,
            arith_seed_mean_then_gm=log_arith_res,
            arith_mean_diff_and_ratio=arith_diff_res,
            thin23_arith_mean_diff_and_ratio=thin23_arith_res,
        )
        contrast_rows.append(
            dict(metric="cond_expl_t3_f12", kind="sensitivity", contrast=cname, num=num_a, den=den_a, **f12_res)
        )

    within_trajectory = {}
    for arm in ARMS:
        res = paired_log_ratio_ci(piv["w600"][arm].values, piv["w300"][arm].values)
        within_trajectory[f"{arm}_600_vs_300"] = res
        contrast_rows.append(
            dict(
                metric="w600_vs_w300",
                kind="within_arm",
                contrast=f"{arm}_600_vs_300",
                num=f"{arm}_w600",
                den=f"{arm}_w300",
                **res,
            )
        )

    cc3_res = cond_expl_contrasts["t3"]["s05_to_s01_over_s05_const"]
    cc4_res = contrasts["w600"]["s05_to_s01_over_s05_const"]

    summary_b = dict(
        domain="b",
        passes=600,
        games_per_pass=128,
        p_type=list(G32.B_P_TYPE),
        lam=float(lam_vals[0]),
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        n_ckpts_w300=len(W300_CKPTS),
        n_ckpts_w600=len(W600_CKPTS),
        floor_primary=FLOOR,
        floor_sensitivity=FLOOR_SENS,
        total_trainer_cpu_s=total_trainer_cpu_s,
        max_t300_lin_vs_s05_diff=max_t300_lin_diff,
        max_t300_step_vs_s05_diff=max_t300_step_diff,
        **parity,
        arm_levels=arm_levels,
        epoch_trajectory=epoch_traj,
        diagnostics=diagnostics,
        policy_diagnostics=policy_diagnostics,
        contrasts=contrasts,
        cond_expl_contrasts=cond_expl_contrasts,
        rare_sensitivity=rare_sensitivity,
        within_trajectory=within_trajectory,
        per_game_ratios=per_game_ratios,
    )
    return (
        manifest,
        per_game,
        pd.DataFrame(contrast_rows),
        pd.DataFrame(per_game_ratios),
        pol_per_game,
        summary_b,
        cc3_res,
        cc4_res,
    )


def combine_summaries(summary_a: dict, summary_b: dict, cc1_res: dict, cc2_res: dict, cc3_res: dict, cc4_res: dict) -> dict:
    v_cc1 = verdict_cc1(cc1_res)
    v_cc2 = verdict_cc2(cc2_res)
    v_cc3 = verdict_cc3(cc3_res)
    v_cc4 = verdict_cc4(cc4_res)
    combined = map_combined_outcome(v_cc1, v_cc2, v_cc3, v_cc4)

    # Identical 4 pre-specified secondary lines for s05_step_s01
    step_cc1_res = summary_a["contrasts"]["s05_step_s01_over_s01_const_w1200"]
    step_cc2_res = summary_a["contrasts"]["s05_step_s01_over_s05_const_w1200"]
    step_cc3_res = summary_b["cond_expl_contrasts"]["t3"]["s05_step_s01_over_s05_const"]
    step_cc4_res = summary_b["contrasts"]["w600"]["s05_step_s01_over_s05_const"]
    sv_cc1 = verdict_cc1(step_cc1_res)
    sv_cc2 = verdict_cc2(step_cc2_res)
    sv_cc3 = verdict_cc3(step_cc3_res)
    sv_cc4 = verdict_cc4(step_cc4_res)
    step_combined = map_combined_outcome(sv_cc1, sv_cc2, sv_cc3, sv_cc4)

    return dict(
        topic="T32",
        arms=list(ARMS),
        total_trainer_cpu_s=float(summary_a["total_trainer_cpu_s"] + summary_b["total_trainer_cpu_s"]),
        verdicts=dict(
            CC1=dict(
                verdict=v_cc1,
                contrast="Part A w1200: s05_to_s01 / s01_const",
                **cc1_res,
            ),
            CC2=dict(
                verdict=v_cc2,
                contrast="Part A w1200: s05_to_s01 / s05_const",
                **cc2_res,
            ),
            CC3=dict(
                verdict=v_cc3,
                contrast="Part B cond_expl(3) at t=600 (FLOOR=1e-17): s05_to_s01 / s05_const",
                **cc3_res,
            ),
            CC4=dict(
                verdict=v_cc4,
                contrast="Part B w600: s05_to_s01 / s05_const",
                **cc4_res,
            ),
        ),
        combined_outcome=combined,
        step_verdicts=dict(
            CC1_step=dict(
                verdict=sv_cc1,
                contrast="Part A w1200: s05_step_s01 / s01_const",
                **step_cc1_res,
            ),
            CC2_step=dict(
                verdict=sv_cc2,
                contrast="Part A w1200: s05_step_s01 / s05_const",
                **step_cc2_res,
            ),
            CC3_step=dict(
                verdict=sv_cc3,
                contrast="Part B cond_expl(3) at t=600 (FLOOR=1e-17): s05_step_s01 / s05_const",
                **step_cc3_res,
            ),
            CC4_step=dict(
                verdict=sv_cc4,
                contrast="Part B w600: s05_step_s01 / s05_const",
                **step_cc4_res,
            ),
        ),
        step_combined_outcome=step_combined,
        part_a=summary_a,
        part_b=summary_b,
    )


def print_trial_report(manifest_a: str | Path | None, runs_a: str | Path | None, manifest_b: str | Path | None, runs_b: str | Path | None):
    if manifest_a and runs_a:
        m = pd.read_csv(manifest_a)
        rp = Path(runs_a)
        raw = pd.concat([pd.read_csv(rp / f"{r.game}.csv") for r in m.itertuples()], ignore_index=True)
        raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
        pol_df, parity = evaluate_saved_policies_a(m, runs_a, raw_df=raw)
        cpu_a = float(raw.groupby("game")["cpu_s_game"].first().sum())
        print("=" * 102)
        print(
            f"T32 TRIAL A | games={m['game'].tolist()} | cpu={cpu_a:.2f}s (8x={8*cpu_a:.1f}s) | "
            f"ckpt={parity['max_ckpt_parity_err']:.2e} mix={parity['max_mix_parity_err']:.2e} csv={parity['max_csv_parity_err']:.2e}"
        )
        print("=" * 102)
        for arm in ARMS:
            w6 = math.exp(raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))].groupby("train_seed")["log_level"].mean().mean())
            w12 = math.exp(raw[(raw["arm"] == arm) & (raw["t"].isin(W1200_CKPTS))].groupby("train_seed")["log_level"].mean().mean())
            sp = pol_df[pol_df["arm"] == arm]
            print(
                f"  {arm:13s} | w600={w6:.4e} | w1200={w12:.4e} ({w12/w6:.3f}x) | "
                f"t1200={math.exp(sp['log_t1200'].mean()):.4e} | mix={math.exp(sp['log_mix'].mean()):.4e} | "
                f"drop1e3={sp['dropped_1e3_t1200'].mean():.4f}"
            )
    if manifest_b and runs_b:
        m = pd.read_csv(manifest_b)
        rp = Path(runs_b)
        raw = pd.concat([pd.read_csv(rp / f"{r.game}.csv") for r in m.itertuples()], ignore_index=True)
        raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
        pol_df, parity = evaluate_saved_policies_b(m, runs_b, raw_df=raw)
        cpu_b = float(raw.groupby("game")["cpu_s_game"].first().sum())
        print("=" * 102)
        print(
            f"T32 TRIAL B | games={m['game'].tolist()} | cpu={cpu_b:.2f}s (8x={8*cpu_b:.1f}s) | "
            f"decomp={parity['max_cond_expl_decomp_err']:.2e} t29={parity['max_t29_t600_parity_err']:.2e} "
            f"csv={parity['max_policy_vs_csv_t600_err']:.2e}"
        )
        print("=" * 102)
        for arm in ARMS:
            w6 = math.exp(raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))].groupby("train_seed")["log_level"].mean().mean())
            sp = pol_df[pol_df["arm"] == arm]
            print(
                f"  {arm:13s} | w600={w6:.4e} | t600={sp['pol_nash_conv'].mean():.4e} | "
                f"ce3={math.exp(sp['log_cond_expl_t3'].mean()):.3e} | drop1e3={sp['dropped_1e3'].mean():.4f} | "
                f"n_t3<1e-12={int(sp['t3_lt_1e12'].sum())}/{len(sp)}"
            )


def print_full_report(summary: dict):
    sa = summary["part_a"]
    sb = summary["part_b"]
    print("=" * 106)
    print(
        f"T32 SUMMARY | total_trainer_cpu={summary['total_trainer_cpu_s']:.1f}s "
        f"({summary['total_trainer_cpu_s']/3600:.4f} core-hr) "
        f"[Part A={sa['total_trainer_cpu_s']:.1f}s, Part B={sb['total_trainer_cpu_s']:.1f}s]"
    )
    print(
        f"  Part A parity: ckpt={sa['max_ckpt_parity_err']:.2e} (<=1e-12), mix={sa['max_mix_parity_err']:.2e} (<=1e-12), "
        f"csv={sa['max_csv_parity_err']:.2e} (<=1e-6) | t<=600 diff: lin={sa['max_t600_lin_vs_s05_diff']:.2e}, "
        f"step={sa['max_t600_step_vs_s05_diff']:.2e}"
    )
    print(
        f"  Part B parity: decomp={sb['max_cond_expl_decomp_err']:.2e} (<=1e-12), "
        f"t29={sb['max_t29_t600_parity_err']:.2e} (<=1e-12), csv={sb['max_policy_vs_csv_t600_err']:.2e} (<=1e-6) | "
        f"t<=300 diff: lin={sb['max_t300_lin_vs_s05_diff']:.2e}, step={sb['max_t300_step_vs_s05_diff']:.2e}"
    )
    print("=" * 106)

    print("\n=== PART A: Cyclic A=5 (n = 8, passes = 1,200) ===")
    for m in ("w600", "w1200", "t600", "t1200", "mix"):
        lv = sa["arm_levels"][m]
        print(f"  {m:6s}: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
    print("  Key contrasts (df=7):")
    for k in (
        "CC1_s05_to_s01_over_s01_const_w1200",
        "CC2_s05_to_s01_over_s05_const_w1200",
        "s05_step_s01_over_s01_const_w1200",
        "s05_step_s01_over_s05_const_w1200",
        "s05_to_s01_over_s05_step_s01_w1200",
        "s01_const_over_s05_const_w1200",
        "s05_to_s01_over_s01_const_mix",
        "s05_to_s01_over_s05_const_mix",
        "s01_const_over_s05_const_mix",
        "s05_const_w1200_over_w600",
        "s01_const_w1200_over_w600",
        "s05_to_s01_w1200_over_w600",
        "s05_step_s01_w1200_over_w600",
    ):
        r = sa["contrasts"][k]
        print(
            f"    {k:38s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
            f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
        )
    for arm in ARMS:
        d = sa["diagnostics"][arm]
        print(
            f"    {arm:13s} | drop1e3 t1200={d['dropped_1e3_t1200_mean']:.4f} (mix={d['dropped_1e3_mix_mean']:.4f}) "
            f"| drop1e2={d['dropped_1e2_t1200_mean']:.4f} | min_p={d['min_prob_t1200_min']:.2e}"
        )

    print("\n=== PART B: Skewed Rare-Type S=8 Ladders (n = 8, passes = 600) ===")
    for m in ("w300", "w600", "t300", "t600"):
        lv = sb["arm_levels"][m]
        print(f"  {m:6s}: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
    print("  Per-type GM cond_expl(0..3) & policy diagnostics (t=600):")
    for arm in ARMS:
        pdg = sb["policy_diagnostics"][arm]
        ce = pdg["gm_cond_expl"]
        print(
            f"    {arm:13s} | ce=[t0:{ce['t0']:.3e}, t1:{ce['t1']:.3e}, t2:{ce['t2']:.3e}, t3:{ce['t3']:.3e}] "
            f"| thin23={ce['thin23']:.3e} | n_t3<1e-12={pdg['n_t3_lt_1e12_seeds']}/16 "
            f"| drop1e3={pdg['dropped_1e3_mean']:.4f} (t3={pdg['dropped_1e3_t3_mean']:.4f}) "
            f"| min_p={pdg['min_prob_on_lp_used_min']:.2e}"
        )
    print("  Key Part B contrasts (df=7):")
    for label, dmap in (
        ("w600", sb["contrasts"]["w600"]),
        ("cond_expl(3)", sb["cond_expl_contrasts"]["t3"]),
        ("cond_expl({2,3})", sb["cond_expl_contrasts"]["thin23"]),
    ):
        print(f"    [{label}]")
        for num_a, den_a in ALL_ARM_PAIRS:
            cname = f"{num_a}_over_{den_a}"
            r = dmap[cname]
            print(
                f"      {cname:30s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
            )

    print("\n=== PRE-REGISTERED PRIMARY VERDICTS (s05_to_s01, df = 7 paired 95% t-CI) ===")
    for k in ("CC1", "CC2", "CC3", "CC4"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:26s} | {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] "
            f"(wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g}) | {v['contrast']}"
        )
    print(f"  COMBINED (R1-R9): {summary['combined_outcome']['summary']}")

    print("\n=== STRUCTURED SECONDARY: s05_step_s01 ON IDENTICAL 4 LINES ===")
    for k in ("CC1_step", "CC2_step", "CC3_step", "CC4_step"):
        v = summary["step_verdicts"][k]
        print(
            f"  {k:8s}: {v['verdict']:26s} | {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] "
            f"(wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )
    print(f"  STEP COMBINED (R1-R9): {summary['step_combined_outcome']['summary']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-a", default=None)
    ap.add_argument("--runs-a", default=None)
    ap.add_argument("--manifest-b", default=None)
    ap.add_argument("--runs-b", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()

    if args.trial:
        print_trial_report(args.manifest_a, args.runs_a, args.manifest_b, args.runs_b)
        return

    if not (args.manifest_a and args.runs_a and args.manifest_b and args.runs_b):
        raise SystemExit("Full report requires --manifest-a, --runs-a, --manifest-b, and --runs-b.")

    man_a, pg_a, con_a, rat_a, sum_a, cc1_res, cc2_res = load_and_summarize_a(args.manifest_a, args.runs_a)
    man_b, pg_b, con_b, rat_b, pol_b, sum_b, cc3_res, cc4_res = load_and_summarize_b(args.manifest_b, args.runs_b)
    summary = combine_summaries(sum_a, sum_b, cc1_res, cc2_res, cc3_res, cc4_res)
    print_full_report(summary)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Locked compact filenames (Pre-Run Critic B4, M1)
        man_a.drop(columns=[c for c in ("json_path",) if c in man_a.columns]).to_csv(
            out / "th32-a-games.csv", index=False
        )
        pg_a.to_csv(out / "th32-a-per-game.csv", index=False)
        con_a.to_csv(out / "th32-a-contrasts.csv", index=False)
        rat_a.to_csv(out / "th32-a-ratios.csv", index=False)

        man_b.drop(columns=[c for c in ("json_path",) if c in man_b.columns]).to_csv(
            out / "th32-b-games.csv", index=False
        )
        pg_b.to_csv(out / "th32-b-per-game.csv", index=False)
        con_b.to_csv(out / "th32-b-contrasts.csv", index=False)
        rat_b.to_csv(out / "th32-b-ratios.csv", index=False)
        pol_b.to_csv(out / "th32-b-policy-diag.csv", index=False)

        (out / "th32-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\nExported locked T32 compact results to {out}/th32-{{a,b}}-*.csv and {out}/th32-summary.json"
        )


if __name__ == "__main__":
    main()
