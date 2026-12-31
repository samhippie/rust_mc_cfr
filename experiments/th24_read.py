"""Topic T24: Pre-registered reader and statistical analyzer for weak & zero magnetic pull
(alpha in {0.0, 0.045}) x matched-sample historical opponent pool (ctrl vs pool25_eq) and
late-checkpoint Kuhn mixtures (uniform *_mix and recency-weighted *_rmix) on
stages=2, actions=5, types=2 cyclic games (NI=104, L=2,500).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Computes:
  - Locked w600 (17 checkpoints t % 7 == 0 in (480, 600]) and w300 (8 checkpoints in (240, 300])
  - Exact sequence-form NashConv / range at t in {450, 500, 550, 600}, for uniform Kuhn mixture
    x_mix = (1/4) sum x(sigma_t), AND for linear recency-weighted Kuhn mixture
    x_rmix = (1*x_450 + 2*x_500 + 3*x_550 + 4*x_600) / 10, cross-verified against
    t29_learn.Game.nash_conv to <= 1e-12 on EVERY (game, arm, seed).
  - Exact paired df = 7 95% t-CIs (t_{0.975,7} = 2.364624...) across n = 8 games (after averaging
    the 2 training seeds on log scale) for pre-registered primary hypotheses U1, U2, U3 and
    pre-specified secondary contrasts.

CLI:
    python th24_read.py --manifest F:/claude-hdd-scratch/theory/T24/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T24/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th24
    python th24_read.py --manifest F:/claude-hdd-scratch/theory/T24/trial/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T24/trial_runs --trial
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

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th_games as G  # noqa: E402
import th24_games as G24  # noqa: E402

ARMS = ("a0_ctrl", "a0_pool_eq", "a045_ctrl", "a045_pool_eq")
MIX_CKPTS = (450, 500, 550, 600)
FLOOR = 1e-17
W300_CKPTS = tuple(t for t in range(1, 301) if t > 300 * 0.8 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 600 * 0.8 and t % 7 == 0)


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


def verdict_u1(res: dict) -> str:
    """U1 (a0_pool_eq / a0_ctrl on w600): POOL RESCUES UNPULLED < 0.85, POOL HURTS > 1.15."""
    if res["ci_hi"] < 0.85:
        return "POOL RESCUES UNPULLED"
    if res["ci_lo"] > 1.15:
        return "POOL HURTS"
    return "UNDECIDED"


def verdict_u2(res: dict) -> str:
    """U2 (a045_pool_eq / a045_ctrl on w600): POOL HELPS WEAK PULL < 0.85, POOL HURTS > 1.15."""
    if res["ci_hi"] < 0.85:
        return "POOL HELPS WEAK PULL"
    if res["ci_lo"] > 1.15:
        return "POOL HURTS"
    return "UNDECIDED"


def verdict_u3(res: dict) -> str:
    """U3 (a0_ctrl_mix / a0_ctrl_t600 on exact NashConv at t=600): MIX STRONGLY HELPS CYCLING < 0.80, MIX HURTS > 1.05."""
    if res["ci_hi"] < 0.80:
        return "MIX STRONGLY HELPS CYCLING"
    if res["ci_lo"] > 1.05:
        return "MIX HURTS"
    return "UNDECIDED"


def evaluate_saved_policies(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    """Evaluate exact t=600, uniform Kuhn-mixed (*_mix), and recency-weighted Kuhn-mixed (*_rmix)
    NashConv and dropped_1e3/1e2, cross-verifying EVERY single checkpoint & mixture against
    t29_learn (<= 1e-12) and CSV t=600 (<= 1e-6).
    """
    runs_path = Path(runs_dir)
    t600_lookup = {}
    if raw_df is not None:
        sub600 = raw_df[raw_df["t"] == 600]
        for r in sub600.itertuples():
            t600_lookup[(r.game, r.arm, int(r.train_seed))] = float(r.level)

    rows = []
    max_ckpt_parity_err = 0.0
    max_mix_parity_err = 0.0
    max_rmix_parity_err = 0.0
    max_csv_t600_err = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G24.build_th_game(game_seed)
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
                t29_rmix_nc = float(sdata["t29_rmix_nc"])

                sigmas_for_mix = []
                th_ckpt_nc = {}
                for ck in MIX_CKPTS:
                    ck_str = str(ck)
                    sig = G24.map_t29_to_th_sigma(g_th, ckpts_pol[ck_str])
                    x_ck = g_th.plans(sig)
                    nc_ck = float(g_th.nash_conv(x_ck) / rng)
                    th_ckpt_nc[ck] = nc_ck
                    err_ck = abs(nc_ck - float(t29_ckpt_nc[ck_str]))
                    max_ckpt_parity_err = max(max_ckpt_parity_err, err_ck)
                    if err_ck > 1e-12:
                        raise AssertionError(
                            f"Checkpoint t={ck} NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                            f"th={nc_ck:.15e}, t29={t29_ckpt_nc[ck_str]:.15e}, diff={err_ck:.3e}"
                        )
                    sigmas_for_mix.append(sig)

                sig_600 = sigmas_for_mix[-1]
                nc_600 = th_ckpt_nc[600]
                if (game_name, arm, train_seed) in t600_lookup:
                    csv_nc = t600_lookup[(game_name, arm, train_seed)]
                    err_csv = abs(nc_600 - csv_nc)
                    max_csv_t600_err = max(max_csv_t600_err, err_csv)
                    if err_csv > 1e-6:
                        raise AssertionError(
                            f"Policy vs CSV t=600 mismatch on {game_name}/{arm}/{train_seed}: "
                            f"th={nc_600:.12e}, csv={csv_nc:.12e}, diff={err_csv:.3e}"
                        )

                # Exact uniform Kuhn mixture (1/4 each)
                x_mix, sigma_mix = G24.kuhn_weighted_mix_plans(g_th, sigmas_for_mix, G24.UNIFORM_MIX_WEIGHTS)
                nc_mix = float(g_th.nash_conv(x_mix) / rng)
                err_mix = abs(nc_mix - t29_mix_nc)
                max_mix_parity_err = max(max_mix_parity_err, err_mix)
                if err_mix > 1e-12:
                    raise AssertionError(
                        f"Uniform Kuhn mixture NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                        f"th={nc_mix:.15e}, t29={t29_mix_nc:.15e}, diff={err_mix:.3e}"
                    )

                # Exact linear recency-weighted Kuhn mixture (1:2:3:4 / 10)
                x_rmix, sigma_rmix = G24.kuhn_weighted_mix_plans(g_th, sigmas_for_mix, G24.RECENCY_MIX_WEIGHTS)
                nc_rmix = float(g_th.nash_conv(x_rmix) / rng)
                err_rmix = abs(nc_rmix - t29_rmix_nc)
                max_rmix_parity_err = max(max_rmix_parity_err, err_rmix)
                if err_rmix > 1e-12:
                    raise AssertionError(
                        f"Recency Kuhn mixture NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                        f"th={nc_rmix:.15e}, t29={t29_rmix_nc:.15e}, diff={err_rmix:.3e}"
                    )

                dm_600 = G24.dropped_metrics(g_th, sol, sig_600, sigma_thresh=0.02)
                dm_mix = G24.dropped_metrics(g_th, sol, sigma_mix, sigma_thresh=0.02)
                dm_rmix = G24.dropped_metrics(g_th, sol, sigma_rmix, sigma_thresh=0.02)

                rows.append(
                    dict(
                        game=game_name,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        nc_450=th_ckpt_nc[450],
                        nc_500=th_ckpt_nc[500],
                        nc_550=th_ckpt_nc[550],
                        nc_t600=nc_600,
                        nc_mix=nc_mix,
                        nc_rmix=nc_rmix,
                        log_nc_450=math.log(max(th_ckpt_nc[450], FLOOR)),
                        log_nc_500=math.log(max(th_ckpt_nc[500], FLOOR)),
                        log_nc_550=math.log(max(th_ckpt_nc[550], FLOOR)),
                        log_t600=math.log(max(nc_600, FLOOR)),
                        log_mix=math.log(max(nc_mix, FLOOR)),
                        log_rmix=math.log(max(nc_rmix, FLOOR)),
                        mix_over_t600=nc_mix / max(nc_600, FLOOR),
                        rmix_over_mix=nc_rmix / max(nc_mix, FLOOR),
                        ckpt_parity_err=max(abs(th_ckpt_nc[c] - float(t29_ckpt_nc[str(c)])) for c in MIX_CKPTS),
                        mix_parity_err=err_mix,
                        rmix_parity_err=err_rmix,
                        dropped_1e3_t600=dm_600["dropped_1e3"],
                        dropped_1e2_t600=dm_600["dropped_1e2"],
                        dropped_1e3_s0_t600=dm_600["dropped_1e3_s0"],
                        dropped_1e3_s1_t600=dm_600["dropped_1e3_s1"],
                        dropped_1e3_mixed_t600=dm_600["dropped_1e3_mixed"],
                        min_prob_t600=dm_600["min_prob_on_lp_used"],
                        dropped_1e3_mix=dm_mix["dropped_1e3"],
                        dropped_1e2_mix=dm_mix["dropped_1e2"],
                        dropped_1e3_s0_mix=dm_mix["dropped_1e3_s0"],
                        dropped_1e3_s1_mix=dm_mix["dropped_1e3_s1"],
                        dropped_1e3_mixed_mix=dm_mix["dropped_1e3_mixed"],
                        min_prob_mix=dm_mix["min_prob_on_lp_used"],
                        dropped_1e3_rmix=dm_rmix["dropped_1e3"],
                        dropped_1e2_rmix=dm_rmix["dropped_1e2"],
                        dropped_1e3_s0_rmix=dm_rmix["dropped_1e3_s0"],
                        dropped_1e3_s1_rmix=dm_rmix["dropped_1e3_s1"],
                        dropped_1e3_mixed_rmix=dm_rmix["dropped_1e3_mixed"],
                        min_prob_rmix=dm_rmix["min_prob_on_lp_used"],
                        n_lp_used=dm_600["n_lp_used"],
                    )
                )

    return pd.DataFrame(rows), max_ckpt_parity_err, max_mix_parity_err, max_rmix_parity_err, max_csv_t600_err


def _aggregate_window(raw: pd.DataFrame, t_set: set[int], col_prefix: str) -> pd.DataFrame:
    sub = raw[raw["t"].isin(t_set)]
    expected_n = len(t_set)
    per_seed = (
        sub.groupby(["game", "game_seed", "arm", "train_seed"], as_index=False)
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


def load_and_summarize(manifest_path: str | Path, runs_dir: str | Path):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)

    frames = []
    for r in manifest.itertuples():
        p = runs_path / f"{r.game}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing run CSV for {r.game}: {p}")
        frames.append(pd.read_csv(p))

    raw = pd.concat(frames, ignore_index=True)
    for col in ("level", "spread", "norm_bites", "moved20"):
        vals = raw[col].astype(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite values detected in column {col}")

    passes_vals = sorted(raw["passes"].unique().tolist())
    if passes_vals != [600]:
        raise ValueError(f"Expected passes == 600, got {passes_vals}")
    passes = int(passes_vals[0])

    lam_vals = sorted(raw["lam"].unique().tolist())
    if len(lam_vals) != 1 or abs(lam_vals[0] - 0.95) > 1e-12:
        raise ValueError(f"Expected lam == 0.95, got {lam_vals}")

    expected_games = set(manifest["game"])
    found_games = set(raw["game"])
    if expected_games != found_games:
        raise ValueError(f"Game mismatch: missing {expected_games - found_games}")

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    ps_w600 = _aggregate_window(raw, set(W600_CKPTS), "w600")
    ps_w300 = _aggregate_window(raw, set(W300_CKPTS), "w300")
    ps_cpu = (
        raw[raw["t"] == 600]
        .groupby(["game", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(cpu_s_arm=("cpu_s_arm", "first"))
    )

    pol_per_seed, max_ckpt_err, max_mix_err, max_rmix_err, max_csv_err = evaluate_saved_policies(
        manifest, runs_dir, raw_df=raw
    )

    keys = ["game", "game_seed", "arm", "train_seed"]
    per_seed = (
        ps_w600.merge(ps_w300, on=keys, how="inner")
        .merge(ps_cpu, on=keys, how="inner")
        .merge(pol_per_seed, on=keys, how="inner")
    )
    expected_rows = len(manifest) * len(ARMS) * raw["train_seed"].nunique()
    if len(per_seed) != expected_rows:
        raise ValueError(f"Incomplete per-seed grid: expected {expected_rows}, got {len(per_seed)}")

    # Average across training seeds on log scale for NashConv metrics, arithmetic mean for diagnostics
    per_game = (
        per_seed.groupby(["game", "game_seed", "arm"], as_index=False)
        .agg(
            log_w600=("log_w600", "mean"),
            log_w300=("log_w300", "mean"),
            log_t600=("log_t600", "mean"),
            log_mix=("log_mix", "mean"),
            log_rmix=("log_rmix", "mean"),
            log_nc_450=("log_nc_450", "mean"),
            log_nc_500=("log_nc_500", "mean"),
            log_nc_550=("log_nc_550", "mean"),
            spread_w600=("spread_w600", "mean"),
            norm_bites_w600=("norm_bites_w600", "mean"),
            moved20_w600=("moved20_w600", "mean"),
            spread_w300=("spread_w300", "mean"),
            norm_bites_w300=("norm_bites_w300", "mean"),
            moved20_w300=("moved20_w300", "mean"),
            dropped_1e3_t600=("dropped_1e3_t600", "mean"),
            dropped_1e2_t600=("dropped_1e2_t600", "mean"),
            dropped_1e3_s0_t600=("dropped_1e3_s0_t600", "mean"),
            dropped_1e3_s1_t600=("dropped_1e3_s1_t600", "mean"),
            dropped_1e3_mixed_t600=("dropped_1e3_mixed_t600", "mean"),
            min_prob_t600=("min_prob_t600", "min"),
            dropped_1e3_mix=("dropped_1e3_mix", "mean"),
            dropped_1e2_mix=("dropped_1e2_mix", "mean"),
            dropped_1e3_s0_mix=("dropped_1e3_s0_mix", "mean"),
            dropped_1e3_s1_mix=("dropped_1e3_s1_mix", "mean"),
            dropped_1e3_mixed_mix=("dropped_1e3_mixed_mix", "mean"),
            min_prob_mix=("min_prob_mix", "min"),
            dropped_1e3_rmix=("dropped_1e3_rmix", "mean"),
            dropped_1e2_rmix=("dropped_1e2_rmix", "mean"),
            dropped_1e3_s0_rmix=("dropped_1e3_s0_rmix", "mean"),
            dropped_1e3_s1_rmix=("dropped_1e3_s1_rmix", "mean"),
            dropped_1e3_mixed_rmix=("dropped_1e3_mixed_rmix", "mean"),
            min_prob_rmix=("min_prob_rmix", "min"),
            n_lp_used=("n_lp_used", "first"),
            n_seeds=("train_seed", "nunique"),
            n_w600=("n_w600", "first"),
            n_w300=("n_w300", "first"),
            cpu_s_arm=("cpu_s_arm", "first"),
        )
    )
    for m in ("w600", "w300", "t600", "mix", "rmix"):
        per_game[f"gm_{m}"] = np.exp(per_game[f"log_{m}"])

    arm_rank = {a: i for i, a in enumerate(ARMS)}
    per_game["arm_rank"] = per_game["arm"].map(arm_rank)
    per_game = per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)

    # Trajectory diagnostic at copy boundaries t = 100, 200, ..., 600
    epoch_df = (
        raw[raw["t"] % 100 == 0]
        .groupby(["game", "arm", "t"], as_index=False)
        .agg(log_level=("log_level", "mean"))
    )
    epoch_traj = {}
    for arm in ARMS:
        sub_a = epoch_df[epoch_df["arm"] == arm]
        epoch_traj[arm] = {
            str(int(t)): float(math.exp(g["log_level"].mean()))
            for t, g in sub_a.groupby("t")
        }

    game_order = manifest.sort_values("seed")["game"].tolist()
    piv = {
        m: per_game.pivot(index="game", columns="arm", values=f"log_{m}").loc[game_order]
        for m in ("w600", "w300", "t600", "mix", "rmix")
    }

    # Per-game ratio table for transparency
    per_game_ratios = []
    for g in game_order:
        w3 = piv["w300"].loc[g]
        w6 = piv["w600"].loc[g]
        t6 = piv["t600"].loc[g]
        mx = piv["mix"].loc[g]
        rm = piv["rmix"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                a0_ctrl_w300=float(math.exp(w3["a0_ctrl"])),
                a0_pool_eq_w300=float(math.exp(w3["a0_pool_eq"])),
                a045_ctrl_w300=float(math.exp(w3["a045_ctrl"])),
                a045_pool_eq_w300=float(math.exp(w3["a045_pool_eq"])),
                a0_ctrl_w600=float(math.exp(w6["a0_ctrl"])),
                a0_pool_eq_w600=float(math.exp(w6["a0_pool_eq"])),
                a045_ctrl_w600=float(math.exp(w6["a045_ctrl"])),
                a045_pool_eq_w600=float(math.exp(w6["a045_pool_eq"])),
                a0_ctrl_t600=float(math.exp(t6["a0_ctrl"])),
                a0_pool_eq_t600=float(math.exp(t6["a0_pool_eq"])),
                a045_ctrl_t600=float(math.exp(t6["a045_ctrl"])),
                a045_pool_eq_t600=float(math.exp(t6["a045_pool_eq"])),
                a0_ctrl_mix=float(math.exp(mx["a0_ctrl"])),
                a0_pool_eq_mix=float(math.exp(mx["a0_pool_eq"])),
                a045_ctrl_mix=float(math.exp(mx["a045_ctrl"])),
                a045_pool_eq_mix=float(math.exp(mx["a045_pool_eq"])),
                a0_ctrl_rmix=float(math.exp(rm["a0_ctrl"])),
                a0_pool_eq_rmix=float(math.exp(rm["a0_pool_eq"])),
                a045_ctrl_rmix=float(math.exp(rm["a045_ctrl"])),
                a045_pool_eq_rmix=float(math.exp(rm["a045_pool_eq"])),
                u1_a0_pool_eq_over_ctrl_w600=float(math.exp(w6["a0_pool_eq"] - w6["a0_ctrl"])),
                u2_a045_pool_eq_over_ctrl_w600=float(math.exp(w6["a045_pool_eq"] - w6["a045_ctrl"])),
                u3_a0_ctrl_mix_over_t600=float(math.exp(mx["a0_ctrl"] - t6["a0_ctrl"])),
                a0_ctrl_mix_over_w600=float(math.exp(mx["a0_ctrl"] - w6["a0_ctrl"])),
                a045_ctrl_mix_over_t600=float(math.exp(mx["a045_ctrl"] - t6["a045_ctrl"])),
                a045_ctrl_mix_over_w600=float(math.exp(mx["a045_ctrl"] - w6["a045_ctrl"])),
                a0_pool_eq_mix_over_a0_ctrl_mix=float(math.exp(mx["a0_pool_eq"] - mx["a0_ctrl"])),
                a045_pool_eq_mix_over_a045_ctrl_mix=float(math.exp(mx["a045_pool_eq"] - mx["a045_ctrl"])),
                a045_ctrl_over_a0_ctrl_w600=float(math.exp(w6["a045_ctrl"] - w6["a0_ctrl"])),
                a0_ctrl_rmix_over_mix=float(math.exp(rm["a0_ctrl"] - mx["a0_ctrl"])),
                a045_ctrl_rmix_over_mix=float(math.exp(rm["a045_ctrl"] - mx["a045_ctrl"])),
            )
        )

    contrast_rows = []
    contrasts = {}

    def add_contrast(key, kind, num_label, den_label, log_num, log_den):
        res = paired_log_ratio_ci(log_num, log_den)
        contrasts[key] = res
        contrast_rows.append(
            dict(key=key, kind=kind, num=num_label, den=den_label, **res)
        )
        return res

    # Primary pre-registered contrasts (U1, U2, U3)
    u1_res = add_contrast(
        "U1_a0_pool_eq_over_a0_ctrl_w600", "primary", "a0_pool_eq(w600)", "a0_ctrl(w600)",
        piv["w600"]["a0_pool_eq"].values, piv["w600"]["a0_ctrl"].values,
    )
    u2_res = add_contrast(
        "U2_a045_pool_eq_over_a045_ctrl_w600", "primary", "a045_pool_eq(w600)", "a045_ctrl(w600)",
        piv["w600"]["a045_pool_eq"].values, piv["w600"]["a045_ctrl"].values,
    )
    u3_res = add_contrast(
        "U3_a0_ctrl_mix_over_a0_ctrl_t600", "primary", "a0_ctrl_mix", "a0_ctrl(t600)",
        piv["mix"]["a0_ctrl"].values, piv["t600"]["a0_ctrl"].values,
    )

    # Pre-specified structured secondary contrasts
    add_contrast(
        "a045_ctrl_mix_over_a045_ctrl_t600", "secondary", "a045_ctrl_mix", "a045_ctrl(t600)",
        piv["mix"]["a045_ctrl"].values, piv["t600"]["a045_ctrl"].values,
    )
    add_contrast(
        "a0_pool_eq_mix_over_a0_pool_eq_t600", "secondary", "a0_pool_eq_mix", "a0_pool_eq(t600)",
        piv["mix"]["a0_pool_eq"].values, piv["t600"]["a0_pool_eq"].values,
    )
    add_contrast(
        "a045_pool_eq_mix_over_a045_pool_eq_t600", "secondary", "a045_pool_eq_mix", "a045_pool_eq(t600)",
        piv["mix"]["a045_pool_eq"].values, piv["t600"]["a045_pool_eq"].values,
    )
    add_contrast(
        "a0_pool_eq_mix_over_a0_ctrl_mix", "secondary", "a0_pool_eq_mix", "a0_ctrl_mix",
        piv["mix"]["a0_pool_eq"].values, piv["mix"]["a0_ctrl"].values,
    )
    add_contrast(
        "a045_pool_eq_mix_over_a045_ctrl_mix", "secondary", "a045_pool_eq_mix", "a045_ctrl_mix",
        piv["mix"]["a045_pool_eq"].values, piv["mix"]["a045_ctrl"].values,
    )
    add_contrast(
        "a0_pool_eq_rmix_over_a0_ctrl_rmix", "secondary", "a0_pool_eq_rmix", "a0_ctrl_rmix",
        piv["rmix"]["a0_pool_eq"].values, piv["rmix"]["a0_ctrl"].values,
    )
    add_contrast(
        "a045_pool_eq_rmix_over_a045_ctrl_rmix", "secondary", "a045_pool_eq_rmix", "a045_ctrl_rmix",
        piv["rmix"]["a045_pool_eq"].values, piv["rmix"]["a045_ctrl"].values,
    )

    # Prominent mix/w600, rmix/mix, rmix/t600, rmix/w600, w600/w300 for all 4 arms
    for arm in ARMS:
        add_contrast(
            f"{arm}_mix_over_w600", "secondary", f"{arm}_mix", f"{arm}(w600)",
            piv["mix"][arm].values, piv["w600"][arm].values,
        )
        add_contrast(
            f"{arm}_rmix_over_mix", "secondary", f"{arm}_rmix", f"{arm}_mix",
            piv["rmix"][arm].values, piv["mix"][arm].values,
        )
        add_contrast(
            f"{arm}_rmix_over_t600", "secondary", f"{arm}_rmix", f"{arm}(t600)",
            piv["rmix"][arm].values, piv["t600"][arm].values,
        )
        add_contrast(
            f"{arm}_rmix_over_w600", "secondary", f"{arm}_rmix", f"{arm}(w600)",
            piv["rmix"][arm].values, piv["w600"][arm].values,
        )
        add_contrast(
            f"{arm}_w600_over_w300", "secondary", f"{arm}(w600)", f"{arm}(w300)",
            piv["w600"][arm].values, piv["w300"][arm].values,
        )

    # Pull-strength verification & pool effects on w300 / t600
    for m in ("w600", "w300", "t600", "mix", "rmix"):
        add_contrast(
            f"a045_ctrl_over_a0_ctrl_{m}", "secondary", f"a045_ctrl({m})", f"a0_ctrl({m})",
            piv[m]["a045_ctrl"].values, piv[m]["a0_ctrl"].values,
        )
        add_contrast(
            f"a045_pool_eq_over_a0_pool_eq_{m}", "secondary", f"a045_pool_eq({m})", f"a0_pool_eq({m})",
            piv[m]["a045_pool_eq"].values, piv[m]["a0_pool_eq"].values,
        )
    for m in ("w300", "t600"):
        add_contrast(
            f"a0_pool_eq_over_a0_ctrl_{m}", "secondary", f"a0_pool_eq({m})", f"a0_ctrl({m})",
            piv[m]["a0_pool_eq"].values, piv[m]["a0_ctrl"].values,
        )
        add_contrast(
            f"a045_pool_eq_over_a045_ctrl_{m}", "secondary", f"a045_pool_eq({m})", f"a045_ctrl({m})",
            piv[m]["a045_pool_eq"].values, piv[m]["a045_ctrl"].values,
        )

    # Cross-regime comparison: can unpulled + mix or unpulled + pool + mix match weak pull?
    add_contrast(
        "a0_ctrl_mix_over_a045_ctrl_w600", "secondary", "a0_ctrl_mix", "a045_ctrl(w600)",
        piv["mix"]["a0_ctrl"].values, piv["w600"]["a045_ctrl"].values,
    )
    add_contrast(
        "a0_pool_eq_mix_over_a045_ctrl_w600", "secondary", "a0_pool_eq_mix", "a045_ctrl(w600)",
        piv["mix"]["a0_pool_eq"].values, piv["w600"]["a045_ctrl"].values,
    )

    arm_levels = {
        m: {arm: float(math.exp(piv[m][arm].mean())) for arm in ARMS}
        for m in ("w300", "w600", "t600", "mix", "rmix")
    }

    diagnostics = {}
    for arm in ARMS:
        sub_g = per_game[per_game["arm"] == arm]
        sub_s = per_seed[per_seed["arm"] == arm]
        diagnostics[arm] = dict(
            spread_w300_mean=float(sub_g["spread_w300"].mean()),
            norm_bites_w300_mean=float(sub_g["norm_bites_w300"].mean()),
            moved20_w300_mean=float(sub_g["moved20_w300"].mean()),
            spread_w600_mean=float(sub_g["spread_w600"].mean()),
            norm_bites_w600_mean=float(sub_g["norm_bites_w600"].mean()),
            moved20_w600_mean=float(sub_g["moved20_w600"].mean()),
            dropped_1e3_t600_mean=float(sub_g["dropped_1e3_t600"].mean()),
            dropped_1e3_t600_max=float(sub_s["dropped_1e3_t600"].max()),
            dropped_1e2_t600_mean=float(sub_g["dropped_1e2_t600"].mean()),
            dropped_1e3_s0_t600_mean=float(sub_g["dropped_1e3_s0_t600"].mean()),
            dropped_1e3_s1_t600_mean=float(sub_g["dropped_1e3_s1_t600"].mean()),
            dropped_1e3_mixed_t600_mean=float(sub_g["dropped_1e3_mixed_t600"].mean()),
            min_prob_t600_min=float(sub_s["min_prob_t600"].min()),
            dropped_1e3_mix_mean=float(sub_g["dropped_1e3_mix"].mean()),
            dropped_1e3_mix_max=float(sub_s["dropped_1e3_mix"].max()),
            dropped_1e2_mix_mean=float(sub_g["dropped_1e2_mix"].mean()),
            dropped_1e3_s0_mix_mean=float(sub_g["dropped_1e3_s0_mix"].mean()),
            dropped_1e3_s1_mix_mean=float(sub_g["dropped_1e3_s1_mix"].mean()),
            dropped_1e3_mixed_mix_mean=float(sub_g["dropped_1e3_mixed_mix"].mean()),
            min_prob_mix_min=float(sub_s["min_prob_mix"].min()),
            dropped_1e3_rmix_mean=float(sub_g["dropped_1e3_rmix"].mean()),
            dropped_1e3_rmix_max=float(sub_s["dropped_1e3_rmix"].max()),
            dropped_1e2_rmix_mean=float(sub_g["dropped_1e2_rmix"].mean()),
            dropped_1e3_s0_rmix_mean=float(sub_g["dropped_1e3_s0_rmix"].mean()),
            dropped_1e3_s1_rmix_mean=float(sub_g["dropped_1e3_s1_rmix"].mean()),
            dropped_1e3_mixed_rmix_mean=float(sub_g["dropped_1e3_mixed_rmix"].mean()),
            min_prob_rmix_min=float(sub_s["min_prob_rmix"].min()),
            cpu_s_arm_total=float(sub_g["cpu_s_arm"].sum()),
        )

    summary = dict(
        passes=passes,
        lam=float(lam_vals[0]),
        stages=G24.STAGES,
        actions=G24.ACTIONS,
        k_types=G24.K_TYPES,
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        mix_ckpts=list(MIX_CKPTS),
        uniform_weights=list(G24.UNIFORM_MIX_WEIGHTS),
        recency_weights=list(G24.RECENCY_MIX_WEIGHTS),
        n_ckpts_w600=len(W600_CKPTS),
        n_ckpts_w300=len(W300_CKPTS),
        w600_ckpts=list(W600_CKPTS),
        w300_ckpts=list(W300_CKPTS),
        total_trainer_cpu_s=float(per_game["cpu_s_arm"].sum()),
        max_ckpt_parity_err=float(max_ckpt_err),
        max_mix_parity_err=float(max_mix_err),
        max_rmix_parity_err=float(max_rmix_err),
        max_csv_t600_err=float(max_csv_err),
        arm_levels=arm_levels,
        epoch_trajectory=epoch_traj,
        diagnostics=diagnostics,
        contrasts=contrasts,
        per_game_ratios=per_game_ratios,
        verdicts=dict(
            U1=dict(
                verdict=verdict_u1(u1_res),
                contrast="a0_pool_eq / a0_ctrl on w600 (alpha=0.0, matched learner samples)",
                **u1_res,
            ),
            U2=dict(
                verdict=verdict_u2(u2_res),
                contrast="a045_pool_eq / a045_ctrl on w600 (alpha=0.045, matched learner samples)",
                **u2_res,
            ),
            U3=dict(
                verdict=verdict_u3(u3_res),
                contrast="a0_ctrl_mix / a0_ctrl_t600 on exact NashConv at t=600 (alpha=0.0)",
                **u3_res,
            ),
        ),
    )

    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary


def print_trial_report(manifest_path: str | Path, runs_dir: str | Path):
    """Single-game trial verification report (no t-CIs)."""
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    raw = pd.concat([pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    pol_df, max_ck, max_mx, max_rmx, max_csv = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)

    total_cpu = float(raw.groupby(["game", "arm"])["cpu_s_arm"].first().sum())
    print("=" * 98)
    print(
        f"T24 TRIAL CHECK | games={manifest['game'].tolist()} | total_arm_cpu={total_cpu:.2f}s "
        f"(8-game proj={8*total_cpu:.1f}s = {8*total_cpu/3600:.3f} core-hr)"
    )
    print(
        f"  Exact cross-checks: max_ckpt={max_ck:.3e} (<=1e-12) | "
        f"max_mix={max_mx:.3e} (<=1e-12) | max_rmix={max_rmx:.3e} (<=1e-12) | max_csv_t600={max_csv:.3e}"
    )
    print("=" * 98)
    for arm in ARMS:
        sub_r3 = raw[(raw["arm"] == arm) & (raw["t"].isin(W300_CKPTS))]
        sub_r6 = raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))]
        w300_gm = math.exp(sub_r3.groupby("train_seed")["log_level"].mean().mean())
        w600_gm = math.exp(sub_r6.groupby("train_seed")["log_level"].mean().mean())
        sub_p = pol_df[pol_df["arm"] == arm]
        t600_gm = math.exp(sub_p["log_t600"].mean())
        mix_gm = math.exp(sub_p["log_mix"].mean())
        rmix_gm = math.exp(sub_p["log_rmix"].mean())
        print(
            f"  {arm:12s} | w300={w300_gm:.4e} | w600={w600_gm:.4e} | t600={t600_gm:.4e} | "
            f"mix={mix_gm:.4e} (mix/t600={mix_gm/t600_gm:.3f}, mix/w600={mix_gm/w600_gm:.3f}) | "
            f"rmix={rmix_gm:.4e} (rmix/mix={rmix_gm/mix_gm:.3f})"
        )


def print_report(summary: dict):
    print("=" * 98)
    print(
        f"T24 SUMMARY | stages={summary['stages']} A={summary['actions']} types={summary['k_types']} "
        f"| passes={summary['passes']} lam={summary['lam']} | n={summary['n_games']} "
        f"seeds={summary['train_seeds']} | mix_ckpts={summary['mix_ckpts']}"
    )
    print(
        f"  Exact parity: max_ckpt={summary['max_ckpt_parity_err']:.3e}, "
        f"max_mix={summary['max_mix_parity_err']:.3e}, "
        f"max_rmix={summary['max_rmix_parity_err']:.3e} (all <=1e-12), "
        f"max_csv_t600={summary['max_csv_t600_err']:.3e} | "
        f"trainer_cpu={summary['total_trainer_cpu_s']:.1f}s ({summary['total_trainer_cpu_s']/3600:.3f} core-hr)"
    )
    print("=" * 98)

    print("\n--- Geometric Mean NashConv Levels (n = 8 games) ---")
    for m in ("w300", "w600", "t600", "mix", "rmix"):
        lv = summary["arm_levels"][m]
        print(f"  {m:5s}: " + "   ".join(f"{a}={lv[a]:.4e}" for a in ARMS))

    print("\n--- Primary & Structured Secondary Contrasts (df = 7, paired 95% t-CI) ---")
    show_keys = (
        "U1_a0_pool_eq_over_a0_ctrl_w600",
        "U2_a045_pool_eq_over_a045_ctrl_w600",
        "U3_a0_ctrl_mix_over_a0_ctrl_t600",
        "a0_ctrl_mix_over_w600",
        "a045_ctrl_mix_over_a045_ctrl_t600",
        "a045_ctrl_mix_over_w600",
        "a0_pool_eq_mix_over_a0_pool_eq_t600",
        "a0_pool_eq_mix_over_w600",
        "a045_pool_eq_mix_over_a045_pool_eq_t600",
        "a045_pool_eq_mix_over_w600",
        "a0_pool_eq_mix_over_a0_ctrl_mix",
        "a045_pool_eq_mix_over_a045_ctrl_mix",
        "a0_ctrl_rmix_over_mix",
        "a0_pool_eq_rmix_over_mix",
        "a045_ctrl_rmix_over_mix",
        "a045_pool_eq_rmix_over_mix",
        "a045_ctrl_over_a0_ctrl_w600",
        "a045_ctrl_over_a0_ctrl_mix",
        "a0_ctrl_w600_over_w300",
        "a0_pool_eq_w600_over_w300",
        "a045_ctrl_w600_over_w300",
        "a045_pool_eq_w600_over_w300",
    )
    for k in show_keys:
        r = summary["contrasts"][k]
        print(
            f"  {k:40s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
            f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
        )

    print("\n--- Secondary Diagnostics (t=600 vs mix vs rmix; dropped_1e3/1e2 & training stats) ---")
    for arm in ARMS:
        d = summary["diagnostics"][arm]
        print(
            f"  {arm:12s} | drop1e3 t600={d['dropped_1e3_t600_mean']:.4f} -> mix={d['dropped_1e3_mix_mean']:.4f} "
            f"-> rmix={d['dropped_1e3_rmix_mean']:.4f} "
            f"| drop1e2 t600={d['dropped_1e2_t600_mean']:.4f} -> mix={d['dropped_1e2_mix_mean']:.4f} "
            f"| spread={d['spread_w600_mean']:.4f} bites={d['norm_bites_w600_mean']:.4f} moved20={d['moved20_w600_mean']:.4f}"
        )

    print("\n=== PRE-REGISTERED VERDICTS (df = 7, paired 95% t-CI) ===")
    for k in ("U1", "U2", "U3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:26s} | {v['contrast']} = {v['ratio']:.3f} "
            f"[{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th24")
    ap.add_argument("--trial", action="store_true", help="single-game trial diagnostic report")
    args = ap.parse_args()

    if args.trial:
        print_trial_report(args.manifest, args.runs)
        return

    manifest, per_game, contrasts_df, ratios_df, summary = load_and_summarize(
        args.manifest, args.runs
    )
    print_report(summary)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        m_clean = manifest.drop(columns=[c for c in ("json_path", "num_key", "col_sig") if c in manifest.columns])
        m_clean.to_csv(out / f"{args.prefix}-games.csv", index=False)
        per_game.to_csv(out / f"{args.prefix}-per-game.csv", index=False)
        contrasts_df.to_csv(out / f"{args.prefix}-contrasts.csv", index=False)
        ratios_df.to_csv(out / f"{args.prefix}-ratios.csv", index=False)
        (out / f"{args.prefix}-summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"\nExported results to {out}/{args.prefix}-*.csv and {args.prefix}-summary.json")


if __name__ == "__main__":
    main()
