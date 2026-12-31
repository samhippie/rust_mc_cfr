"""Topic T28: Pre-registered reader and statistical analyzer for long-horizon (passes=1,200)
& annealed entropy (0.045 -> 0.005) vs static uniform entropy (0.045) and moving-anchor
magnetic pull (alpha in {0.045, 0.10}, every=100, share=0.05) on stages=2, actions=5, types=2
cyclic games (NI=104, L=2,500).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Computes:
  - Mid-horizon w600 (17 checkpoints t % 7 == 0 in (480, 600]; slower-LR decay 0.64 -> 0.55 * lr_0)
  - Primary end-of-schedule w1200 (34 checkpoints t % 7 == 0 in (960, 1200]; matched final-fifth LR 0.28 -> 0.10 * lr_0)
  - Full epoch trajectory at t = 100, 200, ..., 1,200
  - Exact sequence-form NashConv / range at t in {600, 900, 1000, 1100, 1200} and for exact uniform
    Kuhn mixture x_mix = (1/4) sum_{t in {900,1000,1100,1200}} x(sigma_t), cross-verified against
    t29_learn.Game.nash_conv to <= 1e-12 on EVERY (game, arm, seed), plus exact zero-drift check
    between ent045_anneal and ent045_static through t = 600.
  - Exact paired df = 7 95% t-CIs (t_{0.975,7} = 2.364624...) across n = 8 games (after averaging
    the 2 training seeds on log scale) for pre-registered primary hypotheses Y1, Y2, Y3 and
    pre-specified structured secondary contrasts.

CLI:
    python th28_read.py --manifest F:/claude-hdd-scratch/theory/T28/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T28/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th28
    python th28_read.py --manifest F:/claude-hdd-scratch/theory/T28/trial/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T28/trial_runs --trial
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
import th28_games as G28  # noqa: E402

ARMS = ("ent045_static", "ent045_anneal", "mag045", "mag100")
SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
MIX_CKPTS = (900, 1000, 1100, 1200)
FLOOR = 1e-17
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)
EPOCH_T = tuple(range(100, 1201, 100))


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


def verdict_y1(res: dict) -> str:
    """Y1 (ent045_anneal / ent045_static on w1200): ANNEALING CUTS QRE FLOOR < 0.85, ANNEALING HURTS > 1.15."""
    if res["ci_hi"] < 0.85:
        return "ANNEALING CUTS QRE FLOOR"
    if res["ci_lo"] > 1.15:
        return "ANNEALING HURTS"
    return "UNDECIDED"


def verdict_y2(res: dict) -> str:
    """Y2 (mag100 / ent045_static on w1200): STRONG MAGNET BEATS STATIC ENTROPY < 0.85, STATIC ENTROPY STILL BEATS STRONG MAGNET > 1.15."""
    if res["ci_hi"] < 0.85:
        return "STRONG MAGNET BEATS STATIC ENTROPY"
    if res["ci_lo"] > 1.15:
        return "STATIC ENTROPY STILL BEATS STRONG MAGNET"
    return "UNDECIDED"


def verdict_y3(res: dict) -> str:
    """Y3 (ent045_anneal / mag100 on w1200): ANNEALED ENTROPY BEATS STRONG MAGNET < 0.85, STRONG MAGNET BEATS ANNEALED ENTROPY > 1.15."""
    if res["ci_hi"] < 0.85:
        return "ANNEALED ENTROPY BEATS STRONG MAGNET"
    if res["ci_lo"] > 1.15:
        return "STRONG MAGNET BEATS ANNEALED ENTROPY"
    return "UNDECIDED"


def evaluate_saved_policies(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    """Evaluate exact t=600, t=1200, and uniform Kuhn-mixed (*_mix over {900,1000,1100,1200})
    NashConv and dropped_1e3/1e2, cross-verifying EVERY single saved checkpoint & mixture against
    t29_learn (<= 1e-12), CSV t=600 & t=1200 (<= 1e-6), and exact zero drift between
    ent045_anneal and ent045_static at t=600.
    """
    runs_path = Path(runs_dir)
    csv_lookup: dict[tuple[str, str, int, int], float] = {}
    if raw_df is not None:
        sub = raw_df[raw_df["t"].isin({600, 1200})]
        for r in sub.itertuples():
            csv_lookup[(r.game, r.arm, int(r.train_seed), int(r.t))] = float(r.level)

    rows = []
    max_ckpt_parity_err = 0.0
    max_mix_parity_err = 0.0
    max_csv_t600_err = 0.0
    max_csv_t1200_err = 0.0
    max_anneal_t600_pol_diff = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G28.build_th_game(game_seed)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP solve error on {game_name}: {sol.nash_conv}"
        rng = float(g_th.range)
        assert abs(rng - 2.0) <= 1e-12

        # Verify exact bit-for-bit equality between ent045_anneal and ent045_static at t = 600
        stat_seeds = payload["arms"]["ent045_static"]["seeds"]
        ann_seeds = payload["arms"]["ent045_anneal"]["seeds"]
        for seed_str in stat_seeds:
            p_stat = np.asarray(stat_seeds[seed_str]["ckpts"]["600"], dtype=float)
            p_ann = np.asarray(ann_seeds[seed_str]["ckpts"]["600"], dtype=float)
            diff_600 = float(np.max(np.abs(p_stat - p_ann)))
            max_anneal_t600_pol_diff = max(max_anneal_t600_pol_diff, diff_600)
            if diff_600 != 0.0:
                raise AssertionError(
                    f"ent045_anneal drifted from ent045_static at t=600 on {game_name}/seed={seed_str}: diff={diff_600:.3e}"
                )

        for arm in ARMS:
            arm_block = payload["arms"][arm]
            for seed_str, sdata in arm_block["seeds"].items():
                train_seed = int(seed_str)
                ckpts_pol = sdata["ckpts"]
                t29_ckpt_nc = sdata["t29_ckpt_nc"]
                t29_mix_nc = float(sdata["t29_mix_nc"])

                sigmas_by_ck = {}
                th_ckpt_nc = {}
                for ck in SAVE_CKPTS:
                    ck_str = str(ck)
                    sig = G28.map_t29_to_th_sigma(g_th, ckpts_pol[ck_str])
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
                    sigmas_by_ck[ck] = sig

                nc_600 = th_ckpt_nc[600]
                nc_1200 = th_ckpt_nc[1200]
                if (game_name, arm, train_seed, 600) in csv_lookup:
                    err_c6 = abs(nc_600 - csv_lookup[(game_name, arm, train_seed, 600)])
                    max_csv_t600_err = max(max_csv_t600_err, err_c6)
                    if err_c6 > 1e-6:
                        raise AssertionError(
                            f"Policy vs CSV t=600 mismatch on {game_name}/{arm}/{train_seed}: diff={err_c6:.3e}"
                        )
                if (game_name, arm, train_seed, 1200) in csv_lookup:
                    err_c12 = abs(nc_1200 - csv_lookup[(game_name, arm, train_seed, 1200)])
                    max_csv_t1200_err = max(max_csv_t1200_err, err_c12)
                    if err_c12 > 1e-6:
                        raise AssertionError(
                            f"Policy vs CSV t=1200 mismatch on {game_name}/{arm}/{train_seed}: diff={err_c12:.3e}"
                        )

                # Exact uniform Kuhn mixture over {900, 1000, 1100, 1200} (1/4 each)
                sigmas_for_mix = [sigmas_by_ck[ck] for ck in MIX_CKPTS]
                x_mix, sigma_mix = G28.kuhn_weighted_mix_plans(g_th, sigmas_for_mix, G28.UNIFORM_MIX_WEIGHTS)
                nc_mix = float(g_th.nash_conv(x_mix) / rng)
                err_mix = abs(nc_mix - t29_mix_nc)
                max_mix_parity_err = max(max_mix_parity_err, err_mix)
                if err_mix > 1e-12:
                    raise AssertionError(
                        f"Uniform Kuhn mixture NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                        f"th={nc_mix:.15e}, t29={t29_mix_nc:.15e}, diff={err_mix:.3e}"
                    )

                dm_600 = G28.dropped_metrics(g_th, sol, sigmas_by_ck[600], sigma_thresh=0.02)
                dm_1200 = G28.dropped_metrics(g_th, sol, sigmas_by_ck[1200], sigma_thresh=0.02)
                dm_mix = G28.dropped_metrics(g_th, sol, sigma_mix, sigma_thresh=0.02)

                rows.append(
                    dict(
                        game=game_name,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        nc_t600=nc_600,
                        nc_900=th_ckpt_nc[900],
                        nc_1000=th_ckpt_nc[1000],
                        nc_1100=th_ckpt_nc[1100],
                        nc_t1200=nc_1200,
                        nc_mix=nc_mix,
                        log_t600=math.log(max(nc_600, FLOOR)),
                        log_nc_900=math.log(max(th_ckpt_nc[900], FLOOR)),
                        log_nc_1000=math.log(max(th_ckpt_nc[1000], FLOOR)),
                        log_nc_1100=math.log(max(th_ckpt_nc[1100], FLOOR)),
                        log_t1200=math.log(max(nc_1200, FLOOR)),
                        log_mix=math.log(max(nc_mix, FLOOR)),
                        mix_over_t1200=nc_mix / max(nc_1200, FLOOR),
                        ckpt_parity_err=max(abs(th_ckpt_nc[c] - float(t29_ckpt_nc[str(c)])) for c in SAVE_CKPTS),
                        mix_parity_err=err_mix,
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
        max_csv_t600_err=float(max_csv_t600_err),
        max_csv_t1200_err=float(max_csv_t1200_err),
        max_anneal_t600_pol_diff=float(max_anneal_t600_pol_diff),
    )
    return pd.DataFrame(rows), parity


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


def check_anneal_pre600_csv_parity(raw: pd.DataFrame) -> float:
    """Assert ent045_anneal and ent045_static have identical CSV levels for every t <= 600."""
    pre = raw[raw["t"] <= 600]
    p_stat = pre[pre["arm"] == "ent045_static"].set_index(["game", "train_seed", "t"])["level"].astype(float)
    p_ann = pre[pre["arm"] == "ent045_anneal"].set_index(["game", "train_seed", "t"])["level"].astype(float)
    if not p_stat.index.equals(p_ann.index):
        raise AssertionError("Index mismatch between ent045_static and ent045_anneal for t <= 600!")
    diff = float((p_stat - p_ann).abs().max())
    if diff != 0.0:
        raise AssertionError(f"Non-zero CSV drift between ent045_anneal and ent045_static for t <= 600: {diff:.3e}")
    return diff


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
    if passes_vals != [1200]:
        raise ValueError(f"Expected passes == 1200, got {passes_vals}")
    passes = int(passes_vals[0])

    lam_vals = sorted(raw["lam"].unique().tolist())
    if len(lam_vals) != 1 or abs(lam_vals[0] - 0.95) > 1e-12:
        raise ValueError(f"Expected lam == 0.95, got {lam_vals}")

    expected_games = set(manifest["game"])
    found_games = set(raw["game"])
    if expected_games != found_games:
        raise ValueError(f"Game mismatch: missing {expected_games - found_games}")

    max_anneal_pre600_csv_diff = check_anneal_pre600_csv_parity(raw)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    ps_w600 = _aggregate_window(raw, set(W600_CKPTS), "w600")
    ps_w1200 = _aggregate_window(raw, set(W1200_CKPTS), "w1200")
    ps_cpu = (
        raw[raw["t"] == 1200]
        .groupby(["game", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(cpu_s_game=("cpu_s_game", "first"))
    )

    pol_per_seed, parity = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)
    parity["max_anneal_pre600_csv_diff"] = float(max_anneal_pre600_csv_diff)

    keys = ["game", "game_seed", "arm", "train_seed"]
    per_seed = (
        ps_w600.merge(ps_w1200, on=keys, how="inner")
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

    # Full epoch trajectory at t = 100, 200, ..., 1200 (log-averaged across seeds, then across games)
    epoch_df = (
        raw[raw["t"].isin(set(EPOCH_T))]
        .groupby(["game", "arm", "t"], as_index=False)
        .agg(log_level=("log_level", "mean"))
    )
    epoch_traj = {}
    for arm in ARMS:
        sub_a = epoch_df[epoch_df["arm"] == arm]
        found_t = sorted(int(x) for x in sub_a["t"].unique())
        if found_t != list(EPOCH_T):
            raise ValueError(f"Missing epoch checkpoints for {arm}: got {found_t}")
        epoch_traj[arm] = {
            str(int(t)): float(math.exp(g["log_level"].mean()))
            for t, g in sub_a.groupby("t")
        }

    game_order = manifest.sort_values("seed")["game"].tolist()
    piv = {
        m: per_game.pivot(index="game", columns="arm", values=f"log_{m}").loc[game_order]
        for m in ("w600", "w1200", "t600", "t1200", "mix")
    }

    # Per-game ratio table for transparency
    per_game_ratios = []
    for g in game_order:
        w6 = piv["w600"].loc[g]
        w12 = piv["w1200"].loc[g]
        t6 = piv["t600"].loc[g]
        t12 = piv["t1200"].loc[g]
        mx = piv["mix"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                ent045_static_w600=float(math.exp(w6["ent045_static"])),
                ent045_anneal_w600=float(math.exp(w6["ent045_anneal"])),
                mag045_w600=float(math.exp(w6["mag045"])),
                mag100_w600=float(math.exp(w6["mag100"])),
                ent045_static_w1200=float(math.exp(w12["ent045_static"])),
                ent045_anneal_w1200=float(math.exp(w12["ent045_anneal"])),
                mag045_w1200=float(math.exp(w12["mag045"])),
                mag100_w1200=float(math.exp(w12["mag100"])),
                ent045_static_t600=float(math.exp(t6["ent045_static"])),
                ent045_anneal_t600=float(math.exp(t6["ent045_anneal"])),
                mag045_t600=float(math.exp(t6["mag045"])),
                mag100_t600=float(math.exp(t6["mag100"])),
                ent045_static_t1200=float(math.exp(t12["ent045_static"])),
                ent045_anneal_t1200=float(math.exp(t12["ent045_anneal"])),
                mag045_t1200=float(math.exp(t12["mag045"])),
                mag100_t1200=float(math.exp(t12["mag100"])),
                ent045_static_mix=float(math.exp(mx["ent045_static"])),
                ent045_anneal_mix=float(math.exp(mx["ent045_anneal"])),
                mag045_mix=float(math.exp(mx["mag045"])),
                mag100_mix=float(math.exp(mx["mag100"])),
                y1_ent045_anneal_over_ent045_static_w1200=float(math.exp(w12["ent045_anneal"] - w12["ent045_static"])),
                y2_mag100_over_ent045_static_w1200=float(math.exp(w12["mag100"] - w12["ent045_static"])),
                y3_ent045_anneal_over_mag100_w1200=float(math.exp(w12["ent045_anneal"] - w12["mag100"])),
                mag045_over_ent045_static_w600=float(math.exp(w6["mag045"] - w6["ent045_static"])),
                mag045_over_ent045_static_w1200=float(math.exp(w12["mag045"] - w12["ent045_static"])),
                mag100_over_mag045_w1200=float(math.exp(w12["mag100"] - w12["mag045"])),
                ent045_static_w1200_over_w600=float(math.exp(w12["ent045_static"] - w6["ent045_static"])),
                ent045_anneal_w1200_over_w600=float(math.exp(w12["ent045_anneal"] - w6["ent045_anneal"])),
                mag045_w1200_over_w600=float(math.exp(w12["mag045"] - w6["mag045"])),
                mag100_w1200_over_w600=float(math.exp(w12["mag100"] - w6["mag100"])),
            )
        )

    contrast_rows = []
    contrasts = {}

    def add_contrast(key, kind, num_label, den_label, log_num, log_den):
        res = paired_log_ratio_ci(log_num, log_den)
        contrasts[key] = res
        contrast_rows.append(dict(key=key, kind=kind, num=num_label, den=den_label, **res))
        return res

    # Primary pre-registered contrasts (Y1, Y2, Y3 on w1200)
    y1_res = add_contrast(
        "Y1_ent045_anneal_over_ent045_static_w1200",
        "primary",
        "ent045_anneal(w1200)",
        "ent045_static(w1200)",
        piv["w1200"]["ent045_anneal"].values,
        piv["w1200"]["ent045_static"].values,
    )
    y2_res = add_contrast(
        "Y2_mag100_over_ent045_static_w1200",
        "primary",
        "mag100(w1200)",
        "ent045_static(w1200)",
        piv["w1200"]["mag100"].values,
        piv["w1200"]["ent045_static"].values,
    )
    y3_res = add_contrast(
        "Y3_ent045_anneal_over_mag100_w1200",
        "primary",
        "ent045_anneal(w1200)",
        "mag100(w1200)",
        piv["w1200"]["ent045_anneal"].values,
        piv["w1200"]["mag100"].values,
    )

    # Pre-specified structured secondary contrasts
    add_contrast(
        "mag045_over_ent045_static_w600",
        "secondary",
        "mag045(w600)",
        "ent045_static(w600)",
        piv["w600"]["mag045"].values,
        piv["w600"]["ent045_static"].values,
    )
    add_contrast(
        "mag045_over_ent045_static_w1200",
        "secondary",
        "mag045(w1200)",
        "ent045_static(w1200)",
        piv["w1200"]["mag045"].values,
        piv["w1200"]["ent045_static"].values,
    )
    add_contrast(
        "mag100_over_mag045_w600",
        "secondary",
        "mag100(w600)",
        "mag045(w600)",
        piv["w600"]["mag100"].values,
        piv["w600"]["mag045"].values,
    )
    add_contrast(
        "mag100_over_mag045_w1200",
        "secondary",
        "mag100(w1200)",
        "mag045(w1200)",
        piv["w1200"]["mag100"].values,
        piv["w1200"]["mag045"].values,
    )
    add_contrast(
        "mag100_over_ent045_static_w600",
        "secondary",
        "mag100(w600)",
        "ent045_static(w600)",
        piv["w600"]["mag100"].values,
        piv["w600"]["ent045_static"].values,
    )
    add_contrast(
        "ent045_anneal_over_mag045_w1200",
        "secondary",
        "ent045_anneal(w1200)",
        "mag045(w1200)",
        piv["w1200"]["ent045_anneal"].values,
        piv["w1200"]["mag045"].values,
    )

    # Exact Kuhn mix and t=1200 ratios for all 6 arm pairs
    pairs = (
        ("ent045_anneal", "ent045_static"),
        ("mag100", "ent045_static"),
        ("ent045_anneal", "mag100"),
        ("mag045", "ent045_static"),
        ("mag100", "mag045"),
        ("ent045_anneal", "mag045"),
    )
    for m in ("mix", "t1200"):
        for num_a, den_a in pairs:
            add_contrast(
                f"{num_a}_over_{den_a}_{m}",
                "secondary",
                f"{num_a}({m})",
                f"{den_a}({m})",
                piv[m][num_a].values,
                piv[m][den_a].values,
            )

    # Within-arm horizon slopes and Kuhn-mix gains for all 4 arms
    for arm in ARMS:
        add_contrast(
            f"{arm}_w1200_over_w600",
            "secondary",
            f"{arm}(w1200)",
            f"{arm}(w600)",
            piv["w1200"][arm].values,
            piv["w600"][arm].values,
        )
        add_contrast(
            f"{arm}_t1200_over_t600",
            "secondary",
            f"{arm}(t1200)",
            f"{arm}(t600)",
            piv["t1200"][arm].values,
            piv["t600"][arm].values,
        )
        add_contrast(
            f"{arm}_mix_over_t1200",
            "secondary",
            f"{arm}(mix)",
            f"{arm}(t1200)",
            piv["mix"][arm].values,
            piv["t1200"][arm].values,
        )
        add_contrast(
            f"{arm}_mix_over_w1200",
            "secondary",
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

    summary = dict(
        passes=passes,
        lam=float(lam_vals[0]),
        stages=G28.STAGES,
        actions=G28.ACTIONS,
        k_types=G28.K_TYPES,
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        save_ckpts=list(SAVE_CKPTS),
        mix_ckpts=list(MIX_CKPTS),
        uniform_weights=list(G28.UNIFORM_MIX_WEIGHTS),
        n_ckpts_w600=len(W600_CKPTS),
        n_ckpts_w1200=len(W1200_CKPTS),
        w600_ckpts=list(W600_CKPTS),
        w1200_ckpts=list(W1200_CKPTS),
        total_trainer_cpu_s=total_trainer_cpu_s,
        **parity,
        arm_levels=arm_levels,
        epoch_trajectory=epoch_traj,
        diagnostics=diagnostics,
        contrasts=contrasts,
        per_game_ratios=per_game_ratios,
        verdicts=dict(
            Y1=dict(
                verdict=verdict_y1(y1_res),
                contrast="ent045_anneal / ent045_static on w1200 (single-axis entropy annealing 0.045 -> 0.005)",
                **y1_res,
            ),
            Y2=dict(
                verdict=verdict_y2(y2_res),
                contrast="mag100 / ent045_static on w1200 (strong moving magnet alpha=0.10 vs static entropy 0.045)",
                **y2_res,
            ),
            Y3=dict(
                verdict=verdict_y3(y3_res),
                contrast="ent045_anneal / mag100 on w1200 (annealed entropy 0.045 -> 0.005 vs strong moving magnet alpha=0.10)",
                **y3_res,
            ),
        ),
    )

    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary


def print_trial_report(manifest_path: str | Path, runs_dir: str | Path):
    """Single-game trial verification report (no t-CIs)."""
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    raw = pd.concat([pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    max_pre600_csv = check_anneal_pre600_csv_parity(raw)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    pol_df, parity = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)

    total_cpu = float(raw.groupby("game")["cpu_s_game"].first().sum())
    print("=" * 104)
    print(
        f"T28 TRIAL CHECK | games={manifest['game'].tolist()} | trial_cpu={total_cpu:.2f}s "
        f"(8-game proj={8*total_cpu:.1f}s = {8*total_cpu/3600:.4f} core-hr | 9x={9*total_cpu:.1f}s)"
    )
    print(
        f"  Exact cross-checks: max_ckpt={parity['max_ckpt_parity_err']:.3e} (<=1e-12) | "
        f"max_mix={parity['max_mix_parity_err']:.3e} (<=1e-12) | "
        f"max_csv_t600={parity['max_csv_t600_err']:.3e} | max_csv_t1200={parity['max_csv_t1200_err']:.3e} | "
        f"pre600_csv_diff={max_pre600_csv:.3e} | t600_pol_diff={parity['max_anneal_t600_pol_diff']:.3e}"
    )
    print("=" * 104)
    for arm in ARMS:
        sub_r6 = raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))]
        sub_r12 = raw[(raw["arm"] == arm) & (raw["t"].isin(W1200_CKPTS))]
        w600_gm = math.exp(sub_r6.groupby("train_seed")["log_level"].mean().mean())
        w1200_gm = math.exp(sub_r12.groupby("train_seed")["log_level"].mean().mean())
        sub_p = pol_df[pol_df["arm"] == arm]
        t600_gm = math.exp(sub_p["log_t600"].mean())
        t1200_gm = math.exp(sub_p["log_t1200"].mean())
        mix_gm = math.exp(sub_p["log_mix"].mean())
        d600 = float(sub_p["dropped_1e3_t600"].mean())
        d1200 = float(sub_p["dropped_1e3_t1200"].mean())
        print(
            f"  {arm:14s} | w600={w600_gm:.4e} | w1200={w1200_gm:.4e} ({w1200_gm/w600_gm:.3f}x) | "
            f"t600={t600_gm:.4e} | t1200={t1200_gm:.4e} | mix={mix_gm:.4e} | "
            f"drop1e3={d600:.4f}->{d1200:.4f}"
        )


def print_report(summary: dict):
    print("=" * 104)
    print(
        f"T28 SUMMARY | stages={summary['stages']} A={summary['actions']} types={summary['k_types']} "
        f"| passes={summary['passes']} lam={summary['lam']} | n={summary['n_games']} "
        f"seeds={summary['train_seeds']} | mix_ckpts={summary['mix_ckpts']}"
    )
    print(
        f"  Exact parity: max_ckpt={summary['max_ckpt_parity_err']:.3e}, "
        f"max_mix={summary['max_mix_parity_err']:.3e} (all <=1e-12), "
        f"max_csv_t600={summary['max_csv_t600_err']:.3e}, max_csv_t1200={summary['max_csv_t1200_err']:.3e}, "
        f"anneal_pre600_csv={summary['max_anneal_pre600_csv_diff']:.3e}, t600_pol={summary['max_anneal_t600_pol_diff']:.3e}"
    )
    print(
        f"  Trainer CPU: {summary['total_trainer_cpu_s']:.1f}s ({summary['total_trainer_cpu_s']/3600:.4f} core-hr)"
    )
    print("=" * 104)

    print("\n--- Geometric Mean NashConv Levels (n = 8 games) ---")
    for m in ("w600", "w1200", "t600", "t1200", "mix"):
        lv = summary["arm_levels"][m]
        print(f"  {m:6s}: " + "   ".join(f"{a}={lv[a]:.4e}" for a in ARMS))

    print("\n--- Full Epoch Trajectory (t = 100..1,200, geometric mean across n = 8 games) ---")
    hdr = "  " + f"{'arm':14s}" + "".join(f"{t:10d}" for t in EPOCH_T)
    print(hdr)
    for arm in ARMS:
        tr = summary["epoch_trajectory"][arm]
        print("  " + f"{arm:14s}" + "".join(f"{tr[str(t)]:10.4f}" for t in EPOCH_T))

    print("\n--- Primary & Structured Secondary Contrasts (df = 7, paired 95% t-CI) ---")
    show_keys = (
        "Y1_ent045_anneal_over_ent045_static_w1200",
        "Y2_mag100_over_ent045_static_w1200",
        "Y3_ent045_anneal_over_mag100_w1200",
        "mag045_over_ent045_static_w600",
        "mag045_over_ent045_static_w1200",
        "mag100_over_mag045_w600",
        "mag100_over_mag045_w1200",
        "mag100_over_ent045_static_w600",
        "ent045_anneal_over_mag045_w1200",
        "ent045_anneal_over_ent045_static_mix",
        "mag100_over_ent045_static_mix",
        "ent045_anneal_over_mag100_mix",
        "mag045_over_ent045_static_mix",
        "mag100_over_mag045_mix",
        "ent045_anneal_over_mag045_mix",
        "ent045_static_w1200_over_w600",
        "ent045_anneal_w1200_over_w600",
        "mag045_w1200_over_w600",
        "mag100_w1200_over_w600",
        "ent045_static_mix_over_t1200",
        "ent045_anneal_mix_over_t1200",
        "mag045_mix_over_t1200",
        "mag100_mix_over_t1200",
    )
    for k in show_keys:
        r = summary["contrasts"][k]
        print(
            f"  {k:44s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
            f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
        )

    print("\n--- Secondary Diagnostics (dropped_1e3 at t=600 -> t=1200 -> mix & training stats) ---")
    for arm in ARMS:
        d = summary["diagnostics"][arm]
        print(
            f"  {arm:14s} | drop1e3 t600={d['dropped_1e3_t600_mean']:.4f} -> t1200={d['dropped_1e3_t1200_mean']:.4f} "
            f"-> mix={d['dropped_1e3_mix_mean']:.4f} | min_p(t1200)={d['min_prob_t1200_min']:.2e} "
            f"| spread={d['spread_w1200_mean']:.4f} bites={d['norm_bites_w1200_mean']:.4f} moved20={d['moved20_w1200_mean']:.4f}"
        )

    print("\n=== PRE-REGISTERED VERDICTS (df = 7, paired 95% t-CI on w1200) ===")
    for k in ("Y1", "Y2", "Y3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:36s} | {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] "
            f"(wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th28")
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
