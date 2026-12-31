"""Topic T30: Pre-registered reader and statistical analyzer for the stability-vs-bias frontier
on cyclic A=5 games — low-share moving magnet (share=0.01 vs 0.05) and gentler static entropy
(c_ent=0.030 vs 0.045) at 1,200 passes (stages=2, actions=5, types=2, NI=104, L=2,500).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Computes:
  - Mid-horizon w600 (17 checkpoints t % 7 == 0 in (480, 600]; slower-LR decay 0.64 -> 0.55 * lr_0)
  - Primary end-of-schedule w1200 (34 checkpoints t % 7 == 0 in (960, 1200]; matched final-fifth LR 0.28 -> 0.10 * lr_0)
  - Full epoch trajectory at t = 100, 200, ..., 1,200
  - Exact sequence-form NashConv / range at t in {600, 900, 1000, 1100, 1200} and for exact uniform
    Kuhn mixture x_mix = (1/4) sum_{t in {900,1000,1100,1200}} x(sigma_t), cross-verified against
    t29_learn.Game.nash_conv to <= 1e-12 on EVERY (game, arm, seed).
  - Exact paired df = 7 95% t-CIs (t_{0.975,7} = 2.364624...) across n = 8 games (after averaging
    the 2 training seeds on log scale) for pre-registered primary hypotheses AA1, AA2, AA3,
    pre-registered combined outcome table mapping (B4), and all pre-specified structured secondary contrasts.

CLI:
    python th30_read.py --manifest F:/claude-hdd-scratch/theory/T30/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T30/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th30
    python th30_read.py --manifest F:/claude-hdd-scratch/theory/T30/trial/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T30/trial_runs --trial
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
import th30_games as G30  # noqa: E402

ARMS = ("ent045_static", "ent030_static", "mag100_s05", "mag100_s01")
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


def verdict_aa1(res: dict) -> str:
    """AA1 (mag100_s01 / mag100_s05 on w1200): S01 BEATS S05 < 0.85, S01 HURTS > 1.15."""
    if res["ci_hi"] < 0.85:
        return "S01 BEATS S05"
    if res["ci_lo"] > 1.15:
        return "S01 HURTS"
    return "UNDECIDED"


def verdict_aa2(res: dict) -> str:
    """AA2 (mag100_s01 / ent045_static on w1200): LOW-SHARE MAGNET BEATS STATIC ENTROPY < 0.85, STATIC ENTROPY BEATS LOW-SHARE MAGNET > 1.15."""
    if res["ci_hi"] < 0.85:
        return "LOW-SHARE MAGNET BEATS STATIC ENTROPY"
    if res["ci_lo"] > 1.15:
        return "STATIC ENTROPY BEATS LOW-SHARE MAGNET"
    return "UNDECIDED"


def verdict_aa3(res: dict) -> str:
    """AA3 (ent030_static / ent045_static on w1200): LOWER ENTROPY CUTS QRE FLOOR < 0.85, LOWER ENTROPY HURTS > 1.15."""
    if res["ci_hi"] < 0.85:
        return "LOWER ENTROPY CUTS QRE FLOOR"
    if res["ci_lo"] > 1.15:
        return "LOWER ENTROPY HURTS"
    return "UNDECIDED"


def map_combined_outcome(v_aa1: str, v_aa2: str, v_aa3: str) -> dict:
    """Map (AA1, AA2, AA3) onto the pre-registered T30 combined outcome table (B4)."""
    matched = []
    if v_aa1 == "S01 BEATS S05" and v_aa2 == "LOW-SHARE MAGNET BEATS STATIC ENTROPY":
        matched.append(
            dict(
                row=1,
                label="Low-share moving magnet wins cyclic A=5",
                detail="cutting share 0.05 -> 0.01 removes mag100's bias floor and cleanly overtakes ent045_static at 1,200 passes",
            )
        )
    if v_aa1 == "S01 BEATS S05" and v_aa2 in ("UNDECIDED", "STATIC ENTROPY BEATS LOW-SHARE MAGNET"):
        matched.append(
            dict(
                row=2,
                label="Partial share relief",
                detail="share = 0.01 improves mag100 on cyclic A=5, but does not yet overtake static c_ent = 0.045 within 1,200 passes",
            )
        )
    if v_aa1 in ("UNDECIDED", "S01 HURTS") and v_aa3 == "LOWER ENTROPY CUTS QRE FLOOR":
        matched.append(
            dict(
                row=3,
                label="Static entropy frontier still descends",
                detail="c_ent = 0.030 stays above the instability cliff and cuts 0.045's QRE floor while mag100_s01 gives no clear gain over s05",
            )
        )
    if v_aa3 == "LOWER ENTROPY HURTS":
        matched.append(
            dict(
                row=4,
                label="Instability cliff confirmed at c_ent ≈ 0.030",
                detail="static entropy cannot be lowered to 0.030 on cyclic A=5 without destabilizing",
            )
        )
    if v_aa1 == "UNDECIDED" and v_aa2 == "UNDECIDED" and v_aa3 == "UNDECIDED":
        matched.append(
            dict(
                row=5,
                label="Plateau / underpowered separation at 1,200 passes",
                detail="neither share = 0.01 nor c_ent = 0.030 clears the +/-15% bar on cyclic A=5",
            )
        )

    if matched:
        summary_label = " + ".join(m["label"] for m in matched)
    else:
        summary_label = f"Unlisted combination (AA1={v_aa1}, AA2={v_aa2}, AA3={v_aa3})"

    return dict(
        tuple=[v_aa1, v_aa2, v_aa3],
        matched_rows=matched,
        label=summary_label,
    )


def evaluate_saved_policies(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    """Evaluate exact t=600, t=1200, and uniform Kuhn-mixed (*_mix over {900,1000,1100,1200})
    NashConv and dropped_1e3/1e2, cross-verifying EVERY single saved checkpoint & mixture against
    t29_learn (<= 1e-12) and CSV t=600 & t=1200 (<= 1e-6).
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

    for mrow in manifest.itertuples():
        game_name = mrow.game
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G30.build_th_game(game_seed)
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
                for ck in SAVE_CKPTS:
                    ck_str = str(ck)
                    sig = G30.map_t29_to_th_sigma(g_th, ckpts_pol[ck_str])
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
                x_mix, sigma_mix = G30.kuhn_weighted_mix_plans(g_th, sigmas_for_mix, G30.UNIFORM_MIX_WEIGHTS)
                nc_mix = float(g_th.nash_conv(x_mix) / rng)
                err_mix = abs(nc_mix - t29_mix_nc)
                max_mix_parity_err = max(max_mix_parity_err, err_mix)
                if err_mix > 1e-12:
                    raise AssertionError(
                        f"Uniform Kuhn mixture NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                        f"th={nc_mix:.15e}, t29={t29_mix_nc:.15e}, diff={err_mix:.3e}"
                    )

                dm_600 = G30.dropped_metrics(g_th, sol, sigmas_by_ck[600], sigma_thresh=0.02)
                dm_1200 = G30.dropped_metrics(g_th, sol, sigmas_by_ck[1200], sigma_thresh=0.02)
                dm_mix = G30.dropped_metrics(g_th, sol, sigma_mix, sigma_thresh=0.02)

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

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    ps_w600 = _aggregate_window(raw, set(W600_CKPTS), "w600")
    ps_w1200 = _aggregate_window(raw, set(W1200_CKPTS), "w1200")
    ps_cpu = (
        raw[raw["t"] == 1200]
        .groupby(["game", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(cpu_s_game=("cpu_s_game", "first"))
    )

    pol_per_seed, parity = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)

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
                ent030_static_w600=float(math.exp(w6["ent030_static"])),
                mag100_s05_w600=float(math.exp(w6["mag100_s05"])),
                mag100_s01_w600=float(math.exp(w6["mag100_s01"])),
                ent045_static_w1200=float(math.exp(w12["ent045_static"])),
                ent030_static_w1200=float(math.exp(w12["ent030_static"])),
                mag100_s05_w1200=float(math.exp(w12["mag100_s05"])),
                mag100_s01_w1200=float(math.exp(w12["mag100_s01"])),
                ent045_static_t600=float(math.exp(t6["ent045_static"])),
                ent030_static_t600=float(math.exp(t6["ent030_static"])),
                mag100_s05_t600=float(math.exp(t6["mag100_s05"])),
                mag100_s01_t600=float(math.exp(t6["mag100_s01"])),
                ent045_static_t1200=float(math.exp(t12["ent045_static"])),
                ent030_static_t1200=float(math.exp(t12["ent030_static"])),
                mag100_s05_t1200=float(math.exp(t12["mag100_s05"])),
                mag100_s01_t1200=float(math.exp(t12["mag100_s01"])),
                ent045_static_mix=float(math.exp(mx["ent045_static"])),
                ent030_static_mix=float(math.exp(mx["ent030_static"])),
                mag100_s05_mix=float(math.exp(mx["mag100_s05"])),
                mag100_s01_mix=float(math.exp(mx["mag100_s01"])),
                aa1_mag100_s01_over_mag100_s05_w1200=float(math.exp(w12["mag100_s01"] - w12["mag100_s05"])),
                aa2_mag100_s01_over_ent045_static_w1200=float(math.exp(w12["mag100_s01"] - w12["ent045_static"])),
                aa3_ent030_static_over_ent045_static_w1200=float(math.exp(w12["ent030_static"] - w12["ent045_static"])),
                mag100_s05_over_ent045_static_w1200=float(math.exp(w12["mag100_s05"] - w12["ent045_static"])),
                ent030_static_over_mag100_s01_w1200=float(math.exp(w12["ent030_static"] - w12["mag100_s01"])),
                ent045_static_w1200_over_w600=float(math.exp(w12["ent045_static"] - w6["ent045_static"])),
                ent030_static_w1200_over_w600=float(math.exp(w12["ent030_static"] - w6["ent030_static"])),
                mag100_s05_w1200_over_w600=float(math.exp(w12["mag100_s05"] - w6["mag100_s05"])),
                mag100_s01_w1200_over_w600=float(math.exp(w12["mag100_s01"] - w6["mag100_s01"])),
            )
        )

    contrast_rows = []
    contrasts = {}

    def add_contrast(key, kind, num_label, den_label, log_num, log_den):
        res = paired_log_ratio_ci(log_num, log_den)
        contrasts[key] = res
        contrast_rows.append(dict(key=key, kind=kind, num=num_label, den=den_label, **res))
        return res

    # Primary pre-registered contrasts (AA1, AA2, AA3 on w1200)
    aa1_res = add_contrast(
        "AA1_mag100_s01_over_mag100_s05_w1200",
        "primary",
        "mag100_s01(w1200)",
        "mag100_s05(w1200)",
        piv["w1200"]["mag100_s01"].values,
        piv["w1200"]["mag100_s05"].values,
    )
    aa2_res = add_contrast(
        "AA2_mag100_s01_over_ent045_static_w1200",
        "primary",
        "mag100_s01(w1200)",
        "ent045_static(w1200)",
        piv["w1200"]["mag100_s01"].values,
        piv["w1200"]["ent045_static"].values,
    )
    aa3_res = add_contrast(
        "AA3_ent030_static_over_ent045_static_w1200",
        "primary",
        "ent030_static(w1200)",
        "ent045_static(w1200)",
        piv["w1200"]["ent030_static"].values,
        piv["w1200"]["ent045_static"].values,
    )

    # Pre-specified structured secondary contrasts across all 6 arm pairs on w1200, w600, t1200, mix
    all_pairs = (
        ("mag100_s01", "mag100_s05"),
        ("mag100_s01", "ent045_static"),
        ("ent030_static", "ent045_static"),
        ("mag100_s05", "ent045_static"),
        ("ent030_static", "mag100_s01"),
        ("ent030_static", "mag100_s05"),
    )
    # Remaining 3 pairs on w1200
    for num_a, den_a in all_pairs[3:]:
        add_contrast(
            f"{num_a}_over_{den_a}_w1200",
            "secondary",
            f"{num_a}(w1200)",
            f"{den_a}(w1200)",
            piv["w1200"][num_a].values,
            piv["w1200"][den_a].values,
        )
    # All 6 pairs on w600, t1200, mix
    for m in ("w600", "t1200", "mix"):
        for num_a, den_a in all_pairs:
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

    v_aa1 = verdict_aa1(aa1_res)
    v_aa2 = verdict_aa2(aa2_res)
    v_aa3 = verdict_aa3(aa3_res)
    combined = map_combined_outcome(v_aa1, v_aa2, v_aa3)

    summary = dict(
        passes=passes,
        lam=float(lam_vals[0]),
        stages=G30.STAGES,
        actions=G30.ACTIONS,
        k_types=G30.K_TYPES,
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        save_ckpts=list(SAVE_CKPTS),
        mix_ckpts=list(MIX_CKPTS),
        uniform_weights=list(G30.UNIFORM_MIX_WEIGHTS),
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
            AA1=dict(
                verdict=v_aa1,
                contrast="mag100_s01 / mag100_s05 on w1200 (single-axis share ablation 0.01 vs 0.05)",
                **aa1_res,
            ),
            AA2=dict(
                verdict=v_aa2,
                contrast="mag100_s01 / ent045_static on w1200 (low-share moving magnet vs static entropy 0.045)",
                **aa2_res,
            ),
            AA3=dict(
                verdict=v_aa3,
                contrast="ent030_static / ent045_static on w1200 (single-axis static entropy ablation 0.030 vs 0.045)",
                **aa3_res,
            ),
        ),
        combined_outcome=combined,
    )

    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary


def print_trial_report(manifest_path: str | Path, runs_dir: str | Path):
    """Single-game trial verification report (no t-CIs)."""
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    raw = pd.concat([pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    pol_df, parity = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)

    total_cpu = float(raw.groupby("game")["cpu_s_game"].first().sum())
    print("=" * 104)
    print(
        f"T30 TRIAL CHECK | games={manifest['game'].tolist()} | trial_cpu={total_cpu:.2f}s "
        f"(8-game proj={8*total_cpu:.1f}s = {8*total_cpu/3600:.4f} core-hr | 9x={9*total_cpu:.1f}s)"
    )
    print(
        f"  Exact cross-checks: max_ckpt={parity['max_ckpt_parity_err']:.3e} (<=1e-12) | "
        f"max_mix={parity['max_mix_parity_err']:.3e} (<=1e-12) | "
        f"max_csv_t600={parity['max_csv_t600_err']:.3e} | max_csv_t1200={parity['max_csv_t1200_err']:.3e}"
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
        f"T30 SUMMARY | stages={summary['stages']} A={summary['actions']} types={summary['k_types']} "
        f"| passes={summary['passes']} lam={summary['lam']} | n={summary['n_games']} "
        f"seeds={summary['train_seeds']} | mix_ckpts={summary['mix_ckpts']}"
    )
    print(
        f"  Exact parity: max_ckpt={summary['max_ckpt_parity_err']:.3e}, "
        f"max_mix={summary['max_mix_parity_err']:.3e} (all <=1e-12), "
        f"max_csv_t600={summary['max_csv_t600_err']:.3e}, max_csv_t1200={summary['max_csv_t1200_err']:.3e}"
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
        "AA1_mag100_s01_over_mag100_s05_w1200",
        "AA2_mag100_s01_over_ent045_static_w1200",
        "AA3_ent030_static_over_ent045_static_w1200",
        "mag100_s05_over_ent045_static_w1200",
        "ent030_static_over_mag100_s01_w1200",
        "ent030_static_over_mag100_s05_w1200",
        "mag100_s01_over_mag100_s05_w600",
        "mag100_s01_over_ent045_static_w600",
        "ent030_static_over_ent045_static_w600",
        "mag100_s05_over_ent045_static_w600",
        "mag100_s01_over_mag100_s05_t1200",
        "mag100_s01_over_ent045_static_t1200",
        "ent030_static_over_ent045_static_t1200",
        "mag100_s05_over_ent045_static_t1200",
        "mag100_s01_over_mag100_s05_mix",
        "mag100_s01_over_ent045_static_mix",
        "ent030_static_over_ent045_static_mix",
        "mag100_s05_over_ent045_static_mix",
        "ent030_static_over_mag100_s01_mix",
        "ent045_static_w1200_over_w600",
        "ent030_static_w1200_over_w600",
        "mag100_s05_w1200_over_w600",
        "mag100_s01_w1200_over_w600",
        "ent045_static_mix_over_t1200",
        "ent030_static_mix_over_t1200",
        "mag100_s05_mix_over_t1200",
        "mag100_s01_mix_over_t1200",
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
    for k in ("AA1", "AA2", "AA3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:38s} | {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] "
            f"(wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )
    comb = summary["combined_outcome"]
    print(f"  COMBINED OUTCOME: {comb['label']}")
    for m in comb["matched_rows"]:
        print(f"    [Row {m['row']}] {m['label']}: {m['detail']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th30")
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
