"""Topic T18: Pre-registered reader and statistical analyzer for thin rare-type stages=8 2x2 runs.

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).
Computes locked primary metric:
  - w600: geometric mean of t % 7 == 0 exact NashConv over t in {483, 490, ..., 595} (exact 17 checkpoints)
averaged across the 2 training seeds per game in log space, with exact paired 95% t-CIs (df = 7)
across n = 8 fresh skewed stages=8 games and pre-registered verdicts M1, M2, M3.

Also computes pre-named secondary diagnostics directly from raw saved final policies ({game}_policies.json):
  - dropped_1e3 & dropped_1e2: fraction of LP-equilibrium-used actions (s.sigma > 0.02 at LP-reached infosets)
    played at < 1e-3 and < 1e-2 by the final learned policy (overall, thin types {2,3}, rare type 3, mixed).
  - exact per-type cond_expl(t) for t in {0, 1, 2, 3} + weighted cond_expl({2, 3}), verifying
    sum_{t=0}^3 P_TYPE[t] * cond_expl(t) == NashConv to <= 1e-12 on every single run.
  - w300 (8 ckpts), t=600 point check, weak_s05/weak_s0, pull x share interaction, moved20, spread,
    and norm_bites (explicitly gradient-clipping frequency ||grad|| > 1.0, NOT move dropping).

CLI:
    python th18_read.py --manifest F:/claude-hdd-scratch/theory/T18/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T18/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th18
    python th18_read.py --manifest F:/claude-hdd-scratch/theory/T18/trial/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T18/trial_runs --trial
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th_games as G  # noqa: E402
import th18_games as G18  # noqa: E402

ARMS = ("weak_s0", "strong_s0", "weak_s05", "strong_s05")
FLOOR = 1e-17
W300_CKPTS = tuple(t for t in range(1, 301) if t > 300 * 0.8 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 600 * 0.8 and t % 7 == 0)


def paired_log_ratio_ci(log_num, log_den):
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


def verdict_m1(res):
    """M1 (horizon-clean F31 recovery): strong_s05 / strong_s0 at w600."""
    if res["ci_hi"] < 0.85:
        return "SHARE HELPS / F31 RECOVERS"
    if res["ci_lo"] > 1.15:
        return "SHARE STILL HURTS / FLOOR"
    return "UNDECIDED"


def verdict_m2(res):
    """M2 (strong vs weak pull with 5% share at 6 copies): strong_s05 / weak_s05 at w600."""
    if res["ci_hi"] < 0.85:
        return "STRONG PULL HELPS"
    if res["ci_lo"] > 1.15:
        return "WEAK PULL STILL WINS"
    return "UNDECIDED"


def verdict_m3(res):
    """M3 (strong vs weak pull with 0% share at 6 copies): strong_s0 / weak_s0 at w600."""
    if res["ci_hi"] < 0.85:
        return "STRONG PULL HELPS"
    if res["ci_lo"] > 1.15:
        return "WEAK PULL STILL WINS"
    return "UNDECIDED"


def evaluate_saved_policies(manifest, runs_dir, raw_df=None):
    """Compute exact dropped_1e3, dropped_1e2, and per-type cond_expl(t) from saved final policies."""
    runs_path = Path(runs_dir)
    t600_lookup = {}
    if raw_df is not None:
        sub600 = raw_df[raw_df["t"] == 600]
        for r in sub600.itertuples():
            t600_lookup[(r.game, r.arm, int(r.train_seed))] = float(r.level)

    rows = []
    max_decomp_err = 0.0
    max_csv_parity_err = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        stages = int(mrow.stages)
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G18.build_th_game(stages, game_seed, p_type=G18.P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP solve error on {game_name}: {sol.nash_conv}"

        for arm in ARMS:
            arm_pols = payload["arms"][arm]
            for seed_str, pol_t29 in arm_pols.items():
                train_seed = int(seed_str)
                sigma = G18.map_t29_to_th_sigma(g_th, pol_t29, stages=stages)
                ce = G18.cond_expl_by_type(g_th, sigma, p_type=G18.P_TYPE)
                dm = G18.dropped_metrics(g_th, sol, sigma, sigma_thresh=0.02)

                max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                assert ce["decomp_err"] <= 1e-12, f"decomp err > 1e-12 on {game_name}/{arm}/{train_seed}"
                if (game_name, arm, train_seed) in t600_lookup:
                    csv_nc = t600_lookup[(game_name, arm, train_seed)]
                    parity_err = abs(ce["nash_conv"] - csv_nc)
                    max_csv_parity_err = max(max_csv_parity_err, parity_err)
                    if parity_err > 1e-9:
                        raise AssertionError(
                            f"Policy vs CSV t=600 NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                            f"th={ce['nash_conv']:.12e}, csv={csv_nc:.12e}, diff={parity_err:.3e}"
                        )

                rows.append(
                    dict(
                        game=game_name,
                        stages=stages,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        pol_nash_conv=ce["nash_conv"],
                        decomp_err=ce["decomp_err"],
                        cond_expl_t0=ce["cond_expl"][0],
                        cond_expl_t1=ce["cond_expl"][1],
                        cond_expl_t2=ce["cond_expl"][2],
                        cond_expl_t3=ce["cond_expl"][3],
                        cond_expl_thin23=ce["cond_expl_thin23"],
                        cond_expl_common01=ce["cond_expl_common01"],
                        log_cond_expl_t0=math.log(max(ce["cond_expl"][0], FLOOR)),
                        log_cond_expl_t1=math.log(max(ce["cond_expl"][1], FLOOR)),
                        log_cond_expl_t2=math.log(max(ce["cond_expl"][2], FLOOR)),
                        log_cond_expl_t3=math.log(max(ce["cond_expl"][3], FLOOR)),
                        log_cond_expl_thin23=math.log(max(ce["cond_expl_thin23"], FLOOR)),
                        log_cond_expl_common01=math.log(max(ce["cond_expl_common01"], FLOOR)),
                        **dm,
                    )
                )

    df = pd.DataFrame(rows)
    return df, max_decomp_err, max_csv_parity_err


def _aggregate_window(raw, t_set, col_prefix):
    sub = raw[raw["t"].isin(t_set)]
    expected_n = len(t_set)
    per_seed = (
        sub.groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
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
            f"Window {col_prefix} expected {expected_n} checkpoints per (game,arm,seed), got mismatch:\n{bad.head()}"
        )
    return per_seed


def load_and_summarize(manifest_path, runs_dir):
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

    gpp_vals = sorted(raw["games_per_pass"].unique().tolist())
    if gpp_vals != [128]:
        raise ValueError(f"Expected games_per_pass == 128, got {gpp_vals}")

    lam_vals = sorted(raw["lam"].unique().tolist())
    if len(lam_vals) != 1 or abs(lam_vals[0] - 0.95) > 1e-12:
        raise ValueError(f"Expected lam == 0.95, got {lam_vals}")

    expected_games = set(manifest["game"])
    found_games = set(raw["game"])
    if expected_games != found_games:
        raise ValueError(f"Game mismatch: missing {expected_games - found_games}")

    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))

    # Primary window w600 (17 ckpts) and secondary w300 (8 ckpts)
    ps_w600 = _aggregate_window(raw, set(W600_CKPTS), "w600")
    ps_w300 = _aggregate_window(raw, set(W300_CKPTS), "w300")

    # Point diagnostics: t=600 and t=300
    ps_t600 = (
        raw[raw["t"] == 600]
        .groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_t600=("log_level", "mean"), cpu_s_arm=("cpu_s_arm", "first"))
    )
    ps_t300 = (
        raw[raw["t"] == 300]
        .groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_t300=("log_level", "mean"))
    )

    keys = ["game", "stages", "game_seed", "arm", "train_seed"]
    per_seed = (
        ps_w600.merge(ps_w300, on=keys, how="inner")
        .merge(ps_t600, on=keys, how="inner")
        .merge(ps_t300, on=keys, how="inner")
    )
    expected_rows = len(manifest) * len(ARMS) * raw["train_seed"].nunique()
    if len(per_seed) != expected_rows:
        raise ValueError(f"Incomplete per-seed grid: expected {expected_rows}, got {len(per_seed)}")

    # Evaluate exact policy diagnostics from saved raw final policies
    pol_per_seed, max_decomp_err, max_csv_parity_err = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)
    if len(pol_per_seed) != expected_rows:
        raise ValueError(f"Incomplete policy grid: expected {expected_rows}, got {len(pol_per_seed)}")

    # Geometric mean across training seeds (= arithmetic mean in log space)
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
            cpu_s_arm=("cpu_s_arm", "first"),
        )
    )
    for m in ("w600", "w300", "t600", "t300"):
        per_game[f"gm_{m}"] = np.exp(per_game[f"log_{m}"])

    # Aggregate policy diagnostics per (game, arm)
    pol_per_game = (
        pol_per_seed.groupby(["game", "stages", "game_seed", "arm"], as_index=False)
        .agg(
            pol_nash_conv_mean=("pol_nash_conv", "mean"),
            cond_expl_t0_mean=("cond_expl_t0", "mean"),
            cond_expl_t1_mean=("cond_expl_t1", "mean"),
            cond_expl_t2_mean=("cond_expl_t2", "mean"),
            cond_expl_t3_mean=("cond_expl_t3", "mean"),
            cond_expl_thin23_mean=("cond_expl_thin23", "mean"),
            cond_expl_common01_mean=("cond_expl_common01", "mean"),
            log_cond_expl_t0=("log_cond_expl_t0", "mean"),
            log_cond_expl_t1=("log_cond_expl_t1", "mean"),
            log_cond_expl_t2=("log_cond_expl_t2", "mean"),
            log_cond_expl_t3=("log_cond_expl_t3", "mean"),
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

    arm_rank = {a: i for i, a in enumerate(ARMS)}
    per_game["arm_rank"] = per_game["arm"].map(arm_rank)
    per_game = per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)

    pol_per_game["arm_rank"] = pol_per_game["arm"].map(arm_rank)
    pol_per_game = (
        pol_per_game.sort_values(["game_seed", "arm_rank"]).drop(columns=["arm_rank"]).reset_index(drop=True)
    )

    # Trajectory diagnostic at every copy boundary t = 100, 200, ..., 600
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

    # Build wide pivots ordered by game_seed
    game_order = manifest.sort_values("seed")["game"].tolist()
    piv = {}
    for m in ("w600", "w300", "t600", "t300"):
        piv[m] = per_game.pivot(index="game", columns="arm", values=f"log_{m}").loc[game_order]
    for k in ("t0", "t1", "t2", "t3", "thin23", "common01"):
        piv[f"ce_{k}"] = pol_per_game.pivot(index="game", columns="arm", values=f"log_cond_expl_{k}").loc[game_order]

    # Per-game ratio table for transparency
    per_game_ratios = []
    for g in game_order:
        w6 = piv["w600"].loc[g]
        w3 = piv["w300"].loc[g]
        ce3 = piv["ce_t3"].loc[g]
        ce23 = piv["ce_thin23"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                weak_s0_w600=float(math.exp(w6["weak_s0"])),
                strong_s0_w600=float(math.exp(w6["strong_s0"])),
                weak_s05_w600=float(math.exp(w6["weak_s05"])),
                strong_s05_w600=float(math.exp(w6["strong_s05"])),
                m1_share_strong_w600=float(math.exp(w6["strong_s05"] - w6["strong_s0"])),
                m2_pull_s05_w600=float(math.exp(w6["strong_s05"] - w6["weak_s05"])),
                m3_pull_s0_w600=float(math.exp(w6["strong_s0"] - w6["weak_s0"])),
                share_weak_w600=float(math.exp(w6["weak_s05"] - w6["weak_s0"])),
                share_strong_w300=float(math.exp(w3["strong_s05"] - w3["strong_s0"])),
                pull_s05_w300=float(math.exp(w3["strong_s05"] - w3["weak_s05"])),
                pull_s0_w300=float(math.exp(w3["strong_s0"] - w3["weak_s0"])),
                share_strong_ce_t3=float(math.exp(ce3["strong_s05"] - ce3["strong_s0"])),
                share_strong_ce_thin23=float(math.exp(ce23["strong_s05"] - ce23["strong_s0"])),
            )
        )

    contrast_specs = [
        ("share_strong", "strong_s05", "strong_s0"),
        ("pull_s05", "strong_s05", "weak_s05"),
        ("pull_s0", "strong_s0", "weak_s0"),
        ("share_weak", "weak_s05", "weak_s0"),
        ("strong_s05_vs_weak_s0", "strong_s05", "weak_s0"),
        ("strong_s0_vs_weak_s05", "strong_s0", "weak_s05"),
    ]

    summary = dict(
        passes=passes,
        games_per_pass=int(raw["games_per_pass"].iloc[0]),
        p_type=list(G18.P_TYPE),
        lam=float(lam_vals[0]),
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        n_ckpts_w300=len(W300_CKPTS),
        n_ckpts_w600=len(W600_CKPTS),
        w300_ckpts=list(W300_CKPTS),
        w600_ckpts=list(W600_CKPTS),
        total_trainer_cpu_s=float(per_game["cpu_s_arm"].sum()),
        max_cond_expl_decomp_err=float(max_decomp_err),
        max_policy_vs_csv_t600_err=float(max_csv_parity_err),
        arm_levels={},
        diagnostics={},
        policy_diagnostics={},
        epoch_trajectory=epoch_traj,
        contrasts={},
        cond_expl_contrasts={},
        within_trajectory={},
        interactions={},
        per_game_ratios=per_game_ratios,
        verdicts={},
    )

    # Training diagnostics per arm (explicitly noting norm_bites = gradient-clipping freq ||grad|| > 1.0)
    for win in ("w300", "w600"):
        summary["diagnostics"][win] = {}
        for arm in ARMS:
            sub_a = per_game[per_game["arm"] == arm]
            summary["diagnostics"][win][arm] = dict(
                spread_mean=float(sub_a[f"spread_{win}"].mean()),
                norm_bites_grad_clip_mean=float(sub_a[f"norm_bites_{win}"].mean()),
                moved20_mean=float(sub_a[f"moved20_{win}"].mean()),
                moved20_min=float(sub_a[f"moved20_{win}"].min()),
                moved20_max=float(sub_a[f"moved20_{win}"].max()),
            )

    # Policy diagnostics (t = 600 final policies) per arm
    for arm in ARMS:
        sub_p = pol_per_game[pol_per_game["arm"] == arm]
        sub_s = pol_per_seed[pol_per_seed["arm"] == arm]
        # Verify arithmetic mean decomposition identity across all games/seeds
        arith_ce = [float(sub_s[f"cond_expl_t{t}"].mean()) for t in range(4)]
        arith_nc = float(sub_s["pol_nash_conv"].mean())
        arith_wsum = sum(G18.P_TYPE[t] * arith_ce[t] for t in range(4))
        summary["policy_diagnostics"][arm] = dict(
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
            gm_cond_expl={
                f"t{t}": float(math.exp(sub_p[f"log_cond_expl_t{t}"].mean())) for t in range(4)
            }
            | {
                "thin23": float(math.exp(sub_p["log_cond_expl_thin23"].mean())),
                "common01": float(math.exp(sub_p["log_cond_expl_common01"].mean())),
            },
            arith_cond_expl={
                f"t{t}": arith_ce[t] for t in range(4)
            }
            | {
                "thin23": float(sub_s["cond_expl_thin23"].mean()),
                "common01": float(sub_s["cond_expl_common01"].mean()),
                "total_nc": arith_nc,
                "weighted_sum": float(arith_wsum),
                "thin23_share_of_nc": float(
                    (G18.P_TYPE[2] * arith_ce[2] + G18.P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)
                ),
                "t3_share_of_nc": float((G18.P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)),
            },
        )

    contrast_rows = []
    for m in ("w600", "w300", "t600", "t300"):
        sub = piv[m]
        summary["arm_levels"][m] = {arm: float(math.exp(sub[arm].mean())) for arm in ARMS}
        summary["contrasts"][m] = {}
        for cname, num, den in contrast_specs:
            res = paired_log_ratio_ci(sub[num].values, sub[den].values)
            summary["contrasts"][m][cname] = res
            contrast_rows.append(
                dict(metric=m, kind="paired", contrast=cname, num=num, den=den, **res)
            )
        # 2x2 interaction (strong_s05/weak_s05) / (strong_s0/weak_s0)
        d_s05 = sub["strong_s05"].values - sub["weak_s05"].values
        d_s0 = sub["strong_s0"].values - sub["weak_s0"].values
        inter_2x2 = paired_log_ratio_ci(d_s05, d_s0)
        summary["interactions"][f"pull_x_share_{m}"] = inter_2x2
        contrast_rows.append(
            dict(
                metric=m,
                kind="interaction_2x2",
                contrast="pull_x_share",
                num="strong_s05/weak_s05",
                den="strong_s0/weak_s0",
                **inter_2x2,
            )
        )

    # Secondary paired contrasts on exact per-type cond_expl (t=0..3, thin23, common01)
    for k in ("t0", "t1", "t2", "t3", "thin23", "common01"):
        sub = piv[f"ce_{k}"]
        summary["cond_expl_contrasts"][k] = {}
        for cname, num, den in contrast_specs[:4]:
            res = paired_log_ratio_ci(sub[num].values, sub[den].values)
            summary["cond_expl_contrasts"][k][cname] = res
            contrast_rows.append(
                dict(metric=f"cond_expl_{k}", kind="secondary_type", contrast=cname, num=num, den=den, **res)
            )

    # Within-trajectory evolution w600 / w300 (paired across the same 8 games, df = 7)
    for arm in ARMS:
        res = paired_log_ratio_ci(piv["w600"][arm].values, piv["w300"][arm].values)
        summary["within_trajectory"][f"{arm}_600_vs_300"] = res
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

    for cname, num, den in (
        ("share_strong_horizon", "strong_s05", "strong_s0"),
        ("pull_s05_horizon", "strong_s05", "weak_s05"),
        ("pull_s0_horizon", "strong_s0", "weak_s0"),
        ("share_weak_horizon", "weak_s05", "weak_s0"),
    ):
        d600 = piv["w600"][num].values - piv["w600"][den].values
        d300 = piv["w300"][num].values - piv["w300"][den].values
        res = paired_log_ratio_ci(d600, d300)
        summary["interactions"][cname] = res
        contrast_rows.append(
            dict(
                metric="w600_vs_w300",
                kind="horizon_interaction",
                contrast=cname,
                num=f"({num}/{den})_w600",
                den=f"({num}/{den})_w300",
                **res,
            )
        )

    # Pre-registered verdicts at w600
    m1_res = summary["contrasts"]["w600"]["share_strong"]
    m2_res = summary["contrasts"]["w600"]["pull_s05"]
    m3_res = summary["contrasts"]["w600"]["pull_s0"]
    summary["verdicts"] = dict(
        M1=dict(
            verdict=verdict_m1(m1_res),
            contrast="strong_s05 / strong_s0 at w600 (horizon-clean F31 test)",
            **m1_res,
        ),
        M2=dict(
            verdict=verdict_m2(m2_res),
            contrast="strong_s05 / weak_s05 at w600 (6 copies)",
            **m2_res,
        ),
        M3=dict(
            verdict=verdict_m3(m3_res),
            contrast="strong_s0 / weak_s0 at w600 (6 copies)",
            **m3_res,
        ),
    )

    return (
        manifest,
        per_game,
        pd.DataFrame(contrast_rows),
        pd.DataFrame(per_game_ratios),
        pol_per_game,
        summary,
    )


def print_trial_report(manifest_path, runs_dir):
    """Single-game trial verification report (no t-CIs)."""
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    raw = pd.concat([pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    pol_df, max_derr, max_perr = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)

    print("=" * 84)
    print(
        f"T18 TRIAL CHECK | games={manifest['game'].tolist()} | max_decomp_err={max_derr:.3e} "
        f"| max_pol_vs_csv_t600_err={max_perr:.3e}"
    )
    print("=" * 84)
    for arm in ARMS:
        sub_r = raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))]
        w600_gm = math.exp(sub_r.groupby("train_seed")["log_level"].mean().mean())
        sub_p = pol_df[pol_df["arm"] == arm]
        print(
            f"  {arm:10s} | w600={w600_gm:.4e} | dropped_1e3={sub_p['dropped_1e3'].mean():.4f} "
            f"(thin={sub_p['dropped_1e3_thin'].mean():.4f}, t3={sub_p['dropped_1e3_t3'].mean():.4f}) "
            f"| dropped_1e2={sub_p['dropped_1e2'].mean():.4f} "
            f"| cond_expl(0..3)=[{sub_p['cond_expl_t0'].mean():.3e}, {sub_p['cond_expl_t1'].mean():.3e}, "
            f"{sub_p['cond_expl_t2'].mean():.3e}, {sub_p['cond_expl_t3'].mean():.3e}] "
            f"| norm_bites(grad>1)={sub_r['norm_bites'].mean():.4f}"
        )


def print_report(summary):
    print("=" * 90)
    print(
        f"T18 SUMMARY | stages=8 skewed P_TYPE={summary['p_type']} | passes={summary['passes']} "
        f"games_per_pass={summary['games_per_pass']} lam={summary['lam']} | n={summary['n_games']} "
        f"seeds={summary['train_seeds']} | ckpts: w300={summary['n_ckpts_w300']}, w600={summary['n_ckpts_w600']}"
    )
    print(
        f"  Exact checks: max_cond_expl_decomp_err={summary['max_cond_expl_decomp_err']:.3e} (<=1e-12), "
        f"max_policy_vs_csv_t600_err={summary['max_policy_vs_csv_t600_err']:.3e}"
    )
    print("=" * 90)

    for m in ("w600", "w300", "t600", "t300"):
        lv = summary["arm_levels"][m]
        print(f"\n--- Metric: {m} ---")
        print("  Arm GM NashConv: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
        for cname in ("share_strong", "pull_s05", "pull_s0", "share_weak"):
            r = summary["contrasts"][m][cname]
            print(
                f"  {cname:14s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, df={r['df']}, p={r['p_two_sided']:.4g})"
            )
        ix = summary["interactions"][f"pull_x_share_{m}"]
        print(
            f"  {'pull_x_share':14s}: {ix['ratio']:.3f} [{ix['ci_lo']:.3f}, {ix['ci_hi']:.3f}] "
            f"(df={ix['df']}, p={ix['p_two_sided']:.4g})"
        )

    print("\n--- Secondary: Move-Dropping & Per-Type cond_expl(t) at Final Policies (t=600) ---")
    for arm in ARMS:
        pdg = summary["policy_diagnostics"][arm]
        ce = pdg["gm_cond_expl"]
        ac = pdg["arith_cond_expl"]
        print(
            f"  {arm:10s} | drop1e3={pdg['dropped_1e3_mean']:.4f} (thin={pdg['dropped_1e3_thin_mean']:.4f}, "
            f"t3={pdg['dropped_1e3_t3_mean']:.4f}, mix={pdg['dropped_1e3_mixed_mean']:.4f}) "
            f"| drop1e2={pdg['dropped_1e2_mean']:.4f} (t3={pdg['dropped_1e2_t3_mean']:.4f}) "
            f"| min_p={pdg['min_prob_on_lp_used_min']:.3e}"
        )
        print(
            f"             | GM cond_expl: t0={ce['t0']:.3e} t1={ce['t1']:.3e} t2={ce['t2']:.3e} "
            f"t3={ce['t3']:.3e} | thin23={ce['thin23']:.3e} common01={ce['common01']:.3e} "
            f"| thin23 share of NC={100*ac['thin23_share_of_nc']:.1f}% (t3={100*ac['t3_share_of_nc']:.1f}%)"
        )

    print("\n--- Secondary: Paired Ratios on Rare-Type cond_expl(3) & Thin Types cond_expl({2,3}) ---")
    for k in ("t3", "thin23", "common01"):
        print(f"  Subset {k}:")
        for cname in ("share_strong", "pull_s05", "pull_s0", "share_weak"):
            r = summary["cond_expl_contrasts"][k][cname]
            print(
                f"    {cname:14s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
            )

    print("\n--- Secondary: Training Diagnostics (mean across 8 games; norm_bites = ||grad|| > 1.0 clip freq) ---")
    for win in ("w300", "w600"):
        print(f"  Window {win}:")
        for arm in ARMS:
            d = summary["diagnostics"][win][arm]
            print(
                f"    {arm:10s}: spread={d['spread_mean']:.4f}  "
                f"norm_bites(grad>1)={d['norm_bites_grad_clip_mean']:.4f}  "
                f"moved20={d['moved20_mean']:.4f} [{d['moved20_min']:.4f}, {d['moved20_max']:.4f}]"
            )

    print("\n=== PRE-REGISTERED VERDICTS (w600, df = 7, paired 95% t-CI) ===")
    for k in ("M1", "M2", "M3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:28s} | {v['contrast']} = {v['ratio']:.3f} "
            f"[{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th18")
    ap.add_argument("--trial", action="store_true", help="single-game trial diagnostic report")
    args = ap.parse_args()

    if args.trial:
        print_trial_report(args.manifest, args.runs)
        return

    manifest, per_game, contrasts_df, ratios_df, pol_per_game, summary = load_and_summarize(
        args.manifest, args.runs
    )
    print_report(summary)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        m_clean = manifest.drop(columns=[c for c in ("json_path",) if c in manifest.columns])
        m_clean.to_csv(out / f"{args.prefix}-games.csv", index=False)
        per_game.to_csv(out / f"{args.prefix}-per-game.csv", index=False)
        contrasts_df.to_csv(out / f"{args.prefix}-contrasts.csv", index=False)
        ratios_df.to_csv(out / f"{args.prefix}-ratios.csv", index=False)
        pol_per_game.to_csv(out / f"{args.prefix}-policy-diag.csv", index=False)
        (out / f"{args.prefix}-summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"\nExported results to {out}/{args.prefix}-*.csv and {args.prefix}-summary.json")


if __name__ == "__main__":
    main()
