"""Topic T31: Pre-registered reader and statistical analyzer for static uniform entropy
(ent045_static) vs moving magnetic anchors (mag100_s05, mag100_s01, mag100_s00) on skewed
rare-type stages=8 ladders (P_TYPE=(0.55, 0.25, 0.14, 0.06), passes=600, games=128, lam=0.95).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).
Enforces exact Pre-Run Critic B3 float64-policy parity guards:
  - abs(ce["nash_conv"] - t29_t600_nc) <= 1e-12   (th_games vs t29_learn exact float64 parity)
  - abs(ce["nash_conv"] - csv_nc)      <= 1e-6    (float32 vs float64 normalization tolerance)
  - ce["decomp_err"]                   <= 1e-12   (sum_t P_TYPE[t] * cond_expl(t) == NashConv)

Computes locked primary metrics (exact df = 7 paired 95% t-CI, t_{0.975,7} = 2.3646):
  - BB1: ent045_static / mag100_s01 on overall w600 (17 ckpts t % 7 == 0 in (480, 600])
  - BB2: ent045_static / mag100_s01 on rare-type cond_expl(3) at t = 600 (FLOOR = 1e-17)
  - BB3: ent045_static / mag100_s05 on rare-type cond_expl(3) at t = 600 (FLOOR = 1e-17)
  - Pre-registered combined outcome table mapping for (BB1, BB2, BB3) (B4)

Also computes all pre-specified secondary contrasts & diagnostics:
  - ent045_static / mag100_s05, ent045_static / mag100_s00, mag100_s01 / mag100_s05 (T20 N1/N2 rep),
    mag100_s01 / mag100_s00 (T20 N3 rep), mag100_s05 / mag100_s00 (T18/T20 rep)
  - w300, t=600, t=300, epoch trajectory t=100..600, within-arm w600/w300
  - cond_expl(0..3), cond_expl({2,3}), cond_expl({0,1}), n_lt_1e12, FLOOR=1e-12 & arithmetic-mean sensitivity
  - dropped_1e3 (all / thin / t3 / mixed), dropped_1e2 (all / thin / t3 / mixed), min p on LP-used actions
  - {2,3} share & t3 share of arithmetic NashConv, spread, norm_bites, moved20.

CLI:
    python th31_read.py --manifest F:/claude-hdd-scratch/theory/T31/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T31/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th31
    python th31_read.py --manifest F:/claude-hdd-scratch/theory/T31/trial/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/T31/trial_runs --trial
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
import th31_games as G31  # noqa: E402

ARMS = (
    "ent045_static",
    "mag100_s05",
    "mag100_s01",
    "mag100_s00",
)
FLOOR = 1e-17
FLOOR_SENS = 1e-12
W300_CKPTS = tuple(t for t in range(1, 301) if t > 300 * 0.8 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 600 * 0.8 and t % 7 == 0)

CONTRAST_SPECS = (
    ("ent045_vs_mag_s01", "ent045_static", "mag100_s01"),
    ("ent045_vs_mag_s05", "ent045_static", "mag100_s05"),
    ("ent045_vs_mag_s00", "ent045_static", "mag100_s00"),
    ("mag_s01_vs_s05", "mag100_s01", "mag100_s05"),
    ("mag_s01_vs_s00", "mag100_s01", "mag100_s00"),
    ("mag_s05_vs_s00", "mag100_s05", "mag100_s00"),
)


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


def verdict_bb1(res: dict) -> str:
    """BB1 (ent045_static / mag100_s01 on overall w600)."""
    if res["ci_hi"] < 0.85:
        return "STATIC ENTROPY BEATS MAGNET"
    if res["ci_lo"] > 1.15:
        return "LOW-SHARE MAGNET BEATS STATIC ENTROPY"
    return "UNDECIDED"


def verdict_bb2(res: dict) -> str:
    """BB2 (ent045_static / mag100_s01 on cond_expl(3) at t=600, FLOOR=1e-17)."""
    if res["ci_lo"] > 2.00:
        return "STATIC ENTROPY BLOWS UP RARE TYPE"
    if res["ci_hi"] < 1.15:
        return "STATIC ENTROPY SAFE ON RARE TYPE"
    return "UNDECIDED"


def verdict_bb3(res: dict) -> str:
    """BB3 (ent045_static / mag100_s05 on cond_expl(3) at t=600, FLOOR=1e-17)."""
    if res["ci_lo"] > 1.50:
        return "ENTROPY WORSE THAN S05 ON RARE TYPE"
    if res["ci_hi"] < 0.85:
        return "ENTROPY BETTER THAN S05 ON RARE TYPE"
    return "UNDECIDED"


def map_combined_outcome(v_bb1: str, v_bb2: str, v_bb3: str) -> dict:
    """Map (BB1, BB2, BB3) onto the pre-registered T31 combined outcome table (B4)."""
    matched = []
    if v_bb1 == "LOW-SHARE MAGNET BEATS STATIC ENTROPY" and v_bb2 == "STATIC ENTROPY BLOWS UP RARE TYPE":
        s05_note = (
            " (with BB3 = ENTROPY WORSE THAN S05 ON RARE TYPE)"
            if v_bb3 == "ENTROPY WORSE THAN S05 ON RARE TYPE"
            else f" (note: BB3 = {v_bb3})"
        )
        matched.append(
            dict(
                row=1,
                label="Complete rare-type failure of static entropy",
                detail=(
                    "T28's non-rare-event caveat is confirmed decisively — static c_ent = 0.045 loses "
                    "both overall and severely on rare types, strictly favoring moving magnetic pull "
                    f"(mag100_s01) on skewed domains{s05_note}"
                ),
            )
        )
    if (
        v_bb1 in ("UNDECIDED", "STATIC ENTROPY BEATS MAGNET")
        and v_bb2 == "STATIC ENTROPY BLOWS UP RARE TYPE"
        and v_bb3 == "ENTROPY WORSE THAN S05 ON RARE TYPE"
    ):
        matched.append(
            dict(
                row=2,
                label="Hidden rare-type bias trap",
                detail=(
                    "static entropy stays competitive on common-type weighted w600 while quietly "
                    "wrecking rare-type cond_expl(3) (even worse than mag100_s05)"
                ),
            )
        )
    if v_bb1 == "LOW-SHARE MAGNET BEATS STATIC ENTROPY" and v_bb2 != "STATIC ENTROPY BLOWS UP RARE TYPE":
        matched.append(
            dict(
                row=3,
                label="Overall magnet win without rare-type blow-up",
                detail=(
                    "moving magnetic pull beats static entropy on S=8 ladders for horizon/depth "
                    "rather than rare-type bias alone"
                ),
            )
        )
    if v_bb1 == "STATIC ENTROPY BEATS MAGNET" and v_bb2 == "STATIC ENTROPY SAFE ON RARE TYPE":
        matched.append(
            dict(
                row=4,
                label="Static entropy survives rare types",
                detail="T26/T28's static entropy generalizes unexpectedly well to skewed S=8 ladders",
            )
        )
    if v_bb1 == "UNDECIDED" and v_bb2 == "UNDECIDED" and v_bb3 == "UNDECIDED":
        matched.append(
            dict(
                row=5,
                label="Inconclusive separation",
                detail="Inconclusive separation on skewed S=8 ladders at passes = 600",
            )
        )

    if matched:
        summary_str = " + ".join(f"Row {m['row']}: {m['label']}" for m in matched)
    else:
        summary_str = (
            f"Unlisted combination (BB1={v_bb1}, BB2={v_bb2}, BB3={v_bb3}) "
            "— outside pre-registered rows 1..5"
        )
    return dict(
        tuple=[v_bb1, v_bb2, v_bb3],
        matched_rows=matched,
        summary=summary_str,
    )


def evaluate_saved_policies(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    """Compute exact dropped_1e3, dropped_1e2, and per-type cond_expl(t) from saved t=600 policies.

    Enforces Pre-Run Critic B3 exact parity guards:
      - ce["decomp_err"] <= 1e-12
      - abs(ce["nash_conv"] - t29_t600_nc) <= 1e-12
      - abs(ce["nash_conv"] - csv_nc) <= 1e-6
    """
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
            raise FileNotFoundError(f"Missing saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G31.build_th_game(stages, game_seed, p_type=G31.P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP solve error on {game_name}: {sol.nash_conv}"

        for arm in ARMS:
            arm_obj = payload["arms"][arm]
            seeds_map = arm_obj["seeds"]
            for seed_str, entry in seeds_map.items():
                train_seed = int(seed_str)
                pol_t29 = entry["policy"]
                t29_t600_nc = float(entry["t29_t600_nc"])

                sigma = G31.map_t29_to_th_sigma(g_th, pol_t29, stages=stages)
                ce = G31.cond_expl_by_type(g_th, sigma, p_type=G31.P_TYPE)
                dm = G31.dropped_metrics(g_th, sol, sigma, sigma_thresh=0.02)

                max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                if ce["decomp_err"] > 1e-12:
                    raise AssertionError(
                        f"cond_expl decomp err > 1e-12 on {game_name}/{arm}/{train_seed}: {ce['decomp_err']:.3e}"
                    )

                t29_err = abs(ce["nash_conv"] - t29_t600_nc)
                max_t29_parity_err = max(max_t29_parity_err, t29_err)
                if t29_err > 1e-12:
                    raise AssertionError(
                        f"th_games vs t29_t600_nc parity FAILED on {game_name}/{arm}/{train_seed}: "
                        f"th={ce['nash_conv']:.15e}, t29={t29_t600_nc:.15e}, diff={t29_err:.3e} > 1e-12"
                    )

                if (game_name, arm, train_seed) in t600_lookup:
                    csv_nc = t600_lookup[(game_name, arm, train_seed)]
                    csv_err = abs(ce["nash_conv"] - csv_nc)
                    max_csv_parity_err = max(max_csv_parity_err, csv_err)
                    if csv_err > 1e-6:
                        raise AssertionError(
                            f"Policy vs CSV t=600 NashConv mismatch on {game_name}/{arm}/{train_seed}: "
                            f"th={ce['nash_conv']:.12e}, csv={csv_nc:.12e}, diff={csv_err:.3e} > 1e-6"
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

    df = pd.DataFrame(rows)
    return df, max_decomp_err, max_t29_parity_err, max_csv_parity_err


def _aggregate_window(raw: pd.DataFrame, t_set: set[int], col_prefix: str) -> pd.DataFrame:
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

    ps_w600 = _aggregate_window(raw, set(W600_CKPTS), "w600")
    ps_w300 = _aggregate_window(raw, set(W300_CKPTS), "w300")

    ps_t600 = (
        raw[raw["t"] == 600]
        .groupby(["game", "stages", "game_seed", "arm", "train_seed"], as_index=False)
        .agg(log_t600=("log_level", "mean"), cpu_s_game=("cpu_s_game", "first"))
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

    pol_per_seed, max_decomp_err, max_t29_parity_err, max_csv_parity_err = evaluate_saved_policies(
        manifest, runs_dir, raw_df=raw
    )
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
        t6 = piv["t600"].loc[g]
        ce3 = piv["ce_t3"].loc[g]
        ce23 = piv["ce_thin23"].loc[g]
        ce01 = piv["ce_common01"].loc[g]
        per_game_ratios.append(
            dict(
                game=g,
                ent045_static_w600=float(math.exp(w6["ent045_static"])),
                mag100_s05_w600=float(math.exp(w6["mag100_s05"])),
                mag100_s01_w600=float(math.exp(w6["mag100_s01"])),
                mag100_s00_w600=float(math.exp(w6["mag100_s00"])),
                ent045_static_ce3=float(math.exp(ce3["ent045_static"])),
                mag100_s05_ce3=float(math.exp(ce3["mag100_s05"])),
                mag100_s01_ce3=float(math.exp(ce3["mag100_s01"])),
                mag100_s00_ce3=float(math.exp(ce3["mag100_s00"])),
                bb1_ent045_vs_s01_w600=float(math.exp(w6["ent045_static"] - w6["mag100_s01"])),
                bb2_ent045_vs_s01_ce3=float(math.exp(ce3["ent045_static"] - ce3["mag100_s01"])),
                bb3_ent045_vs_s05_ce3=float(math.exp(ce3["ent045_static"] - ce3["mag100_s05"])),
                ent045_vs_s05_w600=float(math.exp(w6["ent045_static"] - w6["mag100_s05"])),
                ent045_vs_s00_w600=float(math.exp(w6["ent045_static"] - w6["mag100_s00"])),
                ent045_vs_s00_ce3=float(math.exp(ce3["ent045_static"] - ce3["mag100_s00"])),
                ent045_vs_s01_ce23=float(math.exp(ce23["ent045_static"] - ce23["mag100_s01"])),
                ent045_vs_s01_ce01=float(math.exp(ce01["ent045_static"] - ce01["mag100_s01"])),
                t20_rep_s01_vs_s05_w600=float(math.exp(w6["mag100_s01"] - w6["mag100_s05"])),
                t20_rep_s01_vs_s05_ce3=float(math.exp(ce3["mag100_s01"] - ce3["mag100_s05"])),
                t20_rep_s01_vs_s00_w600=float(math.exp(w6["mag100_s01"] - w6["mag100_s00"])),
                t20_rep_s05_vs_s00_ce3=float(math.exp(ce3["mag100_s05"] - ce3["mag100_s00"])),
                ent045_vs_s01_t600=float(math.exp(t6["ent045_static"] - t6["mag100_s01"])),
            )
        )

    total_trainer_cpu_s = float(per_game.groupby("game")["cpu_s_game"].first().sum())

    summary = dict(
        passes=passes,
        games_per_pass=int(raw["games_per_pass"].iloc[0]),
        p_type=list(G31.P_TYPE),
        lam=float(lam_vals[0]),
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        n_ckpts_w300=len(W300_CKPTS),
        n_ckpts_w600=len(W600_CKPTS),
        w300_ckpts=list(W300_CKPTS),
        w600_ckpts=list(W600_CKPTS),
        floor_primary=FLOOR,
        floor_sensitivity=FLOOR_SENS,
        total_trainer_cpu_s=total_trainer_cpu_s,
        max_cond_expl_decomp_err=float(max_decomp_err),
        max_t29_t600_parity_err=float(max_t29_parity_err),
        max_policy_vs_csv_t600_err=float(max_csv_parity_err),
        arm_levels={},
        diagnostics={},
        policy_diagnostics={},
        epoch_trajectory=epoch_traj,
        contrasts={},
        cond_expl_contrasts={},
        rare_sensitivity={},
        within_trajectory={},
        per_game_ratios=per_game_ratios,
        verdicts={},
        combined_outcome={},
    )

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

    for arm in ARMS:
        sub_p = pol_per_game[pol_per_game["arm"] == arm]
        sub_s = pol_per_seed[pol_per_seed["arm"] == arm]
        arith_ce = [float(sub_s[f"cond_expl_t{t}"].mean()) for t in range(4)]
        arith_nc = float(sub_s["pol_nash_conv"].mean())
        arith_wsum = sum(G31.P_TYPE[t] * arith_ce[t] for t in range(4))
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
            arith_cond_expl={
                f"t{t}": arith_ce[t] for t in range(4)
            }
            | {
                "thin23": float(sub_s["cond_expl_thin23"].mean()),
                "common01": float(sub_s["cond_expl_common01"].mean()),
                "total_nc": arith_nc,
                "weighted_sum": float(arith_wsum),
                "thin23_share_of_nc": float(
                    (G31.P_TYPE[2] * arith_ce[2] + G31.P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)
                ),
                "t3_share_of_nc": float((G31.P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)),
            },
        )

    contrast_rows = []
    for m in ("w600", "w300", "t600", "t300"):
        sub = piv[m]
        summary["arm_levels"][m] = {arm: float(math.exp(sub[arm].mean())) for arm in ARMS}
        summary["contrasts"][m] = {}
        for cname, num, den in CONTRAST_SPECS:
            res = paired_log_ratio_ci(sub[num].values, sub[den].values)
            summary["contrasts"][m][cname] = res
            contrast_rows.append(
                dict(metric=m, kind="paired", contrast=cname, num=num, den=den, **res)
            )

    for k in ("t0", "t1", "t2", "t3", "thin23", "common01"):
        sub = piv[f"ce_{k}"]
        summary["cond_expl_contrasts"][k] = {}
        for cname, num, den in CONTRAST_SPECS:
            res = paired_log_ratio_ci(sub[num].values, sub[den].values)
            summary["cond_expl_contrasts"][k][cname] = res
            contrast_rows.append(
                dict(metric=f"cond_expl_{k}", kind="type_cond_expl", contrast=cname, num=num, den=den, **res)
            )

    # Rare-type sensitivity checks (FLOOR = 1e-12, arith-seed-then-GM, arith ratio/diff for t3 & thin23)
    for cname, num, den in CONTRAST_SPECS:
        f12_res = paired_log_ratio_ci(piv["ce_t3_f12"][num].values, piv["ce_t3_f12"][den].values)
        log_arith_res = paired_log_ratio_ci(
            piv["ce_t3_log_arith"][num].values, piv["ce_t3_log_arith"][den].values
        )
        arith_diff_res = paired_arith_diff_ci(
            piv["ce_t3_arith"][num].values, piv["ce_t3_arith"][den].values
        )
        thin23_arith_res = paired_arith_diff_ci(
            piv["ce_thin23_arith"][num].values, piv["ce_thin23_arith"][den].values
        )
        summary["rare_sensitivity"][cname] = dict(
            floor_1e12_gm=f12_res,
            arith_seed_mean_then_gm=log_arith_res,
            arith_mean_diff_and_ratio=arith_diff_res,
            thin23_arith_mean_diff_and_ratio=thin23_arith_res,
        )
        contrast_rows.append(
            dict(metric="cond_expl_t3_f12", kind="sensitivity", contrast=cname, num=num, den=den, **f12_res)
        )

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

    # Pre-registered primary verdicts (BB1, BB2, BB3) & combined outcome table (B4)
    bb1_res = summary["contrasts"]["w600"]["ent045_vs_mag_s01"]
    bb2_res = summary["cond_expl_contrasts"]["t3"]["ent045_vs_mag_s01"]
    bb3_res = summary["cond_expl_contrasts"]["t3"]["ent045_vs_mag_s05"]

    v_bb1 = verdict_bb1(bb1_res)
    v_bb2 = verdict_bb2(bb2_res)
    v_bb3 = verdict_bb3(bb3_res)

    summary["verdicts"] = dict(
        BB1=dict(
            verdict=v_bb1,
            contrast="ent045_static / mag100_s01 on overall w600",
            **bb1_res,
        ),
        BB2=dict(
            verdict=v_bb2,
            contrast="ent045_static / mag100_s01 on cond_expl(3) at t=600 (FLOOR=1e-17)",
            **bb2_res,
        ),
        BB3=dict(
            verdict=v_bb3,
            contrast="ent045_static / mag100_s05 on cond_expl(3) at t=600 (FLOOR=1e-17)",
            **bb3_res,
        ),
    )
    summary["combined_outcome"] = map_combined_outcome(v_bb1, v_bb2, v_bb3)

    return (
        manifest,
        per_game,
        pd.DataFrame(contrast_rows),
        pd.DataFrame(per_game_ratios),
        pol_per_game,
        summary,
    )


def print_trial_report(manifest_path: str | Path, runs_dir: str | Path):
    """Single-game trial verification report (no t-CIs)."""
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    raw = pd.concat([pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    pol_df, max_derr, max_t29_err, max_csv_err = evaluate_saved_policies(manifest, runs_dir, raw_df=raw)

    print("=" * 98)
    print(
        f"T31 TRIAL CHECK | games={manifest['game'].tolist()} | "
        f"max_decomp_err={max_derr:.3e} | max_t29_t600_err={max_t29_err:.3e} | "
        f"max_pol_vs_csv_t600_err={max_csv_err:.3e}"
    )
    print("=" * 98)
    for arm in ARMS:
        sub_r = raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))]
        w600_gm = math.exp(sub_r.groupby("train_seed")["log_level"].mean().mean())
        sub_p = pol_df[pol_df["arm"] == arm]
        print(
            f"  {arm:13s} | w600={w600_gm:.4e} | drop1e3={sub_p['dropped_1e3'].mean():.4f} "
            f"(t3={sub_p['dropped_1e3_t3'].mean():.4f}) | n_t3<1e-12={int(sub_p['t3_lt_1e12'].sum())}/{len(sub_p)} "
            f"| cond_expl(0..3)=[{sub_p['cond_expl_t0'].mean():.3e}, {sub_p['cond_expl_t1'].mean():.3e}, "
            f"{sub_p['cond_expl_t2'].mean():.3e}, {sub_p['cond_expl_t3'].mean():.3e}]"
        )


def print_report(summary: dict):
    print("=" * 98)
    print(
        f"T31 SUMMARY | stages=8 skewed P_TYPE={summary['p_type']} | passes={summary['passes']} "
        f"games_per_pass={summary['games_per_pass']} lam={summary['lam']} | n={summary['n_games']} "
        f"seeds={summary['train_seeds']} | ckpts: w300={summary['n_ckpts_w300']}, w600={summary['n_ckpts_w600']}"
    )
    print(
        f"  Exact checks: max_decomp={summary['max_cond_expl_decomp_err']:.3e} (<=1e-12), "
        f"max_t29_t600={summary['max_t29_t600_parity_err']:.3e} (<=1e-12), "
        f"max_csv_t600={summary['max_policy_vs_csv_t600_err']:.3e} (<=1e-6), "
        f"trainer_cpu={summary['total_trainer_cpu_s']:.1f}s"
    )
    print("=" * 98)

    for m in ("w600", "t600", "w300", "t300"):
        lv = summary["arm_levels"][m]
        print(f"\n--- Metric: {m} ---")
        print("  GM NC: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
        for cname, _, _ in CONTRAST_SPECS:
            r = summary["contrasts"][m][cname]
            print(
                f"  {cname:18s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, df={r['df']}, p={r['p_two_sided']:.4g})"
            )

    print("\n--- Final Policies (t=600): Move Dropping, Rare-Type Floor Counts & Per-Type cond_expl(t) ---")
    for arm in ARMS:
        pdg = summary["policy_diagnostics"][arm]
        ce = pdg["gm_cond_expl"]
        ac = pdg["arith_cond_expl"]
        print(
            f"  {arm:13s} | drop1e3={pdg['dropped_1e3_mean']:.4f} (thin={pdg['dropped_1e3_thin_mean']:.4f}, "
            f"t3={pdg['dropped_1e3_t3_mean']:.4f}, mix={pdg['dropped_1e3_mixed_mean']:.4f}) "
            f"| drop1e2={pdg['dropped_1e2_mean']:.4f} | min_p={pdg['min_prob_on_lp_used_min']:.3e} "
            f"| n_t3<1e-12={pdg['n_t3_lt_1e12_seeds']}/16 (min_ce3={pdg['min_cond_expl_t3']:.3e})"
        )
        print(
            f"                | GM cond_expl: t0={ce['t0']:.3e} t1={ce['t1']:.3e} t2={ce['t2']:.3e} "
            f"t3={ce['t3']:.3e} | thin23={ce['thin23']:.3e} common01={ce['common01']:.3e} "
            f"| arith t3={ac['t3']:.3e} | thin23 share of NC={100*ac['thin23_share_of_nc']:.1f}% "
            f"(t3={100*ac['t3_share_of_nc']:.1f}%)"
        )

    print("\n--- Per-Type cond_expl Paired Ratios (t=600, df=7) ---")
    for k in ("t3", "thin23", "common01", "t0", "t1", "t2"):
        print(f"  Subset {k}:")
        for cname, _, _ in CONTRAST_SPECS:
            r = summary["cond_expl_contrasts"][k][cname]
            print(
                f"    {cname:18s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
            )

    print("\n--- Rare-Type Sensitivity Checks (cond_expl(3): floor=1e-12, arith-seed-then-GM, arith ratio/diff) ---")
    for cname, _, _ in CONTRAST_SPECS:
        s = summary["rare_sensitivity"][cname]
        f12 = s["floor_1e12_gm"]
        la = s["arith_seed_mean_then_gm"]
        ad = s["arith_mean_diff_and_ratio"]
        print(
            f"  {cname:18s} | floor=1e-12 GM: {f12['ratio']:.3f} [{f12['ci_lo']:.3f}, {f12['ci_hi']:.3f}] "
            f"| arith-seed GM: {la['ratio']:.3f} [{la['ci_lo']:.3f}, {la['ci_hi']:.3f}] "
            f"| ratio-of-means: {ad['ratio_of_means']:.3f} (diff={ad['mean_diff']:+.3e}, p={ad['p_two_sided']:.4g})"
        )

    print("\n=== PRE-REGISTERED PRIMARY VERDICTS (df = 7, paired 95% t-CI) ===")
    for k in ("BB1", "BB2", "BB3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:39s} | {v['contrast']} = {v['ratio']:.3f} "
            f"[{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )
    print(f"  Combined: {summary['combined_outcome']['summary']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th31")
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
