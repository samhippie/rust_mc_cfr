"""Topic T36: Pre-registered two-domain reader and statistical analyzer for LR annealing &
EMA weight averaging (avg = 0.99) across Part A (cyclic A=5, share=0.05, passes=1,200) and
Part B (skewed S=8 ladders, share=0.01, passes=600).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Enforces exact float64 parity guards across BOTH domains:
  - Part A: <= 1e-12 exact parity (th_games vs t29_learn) on ALL saved raw & EMA checkpoints
    t in {600, 900, 1000, 1100, 1200} and exact uniform Kuhn mixtures over {900, 1000, 1100, 1200},
    <= 1e-6 CSV parity across ALL saved checkpoints, and exact causality check through t = 600:
    max |lr_late - lr_const| == 0.0 for BOTH raw and EMA.
  - Part B: <= 1e-12 exact cond_expl(0..3) decomposition error for raw and EMA, <= 1e-12 exact
    parity (th_games vs t29_learn) at t in {300, 600} for raw and EMA, <= 1e-6 CSV parity, and
    exact causality check through t = 300: max |lr_late - lr_const| == 0.0 for BOTH raw and EMA.

Pre-registered primary hypotheses (raw weights, exact df = 7 paired 95% t-CI, t_{0.975,7} = 2.3646):
  - GG1: Domain A w1200, lr_lin10 / lr_const  (< 0.85 ANNEALING HELPS A5; > 1.15 ANNEALING HURTS A5)
  - GG2: Domain B w600,  lr_lin10 / lr_const  (< 0.85 ANNEALING HELPS S8; > 1.15 ANNEALING HURTS S8)
  - GG3: Domain A w1200, lr_late  / lr_lin10  (< 0.85 LATE DECAY BEATS LINEAR A5; > 1.15 LATE DECAY WORSE THAN LINEAR A5)
  - GG4: Domain B w600,  lr_late  / lr_lin10  (< 0.85 LATE DECAY BEATS LINEAR S8; > 1.15 LATE DECAY WORSE THAN LINEAR S8)
  - Exhaustive mutually exclusive 6-row partition (R1-R6) of all 3^4 = 81 tuples of (GG1, GG2, GG3, GG4)
    with exact tuple counts (9, 3, 15, 3, 45, 6).

Exports compact results:
  - results/th36-a-{games,per-game,contrasts,ratios}.csv
  - results/th36-b-{games,per-game,contrasts,ratios,policy-diag}.csv
  - results/th36-summary.json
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
import th36_games as G36  # noqa: E402

ARMS = ("lr_const", "lr_lin10", "lr_late", "lr_lin50")

FLOOR = 1e-17
FLOOR_SENS = 1e-12

PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_B_SAVE_CKPTS = (300, 600)

W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

ALL_ARM_PAIRS = (
    ("lr_lin10", "lr_const"),
    ("lr_late", "lr_lin10"),
    ("lr_late", "lr_const"),
    ("lr_lin50", "lr_lin10"),
    ("lr_lin50", "lr_const"),
    ("lr_lin50", "lr_late"),
)

GG1_VALUES = ("ANNEALING HELPS A5", "ANNEALING HURTS A5", "UNDECIDED")
GG2_VALUES = ("ANNEALING HELPS S8", "ANNEALING HURTS S8", "UNDECIDED")
GG3_VALUES = ("LATE DECAY BEATS LINEAR A5", "LATE DECAY WORSE THAN LINEAR A5", "UNDECIDED")
GG4_VALUES = ("LATE DECAY BEATS LINEAR S8", "LATE DECAY WORSE THAN LINEAR S8", "UNDECIDED")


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


def verdict_gg1(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "ANNEALING HELPS A5"
    if res["ci_lo"] > 1.15:
        return "ANNEALING HURTS A5"
    return "UNDECIDED"


def verdict_gg2(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "ANNEALING HELPS S8"
    if res["ci_lo"] > 1.15:
        return "ANNEALING HURTS S8"
    return "UNDECIDED"


def verdict_gg3(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "LATE DECAY BEATS LINEAR A5"
    if res["ci_lo"] > 1.15:
        return "LATE DECAY WORSE THAN LINEAR A5"
    return "UNDECIDED"


def verdict_gg4(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "LATE DECAY BEATS LINEAR S8"
    if res["ci_lo"] > 1.15:
        return "LATE DECAY WORSE THAN LINEAR S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (GG1, GG2, GG3, GG4) with exact counts (9, 3, 15, 3, 45, 6)."""
    if v1 not in GG1_VALUES:
        raise ValueError(f"Invalid GG1: {v1!r}")
    if v2 not in GG2_VALUES:
        raise ValueError(f"Invalid GG2: {v2!r}")
    if v3 not in GG3_VALUES:
        raise ValueError(f"Invalid GG3: {v3!r}")
    if v4 not in GG4_VALUES:
        raise ValueError(f"Invalid GG4: {v4!r}")

    a_h1 = v1 == "ANNEALING HELPS A5"
    a_h2 = v2 == "ANNEALING HELPS S8"
    a_x1 = v1 == "ANNEALING HURTS A5"
    a_x2 = v2 == "ANNEALING HURTS S8"
    if (a_h1 or a_h2) and not (a_x1 or a_x2):
        an = "AN_HELP"
    elif (a_x1 or a_x2) and not (a_h1 or a_h2):
        an = "AN_HURT"
    elif (a_h1 and a_x2) or (a_x1 and a_h2):
        an = "AN_SPLIT"
    else:
        an = "AN_UND"

    l_h3 = v3 == "LATE DECAY BEATS LINEAR A5"
    l_h4 = v4 == "LATE DECAY BEATS LINEAR S8"
    l_x3 = v3 == "LATE DECAY WORSE THAN LINEAR A5"
    l_x4 = v4 == "LATE DECAY WORSE THAN LINEAR S8"
    if (l_h3 or l_h4) and not (l_x3 or l_x4):
        lt = "LT_HELP"
    elif (l_x3 or l_x4) and not (l_h3 or l_h4):
        lt = "LT_HURT"
    elif (l_h3 and l_x4) or (l_x3 and l_h4):
        lt = "LT_SPLIT"
    else:
        lt = "LT_UND"

    if an == "AN_HELP" and lt == "LT_HELP":
        row, label = (
            "R1",
            "ANNEALING HELPS AND LATE DECAY IMPROVES ON LINEAR: decay beats constant LR AND holding LR flat to T/2 improves further (strong Batch 22 continuation candidate!)",
        )
    elif an == "AN_HELP" and lt == "LT_UND":
        row, label = (
            "R2",
            "LINEAR ANNEALING HELPS; LATE DECAY EQUIVALENT/UNDECIDED: LR decay clearly beats constant LR; late-half schedule offers no proven extra gain",
        )
    elif an == "AN_HELP" and lt in ("LT_HURT", "LT_SPLIT"):
        row, label = (
            "R3",
            "EARLY LINEAR ANNEALING BEATS BOTH CONSTANT AND LATE DECAY (or late decay splits domains): report (GG3, GG4) explicitly",
        )
    elif an == "AN_UND" and lt == "LT_HELP":
        row, label = (
            "R4",
            "LATE DECAY BEATS LINEAR EVEN WHILE LINEAR VS CONSTANT IS UNDECIDED: holding LR higher early + decaying late outperforms steady linear decay",
        )
    elif an in ("AN_HURT", "AN_SPLIT"):
        row, label = (
            "R5",
            "STANDARD LINEAR ANNEALING HURTS ON AT LEAST ONE DOMAIN: report (GG1, GG2, GG3, GG4) and compare EMA ema/raw secondaries",
        )
    elif an == "AN_UND" and lt in ("LT_UND", "LT_HURT", "LT_SPLIT"):
        row, label = (
            "R6",
            "NO PRIMARY ANNEALING WIN: linear vs constant is undecided and late decay does not beat linear without hurting (inspect EMA and lr_lin50 secondaries)",
        )
    else:
        raise AssertionError(f"Unreachable partition state: {(an, lt)} from {(v1, v2, v3, v4)}")

    return dict(
        tuple=[v1, v2, v3, v4],
        an_state=an,
        lt_state=lt,
        row=row,
        label=label,
        summary=f"{row}: {label}",
    )


def _aggregate_window(raw: pd.DataFrame, group_cols: list[str], t_set: set[int], col_prefix: str, val_col: str = "log_level") -> pd.DataFrame:
    sub = raw[raw["t"].isin(t_set)]
    expected_n = len(t_set)
    per_seed = (
        sub.groupby(group_cols, as_index=False)
        .agg(
            **{
                f"{col_prefix}": (val_col, "mean"),
                f"n_{col_prefix}": ("t", "count"),
            }
        )
    )
    if (per_seed[f"n_{col_prefix}"] != expected_n).any():
        bad = per_seed[per_seed[f"n_{col_prefix}"] != expected_n]
        raise ValueError(
            f"Window {col_prefix} expected {expected_n} checkpoints per group, mismatch:\n{bad.head()}"
        )
    return per_seed


# ==============================================================================
# PART A: Cyclic A=5 (stages=2, actions=5, types=2, share=0.05, passes=1,200)
# ==============================================================================

def evaluate_saved_policies_a(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    runs_path = Path(runs_dir)
    csv_lookup: dict[tuple[str, str, int, int], tuple[float, float]] = {}
    if raw_df is not None:
        sub = raw_df[raw_df["t"].isin(set(PART_A_SAVE_CKPTS))]
        for r in sub.itertuples():
            csv_lookup[(r.game, r.arm, int(r.train_seed), int(r.t))] = (float(r.level), float(r.ema_level))

    rows = []
    max_ckpt_err = 0.0
    max_ema_ckpt_err = 0.0
    max_mix_err = 0.0
    max_ema_mix_err = 0.0
    max_csv_err = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing Part A saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G36.a_build_th_game(game_seed)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12
        rng = float(g_th.range)
        assert abs(rng - 2.0) <= 1e-12

        for arm in ARMS:
            for seed_str, sdata in payload["arms"][arm]["seeds"].items():
                train_seed = int(seed_str)
                sigs_by_ck = {}
                esigs_by_ck = {}
                th_nc = {}
                th_enc = {}
                for ck in PART_A_SAVE_CKPTS:
                    cs = str(ck)
                    sig = G36.a_map_t29_to_th_sigma(g_th, sdata["ckpts"][cs])
                    nc = float(g_th.nash_conv(g_th.plans(sig)) / rng)
                    err = abs(nc - float(sdata["t29_ckpt_nc"][cs]))
                    max_ckpt_err = max(max_ckpt_err, err)
                    assert err <= 1e-12, f"A raw t={ck} parity err {err:.3e} on {game_name}/{arm}/{train_seed}"
                    th_nc[ck] = nc
                    sigs_by_ck[ck] = sig

                    esig = G36.a_map_t29_to_th_sigma(g_th, sdata["ema_ckpts"][cs])
                    enc = float(g_th.nash_conv(g_th.plans(esig)) / rng)
                    eerr = abs(enc - float(sdata["t29_ema_ckpt_nc"][cs]))
                    max_ema_ckpt_err = max(max_ema_ckpt_err, eerr)
                    assert eerr <= 1e-12, f"A ema t={ck} parity err {eerr:.3e} on {game_name}/{arm}/{train_seed}"
                    th_enc[ck] = enc
                    esigs_by_ck[ck] = esig

                    if (game_name, arm, train_seed, ck) in csv_lookup:
                        cl, ecl = csv_lookup[(game_name, arm, train_seed, ck)]
                        max_csv_err = max(max_csv_err, abs(nc - cl), abs(enc - ecl))
                        assert abs(nc - cl) <= 1e-6 and abs(enc - ecl) <= 1e-6

                x_mix, sigma_mix = G36.a_kuhn_weighted_mix_plans(
                    g_th, [sigs_by_ck[c] for c in PART_A_MIX_CKPTS], G36.A_UNIFORM_MIX_WEIGHTS
                )
                nc_mix = float(g_th.nash_conv(x_mix) / rng)
                err_m = abs(nc_mix - float(sdata["t29_mix_nc"]))
                max_mix_err = max(max_mix_err, err_m)
                assert err_m <= 1e-12

                ex_mix, esigma_mix = G36.a_kuhn_weighted_mix_plans(
                    g_th, [esigs_by_ck[c] for c in PART_A_MIX_CKPTS], G36.A_UNIFORM_MIX_WEIGHTS
                )
                enc_mix = float(g_th.nash_conv(ex_mix) / rng)
                err_em = abs(enc_mix - float(sdata["t29_ema_mix_nc"]))
                max_ema_mix_err = max(max_ema_mix_err, err_em)
                assert err_em <= 1e-12

                dm_1200 = G36.a_dropped_metrics(g_th, sol, sigs_by_ck[1200], sigma_thresh=0.02)
                dm_ema_1200 = G36.a_dropped_metrics(g_th, sol, esigs_by_ck[1200], sigma_thresh=0.02)
                dm_mix = G36.a_dropped_metrics(g_th, sol, sigma_mix, sigma_thresh=0.02)
                dm_ema_mix = G36.a_dropped_metrics(g_th, sol, esigma_mix, sigma_thresh=0.02)

                rows.append(
                    dict(
                        game=game_name,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        nc_t600=th_nc[600],
                        nc_t1200=th_nc[1200],
                        nc_mix=nc_mix,
                        ema_nc_t600=th_enc[600],
                        ema_nc_t1200=th_enc[1200],
                        ema_nc_mix=enc_mix,
                        log_t600=math.log(max(th_nc[600], FLOOR)),
                        log_t1200=math.log(max(th_nc[1200], FLOOR)),
                        log_mix=math.log(max(nc_mix, FLOOR)),
                        log_ema_t600=math.log(max(th_enc[600], FLOOR)),
                        log_ema_t1200=math.log(max(th_enc[1200], FLOOR)),
                        log_ema_mix=math.log(max(enc_mix, FLOOR)),
                        dropped_1e3_t1200=dm_1200["dropped_1e3"],
                        dropped_1e2_t1200=dm_1200["dropped_1e2"],
                        min_prob_t1200=dm_1200["min_prob_on_lp_used"],
                        dropped_1e3_ema_t1200=dm_ema_1200["dropped_1e3"],
                        dropped_1e3_mix=dm_mix["dropped_1e3"],
                        dropped_1e3_ema_mix=dm_ema_mix["dropped_1e3"],
                    )
                )

    parity = dict(
        max_ckpt_parity_err=float(max_ckpt_err),
        max_ema_ckpt_parity_err=float(max_ema_ckpt_err),
        max_mix_parity_err=float(max_mix_err),
        max_ema_mix_parity_err=float(max_ema_mix_err),
        max_csv_parity_err=float(max_csv_err),
    )
    return pd.DataFrame(rows), parity


def load_and_summarize_a(manifest_path: str | Path, runs_dir: str | Path):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    frames = [pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()]
    raw = pd.concat(frames, ignore_index=True)

    assert sorted(raw["passes"].unique().tolist()) == [1200]
    assert set(manifest["game"]) == set(raw["game"])
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    raw["log_level_s12"] = np.log(np.maximum(raw["level"].astype(float), FLOOR_SENS))
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_ema_level"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_level_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600", "log_level")
    ps_w1200 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_w1200", "log_level")
    ps_w1200_s12 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_w1200_s12", "log_level_s12")
    ps_ema_w1200 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200", "log_ema_level")
    ps_ema_w1200_s12 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200_s12", "log_ema_level_s12")
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_arith = (
        raw[raw["t"].isin(set(W1200_CKPTS))]
        .groupby(keys, as_index=False)
        .agg(arith_w1200=("level", "mean"), arith_ema_w1200=("ema_num", "mean"))
    )
    ps_cpu = raw[raw["t"] == 1200].groupby(keys, as_index=False).agg(cpu_s_game=("cpu_s_game", "first"))

    pol_df, parity = evaluate_saved_policies_a(manifest, runs_dir, raw_df=raw)

    per_seed = (
        ps_w600.merge(ps_w1200, on=keys)
        .merge(ps_w1200_s12, on=keys)
        .merge(ps_ema_w600, on=keys)
        .merge(ps_ema_w1200, on=keys)
        .merge(ps_ema_w1200_s12, on=keys)
        .merge(ps_arith, on=keys)
        .merge(ps_cpu, on=keys)
        .merge(pol_df, on=keys)
    )

    # Exact causality check: lr_late == lr_const through t = 600 (raw AND EMA)
    sub_600 = raw[raw["t"] <= 600]
    p_raw_600 = sub_600.pivot(index=["game", "train_seed", "t"], columns="arm", values="level")
    max_late_const_raw_le600 = float(np.max(np.abs(p_raw_600["lr_late"] - p_raw_600["lr_const"])))
    sub_ema_600 = raw[(raw["t"] >= 400) & (raw["t"] <= 600)]
    p_ema_600 = sub_ema_600.pivot(index=["game", "train_seed", "t"], columns="arm", values="ema_num")
    max_late_const_ema_le600 = float(np.max(np.abs(p_ema_600["lr_late"] - p_ema_600["lr_const"])))
    if max_late_const_raw_le600 != 0.0 or max_late_const_ema_le600 != 0.0:
        raise AssertionError(
            f"Part A causality violated through t=600: raw={max_late_const_raw_le600}, ema={max_late_const_ema_le600}"
        )
    parity["max_late_const_raw_le600"] = max_late_const_raw_le600
    parity["max_late_const_ema_le600"] = max_late_const_ema_le600

    agg_cols = [
        "log_w600", "log_w1200", "log_w1200_s12",
        "log_ema_w600", "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_mix",
        "log_ema_t600", "log_ema_t1200", "log_ema_mix",
        "arith_w1200", "arith_ema_w1200",
        "dropped_1e3_t1200", "dropped_1e2_t1200", "dropped_1e3_ema_t1200",
        "dropped_1e3_mix", "dropped_1e3_ema_mix",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    per_game["cpu_s_game"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["cpu_s_game"].first()["cpu_s_game"]
    per_game["min_prob_t1200"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob_t1200"].min()["min_prob_t1200"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = ("log_w600", "log_w1200", "log_w1200_s12", "log_ema_w600", "log_ema_w1200", "log_ema_w1200_s12", "log_t600", "log_t1200", "log_mix", "log_ema_t600", "log_ema_t1200", "log_ema_mix")
    piv = {m: per_game.pivot(index="game", columns="arm", values=m).loc[game_order] for m in metrics}
    piv_ar = per_game.pivot(index="game", columns="arm", values="arith_w1200").loc[game_order]
    piv_ar_ema = per_game.pivot(index="game", columns="arm", values="arith_ema_w1200").loc[game_order]

    contrasts = {}
    contrast_rows = []

    def add_c(key, kind, metric, num_a, den_a, log_num, log_den):
        res = paired_log_ratio_ci(log_num, log_den)
        contrasts[key] = res
        contrast_rows.append(dict(key=key, kind=kind, metric=metric, num=num_a, den=den_a, **res))
        return res

    gg1_res = add_c("GG1_lr_lin10_over_lr_const_w1200", "primary", "w1200", "lr_lin10", "lr_const", piv["log_w1200"]["lr_lin10"].values, piv["log_w1200"]["lr_const"].values)
    gg3_res = add_c("GG3_lr_late_over_lr_lin10_w1200", "primary", "w1200", "lr_late", "lr_lin10", piv["log_w1200"]["lr_late"].values, piv["log_w1200"]["lr_lin10"].values)

    for m, label in (
        ("log_w1200", "w1200"),
        ("log_w1200_s12", "w1200_f12"),
        ("log_ema_w1200", "ema_w1200"),
        ("log_ema_w1200_s12", "ema_w1200_f12"),
        ("log_w600", "w600"),
        ("log_ema_w600", "ema_w600"),
        ("log_t1200", "t1200"),
        ("log_ema_t1200", "ema_t1200"),
        ("log_mix", "mix"),
        ("log_ema_mix", "ema_mix"),
    ):
        for na, da in ALL_ARM_PAIRS:
            add_c(f"{na}_over_{da}_{label}", "secondary", label, na, da, piv[m][na].values, piv[m][da].values)

    for arm in ARMS:
        add_c(f"{arm}_ema_over_raw_w1200", "ema_vs_raw", "w1200", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w1200"][arm].values, piv["log_w1200"][arm].values)
        add_c(f"{arm}_ema_over_raw_t1200", "ema_vs_raw", "t1200", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t1200"][arm].values, piv["log_t1200"][arm].values)
        add_c(f"{arm}_ema_over_raw_mix", "ema_vs_raw", "mix", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_mix"][arm].values, piv["log_mix"][arm].values)
        add_c(f"{arm}_w1200_over_w600", "within_arm", "w1200_over_w600", f"{arm}(w1200)", f"{arm}(w600)", piv["log_w1200"][arm].values, piv["log_w600"][arm].values)
        add_c(f"{arm}_mix_over_t1200", "within_arm", "mix_over_t1200", f"{arm}(mix)", f"{arm}(t1200)", piv["log_mix"][arm].values, piv["log_t1200"][arm].values)

    arith_sens = {
        f"{na}_over_{da}_w1200": paired_arith_diff_ci(piv_ar[na].values, piv_ar[da].values)
        for na, da in ALL_ARM_PAIRS
    }
    arith_ema_sens = {
        f"{na}_over_{da}_ema_w1200": paired_arith_diff_ci(piv_ar_ema[na].values, piv_ar_ema[da].values)
        for na, da in ALL_ARM_PAIRS
    }

    arm_levels = {
        m.replace("log_", ""): {arm: float(math.exp(piv[m][arm].mean())) for arm in ARMS}
        for m in ("log_w600", "log_w1200", "log_ema_w600", "log_ema_w1200", "log_t600", "log_t1200", "log_ema_t600", "log_ema_t1200", "log_mix", "log_ema_mix")
    }

    diagnostics = {}
    for arm in ARMS:
        sg = per_game[per_game["arm"] == arm]
        diagnostics[arm] = dict(
            dropped_1e3_t1200_mean=float(sg["dropped_1e3_t1200"].mean()),
            dropped_1e2_t1200_mean=float(sg["dropped_1e2_t1200"].mean()),
            dropped_1e3_ema_t1200_mean=float(sg["dropped_1e3_ema_t1200"].mean()),
            dropped_1e3_mix_mean=float(sg["dropped_1e3_mix"].mean()),
            dropped_1e3_ema_mix_mean=float(sg["dropped_1e3_ema_mix"].mean()),
            min_prob_t1200_min=float(sg["min_prob_t1200"].min()),
        )

    per_game_ratios = []
    for g in game_order:
        per_game_ratios.append(
            dict(
                game=g,
                lr_lin10_over_lr_const_w1200=float(math.exp(piv["log_w1200"].loc[g, "lr_lin10"] - piv["log_w1200"].loc[g, "lr_const"])),
                lr_late_over_lr_lin10_w1200=float(math.exp(piv["log_w1200"].loc[g, "lr_late"] - piv["log_w1200"].loc[g, "lr_lin10"])),
                lr_lin50_over_lr_lin10_w1200=float(math.exp(piv["log_w1200"].loc[g, "lr_lin50"] - piv["log_w1200"].loc[g, "lr_lin10"])),
                lr_lin10_over_lr_const_ema_w1200=float(math.exp(piv["log_ema_w1200"].loc[g, "lr_lin10"] - piv["log_ema_w1200"].loc[g, "lr_const"])),
                lr_late_over_lr_lin10_ema_w1200=float(math.exp(piv["log_ema_w1200"].loc[g, "lr_late"] - piv["log_ema_w1200"].loc[g, "lr_lin10"])),
            )
        )

    summary = dict(
        domain="a",
        n_games=len(manifest),
        passes=1200,
        share=0.05,
        avg=0.99,
        avg_from=400,
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        diagnostics=diagnostics,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary, gg1_res, gg3_res


# ==============================================================================
# PART B: Skewed Rare-Type S=8 Ladders (share=0.01, passes=600)
# ==============================================================================

def evaluate_saved_policies_b(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    runs_path = Path(runs_dir)
    csv_lookup: dict[tuple[str, str, int, int], tuple[float, float]] = {}
    if raw_df is not None:
        sub = raw_df[raw_df["t"].isin(set(PART_B_SAVE_CKPTS))]
        for r in sub.itertuples():
            csv_lookup[(r.game, r.arm, int(r.train_seed), int(r.t))] = (float(r.level), float(r.ema_level))

    rows = []
    max_t29_err = 0.0
    max_ema_t29_err = 0.0
    max_decomp_err = 0.0
    max_csv_err = 0.0

    for mrow in manifest.itertuples():
        game_name = mrow.game
        game_seed = int(mrow.seed)
        pol_path = runs_path / f"{game_name}_policies.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Missing Part B saved policies file: {pol_path}")
        payload = json.loads(pol_path.read_text(encoding="utf-8"))

        g_th = G36.b_build_th_game(G36.B_STAGES, game_seed, p_type=G36.B_P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12

        for arm in ARMS:
            for seed_str, sdata in payload["arms"][arm]["seeds"].items():
                train_seed = int(seed_str)
                for ck in PART_B_SAVE_CKPTS:
                    cs = str(ck)
                    sig = G36.b_map_t29_to_th_sigma(g_th, sdata["ckpts"][cs], stages=G36.B_STAGES)
                    ce = G36.b_cond_expl_by_type(g_th, sig, p_type=G36.B_P_TYPE)
                    err_t29 = abs(ce["nash_conv"] - float(sdata["t29_ckpt_nc"][cs]))
                    max_t29_err = max(max_t29_err, err_t29)
                    max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                    assert err_t29 <= 1e-12 and ce["decomp_err"] <= 1e-12

                    esig = G36.b_map_t29_to_th_sigma(g_th, sdata["ema_ckpts"][cs], stages=G36.B_STAGES)
                    ece = G36.b_cond_expl_by_type(g_th, esig, p_type=G36.B_P_TYPE)
                    err_et29 = abs(ece["nash_conv"] - float(sdata["t29_ema_ckpt_nc"][cs]))
                    max_ema_t29_err = max(max_ema_t29_err, err_et29)
                    max_decomp_err = max(max_decomp_err, ece["decomp_err"])
                    assert err_et29 <= 1e-12 and ece["decomp_err"] <= 1e-12

                    if (game_name, arm, train_seed, ck) in csv_lookup:
                        cl, ecl = csv_lookup[(game_name, arm, train_seed, ck)]
                        max_csv_err = max(max_csv_err, abs(ce["nash_conv"] - cl), abs(ece["nash_conv"] - ecl))
                        assert abs(ce["nash_conv"] - cl) <= 1e-6 and abs(ece["nash_conv"] - ecl) <= 1e-6

                    if ck == 600:
                        dm = G36.b_dropped_metrics(g_th, sol, sig)
                        edm = G36.b_dropped_metrics(g_th, sol, esig)
                        c01 = (0.55 * ce["cond_expl"][0] + 0.25 * ce["cond_expl"][1]) / 0.80
                        ec01 = (0.55 * ece["cond_expl"][0] + 0.25 * ece["cond_expl"][1]) / 0.80
                        rows.append(
                            dict(
                                game=game_name,
                                game_seed=game_seed,
                                arm=arm,
                                train_seed=train_seed,
                                nc_t600=ce["nash_conv"],
                                ema_nc_t600=ece["nash_conv"],
                                ce_t0=ce["cond_expl"][0],
                                ce_t1=ce["cond_expl"][1],
                                ce_t2=ce["cond_expl"][2],
                                ce_t3=ce["cond_expl"][3],
                                ce_common01=c01,
                                ece_t0=ece["cond_expl"][0],
                                ece_t1=ece["cond_expl"][1],
                                ece_t2=ece["cond_expl"][2],
                                ece_t3=ece["cond_expl"][3],
                                ece_common01=ec01,
                                log_t600=math.log(max(ce["nash_conv"], FLOOR)),
                                log_ema_t600=math.log(max(ece["nash_conv"], FLOOR)),
                                log_ce_t3=math.log(max(ce["cond_expl"][3], FLOOR)),
                                log_ece_t3=math.log(max(ece["cond_expl"][3], FLOOR)),
                                log_ce_t3_s12=math.log(max(ce["cond_expl"][3], FLOOR_SENS)),
                                log_ce_common01=math.log(max(c01, FLOOR)),
                                log_ece_common01=math.log(max(ec01, FLOOR)),
                                dropped_1e3=dm["dropped_1e3"],
                                dropped_1e3_ema=edm["dropped_1e3"],
                                min_prob=dm["min_prob_on_lp_used"],
                            )
                        )

    parity = dict(
        max_t29_err=float(max_t29_err),
        max_ema_t29_err=float(max_ema_t29_err),
        max_decomp_err=float(max_decomp_err),
        max_csv_err=float(max_csv_err),
    )
    return pd.DataFrame(rows), parity


def load_and_summarize_b(manifest_path: str | Path, runs_dir: str | Path):
    manifest = pd.read_csv(manifest_path)
    runs_path = Path(runs_dir)
    frames = [pd.read_csv(runs_path / f"{r.game}.csv") for r in manifest.itertuples()]
    raw = pd.concat(frames, ignore_index=True)

    assert sorted(raw["passes"].unique().tolist()) == [600]
    assert set(manifest["game"]) == set(raw["game"])
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    raw["log_level_s12"] = np.log(np.maximum(raw["level"].astype(float), FLOOR_SENS))
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_ema_level"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_level_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps_w300 = _aggregate_window(raw, keys, set(W300_CKPTS), "log_w300", "log_level")
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600", "log_level")
    ps_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600_s12", "log_level_s12")
    ps_ema_w300 = _aggregate_window(raw, keys, set(W300_CKPTS), "log_ema_w300", "log_ema_level")
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_ema_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600_s12", "log_ema_level_s12")
    ps_arith = (
        raw[raw["t"].isin(set(W600_CKPTS))]
        .groupby(keys, as_index=False)
        .agg(arith_w600=("level", "mean"), arith_ema_w600=("ema_num", "mean"))
    )
    ps_cpu = raw[raw["t"] == 600].groupby(keys, as_index=False).agg(cpu_s_game=("cpu_s_game", "first"))

    pol_df, parity = evaluate_saved_policies_b(manifest, runs_dir, raw_df=raw)

    per_seed = (
        ps_w300.merge(ps_w600, on=keys)
        .merge(ps_w600_s12, on=keys)
        .merge(ps_ema_w300, on=keys)
        .merge(ps_ema_w600, on=keys)
        .merge(ps_ema_w600_s12, on=keys)
        .merge(ps_arith, on=keys)
        .merge(ps_cpu, on=keys)
        .merge(pol_df, on=keys)
    )

    # Exact causality check: lr_late == lr_const through t = 300 (raw AND EMA)
    sub_300 = raw[raw["t"] <= 300]
    p_raw_300 = sub_300.pivot(index=["game", "train_seed", "t"], columns="arm", values="level")
    max_late_const_raw_le300 = float(np.max(np.abs(p_raw_300["lr_late"] - p_raw_300["lr_const"])))
    sub_ema_300 = raw[(raw["t"] >= 200) & (raw["t"] <= 300)]
    p_ema_300 = sub_ema_300.pivot(index=["game", "train_seed", "t"], columns="arm", values="ema_num")
    max_late_const_ema_le300 = float(np.max(np.abs(p_ema_300["lr_late"] - p_ema_300["lr_const"])))
    if max_late_const_raw_le300 != 0.0 or max_late_const_ema_le300 != 0.0:
        raise AssertionError(
            f"Part B causality violated through t=300: raw={max_late_const_raw_le300}, ema={max_late_const_ema_le300}"
        )
    parity["max_late_const_raw_le300"] = max_late_const_raw_le300
    parity["max_late_const_ema_le300"] = max_late_const_ema_le300

    agg_cols = [
        "log_w300", "log_w600", "log_w600_s12",
        "log_ema_w300", "log_ema_w600", "log_ema_w600_s12",
        "log_t600", "log_ema_t600",
        "log_ce_t3", "log_ece_t3", "log_ce_t3_s12",
        "log_ce_common01", "log_ece_common01",
        "arith_w600", "arith_ema_w600",
        "dropped_1e3", "dropped_1e3_ema",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    per_game["cpu_s_game"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["cpu_s_game"].first()["cpu_s_game"]
    per_game["min_prob"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob"].min()["min_prob"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w300", "log_w600", "log_w600_s12",
        "log_ema_w300", "log_ema_w600", "log_ema_w600_s12",
        "log_t600", "log_ema_t600",
        "log_ce_t3", "log_ece_t3", "log_ce_t3_s12",
        "log_ce_common01", "log_ece_common01",
    )
    piv = {m: per_game.pivot(index="game", columns="arm", values=m).loc[game_order] for m in metrics}
    piv_ar = per_game.pivot(index="game", columns="arm", values="arith_w600").loc[game_order]
    piv_ar_ema = per_game.pivot(index="game", columns="arm", values="arith_ema_w600").loc[game_order]

    contrasts = {}
    contrast_rows = []

    def add_c(key, kind, metric, num_a, den_a, log_num, log_den):
        res = paired_log_ratio_ci(log_num, log_den)
        contrasts[key] = res
        contrast_rows.append(dict(key=key, kind=kind, metric=metric, num=num_a, den=den_a, **res))
        return res

    gg2_res = add_c("GG2_lr_lin10_over_lr_const_w600", "primary", "w600", "lr_lin10", "lr_const", piv["log_w600"]["lr_lin10"].values, piv["log_w600"]["lr_const"].values)
    gg4_res = add_c("GG4_lr_late_over_lr_lin10_w600", "primary", "w600", "lr_late", "lr_lin10", piv["log_w600"]["lr_late"].values, piv["log_w600"]["lr_lin10"].values)

    for m, label in (
        ("log_w600", "w600"),
        ("log_w600_s12", "w600_f12"),
        ("log_ema_w600", "ema_w600"),
        ("log_ema_w600_s12", "ema_w600_f12"),
        ("log_w300", "w300"),
        ("log_ema_w300", "ema_w300"),
        ("log_t600", "t600"),
        ("log_ema_t600", "ema_t600"),
        ("log_ce_t3", "ce_t3"),
        ("log_ece_t3", "ema_ce_t3"),
        ("log_ce_t3_s12", "ce_t3_f12"),
        ("log_ce_common01", "ce_common01"),
        ("log_ece_common01", "ema_ce_common01"),
    ):
        for na, da in ALL_ARM_PAIRS:
            add_c(f"{na}_over_{da}_{label}", "secondary", label, na, da, piv[m][na].values, piv[m][da].values)

    for arm in ARMS:
        add_c(f"{arm}_ema_over_raw_w600", "ema_vs_raw", "w600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w600"][arm].values, piv["log_w600"][arm].values)
        add_c(f"{arm}_ema_over_raw_t600", "ema_vs_raw", "t600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t600"][arm].values, piv["log_t600"][arm].values)
        add_c(f"{arm}_ema_over_raw_ce_t3", "ema_vs_raw", "ce_t3", f"{arm}(ema)", f"{arm}(raw)", piv["log_ece_t3"][arm].values, piv["log_ce_t3"][arm].values)
        add_c(f"{arm}_w600_over_w300", "within_arm", "w600_over_w300", f"{arm}(w600)", f"{arm}(w300)", piv["log_w600"][arm].values, piv["log_w300"][arm].values)

    arith_sens = {
        f"{na}_over_{da}_w600": paired_arith_diff_ci(piv_ar[na].values, piv_ar[da].values)
        for na, da in ALL_ARM_PAIRS
    }
    arith_ema_sens = {
        f"{na}_over_{da}_ema_w600": paired_arith_diff_ci(piv_ar_ema[na].values, piv_ar_ema[da].values)
        for na, da in ALL_ARM_PAIRS
    }

    arm_levels = {
        m.replace("log_", ""): {arm: float(math.exp(piv[m][arm].mean())) for arm in ARMS}
        for m in ("log_w300", "log_w600", "log_ema_w300", "log_ema_w600", "log_t600", "log_ema_t600", "log_ce_t3", "log_ece_t3", "log_ce_common01", "log_ece_common01")
    }

    policy_diag = {}
    for arm in ARMS:
        sg = per_game[per_game["arm"] == arm]
        policy_diag[arm] = dict(
            gm_ce_t3=float(math.exp(sg["log_ce_t3"].mean())),
            gm_ece_t3=float(math.exp(sg["log_ece_t3"].mean())),
            gm_ce_common01=float(math.exp(sg["log_ce_common01"].mean())),
            gm_ece_common01=float(math.exp(sg["log_ece_common01"].mean())),
            dropped_1e3_mean=float(sg["dropped_1e3"].mean()),
            dropped_1e3_ema_mean=float(sg["dropped_1e3_ema"].mean()),
            min_prob_min=float(sg["min_prob"].min()),
        )

    per_game_ratios = []
    for g in game_order:
        per_game_ratios.append(
            dict(
                game=g,
                lr_lin10_over_lr_const_w600=float(math.exp(piv["log_w600"].loc[g, "lr_lin10"] - piv["log_w600"].loc[g, "lr_const"])),
                lr_late_over_lr_lin10_w600=float(math.exp(piv["log_w600"].loc[g, "lr_late"] - piv["log_w600"].loc[g, "lr_lin10"])),
                lr_lin50_over_lr_lin10_w600=float(math.exp(piv["log_w600"].loc[g, "lr_lin50"] - piv["log_w600"].loc[g, "lr_lin10"])),
                lr_lin10_over_lr_const_ema_w600=float(math.exp(piv["log_ema_w600"].loc[g, "lr_lin10"] - piv["log_ema_w600"].loc[g, "lr_const"])),
                lr_late_over_lr_lin10_ema_w600=float(math.exp(piv["log_ema_w600"].loc[g, "lr_late"] - piv["log_ema_w600"].loc[g, "lr_lin10"])),
            )
        )

    summary = dict(
        domain="b",
        n_games=len(manifest),
        passes=600,
        share=0.01,
        avg=0.99,
        avg_from=200,
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        policy_diag=policy_diag,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), pol_df, summary, gg2_res, gg4_res


def combine_summaries(sum_a: dict, sum_b: dict, gg1_res: dict, gg2_res: dict, gg3_res: dict, gg4_res: dict) -> dict:
    v1 = verdict_gg1(gg1_res)
    v2 = verdict_gg2(gg2_res)
    v3 = verdict_gg3(gg3_res)
    v4 = verdict_gg4(gg4_res)
    comb = map_combined_outcome(v1, v2, v3, v4)

    eg1 = sum_a["contrasts"]["lr_lin10_over_lr_const_ema_w1200"]
    eg2 = sum_b["contrasts"]["lr_lin10_over_lr_const_ema_w600"]
    eg3 = sum_a["contrasts"]["lr_late_over_lr_lin10_ema_w1200"]
    eg4 = sum_b["contrasts"]["lr_late_over_lr_lin10_ema_w600"]
    ev1, ev2, ev3, ev4 = verdict_gg1(eg1), verdict_gg2(eg2), verdict_gg3(eg3), verdict_gg4(eg4)
    ecomb = map_combined_outcome(ev1, ev2, ev3, ev4)

    return dict(
        topic="T36",
        part_a=sum_a,
        part_b=sum_b,
        verdicts=dict(
            GG1=dict(verdict=v1, contrast="A5 w1200: lr_lin10 / lr_const", **gg1_res),
            GG2=dict(verdict=v2, contrast="S8 w600: lr_lin10 / lr_const", **gg2_res),
            GG3=dict(verdict=v3, contrast="A5 w1200: lr_late / lr_lin10", **gg3_res),
            GG4=dict(verdict=v4, contrast="S8 w600: lr_late / lr_lin10", **gg4_res),
        ),
        combined_outcome=comb,
        ema_verdicts=dict(
            GG1_ema=dict(verdict=ev1, contrast="A5 ema_w1200: lr_lin10 / lr_const", **eg1),
            GG2_ema=dict(verdict=ev2, contrast="S8 ema_w600: lr_lin10 / lr_const", **eg2),
            GG3_ema=dict(verdict=ev3, contrast="A5 ema_w1200: lr_late / lr_lin10", **eg3),
            GG4_ema=dict(verdict=ev4, contrast="S8 ema_w600: lr_late / lr_lin10", **eg4),
        ),
        ema_combined_outcome=ecomb,
    )


def print_trial_report(manifest_a, runs_a, manifest_b, runs_b):
    if manifest_a and runs_a:
        ma = pd.read_csv(manifest_a)
        ra = pd.concat([pd.read_csv(Path(runs_a) / f"{r.game}.csv") for r in ma.itertuples()], ignore_index=True)
        _, par_a = evaluate_saved_policies_a(ma, runs_a, raw_df=ra)
        sub_600 = ra[ra["t"] <= 600]
        p_raw = sub_600.pivot(index=["game", "train_seed", "t"], columns="arm", values="level")
        diff_raw = float(np.max(np.abs(p_raw["lr_late"] - p_raw["lr_const"])))
        sub_ema = ra[(ra["t"] >= 400) & (ra["t"] <= 600)].copy()
        sub_ema["ema_num"] = pd.to_numeric(sub_ema["ema_level"], errors="coerce")
        p_ema = sub_ema.pivot(index=["game", "train_seed", "t"], columns="arm", values="ema_num")
        diff_ema = float(np.max(np.abs(p_ema["lr_late"] - p_ema["lr_const"])))
        assert diff_raw == 0.0 and diff_ema == 0.0
        cpu_a = float(ra["cpu_s_game"].iloc[0])
        print(f"[TRIAL A] {ma['game'].iloc[0]} | cpu_s={cpu_a:.2f} | parity={par_a} | le600(raw={diff_raw}, ema={diff_ema})")
    if manifest_b and runs_b:
        mb = pd.read_csv(manifest_b)
        rb = pd.concat([pd.read_csv(Path(runs_b) / f"{r.game}.csv") for r in mb.itertuples()], ignore_index=True)
        _, par_b = evaluate_saved_policies_b(mb, runs_b, raw_df=rb)
        sub_300 = rb[rb["t"] <= 300]
        p_raw = sub_300.pivot(index=["game", "train_seed", "t"], columns="arm", values="level")
        diff_raw = float(np.max(np.abs(p_raw["lr_late"] - p_raw["lr_const"])))
        sub_ema = rb[(rb["t"] >= 200) & (rb["t"] <= 300)].copy()
        sub_ema["ema_num"] = pd.to_numeric(sub_ema["ema_level"], errors="coerce")
        p_ema = sub_ema.pivot(index=["game", "train_seed", "t"], columns="arm", values="ema_num")
        diff_ema = float(np.max(np.abs(p_ema["lr_late"] - p_ema["lr_const"])))
        assert diff_raw == 0.0 and diff_ema == 0.0
        cpu_b = float(rb["cpu_s_game"].iloc[0])
        print(f"[TRIAL B] {mb['game'].iloc[0]} | cpu_s={cpu_b:.2f} | parity={par_b} | le300(raw={diff_raw}, ema={diff_ema})")


def print_full_report(summary: dict):
    sa, sb = summary["part_a"], summary["part_b"]
    print("=== PART A: Cyclic A=5 (n = 8, share = 0.05, passes = 1,200, avg = 0.99 from 400) ===")
    print(f"  Parity: {sa['parity']}")
    for m in ("w600", "w1200", "ema_w1200", "t1200", "ema_t1200", "mix", "ema_mix"):
        lv = sa["arm_levels"][m]
        print(f"  {m:10s}: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
    print("  Key contrasts (df=7):")
    for k in (
        "GG1_lr_lin10_over_lr_const_w1200",
        "GG3_lr_late_over_lr_lin10_w1200",
        "lr_late_over_lr_const_w1200",
        "lr_lin50_over_lr_lin10_w1200",
        "lr_lin50_over_lr_const_w1200",
        "lr_lin10_over_lr_const_ema_w1200",
        "lr_late_over_lr_lin10_ema_w1200",
        "lr_lin50_over_lr_lin10_ema_w1200",
        "lr_const_ema_over_raw_w1200",
        "lr_lin10_ema_over_raw_w1200",
        "lr_late_ema_over_raw_w1200",
        "lr_lin50_ema_over_raw_w1200",
    ):
        r = sa["contrasts"][k]
        print(f"    {k:36s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] (wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})")

    print("\n=== PART B: Skewed S=8 (n = 8, share = 0.01, passes = 600, avg = 0.99 from 200) ===")
    print(f"  Parity: {sb['parity']}")
    for m in ("w300", "w600", "ema_w600", "t600", "ema_t600", "ce_t3", "ece_t3", "ce_common01"):
        lv = sb["arm_levels"][m]
        print(f"  {m:11s}: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
    print("  Key contrasts (df=7):")
    for k in (
        "GG2_lr_lin10_over_lr_const_w600",
        "GG4_lr_late_over_lr_lin10_w600",
        "lr_late_over_lr_const_w600",
        "lr_lin50_over_lr_lin10_w600",
        "lr_lin50_over_lr_const_w600",
        "lr_lin10_over_lr_const_ema_w600",
        "lr_late_over_lr_lin10_ema_w600",
        "lr_lin50_over_lr_lin10_ema_w600",
        "lr_const_ema_over_raw_w600",
        "lr_lin10_ema_over_raw_w600",
        "lr_late_ema_over_raw_w600",
        "lr_lin50_ema_over_raw_w600",
        "lr_lin10_over_lr_const_ce_t3",
        "lr_late_over_lr_lin10_ce_t3",
    ):
        r = sb["contrasts"][k]
        print(f"    {k:36s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] (wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})")

    print("\n=== PRE-REGISTERED PRIMARY VERDICTS (RAW WEIGHTS, df = 7) ===")
    for k in ("GG1", "GG2", "GG3", "GG4"):
        v = summary["verdicts"][k]
        print(f"  {k}: {v['verdict']:32s} | {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g}) | {v['contrast']}")
    print(f"  COMBINED (R1-R6): {summary['combined_outcome']['summary']}")

    print("\n=== SECONDARY: IDENTICAL 4 LINES ON EMA WEIGHTS (avg = 0.99) ===")
    for k in ("GG1_ema", "GG2_ema", "GG3_ema", "GG4_ema"):
        v = summary["ema_verdicts"][k]
        print(f"  {k:8s}: {v['verdict']:32s} | {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})")
    print(f"  EMA COMBINED (R1-R6): {summary['ema_combined_outcome']['summary']}")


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

    man_a, pg_a, con_a, rat_a, sum_a, gg1_res, gg3_res = load_and_summarize_a(args.manifest_a, args.runs_a)
    man_b, pg_b, con_b, rat_b, pol_b, sum_b, gg2_res, gg4_res = load_and_summarize_b(args.manifest_b, args.runs_b)
    summary = combine_summaries(sum_a, sum_b, gg1_res, gg2_res, gg3_res, gg4_res)
    print_full_report(summary)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        man_a.drop(columns=[c for c in ("json_path",) if c in man_a.columns]).to_csv(out / "th36-a-games.csv", index=False)
        pg_a.to_csv(out / "th36-a-per-game.csv", index=False)
        con_a.to_csv(out / "th36-a-contrasts.csv", index=False)
        rat_a.to_csv(out / "th36-a-ratios.csv", index=False)

        man_b.drop(columns=[c for c in ("json_path",) if c in man_b.columns]).to_csv(out / "th36-b-games.csv", index=False)
        pg_b.to_csv(out / "th36-b-per-game.csv", index=False)
        con_b.to_csv(out / "th36-b-contrasts.csv", index=False)
        rat_b.to_csv(out / "th36-b-ratios.csv", index=False)
        pol_b.to_csv(out / "th36-b-policy-diag.csv", index=False)

        (out / "th36-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nExported locked T36 compact results to {out}/th36-{{a,b}}-*.csv and {out}/th36-summary.json")


if __name__ == "__main__":
    main()
