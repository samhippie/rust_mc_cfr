"""Topic T37: Pre-registered two-domain reader and statistical analyzer for mass-covering
forward KL (turned = 0.05) and random-move opponent exploration (odd = 0.10) at share = 0.01
across Part A (cyclic A=5, passes=1,200) and Part B (skewed S=8 ladders, passes=600).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Enforces exact float64 parity guards across BOTH domains:
  - Part A: <= 1e-12 exact parity (th_games vs t29_learn) on ALL saved raw & EMA checkpoints
    t in {600, 900, 1000, 1100, 1200} and exact uniform Kuhn mixtures over {900, 1000, 1100, 1200},
    <= 1e-6 CSV parity across ALL saved checkpoints.
  - Part B: <= 1e-12 exact cond_expl(0..3) decomposition error for raw and EMA, <= 1e-12 exact
    parity (th_games vs t29_learn) at t = 600 for raw and EMA, <= 1e-6 CSV parity.

Pre-registered primary hypotheses (s01_hybrid, exact df = 7 paired 95% t-CI, t_{0.975,7} = 2.3646):
  - HH1: Domain A w1200, s01_hybrid / s01_ctrl (< 0.85 BEATS S01 CTRL; > 1.15 WORSE THAN S01 CTRL)
  - HH2: Domain A w1200, s01_hybrid / s05_ctrl (< 0.85 BEATS S05 CTRL; > 1.15 WORSE THAN S05 CTRL)
  - HH3: Domain B ce_t3, s01_hybrid / s05_ctrl (< 0.50 SLASHES RARE BIAS; > 1.50 INFLATES RARE BIAS)
  - HH4: Domain B w600,  s01_hybrid / s05_ctrl (< 0.85 BEATS S05 ON S8; > 1.15 WORSE THAN S05 ON S8)
  - Exhaustive mutually exclusive 6-row partition (R1-R6) of all 3^4 = 81 tuples of (HH1, HH2, HH3, HH4)
    with exact tuple counts (6, 6, 50, 3, 15, 1).

Exports compact results:
  - results/th37-a-{games,per-game,contrasts,ratios}.csv
  - results/th37-b-{games,per-game,contrasts,ratios,policy-diag}.csv
  - results/th37-summary.json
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
import th37_games as G37  # noqa: E402

ARMS = ("s05_ctrl", "s01_ctrl", "s01_hybrid", "s01_odd")

FLOOR = 1e-17
FLOOR_SENS = 1e-12

PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_B_SAVE_CKPTS = (600,)

W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

ALL_ARM_PAIRS = (
    ("s01_hybrid", "s01_ctrl"),
    ("s01_hybrid", "s05_ctrl"),
    ("s01_odd", "s01_ctrl"),
    ("s01_odd", "s05_ctrl"),
    ("s01_hybrid", "s01_odd"),
    ("s01_ctrl", "s05_ctrl"),
)

HH1_VALUES = ("BEATS S01 CTRL", "WORSE THAN S01 CTRL", "UNDECIDED")
HH2_VALUES = ("BEATS S05 CTRL", "WORSE THAN S05 CTRL", "UNDECIDED")
HH3_VALUES = ("SLASHES RARE BIAS", "INFLATES RARE BIAS", "UNDECIDED")
HH4_VALUES = ("BEATS S05 ON S8", "WORSE THAN S05 ON S8", "UNDECIDED")

WIN_SET = frozenset({"BEATS S01 CTRL", "BEATS S05 CTRL", "SLASHES RARE BIAS", "BEATS S05 ON S8"})
LOSS_SET = frozenset({"WORSE THAN S01 CTRL", "WORSE THAN S05 CTRL", "INFLATES RARE BIAS", "WORSE THAN S05 ON S8"})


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


def verdict_hh1(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "BEATS S01 CTRL"
    if res["ci_lo"] > 1.15:
        return "WORSE THAN S01 CTRL"
    return "UNDECIDED"


def verdict_hh2(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "BEATS S05 CTRL"
    if res["ci_lo"] > 1.15:
        return "WORSE THAN S05 CTRL"
    return "UNDECIDED"


def verdict_hh3(res: dict) -> str:
    if res["ci_hi"] < 0.50:
        return "SLASHES RARE BIAS"
    if res["ci_lo"] > 1.50:
        return "INFLATES RARE BIAS"
    return "UNDECIDED"


def verdict_hh4(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "BEATS S05 ON S8"
    if res["ci_lo"] > 1.15:
        return "WORSE THAN S05 ON S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (HH1, HH2, HH3, HH4) with exact counts (6, 6, 50, 3, 15, 1)."""
    if v1 not in HH1_VALUES:
        raise ValueError(f"Invalid HH1: {v1!r}")
    if v2 not in HH2_VALUES:
        raise ValueError(f"Invalid HH2: {v2!r}")
    if v3 not in HH3_VALUES:
        raise ValueError(f"Invalid HH3: {v3!r}")
    if v4 not in HH4_VALUES:
        raise ValueError(f"Invalid HH4: {v4!r}")

    vs = (v1, v2, v3, v4)
    n_win = sum(1 for v in vs if v in WIN_SET)
    n_loss = sum(1 for v in vs if v in LOSS_SET)
    s8_win = (v3 == "SLASHES RARE BIAS") or (v4 == "BEATS S05 ON S8")
    a5_win = (v1 == "BEATS S01 CTRL") or (v2 == "BEATS S05 CTRL")

    if v1 == "BEATS S01 CTRL" and s8_win and n_loss == 0:
        row, label = (
            "R1",
            "BREAKS TWO-DOMAIN TRADE-OFF (STRONG): hybrid forward+reverse KL (turned=0.05) beats s01_ctrl on A=5, does not lose to s05_ctrl, and slashes S=8 rare bias/error with zero regressions (prime Batch 22 rblearn candidate!)",
        )
    elif s8_win and n_loss == 0:
        row, label = (
            "R2",
            "BREAKS TWO-DOMAIN TRADE-OFF (MODERATE): slashes S=8 rare bias without losing to s05_ctrl or s01_ctrl on A=5 (HH1=UNDECIDED; inspect HH2 CI & dropped_1e3)",
        )
    elif n_win >= 1 and n_loss >= 1:
        row, label = (
            "R3",
            "PARTIAL / TRADE-OFF PERSISTS: achieves at least one primary win while incurring at least one primary regression elsewhere",
        )
    elif a5_win and v3 == "UNDECIDED" and v4 == "UNDECIDED" and n_loss == 0:
        row, label = (
            "R4",
            "CYCLIC WIN ONLY: improves cyclic A=5 with zero regressions, without clearing S=8 rare-bias/overall bars",
        )
    elif n_loss >= 1 and n_win == 0:
        row, label = (
            "R5",
            "PURE REGRESSION: hurts on at least one domain with strictly zero primary wins elsewhere",
        )
    elif all(v == "UNDECIDED" for v in vs):
        row, label = (
            "R6",
            "FULLY UNDECIDED across both domains",
        )
    else:
        raise AssertionError(f"Unreachable partition state: {vs}")

    return dict(
        tuple=list(vs),
        n_win=n_win,
        n_loss=n_loss,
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
# PART A: Cyclic A=5 (stages=2, actions=5, types=2, passes=1,200)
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

        g_th = G37.a_build_th_game(game_seed)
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
                    sig = G37.a_map_t29_to_th_sigma(g_th, sdata["ckpts"][cs])
                    nc = float(g_th.nash_conv(g_th.plans(sig)) / rng)
                    err = abs(nc - float(sdata["t29_ckpt_nc"][cs]))
                    max_ckpt_err = max(max_ckpt_err, err)
                    assert err <= 1e-12, f"A raw t={ck} parity err {err:.3e} on {game_name}/{arm}/{train_seed}"
                    th_nc[ck] = nc
                    sigs_by_ck[ck] = sig

                    esig = G37.a_map_t29_to_th_sigma(g_th, sdata["ema_ckpts"][cs])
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

                x_mix, sigma_mix = G37.a_kuhn_weighted_mix_plans(
                    g_th, [sigs_by_ck[c] for c in PART_A_MIX_CKPTS], G37.A_UNIFORM_MIX_WEIGHTS
                )
                nc_mix = float(g_th.nash_conv(x_mix) / rng)
                err_m = abs(nc_mix - float(sdata["t29_mix_nc"]))
                max_mix_err = max(max_mix_err, err_m)
                assert err_m <= 1e-12

                ex_mix, esigma_mix = G37.a_kuhn_weighted_mix_plans(
                    g_th, [esigs_by_ck[c] for c in PART_A_MIX_CKPTS], G37.A_UNIFORM_MIX_WEIGHTS
                )
                enc_mix = float(g_th.nash_conv(ex_mix) / rng)
                err_em = abs(enc_mix - float(sdata["t29_ema_mix_nc"]))
                max_ema_mix_err = max(max_ema_mix_err, err_em)
                assert err_em <= 1e-12

                dm_1200 = G37.a_dropped_metrics(g_th, sol, sigs_by_ck[1200], sigma_thresh=0.02)
                dm_ema_1200 = G37.a_dropped_metrics(g_th, sol, esigs_by_ck[1200], sigma_thresh=0.02)
                dm_mix = G37.a_dropped_metrics(g_th, sol, sigma_mix, sigma_thresh=0.02)
                dm_ema_mix = G37.a_dropped_metrics(g_th, sol, esigma_mix, sigma_thresh=0.02)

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
                        dropped_1e2_ema_t1200=dm_ema_1200["dropped_1e2"],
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
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_ema_w1200 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200", "log_ema_level")
    ps_ema_w1200_s12 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200_s12", "log_ema_level_s12")
    ps_arith = (
        raw[raw["t"].isin(set(W1200_CKPTS))]
        .groupby(keys, as_index=False)
        .agg(arith_w1200=("level", "mean"), arith_ema_w1200=("ema_num", "mean"))
    )
    ps_cpu = raw[raw["t"] == 1200].groupby(keys, as_index=False).agg(
        cpu_s_batched=("cpu_s_batched", "first"),
        cpu_s_odd=("cpu_s_odd", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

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

    agg_cols = [
        "log_w600", "log_w1200", "log_w1200_s12",
        "log_ema_w600", "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_mix",
        "log_ema_t600", "log_ema_t1200", "log_ema_mix",
        "arith_w1200", "arith_ema_w1200",
        "dropped_1e3_t1200", "dropped_1e2_t1200",
        "dropped_1e3_ema_t1200", "dropped_1e2_ema_t1200",
        "dropped_1e3_mix", "dropped_1e3_ema_mix",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_batched", "cpu_s_odd", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]
    per_game["min_prob_t1200"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob_t1200"].min()["min_prob_t1200"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w600", "log_w1200", "log_w1200_s12",
        "log_ema_w600", "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_mix",
        "log_ema_t600", "log_ema_t1200", "log_ema_mix",
    )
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

    hh1_res = add_c("HH1_s01_hybrid_over_s01_ctrl_w1200", "primary", "w1200", "s01_hybrid", "s01_ctrl", piv["log_w1200"]["s01_hybrid"].values, piv["log_w1200"]["s01_ctrl"].values)
    hh2_res = add_c("HH2_s01_hybrid_over_s05_ctrl_w1200", "primary", "w1200", "s01_hybrid", "s05_ctrl", piv["log_w1200"]["s01_hybrid"].values, piv["log_w1200"]["s05_ctrl"].values)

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
            dropped_1e2_ema_t1200_mean=float(sg["dropped_1e2_ema_t1200"].mean()),
            dropped_1e3_mix_mean=float(sg["dropped_1e3_mix"].mean()),
            dropped_1e3_ema_mix_mean=float(sg["dropped_1e3_ema_mix"].mean()),
            min_prob_t1200_min=float(sg["min_prob_t1200"].min()),
        )

    per_game_ratios = []
    for g in game_order:
        per_game_ratios.append(
            dict(
                game=g,
                s01_hybrid_over_s01_ctrl_w1200=float(math.exp(piv["log_w1200"].loc[g, "s01_hybrid"] - piv["log_w1200"].loc[g, "s01_ctrl"])),
                s01_hybrid_over_s05_ctrl_w1200=float(math.exp(piv["log_w1200"].loc[g, "s01_hybrid"] - piv["log_w1200"].loc[g, "s05_ctrl"])),
                s01_odd_over_s01_ctrl_w1200=float(math.exp(piv["log_w1200"].loc[g, "s01_odd"] - piv["log_w1200"].loc[g, "s01_ctrl"])),
                s01_odd_over_s05_ctrl_w1200=float(math.exp(piv["log_w1200"].loc[g, "s01_odd"] - piv["log_w1200"].loc[g, "s05_ctrl"])),
                s01_ctrl_over_s05_ctrl_w1200=float(math.exp(piv["log_w1200"].loc[g, "s01_ctrl"] - piv["log_w1200"].loc[g, "s05_ctrl"])),
            )
        )

    summary = dict(
        domain="a",
        n_games=len(manifest),
        passes=1200,
        avg=0.99,
        avg_from=400,
        cpu_s_batched=float(per_game.groupby("game")["cpu_s_batched"].first().sum()),
        cpu_s_odd=float(per_game.groupby("game")["cpu_s_odd"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        diagnostics=diagnostics,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary, hh1_res, hh2_res


# ==============================================================================
# PART B: Skewed Rare-Type S=8 Ladders (passes=600)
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

        g_th = G37.b_build_th_game(G37.B_STAGES, game_seed, p_type=G37.B_P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12

        for arm in ARMS:
            for seed_str, sdata in payload["arms"][arm]["seeds"].items():
                train_seed = int(seed_str)
                for ck in PART_B_SAVE_CKPTS:
                    cs = str(ck)
                    sig = G37.b_map_t29_to_th_sigma(g_th, sdata["ckpts"][cs], stages=G37.B_STAGES)
                    ce = G37.b_cond_expl_by_type(g_th, sig, p_type=G37.B_P_TYPE)
                    err_t29 = abs(ce["nash_conv"] - float(sdata["t29_ckpt_nc"][cs]))
                    max_t29_err = max(max_t29_err, err_t29)
                    max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                    assert err_t29 <= 1e-12 and ce["decomp_err"] <= 1e-12

                    esig = G37.b_map_t29_to_th_sigma(g_th, sdata["ema_ckpts"][cs], stages=G37.B_STAGES)
                    ece = G37.b_cond_expl_by_type(g_th, esig, p_type=G37.B_P_TYPE)
                    err_et29 = abs(ece["nash_conv"] - float(sdata["t29_ema_ckpt_nc"][cs]))
                    max_ema_t29_err = max(max_ema_t29_err, err_et29)
                    max_decomp_err = max(max_decomp_err, ece["decomp_err"])
                    assert err_et29 <= 1e-12 and ece["decomp_err"] <= 1e-12

                    if (game_name, arm, train_seed, ck) in csv_lookup:
                        cl, ecl = csv_lookup[(game_name, arm, train_seed, ck)]
                        max_csv_err = max(max_csv_err, abs(ce["nash_conv"] - cl), abs(ece["nash_conv"] - ecl))
                        assert abs(ce["nash_conv"] - cl) <= 1e-6 and abs(ece["nash_conv"] - ecl) <= 1e-6

                    dm = G37.b_dropped_metrics(g_th, sol, sig)
                    edm = G37.b_dropped_metrics(g_th, sol, esig)
                    c01 = (0.55 * ce["cond_expl"][0] + 0.25 * ce["cond_expl"][1]) / 0.80
                    c23 = (0.14 * ce["cond_expl"][2] + 0.06 * ce["cond_expl"][3]) / 0.20
                    ec01 = (0.55 * ece["cond_expl"][0] + 0.25 * ece["cond_expl"][1]) / 0.80
                    ec23 = (0.14 * ece["cond_expl"][2] + 0.06 * ece["cond_expl"][3]) / 0.20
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
                            ce_thin23=c23,
                            ece_t0=ece["cond_expl"][0],
                            ece_t1=ece["cond_expl"][1],
                            ece_t2=ece["cond_expl"][2],
                            ece_t3=ece["cond_expl"][3],
                            ece_common01=ec01,
                            ece_thin23=ec23,
                            log_t600=math.log(max(ce["nash_conv"], FLOOR)),
                            log_ema_t600=math.log(max(ece["nash_conv"], FLOOR)),
                            log_ce_t3=math.log(max(ce["cond_expl"][3], FLOOR)),
                            log_ece_t3=math.log(max(ece["cond_expl"][3], FLOOR)),
                            log_ce_t3_s12=math.log(max(ce["cond_expl"][3], FLOOR_SENS)),
                            log_ece_t3_s12=math.log(max(ece["cond_expl"][3], FLOOR_SENS)),
                            log_ce_common01=math.log(max(c01, FLOOR)),
                            log_ece_common01=math.log(max(ec01, FLOOR)),
                            log_ce_thin23=math.log(max(c23, FLOOR)),
                            log_ece_thin23=math.log(max(ec23, FLOOR)),
                            dropped_1e3=dm["dropped_1e3"],
                            dropped_1e2=dm["dropped_1e2"],
                            dropped_1e3_ema=edm["dropped_1e3"],
                            dropped_1e2_ema=edm["dropped_1e2"],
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
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600", "log_level")
    ps_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600_s12", "log_level_s12")
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_ema_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600_s12", "log_ema_level_s12")
    ps_arith = (
        raw[raw["t"].isin(set(W600_CKPTS))]
        .groupby(keys, as_index=False)
        .agg(arith_w600=("level", "mean"), arith_ema_w600=("ema_num", "mean"))
    )
    ps_cpu = raw[raw["t"] == 600].groupby(keys, as_index=False).agg(
        cpu_s_batched=("cpu_s_batched", "first"),
        cpu_s_odd=("cpu_s_odd", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    pol_df, parity = evaluate_saved_policies_b(manifest, runs_dir, raw_df=raw)

    per_seed = (
        ps_w600.merge(ps_w600_s12, on=keys)
        .merge(ps_ema_w600, on=keys)
        .merge(ps_ema_w600_s12, on=keys)
        .merge(ps_arith, on=keys)
        .merge(ps_cpu, on=keys)
        .merge(pol_df, on=keys)
    )

    agg_cols = [
        "log_w600", "log_w600_s12",
        "log_ema_w600", "log_ema_w600_s12",
        "log_t600", "log_ema_t600",
        "log_ce_t3", "log_ece_t3", "log_ce_t3_s12", "log_ece_t3_s12",
        "log_ce_common01", "log_ece_common01",
        "log_ce_thin23", "log_ece_thin23",
        "arith_w600", "arith_ema_w600",
        "dropped_1e3", "dropped_1e2", "dropped_1e3_ema", "dropped_1e2_ema",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_batched", "cpu_s_odd", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]
    per_game["min_prob"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob"].min()["min_prob"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w600", "log_w600_s12",
        "log_ema_w600", "log_ema_w600_s12",
        "log_t600", "log_ema_t600",
        "log_ce_t3", "log_ece_t3", "log_ce_t3_s12", "log_ece_t3_s12",
        "log_ce_common01", "log_ece_common01",
        "log_ce_thin23", "log_ece_thin23",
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

    hh3_res = add_c("HH3_s01_hybrid_over_s05_ctrl_ce_t3", "primary", "ce_t3", "s01_hybrid", "s05_ctrl", piv["log_ce_t3"]["s01_hybrid"].values, piv["log_ce_t3"]["s05_ctrl"].values)
    hh4_res = add_c("HH4_s01_hybrid_over_s05_ctrl_w600", "primary", "w600", "s01_hybrid", "s05_ctrl", piv["log_w600"]["s01_hybrid"].values, piv["log_w600"]["s05_ctrl"].values)

    for m, label in (
        ("log_w600", "w600"),
        ("log_w600_s12", "w600_f12"),
        ("log_ema_w600", "ema_w600"),
        ("log_ema_w600_s12", "ema_w600_f12"),
        ("log_t600", "t600"),
        ("log_ema_t600", "ema_t600"),
        ("log_ce_t3", "ce_t3"),
        ("log_ece_t3", "ema_ce_t3"),
        ("log_ce_t3_s12", "ce_t3_f12"),
        ("log_ece_t3_s12", "ema_ce_t3_f12"),
        ("log_ce_common01", "ce_common01"),
        ("log_ece_common01", "ema_ce_common01"),
        ("log_ce_thin23", "ce_thin23"),
        ("log_ece_thin23", "ema_ce_thin23"),
    ):
        for na, da in ALL_ARM_PAIRS:
            add_c(f"{na}_over_{da}_{label}", "secondary", label, na, da, piv[m][na].values, piv[m][da].values)

    for arm in ARMS:
        add_c(f"{arm}_ema_over_raw_w600", "ema_vs_raw", "w600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w600"][arm].values, piv["log_w600"][arm].values)
        add_c(f"{arm}_ema_over_raw_t600", "ema_vs_raw", "t600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t600"][arm].values, piv["log_t600"][arm].values)
        add_c(f"{arm}_ema_over_raw_ce_t3", "ema_vs_raw", "ce_t3", f"{arm}(ema)", f"{arm}(raw)", piv["log_ece_t3"][arm].values, piv["log_ce_t3"][arm].values)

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
        for m in ("log_w600", "log_ema_w600", "log_t600", "log_ema_t600", "log_ce_t3", "log_ece_t3", "log_ce_common01", "log_ece_common01", "log_ce_thin23", "log_ece_thin23")
    }

    policy_diag = {}
    for arm in ARMS:
        sg = per_game[per_game["arm"] == arm]
        policy_diag[arm] = dict(
            dropped_1e3_mean=float(sg["dropped_1e3"].mean()),
            dropped_1e2_mean=float(sg["dropped_1e2"].mean()),
            dropped_1e3_ema_mean=float(sg["dropped_1e3_ema"].mean()),
            dropped_1e2_ema_mean=float(sg["dropped_1e2_ema"].mean()),
            min_prob_min=float(sg["min_prob"].min()),
        )

    per_game_ratios = []
    for g in game_order:
        per_game_ratios.append(
            dict(
                game=g,
                s01_hybrid_over_s05_ctrl_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "s01_hybrid"] - piv["log_ce_t3"].loc[g, "s05_ctrl"])),
                s01_hybrid_over_s05_ctrl_w600=float(math.exp(piv["log_w600"].loc[g, "s01_hybrid"] - piv["log_w600"].loc[g, "s05_ctrl"])),
                s01_odd_over_s05_ctrl_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "s01_odd"] - piv["log_ce_t3"].loc[g, "s05_ctrl"])),
                s01_odd_over_s05_ctrl_w600=float(math.exp(piv["log_w600"].loc[g, "s01_odd"] - piv["log_w600"].loc[g, "s05_ctrl"])),
                s01_ctrl_over_s05_ctrl_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "s01_ctrl"] - piv["log_ce_t3"].loc[g, "s05_ctrl"])),
                s01_ctrl_over_s05_ctrl_w600=float(math.exp(piv["log_w600"].loc[g, "s01_ctrl"] - piv["log_w600"].loc[g, "s05_ctrl"])),
            )
        )

    summary = dict(
        domain="b",
        n_games=len(manifest),
        passes=600,
        avg=0.99,
        avg_from=200,
        cpu_s_batched=float(per_game.groupby("game")["cpu_s_batched"].first().sum()),
        cpu_s_odd=float(per_game.groupby("game")["cpu_s_odd"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        policy_diag=policy_diag,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), pol_df, summary, hh3_res, hh4_res


def _fmt_c(label: str, c: dict, verdict: str | None = None) -> str:
    v_str = f"  =>  {verdict}" if verdict else ""
    return (
        f"  {label:38s} ratio={c['ratio']:.4f}  "
        f"95%CI=[{c['ci_lo']:.4f}, {c['ci_hi']:.4f}]  "
        f"wins={c['wins']}/{c['n']}  p={c['p_two_sided']:.4g}{v_str}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-a", required=True)
    ap.add_argument("--runs-a", required=True)
    ap.add_argument("--manifest-b", required=True)
    ap.add_argument("--runs-b", required=True)
    ap.add_argument("--export-prefix", default=None, help="e.g. code/rust_mc_cfr-lab/results/th37")
    args = ap.parse_args()

    ma, pga, ca, ra, suma, hh1, hh2 = load_and_summarize_a(args.manifest_a, args.runs_a)
    mb, pgb, cb, rb, pdb_df, sumb, hh3, hh4 = load_and_summarize_b(args.manifest_b, args.runs_b)

    v1 = verdict_hh1(hh1)
    v2 = verdict_hh2(hh2)
    v3 = verdict_hh3(hh3)
    v4 = verdict_hh4(hh4)
    combined = map_combined_outcome(v1, v2, v3, v4)

    # Secondary structured verdicts for s01_odd & EMA
    odd_verdicts = dict(
        HH1=verdict_hh1(suma["contrasts"]["s01_odd_over_s01_ctrl_w1200"]),
        HH2=verdict_hh2(suma["contrasts"]["s01_odd_over_s05_ctrl_w1200"]),
        HH3=verdict_hh3(sumb["contrasts"]["s01_odd_over_s05_ctrl_ce_t3"]),
        HH4=verdict_hh4(sumb["contrasts"]["s01_odd_over_s05_ctrl_w600"]),
    )
    ema_hyb_verdicts = dict(
        HH1=verdict_hh1(suma["contrasts"]["s01_hybrid_over_s01_ctrl_ema_w1200"]),
        HH2=verdict_hh2(suma["contrasts"]["s01_hybrid_over_s05_ctrl_ema_w1200"]),
        HH3=verdict_hh3(sumb["contrasts"]["s01_hybrid_over_s05_ctrl_ema_ce_t3"]),
        HH4=verdict_hh4(sumb["contrasts"]["s01_hybrid_over_s05_ctrl_ema_w600"]),
    )
    ema_odd_verdicts = dict(
        HH1=verdict_hh1(suma["contrasts"]["s01_odd_over_s01_ctrl_ema_w1200"]),
        HH2=verdict_hh2(suma["contrasts"]["s01_odd_over_s05_ctrl_ema_w1200"]),
        HH3=verdict_hh3(sumb["contrasts"]["s01_odd_over_s05_ctrl_ema_ce_t3"]),
        HH4=verdict_hh4(sumb["contrasts"]["s01_odd_over_s05_ctrl_ema_w600"]),
    )

    print("=== T37 Primary Hypotheses (s01_hybrid, raw, df=7 paired 95% t-CI) ===")
    print(_fmt_c("HH1 (A w1200 hyb/s01_ctrl)", hh1, v1))
    print(_fmt_c("HH2 (A w1200 hyb/s05_ctrl)", hh2, v2))
    print(_fmt_c("HH3 (B ce_t3 hyb/s05_ctrl)", hh3, v3))
    print(_fmt_c("HH4 (B w600  hyb/s05_ctrl)", hh4, v4))
    print(f"COMBINED: {combined['summary']}")

    print("\n=== T37 Secondary Structured Contrasts (s01_odd, raw) ===")
    print(_fmt_c("odd/s01_ctrl (A w1200)", suma["contrasts"]["s01_odd_over_s01_ctrl_w1200"], odd_verdicts["HH1"]))
    print(_fmt_c("odd/s05_ctrl (A w1200)", suma["contrasts"]["s01_odd_over_s05_ctrl_w1200"], odd_verdicts["HH2"]))
    print(_fmt_c("odd/s05_ctrl (B ce_t3)", sumb["contrasts"]["s01_odd_over_s05_ctrl_ce_t3"], odd_verdicts["HH3"]))
    print(_fmt_c("odd/s05_ctrl (B w600)", sumb["contrasts"]["s01_odd_over_s05_ctrl_w600"], odd_verdicts["HH4"]))

    print("\n=== T37 Secondary Structured Contrasts (EMA avg=0.99) ===")
    print(_fmt_c("hyb/s01_ctrl (A ema_w1200)", suma["contrasts"]["s01_hybrid_over_s01_ctrl_ema_w1200"], ema_hyb_verdicts["HH1"]))
    print(_fmt_c("hyb/s05_ctrl (A ema_w1200)", suma["contrasts"]["s01_hybrid_over_s05_ctrl_ema_w1200"], ema_hyb_verdicts["HH2"]))
    print(_fmt_c("hyb/s05_ctrl (B ema_ce_t3)", sumb["contrasts"]["s01_hybrid_over_s05_ctrl_ema_ce_t3"], ema_hyb_verdicts["HH3"]))
    print(_fmt_c("hyb/s05_ctrl (B ema_w600)", sumb["contrasts"]["s01_hybrid_over_s05_ctrl_ema_w600"], ema_hyb_verdicts["HH4"]))

    print("\n=== T37 Diagnostics (dropped_1e3) ===")
    for arm in ARMS:
        da = suma["diagnostics"][arm]
        db = sumb["policy_diag"][arm]
        print(
            f"  {arm:10s} | A d1e3(t1200)={da['dropped_1e3_t1200_mean']:.4f} "
            f"(ema={da['dropped_1e3_ema_t1200_mean']:.4f}, mix={da['dropped_1e3_mix_mean']:.4f}) | "
            f"B d1e3={db['dropped_1e3_mean']:.4f} (ema={db['dropped_1e3_ema_mean']:.4f})"
        )

    print(
        f"\nCPU totals: A={suma['cpu_s_total']:.2f}s (batched={suma['cpu_s_batched']:.2f}s, odd={suma['cpu_s_odd']:.2f}s) | "
        f"B={sumb['cpu_s_total']:.2f}s (batched={sumb['cpu_s_batched']:.2f}s, odd={sumb['cpu_s_odd']:.2f}s) | "
        f"total={suma['cpu_s_total'] + sumb['cpu_s_total']:.2f}s"
    )
    print(f"Parity A: {suma['parity']}")
    print(f"Parity B: {sumb['parity']}")

    if args.export_prefix:
        pref = Path(args.export_prefix)
        pref.parent.mkdir(parents=True, exist_ok=True)
        ma.to_csv(f"{pref}-a-games.csv", index=False)
        pga.to_csv(f"{pref}-a-per-game.csv", index=False)
        ca.to_csv(f"{pref}-a-contrasts.csv", index=False)
        ra.to_csv(f"{pref}-a-ratios.csv", index=False)
        mb.to_csv(f"{pref}-b-games.csv", index=False)
        pgb.to_csv(f"{pref}-b-per-game.csv", index=False)
        cb.to_csv(f"{pref}-b-contrasts.csv", index=False)
        rb.to_csv(f"{pref}-b-ratios.csv", index=False)
        pdb_df.to_csv(f"{pref}-b-policy-diag.csv", index=False)
        full_summary = dict(
            topic="T37",
            primary_verdicts=dict(HH1=v1, HH2=v2, HH3=v3, HH4=v4),
            combined=combined,
            odd_verdicts=odd_verdicts,
            ema_hybrid_verdicts=ema_hyb_verdicts,
            ema_odd_verdicts=ema_odd_verdicts,
            domain_a=suma,
            domain_b=sumb,
            total_cpu_s=float(suma["cpu_s_total"] + sumb["cpu_s_total"]),
        )
        Path(f"{pref}-summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
        print(f"Exported results to {pref}-*.{{csv,json}}")


if __name__ == "__main__":
    main()
