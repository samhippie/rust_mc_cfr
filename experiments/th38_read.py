"""Topic T38: Pre-registered two-domain reader and statistical analyzer for PPO epochs per batch
(rounds in {1, 2, 4}) and per-pass KL brake (brake = 0.05) across Part A (cyclic A=5, share=0.05,
passes=1,200) and Part B (skewed S=8 ladders, share=0.01, passes=600).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Enforces exact float64 parity guards across BOTH domains:
  - Part A: <= 1e-12 exact parity (th_games vs t29_learn) on ALL saved raw & EMA checkpoints
    t in {600, 900, 1000, 1100, 1200} and exact uniform Kuhn mixtures over {900, 1000, 1100, 1200},
    <= 1e-6 CSV parity across ALL saved checkpoints.
  - Part B: <= 1e-12 exact cond_expl(0..3) decomposition error for raw and EMA, <= 1e-12 exact
    parity (th_games vs t29_learn) at t in {300, 600} (M4) for raw and EMA, <= 1e-6 CSV parity.

Pre-registered primary hypotheses (raw weights, exact df = 7 paired 95% t-CI, t_{0.975,7} = 2.3646):
  - II1: Domain A w1200, ep4 / ep2 (< 0.85 MORE EPOCHS HELP A5; > 1.15 MORE EPOCHS HURT A5)
  - II2: Domain B w600,  ep4 / ep2 (< 0.85 MORE EPOCHS HELP S8; > 1.15 MORE EPOCHS HURT S8)
  - II3: Domain A w1200, ep1 / ep2 (< 0.85 EP1 BEATS EP2 A5; > 1.15 EP1 WORSE THAN EP2 A5)
  - II4: Domain B w600,  ep1 / ep2 (< 0.85 EP1 BEATS EP2 S8; > 1.15 EP1 WORSE THAN EP2 S8)
  - Exhaustive mutually exclusive 6-row partition (R1-R6) of all 3^4 = 81 tuples of (II1, II2, II3, II4)
    with exact tuple counts (12, 3, 9, 12, 44, 1).

Exports compact results:
  - results/th38-a-{games,per-game,contrasts,ratios}.csv
  - results/th38-b-{games,per-game,contrasts,ratios,policy-diag}.csv
  - results/th38-summary.json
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
import th38_games as G38  # noqa: E402

ARMS = ("ep1", "ep2", "ep4", "ep4_brk")

FLOOR = 1e-17
FLOOR_SENS = 1e-12

PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_B_SAVE_CKPTS = (300, 600)

W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

ALL_ARM_PAIRS = (
    ("ep4", "ep2"),
    ("ep1", "ep2"),
    ("ep4", "ep1"),
    ("ep4_brk", "ep4"),
    ("ep4_brk", "ep2"),
    ("ep4_brk", "ep1"),
)

II1_VALUES = ("MORE EPOCHS HELP A5", "MORE EPOCHS HURT A5", "UNDECIDED")
II2_VALUES = ("MORE EPOCHS HELP S8", "MORE EPOCHS HURT S8", "UNDECIDED")
II3_VALUES = ("EP1 BEATS EP2 A5", "EP1 WORSE THAN EP2 A5", "UNDECIDED")
II4_VALUES = ("EP1 BEATS EP2 S8", "EP1 WORSE THAN EP2 S8", "UNDECIDED")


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


def verdict_ii1(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "MORE EPOCHS HELP A5"
    if res["ci_lo"] > 1.15:
        return "MORE EPOCHS HURT A5"
    return "UNDECIDED"


def verdict_ii2(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "MORE EPOCHS HELP S8"
    if res["ci_lo"] > 1.15:
        return "MORE EPOCHS HURT S8"
    return "UNDECIDED"


def verdict_ii3(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "EP1 BEATS EP2 A5"
    if res["ci_lo"] > 1.15:
        return "EP1 WORSE THAN EP2 A5"
    return "UNDECIDED"


def verdict_ii4(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "EP1 BEATS EP2 S8"
    if res["ci_lo"] > 1.15:
        return "EP1 WORSE THAN EP2 S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (II1, II2, II3, II4) with exact counts (12, 3, 9, 12, 44, 1)."""
    if v1 not in II1_VALUES:
        raise ValueError(f"Invalid II1: {v1!r}")
    if v2 not in II2_VALUES:
        raise ValueError(f"Invalid II2: {v2!r}")
    if v3 not in II3_VALUES:
        raise ValueError(f"Invalid II3: {v3!r}")
    if v4 not in II4_VALUES:
        raise ValueError(f"Invalid II4: {v4!r}")

    e4_help_any = (v1 == "MORE EPOCHS HELP A5") or (v2 == "MORE EPOCHS HELP S8")
    e4_hurt_any = (v1 == "MORE EPOCHS HURT A5") or (v2 == "MORE EPOCHS HURT S8")
    if e4_help_any and not e4_hurt_any:
        e4 = "E4_HELP"
    elif e4_hurt_any and not e4_help_any:
        e4 = "E4_HURT"
    elif e4_help_any and e4_hurt_any:
        e4 = "E4_SPLIT"
    else:
        e4 = "E4_UND"

    e1_worse_any = (v3 == "EP1 WORSE THAN EP2 A5") or (v4 == "EP1 WORSE THAN EP2 S8")
    e1_better_any = (v3 == "EP1 BEATS EP2 A5") or (v4 == "EP1 BEATS EP2 S8")
    if e1_worse_any and not e1_better_any:
        e1 = "E1_WORSE"
    elif e1_better_any and not e1_worse_any:
        e1 = "E1_BETTER"
    elif e1_worse_any and e1_better_any:
        e1 = "E1_SPLIT"
    else:
        e1 = "E1_UND"

    if e4 == "E4_HELP" and e1 in ("E1_WORSE", "E1_UND"):
        row, label = (
            "R1",
            "MORE PPO EPOCHS HELP (1 <= 2 < 4): increasing epochs from 2 to 4 improves at least one domain with zero regressions (strong Batch 22 --epochs candidate; check ep4_brk & ce_t3 secondaries!)",
        )
    elif e4 == "E4_UND" and e1 == "E1_WORSE":
        row, label = (
            "R2",
            "2 EPOCHS BEAT 1, SATURATING BY 4 (1 < 2 ~= 4): rblearn's --epochs 1 leaves real sample efficiency on the table (--epochs 2 candidate for Batch 22)",
        )
    elif e4 == "E4_HURT" and e1 == "E1_WORSE":
        row, label = (
            "R3",
            "INTERIOR OPTIMUM AT rounds = 2 (1 < 2 > 4): 1 epoch underfits and 4 epochs overshoot (check if ep4_brk cures ep4!)",
        )
    elif e4 in ("E4_HURT", "E4_UND") and e1 == "E1_BETTER":
        row, label = (
            "R4",
            "FEWER EPOCHS (rounds = 1) PREFERRED: rblearn's --epochs 1 is already optimal or better than 2/4",
        )
    elif e4 == "E4_UND" and e1 == "E1_UND":
        row, label = (
            "R6",
            "FULLY UNDECIDED across rounds in {1, 2, 4} on both domains (check ep4/ep1 full-span and EMA secondaries)",
        )
    else:
        row, label = (
            "R5",
            "DOMAIN-SPLIT, NON-MONOTONE, OR ep4-ONLY REGRESSION: report (II1, II2, II3, II4) and inspect ep4_brk & EMA secondaries",
        )

    return dict(
        tuple=[v1, v2, v3, v4],
        e4_state=e4,
        e1_state=e1,
        row=row,
        label=label,
        summary=f"{row}: {label}",
    )


def _aggregate_window(raw: pd.DataFrame, group_cols: list[str], t_set: set[int], col_prefix: str, val_col: str = "log_level") -> pd.DataFrame:
    sub = raw[raw["t"].isin(t_set)]
    expected_n = len(t_set)
    per_seed = (
        sub.groupby(group_cols, as_index=False)
        .agg(**{col_prefix: (val_col, "mean"), f"n_{col_prefix}": ("t", "count")})
    )
    assert (per_seed[f"n_{col_prefix}"] == expected_n).all(), f"Expected {expected_n} ckpts for {col_prefix}"
    return per_seed.drop(columns=[f"n_{col_prefix}"])


def _t29_pol_to_th_sigma_a(g_th, pol_rows: list[list[float]]):
    return G38.a_map_t29_to_th_sigma(g_th, np.asarray(pol_rows, dtype=np.float64))


def _t29_pol_to_th_sigma_b(g_th, pol_rows: list[list[float]]):
    return G38.b_map_t29_to_th_sigma(g_th, np.asarray(pol_rows, dtype=np.float64))


def evaluate_saved_policies_a(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame):
    runs_path = Path(runs_dir)
    csv_lookup = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): (float(r.level), float(r.ema_level))
        for r in raw_df.itertuples()
        if int(r.t) in PART_A_SAVE_CKPTS
    }
    rows = []
    max_t29_err = 0.0
    max_ema_t29_err = 0.0
    max_mix_err = 0.0
    max_ema_mix_err = 0.0
    max_csv_err = 0.0

    for mr in manifest.itertuples():
        game_name = str(mr.game)
        game_seed = int(mr.seed)
        g_th = G38.a_build_th_game(game_seed)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12
        rng = float(g_th.range)
        assert abs(rng - 2.0) <= 1e-12
        payload = json.loads((runs_path / f"{game_name}_policies.json").read_text(encoding="utf-8"))
        assert payload["domain"] == "a" and int(payload["passes"]) == 1200

        for arm in ARMS:
            arm_data = payload["arms"][arm]["seeds"]
            for s_str, entry in arm_data.items():
                train_seed = int(s_str)
                ck_sigmas, eck_sigmas = {}, {}
                ck_ncs, eck_ncs = {}, {}
                ck_d1e3, ck_d1e2, ck_minp = {}, {}, {}
                eck_d1e3, eck_d1e2 = {}, {}
                for ck in PART_A_SAVE_CKPTS:
                    sig = _t29_pol_to_th_sigma_a(g_th, entry["ckpts"][str(ck)])
                    esig = _t29_pol_to_th_sigma_a(g_th, entry["ema_ckpts"][str(ck)])
                    nc = float(g_th.nash_conv(g_th.plans(sig)) / rng)
                    enc = float(g_th.nash_conv(g_th.plans(esig)) / rng)
                    t29_nc = float(entry["t29_ckpt_nc"][str(ck)])
                    t29_enc = float(entry["t29_ema_ckpt_nc"][str(ck)])
                    max_t29_err = max(max_t29_err, abs(nc - t29_nc))
                    max_ema_t29_err = max(max_ema_t29_err, abs(enc - t29_enc))
                    assert abs(nc - t29_nc) <= 1e-12, f"A t29 mismatch {game_name} {arm} {ck}: {abs(nc - t29_nc)}"
                    assert abs(enc - t29_enc) <= 1e-12, f"A ema t29 mismatch {game_name} {arm} {ck}: {abs(enc - t29_enc)}"

                    cl, ecl = csv_lookup[(game_name, arm, train_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(nc - cl), abs(enc - ecl))
                    assert abs(nc - cl) <= 1e-6 and abs(enc - ecl) <= 1e-6

                    ck_sigmas[ck] = sig
                    eck_sigmas[ck] = esig
                    ck_ncs[ck] = nc
                    eck_ncs[ck] = enc

                    dm = G38.a_dropped_metrics(g_th, sol, sig)
                    edm = G38.a_dropped_metrics(g_th, sol, esig)
                    ck_d1e3[ck] = dm["dropped_1e3"]
                    ck_d1e2[ck] = dm["dropped_1e2"]
                    ck_minp[ck] = dm["min_prob_on_lp_used"]
                    eck_d1e3[ck] = edm["dropped_1e3"]
                    eck_d1e2[ck] = edm["dropped_1e2"]

                mix_sig = G38.a_kuhn_weighted_mix_plans(g_th, [ck_sigmas[c] for c in PART_A_MIX_CKPTS], G38.A_UNIFORM_MIX_WEIGHTS)
                emix_sig = G38.a_kuhn_weighted_mix_plans(g_th, [eck_sigmas[c] for c in PART_A_MIX_CKPTS], G38.A_UNIFORM_MIX_WEIGHTS)
                mix_nc = float(g_th.nash_conv(g_th.plans(mix_sig)) / rng)
                emix_nc = float(g_th.nash_conv(g_th.plans(emix_sig)) / rng)
                max_mix_err = max(max_mix_err, abs(mix_nc - float(entry["t29_mix_nc"])))
                max_ema_mix_err = max(max_ema_mix_err, abs(emix_nc - float(entry["t29_ema_mix_nc"])))
                assert abs(mix_nc - float(entry["t29_mix_nc"])) <= 1e-12
                assert abs(emix_nc - float(entry["t29_ema_mix_nc"])) <= 1e-12

                dm_mix = G38.a_dropped_metrics(g_th, sol, mix_sig)
                rows.append(
                    dict(
                        game=game_name,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        nc_t600=ck_ncs[600],
                        nc_t1200=ck_ncs[1200],
                        ema_nc_t1200=eck_ncs[1200],
                        nc_mix=mix_nc,
                        ema_nc_mix=emix_nc,
                        log_t600=math.log(max(ck_ncs[600], FLOOR)),
                        log_t1200=math.log(max(ck_ncs[1200], FLOOR)),
                        log_ema_t1200=math.log(max(eck_ncs[1200], FLOOR)),
                        log_mix=math.log(max(mix_nc, FLOOR)),
                        log_ema_mix=math.log(max(emix_nc, FLOOR)),
                        dropped_1e3_t1200=ck_d1e3[1200],
                        dropped_1e2_t1200=ck_d1e2[1200],
                        dropped_1e3_ema_t1200=eck_d1e3[1200],
                        dropped_1e2_ema_t1200=eck_d1e2[1200],
                        dropped_1e3_mix=dm_mix["dropped_1e3"],
                        dropped_1e2_mix=dm_mix["dropped_1e2"],
                        min_prob_t1200=ck_minp[1200],
                        min_prob_mix=dm_mix["min_prob_on_lp_used"],
                    )
                )

    parity = dict(
        max_t29_err=float(max_t29_err),
        max_ema_t29_err=float(max_ema_t29_err),
        max_mix_err=float(max_mix_err),
        max_ema_mix_err=float(max_ema_mix_err),
        max_csv_err=float(max_csv_err),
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
    ps_arith = (
        raw[raw["t"].isin(set(W1200_CKPTS))]
        .groupby(keys, as_index=False)
        .agg(arith_w1200=("level", "mean"), arith_ema_w1200=("ema_num", "mean"))
    )
    ps_end = raw[raw["t"] == 1200].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"),
        norm_bites=("norm_bites", "first"),
        cpu_s_ep1=("cpu_s_ep1", "first"),
        cpu_s_ep2=("cpu_s_ep2", "first"),
        cpu_s_ep4_batch=("cpu_s_ep4_batch", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    pol_df, parity = evaluate_saved_policies_a(manifest, runs_dir, raw_df=raw)

    per_seed = (
        ps_w600.merge(ps_w1200, on=keys)
        .merge(ps_w1200_s12, on=keys)
        .merge(ps_ema_w1200, on=keys)
        .merge(ps_ema_w1200_s12, on=keys)
        .merge(ps_arith, on=keys)
        .merge(ps_end, on=keys)
        .merge(pol_df, on=keys)
    )
    per_seed["log_w1200_over_w600"] = per_seed["log_w1200"] - per_seed["log_w600"]

    agg_cols = [
        "log_w600", "log_w1200", "log_w1200_s12",
        "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_ema_t1200",
        "log_mix", "log_ema_mix", "log_w1200_over_w600",
        "arith_w1200", "arith_ema_w1200",
        "moved20", "norm_bites",
        "dropped_1e3_t1200", "dropped_1e2_t1200",
        "dropped_1e3_ema_t1200", "dropped_1e2_ema_t1200",
        "dropped_1e3_mix", "dropped_1e2_mix",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_ep1", "cpu_s_ep2", "cpu_s_ep4_batch", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]
    per_game["min_prob_t1200"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob_t1200"].min()["min_prob_t1200"]
    per_game["min_prob_mix"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob_mix"].min()["min_prob_mix"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w600", "log_w1200", "log_w1200_s12",
        "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_ema_t1200",
        "log_mix", "log_ema_mix", "log_w1200_over_w600",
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

    ii1_res = add_c("II1_ep4_over_ep2_w1200", "primary", "w1200", "ep4", "ep2", piv["log_w1200"]["ep4"].values, piv["log_w1200"]["ep2"].values)
    ii3_res = add_c("II3_ep1_over_ep2_w1200", "primary", "w1200", "ep1", "ep2", piv["log_w1200"]["ep1"].values, piv["log_w1200"]["ep2"].values)

    for m, label in (
        ("log_w600", "w600"),
        ("log_w1200", "w1200"),
        ("log_w1200_s12", "w1200_f12"),
        ("log_ema_w1200", "ema_w1200"),
        ("log_ema_w1200_s12", "ema_w1200_f12"),
        ("log_t1200", "t1200"),
        ("log_ema_t1200", "ema_t1200"),
        ("log_mix", "mix"),
        ("log_ema_mix", "ema_mix"),
        ("log_w1200_over_w600", "w1200_over_w600"),
    ):
        for na, da in ALL_ARM_PAIRS:
            add_c(f"{na}_over_{da}_{label}", "secondary", label, na, da, piv[m][na].values, piv[m][da].values)

    for arm in ARMS:
        add_c(f"{arm}_ema_over_raw_w1200", "ema_vs_raw", "w1200", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w1200"][arm].values, piv["log_w1200"][arm].values)
        add_c(f"{arm}_ema_over_raw_t1200", "ema_vs_raw", "t1200", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t1200"][arm].values, piv["log_t1200"][arm].values)
        add_c(f"{arm}_ema_over_raw_mix", "ema_vs_raw", "mix", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_mix"][arm].values, piv["log_mix"][arm].values)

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
        for m in ("log_w600", "log_w1200", "log_ema_w1200", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix", "log_w1200_over_w600")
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
            dropped_1e2_mix_mean=float(sg["dropped_1e2_mix"].mean()),
            min_prob_t1200_min=float(sg["min_prob_t1200"].min()),
            min_prob_mix_min=float(sg["min_prob_mix"].min()),
            moved20_mean=float(sg["moved20"].mean()),
            norm_bites_mean=float(sg["norm_bites"].mean()),
        )

    per_game_ratios = []
    for g in game_order:
        per_game_ratios.append(
            dict(
                game=g,
                ep4_over_ep2_w1200=float(math.exp(piv["log_w1200"].loc[g, "ep4"] - piv["log_w1200"].loc[g, "ep2"])),
                ep1_over_ep2_w1200=float(math.exp(piv["log_w1200"].loc[g, "ep1"] - piv["log_w1200"].loc[g, "ep2"])),
                ep4_over_ep1_w1200=float(math.exp(piv["log_w1200"].loc[g, "ep4"] - piv["log_w1200"].loc[g, "ep1"])),
                ep4_brk_over_ep4_w1200=float(math.exp(piv["log_w1200"].loc[g, "ep4_brk"] - piv["log_w1200"].loc[g, "ep4"])),
                ep4_brk_over_ep2_w1200=float(math.exp(piv["log_w1200"].loc[g, "ep4_brk"] - piv["log_w1200"].loc[g, "ep2"])),
            )
        )

    summary = dict(
        domain="a",
        n_games=len(manifest),
        passes=1200,
        share=0.05,
        avg=0.99,
        avg_from=400,
        cpu_s_ep1=float(per_game.groupby("game")["cpu_s_ep1"].first().sum()),
        cpu_s_ep2=float(per_game.groupby("game")["cpu_s_ep2"].first().sum()),
        cpu_s_ep4_batch=float(per_game.groupby("game")["cpu_s_ep4_batch"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        diagnostics=diagnostics,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary, ii1_res, ii3_res


def evaluate_saved_policies_b(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame):
    runs_path = Path(runs_dir)
    csv_lookup = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): (float(r.level), float(r.ema_level))
        for r in raw_df.itertuples()
        if int(r.t) in PART_B_SAVE_CKPTS
    }
    rows = []
    max_t29_err = 0.0
    max_ema_t29_err = 0.0
    max_decomp_err = 0.0
    max_csv_err = 0.0

    for mr in manifest.itertuples():
        game_name = str(mr.game)
        game_seed = int(mr.seed)
        g_th = G38.b_build_th_game(G38.B_STAGES, game_seed, p_type=G38.B_P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12
        payload = json.loads((runs_path / f"{game_name}_policies.json").read_text(encoding="utf-8"))
        assert payload["domain"] == "b" and int(payload["passes"]) == 600

        for arm in ARMS:
            arm_data = payload["arms"][arm]["seeds"]
            for s_str, entry in arm_data.items():
                train_seed = int(s_str)
                ce_by_ck, ece_by_ck = {}, {}
                dm_by_ck, edm_by_ck = {}, {}
                for ck in PART_B_SAVE_CKPTS:
                    sig = _t29_pol_to_th_sigma_b(g_th, entry["ckpts"][str(ck)])
                    esig = _t29_pol_to_th_sigma_b(g_th, entry["ema_ckpts"][str(ck)])
                    ce = G38.b_cond_expl_by_type(g_th, sig, p_type=G38.B_P_TYPE)
                    ece = G38.b_cond_expl_by_type(g_th, esig, p_type=G38.B_P_TYPE)
                    max_decomp_err = max(max_decomp_err, ce["decomp_err"], ece["decomp_err"])
                    assert ce["decomp_err"] <= 1e-12 and ece["decomp_err"] <= 1e-12

                    t29_nc = float(entry["t29_ckpt_nc"][str(ck)])
                    t29_enc = float(entry["t29_ema_ckpt_nc"][str(ck)])
                    max_t29_err = max(max_t29_err, abs(ce["nash_conv"] - t29_nc))
                    max_ema_t29_err = max(max_ema_t29_err, abs(ece["nash_conv"] - t29_enc))
                    assert abs(ce["nash_conv"] - t29_nc) <= 1e-12
                    assert abs(ece["nash_conv"] - t29_enc) <= 1e-12

                    cl, ecl = csv_lookup[(game_name, arm, train_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(ce["nash_conv"] - cl), abs(ece["nash_conv"] - ecl))
                    assert abs(ce["nash_conv"] - cl) <= 1e-6 and abs(ece["nash_conv"] - ecl) <= 1e-6

                    ce_by_ck[ck] = ce
                    ece_by_ck[ck] = ece
                    dm_by_ck[ck] = G38.b_dropped_metrics(g_th, sol, sig)
                    edm_by_ck[ck] = G38.b_dropped_metrics(g_th, sol, esig)

                ce3, ece3 = ce_by_ck[300], ece_by_ck[300]
                ce6, ece6 = ce_by_ck[600], ece_by_ck[600]
                dm6, edm6 = dm_by_ck[600], edm_by_ck[600]
                c01 = (0.55 * ce6["cond_expl"][0] + 0.25 * ce6["cond_expl"][1]) / 0.80
                c23 = (0.14 * ce6["cond_expl"][2] + 0.06 * ce6["cond_expl"][3]) / 0.20
                ec01 = (0.55 * ece6["cond_expl"][0] + 0.25 * ece6["cond_expl"][1]) / 0.80
                ec23 = (0.14 * ece6["cond_expl"][2] + 0.06 * ece6["cond_expl"][3]) / 0.20
                rows.append(
                    dict(
                        game=game_name,
                        game_seed=game_seed,
                        arm=arm,
                        train_seed=train_seed,
                        nc_t300=ce3["nash_conv"],
                        ema_nc_t300=ece3["nash_conv"],
                        ce_t3_t300=ce3["cond_expl"][3],
                        ece_t3_t300=ece3["cond_expl"][3],
                        nc_t600=ce6["nash_conv"],
                        ema_nc_t600=ece6["nash_conv"],
                        ce_t0=ce6["cond_expl"][0],
                        ce_t1=ce6["cond_expl"][1],
                        ce_t2=ce6["cond_expl"][2],
                        ce_t3=ce6["cond_expl"][3],
                        ce_common01=c01,
                        ce_thin23=c23,
                        ece_t0=ece6["cond_expl"][0],
                        ece_t1=ece6["cond_expl"][1],
                        ece_t2=ece6["cond_expl"][2],
                        ece_t3=ece6["cond_expl"][3],
                        ece_common01=ec01,
                        ece_thin23=ec23,
                        log_t300=math.log(max(ce3["nash_conv"], FLOOR)),
                        log_ema_t300=math.log(max(ece3["nash_conv"], FLOOR)),
                        log_t600=math.log(max(ce6["nash_conv"], FLOOR)),
                        log_ema_t600=math.log(max(ece6["nash_conv"], FLOOR)),
                        log_ce_t3=math.log(max(ce6["cond_expl"][3], FLOOR)),
                        log_ece_t3=math.log(max(ece6["cond_expl"][3], FLOOR)),
                        log_ce_t3_s12=math.log(max(ce6["cond_expl"][3], FLOOR_SENS)),
                        log_ece_t3_s12=math.log(max(ece6["cond_expl"][3], FLOOR_SENS)),
                        log_ce_common01=math.log(max(c01, FLOOR)),
                        log_ece_common01=math.log(max(ec01, FLOOR)),
                        log_ce_thin23=math.log(max(c23, FLOOR)),
                        log_ece_thin23=math.log(max(ec23, FLOOR)),
                        dropped_1e3=dm6["dropped_1e3"],
                        dropped_1e2=dm6["dropped_1e2"],
                        dropped_1e3_ema=edm6["dropped_1e3"],
                        dropped_1e2_ema=edm6["dropped_1e2"],
                        min_prob=dm6["min_prob_on_lp_used"],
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
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_ema_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600_s12", "log_ema_level_s12")
    ps_arith = (
        raw[raw["t"].isin(set(W600_CKPTS))]
        .groupby(keys, as_index=False)
        .agg(arith_w600=("level", "mean"), arith_ema_w600=("ema_num", "mean"))
    )
    ps_end = raw[raw["t"] == 600].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"),
        norm_bites=("norm_bites", "first"),
        cpu_s_ep1=("cpu_s_ep1", "first"),
        cpu_s_ep2=("cpu_s_ep2", "first"),
        cpu_s_ep4_batch=("cpu_s_ep4_batch", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    pol_df, parity = evaluate_saved_policies_b(manifest, runs_dir, raw_df=raw)

    per_seed = (
        ps_w300.merge(ps_w600, on=keys)
        .merge(ps_w600_s12, on=keys)
        .merge(ps_ema_w600, on=keys)
        .merge(ps_ema_w600_s12, on=keys)
        .merge(ps_arith, on=keys)
        .merge(ps_end, on=keys)
        .merge(pol_df, on=keys)
    )

    agg_cols = [
        "log_w300", "log_w600", "log_w600_s12",
        "log_ema_w600", "log_ema_w600_s12",
        "log_t300", "log_ema_t300", "log_t600", "log_ema_t600",
        "log_ce_t3", "log_ece_t3", "log_ce_t3_s12", "log_ece_t3_s12",
        "log_ce_common01", "log_ece_common01",
        "log_ce_thin23", "log_ece_thin23",
        "arith_w600", "arith_ema_w600",
        "moved20", "norm_bites",
        "dropped_1e3", "dropped_1e2", "dropped_1e3_ema", "dropped_1e2_ema",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_ep1", "cpu_s_ep2", "cpu_s_ep4_batch", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]
    per_game["min_prob"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob"].min()["min_prob"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w300", "log_w600", "log_w600_s12",
        "log_ema_w600", "log_ema_w600_s12",
        "log_t300", "log_ema_t300", "log_t600", "log_ema_t600",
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

    ii2_res = add_c("II2_ep4_over_ep2_w600", "primary", "w600", "ep4", "ep2", piv["log_w600"]["ep4"].values, piv["log_w600"]["ep2"].values)
    ii4_res = add_c("II4_ep1_over_ep2_w600", "primary", "w600", "ep1", "ep2", piv["log_w600"]["ep1"].values, piv["log_w600"]["ep2"].values)

    for m, label in (
        ("log_w300", "w300"),
        ("log_w600", "w600"),
        ("log_w600_s12", "w600_f12"),
        ("log_ema_w600", "ema_w600"),
        ("log_ema_w600_s12", "ema_w600_f12"),
        ("log_t300", "t300"),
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
        for m in (
            "log_w300", "log_w600", "log_ema_w600", "log_t300", "log_t600", "log_ema_t600",
            "log_ce_t3", "log_ece_t3", "log_ce_common01", "log_ece_common01", "log_ce_thin23", "log_ece_thin23",
        )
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
            moved20_mean=float(sg["moved20"].mean()),
            norm_bites_mean=float(sg["norm_bites"].mean()),
        )

    per_game_ratios = []
    for g in game_order:
        per_game_ratios.append(
            dict(
                game=g,
                ep4_over_ep2_w600=float(math.exp(piv["log_w600"].loc[g, "ep4"] - piv["log_w600"].loc[g, "ep2"])),
                ep1_over_ep2_w600=float(math.exp(piv["log_w600"].loc[g, "ep1"] - piv["log_w600"].loc[g, "ep2"])),
                ep4_over_ep1_w600=float(math.exp(piv["log_w600"].loc[g, "ep4"] - piv["log_w600"].loc[g, "ep1"])),
                ep4_brk_over_ep4_w600=float(math.exp(piv["log_w600"].loc[g, "ep4_brk"] - piv["log_w600"].loc[g, "ep4"])),
                ep4_brk_over_ep2_w600=float(math.exp(piv["log_w600"].loc[g, "ep4_brk"] - piv["log_w600"].loc[g, "ep2"])),
                ep4_over_ep2_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "ep4"] - piv["log_ce_t3"].loc[g, "ep2"])),
                ep1_over_ep2_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "ep1"] - piv["log_ce_t3"].loc[g, "ep2"])),
            )
        )

    summary = dict(
        domain="b",
        n_games=len(manifest),
        passes=600,
        share=0.01,
        avg=0.99,
        avg_from=200,
        cpu_s_ep1=float(per_game.groupby("game")["cpu_s_ep1"].first().sum()),
        cpu_s_ep2=float(per_game.groupby("game")["cpu_s_ep2"].first().sum()),
        cpu_s_ep4_batch=float(per_game.groupby("game")["cpu_s_ep4_batch"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        policy_diag=policy_diag,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), pol_df, summary, ii2_res, ii4_res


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
    ap.add_argument("--export-prefix", default=None, help="e.g. code/rust_mc_cfr-lab/results/th38")
    args = ap.parse_args()

    ma, pga, ca, ra, suma, ii1, ii3 = load_and_summarize_a(args.manifest_a, args.runs_a)
    mb, pgb, cb, rb, pdb_df, sumb, ii2, ii4 = load_and_summarize_b(args.manifest_b, args.runs_b)

    v1 = verdict_ii1(ii1)
    v2 = verdict_ii2(ii2)
    v3 = verdict_ii3(ii3)
    v4 = verdict_ii4(ii4)
    combined = map_combined_outcome(v1, v2, v3, v4)

    ema_verdicts = dict(
        II1=verdict_ii1(suma["contrasts"]["ep4_over_ep2_ema_w1200"]),
        II2=verdict_ii2(sumb["contrasts"]["ep4_over_ep2_ema_w600"]),
        II3=verdict_ii3(suma["contrasts"]["ep1_over_ep2_ema_w1200"]),
        II4=verdict_ii4(sumb["contrasts"]["ep1_over_ep2_ema_w600"]),
    )

    print("=== T38 Primary Hypotheses (raw, df=7 paired 95% t-CI) ===")
    print(_fmt_c("II1 (A w1200 ep4/ep2)", ii1, v1))
    print(_fmt_c("II2 (B w600  ep4/ep2)", ii2, v2))
    print(_fmt_c("II3 (A w1200 ep1/ep2)", ii3, v3))
    print(_fmt_c("II4 (B w600  ep1/ep2)", ii4, v4))
    print(f"COMBINED: {combined['summary']}")

    print("\n=== T38 Secondary Structured Contrasts (raw) ===")
    print(_fmt_c("ep4/ep1 (A w1200)", suma["contrasts"]["ep4_over_ep1_w1200"]))
    print(_fmt_c("ep4_brk/ep4 (A w1200)", suma["contrasts"]["ep4_brk_over_ep4_w1200"]))
    print(_fmt_c("ep4_brk/ep2 (A w1200)", suma["contrasts"]["ep4_brk_over_ep2_w1200"]))
    print(_fmt_c("ep4_brk/ep1 (A w1200)", suma["contrasts"]["ep4_brk_over_ep1_w1200"]))
    print(_fmt_c("ep4/ep1 (B w600)", sumb["contrasts"]["ep4_over_ep1_w600"]))
    print(_fmt_c("ep4_brk/ep4 (B w600)", sumb["contrasts"]["ep4_brk_over_ep4_w600"]))
    print(_fmt_c("ep4_brk/ep2 (B w600)", sumb["contrasts"]["ep4_brk_over_ep2_w600"]))
    print(_fmt_c("ep4_brk/ep1 (B w600)", sumb["contrasts"]["ep4_brk_over_ep1_w600"]))

    print("\n=== T38 Secondary Structured Contrasts (EMA avg=0.99) ===")
    print(_fmt_c("ep4/ep2 (A ema_w1200)", suma["contrasts"]["ep4_over_ep2_ema_w1200"], ema_verdicts["II1"]))
    print(_fmt_c("ep4/ep2 (B ema_w600)", sumb["contrasts"]["ep4_over_ep2_ema_w600"], ema_verdicts["II2"]))
    print(_fmt_c("ep1/ep2 (A ema_w1200)", suma["contrasts"]["ep1_over_ep2_ema_w1200"], ema_verdicts["II3"]))
    print(_fmt_c("ep1/ep2 (B ema_w600)", sumb["contrasts"]["ep1_over_ep2_ema_w600"], ema_verdicts["II4"]))
    print(_fmt_c("ep4_brk/ep4 (A ema_w1200)", suma["contrasts"]["ep4_brk_over_ep4_ema_w1200"]))
    print(_fmt_c("ep4_brk/ep4 (B ema_w600)", sumb["contrasts"]["ep4_brk_over_ep4_ema_w600"]))

    print("\n=== T38 Diagnostics (dropped_1e3 & B ce_t3) ===")
    for arm in ARMS:
        da = suma["diagnostics"][arm]
        db = sumb["policy_diag"][arm]
        ce3_raw = sumb["arm_levels"]["ce_t3"][arm]
        ce3_ema = sumb["arm_levels"]["ece_t3"][arm]
        print(
            f"  {arm:8s} | A d1e3(t1200)={da['dropped_1e3_t1200_mean']:.4f} "
            f"(ema={da['dropped_1e3_ema_t1200_mean']:.4f}, mix={da['dropped_1e3_mix_mean']:.4f}) | "
            f"B ce_t3={ce3_raw:.4e} (ema={ce3_ema:.4e}) d1e3={db['dropped_1e3_mean']:.4f}"
        )

    print(
        f"\nCPU totals: A={suma['cpu_s_total']:.2f}s (ep1={suma['cpu_s_ep1']:.2f}s, ep2={suma['cpu_s_ep2']:.2f}s, ep4_batch={suma['cpu_s_ep4_batch']:.2f}s) | "
        f"B={sumb['cpu_s_total']:.2f}s (ep1={sumb['cpu_s_ep1']:.2f}s, ep2={sumb['cpu_s_ep2']:.2f}s, ep4_batch={sumb['cpu_s_ep4_batch']:.2f}s) | "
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
            topic="T38",
            primary_verdicts=dict(II1=v1, II2=v2, II3=v3, II4=v4),
            combined=combined,
            ema_verdicts=ema_verdicts,
            domain_a=suma,
            domain_b=sumb,
            total_cpu_s=float(suma["cpu_s_total"] + sumb["cpu_s_total"]),
        )
        Path(f"{pref}-summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
        print(f"Exported results to {pref}-*.{{csv,json}}")


if __name__ == "__main__":
    main()
