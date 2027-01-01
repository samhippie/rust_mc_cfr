"""Topic T39: Pre-registered two-domain reader and statistical analyzer for magnet refresh cadence
(every in {50, 100, 200}) and continuous EMA magnet (ref_ema99) across Part A (cyclic A=5,
share=0.05, passes=1,200) and Part B (skewed S=8 ladders, share=0.01, passes=600).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).

Enforces exact float64 parity guards across BOTH domains:
  - Part A: <= 1e-12 exact parity (th_games vs t29_learn) on ALL saved raw & EMA checkpoints
    t in {600, 900, 1000, 1100, 1200} and exact uniform Kuhn mixtures over {900, 1000, 1100, 1200},
    <= 1e-6 CSV parity across ALL saved checkpoints.
  - Part B: <= 1e-12 exact cond_expl(0..3) decomposition error for raw and EMA, <= 1e-12 exact
    parity (th_games vs t29_learn) at t in {300, 600} for raw and EMA, <= 1e-6 CSV parity.

Pre-registered primary hypotheses (raw weights, exact df = 7 paired 95% t-CI, t_{0.975,7} = 2.3646):
  - JJ1: Domain A w1200, ref_ema99 / every_100 (< 0.85 EMA MAGNET HELPS A5; > 1.15 EMA MAGNET HURTS A5)
  - JJ2: Domain B w600,  ref_ema99 / every_100 (< 0.85 EMA MAGNET HELPS S8; > 1.15 EMA MAGNET HURTS S8)
  - JJ3: Domain A w1200, every_200 / every_100 (< 0.85 SLOWER REFRESH HELPS A5; > 1.15 SLOWER REFRESH HURTS A5)
  - JJ4: Domain B w600,  every_200 / every_100 (< 0.85 SLOWER REFRESH HELPS S8; > 1.15 SLOWER REFRESH HURTS S8)
  - Exhaustive mutually exclusive 6-row partition (R1-R6) of all 3^4 = 81 tuples of (JJ1, JJ2, JJ3, JJ4)
    with exact tuple counts (12, 15, 3, 9, 41, 1) and M1 wording applied.

Exports compact results:
  - results/th39-a-{games,per-game,contrasts,ratios}.csv
  - results/th39-b-{games,per-game,contrasts,ratios,policy-diag}.csv
  - results/th39-summary.json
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
import th39_games as G39  # noqa: E402

ARMS = ("every_100", "every_50", "every_200", "ref_ema99")

FLOOR = 1e-17
FLOOR_SENS = 1e-12

PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_B_SAVE_CKPTS = (300, 600)

W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

ALL_ARM_PAIRS = (
    ("ref_ema99", "every_100"),
    ("every_200", "every_100"),
    ("every_50", "every_100"),
    ("every_50", "every_200"),
    ("ref_ema99", "every_50"),
    ("ref_ema99", "every_200"),
)

JJ1_VALUES = ("EMA MAGNET HELPS A5", "EMA MAGNET HURTS A5", "UNDECIDED")
JJ2_VALUES = ("EMA MAGNET HELPS S8", "EMA MAGNET HURTS S8", "UNDECIDED")
JJ3_VALUES = ("SLOWER REFRESH HELPS A5", "SLOWER REFRESH HURTS A5", "UNDECIDED")
JJ4_VALUES = ("SLOWER REFRESH HELPS S8", "SLOWER REFRESH HURTS S8", "UNDECIDED")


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


def verdict_jj1(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "EMA MAGNET HELPS A5"
    if res["ci_lo"] > 1.15:
        return "EMA MAGNET HURTS A5"
    return "UNDECIDED"


def verdict_jj2(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "EMA MAGNET HELPS S8"
    if res["ci_lo"] > 1.15:
        return "EMA MAGNET HURTS S8"
    return "UNDECIDED"


def verdict_jj3(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "SLOWER REFRESH HELPS A5"
    if res["ci_lo"] > 1.15:
        return "SLOWER REFRESH HURTS A5"
    return "UNDECIDED"


def verdict_jj4(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "SLOWER REFRESH HELPS S8"
    if res["ci_lo"] > 1.15:
        return "SLOWER REFRESH HURTS S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (JJ1, JJ2, JJ3, JJ4) with exact counts (12, 15, 3, 9, 41, 1) and M1 wording."""
    if v1 not in JJ1_VALUES:
        raise ValueError(f"Invalid JJ1: {v1!r}")
    if v2 not in JJ2_VALUES:
        raise ValueError(f"Invalid JJ2: {v2!r}")
    if v3 not in JJ3_VALUES:
        raise ValueError(f"Invalid JJ3: {v3!r}")
    if v4 not in JJ4_VALUES:
        raise ValueError(f"Invalid JJ4: {v4!r}")

    em_help_any = (v1 == "EMA MAGNET HELPS A5") or (v2 == "EMA MAGNET HELPS S8")
    em_hurt_any = (v1 == "EMA MAGNET HURTS A5") or (v2 == "EMA MAGNET HURTS S8")
    if em_help_any and not em_hurt_any:
        em = "EM_HELP"
    elif em_hurt_any and not em_help_any:
        em = "EM_HURT"
    elif em_help_any and em_hurt_any:
        em = "EM_SPLIT"
    else:
        em = "EM_UND"

    sl_help_any = (v3 == "SLOWER REFRESH HELPS A5") or (v4 == "SLOWER REFRESH HELPS S8")
    sl_hurt_any = (v3 == "SLOWER REFRESH HURTS A5") or (v4 == "SLOWER REFRESH HURTS S8")
    if sl_help_any and not sl_hurt_any:
        sl = "SL_HELP"
    elif sl_hurt_any and not sl_help_any:
        sl = "SL_HURT"
    elif sl_help_any and sl_hurt_any:
        sl = "SL_SPLIT"
    else:
        sl = "SL_UND"

    if em == "EM_HELP" and sl in ("SL_HELP", "SL_UND"):
        row, label = (
            "R1",
            "CONTINUOUS EMA MAGNET HELPS: ref_ema99 beats discrete every = 100 with zero regressions "
            "(strong Batch 22 --magnet-ema 0.99 candidate; in EM_HELP & SL_HELP, inspect ref_ema99 / every_200 "
            "secondary to separate smoothing from lag)",
        )
    elif em == "EM_HELP" and sl in ("SL_HURT", "SL_SPLIT"):
        row, label = (
            "R2",
            "CONTINUOUS EMA MAGNET HELPS WHILE SLOWER DISCRETE 200 HURTS OR SPLITS: "
            "ref_ema99 Batch 22 candidate (report JJ3, JJ4 and inspect ref_ema99 / every_200 secondary)",
        )
    elif em == "EM_UND" and sl == "SL_HELP":
        row, label = (
            "R3",
            "SLOWER DISCRETE REFRESH (every = 200) HELPS WHILE EMA MAGNET IS UNDECIDED: "
            "Batch 22 --magnet-every 200 candidate",
        )
    elif em == "EM_HURT" and sl == "SL_HELP":
        row, label = (
            "R4",
            "SLOWER DISCRETE REFRESH HELPS WHILE EMA MAGNET HURTS: discrete lag beats smooth continuous drift",
        )
    elif em == "EM_UND" and sl == "SL_UND":
        row, label = (
            "R6",
            "FULLY UNDECIDED across ref_ema99 & every = 200 vs every = 100 (inspect every_50 & EMA secondaries)",
        )
    else:
        row, label = (
            "R5",
            "NO CLEAN WIN / REGRESSION OR DOMAIN SPLIT: report (JJ1, JJ2, JJ3, JJ4) alongside every_50 and EMA secondaries",
        )

    return dict(
        tuple=[v1, v2, v3, v4],
        em_state=em,
        sl_state=sl,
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
    return G39.a_map_t29_to_th_sigma(g_th, np.asarray(pol_rows, dtype=np.float64))


def _t29_pol_to_th_sigma_b(g_th, pol_rows: list[list[float]]):
    return G39.b_map_t29_to_th_sigma(g_th, np.asarray(pol_rows, dtype=np.float64))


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
        g_th = G39.a_build_th_game(game_seed)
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

                    dm = G39.a_dropped_metrics(g_th, sol, sig)
                    edm = G39.a_dropped_metrics(g_th, sol, esig)
                    ck_d1e3[ck] = dm["dropped_1e3"]
                    ck_d1e2[ck] = dm["dropped_1e2"]
                    ck_minp[ck] = dm["min_prob_on_lp_used"]
                    eck_d1e3[ck] = edm["dropped_1e3"]
                    eck_d1e2[ck] = edm["dropped_1e2"]

                x_mix, mix_sig = G39.a_kuhn_weighted_mix_plans(g_th, [ck_sigmas[c] for c in PART_A_MIX_CKPTS], G39.A_UNIFORM_MIX_WEIGHTS)
                ex_mix, emix_sig = G39.a_kuhn_weighted_mix_plans(g_th, [eck_sigmas[c] for c in PART_A_MIX_CKPTS], G39.A_UNIFORM_MIX_WEIGHTS)
                mix_nc = float(g_th.nash_conv(x_mix) / rng)
                emix_nc = float(g_th.nash_conv(ex_mix) / rng)
                max_mix_err = max(max_mix_err, abs(mix_nc - float(entry["t29_mix_nc"])))
                max_ema_mix_err = max(max_ema_mix_err, abs(emix_nc - float(entry["t29_ema_mix_nc"])))
                assert abs(mix_nc - float(entry["t29_mix_nc"])) <= 1e-12
                assert abs(emix_nc - float(entry["t29_ema_mix_nc"])) <= 1e-12

                dm_mix = G39.a_dropped_metrics(g_th, sol, mix_sig)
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
        cpu_s_batch=("cpu_s_batch", "first"),
        cpu_s_ema=("cpu_s_ema", "first"),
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
    for c in ("cpu_s_batch", "cpu_s_ema", "cpu_s_game"):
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

    jj1_res = add_c("JJ1_ref_ema99_over_every_100_w1200", "primary", "w1200", "ref_ema99", "every_100", piv["log_w1200"]["ref_ema99"].values, piv["log_w1200"]["every_100"].values)
    jj3_res = add_c("JJ3_every_200_over_every_100_w1200", "primary", "w1200", "every_200", "every_100", piv["log_w1200"]["every_200"].values, piv["log_w1200"]["every_100"].values)

    for m, label in (
        ("log_w600", "w600"),
        ("log_w1200", "w1200"),
        ("log_w1200_s12", "w1200_f12"),
        ("log_ema_w1200", "ema_w1200"),
        ("log_ema_w1200_s12", "ema_w1200_f12"),
        ("log_t600", "t600"),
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
        for m in ("log_w600", "log_w1200", "log_ema_w1200", "log_t600", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix", "log_w1200_over_w600")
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
                ref_ema99_over_every_100_w1200=float(math.exp(piv["log_w1200"].loc[g, "ref_ema99"] - piv["log_w1200"].loc[g, "every_100"])),
                every_200_over_every_100_w1200=float(math.exp(piv["log_w1200"].loc[g, "every_200"] - piv["log_w1200"].loc[g, "every_100"])),
                every_50_over_every_100_w1200=float(math.exp(piv["log_w1200"].loc[g, "every_50"] - piv["log_w1200"].loc[g, "every_100"])),
                every_50_over_every_200_w1200=float(math.exp(piv["log_w1200"].loc[g, "every_50"] - piv["log_w1200"].loc[g, "every_200"])),
                ref_ema99_over_every_50_w1200=float(math.exp(piv["log_w1200"].loc[g, "ref_ema99"] - piv["log_w1200"].loc[g, "every_50"])),
                ref_ema99_over_every_200_w1200=float(math.exp(piv["log_w1200"].loc[g, "ref_ema99"] - piv["log_w1200"].loc[g, "every_200"])),
            )
        )

    summary = dict(
        domain="a",
        n_games=len(manifest),
        passes=1200,
        share=0.05,
        avg=0.99,
        avg_from=400,
        cpu_s_batch=float(per_game.groupby("game")["cpu_s_batch"].first().sum()),
        cpu_s_ema=float(per_game.groupby("game")["cpu_s_ema"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        diagnostics=diagnostics,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), summary, jj1_res, jj3_res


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
        g_th = G39.b_build_th_game(G39.B_STAGES, game_seed, p_type=G39.B_P_TYPE)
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
                    ce = G39.b_cond_expl_by_type(g_th, sig, p_type=G39.B_P_TYPE)
                    ece = G39.b_cond_expl_by_type(g_th, esig, p_type=G39.B_P_TYPE)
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
                    dm_by_ck[ck] = G39.b_dropped_metrics(g_th, sol, sig)
                    edm_by_ck[ck] = G39.b_dropped_metrics(g_th, sol, esig)

                ce3, ece3 = ce_by_ck[300], ece_by_ck[300]
                ce6, ece6 = ce_by_ck[600], ece_by_ck[600]
                dm6, edm6 = dm_by_ck[600], edm_by_ck[600]
                c01_3 = (0.55 * ce3["cond_expl"][0] + 0.25 * ce3["cond_expl"][1]) / 0.80
                c23_3 = (0.14 * ce3["cond_expl"][2] + 0.06 * ce3["cond_expl"][3]) / 0.20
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
                        ce_common01_t300=c01_3,
                        ce_thin23_t300=c23_3,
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
                        log_ce_t3_t300=math.log(max(ce3["cond_expl"][3], FLOOR)),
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
        cpu_s_batch=("cpu_s_batch", "first"),
        cpu_s_ema=("cpu_s_ema", "first"),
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
        "log_t300", "log_ema_t300", "log_ce_t3_t300",
        "log_t600", "log_ema_t600",
        "log_ce_t3", "log_ece_t3", "log_ce_t3_s12", "log_ece_t3_s12",
        "log_ce_common01", "log_ece_common01",
        "log_ce_thin23", "log_ece_thin23",
        "arith_w600", "arith_ema_w600",
        "moved20", "norm_bites",
        "dropped_1e3", "dropped_1e2", "dropped_1e3_ema", "dropped_1e2_ema",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_batch", "cpu_s_ema", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]
    per_game["min_prob"] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)["min_prob"].min()["min_prob"]

    game_order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w300", "log_w600", "log_w600_s12",
        "log_ema_w600", "log_ema_w600_s12",
        "log_t300", "log_ema_t300", "log_ce_t3_t300",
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

    jj2_res = add_c("JJ2_ref_ema99_over_every_100_w600", "primary", "w600", "ref_ema99", "every_100", piv["log_w600"]["ref_ema99"].values, piv["log_w600"]["every_100"].values)
    jj4_res = add_c("JJ4_every_200_over_every_100_w600", "primary", "w600", "every_200", "every_100", piv["log_w600"]["every_200"].values, piv["log_w600"]["every_100"].values)

    for m, label in (
        ("log_w300", "w300"),
        ("log_w600", "w600"),
        ("log_w600_s12", "w600_f12"),
        ("log_ema_w600", "ema_w600"),
        ("log_ema_w600_s12", "ema_w600_f12"),
        ("log_t300", "t300"),
        ("log_ce_t3_t300", "ce_t3_t300"),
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
            "log_w300", "log_w600", "log_ema_w600", "log_t300", "log_ce_t3_t300", "log_t600", "log_ema_t600",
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
                ref_ema99_over_every_100_w600=float(math.exp(piv["log_w600"].loc[g, "ref_ema99"] - piv["log_w600"].loc[g, "every_100"])),
                every_200_over_every_100_w600=float(math.exp(piv["log_w600"].loc[g, "every_200"] - piv["log_w600"].loc[g, "every_100"])),
                every_50_over_every_100_w600=float(math.exp(piv["log_w600"].loc[g, "every_50"] - piv["log_w600"].loc[g, "every_100"])),
                every_50_over_every_200_w600=float(math.exp(piv["log_w600"].loc[g, "every_50"] - piv["log_w600"].loc[g, "every_200"])),
                ref_ema99_over_every_50_w600=float(math.exp(piv["log_w600"].loc[g, "ref_ema99"] - piv["log_w600"].loc[g, "every_50"])),
                ref_ema99_over_every_200_w600=float(math.exp(piv["log_w600"].loc[g, "ref_ema99"] - piv["log_w600"].loc[g, "every_200"])),
                ref_ema99_over_every_100_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "ref_ema99"] - piv["log_ce_t3"].loc[g, "every_100"])),
                every_200_over_every_100_ce_t3=float(math.exp(piv["log_ce_t3"].loc[g, "every_200"] - piv["log_ce_t3"].loc[g, "every_100"])),
            )
        )

    summary = dict(
        domain="b",
        n_games=len(manifest),
        passes=600,
        share=0.01,
        avg=0.99,
        avg_from=200,
        cpu_s_batch=float(per_game.groupby("game")["cpu_s_batch"].first().sum()),
        cpu_s_ema=float(per_game.groupby("game")["cpu_s_ema"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=parity,
        arm_levels=arm_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        arith_ema_sensitivity=arith_ema_sens,
        policy_diag=policy_diag,
    )
    return manifest, per_game, pd.DataFrame(contrast_rows), pd.DataFrame(per_game_ratios), pol_df, summary, jj2_res, jj4_res


def _fmt_c(label: str, c: dict, verdict: str | None = None) -> str:
    v_str = f"  =>  {verdict}" if verdict else ""
    return (
        f"  {label:40s} ratio={c['ratio']:.4f}  "
        f"95%CI=[{c['ci_lo']:.4f}, {c['ci_hi']:.4f}]  "
        f"wins={c['wins']}/{c['n']}  p={c['p_two_sided']:.4g}{v_str}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-a", required=True)
    ap.add_argument("--runs-a", required=True)
    ap.add_argument("--manifest-b", required=True)
    ap.add_argument("--runs-b", required=True)
    ap.add_argument("--export-prefix", default=None, help="e.g. code/rust_mc_cfr-lab/results/th39")
    args = ap.parse_args()

    ma, pga, ca, ra, suma, jj1, jj3 = load_and_summarize_a(args.manifest_a, args.runs_a)
    mb, pgb, cb, rb, pdb_df, sumb, jj2, jj4 = load_and_summarize_b(args.manifest_b, args.runs_b)

    v1 = verdict_jj1(jj1)
    v2 = verdict_jj2(jj2)
    v3 = verdict_jj3(jj3)
    v4 = verdict_jj4(jj4)
    combined = map_combined_outcome(v1, v2, v3, v4)

    ema_verdicts = dict(
        JJ1=verdict_jj1(suma["contrasts"]["ref_ema99_over_every_100_ema_w1200"]),
        JJ2=verdict_jj2(sumb["contrasts"]["ref_ema99_over_every_100_ema_w600"]),
        JJ3=verdict_jj3(suma["contrasts"]["every_200_over_every_100_ema_w1200"]),
        JJ4=verdict_jj4(sumb["contrasts"]["every_200_over_every_100_ema_w600"]),
    )

    print("=== T39 Primary Hypotheses (raw, df=7 paired 95% t-CI) ===")
    print(_fmt_c("JJ1 (A w1200 ref_ema99/every_100)", jj1, v1))
    print(_fmt_c("JJ2 (B w600  ref_ema99/every_100)", jj2, v2))
    print(_fmt_c("JJ3 (A w1200 every_200/every_100)", jj3, v3))
    print(_fmt_c("JJ4 (B w600  every_200/every_100)", jj4, v4))
    print(f"COMBINED: {combined['summary']}")

    print("\n=== T39 Secondary Structured Contrasts (raw) ===")
    print(_fmt_c("every_50/every_100 (A w1200)", suma["contrasts"]["every_50_over_every_100_w1200"]))
    print(_fmt_c("every_50/every_200 (A w1200)", suma["contrasts"]["every_50_over_every_200_w1200"]))
    print(_fmt_c("ref_ema99/every_50 (A w1200)", suma["contrasts"]["ref_ema99_over_every_50_w1200"]))
    print(_fmt_c("ref_ema99/every_200 (A w1200)", suma["contrasts"]["ref_ema99_over_every_200_w1200"]))
    print(_fmt_c("every_50/every_100 (B w600)", sumb["contrasts"]["every_50_over_every_100_w600"]))
    print(_fmt_c("every_50/every_200 (B w600)", sumb["contrasts"]["every_50_over_every_200_w600"]))
    print(_fmt_c("ref_ema99/every_50 (B w600)", sumb["contrasts"]["ref_ema99_over_every_50_w600"]))
    print(_fmt_c("ref_ema99/every_200 (B w600)", sumb["contrasts"]["ref_ema99_over_every_200_w600"]))

    print("\n=== T39 Secondary Structured Contrasts (EMA avg=0.99) ===")
    print(_fmt_c("ref_ema99/every_100 (A ema_w1200)", suma["contrasts"]["ref_ema99_over_every_100_ema_w1200"], ema_verdicts["JJ1"]))
    print(_fmt_c("ref_ema99/every_100 (B ema_w600)", sumb["contrasts"]["ref_ema99_over_every_100_ema_w600"], ema_verdicts["JJ2"]))
    print(_fmt_c("every_200/every_100 (A ema_w1200)", suma["contrasts"]["every_200_over_every_100_ema_w1200"], ema_verdicts["JJ3"]))
    print(_fmt_c("every_200/every_100 (B ema_w600)", sumb["contrasts"]["every_200_over_every_100_ema_w600"], ema_verdicts["JJ4"]))
    print(_fmt_c("every_50/every_100 (A ema_w1200)", suma["contrasts"]["every_50_over_every_100_ema_w1200"]))
    print(_fmt_c("every_50/every_100 (B ema_w600)", sumb["contrasts"]["every_50_over_every_100_ema_w600"]))
    print(_fmt_c("ref_ema99/every_200 (A ema_w1200)", suma["contrasts"]["ref_ema99_over_every_200_ema_w1200"]))
    print(_fmt_c("ref_ema99/every_200 (B ema_w600)", sumb["contrasts"]["ref_ema99_over_every_200_ema_w600"]))

    print("\n=== T39 Diagnostics (dropped_1e3 & B ce_t3) ===")
    for arm in ARMS:
        da = suma["diagnostics"][arm]
        db = sumb["policy_diag"][arm]
        ce3_raw = sumb["arm_levels"]["ce_t3"][arm]
        ce3_ema = sumb["arm_levels"]["ece_t3"][arm]
        ce3_300 = sumb["arm_levels"]["ce_t3_t300"][arm]
        print(
            f"  {arm:10s} | A d1e3(t1200)={da['dropped_1e3_t1200_mean']:.4f} "
            f"(ema={da['dropped_1e3_ema_t1200_mean']:.4f}, mix={da['dropped_1e3_mix_mean']:.4f}) | "
            f"B ce_t3(300)={ce3_300:.4e} ce_t3(600)={ce3_raw:.4e} (ema={ce3_ema:.4e}) d1e3={db['dropped_1e3_mean']:.4f}"
        )

    print(
        f"\nCPU totals: A={suma['cpu_s_total']:.2f}s (batch={suma['cpu_s_batch']:.2f}s, ema={suma['cpu_s_ema']:.2f}s) | "
        f"B={sumb['cpu_s_total']:.2f}s (batch={sumb['cpu_s_batch']:.2f}s, ema={sumb['cpu_s_ema']:.2f}s) | "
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
            topic="T39",
            primary_verdicts=dict(JJ1=v1, JJ2=v2, JJ3=v3, JJ4=v4),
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
