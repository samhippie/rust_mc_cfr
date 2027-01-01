"""Topic T34: Pre-registered reader and statistical analyzer for Trunk Width Scaling
(64 -> 128 -> 256) and Matched-LR Separate Value MLP on skewed rare-type stages=8 ladders
(P_TYPE=(0.55, 0.25, 0.14, 0.06), passes=600, games=128, lam=0.95, alpha=0.10, every=100, share=0.01).

Runs under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe (numpy, scipy, pandas + th_games).
Enforces exact float64-policy parity guards:
  - abs(ce["nash_conv"] - t29_t600_nc) <= 1e-12   (th_games vs t29_learn exact float64 parity)
  - abs(ce["nash_conv"] - csv_nc)      <= 1e-6    (float32 vs float64 normalization tolerance)
  - ce["decomp_err"]                   <= 1e-12   (sum_t P_TYPE[t] * cond_expl(t) == NashConv)

Computes locked primary metrics (exact df = 7 paired 95% t-CI, t_{0.975,7} = 2.364624...):
  - EE1: w256_shared / w64_shared on overall w600 (17 ckpts t % 7 == 0 in (480, 600])
  - EE2: w256_shared / w64_shared on rare-type cond_expl(3) at t = 600 (FLOOR = 1e-17)
  - EE3: w64_vmlp / w64_shared on overall w600
  - Exhaustive 8-row combined outcome partition R1-R8 via W_SPLIT / W_HELP / W_HURT / W_UND

Also computes all pre-specified secondary contrasts & diagnostics:
  - w128_shared / w64_shared (w600, common01, cond_expl(3)); w256_shared / w128_shared (width scaling curve)
  - w64_vmlp / w64_shared on cond_expl(3), thin23, common01; w64_vmlp / w128_shared (decoupling vs raw params)
  - w256_shared / own64_shared and w64_vmlp / own64_shared (factored vs own common-vs-rare)
  - own64_shared / w64_shared (independent replication of T33)
  - w300, t=600, t=300, epoch trajectory t=100..600, within-arm w600/w300
  - cond_expl(0..3), cond_expl({2,3}), cond_expl({0,1}), n_lt_1e12, FLOOR=1e-12 & arithmetic-mean sensitivity
  - dropped_1e3 / dropped_1e2 / min p on LP-used actions
  - norm_bites (explicitly reported for every arm per M1), spread, moved20.

CLI:
    python th34_read.py --manifest F:/claude-hdd-scratch/theory/t34/main/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/t34/main/runs \
                        --out-dir code/rust_mc_cfr-lab/results \
                        --prefix th34
    python th34_read.py --manifest F:/claude-hdd-scratch/theory/t34/trial/games/manifest.csv \
                        --runs F:/claude-hdd-scratch/theory/t34/trial/runs --trial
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
import th34_games as G34  # noqa: E402

ARMS = (
    "w64_shared",
    "w128_shared",
    "w256_shared",
    "w64_vmlp",
    "own64_shared",
)
PARAMS_PER_RUN = {
    "w64_shared": 5_251,
    "own64_shared": 8_515,
    "w64_vmlp": 10_307,
    "w128_shared": 18_691,
    "w256_shared": 70_147,
}
FLOOR = 1e-17
FLOOR_SENS = 1e-12
W300_CKPTS = tuple(t for t in range(1, 301) if t > 300 * 0.8 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 600 * 0.8 and t % 7 == 0)

CONTRAST_SPECS = (
    ("w256_shared_vs_w64_shared", "w256_shared", "w64_shared"),
    ("w64_vmlp_vs_w64_shared", "w64_vmlp", "w64_shared"),
    ("w128_shared_vs_w64_shared", "w128_shared", "w64_shared"),
    ("w256_shared_vs_w128_shared", "w256_shared", "w128_shared"),
    ("w64_vmlp_vs_w128_shared", "w64_vmlp", "w128_shared"),
    ("w64_vmlp_vs_w256_shared", "w64_vmlp", "w256_shared"),
    ("w256_shared_vs_own64_shared", "w256_shared", "own64_shared"),
    ("w64_vmlp_vs_own64_shared", "w64_vmlp", "own64_shared"),
    ("w128_shared_vs_own64_shared", "w128_shared", "own64_shared"),
    ("own64_shared_vs_w64_shared", "own64_shared", "w64_shared"),
)

EE1_VALUES = ("WIDTH HELPS", "WIDTH HURTS", "UNDECIDED")
EE2_VALUES = ("WIDTH SLASHES RARE", "WIDTH HURTS RARE", "UNDECIDED")
EE3_VALUES = ("SEPARATE VMLP HELPS", "SEPARATE VMLP HURTS", "UNDECIDED")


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


def verdict_ee1(res: dict) -> str:
    """EE1 (w256_shared / w64_shared on overall w600)."""
    if res["ci_hi"] < 0.85:
        return "WIDTH HELPS"
    if res["ci_lo"] > 1.15:
        return "WIDTH HURTS"
    return "UNDECIDED"


def verdict_ee2(res: dict) -> str:
    """EE2 (w256_shared / w64_shared on rare-type cond_expl(3) at t=600, FLOOR=1e-17)."""
    if res["ci_hi"] < 0.50:
        return "WIDTH SLASHES RARE"
    if res["ci_lo"] > 1.50:
        return "WIDTH HURTS RARE"
    return "UNDECIDED"


def verdict_ee3(res: dict) -> str:
    """EE3 (w64_vmlp / w64_shared on overall w600)."""
    if res["ci_hi"] < 0.85:
        return "SEPARATE VMLP HELPS"
    if res["ci_lo"] > 1.15:
        return "SEPARATE VMLP HURTS"
    return "UNDECIDED"


def classify_width_state(v_ee1: str, v_ee2: str) -> str:
    """Classify (EE1, EE2) into one of 4 mutually exclusive, exhaustive states."""
    if v_ee1 not in EE1_VALUES:
        raise ValueError(f"Invalid EE1 verdict: {v_ee1}")
    if v_ee2 not in EE2_VALUES:
        raise ValueError(f"Invalid EE2 verdict: {v_ee2}")

    w_split = (
        (v_ee1 == "WIDTH HELPS" and v_ee2 == "WIDTH HURTS RARE")
        or (v_ee1 == "WIDTH HURTS" and v_ee2 == "WIDTH SLASHES RARE")
    )
    w_help = (v_ee1 == "WIDTH HELPS" or v_ee2 == "WIDTH SLASHES RARE") and not (
        v_ee1 == "WIDTH HURTS" or v_ee2 == "WIDTH HURTS RARE"
    )
    w_hurt = (v_ee1 == "WIDTH HURTS" or v_ee2 == "WIDTH HURTS RARE") and not (
        v_ee1 == "WIDTH HELPS" or v_ee2 == "WIDTH SLASHES RARE"
    )
    w_und = v_ee1 == "UNDECIDED" and v_ee2 == "UNDECIDED"

    hits = [
        name
        for name, flag in (
            ("W_SPLIT", w_split),
            ("W_HELP", w_help),
            ("W_HURT", w_hurt),
            ("W_UND", w_und),
        )
        if flag
    ]
    assert len(hits) == 1, f"Width state partition violated for ({v_ee1}, {v_ee2}): {hits}"
    return hits[0]


def map_combined_outcome(v_ee1: str, v_ee2: str, v_ee3: str) -> dict:
    """Map (EE1, EE2, EE3) onto the pre-registered exhaustive 8-row partition R1-R8."""
    if v_ee3 not in EE3_VALUES:
        raise ValueError(f"Invalid EE3 verdict: {v_ee3}")
    w_state = classify_width_state(v_ee1, v_ee2)

    matched = []
    if w_state == "W_SPLIT":
        matched.append(
            dict(
                row="R1",
                label="Width induces an overall-vs-rare trade-off",
                detail=f"Width induces an overall-vs-rare trade-off (EE3 = {v_ee3})",
            )
        )
    if w_state == "W_HELP" and v_ee3 == "SEPARATE VMLP HELPS":
        matched.append(
            dict(
                row="R2",
                label="Both trunk width and value-MLP decoupling help",
                detail="Both trunk width and value-MLP decoupling help on skewed S=8 ladders (both are Batch 22 architecture candidates)",
            )
        )
    if w_state == "W_HELP" and v_ee3 != "SEPARATE VMLP HELPS":
        note = " (noting EE3 = SEPARATE VMLP HURTS)" if v_ee3 == "SEPARATE VMLP HURTS" else ""
        matched.append(
            dict(
                row="R3",
                label="Shared trunk capacity (width) is the primary architectural lever",
                detail=f"Shared trunk capacity (width) is the primary architectural lever{note}",
            )
        )
    if w_state == "W_HURT" and v_ee3 == "SEPARATE VMLP HELPS":
        matched.append(
            dict(
                row="R4",
                label="Separate value MLP helps while excessive width hurts",
                detail="Separate value MLP helps while excessive width hurts",
            )
        )
    if w_state == "W_HURT" and v_ee3 != "SEPARATE VMLP HELPS":
        note = " (noting EE3 = SEPARATE VMLP HURTS)" if v_ee3 == "SEPARATE VMLP HURTS" else ""
        matched.append(
            dict(
                row="R5",
                label="Widening the shared trunk hurts",
                detail=f"Widening the shared trunk hurts at thin games = 128{note}",
            )
        )
    if w_state == "W_UND" and v_ee3 == "SEPARATE VMLP HELPS":
        matched.append(
            dict(
                row="R6",
                label="Policy-value trunk interference is the primary bottleneck",
                detail=(
                    "Policy-value trunk interference is the primary bottleneck: separate factored "
                    "value MLP beats width scaling (Batch 22 candidate)"
                ),
            )
        )
    if w_state == "W_UND" and v_ee3 == "SEPARATE VMLP HURTS":
        matched.append(
            dict(
                row="R7",
                label="Shared policy-value trunk generalizes better",
                detail="Shared policy-value trunk generalizes better than a separate value MLP at thin games = 128",
            )
        )
    if w_state == "W_UND" and v_ee3 == "UNDECIDED":
        matched.append(
            dict(
                row="R8",
                label="Neither 4x width nor separate value MLP clears the primary bar",
                detail=(
                    "Neither 4x width nor separate value MLP clears the primary bar on skewed S=8 ladders "
                    "(check own64_shared & common01/cond_expl(3) secondaries)"
                ),
            )
        )

    assert len(matched) == 1, f"R1-R8 partition violated for ({v_ee1}, {v_ee2}, {v_ee3}): {matched}"
    hit = matched[0]
    return dict(
        tuple=[v_ee1, v_ee2, v_ee3],
        width_state=w_state,
        row=hit["row"],
        label=hit["label"],
        detail=hit["detail"],
        summary=f"{hit['row']}: {hit['detail']}",
    )


def evaluate_saved_policies(manifest: pd.DataFrame, runs_dir: str | Path, raw_df: pd.DataFrame | None = None):
    """Compute exact dropped_1e3, dropped_1e2, and per-type cond_expl(t) from saved t=600 policies.

    Enforces exact parity guards:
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

        g_th = G34.build_th_game(stages, game_seed, p_type=G34.P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP solve error on {game_name}: {sol.nash_conv}"

        for arm in ARMS:
            arm_obj = payload["arms"][arm]
            seeds_map = arm_obj["seeds"]
            for seed_str, entry in seeds_map.items():
                train_seed = int(seed_str)
                pol_t29 = entry["policy"]
                t29_t600_nc = float(entry["t29_t600_nc"])

                sigma = G34.map_t29_to_th_sigma(g_th, pol_t29, stages=stages)
                ce = G34.cond_expl_by_type(g_th, sigma, p_type=G34.P_TYPE)
                dm = G34.dropped_metrics(g_th, sol, sigma, sigma_thresh=0.02)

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

    share_vals = sorted(raw["share"].unique().tolist())
    if len(share_vals) != 1 or abs(share_vals[0] - 0.01) > 1e-12:
        raise ValueError(f"Expected share == 0.01, got {share_vals}")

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
        .agg(
            log_t600=("log_level", "mean"),
            norm_bites_t600=("norm_bites", "mean"),
            moved20_t600=("moved20", "mean"),
            cpu_s_arm=("cpu_s_arm", "first"),
            cpu_s_game=("cpu_s_game", "first"),
        )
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

    per_game = (
        per_seed.groupby(["game", "stages", "game_seed", "arm"], as_index=False)
        .agg(
            log_w600=("log_w600", "mean"),
            log_w300=("log_w300", "mean"),
            log_t600=("log_t600", "mean"),
            log_t300=("log_t300", "mean"),
            spread_w600=("spread_w600", "mean"),
            norm_bites_w600=("norm_bites_w600", "mean"),
            norm_bites_t600=("norm_bites_t600", "mean"),
            moved20_w600=("moved20_w600", "mean"),
            moved20_t600=("moved20_t600", "mean"),
            spread_w300=("spread_w300", "mean"),
            norm_bites_w300=("norm_bites_w300", "mean"),
            moved20_w300=("moved20_w300", "mean"),
            n_seeds=("train_seed", "nunique"),
            n_w600=("n_w600", "first"),
            n_w300=("n_w300", "first"),
            cpu_s_arm=("cpu_s_arm", "first"),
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
                w64_shared_w600=float(math.exp(w6["w64_shared"])),
                w128_shared_w600=float(math.exp(w6["w128_shared"])),
                w256_shared_w600=float(math.exp(w6["w256_shared"])),
                w64_vmlp_w600=float(math.exp(w6["w64_vmlp"])),
                own64_shared_w600=float(math.exp(w6["own64_shared"])),
                w64_shared_ce3=float(math.exp(ce3["w64_shared"])),
                w128_shared_ce3=float(math.exp(ce3["w128_shared"])),
                w256_shared_ce3=float(math.exp(ce3["w256_shared"])),
                w64_vmlp_ce3=float(math.exp(ce3["w64_vmlp"])),
                own64_shared_ce3=float(math.exp(ce3["own64_shared"])),
                ee1_w256_vs_w64_w600=float(math.exp(w6["w256_shared"] - w6["w64_shared"])),
                ee2_w256_vs_w64_ce3=float(math.exp(ce3["w256_shared"] - ce3["w64_shared"])),
                ee3_vmlp_vs_w64_w600=float(math.exp(w6["w64_vmlp"] - w6["w64_shared"])),
                w128_vs_w64_w600=float(math.exp(w6["w128_shared"] - w6["w64_shared"])),
                w128_vs_w64_ce3=float(math.exp(ce3["w128_shared"] - ce3["w64_shared"])),
                w256_vs_w128_w600=float(math.exp(w6["w256_shared"] - w6["w128_shared"])),
                w64_vmlp_vs_w64_ce3=float(math.exp(ce3["w64_vmlp"] - ce3["w64_shared"])),
                w64_vmlp_vs_w64_ce23=float(math.exp(ce23["w64_vmlp"] - ce23["w64_shared"])),
                w64_vmlp_vs_w64_ce01=float(math.exp(ce01["w64_vmlp"] - ce01["w64_shared"])),
                w64_vmlp_vs_w128_w600=float(math.exp(w6["w64_vmlp"] - w6["w128_shared"])),
                w256_vs_own64_w600=float(math.exp(w6["w256_shared"] - w6["own64_shared"])),
                w256_vs_own64_ce3=float(math.exp(ce3["w256_shared"] - ce3["own64_shared"])),
                w64_vmlp_vs_own64_w600=float(math.exp(w6["w64_vmlp"] - w6["own64_shared"])),
                w64_vmlp_vs_own64_ce3=float(math.exp(ce3["w64_vmlp"] - ce3["own64_shared"])),
                own64_vs_w64_w600=float(math.exp(w6["own64_shared"] - w6["w64_shared"])),
                own64_vs_w64_ce3=float(math.exp(ce3["own64_shared"] - ce3["w64_shared"])),
                w256_vs_w64_t600=float(math.exp(t6["w256_shared"] - t6["w64_shared"])),
                vmlp_vs_w64_t600=float(math.exp(t6["w64_vmlp"] - t6["w64_shared"])),
            )
        )

    total_trainer_cpu_s = float(per_game.groupby("game")["cpu_s_game"].first().sum())
    arm_cpu_s = {
        arm: float(per_game[per_game["arm"] == arm]["cpu_s_arm"].sum())
        for arm in ARMS
    }

    summary = dict(
        passes=passes,
        games_per_pass=int(raw["games_per_pass"].iloc[0]),
        p_type=list(G34.P_TYPE),
        lam=float(lam_vals[0]),
        alpha=0.10,
        every=100,
        share=float(share_vals[0]),
        n_games=int(len(manifest)),
        n_train_seeds=int(raw["train_seed"].nunique()),
        train_seeds=sorted(int(x) for x in raw["train_seed"].unique()),
        params_per_run=PARAMS_PER_RUN,
        n_ckpts_w300=len(W300_CKPTS),
        n_ckpts_w600=len(W600_CKPTS),
        w300_ckpts=list(W300_CKPTS),
        w600_ckpts=list(W600_CKPTS),
        floor_primary=FLOOR,
        floor_sensitivity=FLOOR_SENS,
        total_trainer_cpu_s=total_trainer_cpu_s,
        arm_cpu_s=arm_cpu_s,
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
                norm_bites_mean=float(sub_a[f"norm_bites_{win}"].mean()),
                norm_bites_min=float(sub_a[f"norm_bites_{win}"].min()),
                norm_bites_max=float(sub_a[f"norm_bites_{win}"].max()),
                norm_bites_t600_mean=float(sub_a["norm_bites_t600"].mean()),
                moved20_mean=float(sub_a[f"moved20_{win}"].mean()),
                moved20_min=float(sub_a[f"moved20_{win}"].min()),
                moved20_max=float(sub_a[f"moved20_{win}"].max()),
            )

    for arm in ARMS:
        sub_p = pol_per_game[pol_per_game["arm"] == arm]
        sub_s = pol_per_seed[pol_per_seed["arm"] == arm]
        arith_ce = [float(sub_s[f"cond_expl_t{t}"].mean()) for t in range(4)]
        arith_nc = float(sub_s["pol_nash_conv"].mean())
        arith_wsum = sum(G34.P_TYPE[t] * arith_ce[t] for t in range(4))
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
                    (G34.P_TYPE[2] * arith_ce[2] + G34.P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)
                ),
                "t3_share_of_nc": float((G34.P_TYPE[3] * arith_ce[3]) / max(arith_nc, FLOOR)),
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

    # Pre-registered primary verdicts (EE1, EE2, EE3) & exhaustive R1-R8 combined outcome
    ee1_res = summary["contrasts"]["w600"]["w256_shared_vs_w64_shared"]
    ee2_res = summary["cond_expl_contrasts"]["t3"]["w256_shared_vs_w64_shared"]
    ee3_res = summary["contrasts"]["w600"]["w64_vmlp_vs_w64_shared"]

    v_ee1 = verdict_ee1(ee1_res)
    v_ee2 = verdict_ee2(ee2_res)
    v_ee3 = verdict_ee3(ee3_res)

    summary["verdicts"] = dict(
        EE1=dict(
            verdict=v_ee1,
            contrast="w256_shared / w64_shared on overall w600",
            **ee1_res,
        ),
        EE2=dict(
            verdict=v_ee2,
            contrast="w256_shared / w64_shared on cond_expl(3) at t=600 (FLOOR=1e-17)",
            **ee2_res,
        ),
        EE3=dict(
            verdict=v_ee3,
            contrast="w64_vmlp / w64_shared on overall w600",
            **ee3_res,
        ),
    )
    summary["combined_outcome"] = map_combined_outcome(v_ee1, v_ee2, v_ee3)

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

    print("=" * 108)
    print(
        f"T34 TRIAL CHECK | games={manifest['game'].tolist()} | "
        f"max_decomp_err={max_derr:.3e} | max_t29_t600_err={max_t29_err:.3e} | "
        f"max_pol_vs_csv_t600_err={max_csv_err:.3e}"
    )
    print("=" * 108)
    for arm in ARMS:
        sub_r = raw[(raw["arm"] == arm) & (raw["t"].isin(W600_CKPTS))]
        w600_gm = math.exp(sub_r.groupby("train_seed")["log_level"].mean().mean())
        nb_mean = float(sub_r["norm_bites"].mean())
        cpu_arm = float(sub_r["cpu_s_arm"].iloc[0])
        sub_p = pol_df[pol_df["arm"] == arm]
        print(
            f"  {arm:12s} (p={PARAMS_PER_RUN[arm]:5d}, {cpu_arm:6.2f}s) | w600={w600_gm:.4e} | "
            f"nb={nb_mean:.3f} | drop1e3={sub_p['dropped_1e3'].mean():.4f} "
            f"(t3={sub_p['dropped_1e3_t3'].mean():.4f}) | n_t3<1e-12={int(sub_p['t3_lt_1e12'].sum())}/{len(sub_p)} "
            f"| ce(0..3)=[{sub_p['cond_expl_t0'].mean():.2e}, {sub_p['cond_expl_t1'].mean():.2e}, "
            f"{sub_p['cond_expl_t2'].mean():.2e}, {sub_p['cond_expl_t3'].mean():.2e}]"
        )


def print_report(summary: dict):
    print("=" * 108)
    print(
        f"T34 SUMMARY | stages=8 skewed P_TYPE={summary['p_type']} | passes={summary['passes']} "
        f"games_per_pass={summary['games_per_pass']} lam={summary['lam']} share={summary['share']} | "
        f"n={summary['n_games']} seeds={summary['train_seeds']} | "
        f"ckpts: w300={summary['n_ckpts_w300']}, w600={summary['n_ckpts_w600']}"
    )
    print(
        f"  Exact checks: max_decomp={summary['max_cond_expl_decomp_err']:.3e} (<=1e-12), "
        f"max_t29_t600={summary['max_t29_t600_parity_err']:.3e} (<=1e-12), "
        f"max_csv_t600={summary['max_policy_vs_csv_t600_err']:.3e} (<=1e-6), "
        f"trainer_cpu={summary['total_trainer_cpu_s']:.1f}s"
    )
    print("  Per-arm trainer CPU (s): " + ", ".join(f"{a}={summary['arm_cpu_s'][a]:.1f}s" for a in ARMS))
    print("=" * 108)

    for m in ("w600", "t600", "w300", "t300"):
        lv = summary["arm_levels"][m]
        print(f"\n--- Metric: {m} ---")
        print("  GM NC: " + "  ".join(f"{a}={lv[a]:.4e}" for a in ARMS))
        for cname, _, _ in CONTRAST_SPECS:
            r = summary["contrasts"][m][cname]
            print(
                f"  {cname:28s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, df={r['df']}, p={r['p_two_sided']:.4g})"
            )

    print("\n--- Step & Grad-Clip Diagnostics (M1 norm_bites transparency) ---")
    for arm in ARMS:
        d6 = summary["diagnostics"]["w600"][arm]
        d3 = summary["diagnostics"]["w300"][arm]
        print(
            f"  {arm:12s} (params={PARAMS_PER_RUN[arm]:5d}) | "
            f"norm_bites(w600)={d6['norm_bites_mean']:.4f} [{d6['norm_bites_min']:.4f},{d6['norm_bites_max']:.4f}] "
            f"t600={d6['norm_bites_t600_mean']:.4f} w300={d3['norm_bites_mean']:.4f} | "
            f"moved20(w600)={d6['moved20_mean']:.4f} | spread(w600)={d6['spread_mean']:.4f}"
        )

    print("\n--- Final Policies (t=600): Move Dropping, Rare-Type Floor Counts & Per-Type cond_expl(t) ---")
    for arm in ARMS:
        pdg = summary["policy_diagnostics"][arm]
        ce = pdg["gm_cond_expl"]
        ac = pdg["arith_cond_expl"]
        print(
            f"  {arm:12s} | drop1e3={pdg['dropped_1e3_mean']:.4f} (thin={pdg['dropped_1e3_thin_mean']:.4f}, "
            f"t3={pdg['dropped_1e3_t3_mean']:.4f}, mix={pdg['dropped_1e3_mixed_mean']:.4f}) "
            f"| drop1e2={pdg['dropped_1e2_mean']:.4f} | min_p={pdg['min_prob_on_lp_used_min']:.3e} "
            f"| n_t3<1e-12={pdg['n_t3_lt_1e12_seeds']}/16 (min_ce3={pdg['min_cond_expl_t3']:.3e})"
        )
        print(
            f"               | GM cond_expl: t0={ce['t0']:.3e} t1={ce['t1']:.3e} t2={ce['t2']:.3e} "
            f"t3={ce['t3']:.3e} | thin23={ce['thin23']:.3e} common01={ce['common01']:.3e} "
            f"| arith t3={ac['t3']:.3e} | thin23 share={100*ac['thin23_share_of_nc']:.1f}% "
            f"(t3={100*ac['t3_share_of_nc']:.1f}%)"
        )

    print("\n--- Per-Type cond_expl Paired Ratios (t=600, df=7) ---")
    for k in ("t3", "thin23", "common01", "t0", "t1", "t2"):
        print(f"  Subset {k}:")
        for cname, _, _ in CONTRAST_SPECS:
            r = summary["cond_expl_contrasts"][k][cname]
            print(
                f"    {cname:28s}: {r['ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                f"(wins {r['wins']}/{r['n']}, p={r['p_two_sided']:.4g})"
            )

    print("\n--- Rare-Type Sensitivity Checks (cond_expl(3): floor=1e-12, arith-seed-then-GM, arith ratio/diff) ---")
    for cname, _, _ in CONTRAST_SPECS:
        s = summary["rare_sensitivity"][cname]
        f12 = s["floor_1e12_gm"]
        la = s["arith_seed_mean_then_gm"]
        ad = s["arith_mean_diff_and_ratio"]
        print(
            f"  {cname:28s} | floor=1e-12 GM: {f12['ratio']:.3f} [{f12['ci_lo']:.3f}, {f12['ci_hi']:.3f}] "
            f"| arith-seed GM: {la['ratio']:.3f} [{la['ci_lo']:.3f}, {la['ci_hi']:.3f}] "
            f"| ratio-of-means: {ad['ratio_of_means']:.3f} (diff={ad['mean_diff']:+.3e}, p={ad['p_two_sided']:.4g})"
        )

    print("\n=== PRE-REGISTERED PRIMARY VERDICTS (df = 7, paired 95% t-CI) ===")
    for k in ("EE1", "EE2", "EE3"):
        v = summary["verdicts"][k]
        print(
            f"  {k}: {v['verdict']:22s} | {v['contrast']} = {v['ratio']:.3f} "
            f"[{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] (wins {v['wins']}/{v['n']}, p={v['p_two_sided']:.4g})"
        )
    print(f"  Combined: {summary['combined_outcome']['summary']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default="th34")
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
