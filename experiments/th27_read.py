"""Topic T27: Pre-registered statistical reader & verifier for the tiny-share scaling law
(q in {0.50, 0.20, 0.10, 0.05, 0.02} across n = 8 paired bases = 40 exact-NE games).

Reads raw outputs from F:/claude-hdd-scratch/theory/T27/{trial|main}/ and computes:
  1. Exact solvers (plus & pdcfr+/guess:cur:1:0.5): first checkpoint where average-strategy
     nash_conv / range <= 1e-4 (primary), 1e-3 & 1e-5 (secondary); per-base OLS log-log slope
     beta = -cov(log q, log passes) / var(log q) with exact df = 7 95% t-CI -> X1.
  2. Sampled solver (dcfr:2:0.5:1, es+even:opp/predict, --batch nodes:200, 4 seeds):
     log-averaged nc/range across seeds at work=1,000 (primary) & work=10,000 (secondary),
     paired ratio R_samp = GM(err(0.02) / err(0.50)) & log-log slope beta_samp -> X2.
  3. Small-network learner (const vs delayed ease, share=0.01, passes=600, 2 seeds):
     w300 (8 ckpts in (240,300]), w600 (17 ckpts in (480,600]), exact policy parity cross-check
     against th_games.Game.nash_conv / range (<= 1e-12) + dropped_1e3 / rare-action shares,
     paired E(q) = w600(ease,q)/w600(const,q), and paired interaction I_ease = GM(E(0.02)/E(0.50)) -> X3.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th27_read.py --mode trial
    python experiments/th27_read.py --mode main --out-dir code/rust_mc_cfr-lab/results --prefix th27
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
import th27_games as G27  # noqa: E402

HOME = G27.HOME
Q_LEVELS = G27.Q_LEVELS
EXACT_ALGOS = ("plus", "pdcfr+/guess:cur:1:0.5")
EXACT_THRESHOLDS = (1e-3, 1e-4, 1e-5)
PRIMARY_THRESH = 1e-4
FLOOR = 1e-17
W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)


def ols_loglog_slope(q_vals, y_vals) -> tuple[float, float]:
    """Exact OLS log-log slope beta = -cov(log q, log y) / var(log q) and R^2.
    Positive beta means y scales as q^(-beta) (larger y at smaller q).
    """
    q = np.asarray(q_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    if np.any(q <= 0.0) or np.any(y <= 0.0):
        raise ValueError("q_vals and y_vals must be strictly positive for log-log OLS")
    x = np.log(q)
    ly = np.log(y)
    xm = x - np.mean(x)
    ym = ly - np.mean(ly)
    sxx = float(np.sum(xm * xm))
    syy = float(np.sum(ym * ym))
    sxy = float(np.sum(xm * ym))
    beta = -sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0.0 else 1.0
    return float(beta), float(r2)


def linear_t_ci(vals) -> dict:
    """Exact two-sided 95% t-CI on a 1D sample (handles n = 1 gracefully for trial mode)."""
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return dict(
            n=n, df=0, t_crit=math.nan, t_stat=math.nan,
            mean=mean, sd=math.nan, se=math.nan,
            ci_lo=math.nan, ci_hi=math.nan, p_two_sided=math.nan,
        )
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    lo = mean - t_crit * se
    hi = mean + t_crit * se
    if se > 0.0:
        t_stat = mean / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    else:
        t_stat = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        p_val = 0.0 if mean != 0.0 else 1.0
    return dict(
        n=n, df=df, t_crit=t_crit, t_stat=t_stat,
        mean=mean, sd=sd, se=se, ci_lo=lo, ci_hi=hi, p_two_sided=p_val,
    )


def paired_log_ratio_ci(log_num, log_den) -> dict:
    """Exact paired 95% t-CI on log(num / den), reported on ratio scale."""
    d = np.asarray(log_num, dtype=float) - np.asarray(log_den, dtype=float)
    lin = linear_t_ci(d)
    return dict(
        n=lin["n"],
        df=lin["df"],
        t_crit=lin["t_crit"],
        t_stat=lin["t_stat"],
        log_mean=lin["mean"],
        log_sd=lin["sd"],
        log_se=lin["se"],
        ratio=math.exp(lin["mean"]),
        ci_lo=math.exp(lin["ci_lo"]) if not math.isnan(lin["ci_lo"]) else math.nan,
        ci_hi=math.exp(lin["ci_hi"]) if not math.isnan(lin["ci_hi"]) else math.nan,
        gt_one=int(np.sum(d > 0.0)),
        lt_one=int(np.sum(d < 0.0)),
        p_two_sided=lin["p_two_sided"],
    )


def verdict_x1(ci_lo: float, ci_hi: float) -> str:
    """X1: Exact CFR+ (plus) scaling slope beta_plus on passes-to-(avg nc/range <= 1e-4)."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.50:
        return "QUADRATIC / STEEP SCALING"
    if ci_lo > 0.50 and ci_hi < 1.30:
        return "LINEAR / SUB-QUADRATIC"
    if ci_hi < 0.50:
        return "FLAT / NO SCALING"
    return "UNDECIDED"


def verdict_x2(ci_lo: float, ci_hi: float) -> str:
    """X2: Sampled DCFR ratio R_samp = GM(err(0.02) / err(0.50)) at work = 1,000."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.50:
        return "TINY SHARE HURTS SAMPLED"
    if ci_hi < 0.75:
        return "TINY SHARE HELPS SAMPLED"
    if ci_lo >= 0.75 and ci_hi <= 1.50:
        return "NO STRONG SAMPLED EFFECT"
    return "UNDECIDED"


def verdict_x3(ci_lo: float, ci_hi: float) -> str:
    """X3: Learner pull-easing interaction I_ease = GM(E(0.02) / E(0.50)) on w600."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.25:
        return "TINY SHARE AMPLIFIES EASING HARM"
    if ci_hi < 0.80:
        return "TINY SHARE HELPS EASING"
    return "UNDECIDED"


def read_exact(exact_csv: Path, manifest: dict) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(exact_csv)
    rows = []
    for g in manifest["games"]:
        gname = g["game"]
        for algo in EXACT_ALGOS:
            sub = df[(df["game"] == gname) & (df["algo"] == algo)].sort_values("steps")
            if sub.empty:
                raise RuntimeError(f"Missing exact rows for {gname} / {algo}")
            rec = dict(
                base_idx=int(g["base_idx"]),
                base_seed=int(g["base_seed"]),
                q=float(g["q"]),
                q_tag=g["q_tag"],
                game=gname,
                algo=algo,
                max_steps=int(sub["steps"].max()),
                final_nc_norm=float(sub["nash_conv_norm"].iloc[-1]),
                final_nc_last_norm=float(sub["nash_conv_last_norm"].iloc[-1]),
                min_nc_norm=float(sub["nash_conv_norm"].min()),
                seconds=float(sub["seconds"].max()),
            )
            for th in EXACT_THRESHOLDS:
                tag = f"{th:.0e}".replace("1e-0", "1e")
                hits = sub[sub["nash_conv_norm"] <= th]
                if len(hits) > 0:
                    rec[f"passes_{tag}"] = int(hits["steps"].iloc[0])
                    rec[f"censored_{tag}"] = False
                else:
                    rec[f"passes_{tag}"] = np.nan
                    rec[f"censored_{tag}"] = True
            rows.append(rec)
    ex_df = pd.DataFrame(rows)

    summary: dict = {}
    for algo in EXACT_ALGOS:
        a_df = ex_df[ex_df["algo"] == algo]
        algo_summary: dict = {}
        for th in EXACT_THRESHOLDS:
            tag = f"{th:.0e}".replace("1e-0", "1e")
            pcol = f"passes_{tag}"
            ccol = f"censored_{tag}"
            n_cens = int(a_df[ccol].sum())
            per_base_slopes = []
            per_base_r2 = []
            log_p02 = []
            log_p50 = []
            base_ids = sorted(a_df["base_idx"].unique())
            for b in base_ids:
                bdf = a_df[a_df["base_idx"] == b].sort_values("q", ascending=False)
                if bdf[ccol].any():
                    per_base_slopes.append(math.nan)
                    per_base_r2.append(math.nan)
                    log_p02.append(math.nan)
                    log_p50.append(math.nan)
                else:
                    beta, r2 = ols_loglog_slope(bdf["q"].values, bdf[pcol].values)
                    per_base_slopes.append(beta)
                    per_base_r2.append(r2)
                    p02 = float(bdf[bdf["q"] == 0.02][pcol].iloc[0])
                    p50 = float(bdf[bdf["q"] == 0.50][pcol].iloc[0])
                    log_p02.append(math.log(p02))
                    log_p50.append(math.log(p50))

            by_q = {}
            for q in Q_LEVELS:
                qdf = a_df[a_df["q"] == q]
                qcens = int(qdf[ccol].sum())
                valid = qdf[~qdf[ccol]][pcol].values
                gm = math.exp(float(np.mean(np.log(valid)))) if len(valid) > 0 else math.nan
                by_q[f"{q:.2f}"] = dict(
                    n=len(qdf),
                    n_censored=qcens,
                    gm_passes=gm,
                    min_passes=float(np.min(valid)) if len(valid) > 0 else math.nan,
                    max_passes=float(np.max(valid)) if len(valid) > 0 else math.nan,
                )

            if n_cens == 0:
                slope_ci = linear_t_ci(per_base_slopes)
                ratio_ci = paired_log_ratio_ci(log_p02, log_p50)
                mean_r2 = float(np.mean(per_base_r2))
            else:
                slope_ci = linear_t_ci([x for x in per_base_slopes if not math.isnan(x)]) if any(not math.isnan(x) for x in per_base_slopes) else dict(mean=math.nan, ci_lo=math.nan, ci_hi=math.nan)
                ratio_ci = dict(ratio=math.nan, ci_lo=math.nan, ci_hi=math.nan)
                mean_r2 = math.nan

            algo_summary[tag] = dict(
                threshold=th,
                n_censored=n_cens,
                slope=slope_ci,
                ratio_02_over_50=ratio_ci,
                mean_r2=mean_r2,
                per_base_slopes=per_base_slopes,
                per_base_r2=per_base_r2,
                by_q=by_q,
            )
        summary[algo] = algo_summary

    return ex_df, summary


def read_sampled(sampled_csv: Path, manifest: dict) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(sampled_csv)
    raw["log_nc_norm"] = np.log(np.maximum(raw["nash_conv_norm"].values, FLOOR))

    agg = (
        raw.groupby(["base_idx", "base_seed", "q", "q_tag", "game", "mark", "target_work"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            n_nonzero=("nash_conv", lambda s: int(np.sum(s > 0.0))),
            log_nc_norm=("log_nc_norm", "mean"),
            min_nc_norm=("nash_conv_norm", "min"),
            max_nc_norm=("nash_conv_norm", "max"),
            mean_work=("work", "mean"),
            mean_steps=("steps", "mean"),
        )
    )
    agg["gm_nc_norm"] = np.exp(agg["log_nc_norm"])

    summary: dict = {}
    for mark in ("w1000", "w10000"):
        mdf = agg[agg["mark"] == mark]
        base_ids = sorted(mdf["base_idx"].unique())
        log_02 = []
        log_50 = []
        per_base_slopes = []
        per_base_r2 = []
        for b in base_ids:
            bdf = mdf[mdf["base_idx"] == b].sort_values("q", ascending=False)
            l02 = float(bdf[bdf["q"] == 0.02]["log_nc_norm"].iloc[0])
            l50 = float(bdf[bdf["q"] == 0.50]["log_nc_norm"].iloc[0])
            log_02.append(l02)
            log_50.append(l50)
            beta, r2 = ols_loglog_slope(bdf["q"].values, bdf["gm_nc_norm"].values)
            per_base_slopes.append(beta)
            per_base_r2.append(r2)

        by_q = {}
        for q in Q_LEVELS:
            qdf = mdf[mdf["q"] == q]
            by_q[f"{q:.2f}"] = dict(
                n_bases=len(qdf),
                gm_nc_norm=math.exp(float(np.mean(qdf["log_nc_norm"].values))),
                min_nc_norm=float(qdf["min_nc_norm"].min()),
                max_nc_norm=float(qdf["max_nc_norm"].max()),
                n_zero_seeds=int(np.sum(qdf["n_seeds"] - qdf["n_nonzero"])),
            )

        summary[mark] = dict(
            ratio_02_over_50=paired_log_ratio_ci(log_02, log_50),
            slope=linear_t_ci(per_base_slopes),
            mean_r2=float(np.mean(per_base_r2)),
            per_base_slopes=per_base_slopes,
            per_base_r2=per_base_r2,
            per_base_ratio_02_50=[math.exp(a - b) for a, b in zip(log_02, log_50)],
            by_q=by_q,
        )

    return agg, summary


def read_learner(learner_dir: Path, manifest: dict) -> tuple[pd.DataFrame, dict]:
    base_params_map = {int(b["base_seed"]): b for b in manifest["bases"]}
    all_raw = []
    pol_rows = []
    max_parity_err = 0.0
    max_t300_const_vs_ease_diff = 0.0

    for g in manifest["games"]:
        gname = g["game"]
        bseed = int(g["base_seed"])
        q = float(g["q"])
        csv_path = learner_dir / f"{gname}.csv"
        pol_path = learner_dir / f"{gname}_policies.json"
        if not csv_path.exists() or not pol_path.exists():
            raise FileNotFoundError(f"Missing learner output for {gname} in {learner_dir}")
        df_g = pd.read_csv(csv_path)
        all_raw.append(df_g)

        payload = json.loads(pol_path.read_text(encoding="utf-8"))
        bp = base_params_map[bseed]
        g_th = G27.build_th_game(bp, q, name=gname)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-14

        # Cross-verify const vs ease at t=300 (must match bit-for-bit before easing starts at t=301)
        for s_str in payload["arms"]["const"]["seeds"]:
            p_c300 = np.asarray(payload["arms"]["const"]["seeds"][s_str]["ckpts"]["300"], dtype=float)
            p_e300 = np.asarray(payload["arms"]["ease"]["seeds"][s_str]["ckpts"]["300"], dtype=float)
            max_t300_const_vs_ease_diff = max(max_t300_const_vs_ease_diff, float(np.max(np.abs(p_c300 - p_e300))))

        for arm in ("const", "ease"):
            for s_str, sdata in payload["arms"][arm]["seeds"].items():
                tseed = int(s_str)
                nc_by_ck = {}
                for ck in (300, 600):
                    ck_s = str(ck)
                    pol_t29 = sdata["ckpts"][ck_s]
                    sig_th = G27.map_t29_to_th_sigma(g_th, pol_t29)
                    th_nc = float(g_th.nash_conv(g_th.plans(sig_th)) / g_th.range)
                    t29_nc = float(sdata["t29_nc"][ck_s])
                    err = abs(th_nc - t29_nc)
                    max_parity_err = max(max_parity_err, err)
                    if err > 1e-12:
                        raise AssertionError(
                            f"Policy NashConv mismatch on {gname}/{arm}/{tseed} t={ck}: "
                            f"th={th_nc:.15e}, t29={t29_nc:.15e}, diff={err:.3e}"
                        )
                    nc_by_ck[ck] = th_nc
                    if ck == 600:
                        dm = G27.dropped_metrics(g_th, sol, sig_th, bp)
                pol_rows.append(
                    dict(
                        base_idx=int(g["base_idx"]),
                        base_seed=bseed,
                        q=q,
                        q_tag=g["q_tag"],
                        game=gname,
                        arm=arm,
                        train_seed=tseed,
                        nc_t300=nc_by_ck[300],
                        nc_t600=nc_by_ck[600],
                        **dm,
                    )
                )

    assert max_t300_const_vs_ease_diff <= 1e-12, (
        f"const and ease diverged before t=301! max_diff={max_t300_const_vs_ease_diff:.3e}"
    )

    raw = pd.concat(all_raw, ignore_index=True)
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float).values, FLOOR))

    def agg_win(t_set: tuple[int, ...], col: str) -> pd.DataFrame:
        sub = raw[raw["t"].isin(t_set)]
        g_seed = (
            sub.groupby(["base_idx", "base_seed", "q", "q_tag", "game", "arm", "train_seed"], as_index=False)
            .agg(**{f"log_{col}": ("log_level", "mean"), f"n_{col}": ("t", "count")})
        )
        assert (g_seed[f"n_{col}"] == len(t_set)).all(), f"Unexpected checkpoint count in {col}"
        return g_seed

    w300_s = agg_win(W300_CKPTS, "w300")
    w600_s = agg_win(W600_CKPTS, "w600")
    pol_df = pd.DataFrame(pol_rows)

    merged_s = w300_s.merge(
        w600_s, on=["base_idx", "base_seed", "q", "q_tag", "game", "arm", "train_seed"]
    ).merge(
        pol_df, on=["base_idx", "base_seed", "q", "q_tag", "game", "arm", "train_seed"]
    )

    # Average log_w300, log_w600, and dropped metrics across the 2 training seeds per (base, q, arm)
    per_game = (
        merged_s.groupby(["base_idx", "base_seed", "q", "q_tag", "game", "arm"], as_index=False)
        .agg(
            n_seeds=("train_seed", "count"),
            log_w300=("log_w300", "mean"),
            log_w600=("log_w600", "mean"),
            nc_t300=("nc_t300", lambda s: math.exp(float(np.mean(np.log(np.maximum(s, FLOOR)))))),
            nc_t600=("nc_t600", lambda s: math.exp(float(np.mean(np.log(np.maximum(s, FLOOR)))))),
            dropped_1e3=("dropped_1e3", "mean"),
            dropped_1e2=("dropped_1e2", "mean"),
            dropped_1e3_p1_rare=("dropped_1e3_p1_rare", "mean"),
            dropped_1e2_p1_rare=("dropped_1e2_p1_rare", "mean"),
            min_prob_all=("min_prob_all", "min"),
            min_prob_p1_rare=("min_prob_p1_rare", "min"),
            mean_prob_p1_rare=("mean_prob_p1_rare", "mean"),
        )
    )
    per_game["w300"] = np.exp(per_game["log_w300"])
    per_game["w600"] = np.exp(per_game["log_w600"])

    # Compute paired E(q) = w600(ease, q) / w600(const, q) per (base, q)
    piv = per_game.pivot(index=["base_idx", "base_seed", "q", "q_tag", "game"], columns="arm", values=["log_w300", "log_w600", "dropped_1e3", "dropped_1e3_p1_rare", "min_prob_p1_rare", "mean_prob_p1_rare"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    piv["w300_const"] = np.exp(piv["log_w300_const"])
    piv["w300_ease"] = np.exp(piv["log_w300_ease"])
    piv["w600_const"] = np.exp(piv["log_w600_const"])
    piv["w600_ease"] = np.exp(piv["log_w600_ease"])
    piv["log_E"] = piv["log_w600_ease"] - piv["log_w600_const"]
    piv["E_ratio"] = np.exp(piv["log_E"])

    # Verify w300(ease) == w300(const) identically (pre-easing parity)
    max_w300_diff = float(np.max(np.abs(piv["log_w300_ease"].values - piv["log_w300_const"].values)))
    assert max_w300_diff <= 1e-12, f"w300 const vs ease mismatch: {max_w300_diff:.3e}"

    base_ids = sorted(piv["base_idx"].unique())
    log_E_02 = []
    log_E_50 = []
    slopes_const = []
    slopes_ease = []
    slopes_E = []
    for b in base_ids:
        bdf = piv[piv["base_idx"] == b].sort_values("q", ascending=False)
        log_E_02.append(float(bdf[bdf["q"] == 0.02]["log_E"].iloc[0]))
        log_E_50.append(float(bdf[bdf["q"] == 0.50]["log_E"].iloc[0]))
        bc, _ = ols_loglog_slope(bdf["q"].values, bdf["w600_const"].values)
        be, _ = ols_loglog_slope(bdf["q"].values, bdf["w600_ease"].values)
        bE, _ = ols_loglog_slope(bdf["q"].values, bdf["E_ratio"].values)
        slopes_const.append(bc)
        slopes_ease.append(be)
        slopes_E.append(bE)

    by_q = {}
    for q in Q_LEVELS:
        qdf = piv[piv["q"] == q]
        by_q[f"{q:.2f}"] = dict(
            n_bases=len(qdf),
            gm_w300=math.exp(float(np.mean(qdf["log_w300_const"].values))),
            gm_w600_const=math.exp(float(np.mean(qdf["log_w600_const"].values))),
            gm_w600_ease=math.exp(float(np.mean(qdf["log_w600_ease"].values))),
            E_ci=paired_log_ratio_ci(qdf["log_w600_ease"].values, qdf["log_w600_const"].values),
            dropped_1e3_const=float(qdf["dropped_1e3_const"].mean()),
            dropped_1e3_ease=float(qdf["dropped_1e3_ease"].mean()),
            dropped_1e3_p1_rare_const=float(qdf["dropped_1e3_p1_rare_const"].mean()),
            dropped_1e3_p1_rare_ease=float(qdf["dropped_1e3_p1_rare_ease"].mean()),
            mean_prob_p1_rare_const=float(qdf["mean_prob_p1_rare_const"].mean()),
            mean_prob_p1_rare_ease=float(qdf["mean_prob_p1_rare_ease"].mean()),
            min_prob_p1_rare_const=float(qdf["min_prob_p1_rare_const"].min()),
            min_prob_p1_rare_ease=float(qdf["min_prob_p1_rare_ease"].min()),
        )

    summary = dict(
        max_policy_parity_err=max_parity_err,
        max_t300_const_vs_ease_diff=max_t300_const_vs_ease_diff,
        max_w300_const_vs_ease_diff=max_w300_diff,
        I_ease=paired_log_ratio_ci(log_E_02, log_E_50),
        slope_w600_const=linear_t_ci(slopes_const),
        slope_w600_ease=linear_t_ci(slopes_ease),
        slope_E=linear_t_ci(slopes_E),
        per_base_I_ease=[math.exp(a - b) for a, b in zip(log_E_02, log_E_50)],
        per_base_slope_const=slopes_const,
        per_base_slope_ease=slopes_ease,
        per_base_slope_E=slopes_E,
        by_q=by_q,
    )
    return piv, summary


def build_per_base_table(manifest: dict, ex_sum: dict, samp_sum: dict, lrn_sum: dict) -> pd.DataFrame:
    rows = []
    for idx, b in enumerate(manifest["bases"]):
        rows.append(
            dict(
                base_idx=idx,
                base_seed=int(b["base_seed"]),
                q2_min=min(b["q2"]),
                q2_max=max(b["q2"]),
                beta_plus_1e4=ex_sum["plus"]["1e4"]["per_base_slopes"][idx],
                r2_plus_1e4=ex_sum["plus"]["1e4"]["per_base_r2"][idx],
                beta_halfpdcfr_1e4=ex_sum["pdcfr+/guess:cur:1:0.5"]["1e4"]["per_base_slopes"][idx],
                r2_halfpdcfr_1e4=ex_sum["pdcfr+/guess:cur:1:0.5"]["1e4"]["per_base_r2"][idx],
                R_samp_w1000=samp_sum["w1000"]["per_base_ratio_02_50"][idx],
                beta_samp_w1000=samp_sum["w1000"]["per_base_slopes"][idx],
                R_samp_w10000=samp_sum["w10000"]["per_base_ratio_02_50"][idx],
                beta_samp_w10000=samp_sum["w10000"]["per_base_slopes"][idx],
                I_ease_w600=lrn_sum["per_base_I_ease"][idx],
                beta_learner_const=lrn_sum["per_base_slope_const"][idx],
                beta_learner_ease=lrn_sum["per_base_slope_ease"][idx],
                beta_learner_E=lrn_sum["per_base_slope_E"][idx],
            )
        )
    return pd.DataFrame(rows)


def build_verdicts(ex_sum: dict, samp_sum: dict, lrn_sum: dict) -> list[dict]:
    s_plus = ex_sum["plus"]["1e4"]["slope"]
    s_pd = ex_sum["pdcfr+/guess:cur:1:0.5"]["1e4"]["slope"]
    r_w1k = samp_sum["w1000"]["ratio_02_over_50"]
    r_w10k = samp_sum["w10000"]["ratio_02_over_50"]
    i_ease = lrn_sum["I_ease"]

    return [
        dict(
            hypothesis="X1_primary",
            metric="beta_plus (avg nc/range <= 1e-4)",
            n=s_plus.get("n", 0),
            df=s_plus.get("df", 0),
            estimate=s_plus.get("mean", math.nan),
            ci_lo=s_plus.get("ci_lo", math.nan),
            ci_hi=s_plus.get("ci_hi", math.nan),
            p_two_sided=s_plus.get("p_two_sided", math.nan),
            verdict=verdict_x1(s_plus.get("ci_lo", math.nan), s_plus.get("ci_hi", math.nan)),
        ),
        dict(
            hypothesis="X1_parallel_halfpdcfr+",
            metric="beta_halfpdcfr+ (avg nc/range <= 1e-4)",
            n=s_pd.get("n", 0),
            df=s_pd.get("df", 0),
            estimate=s_pd.get("mean", math.nan),
            ci_lo=s_pd.get("ci_lo", math.nan),
            ci_hi=s_pd.get("ci_hi", math.nan),
            p_two_sided=s_pd.get("p_two_sided", math.nan),
            verdict=verdict_x1(s_pd.get("ci_lo", math.nan), s_pd.get("ci_hi", math.nan)),
        ),
        dict(
            hypothesis="X2_primary",
            metric="R_samp = GM(err(0.02)/err(0.50)) at work=1000",
            n=r_w1k["n"],
            df=r_w1k["df"],
            estimate=r_w1k["ratio"],
            ci_lo=r_w1k["ci_lo"],
            ci_hi=r_w1k["ci_hi"],
            p_two_sided=r_w1k["p_two_sided"],
            verdict=verdict_x2(r_w1k["ci_lo"], r_w1k["ci_hi"]),
        ),
        dict(
            hypothesis="X2_secondary_w10000",
            metric="R_samp = GM(err(0.02)/err(0.50)) at work=10000",
            n=r_w10k["n"],
            df=r_w10k["df"],
            estimate=r_w10k["ratio"],
            ci_lo=r_w10k["ci_lo"],
            ci_hi=r_w10k["ci_hi"],
            p_two_sided=r_w10k["p_two_sided"],
            verdict=verdict_x2(r_w10k["ci_lo"], r_w10k["ci_hi"]),
        ),
        dict(
            hypothesis="X3_primary",
            metric="I_ease = GM(E(0.02)/E(0.50)) on w600",
            n=i_ease["n"],
            df=i_ease["df"],
            estimate=i_ease["ratio"],
            ci_lo=i_ease["ci_lo"],
            ci_hi=i_ease["ci_hi"],
            p_two_sided=i_ease["p_two_sided"],
            verdict=verdict_x3(i_ease["ci_lo"], i_ease["ci_hi"]),
        ),
    ]


def print_report(mode: str, manifest: dict, ex_sum: dict, samp_sum: dict, lrn_sum: dict, verdicts: list[dict]) -> None:
    print(f"\n================ T27 REPORT ({mode}, n_bases={manifest['n_bases']}, n_games={manifest['n_games']}) ================")
    print("\n--- 1. EXACT SOLVERS (avg nc/range <= 1e-4) ---")
    for algo in EXACT_ALGOS:
        a = ex_sum[algo]["1e4"]
        s = a["slope"]
        r = a["ratio_02_over_50"]
        print(
            f"  {algo:26s} | censored={a['n_censored']} | "
            f"beta={s.get('mean', math.nan):.4f} [{s.get('ci_lo', math.nan):.4f}, {s.get('ci_hi', math.nan):.4f}] "
            f"(R^2={a['mean_r2']:.4f}) | P(0.02)/P(0.50)={r.get('ratio', math.nan):.2f}x"
        )
        line = "    GM passes by q: " + " | ".join(
            f"q={q:.2f}:{a['by_q'][f'{q:.2f}']['gm_passes']:.1f}" for q in Q_LEVELS
        )
        print(line)

    print("\n--- 2. SAMPLED SOLVER (dcfr:2:0.5:1, es+even:opp/predict, nodes:200) ---")
    for mark in ("w1000", "w10000"):
        m = samp_sum[mark]
        r = m["ratio_02_over_50"]
        s = m["slope"]
        print(
            f"  {mark:6s} | R_samp={r['ratio']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | "
            f"beta_samp={s['mean']:.4f} [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] (R^2={m['mean_r2']:.4f})"
        )
        line = "    GM nc/rng by q: " + " | ".join(
            f"q={q:.2f}:{m['by_q'][f'{q:.2f}']['gm_nc_norm']:.3e}" for q in Q_LEVELS
        )
        print(line)

    print("\n--- 3. SMALL-NETWORK LEARNER (const vs ease, share=0.01, passes=600) ---")
    ie = lrn_sum["I_ease"]
    print(
        f"  I_ease = {ie['ratio']:.4f} [{ie['ci_lo']:.4f}, {ie['ci_hi']:.4f}] | "
        f"policy parity max_err={lrn_sum['max_policy_parity_err']:.2e} | "
        f"t300 parity={lrn_sum['max_t300_const_vs_ease_diff']:.2e}"
    )
    print(
        f"  slopes: beta_const={lrn_sum['slope_w600_const']['mean']:.4f} "
        f"[{lrn_sum['slope_w600_const']['ci_lo']:.4f}, {lrn_sum['slope_w600_const']['ci_hi']:.4f}] | "
        f"beta_ease={lrn_sum['slope_w600_ease']['mean']:.4f} "
        f"[{lrn_sum['slope_w600_ease']['ci_lo']:.4f}, {lrn_sum['slope_w600_ease']['ci_hi']:.4f}] | "
        f"beta_E={lrn_sum['slope_E']['mean']:.4f} "
        f"[{lrn_sum['slope_E']['ci_lo']:.4f}, {lrn_sum['slope_E']['ci_hi']:.4f}]"
    )
    for q in Q_LEVELS:
        bq = lrn_sum["by_q"][f"{q:.2f}"]
        ec = bq["E_ci"]
        print(
            f"    q={q:.2f} | w300={bq['gm_w300']:.3e} | w600 const={bq['gm_w600_const']:.3e} "
            f"ease={bq['gm_w600_ease']:.3e} | E(q)={ec['ratio']:.4f} [{ec['ci_lo']:.4f}, {ec['ci_hi']:.4f}] | "
            f"drop1e3(rare) c={bq['dropped_1e3_p1_rare_const']:.2f} e={bq['dropped_1e3_p1_rare_ease']:.2f} | "
            f"mean_p1_rare c={bq['mean_prob_p1_rare_const']:.4f} e={bq['mean_prob_p1_rare_ease']:.4f}"
        )

    print("\n--- 4. PRE-REGISTERED VERDICTS ---")
    for v in verdicts:
        print(
            f"  {v['hypothesis']:22s} | est={v['estimate']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}] "
            f"p={v['p_two_sided']:.4g} -> {v['verdict']}"
        )
    print()


def run_read(mode: str, home: Path = HOME, out_dir: Path | None = None, prefix: str = "th27") -> dict:
    base = home / mode
    manifest = json.loads((home / f"{mode}_manifest.json").read_text(encoding="utf-8"))
    ex_df, ex_sum = read_exact(base / "exact_raw.csv", manifest)
    samp_df, samp_sum = read_sampled(base / "sampled_raw.csv", manifest)
    lrn_df, lrn_sum = read_learner(base / "learner", manifest)
    per_base_df = build_per_base_table(manifest, ex_sum, samp_sum, lrn_sum)
    verdicts = build_verdicts(ex_sum, samp_sum, lrn_sum)
    print_report(mode, manifest, ex_sum, samp_sum, lrn_sum, verdicts)

    summary = dict(
        topic="T27",
        mode=mode,
        binary=manifest["binary"],
        binary_commit=manifest["binary_commit"],
        binary_sha256=manifest["binary_sha256"],
        n_bases=manifest["n_bases"],
        n_games=manifest["n_games"],
        q_levels=manifest["q_levels"],
        exact=ex_sum,
        sampled=samp_sum,
        learner=lrn_sum,
        verdicts=verdicts,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        games_df = pd.read_csv(base / "manifest.csv")
        games_df.to_csv(out_dir / f"{prefix}-games.csv", index=False, lineterminator="\n")
        ex_df.to_csv(out_dir / f"{prefix}-exact.csv", index=False, lineterminator="\n")
        samp_df.to_csv(out_dir / f"{prefix}-sampled.csv", index=False, lineterminator="\n")
        lrn_df.to_csv(out_dir / f"{prefix}-learner.csv", index=False, lineterminator="\n")
        per_base_df.to_csv(out_dir / f"{prefix}-per-base.csv", index=False, lineterminator="\n")
        pd.DataFrame(verdicts).to_csv(out_dir / f"{prefix}-verdicts.csv", index=False, lineterminator="\n")
        G27.atomic_write_text(out_dir / f"{prefix}-summary.json", json.dumps(summary, indent=2) + "\n")
        print(f"[read:{mode}] wrote compact results to {out_dir}/{prefix}-*.csv and {prefix}-summary.json", flush=True)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("trial", "main"), required=True)
    ap.add_argument("--home", type=Path, default=HOME)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prefix", default="th27")
    args = ap.parse_args()
    run_read(args.mode, home=args.home, out_dir=args.out_dir, prefix=args.prefix)


if __name__ == "__main__":
    main()
