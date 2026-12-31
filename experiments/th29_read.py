"""Topic T29: Pre-registered statistical reader & verifier for P2-rare & two-sided rare-threat scaling.

Reads raw outputs from F:/claude-hdd-scratch/theory/T29/{trial|main}/ and computes:
  1. Exact solvers (`plus` & `pdcfr+/guess:cur:1:0.5`, 500,000 passes, NO --stop):
     - First checkpoint where avg nc/range <= {1e-3, 1e-4, 1e-5} AND last nc/range <= 1e-4.
     - Strict censorship rule (B4): NEVER silently impute censored runs into OLS slopes!
       Report exact censorship counts per (family, algo, metric, q); any base with a censored
       q-level is excluded from OLS, and primary verdicts Z1/Z2 return "CENSORED" if n_censored > 0.
     - Exact df = 7 paired 95% t-CI (t_{0.975, 7} = 2.3646) -> Z1 (p2_rare) & Z2 (two_sided).
  2. Sampled solvers (`dcfr:2:0.5:1`, --batch nodes:200, 4 seeds, marks w1000 & w10000):
     - Both `es` (`es+even:opp/predict`) and `os` (`os:0.6+even:all/predict`).
     - Log-averaged nc/range across the 4 seeds per (family, base, q, est, mark).
     - Paired ratio R = GM(err(0.02) / err(q_max)) & log-log slope beta_samp -> Z3 (two_sided os w1000).
     - Secondary `es / os` ratio strictly labeled equal-work (`nodes`) across q.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th29_read.py --mode trial
    python experiments/th29_read.py --mode main --out-dir code/rust_mc_cfr-lab/results --prefix th29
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

import th29_games as G29  # noqa: E402

HOME = G29.HOME
FAMILIES = G29.FAMILIES
FAMILY_CONFIG = G29.FAMILY_CONFIG
EXACT_ALGOS = ("plus", "pdcfr+/guess:cur:1:0.5")
EXACT_METRICS = (
    ("1e3", "nash_conv_norm", 1e-3),
    ("1e4", "nash_conv_norm", 1e-4),
    ("1e5", "nash_conv_norm", 1e-5),
    ("last_1e4", "nash_conv_last_norm", 1e-4),
)
SAMPLED_EST_TAGS = ("es", "os")
SAMPLED_MARKS = ("w1000", "w10000")
FLOOR = 1e-17


def ols_loglog_slope(q_vals, y_vals) -> tuple[float, float]:
    """Exact OLS log-log slope beta = -cov(log q, log y) / var(log q) and R^2.
    Positive beta means y scales as q^(-beta) (larger y at smaller q).
    """
    q = np.asarray(q_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    if np.any(q <= 0.0) or np.any(y <= 0.0) or np.any(np.isnan(y)):
        raise ValueError("q_vals and y_vals must be finite and strictly positive for log-log OLS")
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
    """Exact two-sided 95% t-CI on a 1D sample (handles n < 2 gracefully)."""
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return dict(
            n=0, df=0, t_crit=math.nan, t_stat=math.nan,
            mean=math.nan, sd=math.nan, se=math.nan,
            ci_lo=math.nan, ci_hi=math.nan, p_two_sided=math.nan,
        )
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
        ratio=math.exp(lin["mean"]) if not math.isnan(lin["mean"]) else math.nan,
        ci_lo=math.exp(lin["ci_lo"]) if not math.isnan(lin["ci_lo"]) else math.nan,
        ci_hi=math.exp(lin["ci_hi"]) if not math.isnan(lin["ci_hi"]) else math.nan,
        gt_one=int(np.sum(d > 0.0)),
        lt_one=int(np.sum(d < 0.0)),
        p_two_sided=lin["p_two_sided"],
    )


def verdict_z1_z2(ci_lo: float, ci_hi: float, n_censored: int = 0) -> str:
    """Z1 / Z2: Exact pdcfr+/guess:cur:1:0.5 scaling slope beta on avg nc/range <= 1e-4."""
    if n_censored > 0:
        return "CENSORED"
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.50:
        return "QUADRATIC / STEEP SCALING"
    if ci_lo > 0.50 and ci_hi < 1.30:
        return "LINEAR / SUB-QUADRATIC"
    if ci_hi < 0.50:
        return "FLAT / NO SCALING"
    return "UNDECIDED"


def verdict_z3(ci_lo: float, ci_hi: float) -> str:
    """Z3: two_sided sampled outcome sampling ratio R_os = GM(err_os(0.02) / err_os(0.35)) at w1000."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "TRIAL_ONLY"
    if ci_lo > 1.50:
        return "TINY SHARE HURTS OS"
    if ci_hi < 0.75:
        return "TINY SHARE HELPS OS"
    if ci_lo >= 0.75 and ci_hi <= 1.50:
        return "NO STRONG OS EFFECT"
    return "UNDECIDED"


def read_exact_df(df: pd.DataFrame, manifest: dict) -> tuple[pd.DataFrame, dict]:
    """Read exact solver trajectories from DataFrame and manifest (separated for unit testing)."""
    rows = []
    for g in manifest["games"]:
        gname = g["game"]
        family = g["family"]
        for algo in EXACT_ALGOS:
            sub = df[(df["game"] == gname) & (df["algo"] == algo)].sort_values("steps")
            if sub.empty:
                raise RuntimeError(f"Missing exact rows for {gname} / {algo}")
            rec = dict(
                family=family,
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
                min_nc_last_norm=float(sub["nash_conv_last_norm"].min()),
                seconds=float(sub["seconds"].max()),
            )
            for tag, col, th in EXACT_METRICS:
                hits = sub[sub[col] <= th]
                if len(hits) > 0:
                    rec[f"passes_{tag}"] = int(hits["steps"].iloc[0])
                    rec[f"censored_{tag}"] = False
                else:
                    rec[f"passes_{tag}"] = np.nan
                    rec[f"censored_{tag}"] = True
            rows.append(rec)
    ex_df = pd.DataFrame(rows)

    summary: dict = {}
    for family in FAMILIES:
        q_levels = FAMILY_CONFIG[family]["q_levels"]
        q_max = FAMILY_CONFIG[family]["q_max"]
        q_min = FAMILY_CONFIG[family]["q_min"]
        f_df = ex_df[ex_df["family"] == family]
        fam_sum: dict = {}
        for algo in EXACT_ALGOS:
            a_df = f_df[f_df["algo"] == algo]
            algo_sum: dict = {}
            base_ids = sorted(a_df["base_idx"].unique())
            for tag, col, th in EXACT_METRICS:
                pcol = f"passes_{tag}"
                ccol = f"censored_{tag}"
                n_games = len(a_df)
                n_cens = int(a_df[ccol].sum())
                per_base_slopes: list[float] = []
                per_base_r2: list[float] = []
                log_p_min: list[float] = []
                log_p_max: list[float] = []
                complete_slopes: list[float] = []
                complete_r2: list[float] = []
                complete_log_min: list[float] = []
                complete_log_max: list[float] = []

                for b in base_ids:
                    bdf = a_df[a_df["base_idx"] == b].sort_values("q", ascending=False)
                    # Strict censorship rule: NEVER impute censored q-levels into OLS!
                    if bool(bdf[ccol].any()):
                        per_base_slopes.append(math.nan)
                        per_base_r2.append(math.nan)
                        log_p_min.append(math.nan)
                        log_p_max.append(math.nan)
                    else:
                        beta, r2 = ols_loglog_slope(bdf["q"].values, bdf[pcol].values)
                        p_min = float(bdf[np.isclose(bdf["q"], q_min)][pcol].iloc[0])
                        p_max = float(bdf[np.isclose(bdf["q"], q_max)][pcol].iloc[0])
                        per_base_slopes.append(beta)
                        per_base_r2.append(r2)
                        log_p_min.append(math.log(p_min))
                        log_p_max.append(math.log(p_max))
                        complete_slopes.append(beta)
                        complete_r2.append(r2)
                        complete_log_min.append(math.log(p_min))
                        complete_log_max.append(math.log(p_max))

                by_q = {}
                for q in q_levels:
                    qdf = a_df[np.isclose(a_df["q"], q)]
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
                    slope_ci = linear_t_ci(complete_slopes)
                    ratio_ci = paired_log_ratio_ci(complete_log_min, complete_log_max)
                    mean_r2 = float(np.mean(complete_r2)) if complete_r2 else math.nan
                else:
                    # Report uncensored-only stats separately; do NOT fabricate a full-sample OLS!
                    slope_ci = dict(
                        n=len(complete_slopes),
                        df=max(0, len(complete_slopes) - 1),
                        t_crit=math.nan,
                        t_stat=math.nan,
                        mean=math.nan,
                        sd=math.nan,
                        se=math.nan,
                        ci_lo=math.nan,
                        ci_hi=math.nan,
                        p_two_sided=math.nan,
                        censored=True,
                        uncensored_only=linear_t_ci(complete_slopes) if len(complete_slopes) > 0 else None,
                    )
                    ratio_ci = dict(
                        n=len(complete_log_min),
                        df=max(0, len(complete_log_min) - 1),
                        ratio=math.nan,
                        ci_lo=math.nan,
                        ci_hi=math.nan,
                        censored=True,
                        uncensored_only=(
                            paired_log_ratio_ci(complete_log_min, complete_log_max)
                            if len(complete_log_min) > 0
                            else None
                        ),
                    )
                    mean_r2 = math.nan

                algo_sum[tag] = dict(
                    metric_col=col,
                    threshold=th,
                    n_games=n_games,
                    n_censored=n_cens,
                    n_bases_total=len(base_ids),
                    n_bases_complete=len(complete_slopes),
                    q_min=q_min,
                    q_max=q_max,
                    slope=slope_ci,
                    ratio_qmin_over_qmax=ratio_ci,
                    mean_r2=mean_r2,
                    per_base_slopes=per_base_slopes,
                    per_base_r2=per_base_r2,
                    by_q=by_q,
                )
            fam_sum[algo] = algo_sum
        summary[family] = fam_sum

    return ex_df, summary


def read_exact(exact_csv: Path, manifest: dict) -> tuple[pd.DataFrame, dict]:
    return read_exact_df(pd.read_csv(exact_csv), manifest)


def read_sampled_df(raw: pd.DataFrame, manifest: dict) -> tuple[pd.DataFrame, dict]:
    """Read sampled solver outputs (es & os) and equal-work (nodes) es/os comparisons."""
    raw = raw.copy()
    raw["log_nc_norm"] = np.log(np.maximum(raw["nash_conv_norm"].values, FLOOR))

    agg = (
        raw.groupby(
            ["family", "base_idx", "base_seed", "q", "q_tag", "game", "est_tag", "est", "mark", "target_work"],
            as_index=False,
        )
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
    for family in FAMILIES:
        q_levels = FAMILY_CONFIG[family]["q_levels"]
        q_max = FAMILY_CONFIG[family]["q_max"]
        q_min = FAMILY_CONFIG[family]["q_min"]
        f_agg = agg[agg["family"] == family]
        fam_sum: dict = {}

        for est_tag in SAMPLED_EST_TAGS:
            e_agg = f_agg[f_agg["est_tag"] == est_tag]
            est_sum: dict = {}
            for mark in SAMPLED_MARKS:
                mdf = e_agg[e_agg["mark"] == mark]
                base_ids = sorted(mdf["base_idx"].unique())
                log_min = []
                log_max = []
                per_base_slopes = []
                per_base_r2 = []
                for b in base_ids:
                    bdf = mdf[mdf["base_idx"] == b].sort_values("q", ascending=False)
                    l_min = float(bdf[np.isclose(bdf["q"], q_min)]["log_nc_norm"].iloc[0])
                    l_max = float(bdf[np.isclose(bdf["q"], q_max)]["log_nc_norm"].iloc[0])
                    log_min.append(l_min)
                    log_max.append(l_max)
                    beta, r2 = ols_loglog_slope(bdf["q"].values, bdf["gm_nc_norm"].values)
                    per_base_slopes.append(beta)
                    per_base_r2.append(r2)

                by_q = {}
                for q in q_levels:
                    qdf = mdf[np.isclose(mdf["q"], q)]
                    by_q[f"{q:.2f}"] = dict(
                        n_bases=len(qdf),
                        gm_nc_norm=math.exp(float(np.mean(qdf["log_nc_norm"].values))),
                        min_nc_norm=float(qdf["min_nc_norm"].min()),
                        max_nc_norm=float(qdf["max_nc_norm"].max()),
                        n_zero_seeds=int(np.sum(qdf["n_seeds"] - qdf["n_nonzero"])),
                    )

                est_sum[mark] = dict(
                    q_min=q_min,
                    q_max=q_max,
                    ratio_qmin_over_qmax=paired_log_ratio_ci(log_min, log_max),
                    slope=linear_t_ci(per_base_slopes),
                    mean_r2=float(np.mean(per_base_r2)),
                    per_base_slopes=per_base_slopes,
                    per_base_r2=per_base_r2,
                    per_base_ratio_qmin_qmax=[math.exp(a - b) for a, b in zip(log_min, log_max)],
                    by_q=by_q,
                )
            fam_sum[est_tag] = est_sum

        # Secondary es / os ratio strictly labeled equal-work (nodes)
        eq_work: dict = {}
        for mark in SAMPLED_MARKS:
            es_m = f_agg[(f_agg["est_tag"] == "es") & (f_agg["mark"] == mark)].set_index(["base_idx", "q"])
            os_m = f_agg[(f_agg["est_tag"] == "os") & (f_agg["mark"] == mark)].set_index(["base_idx", "q"])
            base_ids = sorted(f_agg["base_idx"].unique())

            by_q = {}
            for q in q_levels:
                les = [float(es_m.loc[(b, q), "log_nc_norm"]) for b in base_ids]
                los = [float(os_m.loc[(b, q), "log_nc_norm"]) for b in base_ids]
                by_q[f"{q:.2f}"] = paired_log_ratio_ci(les, los)

            per_base_slope_es_os = []
            log_es_os_min = []
            log_es_os_max = []
            for b in base_ids:
                ratios_b = [
                    math.exp(float(es_m.loc[(b, q), "log_nc_norm"]) - float(os_m.loc[(b, q), "log_nc_norm"]))
                    for q in q_levels
                ]
                beta, _ = ols_loglog_slope(q_levels, ratios_b)
                per_base_slope_es_os.append(beta)
                log_es_os_min.append(
                    float(es_m.loc[(b, q_min), "log_nc_norm"]) - float(os_m.loc[(b, q_min), "log_nc_norm"])
                )
                log_es_os_max.append(
                    float(es_m.loc[(b, q_max), "log_nc_norm"]) - float(os_m.loc[(b, q_max), "log_nc_norm"])
                )

            eq_work[mark] = dict(
                comparison_basis="equal-work (nodes)",
                q_min=q_min,
                q_max=q_max,
                by_q=by_q,
                ratio_qmin_over_qmax=paired_log_ratio_ci(log_es_os_min, log_es_os_max),
                slope=linear_t_ci(per_base_slope_es_os),
                per_base_slopes=per_base_slope_es_os,
            )
        fam_sum["es_over_os_equal_work_nodes"] = eq_work
        summary[family] = fam_sum

    return agg, summary


def read_sampled(sampled_csv: Path, manifest: dict) -> tuple[pd.DataFrame, dict]:
    return read_sampled_df(pd.read_csv(sampled_csv), manifest)


def build_per_base_table(manifest: dict, ex_sum: dict, samp_sum: dict) -> pd.DataFrame:
    rows = []
    for b in manifest["bases"]:
        fam = b["family"]
        idx = int(b["base_idx"])
        rows.append(
            dict(
                family=fam,
                base_idx=idx,
                base_seed=int(b["base_seed"]),
                aux_name=b["aux_name"],
                aux_min=min(b["aux"]),
                aux_max=max(b["aux"]),
                beta_halfpdcfr_avg_1e4=ex_sum[fam]["pdcfr+/guess:cur:1:0.5"]["1e4"]["per_base_slopes"][idx],
                r2_halfpdcfr_avg_1e4=ex_sum[fam]["pdcfr+/guess:cur:1:0.5"]["1e4"]["per_base_r2"][idx],
                beta_halfpdcfr_last_1e4=ex_sum[fam]["pdcfr+/guess:cur:1:0.5"]["last_1e4"]["per_base_slopes"][idx],
                r2_halfpdcfr_last_1e4=ex_sum[fam]["pdcfr+/guess:cur:1:0.5"]["last_1e4"]["per_base_r2"][idx],
                beta_plus_avg_1e4=ex_sum[fam]["plus"]["1e4"]["per_base_slopes"][idx],
                r2_plus_avg_1e4=ex_sum[fam]["plus"]["1e4"]["per_base_r2"][idx],
                R_os_w1000=samp_sum[fam]["os"]["w1000"]["per_base_ratio_qmin_qmax"][idx],
                beta_os_w1000=samp_sum[fam]["os"]["w1000"]["per_base_slopes"][idx],
                R_os_w10000=samp_sum[fam]["os"]["w10000"]["per_base_ratio_qmin_qmax"][idx],
                beta_os_w10000=samp_sum[fam]["os"]["w10000"]["per_base_slopes"][idx],
                R_es_w1000=samp_sum[fam]["es"]["w1000"]["per_base_ratio_qmin_qmax"][idx],
                beta_es_w1000=samp_sum[fam]["es"]["w1000"]["per_base_slopes"][idx],
                R_es_w10000=samp_sum[fam]["es"]["w10000"]["per_base_ratio_qmin_qmax"][idx],
                beta_es_w10000=samp_sum[fam]["es"]["w10000"]["per_base_slopes"][idx],
                beta_es_over_os_w1000_eq_nodes=samp_sum[fam]["es_over_os_equal_work_nodes"]["w1000"]["per_base_slopes"][idx],
            )
        )
    return pd.DataFrame(rows)


def _slope_row(hyp: str, metric: str, blk: dict) -> dict:
    s = blk["slope"]
    nc = int(blk["n_censored"])
    return dict(
        hypothesis=hyp,
        metric=metric,
        n=s.get("n", 0),
        df=s.get("df", 0),
        n_censored=nc,
        estimate=s.get("mean", math.nan),
        ci_lo=s.get("ci_lo", math.nan),
        ci_hi=s.get("ci_hi", math.nan),
        p_two_sided=s.get("p_two_sided", math.nan),
        verdict=verdict_z1_z2(s.get("ci_lo", math.nan), s.get("ci_hi", math.nan), n_censored=nc),
    )


def _ratio_row(hyp: str, metric: str, r: dict, apply_z3_bars: bool = True) -> dict:
    return dict(
        hypothesis=hyp,
        metric=metric,
        n=r["n"],
        df=r["df"],
        n_censored=0,
        estimate=r["ratio"],
        ci_lo=r["ci_lo"],
        ci_hi=r["ci_hi"],
        p_two_sided=r["p_two_sided"],
        verdict=verdict_z3(r["ci_lo"], r["ci_hi"]) if apply_z3_bars else "SECONDARY",
    )


def build_verdicts(ex_sum: dict, samp_sum: dict) -> list[dict]:
    return [
        # Primary Z1, Z2, Z3
        _slope_row(
            "Z1_primary",
            "p2_rare beta_halfpdcfr+ (avg nc/range <= 1e-4, q in 0.50..0.02)",
            ex_sum["p2_rare"]["pdcfr+/guess:cur:1:0.5"]["1e4"],
        ),
        _slope_row(
            "Z2_primary",
            "two_sided beta_halfpdcfr+ (avg nc/range <= 1e-4, q in 0.35..0.02)",
            ex_sum["two_sided"]["pdcfr+/guess:cur:1:0.5"]["1e4"],
        ),
        _ratio_row(
            "Z3_primary",
            "two_sided R_os = GM(err_os(0.02)/err_os(0.35)) at work=1000",
            samp_sum["two_sided"]["os"]["w1000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=True,
        ),
        # Pre-specified structured secondary: last-strategy 1e-4 & plus avg 1e-4
        _slope_row(
            "Z1_sec_last_1e4",
            "p2_rare beta_halfpdcfr+ (last nc/range <= 1e-4, q in 0.50..0.02)",
            ex_sum["p2_rare"]["pdcfr+/guess:cur:1:0.5"]["last_1e4"],
        ),
        _slope_row(
            "Z2_sec_last_1e4",
            "two_sided beta_halfpdcfr+ (last nc/range <= 1e-4, q in 0.35..0.02)",
            ex_sum["two_sided"]["pdcfr+/guess:cur:1:0.5"]["last_1e4"],
        ),
        _slope_row(
            "Z1_sec_plus_1e4",
            "p2_rare beta_plus (avg nc/range <= 1e-4, q in 0.50..0.02)",
            ex_sum["p2_rare"]["plus"]["1e4"],
        ),
        _slope_row(
            "Z2_sec_plus_1e4",
            "two_sided beta_plus (avg nc/range <= 1e-4, q in 0.35..0.02)",
            ex_sum["two_sided"]["plus"]["1e4"],
        ),
        # Pre-specified structured secondary: sampled os & es across marks & families
        _ratio_row(
            "Z3_sec_os_w10000",
            "two_sided R_os = GM(err_os(0.02)/err_os(0.35)) at work=10000",
            samp_sum["two_sided"]["os"]["w10000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=True,
        ),
        _ratio_row(
            "Z3_sec_es_w1000",
            "two_sided R_es = GM(err_es(0.02)/err_es(0.35)) at work=1000",
            samp_sum["two_sided"]["es"]["w1000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=False,
        ),
        _ratio_row(
            "Z3_sec_es_w10000",
            "two_sided R_es = GM(err_es(0.02)/err_es(0.35)) at work=10000",
            samp_sum["two_sided"]["es"]["w10000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=False,
        ),
        _ratio_row(
            "p2_sec_os_w1000",
            "p2_rare R_os = GM(err_os(0.02)/err_os(0.50)) at work=1000",
            samp_sum["p2_rare"]["os"]["w1000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=True,
        ),
        _ratio_row(
            "p2_sec_os_w10000",
            "p2_rare R_os = GM(err_os(0.02)/err_os(0.50)) at work=10000",
            samp_sum["p2_rare"]["os"]["w10000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=True,
        ),
        _ratio_row(
            "p2_sec_es_w1000",
            "p2_rare R_es = GM(err_es(0.02)/err_es(0.50)) at work=1000",
            samp_sum["p2_rare"]["es"]["w1000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=False,
        ),
        _ratio_row(
            "p2_sec_es_w10000",
            "p2_rare R_es = GM(err_es(0.02)/err_es(0.50)) at work=10000",
            samp_sum["p2_rare"]["es"]["w10000"]["ratio_qmin_over_qmax"],
            apply_z3_bars=False,
        ),
    ]


def print_report(mode: str, manifest: dict, ex_sum: dict, samp_sum: dict, verdicts: list[dict]) -> None:
    print(
        f"\n================ T29 REPORT ({mode}, n_bases/family={manifest['n_bases_per_family']}, "
        f"n_games={manifest['n_games']}) ================"
    )

    for family in FAMILIES:
        q_levels = FAMILY_CONFIG[family]["q_levels"]
        print(f"\n--- 1. EXACT SOLVERS [{family}] (500,000 passes, NO --stop) ---")
        for algo in EXACT_ALGOS:
            for tag in ("1e3", "1e4", "1e5", "last_1e4"):
                blk = ex_sum[family][algo][tag]
                s = blk["slope"]
                r = blk["ratio_qmin_over_qmax"]
                print(
                    f"  {algo:26s} {tag:8s} | cens={blk['n_censored']:2d}/{blk['n_games']:2d} | "
                    f"beta={s.get('mean', math.nan):+.4f} [{s.get('ci_lo', math.nan):+.4f}, {s.get('ci_hi', math.nan):+.4f}] "
                    f"(R^2={blk['mean_r2']:.4f}) | P(0.02)/P({blk['q_max']:.2f})={r.get('ratio', math.nan):.2f}x"
                )
                if tag in ("1e4", "last_1e4"):
                    line = "    GM passes by q: " + " | ".join(
                        f"q={q:.2f}:{blk['by_q'][f'{q:.2f}']['gm_passes']:.1f}(c={blk['by_q'][f'{q:.2f}']['n_censored']})"
                        for q in q_levels
                    )
                    print(line)

        print(f"\n--- 2. SAMPLED SOLVERS [{family}] (dcfr:2:0.5:1, nodes:200, 4 seeds) ---")
        for est_tag in SAMPLED_EST_TAGS:
            for mark in SAMPLED_MARKS:
                m = samp_sum[family][est_tag][mark]
                r = m["ratio_qmin_over_qmax"]
                s = m["slope"]
                print(
                    f"  {est_tag:3s} {mark:6s} | R={r['ratio']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | "
                    f"beta={s['mean']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] (R^2={m['mean_r2']:.4f})"
                )
                line = "    GM nc/rng by q: " + " | ".join(
                    f"q={q:.2f}:{m['by_q'][f'{q:.2f}']['gm_nc_norm']:.3e}" for q in q_levels
                )
                print(line)

        print(f"  [Equal-work (nodes) es / os ratio — {family}]")
        for mark in SAMPLED_MARKS:
            eq = samp_sum[family]["es_over_os_equal_work_nodes"][mark]
            s = eq["slope"]
            line = f"    {mark:6s} (equal-work nodes) es/os: " + " | ".join(
                f"q={q:.2f}:{eq['by_q'][f'{q:.2f}']['ratio']:.3f}x" for q in q_levels
            )
            print(line + f" | beta={s['mean']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]")

    print("\n--- 3. PRE-REGISTERED PRIMARY & STRUCTURED SECONDARY VERDICTS ---")
    for v in verdicts:
        print(
            f"  {v['hypothesis']:18s} | cens={v['n_censored']:2d} | est={v['estimate']:+.4f} "
            f"[{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}] p={v['p_two_sided']:.4g} -> {v['verdict']}"
        )
    print()


def run_read(mode: str, home: Path = HOME, out_dir: Path | None = None, prefix: str = "th29") -> dict:
    base = home / mode
    manifest = json.loads((home / f"{mode}_manifest.json").read_text(encoding="utf-8"))
    ex_df, ex_sum = read_exact(base / "exact_raw.csv", manifest)
    samp_df, samp_sum = read_sampled(base / "sampled_raw.csv", manifest)
    per_base_df = build_per_base_table(manifest, ex_sum, samp_sum)
    verdicts = build_verdicts(ex_sum, samp_sum)
    print_report(mode, manifest, ex_sum, samp_sum, verdicts)

    summary = dict(
        topic="T29",
        mode=mode,
        binary=manifest["binary"],
        binary_commit=manifest["binary_commit"],
        binary_sha256=manifest["binary_sha256"],
        families=manifest["families"],
        n_bases_per_family=manifest["n_bases_per_family"],
        n_bases_total=manifest["n_bases_total"],
        n_games=manifest["n_games"],
        q_levels_by_family=manifest["q_levels_by_family"],
        exact=ex_sum,
        sampled=samp_sum,
        verdicts=verdicts,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        games_df = pd.read_csv(base / "manifest.csv")
        games_df.to_csv(out_dir / f"{prefix}-games.csv", index=False, lineterminator="\n")
        ex_df.to_csv(out_dir / f"{prefix}-exact.csv", index=False, lineterminator="\n")
        samp_df.to_csv(out_dir / f"{prefix}-sampled.csv", index=False, lineterminator="\n")
        per_base_df.to_csv(out_dir / f"{prefix}-per-base.csv", index=False, lineterminator="\n")
        pd.DataFrame(verdicts).to_csv(out_dir / f"{prefix}-verdicts.csv", index=False, lineterminator="\n")
        G29.atomic_write_text(out_dir / f"{prefix}-summary.json", json.dumps(summary, indent=2) + "\n")
        print(f"[read:{mode}] wrote compact results to {out_dir}/{prefix}-*.csv and {prefix}-summary.json", flush=True)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("trial", "main"), required=True)
    ap.add_argument("--home", type=Path, default=HOME)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prefix", default="th29")
    args = ap.parse_args()
    run_read(args.mode, home=args.home, out_dir=args.out_dir, prefix=args.prefix)


if __name__ == "__main__":
    main()
