"""Topic T15 reader: Pre-registered verdicts (W1 per-contrast, W2) with exact >=95% CIs & contingency tables.

Implements all T15 + pre-run-review methodology guarantees:
  1. Exact >=95% symmetric order-statistic binomial CI for the median (using
     exact integer math.comb; unit-tested coverage >= 0.95 for all n in 6..72),
     with 10,000-resample bootstrap 95% CI alongside.
  2. Exact Clopper-Pearson 95% CI for W2 jump prevalence (d_box(half_r0, half_sym_1e-8) > 0.05).
  3. Critic Fix W1: judges dcfr_r0 - cfrplus_r0 and lcfr_r0 - cfrplus_r0 SEPARATELY
     on T5's exact normalized surplus across valid (2 seats x 3 weak opponents) cells
     (denom > 1e-6 * range), reporting skipped near-optimal cell counts and sensitivities
     (strict denom > 1e-2 * range, pooled-seat ratio, per-opponent, strict conv tol).
  4. Critic Fix T15-B (W2): reports exact 2x2 jump (>0.05) x tie contingency tables for
     both zero_m1 and top_tie (plus pos_top_tie, any_tie, p0/p1 splits) with exact Fisher p-values,
     and scaling/continuity across S_0 in {1e-8, 1e-6, 1e-4} * range.
  5. Strictly separates non-convergence (e_avg > 1e-3) from selection/welfare.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import beta, fisher_exact

RESULTS = Path(__file__).resolve().parent.parent / "results"

ARM_ORDER = [
    "cfrplus_r0",
    "half_r0",
    "dcfr_r0",
    "lcfr_r0",
    "half_sym_1e-8",
    "half_sym_1e-6",
    "half_sym_1e-4",
]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(val: str) -> float:
    try:
        return float(val)
    except Exception:
        return math.nan


def median_ci_exact(
    values: list[float],
    alpha: float = 0.05,
) -> tuple[float, float, float, float, int, int]:
    """Exact distribution-free symmetric order-statistic >= (1 - alpha) CI for the median.

    Returns (median, lo, hi, exact_coverage, lo_idx_0based, hi_idx_0based).
    """
    arr = np.sort(np.array([v for v in values if not math.isnan(v)], dtype=float))
    n = len(arr)
    if n == 0:
        return math.nan, math.nan, math.nan, 0.0, -1, -1
    med = float(np.median(arr))
    if n == 1:
        return med, float(arr[0]), float(arr[0]), 0.0, 0, 0

    denom = float(1 << n)
    best_k = 0
    best_cov = 1.0 - 2.0 / denom
    cum = 0
    for k in range(0, (n - 1) // 2 + 1):
        cum += math.comb(n, k)
        cov = 1.0 - 2.0 * (cum / denom)
        if cov >= 1.0 - alpha:
            best_k = k
            best_cov = cov
        else:
            break
    hi_idx = n - 1 - best_k
    return med, float(arr[best_k]), float(arr[hi_idx]), float(best_cov), best_k, hi_idx


def bootstrap_median_ci(
    values: list[float],
    n_boot: int = 10000,
    seed: int = 15_2026,
) -> tuple[float, float]:
    arr = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def clopper_pearson_ci(
    k: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Exact Clopper-Pearson (1 - alpha) confidence interval for binomial proportion k / n.

    Returns (p_hat, lo, hi).
    """
    if n <= 0:
        return math.nan, math.nan, math.nan
    if k < 0 or k > n:
        raise ValueError(f"invalid k={k} for n={n}")
    p_hat = k / n
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return p_hat, lo, hi


def verdict_w1(ci_lo: float, ci_hi: float, nonconv_frac: float, cov: float = 1.0) -> str:
    """W1 (per-contrast):
      - DIFFERS (>=2%):    cov >= 0.95 & nonconv_frac < 0.20 & 95% CI wholly outside [-0.02, +0.02]
      - EQUIVALENT (<=1%): cov >= 0.95 & nonconv_frac < 0.20 & 95% CI wholly inside [-0.01, +0.01]
      - UNDECIDED:         else or nonconv_frac >= 0.20 or cov < 0.95
    """
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20 or cov < 0.95:
        return "UNDECIDED"
    if ci_lo > 0.02 or ci_hi < -0.02:
        return "DIFFERS"
    if ci_lo >= -0.01 and ci_hi <= 0.01:
        return "EQUIVALENT"
    return "UNDECIDED"


def verdict_w2(cp_lo: float, cp_hi: float, nonconv_frac: float) -> str:
    """W2 (jump rate d_box(half_r0, half_sym_1e-8) > 0.05):
      - PREVALENT (>=5%):     nonconv_frac < 0.20 AND CP 95% CI lower >= 0.05
      - RARE_ABSENT (<10%):   nonconv_frac < 0.20 AND CP 95% CI upper < 0.10
      - UNDECIDED:            else or nonconv_frac >= 0.20
    """
    if math.isnan(cp_lo) or math.isnan(cp_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if cp_lo >= 0.05:
        return "PREVALENT"
    if cp_hi < 0.10:
        return "RARE_ABSENT"
    return "UNDECIDED"


def fmt_ci(values: list[float]) -> dict:
    arr = [v for v in values if not math.isnan(v)]
    if not arr:
        return {
            "n": 0,
            "med": math.nan,
            "mean": math.nan,
            "lo": math.nan,
            "hi": math.nan,
            "cov": 0.0,
            "lo_idx": -1,
            "hi_idx": -1,
            "boot_lo": math.nan,
            "boot_hi": math.nan,
            "p25": math.nan,
            "p75": math.nan,
            "min": math.nan,
            "max": math.nan,
        }
    med, lo, hi, cov, lo_idx, hi_idx = median_ci_exact(arr)
    blo, bhi = bootstrap_median_ci(arr)
    return {
        "n": len(arr),
        "med": round(med, 6),
        "mean": round(float(np.mean(arr)), 6),
        "lo": round(lo, 6),
        "hi": round(hi, 6),
        "cov": round(cov, 6),
        "lo_idx": lo_idx,
        "hi_idx": hi_idx,
        "boot_lo": round(blo, 6),
        "boot_hi": round(bhi, 6),
        "p25": round(float(np.quantile(arr, 0.25)), 6),
        "p75": round(float(np.quantile(arr, 0.75)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def contingency_2x2(rows: list[dict], jump_col: str, tie_col: str) -> dict:
    """Exact 2x2 contingency table of jump (0/1) x tie (0/1) with Fisher's exact test."""
    j1_t1 = sum(1 for r in rows if int(r[jump_col]) == 1 and int(r[tie_col]) == 1)
    j1_t0 = sum(1 for r in rows if int(r[jump_col]) == 1 and int(r[tie_col]) == 0)
    j0_t1 = sum(1 for r in rows if int(r[jump_col]) == 0 and int(r[tie_col]) == 1)
    j0_t0 = sum(1 for r in rows if int(r[jump_col]) == 0 and int(r[tie_col]) == 0)
    n_t1 = j1_t1 + j0_t1
    n_t0 = j1_t0 + j0_t0
    n_j1 = j1_t1 + j1_t0
    n_tot = len(rows)

    _, p_two = fisher_exact([[j1_t1, j1_t0], [j0_t1, j0_t0]], alternative="two-sided")
    _, p_greater = fisher_exact([[j1_t1, j1_t0], [j0_t1, j0_t0]], alternative="greater")

    rate_t1 = (j1_t1 / n_t1) if n_t1 > 0 else math.nan
    rate_t0 = (j1_t0 / n_t0) if n_t0 > 0 else math.nan
    cp_t1 = clopper_pearson_ci(j1_t1, n_t1) if n_t1 > 0 else (math.nan, math.nan, math.nan)
    cp_t0 = clopper_pearson_ci(j1_t0, n_t0) if n_t0 > 0 else (math.nan, math.nan, math.nan)

    return {
        "n_total": n_tot,
        "n_jump": n_j1,
        "n_tie": n_t1,
        "n_notie": n_t0,
        "jump1_tie1": j1_t1,
        "jump1_tie0": j1_t0,
        "jump0_tie1": j0_t1,
        "jump0_tie0": j0_t0,
        "rate_given_tie": round(rate_t1, 6) if not math.isnan(rate_t1) else math.nan,
        "cp_given_tie": [round(cp_t1[1], 6), round(cp_t1[2], 6)] if n_t1 > 0 else [math.nan, math.nan],
        "rate_given_notie": round(rate_t0, 6) if not math.isnan(rate_t0) else math.nan,
        "cp_given_notie": [round(cp_t0[1], 6), round(cp_t0[2], 6)] if n_t0 > 0 else [math.nan, math.nan],
        "fisher_p_two_sided": float(p_two),
        "fisher_p_greater": float(p_greater),
    }


def analyze(tag: str) -> dict:
    games = read_csv(RESULTS / f"th15-{tag}-games.csv")
    runs = read_csv(RESULTS / f"th15-{tag}-runs.csv")
    pairs = read_csv(RESULTS / f"th15-{tag}-pairs.csv")
    manifest = read_csv(RESULTS / f"th15-{tag}-manifest.csv")
    meta = json.loads((RESULTS / f"th15-{tag}-meta.json").read_text(encoding="utf-8"))

    # 1. Convergence summary per arm and per (family, trait, arm)
    conv_table = []
    for fam in ("two_stage", "natural"):
        for trait in ("norot", "rot"):
            for arm in ARM_ORDER:
                sub = [r for r in runs if r["family"] == fam and r["trait"] == trait and r["arm"] == arm]
                if not sub:
                    continue
                nc = sum(1 for r in sub if int(r["converged"]) == 0)
                nc_s = sum(1 for r in sub if int(r["converged_strict"]) == 0)
                nc_l = sum(1 for r in sub if int(r["converged_last"]) == 0)
                e_avgs = [_f(r["e_avg"]) for r in sub]
                e_lasts = [_f(r["e_last"]) for r in sub]
                conv_table.append({
                    "family": fam,
                    "trait": trait,
                    "arm": arm,
                    "n": len(sub),
                    "nonconv": nc,
                    "nonconv_frac": round(nc / len(sub), 4),
                    "nonconv_strict": nc_s,
                    "nonconv_last": nc_l,
                    "med_e_avg": round(float(np.median(e_avgs)), 8),
                    "max_e_avg": round(float(np.max(e_avgs)), 8),
                    "med_e_last": round(float(np.median(e_lasts)), 8),
                })

    conv_by_arm = {}
    for arm in ARM_ORDER:
        sub = [r for r in runs if r["arm"] == arm]
        if not sub:
            continue
        nc = sum(1 for r in sub if int(r["converged"]) == 0)
        nc_s = sum(1 for r in sub if int(r["converged_strict"]) == 0)
        nc_l = sum(1 for r in sub if int(r["converged_last"]) == 0)
        conv_by_arm[arm] = {
            "n": len(sub),
            "nonconv": nc,
            "nonconv_frac": round(nc / len(sub), 4),
            "nonconv_strict": nc_s,
            "nonconv_last": nc_l,
            "med_e_avg": round(float(np.median([_f(r["e_avg"]) for r in sub])), 8),
            "max_e_avg": round(float(np.max([_f(r["e_avg"]) for r in sub])), 8),
            "med_e_last": round(float(np.median([_f(r["e_last"]) for r in sub])), 8),
        }

    # 2. Skipped near-optimal weak-opponent cells audit (Critic Fix W1)
    cell_audit = {
        "n_games": len(games),
        "total_cells": sum(int(g["n_cells_total"]) for g in games),
        "valid_cells": sum(int(g["n_cells_valid"]) for g in games),
        "skipped_cells": sum(int(g["n_cells_skipped"]) for g in games),
        "games_with_zero_valid_cells": sum(1 for g in games if int(g["n_cells_valid"]) == 0),
        "games_with_any_skipped_cell": sum(1 for g in games if int(g["n_cells_skipped"]) > 0),
        "skipped_uniform": sum(int(g["skipped_uniform"]) for g in games),
        "skipped_cfr10": sum(int(g["skipped_cfr10"]) for g in games),
        "skipped_tremble_ne": sum(int(g["skipped_tremble_ne"]) for g in games),
        "strict_valid_cells": sum(int(g["n_cells_valid_strict"]) for g in games),
        "strict_skipped_cells": sum(int(g["n_cells_skipped_strict"]) for g in games),
        "strict_games_with_zero_valid_cells": sum(1 for g in games if int(g["n_cells_valid_strict"]) == 0),
    }

    # 3. Helper for W1 welfare contrast blocks
    def welfare_block(
        kind: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        metric: str = "welfare_diff",
        conv_col: str = "all_conv",
        with_verdict: bool = True,
    ) -> dict:
        sub = [
            p for p in pairs
            if p["kind"] == kind
            and (fam_filter is None or p["family"] == fam_filter)
            and (trait_filter is None or p["trait"] == trait_filter)
        ]
        n_tot = len(sub)
        conv_all = [p for p in sub if int(p[conv_col]) == 1]
        n_nonconv = n_tot - len(conv_all)
        nc_frac = (n_nonconv / n_tot) if n_tot else math.nan

        valid_conv = [p for p in conv_all if not math.isnan(_f(p[metric]))]
        n_zero_valid = len(conv_all) - len(valid_conv)
        vals = [_f(p[metric]) for p in valid_conv]
        st = fmt_ci(vals)
        out = {
            "kind": kind,
            "metric": metric,
            "n_total": n_tot,
            "n_conv": len(conv_all),
            "n_nonconv": n_nonconv,
            "nonconv_frac": round(nc_frac, 4) if not math.isnan(nc_frac) else math.nan,
            "n_valid_games": len(valid_conv),
            "n_zero_valid_games": n_zero_valid,
            **st,
        }
        if with_verdict:
            out["verdict"] = verdict_w1(st["lo"], st["hi"], nc_frac, st["cov"]) if len(valid_conv) else "UNDECIDED"
        return out

    # Primary W1: judge dcfr_r0 - cfrplus_r0 and lcfr_r0 - cfrplus_r0 SEPARATELY!
    w1: dict[str, dict] = {}
    for key, kind in (
        ("dcfr_vs_cfrplus", "W1_dcfr_vs_cfrplus"),
        ("lcfr_vs_cfrplus", "W1_lcfr_vs_cfrplus"),
    ):
        w1[key] = {
            "primary_all": welfare_block(kind, None, None),
            "norot_all": welfare_block(kind, None, "norot"),
            "rot_all": welfare_block(kind, None, "rot"),
            "two_stage_all": welfare_block(kind, "two_stage", None),
            "natural_all": welfare_block(kind, "natural", None),
            "two_stage_norot": welfare_block(kind, "two_stage", "norot"),
            "two_stage_rot": welfare_block(kind, "two_stage", "rot"),
            "natural_norot": welfare_block(kind, "natural", "norot"),
            "natural_rot": welfare_block(kind, "natural", "rot"),
            # Sensitivities
            "sens_strict_denom_1e-2": welfare_block(kind, None, None, metric="welfare_diff_strict"),
            "sens_pooled_t5": welfare_block(kind, None, None, metric="welfare_diff_pooled"),
            "sens_uniform_only": welfare_block(kind, None, None, metric="welfare_diff_uniform"),
            "sens_cfr10_only": welfare_block(kind, None, None, metric="welfare_diff_cfr10"),
            "sens_tremble_ne_only": welfare_block(kind, None, None, metric="welfare_diff_tremble_ne"),
            "sens_strict_conv_1e-4": welfare_block(kind, None, None, conv_col="all_conv_strict"),
        }

    # Secondary T15-A welfare contrasts + d_box rule divergence replication check
    w1_secondary = {}
    for skind in (
        "sec_half_vs_cfrplus",
        "sec_dcfr_vs_half",
        "sec_lcfr_vs_half",
        "sec_dcfr_vs_lcfr",
    ):
        w1_secondary[skind] = {
            "all": welfare_block(skind, None, None, with_verdict=False),
            "norot": welfare_block(skind, None, "norot", with_verdict=False),
            "rot": welfare_block(skind, None, "rot", with_verdict=False),
        }

    # Per-arm absolute weak-opponent welfare levels (converged games)
    arm_welfare = {}
    for arm in ARM_ORDER:
        sub = [r for r in runs if r["arm"] == arm and int(r["converged"]) == 1]
        arm_welfare[arm] = {
            "welfare_mean": fmt_ci([_f(r["welfare_mean"]) for r in sub]),
            "welfare_uniform": fmt_ci([_f(r["welfare_uniform"]) for r in sub]),
            "welfare_cfr10": fmt_ci([_f(r["welfare_cfr10"]) for r in sub]),
            "welfare_tremble_ne": fmt_ci([_f(r["welfare_tremble_ne"]) for r in sub]),
            "welfare_strict": fmt_ci([_f(r["welfare_strict"]) for r in sub]),
        }
    arm_welfare["lp_inner"] = {
        "welfare_mean": fmt_ci([_f(g["lp_inner_welfare_mean"]) for g in games]),
        "welfare_uniform": fmt_ci([_f(g["lp_inner_welfare_uniform"]) for g in games]),
        "welfare_cfr10": fmt_ci([_f(g["lp_inner_welfare_cfr10"]) for g in games]),
        "welfare_tremble_ne": fmt_ci([_f(g["lp_inner_welfare_tremble_ne"]) for g in games]),
    }

    # T12 rule-divergence replication check (d_box among R_0 = 0 rules on fresh T15 games)
    dbox_replication = {}
    for kind in (
        "W1_dcfr_vs_cfrplus",
        "W1_lcfr_vs_cfrplus",
        "sec_half_vs_cfrplus",
        "sec_dcfr_vs_half",
        "sec_lcfr_vs_half",
        "sec_dcfr_vs_lcfr",
    ):
        dbox_replication[kind] = {}
        for trait in (None, "norot", "rot"):
            sub = [
                p for p in pairs
                if p["kind"] == kind
                and (trait is None or p["trait"] == trait)
                and int(p["all_conv"]) == 1
            ]
            dbox_replication[kind][trait or "all"] = fmt_ci([_f(p["d_box"]) for p in sub])

    # 4. W2: Sharp tie-breaking jump prevalence & jump x tie contingency tables
    def jump_block(
        kind: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        jump_col: str = "jump_005",
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
        with_verdict: bool = True,
    ) -> dict:
        sub = [
            p for p in pairs
            if p["kind"] == kind
            and (fam_filter is None or p["family"] == fam_filter)
            and (trait_filter is None or p["trait"] == trait_filter)
        ]
        n_tot = len(sub)
        conv = [p for p in sub if int(p[conv_col]) == 1]
        n_conv = len(conv)
        n_nonconv = n_tot - n_conv
        nc_frac = (n_nonconv / n_tot) if n_tot else math.nan
        k_jump = sum(1 for p in conv if int(p[jump_col]) == 1)
        p_hat, cp_lo, cp_hi = clopper_pearson_ci(k_jump, n_conv, alpha=0.05)
        dist_ci = fmt_ci([_f(p[dist_col]) for p in conv])
        out = {
            "kind": kind,
            "n_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_nonconv,
            "nonconv_frac": round(nc_frac, 4) if not math.isnan(nc_frac) else math.nan,
            "k_jump": k_jump,
            "jump_rate": round(p_hat, 6) if not math.isnan(p_hat) else math.nan,
            "cp95_lo": round(cp_lo, 6) if not math.isnan(cp_lo) else math.nan,
            "cp95_hi": round(cp_hi, 6) if not math.isnan(cp_hi) else math.nan,
            "d_box_ci": dist_ci,
        }
        if with_verdict:
            out["verdict"] = verdict_w2(cp_lo, cp_hi, nc_frac) if n_conv else "UNDECIDED"
        return out

    w2_primary_rows = [
        p for p in pairs
        if p["kind"] == "W2_r0_vs_sym_1e-8" and int(p["all_conv"]) == 1
    ]
    w2_contingencies = {
        "zero_m1": contingency_2x2(w2_primary_rows, "jump_005", "r0_zero_m1"),
        "top_tie": contingency_2x2(w2_primary_rows, "jump_005", "r0_top_tie"),
        "pos_top_tie": contingency_2x2(w2_primary_rows, "jump_005", "r0_pos_top_tie"),
        "any_tie": contingency_2x2(w2_primary_rows, "jump_005", "r0_any_tie"),
        "zero_m1_p0": contingency_2x2(w2_primary_rows, "jump_005", "r0_zero_m1_p0"),
        "zero_m1_p1": contingency_2x2(w2_primary_rows, "jump_005", "r0_zero_m1_p1"),
        "zero_m1_r": contingency_2x2(w2_primary_rows, "jump_005", "r0_zero_m1_reached"),
        "top_tie_r": contingency_2x2(w2_primary_rows, "jump_005", "r0_top_tie_reached"),
        "any_tie_r": contingency_2x2(w2_primary_rows, "jump_005", "r0_any_tie_reached"),
    }

    # Detailed listing of every game that jumps on 1e-8, 1e-6, or 1e-4 (or has zero_m1)
    pair_lookup = {(p["id"], p["kind"]): p for p in pairs}
    game_lookup = {g["id"]: g for g in games}
    jump_cases = []
    for g in games:
        gid = g["id"]
        p8 = pair_lookup.get((gid, "W2_r0_vs_sym_1e-8"))
        p6 = pair_lookup.get((gid, "sec_r0_vs_sym_1e-6"))
        p4 = pair_lookup.get((gid, "sec_r0_vs_sym_1e-4"))
        p86 = pair_lookup.get((gid, "sec_sym_1e-8_vs_1e-6"))
        p84 = pair_lookup.get((gid, "sec_sym_1e-8_vs_1e-4"))
        if not p8:
            continue
        is_any_jump = (
            int(p8["jump_005"]) == 1
            or (p6 and int(p6["jump_005"]) == 1)
            or (p4 and int(p4["jump_005"]) == 1)
        )
        if is_any_jump or int(g["r0_zero_m1_reached"]) == 1:
            jump_cases.append({
                "id": gid,
                "family": g["family"],
                "mode": g["mode"],
                "trait": g["trait"],
                "nodes": int(g["nodes"]),
                "box_diag": round(_f(g["box_diag"]), 4),
                "d_box_r0_1e8": round(_f(p8["d_box"]), 6),
                "d_box_r0_1e6": round(_f(p6["d_box"]), 6) if p6 else math.nan,
                "d_box_r0_1e4": round(_f(p4["d_box"]), 6) if p4 else math.nan,
                "d_box_1e8_1e6": round(_f(p86["d_box"]), 6) if p86 else math.nan,
                "d_box_1e8_1e4": round(_f(p84["d_box"]), 6) if p84 else math.nan,
                "jump_1e8": int(p8["jump_005"]),
                "r0_zero_m1": int(g["r0_zero_m1"]),
                "r0_zero_m1_reached": int(g["r0_zero_m1_reached"]),
                "r0_zero_m1_p0": int(g["r0_zero_m1_p0"]),
                "r0_zero_m1_p1": int(g["r0_zero_m1_p1"]),
                "r0_n_zero_m1": int(g["r0_n_zero_m1_total"]),
                "r0_n_zero_m1_reached": int(g["r0_n_zero_m1_reached_total"]),
                "r0_top_tie": int(g["r0_top_tie"]),
                "r0_top_tie_reached": int(g["r0_top_tie_reached"]),
                "r0_pos_top_tie": int(g["r0_pos_top_tie"]),
                "r0_min_m1_over_range": _f(g["r0_min_infoset_max_abs_m1_over_range"]),
                "r0_min_reached_m1_over_range": _f(g["r0_min_reached_max_abs_m1_over_range"]),
                "r0_min_top_gap_over_range": _f(g["r0_min_infoset_top_gap_over_range"]),
            })

    w2 = {
        "primary_all": jump_block("W2_r0_vs_sym_1e-8", None, None),
        "norot_all": jump_block("W2_r0_vs_sym_1e-8", None, "norot"),
        "rot_all": jump_block("W2_r0_vs_sym_1e-8", None, "rot"),
        "two_stage_all": jump_block("W2_r0_vs_sym_1e-8", "two_stage", None),
        "natural_all": jump_block("W2_r0_vs_sym_1e-8", "natural", None),
        "sens_reached": jump_block("W2_r0_vs_sym_1e-8", None, None, jump_col="jump_005_reached", dist_col="d_box_reached"),
        "sens_last": jump_block("W2_r0_vs_sym_1e-8", None, None, jump_col="jump_005_last", dist_col="d_box_last", conv_col="all_conv_last"),
        "sens_strict_conv": jump_block("W2_r0_vs_sym_1e-8", None, None, conv_col="all_conv_strict"),
        "r0_vs_1e6": jump_block("sec_r0_vs_sym_1e-6", None, None, with_verdict=False),
        "r0_vs_1e4": jump_block("sec_r0_vs_sym_1e-4", None, None, with_verdict=False),
        "sym_1e8_vs_1e6": jump_block("sec_sym_1e-8_vs_1e-6", None, None, with_verdict=False),
        "sym_1e8_vs_1e4": jump_block("sec_sym_1e-8_vs_1e-4", None, None, with_verdict=False),
        "sym_1e6_vs_1e4": jump_block("sec_sym_1e-6_vs_1e-4", None, None, with_verdict=False),
        "contingencies": w2_contingencies,
        "jump_or_zero_m1_cases": jump_cases,
    }

    # Pass-1 tie flag prevalence summary across all games
    tie_summary = {
        "n_games": len(games),
        "n_zero_m1": sum(1 for g in games if int(g["r0_zero_m1"]) == 1),
        "n_zero_m1_reached": sum(1 for g in games if int(g["r0_zero_m1_reached"]) == 1),
        "n_zero_m1_p0": sum(1 for g in games if int(g["r0_zero_m1_p0"]) == 1),
        "n_zero_m1_p1": sum(1 for g in games if int(g["r0_zero_m1_p1"]) == 1),
        "n_top_tie": sum(1 for g in games if int(g["r0_top_tie"]) == 1),
        "n_top_tie_reached": sum(1 for g in games if int(g["r0_top_tie_reached"]) == 1),
        "n_pos_top_tie": sum(1 for g in games if int(g["r0_pos_top_tie"]) == 1),
        "n_any_tie": sum(1 for g in games if int(g["r0_any_tie"]) == 1),
        "n_any_tie_reached": sum(1 for g in games if int(g["r0_any_tie_reached"]) == 1),
        "n_single_action_infosets_total": sum(int(g["r0_n_single_action_infosets"]) for g in games),
    }

    return {
        "tag": tag,
        "meta": meta,
        "n_manifest": len(manifest),
        "convergence_by_arm": conv_by_arm,
        "convergence": conv_table,
        "cell_audit": cell_audit,
        "tie_summary": tie_summary,
        "W1": w1,
        "W1_secondary": w1_secondary,
        "arm_welfare": arm_welfare,
        "dbox_replication": dbox_replication,
        "W2": w2,
    }


def _fmt_w1(b: dict) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    verd = f"{b['verdict']:10s} | " if "verdict" in b else ""
    return (
        f"{verd}n={b['n_valid_games']:2d}/{b['n_total']:2d} (nc={b['n_nonconv']:2d}, zero_v={b['n_zero_valid_games']:2d}) | "
        f"med={b['med']:+.5f} mean={b['mean']:+.5f} exact({cov_pct:5.2f}%)=[{b['lo']:+.5f}, {b['hi']:+.5f}] "
        f"boot95=[{b['boot_lo']:+.5f}, {b['boot_hi']:+.5f}]"
    )


def _fmt_w2(b: dict) -> str:
    verd = f"{b['verdict']:11s} | " if "verdict" in b else ""
    dc = b["d_box_ci"]
    return (
        f"{verd}jumps={b['k_jump']:2d}/{b['n_conv']:2d} (nc={b['n_nonconv']:2d}) "
        f"rate={100*b['jump_rate']:5.1f}% CP95=[{100*b['cp95_lo']:5.2f}%, {100*b['cp95_hi']:5.2f}%] | "
        f"d_box med={dc['med']:.6f} max={dc['max']:.4f}"
    )


def print_report(rep: dict) -> None:
    print(f"=== T15 REPORT: {rep['tag']} (n_games={rep['n_manifest']}, passes={rep['meta']['passes']}) ===")

    print("\n--- Convergence summary by arm [tol=1e-3, strict=1e-4] ---")
    for arm, r in rep["convergence_by_arm"].items():
        print(
            f"  {arm:14s}: nonconv={r['nonconv']:2d}/{r['n']:2d} ({100*r['nonconv_frac']:5.1f}%) "
            f"strict_nc={r['nonconv_strict']:2d} last_nc={r['nonconv_last']:2d} "
            f"med_e_avg={r['med_e_avg']:.2e} max_e_avg={r['max_e_avg']:.2e}"
        )

    ca = rep["cell_audit"]
    print("\n--- Critic Fix W1 Audit: Weak-opponent cell validity (denom > 1e-6 * range) ---")
    print(
        f"  valid={ca['valid_cells']}/{ca['total_cells']} skipped={ca['skipped_cells']} "
        f"(uniform={ca['skipped_uniform']}, cfr10={ca['skipped_cfr10']}, tremble_ne={ca['skipped_tremble_ne']}) | "
        f"games_with_0_valid={ca['games_with_zero_valid_cells']}, games_with_any_skipped={ca['games_with_any_skipped_cell']}"
    )
    print(
        f"  strict (>1e-2*range): valid={ca['strict_valid_cells']}/{ca['total_cells']} "
        f"skipped={ca['strict_skipped_cells']}, games_with_0_valid={ca['strict_games_with_zero_valid_cells']}"
    )

    print("\n--- W1 Primary Verdicts (T15-A: Weak-opponent welfare share paired diff) ---")
    for cname in ("dcfr_vs_cfrplus", "lcfr_vs_cfrplus"):
        print(f"  [{cname}]")
        for sc, blk in rep["W1"][cname].items():
            print(f"    {sc:24s}: {_fmt_w1(blk)}")

    print("\n--- T15-A Secondary Welfare Contrasts ---")
    for skind, sub in rep["W1_secondary"].items():
        print(f"  {skind:22s} all  : {_fmt_w1(sub['all'])}")

    print("\n--- Per-arm Absolute Weak-Opponent Welfare Share (converged) ---")
    for arm in ("cfrplus_r0", "half_r0", "dcfr_r0", "lcfr_r0", "lp_inner"):
        aw = rep["arm_welfare"][arm]
        m = aw["welfare_mean"]
        print(
            f"  {arm:12s}: mean_share med={m['med']:.4f} [{m['lo']:.4f}, {m['hi']:.4f}] | "
            f"uni={aw['welfare_uniform']['med']:.4f} cfr10={aw['welfare_cfr10']['med']:.4f} "
            f"trem={aw['welfare_tremble_ne']['med']:.4f}"
        )

    print("\n--- T12 Rule-Divergence Replication Check (d_box on fresh T15 games) ---")
    for kind, sub in rep["dbox_replication"].items():
        a = sub["all"]
        nr = sub["norot"]
        rt = sub["rot"]
        print(
            f"  {kind:22s}: all={a['med']:.4f} [{a['lo']:.4f},{a['hi']:.4f}] | "
            f"norot={nr['med']:.4f} | rot={rt['med']:.4f}"
        )

    print("\n--- W2 Primary & Secondary (T15-B: Sharp Tie-Breaking Jump Prevalence) ---")
    for sc in (
        "primary_all",
        "norot_all",
        "rot_all",
        "two_stage_all",
        "natural_all",
        "sens_reached",
        "sens_last",
        "sens_strict_conv",
        "r0_vs_1e6",
        "r0_vs_1e4",
        "sym_1e8_vs_1e6",
        "sym_1e8_vs_1e4",
        "sym_1e6_vs_1e4",
    ):
        print(f"  {sc:18s}: {_fmt_w2(rep['W2'][sc])}")

    ts = rep["tie_summary"]
    print(
        f"\n--- Pass-1 Tie Flags Summary (half_r0, tol=1e-12*range, n={ts['n_games']}) ---\n"
        f"  all infosets    : zero_m1={ts['n_zero_m1']} (p0={ts['n_zero_m1_p0']}, p1={ts['n_zero_m1_p1']}), "
        f"top_tie={ts['n_top_tie']}, pos_top_tie={ts['n_pos_top_tie']}, any_tie={ts['n_any_tie']}\n"
        f"  reached on pass1: zero_m1_r={ts['n_zero_m1_reached']}, top_tie_r={ts['n_top_tie_reached']}, "
        f"any_tie_r={ts['n_any_tie_reached']} | single_action_infosets={ts['n_single_action_infosets_total']}"
    )

    print("\n--- W2 Exact 2x2 Contingency Tables: jump (d_box(r0, 1e-8) > 0.05) x pass-1 tie ---")
    for fname, c in rep["W2"]["contingencies"].items():
        r1 = f"{100*c['rate_given_tie']:5.1f}%" if not math.isnan(c["rate_given_tie"]) else "  nan "
        r0 = f"{100*c['rate_given_notie']:5.1f}%" if not math.isnan(c["rate_given_notie"]) else "  nan "
        print(
            f"  {fname:12s}: (J=1,T=1)={c['jump1_tie1']:2d} (J=1,T=0)={c['jump1_tie0']:2d} "
            f"(J=0,T=1)={c['jump0_tie1']:2d} (J=0,T=0)={c['jump0_tie0']:2d} | "
            f"P(J|T=1)={r1} P(J|T=0)={r0} | Fisher p(2s)={c['fisher_p_two_sided']:.4g} p(>)={c['fisher_p_greater']:.4g}"
        )

    cases = rep["W2"]["jump_or_zero_m1_cases"]
    if cases:
        print(f"\n--- Detailed Jump / zero_m1_reached Cases ({len(cases)} games) ---")
        for r in cases:
            print(
                f"  {r['id']:11s} {r['family']:9s}/{r['trait']:5s} "
                f"d(r0,1e-8)={r['d_box_r0_1e8']:.4f} d(r0,1e-6)={r['d_box_r0_1e6']:.4f} "
                f"d(r0,1e-4)={r['d_box_r0_1e4']:.4f} d(1e-8,1e-6)={r['d_box_1e8_1e6']:.5f} | "
                f"zero_m1={r['r0_zero_m1']}(r={r['r0_zero_m1_reached']},p0={r['r0_zero_m1_p0']},p1={r['r0_zero_m1_p1']}) "
                f"top_tie={r['r0_top_tie']}(r={r['r0_top_tie_reached']}) min_r|m1|={r['r0_min_reached_m1_over_range']:.2e}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--write-json", action="store_true")
    args = ap.parse_args()
    rep = analyze(args.tag)
    print_report(rep)
    if args.write_json:
        out = RESULTS / f"th15-{args.tag}-summary.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")
        if args.tag == "main":
            out_alias = RESULTS / "th15-summary.json"
            out_alias.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"Wrote {out_alias}")


if __name__ == "__main__":
    main()
