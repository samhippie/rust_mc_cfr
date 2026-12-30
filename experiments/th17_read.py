"""Topic T17 reader: Pre-registered verdicts (J1 per-rule, J2 per-contrast, J3 trigger + Jaccard) & paired delta_d_box.

Implements all T17 + pre-run-review (§2) methodology guarantees:
  1. Exact >=95% symmetric order-statistic binomial CI for the median (using
     exact integer math.comb; unit-tested coverage >= 0.95 for all n in 6..72),
     with 10,000-resample bootstrap 95% CI alongside.
  2. Exact Clopper-Pearson 95% CI for J1 jump prevalence (d_box(rule_r0, rule_1e8) > 0.05)
     judged separately for CFR+, DCFR, and Linear CFR+ (with HalfPCFR+ as built-in replication).
  3. Continuity control check (12-game 3x4 subset): d_box(rule_1e8, rule_1e6) > 0.05 on
     all 3 non-predictive rules (CFR+, DCFR, Linear CFR+).
  4. J2 intrinsic cross-rule divergence at S_0 = 1e-8 * range (primary: dcfr vs cfrplus,
     lcfr vs cfrplus; secondary: dcfr vs half, lcfr vs half, half vs cfrplus, dcfr vs lcfr),
     plus paired diagnostic delta_d_box = d_box(A_1e8, B_1e8) - d_box(A_r0, B_r0) and
     per-rule R_0 = 0 vs S_0 = 1e-8 medians.
  5. J3 trigger test: exact 2x2 Fisher test (Jump x zero_m1_reached, Jump x top_tie_reached, etc.)
     per rule AND cross-rule Jaccard overlap of jumping games against HalfPCFR+ and pairwise
     across all 4 rules.
  6. Strictly separates non-convergence (e_avg > 1e-3, plus strict > 1e-4) and never plugs d=1.0.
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

RULE_ORDER: tuple[str, ...] = ("cfrplus", "dcfr", "lcfr", "half")
CONT_RULE_ORDER: tuple[str, ...] = ("cfrplus", "dcfr", "lcfr")

ARM_ORDER: list[str] = [
    "cfrplus_r0",
    "cfrplus_1e8",
    "half_r0",
    "half_1e8",
    "dcfr_r0",
    "dcfr_1e8",
    "lcfr_r0",
    "lcfr_1e8",
    "cfrplus_1e6",
    "dcfr_1e6",
    "lcfr_1e6",
]

# (contrast_key, kind_1e8, kind_r0, is_primary)
J2_CONTRASTS: list[tuple[str, str, str, bool]] = [
    ("dcfr_vs_cfrplus", "J2_dcfr_vs_cfrplus_1e8", "base_dcfr_vs_cfrplus_r0", True),
    ("lcfr_vs_cfrplus", "J2_lcfr_vs_cfrplus_1e8", "base_lcfr_vs_cfrplus_r0", True),
    ("dcfr_vs_half", "sec_dcfr_vs_half_1e8", "base_dcfr_vs_half_r0", False),
    ("lcfr_vs_half", "sec_lcfr_vs_half_1e8", "base_lcfr_vs_half_r0", False),
    ("half_vs_cfrplus", "sec_half_vs_cfrplus_1e8", "base_half_vs_cfrplus_r0", False),
    ("dcfr_vs_lcfr", "sec_dcfr_vs_lcfr_1e8", "base_dcfr_vs_lcfr_r0", False),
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
    seed: int = 17_2026,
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


def verdict_j1(cp_lo: float, cp_hi: float, nonconv_frac: float) -> str:
    """J1 (jump prevalence d_box(rule_r0, rule_1e8) > 0.05, judged per rule):
      - PREVALENT (>=5%):     nonconv_frac < 0.20 AND CP 95% CI lower >= 0.05 (k >= 7/48)
      - RARE_ABSENT (<10%):   nonconv_frac < 0.20 AND CP 95% CI upper < 0.10 (k = 0/48)
      - UNDECIDED:            else or nonconv_frac >= 0.20
    """
    if math.isnan(cp_lo) or math.isnan(cp_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if cp_lo >= 0.05:
        return "PREVALENT"
    if cp_hi < 0.10:
        return "RARE_ABSENT"
    return "UNDECIDED"


def verdict_j2(ci_lo: float, ci_hi: float, nonconv_frac: float, cov: float = 1.0) -> str:
    """J2 (intrinsic cross-rule divergence median d_box(A_1e8, B_1e8), judged per contrast):
      - INTRINSIC_DIVERGENCE (>0.03): cov >= 0.95 & nonconv_frac < 0.20 & exact CI wholly > 0.03
      - COLLAPSES (<=0.01):           cov >= 0.95 & nonconv_frac < 0.20 & exact CI wholly <= 0.01
      - UNDECIDED:                    else or nonconv_frac >= 0.20 or cov < 0.95
    """
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20 or cov < 0.95:
        return "UNDECIDED"
    if ci_lo > 0.03:
        return "INTRINSIC_DIVERGENCE"
    if ci_hi <= 0.01:
        return "COLLAPSES"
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


def jaccard_overlap(
    set_a: set[str],
    set_b: set[str],
    universe_size: int,
) -> dict:
    """Compute Jaccard similarity and exact agreement between two jumping-game sets."""
    inter = sorted(set_a & set_b)
    union = sorted(set_a | set_b)
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    sym_diff = len(only_a) + len(only_b)
    jac = (len(inter) / len(union)) if union else math.nan
    exact_agree = universe_size - sym_diff
    agree_rate = (exact_agree / universe_size) if universe_size > 0 else math.nan
    return {
        "n_universe": universe_size,
        "n_a": len(set_a),
        "n_b": len(set_b),
        "n_inter": len(inter),
        "n_union": len(union),
        "jaccard": round(jac, 6) if not math.isnan(jac) else math.nan,
        "exact_agree": exact_agree,
        "agree_rate": round(agree_rate, 6) if not math.isnan(agree_rate) else math.nan,
        "both": inter,
        "only_a": only_a,
        "only_b": only_b,
    }


def analyze(tag: str) -> dict:
    games = read_csv(RESULTS / f"th17-{tag}-games.csv")
    runs = read_csv(RESULTS / f"th17-{tag}-runs.csv")
    pairs = read_csv(RESULTS / f"th17-{tag}-pairs.csv")
    manifest = read_csv(RESULTS / f"th17-{tag}-manifest.csv")
    meta = json.loads((RESULTS / f"th17-{tag}-meta.json").read_text(encoding="utf-8"))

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

    # 2. Helper for J1 jump blocks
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
            out["verdict"] = verdict_j1(cp_lo, cp_hi, nc_frac) if n_conv else "UNDECIDED"
        return out

    # J1: per rule (cfrplus, dcfr, lcfr, plus half built-in replication)
    j1: dict[str, dict] = {}
    for rk in RULE_ORDER:
        kind = f"J1_{rk}_r0_vs_1e8"
        j1[rk] = {
            "role": "replication" if rk == "half" else "primary",
            "primary_all": jump_block(kind, None, None),
            "norot_all": jump_block(kind, None, "norot"),
            "rot_all": jump_block(kind, None, "rot"),
            "two_stage_all": jump_block(kind, "two_stage", None),
            "natural_all": jump_block(kind, "natural", None),
            "sens_reached": jump_block(kind, None, None, jump_col="jump_005_reached", dist_col="d_box_reached"),
            "sens_last": jump_block(kind, None, None, jump_col="jump_005_last", dist_col="d_box_last", conv_col="all_conv_last"),
            "sens_strict_conv": jump_block(kind, None, None, conv_col="all_conv_strict"),
        }

    # Continuity controls (12-game 3x4 subset) on all 3 non-predictive rules
    continuity: dict[str, dict] = {}
    for rk in CONT_RULE_ORDER:
        continuity[rk] = {
            "1e8_vs_1e6": jump_block(f"cont_{rk}_1e8_vs_1e6", None, None, with_verdict=False),
            "r0_vs_1e6": jump_block(f"cont_{rk}_r0_vs_1e6", None, None, with_verdict=False),
            "r0_vs_1e8_on_subset": jump_block(
                f"J1_{rk}_r0_vs_1e8", None, None, with_verdict=False
            ),
        }
        # Restrict r0_vs_1e8_on_subset accurately to in_cont_subset == 1
        sub_r0_1e8 = [
            p for p in pairs
            if p["kind"] == f"J1_{rk}_r0_vs_1e8" and int(p["in_cont_subset"]) == 1
        ]
        conv_sub = [p for p in sub_r0_1e8 if int(p["all_conv"]) == 1]
        k_sub = sum(1 for p in conv_sub if int(p["jump_005"]) == 1)
        p_hat, cp_lo, cp_hi = clopper_pearson_ci(k_sub, len(conv_sub), alpha=0.05)
        continuity[rk]["r0_vs_1e8_on_subset"] = {
            "n_total": len(sub_r0_1e8),
            "n_conv": len(conv_sub),
            "n_nonconv": len(sub_r0_1e8) - len(conv_sub),
            "k_jump": k_sub,
            "jump_rate": round(p_hat, 6) if not math.isnan(p_hat) else math.nan,
            "cp95_lo": round(cp_lo, 6) if not math.isnan(cp_lo) else math.nan,
            "cp95_hi": round(cp_hi, 6) if not math.isnan(cp_hi) else math.nan,
            "d_box_ci": fmt_ci([_f(p["d_box"]) for p in conv_sub]),
            "jump_ids": sorted(p["id"] for p in conv_sub if int(p["jump_005"]) == 1),
        }
        sub_r0_1e6 = [
            p for p in pairs
            if p["kind"] == f"cont_{rk}_r0_vs_1e6" and int(p["all_conv"]) == 1
        ]
        continuity[rk]["r0_vs_1e6"]["jump_ids"] = sorted(
            p["id"] for p in sub_r0_1e6 if int(p["jump_005"]) == 1
        )
        continuity[rk]["same_jumps_1e8_and_1e6"] = (
            continuity[rk]["r0_vs_1e8_on_subset"]["jump_ids"]
            == continuity[rk]["r0_vs_1e6"]["jump_ids"]
        )

    # 3. J2: Intrinsic cross-rule divergence at S_0 = 1e-8*range + paired delta_d_box
    pair_lookup = {(p["id"], p["kind"]): p for p in pairs}

    def div_block(
        kind: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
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
        st = fmt_ci([_f(p[dist_col]) for p in conv])
        out = {
            "kind": kind,
            "dist_col": dist_col,
            "n_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_nonconv,
            "nonconv_frac": round(nc_frac, 4) if not math.isnan(nc_frac) else math.nan,
            **st,
        }
        if with_verdict:
            out["verdict"] = verdict_j2(st["lo"], st["hi"], nc_frac, st["cov"]) if n_conv else "UNDECIDED"
        return out

    def paired_delta_block(
        kind_1e8: str,
        kind_r0: str,
        trait_filter: str | None = None,
        zero_m1_r_filter: int | None = None,
        dist_col: str = "d_box",
    ) -> dict:
        deltas: list[float] = []
        n_tot = 0
        n_conv4 = 0
        for g in games:
            if trait_filter is not None and g["trait"] != trait_filter:
                continue
            if zero_m1_r_filter is not None and int(g["r0_zero_m1_reached"]) != zero_m1_r_filter:
                continue
            p8 = pair_lookup.get((g["id"], kind_1e8))
            p0 = pair_lookup.get((g["id"], kind_r0))
            if not p8 or not p0:
                continue
            n_tot += 1
            if int(p8["all_conv"]) == 1 and int(p0["all_conv"]) == 1:
                n_conv4 += 1
                deltas.append(_f(p8[dist_col]) - _f(p0[dist_col]))
        st = fmt_ci(deltas)
        return {
            "n_total": n_tot,
            "n_conv4": n_conv4,
            "n_nonconv4": n_tot - n_conv4,
            "n_neg_lt_m1e6": sum(1 for d in deltas if d < -1e-6),
            "n_pos_gt_p1e6": sum(1 for d in deltas if d > 1e-6),
            "n_drop_gt_001": sum(1 for d in deltas if d < -0.01),
            "n_rise_gt_001": sum(1 for d in deltas if d > 0.01),
            "n_abs_gt_005": sum(1 for d in deltas if abs(d) > 0.05),
            **st,
        }

    j2: dict[str, dict] = {}
    for ckey, k1e8, kr0, is_primary in J2_CONTRASTS:
        j2[ckey] = {
            "role": "primary" if is_primary else "secondary",
            "primary_all": div_block(k1e8, None, None, with_verdict=True),
            "norot_all": div_block(k1e8, None, "norot", with_verdict=True),
            "rot_all": div_block(k1e8, None, "rot", with_verdict=True),
            "two_stage_all": div_block(k1e8, "two_stage", None, with_verdict=True),
            "natural_all": div_block(k1e8, "natural", None, with_verdict=True),
            "sens_reached": div_block(k1e8, None, None, dist_col="d_box_reached", with_verdict=True),
            "sens_strict_conv": div_block(k1e8, None, None, conv_col="all_conv_strict", with_verdict=True),
            "r0_all": div_block(kr0, None, None, with_verdict=False),
            "r0_norot": div_block(kr0, None, "norot", with_verdict=False),
            "r0_rot": div_block(kr0, None, "rot", with_verdict=False),
            "paired_delta_all": paired_delta_block(k1e8, kr0),
            "paired_delta_norot": paired_delta_block(k1e8, kr0, trait_filter="norot"),
            "paired_delta_rot": paired_delta_block(k1e8, kr0, trait_filter="rot"),
            "paired_delta_zero_m1_r1": paired_delta_block(k1e8, kr0, zero_m1_r_filter=1),
            "paired_delta_zero_m1_r0": paired_delta_block(k1e8, kr0, zero_m1_r_filter=0),
            "paired_delta_reached": paired_delta_block(k1e8, kr0, dist_col="d_box_reached"),
        }

    # 4. J3: Trigger test (exact 2x2 Fisher per rule) & cross-rule Jaccard overlap
    j3_contingencies: dict[str, dict] = {}
    conv_ids_by_rule: dict[str, set[str]] = {}
    jump_ids_by_rule: dict[str, set[str]] = {}
    for rk in RULE_ORDER:
        kind = f"J1_{rk}_r0_vs_1e8"
        rows_conv = [p for p in pairs if p["kind"] == kind and int(p["all_conv"]) == 1]
        conv_ids_by_rule[rk] = {p["id"] for p in rows_conv}
        jump_ids_by_rule[rk] = {p["id"] for p in rows_conv if int(p["jump_005"]) == 1}
        j3_contingencies[rk] = {
            "zero_m1_reached": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1_reached"),
            "top_tie_reached": contingency_2x2(rows_conv, "jump_005", "r0_top_tie_reached"),
            "pos_top_tie_reached": contingency_2x2(rows_conv, "jump_005", "r0_pos_top_tie_reached"),
            "any_tie_reached": contingency_2x2(rows_conv, "jump_005", "r0_any_tie_reached"),
            "zero_m1": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1"),
            "top_tie": contingency_2x2(rows_conv, "jump_005", "r0_top_tie"),
            "zero_m1_reached_p0": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1_reached_p0"),
            "zero_m1_reached_p1": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1_reached_p1"),
        }

    # Cross-rule Jaccard overlap (all 6 unordered pairs across all 4 rules)
    j3_jaccard: dict[str, dict] = {}
    for i, ra in enumerate(RULE_ORDER):
        for rb in RULE_ORDER[i + 1:]:
            univ = conv_ids_by_rule[ra] & conv_ids_by_rule[rb]
            set_a = jump_ids_by_rule[ra] & univ
            set_b = jump_ids_by_rule[rb] & univ
            j3_jaccard[f"{ra}_vs_{rb}"] = jaccard_overlap(set_a, set_b, len(univ))

    # Detailed per-game table for every game that jumps on ANY rule or has zero_m1_reached == 1
    jump_cases = []
    for g in games:
        gid = g["id"]
        d_by_rule = {}
        j_by_rule = {}
        for rk in RULE_ORDER:
            p = pair_lookup.get((gid, f"J1_{rk}_r0_vs_1e8"))
            d_by_rule[rk] = round(_f(p["d_box"]), 6) if p else math.nan
            j_by_rule[rk] = int(p["jump_005"]) if p else 0
        any_jump = any(j_by_rule.values())
        if any_jump or int(g["r0_zero_m1_reached"]) == 1:
            rec_out = {
                "id": gid,
                "family": g["family"],
                "mode": g["mode"],
                "trait": g["trait"],
                "nodes": int(g["nodes"]),
                "in_cont_subset": int(g["in_cont_subset"]),
                "box_diag": round(_f(g["box_diag"]), 4),
                "n_rules_jump": sum(j_by_rule.values()),
                "r0_zero_m1": int(g["r0_zero_m1"]),
                "r0_zero_m1_reached": int(g["r0_zero_m1_reached"]),
                "r0_top_tie_reached": int(g["r0_top_tie_reached"]),
                "r0_tie_flags_identical": int(g["r0_tie_flags_identical"]),
                "r0_min_reached_m1_over_range": _f(g["r0_min_reached_max_abs_m1_over_range"]),
            }
            for rk in RULE_ORDER:
                rec_out[f"d_{rk}"] = d_by_rule[rk]
                rec_out[f"j_{rk}"] = j_by_rule[rk]
            jump_cases.append(rec_out)
    jump_cases.sort(key=lambda r: (-r["n_rules_jump"], -max(r["d_half"], r["d_cfrplus"], r["d_dcfr"], r["d_lcfr"])))

    tie_summary = {
        "n_games": len(games),
        "n_r0_tie_flags_identical": sum(int(g["r0_tie_flags_identical"]) for g in games),
        "n_zero_m1": sum(1 for g in games if int(g["r0_zero_m1"]) == 1),
        "n_zero_m1_reached": sum(1 for g in games if int(g["r0_zero_m1_reached"]) == 1),
        "n_top_tie": sum(1 for g in games if int(g["r0_top_tie"]) == 1),
        "n_top_tie_reached": sum(1 for g in games if int(g["r0_top_tie_reached"]) == 1),
        "n_pos_top_tie_reached": sum(1 for g in games if int(g["r0_pos_top_tie_reached"]) == 1),
        "n_any_tie_reached": sum(1 for g in games if int(g["r0_any_tie_reached"]) == 1),
    }

    return {
        "tag": tag,
        "meta": meta,
        "n_manifest": len(manifest),
        "convergence_by_arm": conv_by_arm,
        "convergence": conv_table,
        "tie_summary": tie_summary,
        "J1": j1,
        "continuity": continuity,
        "J2": j2,
        "J3": {
            "contingencies": j3_contingencies,
            "jaccard": j3_jaccard,
            "jump_or_zero_m1_cases": jump_cases,
        },
    }


def _fmt_j1(b: dict) -> str:
    verd = f"{b['verdict']:11s} | " if "verdict" in b else ""
    dc = b["d_box_ci"]
    return (
        f"{verd}jumps={b['k_jump']:2d}/{b['n_conv']:2d} (nc={b['n_nonconv']:2d}) "
        f"rate={100*b['jump_rate']:5.1f}% CP95=[{100*b['cp95_lo']:5.2f}%, {100*b['cp95_hi']:5.2f}%] | "
        f"d_box med={dc['med']:.6f} max={dc['max']:.4f}"
    )


def _fmt_j2(b: dict) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    verd = f"{b['verdict']:20s} | " if "verdict" in b else ""
    return (
        f"{verd}n={b['n_conv']:2d}/{b['n_total']:2d} (nc={b['n_nonconv']:2d}) | "
        f"med={b['med']:.5f} mean={b['mean']:.5f} exact({cov_pct:5.2f}%)=[{b['lo']:.5f}, {b['hi']:.5f}] "
        f"boot95=[{b['boot_lo']:.5f}, {b['boot_hi']:.5f}]"
    )


def _fmt_delta(b: dict) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    return (
        f"n={b['n_conv4']:2d}/{b['n_total']:2d} | "
        f"med={b['med']:+.5f} mean={b['mean']:+.5f} exact({cov_pct:5.2f}%)=[{b['lo']:+.5f}, {b['hi']:+.5f}] "
        f"boot95=[{b['boot_lo']:+.5f}, {b['boot_hi']:+.5f}] "
        f"(drop>1%={b['n_drop_gt_001']}, rise>1%={b['n_rise_gt_001']}, |d|>5%={b['n_abs_gt_005']})"
    )


def print_report(rep: dict) -> None:
    print(f"=== T17 REPORT: {rep['tag']} (n_games={rep['n_manifest']}, passes={rep['meta']['passes']}) ===")

    print("\n--- Convergence summary by arm [conv_tol=1e-3, strict_tol=1e-4] ---")
    for arm, r in rep["convergence_by_arm"].items():
        print(
            f"  {arm:14s}: nonconv={r['nonconv']:2d}/{r['n']:2d} ({100*r['nonconv_frac']:5.1f}%) "
            f"strict_nc={r['nonconv_strict']:2d} last_nc={r['nonconv_last']:2d} "
            f"med_e_avg={r['med_e_avg']:.2e} max_e_avg={r['max_e_avg']:.2e}"
        )

    print("\n--- J1 (T17-A): Exact R_0 = 0 vs S_0 = 1e-8*range Jump Prevalence (d_box > 0.05) ---")
    for rk in RULE_ORDER:
        sub = rep["J1"][rk]
        print(f"  [{rk} ({sub['role']})]")
        for sc in ("primary_all", "norot_all", "rot_all", "two_stage_all", "natural_all", "sens_reached", "sens_last", "sens_strict_conv"):
            print(f"    {sc:18s}: {_fmt_j1(sub[sc])}")

    print("\n--- Continuity Controls (12-game 3x4 subset): S_0 = 1e-8 vs S_0 = 1e-6 ---")
    for rk in CONT_RULE_ORDER:
        c = rep["continuity"][rk]
        print(f"  [{rk}]")
        print(f"    1e8_vs_1e6         : {_fmt_j1(c['1e8_vs_1e6'])}")
        print(f"    r0_vs_1e6          : {_fmt_j1(c['r0_vs_1e6'])} ids={c['r0_vs_1e6']['jump_ids']}")
        print(f"    r0_vs_1e8 (subset) : {_fmt_j1(c['r0_vs_1e8_on_subset'])} ids={c['r0_vs_1e8_on_subset']['jump_ids']} same={c['same_jumps_1e8_and_1e6']}")

    print("\n--- J2 (T17-B): Intrinsic Cross-Rule Divergence at S_0 = 1e-8*range & Paired Delta ---")
    for ckey, _, _, _ in J2_CONTRASTS:
        sub = rep["J2"][ckey]
        print(f"  [{ckey} ({sub['role']})]")
        print(f"    1e8 primary_all    : {_fmt_j2(sub['primary_all'])}")
        print(f"    1e8 norot / rot    : norot={sub['norot_all']['med']:.5f} [{sub['norot_all']['lo']:.5f},{sub['norot_all']['hi']:.5f}] | rot={sub['rot_all']['med']:.5f} [{sub['rot_all']['lo']:.5f},{sub['rot_all']['hi']:.5f}]")
        print(f"    1e8 sens_reached   : {_fmt_j2(sub['sens_reached'])}")
        print(f"    r0  baseline_all   : {_fmt_j2(sub['r0_all'])}")
        print(f"    delta(1e8 - r0) all: {_fmt_delta(sub['paired_delta_all'])}")
        print(f"    delta zero_m1_r=1  : {_fmt_delta(sub['paired_delta_zero_m1_r1'])}")
        print(f"    delta zero_m1_r=0  : {_fmt_delta(sub['paired_delta_zero_m1_r0'])}")

    ts = rep["tie_summary"]
    print(
        f"\n--- J3 Pass-1 Tie Flags Summary (r0 identical across all 4 rules: "
        f"{ts['n_r0_tie_flags_identical']}/{ts['n_games']}) ---\n"
        f"  zero_m1={ts['n_zero_m1']} (reached={ts['n_zero_m1_reached']}), "
        f"top_tie={ts['n_top_tie']} (reached={ts['n_top_tie_reached']}), "
        f"pos_top_tie_r={ts['n_pos_top_tie_reached']}, any_tie_r={ts['n_any_tie_reached']}"
    )

    print("\n--- J3 Exact 2x2 Fisher Tests per Rule (Jump x Pass-1 Reached Tie Flags) ---")
    for rk in RULE_ORDER:
        print(f"  [{rk}]")
        for fname in ("zero_m1_reached", "top_tie_reached", "pos_top_tie_reached", "zero_m1", "top_tie"):
            c = rep["J3"]["contingencies"][rk][fname]
            r1 = f"{100*c['rate_given_tie']:5.1f}%" if not math.isnan(c["rate_given_tie"]) else "  nan "
            r0 = f"{100*c['rate_given_notie']:5.1f}%" if not math.isnan(c["rate_given_notie"]) else "  nan "
            print(
                f"    {fname:20s}: (J=1,T=1)={c['jump1_tie1']:2d} (J=1,T=0)={c['jump1_tie0']:2d} "
                f"(J=0,T=1)={c['jump0_tie1']:2d} (J=0,T=0)={c['jump0_tie0']:2d} | "
                f"P(J|T=1)={r1} P(J|T=0)={r0} | p(2s)={c['fisher_p_two_sided']:.4g} p(>)={c['fisher_p_greater']:.4g}"
            )

    print("\n--- J3 Cross-Rule Jaccard Overlap of Jumping Games (d_box(r0, 1e-8) > 0.05) ---")
    for k, j in rep["J3"]["jaccard"].items():
        jac_s = f"{j['jaccard']:.4f}" if not math.isnan(j["jaccard"]) else "  nan "
        print(
            f"  {k:18s}: |A|={j['n_a']:2d} |B|={j['n_b']:2d} |A&B|={j['n_inter']:2d} |A|B|={j['n_union']:2d} "
            f"Jaccard={jac_s} agree={j['exact_agree']:2d}/{j['n_universe']:2d} ({100*j['agree_rate']:5.1f}%)"
        )

    cases = rep["J3"]["jump_or_zero_m1_cases"]
    if cases:
        print(f"\n--- Detailed Jump / zero_m1_reached Cases ({len(cases)} games) ---")
        for r in cases:
            print(
                f"  {r['id']:11s} {r['family']:9s}/{r['trait']:5s} (cont={r['in_cont_subset']}) "
                f"cfr+={r['d_cfrplus']:.4f} half={r['d_half']:.4f} dcfr={r['d_dcfr']:.4f} lcfr={r['d_lcfr']:.4f} | "
                f"nJ={r['n_rules_jump']} z_r={r['r0_zero_m1_reached']} t_r={r['r0_top_tie_reached']} "
                f"min_r|m1|={r['r0_min_reached_m1_over_range']:.2e}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--write-json", action="store_true")
    args = ap.parse_args()
    rep = analyze(args.tag)
    print_report(rep)
    if args.write_json:
        out = RESULTS / f"th17-{args.tag}-summary.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")
        if args.tag == "main":
            out_alias = RESULTS / "th17-summary.json"
            out_alias.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"Wrote {out_alias}")


if __name__ == "__main__":
    main()
