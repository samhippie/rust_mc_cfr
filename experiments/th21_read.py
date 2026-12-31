"""Topic T21 reader: Exact 2x2 DCFR (alpha x neg_mode) factorial verdicts (P1-P3) & r0_zero_m1_reached test (P4).

Implements all pre-registered specifications from topics/theory/batch-08/T21.md
and review/pre-run-review.md:
  1. Exact >=95% symmetric order-statistic binomial CI for the median (0-based [16, 31]
     for n = 48, exact coverage 97.07%), with 10,000-resample bootstrap 95% CI alongside.
  2. P1 (neg_mode main effect at alpha=None): med(d_box(A0_B0_1e8, A0_FL_1e8))
     - MAJOR_DRIVER (>0.03): CI lo > 0.03
     - NEGLIGIBLE (<=0.01):  CI hi <= 0.01
     - INTERMEDIATE / UNDECIDED: otherwise
  3. P2 (alpha main effect at hard_floor): med(d_box(A1_FL_1e8, A0_FL_1e8))
     - Same thresholds as P1.
  4. P3 (Non-additivity / 2D polytope geometry via paired triangle excess):
     I_excess = d_box(A0_B0, A0_FL) + d_box(A1_FL, A0_FL) - d_box(A1_B0, A0_FL) at 1e-8
     - NON-ADDITIVE / ORTHOGONAL: CI lo > 0.01
     - APPROXIMATELY ADDITIVE:    CI wholly in [-0.01, +0.01]
     - UNDECIDED:                 otherwise
     Plus structured diagnostics: paired Delta_neg = d(A1_B0, A0_FL) - d(A1_FL, A0_FL),
     paired Delta_alpha = d(A1_B0, A0_FL) - d(A0_B0, A0_FL), and all C(4,2) = 6 pairwise 1e-8 medians.
  5. P4 (r0_zero_m1_reached association with R_0=0 vs 1e-8 jumps, primary > 0.05):
     Tree-level two-sided Fisher exact test (alpha=0.05) on "any arm jumps d_box > 0.05"
     comparing r0_zero_m1_reached = 1 vs 0, exact Clopper-Pearson 95% CIs, > 0.01 threshold,
     per-arm (A1_B0, A1_FL, A0_B0, A0_FL) rates, stratified floor=True vs beta=0,
     r0_zero_m1_unreached_only 3-stratum breakdown, and full per-game table (> 0.01).
  6. Raw full float64 stored in JSON (no premature rounding).
  7. Strictly separates non-convergence (e_avg > 1e-3, plus strict > 1e-4); never plugs d=1.0.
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

RULE_ORDER: tuple[str, ...] = ("A1_B0", "A1_FL", "A0_B0", "A0_FL")
FLOOR_RULES: tuple[str, ...] = ("A1_FL", "A0_FL")
BETA0_RULES: tuple[str, ...] = ("A1_B0", "A0_B0")

ARM_ORDER: list[str] = [
    "A1_B0_r0",
    "A1_B0_1e8",
    "A1_FL_r0",
    "A1_FL_1e8",
    "A0_B0_r0",
    "A0_B0_1e8",
    "A0_FL_r0",
    "A0_FL_1e8",
]

R0_VS_1E8_KIND: dict[str, str] = {
    "A1_B0": "P4_A1_B0_r0_vs_1e8",
    "A1_FL": "P4_A1_FL_r0_vs_1e8",
    "A0_B0": "P4_A0_B0_r0_vs_1e8",
    "A0_FL": "P4_A0_FL_r0_vs_1e8",
}

# All C(4, 2) = 6 pairwise 1e-8 and paired r0 contrasts
ALL_1E8_PAIRS: list[tuple[str, str, str]] = [
    ("A0_B0_vs_A0_FL", "P1_A0_B0_vs_A0_FL_1e8", "base_A0_B0_vs_A0_FL_r0"),
    ("A1_FL_vs_A0_FL", "P2_A1_FL_vs_A0_FL_1e8", "base_A1_FL_vs_A0_FL_r0"),
    ("A1_B0_vs_A0_FL", "pair_A1_B0_vs_A0_FL_1e8", "base_A1_B0_vs_A0_FL_r0"),
    ("A1_B0_vs_A1_FL", "pair_A1_B0_vs_A1_FL_1e8", "base_A1_B0_vs_A1_FL_r0"),
    ("A1_B0_vs_A0_B0", "pair_A1_B0_vs_A0_B0_1e8", "base_A1_B0_vs_A0_B0_r0"),
    ("A1_FL_vs_A0_B0", "pair_A1_FL_vs_A0_B0_1e8", "base_A1_FL_vs_A0_B0_r0"),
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
    For n = 48 and alpha = 0.05: lo_idx = 16, hi_idx = 31 (1-based [17, 32]), exact_coverage = 97.07%.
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
    seed: int = 21_2026,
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


def verdict_p1_p2(ci_lo: float, ci_hi: float, nonconv_frac: float, cov: float = 1.0) -> str:
    """P1 / P2 main-effect verdict on median d_box at S_0 = 1e-8 * range:
      - MAJOR DRIVER (>0.03):      cov >= 0.95 & nonconv_frac < 0.20 & CI lo > 0.03
      - NEGLIGIBLE (<=0.01):       cov >= 0.95 & nonconv_frac < 0.20 & CI hi <= 0.01
      - INTERMEDIATE / UNDECIDED:  otherwise
    """
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20 or cov < 0.95:
        return "INTERMEDIATE / UNDECIDED"
    if ci_lo > 0.03:
        return "MAJOR DRIVER (>0.03)"
    if ci_hi <= 0.01:
        return "NEGLIGIBLE (<=0.01)"
    return "INTERMEDIATE / UNDECIDED"


def verdict_p3(ci_lo: float, ci_hi: float, nonconv_frac: float, cov: float = 1.0) -> str:
    """P3 paired triangle-excess non-additivity verdict:
      I_excess = d_box(A0_B0, A0_FL) + d_box(A1_FL, A0_FL) - d_box(A1_B0, A0_FL)
      - NON-ADDITIVE / ORTHOGONAL: cov >= 0.95 & nonconv_frac < 0.20 & CI lo > 0.01
      - APPROXIMATELY ADDITIVE:    cov >= 0.95 & nonconv_frac < 0.20 & -0.01 <= CI lo & CI hi <= 0.01
      - UNDECIDED:                 otherwise
    """
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20 or cov < 0.95:
        return "UNDECIDED"
    if ci_lo > 0.01:
        return "NON-ADDITIVE / ORTHOGONAL"
    if ci_lo >= -0.01 and ci_hi <= 0.01:
        return "APPROXIMATELY ADDITIVE"
    return "UNDECIDED"


def verdict_p4(
    p_two_sided: float,
    nonconv_frac: float,
    rate_t1: float,
    rate_t0: float,
) -> tuple[str, str]:
    """P4 two-sided Fisher exact test verdict (alpha = 0.05):
      - ASSOCIATED:            nonconv_frac < 0.20 & p_two_sided < 0.05 (with direction)
      - NO CLEAR ASSOCIATION:  nonconv_frac < 0.20 & p_two_sided >= 0.05
      - UNDECIDED:             nonconv_frac >= 0.20 or nan
    Returns (verdict, direction_label).
    """
    if math.isnan(p_two_sided) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED", "undecided"
    if math.isnan(rate_t1) or math.isnan(rate_t0):
        direction = "degenerate"
    elif rate_t1 > rate_t0:
        direction = "higher in reached=1"
    elif rate_t1 < rate_t0:
        direction = "higher in reached=0"
    else:
        direction = "equal"
    if p_two_sided < 0.05:
        return "ASSOCIATED", direction
    return "NO CLEAR ASSOCIATION", direction


def fmt_ci(values: list[float]) -> dict:
    """Return full-precision float64 summary statistics and exact/bootstrap median CIs."""
    arr = [float(v) for v in values if not math.isnan(v)]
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
        "med": float(med),
        "mean": float(np.mean(arr)),
        "lo": float(lo),
        "hi": float(hi),
        "cov": float(cov),
        "lo_idx": int(lo_idx),
        "hi_idx": int(hi_idx),
        "boot_lo": float(blo),
        "boot_hi": float(bhi),
        "p25": float(np.quantile(arr, 0.25)),
        "p75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def contingency_2x2(rows: list[dict], jump_col: str, tie_col: str) -> dict:
    """Exact 2x2 contingency table of jump (0/1) x tie (0/1) with Fisher's exact test & CP95 CIs."""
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
    _, p_less = fisher_exact([[j1_t1, j1_t0], [j0_t1, j0_t0]], alternative="less")

    rate_t1 = (j1_t1 / n_t1) if n_t1 > 0 else math.nan
    rate_t0 = (j1_t0 / n_t0) if n_t0 > 0 else math.nan
    cp_t1 = clopper_pearson_ci(j1_t1, n_t1) if n_t1 > 0 else (math.nan, math.nan, math.nan)
    cp_t0 = clopper_pearson_ci(j1_t0, n_t0) if n_t0 > 0 else (math.nan, math.nan, math.nan)
    cp_all = clopper_pearson_ci(n_j1, n_tot) if n_tot > 0 else (math.nan, math.nan, math.nan)

    return {
        "n_total": n_tot,
        "n_jump": n_j1,
        "rate_all": float(cp_all[0]) if n_tot > 0 else math.nan,
        "cp_all": [float(cp_all[1]), float(cp_all[2])] if n_tot > 0 else [math.nan, math.nan],
        "n_tie": n_t1,
        "n_notie": n_t0,
        "jump1_tie1": j1_t1,
        "jump1_tie0": j1_t0,
        "jump0_tie1": j0_t1,
        "jump0_tie0": j0_t0,
        "rate_given_tie": float(rate_t1) if not math.isnan(rate_t1) else math.nan,
        "cp_given_tie": [float(cp_t1[1]), float(cp_t1[2])] if n_t1 > 0 else [math.nan, math.nan],
        "rate_given_notie": float(rate_t0) if not math.isnan(rate_t0) else math.nan,
        "cp_given_notie": [float(cp_t0[1]), float(cp_t0[2])] if n_t0 > 0 else [math.nan, math.nan],
        "fisher_p_two_sided": float(p_two),
        "fisher_p_greater": float(p_greater),
        "fisher_p_less": float(p_less),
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
        "jaccard": float(jac) if not math.isnan(jac) else math.nan,
        "exact_agree": exact_agree,
        "agree_rate": float(agree_rate) if not math.isnan(agree_rate) else math.nan,
        "both": inter,
        "only_a": only_a,
        "only_b": only_b,
    }


def analyze(tag: str) -> dict:
    games = read_csv(RESULTS / f"th21-{tag}-games.csv")
    runs = read_csv(RESULTS / f"th21-{tag}-runs.csv")
    pairs = read_csv(RESULTS / f"th21-{tag}-pairs.csv")
    manifest = read_csv(RESULTS / f"th21-{tag}-manifest.csv")
    meta = json.loads((RESULTS / f"th21-{tag}-meta.json").read_text(encoding="utf-8"))

    pair_lookup = {(p["id"], p["kind"]): p for p in pairs}

    # 1. Convergence summary per arm and per (family, trait, arm) — full float64!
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
                    "nonconv_frac": float(nc / len(sub)),
                    "nonconv_strict": nc_s,
                    "nonconv_last": nc_l,
                    "med_e_avg": float(np.median(e_avgs)),
                    "max_e_avg": float(np.max(e_avgs)),
                    "med_e_last": float(np.median(e_lasts)),
                })

    conv_by_arm = {}
    for arm in ARM_ORDER:
        sub = [r for r in runs if r["arm"] == arm]
        if not sub:
            continue
        nc = sum(1 for r in sub if int(r["converged"]) == 0)
        nc_s = sum(1 for r in sub if int(r["converged_strict"]) == 0)
        nc_l = sum(1 for r in sub if int(r["converged_last"]) == 0)
        e_avgs = [_f(r["e_avg"]) for r in sub]
        e_lasts = [_f(r["e_last"]) for r in sub]
        conv_by_arm[arm] = {
            "n": len(sub),
            "nonconv": nc,
            "nonconv_frac": float(nc / len(sub)),
            "nonconv_strict": nc_s,
            "nonconv_last": nc_l,
            "med_e_avg": float(np.median(e_avgs)),
            "max_e_avg": float(np.max(e_avgs)),
            "med_e_last": float(np.median(e_lasts)),
        }

    # Helper for pairwise distance blocks (P1, P2, all 6 pairwise)
    def div_block(
        kind: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
        with_verdict: bool = False,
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
            "nonconv_frac": float(nc_frac) if not math.isnan(nc_frac) else math.nan,
            **st,
        }
        if with_verdict:
            out["verdict"] = verdict_p1_p2(st["lo"], st["hi"], nc_frac, st["cov"]) if n_conv else "INTERMEDIATE / UNDECIDED"
        return out

    # 2. P1 (neg_mode at alpha=None: A0_B0 vs A0_FL at 1e-8) & P2 (alpha at floor=True: A1_FL vs A0_FL at 1e-8)
    p1_res = {
        "line": "P1",
        "contrast": "d_box(A0_B0_1e8, A0_FL_1e8)",
        "primary_all": div_block("P1_A0_B0_vs_A0_FL_1e8", with_verdict=True),
        "norot_all": div_block("P1_A0_B0_vs_A0_FL_1e8", trait_filter="norot", with_verdict=True),
        "rot_all": div_block("P1_A0_B0_vs_A0_FL_1e8", trait_filter="rot", with_verdict=True),
        "two_stage_all": div_block("P1_A0_B0_vs_A0_FL_1e8", fam_filter="two_stage", with_verdict=True),
        "natural_all": div_block("P1_A0_B0_vs_A0_FL_1e8", fam_filter="natural", with_verdict=True),
        "sens_reached": div_block("P1_A0_B0_vs_A0_FL_1e8", dist_col="d_box_reached", with_verdict=True),
        "sens_strict_conv": div_block("P1_A0_B0_vs_A0_FL_1e8", conv_col="all_conv_strict", with_verdict=True),
        "r0_baseline": div_block("base_A0_B0_vs_A0_FL_r0", with_verdict=False),
    }

    p2_res = {
        "line": "P2",
        "contrast": "d_box(A1_FL_1e8, A0_FL_1e8)",
        "primary_all": div_block("P2_A1_FL_vs_A0_FL_1e8", with_verdict=True),
        "norot_all": div_block("P2_A1_FL_vs_A0_FL_1e8", trait_filter="norot", with_verdict=True),
        "rot_all": div_block("P2_A1_FL_vs_A0_FL_1e8", trait_filter="rot", with_verdict=True),
        "two_stage_all": div_block("P2_A1_FL_vs_A0_FL_1e8", fam_filter="two_stage", with_verdict=True),
        "natural_all": div_block("P2_A1_FL_vs_A0_FL_1e8", fam_filter="natural", with_verdict=True),
        "sens_reached": div_block("P2_A1_FL_vs_A0_FL_1e8", dist_col="d_box_reached", with_verdict=True),
        "sens_strict_conv": div_block("P2_A1_FL_vs_A0_FL_1e8", conv_col="all_conv_strict", with_verdict=True),
        "r0_baseline": div_block("base_A1_FL_vs_A0_FL_r0", with_verdict=False),
    }

    # 3. P3: Paired triangle excess I_excess = d(A0_B0, A0_FL) + d(A1_FL, A0_FL) - d(A1_B0, A0_FL)
    def i_excess_block(
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
        use_r0: bool = False,
        with_verdict: bool = True,
    ) -> dict:
        k_p1 = "base_A0_B0_vs_A0_FL_r0" if use_r0 else "P1_A0_B0_vs_A0_FL_1e8"
        k_p2 = "base_A1_FL_vs_A0_FL_r0" if use_r0 else "P2_A1_FL_vs_A0_FL_1e8"
        k_diag = "base_A1_B0_vs_A0_FL_r0" if use_r0 else "pair_A1_B0_vs_A0_FL_1e8"
        vals: list[float] = []
        n_tot = 0
        n_conv = 0
        for g in games:
            if fam_filter is not None and g["family"] != fam_filter:
                continue
            if trait_filter is not None and g["trait"] != trait_filter:
                continue
            p1 = pair_lookup.get((g["id"], k_p1))
            p2 = pair_lookup.get((g["id"], k_p2))
            pd = pair_lookup.get((g["id"], k_diag))
            if not (p1 and p2 and pd):
                continue
            n_tot += 1
            if int(p1[conv_col]) == 1 and int(p2[conv_col]) == 1 and int(pd[conv_col]) == 1:
                n_conv += 1
                vals.append(_f(p1[dist_col]) + _f(p2[dist_col]) - _f(pd[dist_col]))
        n_nonconv = n_tot - n_conv
        nc_frac = (n_nonconv / n_tot) if n_tot else math.nan
        st = fmt_ci(vals)
        out = {
            "dist_col": dist_col,
            "use_r0": use_r0,
            "n_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_nonconv,
            "nonconv_frac": float(nc_frac) if not math.isnan(nc_frac) else math.nan,
            "n_gt_001": sum(1 for v in vals if v > 0.01),
            "n_lt_m001": sum(1 for v in vals if v < -0.01),
            "n_in_band": sum(1 for v in vals if -0.01 <= v <= 0.01),
            **st,
        }
        if with_verdict:
            out["verdict"] = verdict_p3(st["lo"], st["hi"], nc_frac, st["cov"]) if n_conv else "UNDECIDED"
        return out

    p3_res = {
        "line": "P3",
        "formula": "d_box(A0_B0, A0_FL) + d_box(A1_FL, A0_FL) - d_box(A1_B0, A0_FL)",
        "primary_all": i_excess_block(with_verdict=True),
        "norot_all": i_excess_block(trait_filter="norot", with_verdict=True),
        "rot_all": i_excess_block(trait_filter="rot", with_verdict=True),
        "two_stage_all": i_excess_block(fam_filter="two_stage", with_verdict=True),
        "natural_all": i_excess_block(fam_filter="natural", with_verdict=True),
        "sens_reached": i_excess_block(dist_col="d_box_reached", with_verdict=True),
        "sens_strict_conv": i_excess_block(conv_col="all_conv_strict", with_verdict=True),
        "r0_baseline": i_excess_block(use_r0=True, with_verdict=False),
    }

    # Structured P3 diagnostics: paired Delta_neg, Delta_alpha, plus interaction contrasts
    def paired_diff_block(
        kind_a: str,
        kind_b: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
    ) -> dict:
        """Paired difference d(kind_a) - d(kind_b)."""
        vals: list[float] = []
        n_tot = 0
        n_conv = 0
        for g in games:
            if fam_filter is not None and g["family"] != fam_filter:
                continue
            if trait_filter is not None and g["trait"] != trait_filter:
                continue
            pa = pair_lookup.get((g["id"], kind_a))
            pb = pair_lookup.get((g["id"], kind_b))
            if not (pa and pb):
                continue
            n_tot += 1
            if int(pa[conv_col]) == 1 and int(pb[conv_col]) == 1:
                n_conv += 1
                vals.append(_f(pa[dist_col]) - _f(pb[dist_col]))
        st = fmt_ci(vals)
        return {
            "kind_a": kind_a,
            "kind_b": kind_b,
            "dist_col": dist_col,
            "n_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_tot - n_conv,
            "n_pos_gt_001": sum(1 for v in vals if v > 0.01),
            "n_neg_lt_m001": sum(1 for v in vals if v < -0.01),
            "n_pos_gt_1e6": sum(1 for v in vals if v > 1e-6),
            "n_neg_lt_m1e6": sum(1 for v in vals if v < -1e-6),
            **st,
        }

    # Delta_neg   = d(A1_B0, A0_FL) - d(A1_FL, A0_FL)  [positive = beta=0 -> floor moves closer to A0_FL]
    # Delta_alpha = d(A1_B0, A0_FL) - d(A0_B0, A0_FL)  [positive = alpha=1.5 -> None moves closer to A0_FL]
    p3_structured = {
        "Delta_neg": {
            "formula": "d_box(A1_B0, A0_FL) - d_box(A1_FL, A0_FL)",
            "all": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P2_A1_FL_vs_A0_FL_1e8"),
            "norot": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P2_A1_FL_vs_A0_FL_1e8", trait_filter="norot"),
            "rot": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P2_A1_FL_vs_A0_FL_1e8", trait_filter="rot"),
            "two_stage": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P2_A1_FL_vs_A0_FL_1e8", fam_filter="two_stage"),
            "natural": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P2_A1_FL_vs_A0_FL_1e8", fam_filter="natural"),
            "sens_reached": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P2_A1_FL_vs_A0_FL_1e8", dist_col="d_box_reached"),
        },
        "Delta_alpha": {
            "formula": "d_box(A1_B0, A0_FL) - d_box(A0_B0, A0_FL)",
            "all": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8"),
            "norot": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8", trait_filter="norot"),
            "rot": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8", trait_filter="rot"),
            "two_stage": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8", fam_filter="two_stage"),
            "natural": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8", fam_filter="natural"),
            "sens_reached": paired_diff_block("pair_A1_B0_vs_A0_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8", dist_col="d_box_reached"),
        },
        "diff_neg_by_alpha": {
            "formula": "d_box(A1_B0, A1_FL) - d_box(A0_B0, A0_FL)",
            "all": paired_diff_block("pair_A1_B0_vs_A1_FL_1e8", "P1_A0_B0_vs_A0_FL_1e8"),
        },
        "diff_alpha_by_neg": {
            "formula": "d_box(A1_B0, A0_B0) - d_box(A1_FL, A0_FL)",
            "all": paired_diff_block("pair_A1_B0_vs_A0_B0_1e8", "P2_A1_FL_vs_A0_FL_1e8"),
        },
    }

    # All C(4, 2) = 6 pairwise 1e-8 medians (+ r0 baselines)
    all_pairwise_1e8: dict[str, dict] = {}
    for pkey, k1e8, kr0 in ALL_1E8_PAIRS:
        all_pairwise_1e8[pkey] = {
            "all": div_block(k1e8, with_verdict=False),
            "norot": div_block(k1e8, trait_filter="norot", with_verdict=False),
            "rot": div_block(k1e8, trait_filter="rot", with_verdict=False),
            "two_stage": div_block(k1e8, fam_filter="two_stage", with_verdict=False),
            "natural": div_block(k1e8, fam_filter="natural", with_verdict=False),
            "sens_reached": div_block(k1e8, dist_col="d_box_reached", with_verdict=False),
            "r0_all": div_block(kr0, with_verdict=False),
        }

    # 4. P4: r0_zero_m1_reached association with R_0 = 0 vs 1e-8 jumps (primary: any arm > 0.05)
    tree_jump_rows: list[dict] = []
    for g in games:
        gid = g["id"]
        p_by_rk = {rk: pair_lookup[(gid, R0_VS_1E8_KIND[rk])] for rk in RULE_ORDER}
        all_conv = int(all(int(p_by_rk[rk]["all_conv"]) == 1 for rk in RULE_ORDER))
        all_conv_strict = int(all(int(p_by_rk[rk]["all_conv_strict"]) == 1 for rk in RULE_ORDER))
        floor_conv = int(all(int(p_by_rk[rk]["all_conv"]) == 1 for rk in FLOOR_RULES))
        beta0_conv = int(all(int(p_by_rk[rk]["all_conv"]) == 1 for rk in BETA0_RULES))

        z = int(g["r0_zero_m1"])
        zr = int(g["r0_zero_m1_reached"])
        zu = int(g.get("r0_zero_m1_unreached_only", int(z == 1 and zr == 0)))
        if zr == 1:
            stratum = "zero_m1_reached"
        elif zu == 1:
            stratum = "zero_m1_unreached_only"
        else:
            stratum = "no_zero_m1"

        row = {
            "id": gid,
            "family": g["family"],
            "trait": g["trait"],
            "all_conv": all_conv,
            "all_conv_strict": all_conv_strict,
            "floor_conv": floor_conv,
            "beta0_conv": beta0_conv,
            "r0_zero_m1": z,
            "r0_zero_m1_reached": zr,
            "r0_zero_m1_unreached_only": zu,
            "r0_top_tie_reached": int(g["r0_top_tie_reached"]),
            "r0_pos_top_tie_reached": int(g["r0_pos_top_tie_reached"]),
            "zero_m1_stratum": stratum,
            "any_j005": int(any(int(p_by_rk[rk]["jump_005"]) == 1 for rk in RULE_ORDER)),
            "any_j005_reached": int(any(int(p_by_rk[rk]["jump_005_reached"]) == 1 for rk in RULE_ORDER)),
            "any_j002": int(any(int(p_by_rk[rk]["jump_002"]) == 1 for rk in RULE_ORDER)),
            "any_j001": int(any(int(p_by_rk[rk]["jump_001"]) == 1 for rk in RULE_ORDER)),
            "any_j001_reached": int(any(int(p_by_rk[rk]["jump_001_reached"]) == 1 for rk in RULE_ORDER)),
            "floor_j005": int(any(int(p_by_rk[rk]["jump_005"]) == 1 for rk in FLOOR_RULES)),
            "floor_j001": int(any(int(p_by_rk[rk]["jump_001"]) == 1 for rk in FLOOR_RULES)),
            "beta0_j005": int(any(int(p_by_rk[rk]["jump_005"]) == 1 for rk in BETA0_RULES)),
            "beta0_j001": int(any(int(p_by_rk[rk]["jump_001"]) == 1 for rk in BETA0_RULES)),
        }
        for rk in RULE_ORDER:
            row[f"j005_{rk}"] = int(p_by_rk[rk]["jump_005"])
            row[f"j001_{rk}"] = int(p_by_rk[rk]["jump_001"])
            row[f"d_{rk}"] = _f(p_by_rk[rk]["d_box"])
        tree_jump_rows.append(row)

    def fisher_block(
        rows_all: list[dict],
        conv_col: str,
        jump_col: str,
        tie_col: str,
        with_verdict: bool = False,
    ) -> dict:
        n_tot = len(rows_all)
        conv = [r for r in rows_all if int(r[conv_col]) == 1]
        n_conv = len(conv)
        n_nc = n_tot - n_conv
        nc_frac = (n_nc / n_tot) if n_tot else math.nan
        ct = contingency_2x2(conv, jump_col, tie_col)
        out = {
            "n_games_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_nc,
            "nonconv_frac": float(nc_frac) if not math.isnan(nc_frac) else math.nan,
            **ct,
        }
        if with_verdict:
            verd, direc = verdict_p4(
                ct["fisher_p_two_sided"], nc_frac, ct["rate_given_tie"], ct["rate_given_notie"]
            )
            out["verdict"] = verd
            out["direction"] = direc
        return out

    p4_primary = fisher_block(tree_jump_rows, "all_conv", "any_j005", "r0_zero_m1_reached", with_verdict=True)
    p4_tree_level = {
        "primary_any_j005_x_zero_m1_reached": p4_primary,
        "any_j001_x_zero_m1_reached": fisher_block(tree_jump_rows, "all_conv", "any_j001", "r0_zero_m1_reached", with_verdict=True),
        "any_j005_reached_x_zero_m1_reached": fisher_block(tree_jump_rows, "all_conv", "any_j005_reached", "r0_zero_m1_reached", with_verdict=True),
        "any_j005_strict_x_zero_m1_reached": fisher_block(tree_jump_rows, "all_conv_strict", "any_j005", "r0_zero_m1_reached", with_verdict=True),
        "any_j005_x_zero_m1_unreached_only": fisher_block(tree_jump_rows, "all_conv", "any_j005", "r0_zero_m1_unreached_only", with_verdict=False),
        "any_j001_x_zero_m1_unreached_only": fisher_block(tree_jump_rows, "all_conv", "any_j001", "r0_zero_m1_unreached_only", with_verdict=False),
        "any_j005_x_zero_m1": fisher_block(tree_jump_rows, "all_conv", "any_j005", "r0_zero_m1", with_verdict=False),
        "any_j005_x_top_tie_reached": fisher_block(tree_jump_rows, "all_conv", "any_j005", "r0_top_tie_reached", with_verdict=False),
        "floor_j005_x_zero_m1_reached": fisher_block(tree_jump_rows, "floor_conv", "floor_j005", "r0_zero_m1_reached", with_verdict=True),
        "floor_j001_x_zero_m1_reached": fisher_block(tree_jump_rows, "floor_conv", "floor_j001", "r0_zero_m1_reached", with_verdict=True),
        "beta0_j005_x_zero_m1_reached": fisher_block(tree_jump_rows, "beta0_conv", "beta0_j005", "r0_zero_m1_reached", with_verdict=True),
        "beta0_j001_x_zero_m1_reached": fisher_block(tree_jump_rows, "beta0_conv", "beta0_j001", "r0_zero_m1_reached", with_verdict=True),
    }

    # Per-arm jump rates (>0.05, >0.02, >0.01) & per-arm Fisher tests
    def arm_jump_block(
        kind: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
        j005_col: str = "jump_005",
        j002_col: str = "jump_002",
        j001_col: str = "jump_001",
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
        n_nc = n_tot - n_conv
        k005 = sum(1 for p in conv if int(p[j005_col]) == 1)
        k002 = sum(1 for p in conv if int(p[j002_col]) == 1)
        k001 = sum(1 for p in conv if int(p[j001_col]) == 1)
        p005, lo005, hi005 = clopper_pearson_ci(k005, n_conv)
        p002, lo002, hi002 = clopper_pearson_ci(k002, n_conv)
        p001, lo001, hi001 = clopper_pearson_ci(k001, n_conv)
        return {
            "kind": kind,
            "n_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_nc,
            "nonconv_frac": float(n_nc / n_tot) if n_tot else math.nan,
            "k_jump_005": k005,
            "rate_005": float(p005),
            "cp95_005": [float(lo005), float(hi005)],
            "k_jump_002": k002,
            "rate_002": float(p002),
            "cp95_002": [float(lo002), float(hi002)],
            "k_jump_001": k001,
            "rate_001": float(p001),
            "cp95_001": [float(lo001), float(hi001)],
            "d_box_ci": fmt_ci([_f(p[dist_col]) for p in conv]),
        }

    p4_per_arm: dict[str, dict] = {}
    conv_ids_by_rule: dict[str, set[str]] = {}
    jump005_ids_by_rule: dict[str, set[str]] = {}
    jump001_ids_by_rule: dict[str, set[str]] = {}

    for rk in RULE_ORDER:
        kind = R0_VS_1E8_KIND[rk]
        rows_conv = [p for p in pairs if p["kind"] == kind and int(p["all_conv"]) == 1]
        conv_ids_by_rule[rk] = {p["id"] for p in rows_conv}
        jump005_ids_by_rule[rk] = {p["id"] for p in rows_conv if int(p["jump_005"]) == 1}
        jump001_ids_by_rule[rk] = {p["id"] for p in rows_conv if int(p["jump_001"]) == 1}
        p4_per_arm[rk] = {
            "all": arm_jump_block(kind),
            "norot": arm_jump_block(kind, trait_filter="norot"),
            "rot": arm_jump_block(kind, trait_filter="rot"),
            "two_stage": arm_jump_block(kind, fam_filter="two_stage"),
            "natural": arm_jump_block(kind, fam_filter="natural"),
            "sens_reached": arm_jump_block(
                kind,
                dist_col="d_box_reached",
                j005_col="jump_005_reached",
                j002_col="jump_002_reached",
                j001_col="jump_001_reached",
            ),
            "sens_strict_conv": arm_jump_block(kind, conv_col="all_conv_strict"),
            "fisher_j005_x_zero_m1_reached": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1_reached"),
            "fisher_j001_x_zero_m1_reached": contingency_2x2(rows_conv, "jump_001", "r0_zero_m1_reached"),
            "fisher_j005_x_zero_m1_unreached_only": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1_unreached_only"),
            "fisher_j005_x_top_tie_reached": contingency_2x2(rows_conv, "jump_005", "r0_top_tie_reached"),
        }

    # 3-stratum breakdown: zero_m1_reached vs zero_m1_unreached_only vs no_zero_m1
    stratum_breakdown: dict[str, dict] = {}
    conv_trees = [r for r in tree_jump_rows if r["all_conv"] == 1]
    for st_name in ("zero_m1_reached", "zero_m1_unreached_only", "no_zero_m1"):
        sub = [r for r in conv_trees if r["zero_m1_stratum"] == st_name]
        n_s = len(sub)
        entry: dict = {"n_trees": n_s}
        for key in ("any_j005", "any_j001", "floor_j005", "floor_j001", "beta0_j005", "beta0_j001"):
            k = sum(int(r[key]) for r in sub)
            p_h, lo, hi = clopper_pearson_ci(k, n_s) if n_s > 0 else (math.nan, math.nan, math.nan)
            entry[key] = {"k": k, "n": n_s, "rate": float(p_h), "cp95": [float(lo), float(hi)]}
        for rk in RULE_ORDER:
            for thr in ("j005", "j001"):
                col = f"{thr}_{rk}"
                k = sum(int(r[col]) for r in sub)
                p_h, lo, hi = clopper_pearson_ci(k, n_s) if n_s > 0 else (math.nan, math.nan, math.nan)
                entry[col] = {"k": k, "n": n_s, "rate": float(p_h), "cp95": [float(lo), float(hi)]}
        stratum_breakdown[st_name] = entry

    # Cross-arm Jaccard overlap (>0.05 and >0.01)
    jaccard_005: dict[str, dict] = {}
    jaccard_001: dict[str, dict] = {}
    for i, ra in enumerate(RULE_ORDER):
        for rb in RULE_ORDER[i + 1:]:
            univ = conv_ids_by_rule[ra] & conv_ids_by_rule[rb]
            jaccard_005[f"{ra}_vs_{rb}"] = jaccard_overlap(
                jump005_ids_by_rule[ra] & univ, jump005_ids_by_rule[rb] & univ, len(univ)
            )
            jaccard_001[f"{ra}_vs_{rb}"] = jaccard_overlap(
                jump001_ids_by_rule[ra] & univ, jump001_ids_by_rule[rb] & univ, len(univ)
            )

    # Full per-game table of EVERY game with d_box(r0, 1e8) > 0.01 on ANY arm
    tail_cases = []
    for g in games:
        gid = g["id"]
        d_by_rule = {}
        j005_by_rule = {}
        for rk in RULE_ORDER:
            p = pair_lookup.get((gid, R0_VS_1E8_KIND[rk]))
            d_by_rule[rk] = _f(p["d_box"]) if p else math.nan
            j005_by_rule[rk] = int(p["jump_005"]) if p else 0
        max_d = max(v for v in d_by_rule.values() if not math.isnan(v))
        if max_d > 0.01:
            z = int(g["r0_zero_m1"])
            zr = int(g["r0_zero_m1_reached"])
            zu = int(g.get("r0_zero_m1_unreached_only", int(z == 1 and zr == 0)))
            rec_out = {
                "id": gid,
                "family": g["family"],
                "mode": g["mode"],
                "trait": g["trait"],
                "nodes": int(g["nodes"]),
                "box_diag": _f(g["box_diag"]),
                "max_d_box": float(max_d),
                "n_rules_gt_005": sum(j005_by_rule.values()),
                "r0_zero_m1": z,
                "r0_zero_m1_reached": zr,
                "r0_zero_m1_unreached_only": zu,
                "r0_top_tie_reached": int(g["r0_top_tie_reached"]),
                "r0_tie_flags_identical": int(g["r0_tie_flags_identical"]),
                "r0_min_reached_m1_over_range": _f(g["r0_min_reached_max_abs_m1_over_range"]),
            }
            for rk in RULE_ORDER:
                rec_out[f"d_{rk}"] = float(d_by_rule[rk])
                rec_out[f"j005_{rk}"] = int(j005_by_rule[rk])
            tail_cases.append(rec_out)
    tail_cases.sort(key=lambda r: (-r["max_d_box"], r["id"]))

    tie_summary = {
        "n_games": len(games),
        "n_r0_tie_flags_identical": sum(int(g["r0_tie_flags_identical"]) for g in games),
        "n_zero_m1": sum(1 for g in games if int(g["r0_zero_m1"]) == 1),
        "n_zero_m1_reached": sum(1 for g in games if int(g["r0_zero_m1_reached"]) == 1),
        "n_zero_m1_unreached_only": sum(
            1 for g in games if int(g["r0_zero_m1"]) == 1 and int(g["r0_zero_m1_reached"]) == 0
        ),
        "n_no_zero_m1": sum(1 for g in games if int(g["r0_zero_m1"]) == 0),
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
        "P1": p1_res,
        "P2": p2_res,
        "P3": p3_res,
        "P3_structured": p3_structured,
        "all_pairwise_1e8": all_pairwise_1e8,
        "P4": {
            "tree_level": p4_tree_level,
            "per_arm": p4_per_arm,
            "zero_m1_stratum_breakdown": stratum_breakdown,
            "jaccard_005": jaccard_005,
            "jaccard_001": jaccard_001,
            "tail_cases_gt_001": tail_cases,
        },
    }


def _fmt_div(b: dict, signed: bool = False) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    verd = f"{b['verdict']:25s} | " if "verdict" in b else ""
    s = "+" if signed else ""
    return (
        f"{verd}n={b['n_conv']:2d}/{b['n_total']:2d} (nc={b['n_nonconv']:2d}) | "
        f"med={b['med']:{s}.5f} mean={b['mean']:{s}.5f} "
        f"exact({cov_pct:5.2f}%,[{b['lo_idx']},{b['hi_idx']}])=[{b['lo']:{s}.5f}, {b['hi']:{s}.5f}] "
        f"boot95=[{b['boot_lo']:{s}.5f}, {b['boot_hi']:{s}.5f}]"
    )


def _fmt_fisher(b: dict) -> str:
    r1 = f"{100*b['rate_given_tie']:5.1f}%" if not math.isnan(b["rate_given_tie"]) else "  nan "
    r0 = f"{100*b['rate_given_notie']:5.1f}%" if not math.isnan(b["rate_given_notie"]) else "  nan "
    c1 = b["cp_given_tie"]
    c0 = b["cp_given_notie"]
    verd = f"{b['verdict']} ({b['direction']}) | " if "verdict" in b else ""
    return (
        f"{verd}(J=1,T=1)={b['jump1_tie1']:2d}/{b['n_tie']:2d} ({r1} [{100*c1[0]:.1f}%,{100*c1[1]:.1f}%]) vs "
        f"(J=1,T=0)={b['jump1_tie0']:2d}/{b['n_notie']:2d} ({r0} [{100*c0[0]:.1f}%,{100*c0[1]:.1f}%]) | "
        f"Fisher p(2s)={b['fisher_p_two_sided']:.4g}"
    )


def print_report(rep: dict) -> None:
    print(f"=== T21 REPORT: {rep['tag']} (n_games={rep['n_manifest']}, passes={rep['meta']['passes']}) ===")

    print("\n--- Convergence summary by arm [conv_tol=1e-3, strict_tol=1e-4] ---")
    for arm, r in rep["convergence_by_arm"].items():
        print(
            f"  {arm:12s}: nonconv={r['nonconv']:2d}/{r['n']:2d} ({100*r['nonconv_frac']:5.1f}%) "
            f"strict_nc={r['nonconv_strict']:2d} last_nc={r['nonconv_last']:2d} "
            f"med_e_avg={r['med_e_avg']:.2e} max_e_avg={r['max_e_avg']:.2e}"
        )

    print("\n--- Primary P1 & P2 (2x2 Main Effects at S_0 = 1e-8 * range) ---")
    for pkey in ("P1", "P2"):
        sub = rep[pkey]
        print(f"  [{sub['line']} | {sub['contrast']}]")
        for sc in ("primary_all", "norot_all", "rot_all", "two_stage_all", "natural_all", "sens_reached", "r0_baseline"):
            print(f"    {sc:15s}: {_fmt_div(sub[sc])}")

    print("\n--- Primary P3 (Paired Triangle Excess I_excess at S_0 = 1e-8 * range) ---")
    p3 = rep["P3"]
    print(f"  [P3 | {p3['formula']}]")
    for sc in ("primary_all", "norot_all", "rot_all", "two_stage_all", "natural_all", "sens_reached", "r0_baseline"):
        b = p3[sc]
        print(
            f"    {sc:15s}: {_fmt_div(b, signed=True)} "
            f"(>0.01={b['n_gt_001']}, in[-0.01,0.01]={b['n_in_band']}, <-0.01={b['n_lt_m001']})"
        )

    print("\n--- P3 Structured Diagnostics (Delta_neg, Delta_alpha) ---")
    for dkey in ("Delta_neg", "Delta_alpha"):
        sub = rep["P3_structured"][dkey]
        b = sub["all"]
        print(
            f"  {dkey:12s} ({sub['formula']}): {_fmt_div(b, signed=True)} "
            f"(>+0.01={b['n_pos_gt_001']}, <-0.01={b['n_neg_lt_m001']})"
        )
        print(
            f"    norot={sub['norot']['med']:+.5f} [{sub['norot']['lo']:+.5f},{sub['norot']['hi']:+.5f}] | "
            f"rot={sub['rot']['med']:+.5f} [{sub['rot']['lo']:+.5f},{sub['rot']['hi']:+.5f}] | "
            f"sens_reached={sub['sens_reached']['med']:+.5f} [{sub['sens_reached']['lo']:+.5f},{sub['sens_reached']['hi']:+.5f}]"
        )

    print("\n--- All C(4, 2) = 6 Pairwise S_0 = 1e-8 * range Medians ---")
    for pkey, _, _ in ALL_1E8_PAIRS:
        b = rep["all_pairwise_1e8"][pkey]["all"]
        br = rep["all_pairwise_1e8"][pkey]["sens_reached"]
        print(f"  {pkey:16s}: {_fmt_div(b)} | reached_med={br['med']:.5f}")

    ts = rep["tie_summary"]
    print(
        f"\n--- Pass-1 r0 Tie Flags Summary (r0 identical across all 4 rules: "
        f"{ts['n_r0_tie_flags_identical']}/{ts['n_games']}) ---\n"
        f"  zero_m1={ts['n_zero_m1']} (reached={ts['n_zero_m1_reached']}, "
        f"unreached_only={ts['n_zero_m1_unreached_only']}, none={ts['n_no_zero_m1']}), "
        f"top_tie_r={ts['n_top_tie_reached']}, pos_top_tie_r={ts['n_pos_top_tie_reached']}"
    )

    print("\n--- Primary P4 (Tree-Level & Stratified Fisher Exact Tests on R_0=0 vs 1e-8 Jumps) ---")
    tl = rep["P4"]["tree_level"]
    for key in (
        "primary_any_j005_x_zero_m1_reached",
        "any_j001_x_zero_m1_reached",
        "any_j005_reached_x_zero_m1_reached",
        "floor_j005_x_zero_m1_reached",
        "floor_j001_x_zero_m1_reached",
        "beta0_j005_x_zero_m1_reached",
        "beta0_j001_x_zero_m1_reached",
        "any_j005_x_zero_m1_unreached_only",
        "any_j005_x_top_tie_reached",
    ):
        print(f"  {key:36s}: {_fmt_fisher(tl[key])}")

    print("\n--- P4 Per-Arm Jump Rates (>0.05 & >0.01) & Fisher vs r0_zero_m1_reached ---")
    for rk in RULE_ORDER:
        pa = rep["P4"]["per_arm"][rk]
        b = pa["all"]
        f5 = pa["fisher_j005_x_zero_m1_reached"]
        print(
            f"  {rk:6s}: >0.05={b['k_jump_005']:2d}/{b['n_conv']:2d} "
            f"CP95=[{100*b['cp95_005'][0]:5.2f}%,{100*b['cp95_005'][1]:5.2f}%] | "
            f">0.01={b['k_jump_001']:2d}/{b['n_conv']:2d} "
            f"CP95=[{100*b['cp95_001'][0]:5.2f}%,{100*b['cp95_001'][1]:5.2f}%] | "
            f"max={b['d_box_ci']['max']:.5f} | "
            f"vs z_r: {f5['jump1_tie1']}/{f5['n_tie']} vs {f5['jump1_tie0']}/{f5['n_notie']} p={f5['fisher_p_two_sided']:.4g}"
        )

    print("\n--- P4 Three-Stratum Breakdown (zero_m1_reached vs zero_m1_unreached_only vs no_zero_m1) ---")
    for st_name in ("zero_m1_reached", "zero_m1_unreached_only", "no_zero_m1"):
        s = rep["P4"]["zero_m1_stratum_breakdown"][st_name]
        print(
            f"  {st_name:22s} (n={s['n_trees']:2d}): "
            f"any>0.05={s['any_j005']['k']}/{s['n_trees']} any>0.01={s['any_j001']['k']}/{s['n_trees']} | "
            f"floor>0.05={s['floor_j005']['k']}/{s['n_trees']} beta0>0.05={s['beta0_j005']['k']}/{s['n_trees']} | "
            f"arms>0.05=[A1_B0:{s['j005_A1_B0']['k']}, A1_FL:{s['j005_A1_FL']['k']}, "
            f"A0_B0:{s['j005_A0_B0']['k']}, A0_FL:{s['j005_A0_FL']['k']}]"
        )

    cases = rep["P4"]["tail_cases_gt_001"]
    print(f"\n--- Full Per-Game Table: Every Game with d_box(r0, 1e8) > 0.01 on ANY Arm ({len(cases)} games) ---")
    for r in cases:
        print(
            f"  {r['id']:11s} {r['family']:9s}/{r['trait']:5s} | "
            f"A1_B0={r['d_A1_B0']:.5f} A1_FL={r['d_A1_FL']:.5f} "
            f"A0_B0={r['d_A0_B0']:.5f} A0_FL={r['d_A0_FL']:.5f} | "
            f"z={r['r0_zero_m1']} z_r={r['r0_zero_m1_reached']} z_u={r['r0_zero_m1_unreached_only']} "
            f"t_r={r['r0_top_tie_reached']} min_r|m1|={r['r0_min_reached_m1_over_range']:.2e}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--write-json", action="store_true")
    args = ap.parse_args()
    rep = analyze(args.tag)
    print_report(rep)
    if args.write_json:
        out = RESULTS / f"th21-{args.tag}-summary.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")
        if args.tag == "main":
            out_alias = RESULTS / "th21-summary.json"
            out_alias.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"Wrote {out_alias}")


if __name__ == "__main__":
    main()
