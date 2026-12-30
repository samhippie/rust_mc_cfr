"""Topic T19 reader: Pre-registered mechanistic ablation verdicts (K1-K3, K1q-K3q, K4a-K4c) & directional CFR+ closure.

Implements all T19 + pre-run-review (§2) methodology guarantees:
  1. Exact >=95% symmetric order-statistic binomial CI for the median (using
     exact integer math.comb; unit-tested coverage >= 0.95 for all n in 6..72),
     with 10,000-resample bootstrap 95% CI alongside.
  2. Exact Clopper-Pearson 95% CI for K1-K3 binary > 0.05 jump prevalence
     (and P(d_box > 0.02) diagnostic) evaluated separately for dcfr_floored,
     dcfr_nopos, dcfr_linavg (plus dcfr_full baseline).
  3. Exact two-sided binomial sign test for K1q-K3q paired tail-amplification:
     Delta_sens(X) = d_box(X_r0, X_1e8) - d_box(dcfr_full_r0, dcfr_full_1e8),
     n_pos = #{Delta_sens > +0.01} vs n_neg = #{Delta_sens < -0.01}.
  4. K4a-K4c intrinsic equilibrium perturbation around dcfr_full at S_0 = 1e-8*range,
     plus directional closure Delta_to_cfr(X) = d_box(X_1e8, cfrplus_1e8) - d_box(dcfr_full_1e8, cfrplus_1e8),
     direct d_box(X_1e8, cfrplus_1e8), and all C(5,2) = 10 pairwise 1e8 medians.
  5. Exact 2x2 Fisher tests (Jump x zero_m1_reached, top_tie_reached), pass-1 r0
     tie-flag identity check (48/48 across all 4 DCFR ablation rules), cross-rule
     Jaccard overlap, and full per-game table for every game with d_box > 0.01 on any arm.
  6. Raw full float64 stored in JSON (NO premature rounding -> eliminates 1-ULP double-rounding).
  7. Strictly separates non-convergence (e_avg > 1e-3, plus strict > 1e-4) and never plugs d=1.0.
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
from scipy.stats import beta, binomtest, fisher_exact

RESULTS = Path(__file__).resolve().parent.parent / "results"

RULE_ORDER_R0: tuple[str, ...] = ("dcfr_full", "dcfr_floored", "dcfr_nopos", "dcfr_linavg")
ABLATION_ORDER: tuple[str, ...] = ("dcfr_floored", "dcfr_nopos", "dcfr_linavg")

ARM_ORDER: list[str] = [
    "dcfr_full_r0",
    "dcfr_full_1e8",
    "dcfr_floored_r0",
    "dcfr_floored_1e8",
    "dcfr_nopos_r0",
    "dcfr_nopos_1e8",
    "dcfr_linavg_r0",
    "dcfr_linavg_1e8",
    "cfrplus_1e8",
]

R0_VS_1E8_KIND: dict[str, str] = {
    "dcfr_full": "A_dcfr_full_r0_vs_1e8",
    "dcfr_floored": "K1_dcfr_floored_r0_vs_1e8",
    "dcfr_nopos": "K2_dcfr_nopos_r0_vs_1e8",
    "dcfr_linavg": "K3_dcfr_linavg_r0_vs_1e8",
}

K_LINE_NAME: dict[str, tuple[str, str]] = {
    "dcfr_floored": ("K1", "K1q"),
    "dcfr_nopos": ("K2", "K2q"),
    "dcfr_linavg": ("K3", "K3q"),
}

# (k4_line, ablation_key, kind_1e8, kind_r0)
K4_SPECS: list[tuple[str, str, str, str]] = [
    ("K4a", "dcfr_floored", "K4a_dcfr_floored_vs_full_1e8", "base_dcfr_floored_vs_full_r0"),
    ("K4b", "dcfr_nopos", "K4b_dcfr_nopos_vs_full_1e8", "base_dcfr_nopos_vs_full_r0"),
    ("K4c", "dcfr_linavg", "K4c_dcfr_linavg_vs_full_1e8", "base_dcfr_linavg_vs_full_r0"),
]

# All C(5,2) = 10 pairwise 1e8 contrasts
ALL_1E8_PAIRS: list[tuple[str, str]] = [
    ("dcfr_floored_vs_full", "K4a_dcfr_floored_vs_full_1e8"),
    ("dcfr_nopos_vs_full", "K4b_dcfr_nopos_vs_full_1e8"),
    ("dcfr_linavg_vs_full", "K4c_dcfr_linavg_vs_full_1e8"),
    ("dcfr_full_vs_cfrplus", "dir_dcfr_full_vs_cfrplus_1e8"),
    ("dcfr_floored_vs_cfrplus", "dir_dcfr_floored_vs_cfrplus_1e8"),
    ("dcfr_nopos_vs_cfrplus", "dir_dcfr_nopos_vs_cfrplus_1e8"),
    ("dcfr_linavg_vs_cfrplus", "dir_dcfr_linavg_vs_cfrplus_1e8"),
    ("dcfr_floored_vs_nopos", "pair_dcfr_floored_vs_nopos_1e8"),
    ("dcfr_floored_vs_linavg", "pair_dcfr_floored_vs_linavg_1e8"),
    ("dcfr_nopos_vs_linavg", "pair_dcfr_nopos_vs_linavg_1e8"),
]

DIR_TO_CFR_KIND: dict[str, str] = {
    "dcfr_full": "dir_dcfr_full_vs_cfrplus_1e8",
    "dcfr_floored": "dir_dcfr_floored_vs_cfrplus_1e8",
    "dcfr_nopos": "dir_dcfr_nopos_vs_cfrplus_1e8",
    "dcfr_linavg": "dir_dcfr_linavg_vs_cfrplus_1e8",
}

SIGN_DELTA_THRESH = 0.01
NO_AMP_MAX_THRESH = 0.025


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
    seed: int = 19_2026,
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


def exact_sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign test p-value for n_pos vs n_neg (p0 = 0.5).

    Returns 1.0 when n_pos + n_neg == 0.
    """
    if n_pos < 0 or n_neg < 0:
        raise ValueError(f"negative counts: n_pos={n_pos}, n_neg={n_neg}")
    n_disc = n_pos + n_neg
    if n_disc == 0:
        return 1.0
    return float(binomtest(n_pos, n_disc, p=0.5, alternative="two-sided").pvalue)


def verdict_k_binary(cp_lo: float, cp_hi: float, nonconv_frac: float) -> str:
    """K1, K2, K3 (binary > 0.05 jump rate P(d_box(X_r0, X_1e8) > 0.05)):
      - RESTORES_SINGULARITY (>= 5%): nonconv_frac < 0.20 AND CP95 lower >= 0.05 (k >= 7/48)
      - STAYS_IMMUNE (< 10%):         nonconv_frac < 0.20 AND CP95 upper < 0.10 (k = 0/48)
      - UNDECIDED:                    else or nonconv_frac >= 0.20
    """
    if math.isnan(cp_lo) or math.isnan(cp_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if cp_lo >= 0.05:
        return "RESTORES_SINGULARITY"
    if cp_hi < 0.10:
        return "STAYS_IMMUNE"
    return "UNDECIDED"


def verdict_k_sign(
    n_pos: int,
    n_neg: int,
    p_sign: float,
    max_d_box_x: float,
    nonconv_frac: float,
) -> str:
    """K1q, K2q, K3q (paired tail-amplification sign test on Delta_sens(X)):
      - AMPLIFIES:        nonconv_frac < 0.20 AND n_pos > n_neg AND p_sign < 0.05 AND n_pos >= 5
      - NO_AMPLIFICATION: nonconv_frac < 0.20 AND n_pos == 0 AND max_d_box_x <= 0.025
      - UNDECIDED:        else or nonconv_frac >= 0.20
    """
    if math.isnan(p_sign) or math.isnan(max_d_box_x) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if n_pos > n_neg and p_sign < 0.05 and n_pos >= 5:
        return "AMPLIFIES"
    if n_pos == 0 and max_d_box_x <= NO_AMP_MAX_THRESH:
        return "NO_AMPLIFICATION"
    return "UNDECIDED"


def verdict_k4(ci_lo: float, ci_hi: float, nonconv_frac: float, cov: float = 1.0) -> str:
    """K4a, K4b, K4c (intrinsic perturbation median d_box(X_1e8, dcfr_full_1e8)):
      - MAJOR_DRIVER (> 0.03):      cov >= 0.95 & nonconv_frac < 0.20 & exact CI wholly > 0.03
      - NEGLIGIBLE_DRIVER (<= 0.01): cov >= 0.95 & nonconv_frac < 0.20 & exact CI wholly <= 0.01
      - UNDECIDED:                  else or nonconv_frac >= 0.20 or cov < 0.95
    """
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20 or cov < 0.95:
        return "UNDECIDED"
    if ci_lo > 0.03:
        return "MAJOR_DRIVER"
    if ci_hi <= 0.01:
        return "NEGLIGIBLE_DRIVER"
    return "UNDECIDED"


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
        "rate_given_tie": float(rate_t1) if not math.isnan(rate_t1) else math.nan,
        "cp_given_tie": [float(cp_t1[1]), float(cp_t1[2])] if n_t1 > 0 else [math.nan, math.nan],
        "rate_given_notie": float(rate_t0) if not math.isnan(rate_t0) else math.nan,
        "cp_given_notie": [float(cp_t0[1]), float(cp_t0[2])] if n_t0 > 0 else [math.nan, math.nan],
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
        "jaccard": float(jac) if not math.isnan(jac) else math.nan,
        "exact_agree": exact_agree,
        "agree_rate": float(agree_rate) if not math.isnan(agree_rate) else math.nan,
        "both": inter,
        "only_a": only_a,
        "only_b": only_b,
    }


def analyze(tag: str) -> dict:
    games = read_csv(RESULTS / f"th19-{tag}-games.csv")
    runs = read_csv(RESULTS / f"th19-{tag}-runs.csv")
    pairs = read_csv(RESULTS / f"th19-{tag}-pairs.csv")
    manifest = read_csv(RESULTS / f"th19-{tag}-manifest.csv")
    meta = json.loads((RESULTS / f"th19-{tag}-meta.json").read_text(encoding="utf-8"))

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

    # 2. Part T19-A: Binary K1-K3 jump blocks (+ P(d_box > 0.02)) & dcfr_full baseline
    def jump_block(
        kind: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        jump_col: str = "jump_005",
        jump002_col: str | None = "jump_002",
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

        if jump002_col is not None and conv and jump002_col in conv[0]:
            k_002 = sum(1 for p in conv if int(p[jump002_col]) == 1)
        else:
            k_002 = sum(1 for p in conv if _f(p[dist_col]) > 0.02)
        p_002, cp002_lo, cp002_hi = clopper_pearson_ci(k_002, n_conv, alpha=0.05)

        out = {
            "kind": kind,
            "n_total": n_tot,
            "n_conv": n_conv,
            "n_nonconv": n_nonconv,
            "nonconv_frac": float(nc_frac) if not math.isnan(nc_frac) else math.nan,
            "k_jump": k_jump,
            "jump_rate": float(p_hat) if not math.isnan(p_hat) else math.nan,
            "cp95_lo": float(cp_lo) if not math.isnan(cp_lo) else math.nan,
            "cp95_hi": float(cp_hi) if not math.isnan(cp_hi) else math.nan,
            "k_jump_002": k_002,
            "jump_rate_002": float(p_002) if not math.isnan(p_002) else math.nan,
            "cp95_002_lo": float(cp002_lo) if not math.isnan(cp002_lo) else math.nan,
            "cp95_002_hi": float(cp002_hi) if not math.isnan(cp002_hi) else math.nan,
            "d_box_ci": dist_ci,
        }
        if with_verdict:
            out["verdict"] = verdict_k_binary(cp_lo, cp_hi, nc_frac) if n_conv else "UNDECIDED"
        return out

    t19a_binary: dict[str, dict] = {}
    for rk in RULE_ORDER_R0:
        kind = R0_VS_1E8_KIND[rk]
        is_ablation = rk in ABLATION_ORDER
        t19a_binary[rk] = {
            "line": K_LINE_NAME[rk][0] if is_ablation else "baseline",
            "role": "primary" if is_ablation else "baseline",
            "primary_all": jump_block(kind, None, None, with_verdict=is_ablation),
            "norot_all": jump_block(kind, None, "norot", with_verdict=is_ablation),
            "rot_all": jump_block(kind, None, "rot", with_verdict=is_ablation),
            "two_stage_all": jump_block(kind, "two_stage", None, with_verdict=is_ablation),
            "natural_all": jump_block(kind, "natural", None, with_verdict=is_ablation),
            "sens_reached": jump_block(
                kind,
                None,
                None,
                jump_col="jump_005_reached",
                jump002_col="jump_002_reached",
                dist_col="d_box_reached",
                with_verdict=is_ablation,
            ),
            "sens_last": jump_block(
                kind,
                None,
                None,
                jump_col="jump_005_last",
                jump002_col=None,
                dist_col="d_box_last",
                conv_col="all_conv_last",
                with_verdict=is_ablation,
            ),
            "sens_strict_conv": jump_block(kind, None, None, conv_col="all_conv_strict", with_verdict=is_ablation),
        }

    # 3. Part T19-A: Paired tail-amplification sign test (K1q, K2q, K3q)
    def sign_amp_block(
        rk: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
    ) -> dict:
        kind_x = R0_VS_1E8_KIND[rk]
        kind_base = R0_VS_1E8_KIND["dcfr_full"]
        deltas: list[float] = []
        d_x_vals: list[float] = []
        d_base_vals: list[float] = []
        pos_ids: list[str] = []
        neg_ids: list[str] = []
        n_tot = 0
        n_conv4 = 0

        for g in games:
            if fam_filter is not None and g["family"] != fam_filter:
                continue
            if trait_filter is not None and g["trait"] != trait_filter:
                continue
            px = pair_lookup.get((g["id"], kind_x))
            pb = pair_lookup.get((g["id"], kind_base))
            if not px or not pb:
                continue
            n_tot += 1
            if int(px[conv_col]) == 1 and int(pb[conv_col]) == 1:
                n_conv4 += 1
                dx = _f(px[dist_col])
                db = _f(pb[dist_col])
                delta = dx - db
                deltas.append(delta)
                d_x_vals.append(dx)
                d_base_vals.append(db)
                if delta > SIGN_DELTA_THRESH:
                    pos_ids.append(g["id"])
                elif delta < -SIGN_DELTA_THRESH:
                    neg_ids.append(g["id"])

        n_nonconv4 = n_tot - n_conv4
        nc_frac = (n_nonconv4 / n_tot) if n_tot else math.nan
        n_pos = len(pos_ids)
        n_neg = len(neg_ids)
        n_disc = n_pos + n_neg
        p_sign = exact_sign_test_two_sided(n_pos, n_neg)
        _, cp_pos_lo, cp_pos_hi = clopper_pearson_ci(n_pos, n_conv4, alpha=0.05) if n_conv4 > 0 else (math.nan, math.nan, math.nan)
        max_x = float(max(d_x_vals)) if d_x_vals else math.nan
        max_base = float(max(d_base_vals)) if d_base_vals else math.nan
        st_delta = fmt_ci(deltas)

        verd = verdict_k_sign(n_pos, n_neg, p_sign, max_x, nc_frac) if n_conv4 > 0 else "UNDECIDED"
        return {
            "rule_key": rk,
            "dist_col": dist_col,
            "n_total": n_tot,
            "n_conv4": n_conv4,
            "n_nonconv4": n_nonconv4,
            "nonconv_frac": float(nc_frac) if not math.isnan(nc_frac) else math.nan,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_discord": n_disc,
            "p_sign": float(p_sign),
            "cp95_n_pos_lo": float(cp_pos_lo) if not math.isnan(cp_pos_lo) else math.nan,
            "cp95_n_pos_hi": float(cp_pos_hi) if not math.isnan(cp_pos_hi) else math.nan,
            "max_d_box_x": max_x,
            "max_d_box_base": max_base,
            "paired_mean_delta": st_delta["mean"],
            "delta_ci": st_delta,
            "pos_ids": sorted(pos_ids),
            "neg_ids": sorted(neg_ids),
            "verdict": verd,
        }

    t19a_sign: dict[str, dict] = {}
    for rk in ABLATION_ORDER:
        t19a_sign[rk] = {
            "line": K_LINE_NAME[rk][1],
            "primary_all": sign_amp_block(rk),
            "norot_all": sign_amp_block(rk, trait_filter="norot"),
            "rot_all": sign_amp_block(rk, trait_filter="rot"),
            "two_stage_all": sign_amp_block(rk, fam_filter="two_stage"),
            "natural_all": sign_amp_block(rk, fam_filter="natural"),
            "sens_reached": sign_amp_block(rk, dist_col="d_box_reached"),
            "sens_strict_conv": sign_amp_block(rk, conv_col="all_conv_strict"),
        }

    # 4. Part T19-B: K4a-K4c perturbations around dcfr_full_1e8 + directional closure to cfrplus_1e8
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
            "nonconv_frac": float(nc_frac) if not math.isnan(nc_frac) else math.nan,
            **st,
        }
        if with_verdict:
            out["verdict"] = verdict_k4(st["lo"], st["hi"], nc_frac, st["cov"]) if n_conv else "UNDECIDED"
        return out

    k4_results: dict[str, dict] = {}
    for line_name, ab_key, kind_1e8, kind_r0 in K4_SPECS:
        k4_results[ab_key] = {
            "line": line_name,
            "primary_all": div_block(kind_1e8, None, None, with_verdict=True),
            "norot_all": div_block(kind_1e8, None, "norot", with_verdict=True),
            "rot_all": div_block(kind_1e8, None, "rot", with_verdict=True),
            "two_stage_all": div_block(kind_1e8, "two_stage", None, with_verdict=True),
            "natural_all": div_block(kind_1e8, "natural", None, with_verdict=True),
            "sens_reached": div_block(kind_1e8, None, None, dist_col="d_box_reached", with_verdict=True),
            "sens_strict_conv": div_block(kind_1e8, None, None, conv_col="all_conv_strict", with_verdict=True),
            "r0_all": div_block(kind_r0, None, None, with_verdict=False),
        }

    # Direct distance to cfrplus_1e8 for all 4 DCFR variants
    direct_to_cfr: dict[str, dict] = {}
    for rk in RULE_ORDER_R0:
        kind = DIR_TO_CFR_KIND[rk]
        direct_to_cfr[rk] = {
            "all": div_block(kind, None, None, with_verdict=False),
            "norot": div_block(kind, None, "norot", with_verdict=False),
            "rot": div_block(kind, None, "rot", with_verdict=False),
            "two_stage": div_block(kind, "two_stage", None, with_verdict=False),
            "natural": div_block(kind, "natural", None, with_verdict=False),
            "sens_reached": div_block(kind, None, None, dist_col="d_box_reached", with_verdict=False),
        }

    # Paired directional closure Delta_to_cfr(X) = d_box(X_1e8, cfrplus_1e8) - d_box(dcfr_full_1e8, cfrplus_1e8)
    def paired_delta_to_cfr(
        rk: str,
        fam_filter: str | None = None,
        trait_filter: str | None = None,
        dist_col: str = "d_box",
        conv_col: str = "all_conv",
    ) -> dict:
        kind_x = DIR_TO_CFR_KIND[rk]
        kind_base = DIR_TO_CFR_KIND["dcfr_full"]
        deltas: list[float] = []
        n_tot = 0
        n_conv3 = 0
        for g in games:
            if fam_filter is not None and g["family"] != fam_filter:
                continue
            if trait_filter is not None and g["trait"] != trait_filter:
                continue
            px = pair_lookup.get((g["id"], kind_x))
            pb = pair_lookup.get((g["id"], kind_base))
            if not px or not pb:
                continue
            n_tot += 1
            if int(px[conv_col]) == 1 and int(pb[conv_col]) == 1:
                n_conv3 += 1
                deltas.append(_f(px[dist_col]) - _f(pb[dist_col]))
        st = fmt_ci(deltas)
        return {
            "n_total": n_tot,
            "n_conv": n_conv3,
            "n_nonconv": n_tot - n_conv3,
            "n_closer_gt_001": sum(1 for d in deltas if d < -0.01),
            "n_farther_gt_001": sum(1 for d in deltas if d > 0.01),
            "n_closer_gt_1e6": sum(1 for d in deltas if d < -1e-6),
            "n_farther_gt_1e6": sum(1 for d in deltas if d > 1e-6),
            **st,
        }

    delta_to_cfr: dict[str, dict] = {}
    for rk in ABLATION_ORDER:
        delta_to_cfr[rk] = {
            "all": paired_delta_to_cfr(rk),
            "norot": paired_delta_to_cfr(rk, trait_filter="norot"),
            "rot": paired_delta_to_cfr(rk, trait_filter="rot"),
            "two_stage": paired_delta_to_cfr(rk, fam_filter="two_stage"),
            "natural": paired_delta_to_cfr(rk, fam_filter="natural"),
            "sens_reached": paired_delta_to_cfr(rk, dist_col="d_box_reached"),
        }

    # All C(5,2) = 10 pairwise 1e8 medians
    all_pairwise_1e8: dict[str, dict] = {}
    for pkey, kind in ALL_1E8_PAIRS:
        all_pairwise_1e8[pkey] = {
            "all": div_block(kind, None, None, with_verdict=False),
            "norot": div_block(kind, None, "norot", with_verdict=False),
            "rot": div_block(kind, None, "rot", with_verdict=False),
            "sens_reached": div_block(kind, None, None, dist_col="d_box_reached", with_verdict=False),
        }

    # 5. Trigger tests (exact 2x2 Fisher per rule) & cross-rule Jaccard overlap
    contingencies: dict[str, dict] = {}
    conv_ids_by_rule: dict[str, set[str]] = {}
    jump005_ids_by_rule: dict[str, set[str]] = {}
    jump002_ids_by_rule: dict[str, set[str]] = {}
    for rk in RULE_ORDER_R0:
        kind = R0_VS_1E8_KIND[rk]
        rows_conv = [p for p in pairs if p["kind"] == kind and int(p["all_conv"]) == 1]
        conv_ids_by_rule[rk] = {p["id"] for p in rows_conv}
        jump005_ids_by_rule[rk] = {p["id"] for p in rows_conv if int(p["jump_005"]) == 1}
        jump002_ids_by_rule[rk] = {p["id"] for p in rows_conv if int(p["jump_002"]) == 1}
        contingencies[rk] = {
            "jump005_x_zero_m1_reached": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1_reached"),
            "jump005_x_top_tie_reached": contingency_2x2(rows_conv, "jump_005", "r0_top_tie_reached"),
            "jump005_x_pos_top_tie_reached": contingency_2x2(rows_conv, "jump_005", "r0_pos_top_tie_reached"),
            "jump005_x_zero_m1": contingency_2x2(rows_conv, "jump_005", "r0_zero_m1"),
            "jump005_x_top_tie": contingency_2x2(rows_conv, "jump_005", "r0_top_tie"),
            "jump002_x_zero_m1_reached": contingency_2x2(rows_conv, "jump_002", "r0_zero_m1_reached"),
            "jump002_x_top_tie_reached": contingency_2x2(rows_conv, "jump_002", "r0_top_tie_reached"),
        }

    jaccard_005: dict[str, dict] = {}
    jaccard_002: dict[str, dict] = {}
    for i, ra in enumerate(RULE_ORDER_R0):
        for rb in RULE_ORDER_R0[i + 1:]:
            univ = conv_ids_by_rule[ra] & conv_ids_by_rule[rb]
            jaccard_005[f"{ra}_vs_{rb}"] = jaccard_overlap(
                jump005_ids_by_rule[ra] & univ, jump005_ids_by_rule[rb] & univ, len(univ)
            )
            jaccard_002[f"{ra}_vs_{rb}"] = jaccard_overlap(
                jump002_ids_by_rule[ra] & univ, jump002_ids_by_rule[rb] & univ, len(univ)
            )

    # Full per-game table of EVERY game with d_box(r0, 1e8) > 0.01 on ANY of the 4 DCFR ablation arms
    tail_cases = []
    for g in games:
        gid = g["id"]
        d_by_rule = {}
        j005_by_rule = {}
        for rk in RULE_ORDER_R0:
            p = pair_lookup.get((gid, R0_VS_1E8_KIND[rk]))
            d_by_rule[rk] = _f(p["d_box"]) if p else math.nan
            j005_by_rule[rk] = int(p["jump_005"]) if p else 0
        max_d = max(v for v in d_by_rule.values() if not math.isnan(v))
        if max_d > 0.01:
            rec_out = {
                "id": gid,
                "family": g["family"],
                "mode": g["mode"],
                "trait": g["trait"],
                "nodes": int(g["nodes"]),
                "box_diag": _f(g["box_diag"]),
                "max_d_box": float(max_d),
                "n_rules_gt_005": sum(j005_by_rule.values()),
                "r0_zero_m1": int(g["r0_zero_m1"]),
                "r0_zero_m1_reached": int(g["r0_zero_m1_reached"]),
                "r0_top_tie_reached": int(g["r0_top_tie_reached"]),
                "r0_tie_flags_identical": int(g["r0_tie_flags_identical"]),
                "r0_min_reached_m1_over_range": _f(g["r0_min_reached_max_abs_m1_over_range"]),
            }
            for rk in RULE_ORDER_R0:
                rec_out[f"d_{rk}"] = float(d_by_rule[rk])
                rec_out[f"j005_{rk}"] = int(j005_by_rule[rk])
            for rk in ABLATION_ORDER:
                rec_out[f"delta_sens_{rk}"] = float(d_by_rule[rk] - d_by_rule["dcfr_full"])
            tail_cases.append(rec_out)
    tail_cases.sort(key=lambda r: (-r["max_d_box"], r["id"]))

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
        "T19A_binary": t19a_binary,
        "T19A_sign": t19a_sign,
        "T19B_K4": k4_results,
        "T19B_direct_to_cfr": direct_to_cfr,
        "T19B_delta_to_cfr": delta_to_cfr,
        "T19B_all_pairwise_1e8": all_pairwise_1e8,
        "diagnostics": {
            "contingencies": contingencies,
            "jaccard_005": jaccard_005,
            "jaccard_002": jaccard_002,
            "tail_cases_gt_001": tail_cases,
        },
    }


def _fmt_jump(b: dict) -> str:
    verd = f"{b['verdict']:20s} | " if "verdict" in b else f"{'(baseline)':20s} | "
    dc = b["d_box_ci"]
    return (
        f"{verd}>0.05={b['k_jump']:2d}/{b['n_conv']:2d} (nc={b['n_nonconv']:2d}) "
        f"CP95=[{100*b['cp95_lo']:5.2f}%, {100*b['cp95_hi']:5.2f}%] | "
        f">0.02={b['k_jump_002']:2d}/{b['n_conv']:2d} "
        f"CP95=[{100*b['cp95_002_lo']:5.2f}%, {100*b['cp95_002_hi']:5.2f}%] | "
        f"med={dc['med']:.6f} max={dc['max']:.5f}"
    )


def _fmt_sign(b: dict) -> str:
    return (
        f"{b['verdict']:16s} | n={b['n_conv4']:2d}/{b['n_total']:2d} (nc={b['n_nonconv4']:2d}) | "
        f"n_pos={b['n_pos']:2d} n_neg={b['n_neg']:2d} p_sign={b['p_sign']:.4g} | "
        f"max_X={b['max_d_box_x']:.5f} (base={b['max_d_box_base']:.5f}) | "
        f"mean_Delta={b['paired_mean_delta']:+.6f}"
    )


def _fmt_div(b: dict) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    verd = f"{b['verdict']:17s} | " if "verdict" in b else ""
    return (
        f"{verd}n={b['n_conv']:2d}/{b['n_total']:2d} (nc={b['n_nonconv']:2d}) | "
        f"med={b['med']:.5f} mean={b['mean']:.5f} exact({cov_pct:5.2f}%)=[{b['lo']:.5f}, {b['hi']:.5f}] "
        f"boot95=[{b['boot_lo']:.5f}, {b['boot_hi']:.5f}]"
    )


def _fmt_delta_cfr(b: dict) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    return (
        f"n={b['n_conv']:2d}/{b['n_total']:2d} | "
        f"med={b['med']:+.5f} mean={b['mean']:+.5f} exact({cov_pct:5.2f}%)=[{b['lo']:+.5f}, {b['hi']:+.5f}] "
        f"boot95=[{b['boot_lo']:+.5f}, {b['boot_hi']:+.5f}] "
        f"(closer>1%={b['n_closer_gt_001']}, farther>1%={b['n_farther_gt_001']})"
    )


def print_report(rep: dict) -> None:
    print(f"=== T19 REPORT: {rep['tag']} (n_games={rep['n_manifest']}, passes={rep['meta']['passes']}) ===")

    print("\n--- Convergence summary by arm [conv_tol=1e-3, strict_tol=1e-4] ---")
    for arm, r in rep["convergence_by_arm"].items():
        print(
            f"  {arm:17s}: nonconv={r['nonconv']:2d}/{r['n']:2d} ({100*r['nonconv_frac']:5.1f}%) "
            f"strict_nc={r['nonconv_strict']:2d} last_nc={r['nonconv_last']:2d} "
            f"med_e_avg={r['med_e_avg']:.2e} max_e_avg={r['max_e_avg']:.2e}"
        )

    print("\n--- T19-A (K1-K3): Binary Jump Rate P(d_box(X_r0, X_1e8) > 0.05) & P(> 0.02) ---")
    for rk in RULE_ORDER_R0:
        sub = rep["T19A_binary"][rk]
        print(f"  [{sub['line']:8s} | {rk}]")
        for sc in ("primary_all", "norot_all", "rot_all", "two_stage_all", "natural_all", "sens_reached", "sens_strict_conv"):
            print(f"    {sc:18s}: {_fmt_jump(sub[sc])}")

    print("\n--- T19-A (K1q-K3q): Paired Tail-Amplification Sign Test (Delta_sens > +0.01 vs < -0.01) ---")
    for rk in ABLATION_ORDER:
        sub = rep["T19A_sign"][rk]
        print(f"  [{sub['line']:3s} | {rk}]")
        for sc in ("primary_all", "norot_all", "rot_all", "two_stage_all", "natural_all", "sens_reached", "sens_strict_conv"):
            print(f"    {sc:18s}: {_fmt_sign(sub[sc])}")

    print("\n--- T19-B (K4a-K4c): Intrinsic Perturbation Around dcfr_full_1e8 ---")
    for _, ab_key, _, _ in K4_SPECS:
        sub = rep["T19B_K4"][ab_key]
        print(f"  [{sub['line']} | {ab_key}_1e8 vs dcfr_full_1e8]")
        print(f"    primary_all       : {_fmt_div(sub['primary_all'])}")
        print(f"    norot / rot       : norot={sub['norot_all']['med']:.5f} [{sub['norot_all']['lo']:.5f},{sub['norot_all']['hi']:.5f}] | rot={sub['rot_all']['med']:.5f} [{sub['rot_all']['lo']:.5f},{sub['rot_all']['hi']:.5f}]")
        print(f"    sens_reached      : {_fmt_div(sub['sens_reached'])}")
        print(f"    r0_baseline       : {_fmt_div(sub['r0_all'])}")

    print("\n--- T19-B Directional Closure Toward CFR+ (cfrplus_1e8) ---")
    for rk in RULE_ORDER_R0:
        d = rep["T19B_direct_to_cfr"][rk]["all"]
        print(f"  d_box({rk:12s}_1e8, cfrplus_1e8) : {_fmt_div(d)}")
    for rk in ABLATION_ORDER:
        dc = rep["T19B_delta_to_cfr"][rk]
        print(f"  Delta_to_cfr({rk:12s}) all       : {_fmt_delta_cfr(dc['all'])}")
        print(f"  Delta_to_cfr({rk:12s}) norot/rot : norot={dc['norot']['med']:+.5f} [{dc['norot']['lo']:+.5f},{dc['norot']['hi']:+.5f}] | rot={dc['rot']['med']:+.5f} [{dc['rot']['lo']:+.5f},{dc['rot']['hi']:+.5f}]")

    print("\n--- T19-B All C(5,2) = 10 Pairwise 1e8 Medians ---")
    for pkey, _ in ALL_1E8_PAIRS:
        b = rep["T19B_all_pairwise_1e8"][pkey]["all"]
        print(f"  {pkey:26s}: {_fmt_div(b)}")

    ts = rep["tie_summary"]
    print(
        f"\n--- Pass-1 r0 Tie Flags Summary (r0 identical across all 4 DCFR ablation rules: "
        f"{ts['n_r0_tie_flags_identical']}/{ts['n_games']}) ---\n"
        f"  zero_m1={ts['n_zero_m1']} (reached={ts['n_zero_m1_reached']}), "
        f"top_tie={ts['n_top_tie']} (reached={ts['n_top_tie_reached']}), "
        f"pos_top_tie_r={ts['n_pos_top_tie_reached']}, any_tie_r={ts['n_any_tie_reached']}"
    )

    print("\n--- Exact 2x2 Fisher Tests per Rule (Jump > 0.05 & > 0.02 x zero_m1_reached) ---")
    for rk in RULE_ORDER_R0:
        print(f"  [{rk}]")
        for fname in ("jump005_x_zero_m1_reached", "jump002_x_zero_m1_reached", "jump005_x_top_tie_reached"):
            c = rep["diagnostics"]["contingencies"][rk][fname]
            r1 = f"{100*c['rate_given_tie']:5.1f}%" if not math.isnan(c["rate_given_tie"]) else "  nan "
            r0 = f"{100*c['rate_given_notie']:5.1f}%" if not math.isnan(c["rate_given_notie"]) else "  nan "
            print(
                f"    {fname:26s}: (J=1,T=1)={c['jump1_tie1']:2d} (J=1,T=0)={c['jump1_tie0']:2d} "
                f"(J=0,T=1)={c['jump0_tie1']:2d} (J=0,T=0)={c['jump0_tie0']:2d} | "
                f"P(J|T=1)={r1} P(J|T=0)={r0} | p(2s)={c['fisher_p_two_sided']:.4g} p(>)={c['fisher_p_greater']:.4g}"
            )

    cases = rep["diagnostics"]["tail_cases_gt_001"]
    print(f"\n--- Full Per-Game Table: Every Game with d_box(r0, 1e8) > 0.01 on ANY Arm ({len(cases)} games) ---")
    for r in cases:
        print(
            f"  {r['id']:11s} {r['family']:9s}/{r['trait']:5s} | "
            f"full={r['d_dcfr_full']:.5f} floor={r['d_dcfr_floored']:.5f} "
            f"nopos={r['d_dcfr_nopos']:.5f} linavg={r['d_dcfr_linavg']:.5f} | "
            f"z_r={r['r0_zero_m1_reached']} t_r={r['r0_top_tie_reached']} "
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
        out = RESULTS / f"th19-{args.tag}-summary.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")
        if args.tag == "main":
            out_alias = RESULTS / "th19-summary.json"
            out_alias.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"Wrote {out_alias}")


if __name__ == "__main__":
    main()
