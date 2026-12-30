"""Topic T10 reader: Pre-registered verdicts (S1, S2, S3) with exact median CIs.

Strictly separates non-convergence from selection (Critic Fix #3):
  - NEVER plugs d_norm = 1.0 for e_avg > 1e-3.
  - Reports non-converged counts per (family, trait, rule, ratio) arm explicitly.
  - Evaluates S1, S2, S3 on converged runs, plus stricter sensitivity checks
    (e_avg <= 1e-4, e_last <= 1e-3, reached-only box_diag_reached, d_linf).
  - Pre-stratified by game trait (`norot` vs `rot`), never by run outcome.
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
from scipy.stats import binom

RESULTS = Path(__file__).resolve().parent.parent / "results"


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def median_ci_exact(values: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    """Exact distribution-free order-statistic 95% CI for the median (no MC jitter).

    Uses smallest rank j (1-indexed) such that P(Binom(n, 0.5) < j) <= alpha / 2.
    For small n where even [x_(1), x_(n)] has coverage < 1 - alpha, returns [min, max].
    """
    arr = np.sort(np.array([v for v in values if not math.isnan(v)], dtype=float))
    n = len(arr)
    if n == 0:
        return math.nan, math.nan, math.nan
    med = float(np.median(arr))
    if n == 1:
        return med, float(arr[0]), float(arr[0])
    # Exact symmetric binomial interval on 0-indexed sorted array
    lo_idx = 0
    for k in range(n):
        # P(X <= k) where X ~ Binom(n, 0.5)
        if binom.cdf(k, n, 0.5) <= alpha / 2.0:
            lo_idx = k + 1
        else:
            break
    lo_idx = min(lo_idx, (n - 1) // 2)
    hi_idx = n - 1 - lo_idx
    return med, float(arr[lo_idx]), float(arr[hi_idx])


def bootstrap_median_ci(values: list[float], n_boot: int = 10000, seed: int = 10_2026) -> tuple[float, float]:
    arr = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def verdict_s1(ci_lo: float, ci_hi: float, nonconv_frac: float) -> str:
    """S1: CI lower >= 0.05 and < 20% non-converged -> YES; CI upper <= 0.02 -> NO; else UNDECIDED."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "UNDECIDED"
    if ci_lo >= 0.05 and nonconv_frac < 0.20:
        return "YES"
    if ci_hi <= 0.02:
        return "NO"
    return "UNDECIDED"


def verdict_s2(ci_lo: float, ci_hi: float) -> str:
    """S2: CI upper <= 0.02 -> YES; CI lower >= 0.05 -> NO; else UNDECIDED."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "UNDECIDED"
    if ci_hi <= 0.02:
        return "YES"
    if ci_lo >= 0.05:
        return "NO"
    return "UNDECIDED"


def verdict_s3(ci_lo: float, ci_hi: float) -> str:
    """S3: CI upper < 0.70 -> YES; CI lower > 0.90 -> NO; else UNDECIDED."""
    if math.isnan(ci_lo) or math.isnan(ci_hi):
        return "UNDECIDED"
    if ci_hi < 0.70:
        return "YES"
    if ci_lo > 0.90:
        return "NO"
    return "UNDECIDED"


def fmt_ci(values: list[float]) -> dict:
    arr = [v for v in values if not math.isnan(v)]
    if not arr:
        return {"n": 0, "med": math.nan, "lo": math.nan, "hi": math.nan, "boot_lo": math.nan, "boot_hi": math.nan}
    med, lo, hi = median_ci_exact(arr)
    blo, bhi = bootstrap_median_ci(arr)
    return {
        "n": len(arr),
        "med": round(med, 6),
        "lo": round(lo, 6),
        "hi": round(hi, 6),
        "boot_lo": round(blo, 6),
        "boot_hi": round(bhi, 6),
        "p25": round(float(np.quantile(arr, 0.25)), 6),
        "p75": round(float(np.quantile(arr, 0.75)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _f(val: str) -> float:
    try:
        return float(val)
    except Exception:
        return math.nan


def analyze(tag: str) -> dict:
    runs = read_csv(RESULTS / f"th10-{tag}-runs.csv")
    pairs = read_csv(RESULTS / f"th10-{tag}-pairs.csv")
    manifest = read_csv(RESULTS / f"th10-{tag}-manifest.csv")
    meta = json.loads((RESULTS / f"th10-{tag}-meta.json").read_text(encoding="utf-8"))

    # 1. Convergence counts per (family, trait, rule, ratio)
    conv_table = []
    for fam in ("two_stage", "natural"):
        for trait in ("norot", "rot"):
            for rule in ("HalfPCFR+", "CFR+"):
                for rat in ("r0.25", "r1.0", "r4.0"):
                    sub = [r for r in runs if r["family"] == fam and r["trait"] == trait and r["rule"] == rule and r["ratio"] == rat]
                    if not sub:
                        continue
                    nc = sum(1 for r in sub if int(r["converged"]) == 0)
                    nc_s = sum(1 for r in sub if int(r["converged_strict"]) == 0)
                    nc_l = sum(1 for r in sub if int(r["converged_last"]) == 0)
                    conv_table.append({
                        "family": fam, "trait": trait, "rule": rule, "ratio": rat,
                        "n": len(sub), "nonconv": nc, "nonconv_frac": round(nc / len(sub), 4),
                        "nonconv_strict": nc_s, "nonconv_last": nc_l,
                        "med_e_avg": round(float(np.median([_f(r["e_avg"]) for r in sub])), 6),
                        "med_e_last": round(float(np.median([_f(r["e_last"]) for r in sub])), 6),
                    })

    # 2. S1: Asymmetric initial sums spread on 2-stage same-path trees (primary: HalfPCFR+)
    def s1_block(fam_filter, trait_filter, rule_name="HalfPCFR+", metric="d_box", conv_col="all_conv"):
        sub = [
            p for p in pairs
            if p["kind"] == "init_spread"
            and p["rule"] == rule_name
            and (fam_filter is None or p["family"] == fam_filter)
            and (trait_filter is None or p["trait"] == trait_filter)
        ]
        n_tot = len(sub)
        conv = [p for p in sub if int(p[conv_col]) == 1]
        n_nonconv = n_tot - len(conv)
        nc_frac = (n_nonconv / n_tot) if n_tot else math.nan
        vals = [_f(p[metric]) for p in conv]
        st = fmt_ci(vals)
        return {
            "n_total": n_tot,
            "n_conv": len(conv),
            "n_nonconv": n_nonconv,
            "nonconv_frac": round(nc_frac, 4) if not math.isnan(nc_frac) else math.nan,
            **st,
            "verdict": verdict_s1(st["lo"], st["hi"], nc_frac) if n_tot else "UNDECIDED",
        }

    s1 = {
        "primary_two_stage_all": s1_block("two_stage", None, "HalfPCFR+", "d_box", "all_conv"),
        "two_stage_norot": s1_block("two_stage", "norot", "HalfPCFR+", "d_box", "all_conv"),
        "two_stage_rot": s1_block("two_stage", "rot", "HalfPCFR+", "d_box", "all_conv"),
        "two_stage_all_cfrplus": s1_block("two_stage", None, "CFR+", "d_box", "all_conv"),
        "two_stage_norot_cfrplus": s1_block("two_stage", "norot", "CFR+", "d_box", "all_conv"),
        "two_stage_rot_cfrplus": s1_block("two_stage", "rot", "CFR+", "d_box", "all_conv"),
        "natural_all": s1_block("natural", None, "HalfPCFR+", "d_box", "all_conv"),
        "natural_norot": s1_block("natural", "norot", "HalfPCFR+", "d_box", "all_conv"),
        "natural_rot": s1_block("natural", "rot", "HalfPCFR+", "d_box", "all_conv"),
        # Sensitivities
        "sens_two_stage_all_reached": s1_block("two_stage", None, "HalfPCFR+", "d_box_reached", "all_conv"),
        "sens_two_stage_all_linf": s1_block("two_stage", None, "HalfPCFR+", "d_linf", "all_conv"),
        "sens_two_stage_all_strict": s1_block("two_stage", None, "HalfPCFR+", "d_box", "all_conv_strict"),
        "sens_two_stage_all_last": s1_block("two_stage", None, "HalfPCFR+", "d_box_last", "all_conv_last"),
    }

    # 3. S2: HalfPCFR+ vs CFR+ selection agreement on converged norot games (baseline r1.0)
    def s2_block(fam_filter, trait_filter, ratio_name="r1.0", metric="d_box", conv_col="all_conv"):
        sub = [
            p for p in pairs
            if p["kind"] == "rule_agree"
            and p["ratio"] == ratio_name
            and (fam_filter is None or p["family"] == fam_filter)
            and (trait_filter is None or p["trait"] == trait_filter)
        ]
        n_tot = len(sub)
        conv = [p for p in sub if int(p[conv_col]) == 1]
        n_nonconv = n_tot - len(conv)
        vals = [_f(p[metric]) for p in conv]
        st = fmt_ci(vals)
        return {
            "n_total": n_tot,
            "n_conv": len(conv),
            "n_nonconv": n_nonconv,
            "nonconv_frac": round(n_nonconv / n_tot, 4) if n_tot else math.nan,
            **st,
            "verdict": verdict_s2(st["lo"], st["hi"]) if n_tot else "UNDECIDED",
        }

    s2 = {
        "primary_norot_all": s2_block(None, "norot", "r1.0", "d_box", "all_conv"),
        "norot_two_stage": s2_block("two_stage", "norot", "r1.0", "d_box", "all_conv"),
        "norot_natural": s2_block("natural", "norot", "r1.0", "d_box", "all_conv"),
        "rot_all_contrast": s2_block(None, "rot", "r1.0", "d_box", "all_conv"),
        "rot_two_stage": s2_block("two_stage", "rot", "r1.0", "d_box", "all_conv"),
        "rot_natural": s2_block("natural", "rot", "r1.0", "d_box", "all_conv"),
        # Sensitivities
        "sens_norot_reached": s2_block(None, "norot", "r1.0", "d_box_reached", "all_conv"),
        "sens_norot_linf": s2_block(None, "norot", "r1.0", "d_linf", "all_conv"),
        "sens_norot_strict": s2_block(None, "norot", "r1.0", "d_box", "all_conv_strict"),
        "sens_norot_last": s2_block(None, "norot", "r1.0", "d_box_last", "all_conv_last"),
        "sens_norot_r0.25": s2_block(None, "norot", "r0.25", "d_box", "all_conv"),
        "sens_norot_r4.0": s2_block(None, "norot", "r4.0", "d_box", "all_conv"),
    }

    # 4. S3: Early-stop predictor x_early(T=100) vs uniform x_0 (primary: HalfPCFR+, r1.0)
    def s3_block(fam_filter, trait_filter, rule_name="HalfPCFR+", ratio_name="r1.0", col="pred_ratio", conv_col="converged"):
        sub = [
            r for r in runs
            if r["rule"] == rule_name
            and r["ratio"] == ratio_name
            and (fam_filter is None or r["family"] == fam_filter)
            and (trait_filter is None or r["trait"] == trait_filter)
        ]
        n_tot = len(sub)
        conv = [r for r in sub if int(r[conv_col]) == 1]
        n_nonconv = n_tot - len(conv)
        raw_vals = [_f(r[col]) for r in conv]
        n_zero_denom = sum(1 for v in raw_vals if math.isnan(v))
        vals = [v for v in raw_vals if not math.isnan(v)]
        st = fmt_ci(vals)
        return {
            "n_total": n_tot,
            "n_conv": len(conv),
            "n_nonconv": n_nonconv,
            "n_zero_x0_end": n_zero_denom,
            **st,
            "verdict": verdict_s3(st["lo"], st["hi"]) if vals else "UNDECIDED",
        }

    s3 = {
        "primary_all": s3_block(None, None, "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "norot_all": s3_block(None, "norot", "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "rot_all": s3_block(None, "rot", "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "two_stage_all": s3_block("two_stage", None, "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "two_stage_norot": s3_block("two_stage", "norot", "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "two_stage_rot": s3_block("two_stage", "rot", "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "natural_all": s3_block("natural", None, "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "natural_norot": s3_block("natural", "norot", "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "natural_rot": s3_block("natural", "rot", "HalfPCFR+", "r1.0", "pred_ratio", "converged"),
        "secondary_cfrplus_all": s3_block(None, None, "CFR+", "r1.0", "pred_ratio", "converged"),
        "secondary_cfrplus_norot": s3_block(None, "norot", "CFR+", "r1.0", "pred_ratio", "converged"),
        "secondary_cfrplus_rot": s3_block(None, "rot", "CFR+", "r1.0", "pred_ratio", "converged"),
        # Sensitivities
        "sens_reached": s3_block(None, None, "HalfPCFR+", "r1.0", "pred_ratio_reached", "converged"),
        "sens_strict": s3_block(None, None, "HalfPCFR+", "r1.0", "pred_ratio", "converged_strict"),
        "sens_last": s3_block(None, None, "HalfPCFR+", "r1.0", "pred_ratio_last", "converged_last"),
    }

    # Diagnostic: distance from converged run to lp_inner & outside exact E_0 box
    lp_diag = {}
    out_diag = {}
    for trait in ("norot", "rot"):
        sub = [
            _f(r["d_box_lp_end"]) for r in runs
            if r["rule"] == "HalfPCFR+" and r["ratio"] == "r1.0" and r["trait"] == trait and int(r["converged"]) == 1
        ]
        lp_diag[trait] = fmt_ci(sub)
        if runs and "d_box_out_end" in runs[0]:
            sub_o = [
                _f(r["d_box_out_end"]) for r in runs
                if r["rule"] == "HalfPCFR+" and r["trait"] == trait and int(r["converged"]) == 1
            ]
            out_diag[trait] = fmt_ci(sub_o)

    report = {
        "tag": tag,
        "meta": meta,
        "n_manifest": len(manifest),
        "convergence": conv_table,
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "diag_dist_to_lp_inner": lp_diag,
        "diag_dist_outside_E0_box": out_diag,
    }
    return report


def print_report(rep: dict) -> None:
    print(f"=== T10 REPORT: {rep['tag']} (n_games={rep['n_manifest']}, passes={rep['meta']['passes']}) ===")
    print("\n--- Convergence per (family, trait, rule, ratio) [tol=1e-3] ---")
    for row in rep["convergence"]:
        print(
            f"  {row['family']:9s} {row['trait']:5s} {row['rule']:9s} {row['ratio']:5s}: "
            f"nonconv={row['nonconv']:2d}/{row['n']:2d} ({100*row['nonconv_frac']:5.1f}%) "
            f"strict_nc={row['nonconv_strict']:2d} last_nc={row['nonconv_last']:2d} "
            f"med_e_avg={row['med_e_avg']:.2e} med_e_last={row['med_e_last']:.2e}"
        )

    for key in ("S1", "S2", "S3"):
        print(f"\n--- {key} ---")
        for name, b in rep[key].items():
            print(
                f"  {name:26s}: {b['verdict']:9s} | n_conv={b['n_conv']:2d}/{b['n_total']:2d} "
                f"(nc={b['n_nonconv']:2d}) | med={b['med']:.4f} exact95=[{b['lo']:.4f}, {b['hi']:.4f}] "
                f"boot95=[{b['boot_lo']:.4f}, {b['boot_hi']:.4f}]"
            )

    print("\n--- Diagnostic: d_box(HalfPCFR+ r1.0, lp_inner) ---")
    for tr, b in rep["diag_dist_to_lp_inner"].items():
        print(f"  {tr:5s}: n={b['n']} med={b['med']:.4f} exact95=[{b['lo']:.4f}, {b['hi']:.4f}] max={b['max']:.4f}")
    if rep.get("diag_dist_outside_E0_box"):
        print("\n--- Diagnostic: d_box_outside_E0 (HalfPCFR+, all ratios, converged) ---")
        for tr, b in rep["diag_dist_outside_E0_box"].items():
            print(f"  {tr:5s}: n={b['n']} med={b['med']:.4f} p75={b['p75']:.4f} max={b['max']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--write-json", action="store_true")
    args = ap.parse_args()
    rep = analyze(args.tag)
    print_report(rep)
    if args.write_json:
        out = RESULTS / f"th10-{args.tag}-summary.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
