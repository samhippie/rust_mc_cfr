"""Topic T12 reader: Pre-registered verdicts (G1, G2, G3) with exact >=95% median CIs.

Implements all T12 + RT10 methodology guarantees:
  1. Exact >=95% symmetric order-statistic binomial CI for the median (using
     exact integer math.comb; NEVER the <95% off-by-one bug from th10_read.py).
     Reports exact coverage, 0-based order-stat indices, and 10,000-resample
     bootstrap 95% CI alongside.
  2. Strictly separates non-convergence (`e_avg = nash_conv_avg / range > 1e-3`)
     from selection — NEVER plugs `d_norm = 1.0`.
  3. Pre-stratified by exact game trait (`norot` vs `rot`), never by run outcome.
  4. Reports all pre-registered verdicts (G1, G2, G3), sensitivities (`d_box_reached`,
     `d_linf`, strict `e_avg <= 1e-4`, `e_last <= 1e-3`), secondary contrasts
     (`half_r0` vs `cfrplus_r0`, `lcfr_r0` vs `cfrplus_r0`, etc.), `S_end_max/range`,
     `S_0/max|m_1|` (global and worst-infoset), distance to `lp_inner`, distance to `x_0`,
     and distance outside exact `E_0` box.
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

RESULTS = Path(__file__).resolve().parent.parent / "results"

ARM_ORDER = [
    "half_r0",
    "cfrplus_r0",
    "dcfr_r0",
    "lcfr_r0",
    "half_tiny_025",
    "half_tiny_400",
]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def median_ci_exact(
    values: list[float],
    alpha: float = 0.05,
) -> tuple[float, float, float, float, int, int]:
    """Exact distribution-free symmetric order-statistic >= (1 - alpha) CI for the median.

    Returns (median, lo, hi, exact_coverage, lo_idx_0based, hi_idx_0based).

    For a sorted 0-indexed array `arr` of length n >= 2, choosing symmetric indices
    `lo_idx = k`, `hi_idx = n - 1 - k` (1-indexed order statistics [X_(k+1), X_(n-k)])
    gives exact binomial coverage for the population median:
        P(k + 1 <= Bin(n, 0.5) <= n - 1 - k) = 1 - 2 * P(Bin(n, 0.5) <= k).
    We select the largest k in {0, ..., (n - 1) // 2} with exact_coverage >= 1 - alpha.
    If n <= 5 (so even k = 0 has coverage < 1 - alpha), returns k = 0 with its true
    coverage `1 - 2 / 2^n`.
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
    seed: int = 12_2026,
) -> tuple[float, float]:
    arr = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def verdict_g1(ci_lo: float, ci_hi: float, nonconv_frac: float) -> str:
    """G1: WASHES_OUT if CI upper <= 0.05 & nc < 20%; PERSISTS if CI lower >= 0.10 & nc < 20%; else UNDECIDED."""
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if ci_hi <= 0.05:
        return "WASHES_OUT"
    if ci_lo >= 0.10:
        return "PERSISTS"
    return "UNDECIDED"


def verdict_g2(ci_lo: float, ci_hi: float, nonconv_frac: float) -> str:
    """G2: AGREE if CI upper <= 0.03 & nc < 20%; DIVERGE if CI lower >= 0.08 & nc < 20%; else UNDECIDED."""
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if ci_hi <= 0.03:
        return "AGREE"
    if ci_lo >= 0.08:
        return "DIVERGE"
    return "UNDECIDED"


def verdict_g3(ci_lo: float, ci_hi: float, nonconv_frac: float) -> str:
    """G3: AGREE if CI upper <= 0.05 & nc < 20%; DIVERGE if CI lower >= 0.12 & nc < 20%; else UNDECIDED."""
    if math.isnan(ci_lo) or math.isnan(ci_hi) or math.isnan(nonconv_frac) or nonconv_frac >= 0.20:
        return "UNDECIDED"
    if ci_hi <= 0.05:
        return "AGREE"
    if ci_lo >= 0.12:
        return "DIVERGE"
    return "UNDECIDED"


def fmt_ci(values: list[float]) -> dict:
    arr = [v for v in values if not math.isnan(v)]
    if not arr:
        return {
            "n": 0,
            "med": math.nan,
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


def _f(val: str) -> float:
    try:
        return float(val)
    except Exception:
        return math.nan


def analyze(tag: str) -> dict:
    runs = read_csv(RESULTS / f"th12-{tag}-runs.csv")
    pairs = read_csv(RESULTS / f"th12-{tag}-pairs.csv")
    manifest = read_csv(RESULTS / f"th12-{tag}-manifest.csv")
    meta = json.loads((RESULTS / f"th12-{tag}-meta.json").read_text(encoding="utf-8"))

    # 1. Convergence counts per (family, trait, arm) and overall per arm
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

    # Helper for pairwise contrast blocks
    def pair_block(
        kind: str,
        fam_filter: str | None,
        trait_filter: str | None,
        verdict_fn=None,
        metric: str = "d_box",
        conv_col: str = "all_conv",
    ) -> dict:
        sub = [
            p for p in pairs
            if p["kind"] == kind
            and (fam_filter is None or p["family"] == fam_filter)
            and (trait_filter is None or p["trait"] == trait_filter)
        ]
        n_tot = len(sub)
        conv = [p for p in sub if int(p[conv_col]) == 1]
        n_nonconv = n_tot - len(conv)
        nc_frac = (n_nonconv / n_tot) if n_tot else math.nan
        vals = [_f(p[metric]) for p in conv]
        st = fmt_ci(vals)
        out = {
            "kind": kind,
            "n_total": n_tot,
            "n_conv": len(conv),
            "n_nonconv": n_nonconv,
            "nonconv_frac": round(nc_frac, 4) if not math.isnan(nc_frac) else math.nan,
            **st,
        }
        if verdict_fn is not None:
            out["verdict"] = verdict_fn(st["lo"], st["hi"], nc_frac) if n_tot else "UNDECIDED"
        return out

    # 2. G1: Does tiny-start asymmetry wash out? d_box(half_tiny_025, half_tiny_400)
    g1 = {
        "primary_all": pair_block("G1_tiny_asym", None, None, verdict_g1),
        "norot_all": pair_block("G1_tiny_asym", None, "norot", verdict_g1),
        "rot_all": pair_block("G1_tiny_asym", None, "rot", verdict_g1),
        "two_stage_all": pair_block("G1_tiny_asym", "two_stage", None, verdict_g1),
        "two_stage_norot": pair_block("G1_tiny_asym", "two_stage", "norot", verdict_g1),
        "two_stage_rot": pair_block("G1_tiny_asym", "two_stage", "rot", verdict_g1),
        "natural_all": pair_block("G1_tiny_asym", "natural", None, verdict_g1),
        "natural_norot": pair_block("G1_tiny_asym", "natural", "norot", verdict_g1),
        "natural_rot": pair_block("G1_tiny_asym", "natural", "rot", verdict_g1),
        # Sensitivities
        "sens_all_reached": pair_block("G1_tiny_asym", None, None, verdict_g1, metric="d_box_reached"),
        "sens_all_linf": pair_block("G1_tiny_asym", None, None, verdict_g1, metric="d_linf"),
        "sens_all_strict": pair_block("G1_tiny_asym", None, None, verdict_g1, conv_col="all_conv_strict"),
        "sens_all_last": pair_block("G1_tiny_asym", None, None, verdict_g1, metric="d_box_last", conv_col="all_conv_last"),
    }

    # 3. G2: Rule-family divergence from R_0=0 on norot: d_box(dcfr_r0, cfrplus_r0)
    g2 = {
        "primary_norot_all": pair_block("G2_dcfr_vs_cfrplus", None, "norot", verdict_g2),
        "norot_two_stage": pair_block("G2_dcfr_vs_cfrplus", "two_stage", "norot", verdict_g2),
        "norot_natural": pair_block("G2_dcfr_vs_cfrplus", "natural", "norot", verdict_g2),
        "rot_all_contrast": pair_block("G2_dcfr_vs_cfrplus", None, "rot", verdict_g2),
        "rot_two_stage": pair_block("G2_dcfr_vs_cfrplus", "two_stage", "rot", verdict_g2),
        "rot_natural": pair_block("G2_dcfr_vs_cfrplus", "natural", "rot", verdict_g2),
        # Sensitivities
        "sens_norot_reached": pair_block("G2_dcfr_vs_cfrplus", None, "norot", verdict_g2, metric="d_box_reached"),
        "sens_norot_linf": pair_block("G2_dcfr_vs_cfrplus", None, "norot", verdict_g2, metric="d_linf"),
        "sens_norot_strict": pair_block("G2_dcfr_vs_cfrplus", None, "norot", verdict_g2, conv_col="all_conv_strict"),
        "sens_norot_last": pair_block("G2_dcfr_vs_cfrplus", None, "norot", verdict_g2, metric="d_box_last", conv_col="all_conv_last"),
    }

    # 4. G3: Rule-family divergence from R_0=0 on rot: d_box(dcfr_r0, half_r0)
    g3 = {
        "primary_rot_all": pair_block("G3_dcfr_vs_half", None, "rot", verdict_g3),
        "rot_two_stage": pair_block("G3_dcfr_vs_half", "two_stage", "rot", verdict_g3),
        "rot_natural": pair_block("G3_dcfr_vs_half", "natural", "rot", verdict_g3),
        "norot_all_contrast": pair_block("G3_dcfr_vs_half", None, "norot", verdict_g3),
        "norot_two_stage": pair_block("G3_dcfr_vs_half", "two_stage", "norot", verdict_g3),
        "norot_natural": pair_block("G3_dcfr_vs_half", "natural", "norot", verdict_g3),
        # Sensitivities
        "sens_rot_reached": pair_block("G3_dcfr_vs_half", None, "rot", verdict_g3, metric="d_box_reached"),
        "sens_rot_linf": pair_block("G3_dcfr_vs_half", None, "rot", verdict_g3, metric="d_linf"),
        "sens_rot_strict": pair_block("G3_dcfr_vs_half", None, "rot", verdict_g3, conv_col="all_conv_strict"),
        "sens_rot_last": pair_block("G3_dcfr_vs_half", None, "rot", verdict_g3, metric="d_box_last", conv_col="all_conv_last"),
    }

    # 5. Secondary contrasts
    secondary = {}
    for skind in (
        "sec_half_vs_cfrplus",
        "sec_lcfr_vs_cfrplus",
        "sec_dcfr_vs_lcfr",
        "sec_lcfr_vs_half",
        "sec_tiny025_vs_half_r0",
        "sec_tiny400_vs_half_r0",
    ):
        secondary[skind] = {
            "all": pair_block(skind, None, None),
            "norot": pair_block(skind, None, "norot"),
            "rot": pair_block(skind, None, "rot"),
            "two_stage_norot": pair_block(skind, "two_stage", "norot"),
            "two_stage_rot": pair_block(skind, "two_stage", "rot"),
            "natural_norot": pair_block(skind, "natural", "norot"),
            "natural_rot": pair_block(skind, "natural", "rot"),
        }

    # 6. Per-arm diagnostics: S_end_max/range, d_box(arm, lp_inner), d_box(arm, x0), d_box_outside_E0
    s_end_diag = {}
    lp_diag = {}
    x0_diag = {}
    out_diag = {}
    for arm in ARM_ORDER:
        s_end_diag[arm] = {}
        lp_diag[arm] = {}
        x0_diag[arm] = {}
        out_diag[arm] = {}
        for trait in ("all", "norot", "rot"):
            sub = [
                r for r in runs
                if r["arm"] == arm
                and (trait == "all" or r["trait"] == trait)
                and int(r["converged"]) == 1
            ]
            s_end_diag[arm][trait] = fmt_ci([_f(r["S_end_max"]) for r in sub])
            lp_diag[arm][trait] = fmt_ci([_f(r["d_box_lp_end"]) for r in sub])
            x0_diag[arm][trait] = fmt_ci([_f(r["d_box_x0_end"]) for r in sub])
            out_diag[arm][trait] = fmt_ci([_f(r["d_box_out_end"]) for r in sub])

    # 7. Tiny-start S_0 / max|m_1| audit (Critic Fix #2)
    tiny_m1_diag = {}
    for arm in ("half_tiny_025", "half_tiny_400"):
        sub = [r for r in runs if r["arm"] == arm]
        tiny_m1_diag[arm] = {
            "S0_over_max_m1_global": fmt_ci([_f(r["S0_over_max_m1_global"]) for r in sub]),
            "S0_over_m1_info_med": fmt_ci([_f(r["S0_over_m1_info_med"]) for r in sub]),
            "S0_over_m1_info_max": fmt_ci([_f(r["S0_over_m1_info_max"]) for r in sub]),
            "S0_over_m1_info_reached_max": fmt_ci([_f(r["S0_over_m1_info_reached_max"]) for r in sub]),
            "min_nonzero_m1_over_range": fmt_ci([_f(r["min_nonzero_m1_over_range"]) for r in sub]),
        }

    return {
        "tag": tag,
        "meta": meta,
        "n_manifest": len(manifest),
        "convergence_by_arm": conv_by_arm,
        "convergence": conv_table,
        "G1": g1,
        "G2": g2,
        "G3": g3,
        "secondary": secondary,
        "diag_S_end_max_over_range": s_end_diag,
        "diag_dist_to_lp_inner": lp_diag,
        "diag_dist_to_x0": x0_diag,
        "diag_dist_outside_E0_box": out_diag,
        "diag_tiny_S0_over_m1": tiny_m1_diag,
    }


def _fmt_block(b: dict) -> str:
    cov_pct = 100.0 * b.get("cov", 0.0)
    verd = f"{b['verdict']:10s} | " if "verdict" in b else ""
    return (
        f"{verd}n_conv={b['n_conv']:2d}/{b['n_total']:2d} (nc={b['n_nonconv']:2d}) | "
        f"med={b['med']:.4f} exact({cov_pct:5.2f}%)=[{b['lo']:.4f}, {b['hi']:.4f}] "
        f"boot95=[{b['boot_lo']:.4f}, {b['boot_hi']:.4f}]"
    )


def print_report(rep: dict) -> None:
    print(f"=== T12 REPORT: {rep['tag']} (n_games={rep['n_manifest']}, passes={rep['meta']['passes']}) ===")

    print("\n--- Convergence summary by arm [tol=1e-3, strict=1e-4] ---")
    for arm, r in rep["convergence_by_arm"].items():
        print(
            f"  {arm:14s}: nonconv={r['nonconv']:2d}/{r['n']:2d} ({100*r['nonconv_frac']:5.1f}%) "
            f"strict_nc={r['nonconv_strict']:2d} last_nc={r['nonconv_last']:2d} "
            f"med_e_avg={r['med_e_avg']:.2e} max_e_avg={r['max_e_avg']:.2e} med_e_last={r['med_e_last']:.2e}"
        )

    print("\n--- Convergence per (family, trait, arm) [tol=1e-3] ---")
    for row in rep["convergence"]:
        if row["nonconv"] > 0 or row["nonconv_strict"] > 0:
            print(
                f"  {row['family']:9s} {row['trait']:5s} {row['arm']:14s}: "
                f"nc={row['nonconv']:2d}/{row['n']:2d} strict_nc={row['nonconv_strict']:2d} "
                f"last_nc={row['nonconv_last']:2d} max_e_avg={row['max_e_avg']:.2e}"
            )

    for key in ("G1", "G2", "G3"):
        print(f"\n--- {key} ---")
        for name, b in rep[key].items():
            print(f"  {name:24s}: {_fmt_block(b)}")

    print("\n--- Secondary Contrasts (converged, d_box) ---")
    for skind, sub in rep["secondary"].items():
        print(f"  [{skind}]")
        for sc in ("all", "norot", "rot"):
            print(f"    {sc:8s}: {_fmt_block(sub[sc])}")

    print("\n--- Diagnostic: S_end_max / range (converged) ---")
    for arm in ARM_ORDER:
        dn = rep["diag_S_end_max_over_range"][arm]["norot"]
        dr = rep["diag_S_end_max_over_range"][arm]["rot"]
        print(
            f"  {arm:14s}: norot med={dn['med']:.4f} max={dn['max']:.4f} | "
            f"rot med={dr['med']:.4f} max={dr['max']:.4f}"
        )

    print("\n--- Diagnostic: d_box(arm, lp_inner) and d_box(arm, x_0) (converged) ---")
    for arm in ARM_ORDER:
        ln = rep["diag_dist_to_lp_inner"][arm]["norot"]
        lr = rep["diag_dist_to_lp_inner"][arm]["rot"]
        xn = rep["diag_dist_to_x0"][arm]["norot"]
        xr = rep["diag_dist_to_x0"][arm]["rot"]
        print(
            f"  {arm:14s}: lp_inner norot={ln['med']:.4f} rot={lr['med']:.4f} | "
            f"x_0 norot={xn['med']:.4f} rot={xr['med']:.4f}"
        )

    print("\n--- Diagnostic: Tiny-start S_0 / max|m_1| (Critic Fix #2) ---")
    for arm in ("half_tiny_025", "half_tiny_400"):
        d = rep["diag_tiny_S0_over_m1"][arm]
        g = d["S0_over_max_m1_global"]
        im = d["S0_over_m1_info_med"]
        ix = d["S0_over_m1_info_max"]
        ir = d["S0_over_m1_info_reached_max"]
        print(
            f"  {arm:14s}: global med={g['med']:.2e} max={g['max']:.2e} | "
            f"info_med med={im['med']:.2e} max={im['max']:.2e} | "
            f"info_max med={ix['med']:.2e} max={ix['max']:.2e} | "
            f"reached_max med={ir['med']:.2e} max={ir['max']:.2e}"
        )

    print("\n--- Diagnostic: d_box_outside_E0 (converged) ---")
    for arm in ARM_ORDER:
        on = rep["diag_dist_outside_E0_box"][arm]["norot"]
        or_ = rep["diag_dist_outside_E0_box"][arm]["rot"]
        print(f"  {arm:14s}: norot max={on['max']:.6f} | rot max={or_['max']:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--write-json", action="store_true")
    args = ap.parse_args()
    rep = analyze(args.tag)
    print_report(rep)
    if args.write_json:
        out = RESULTS / f"th12-{args.tag}-summary.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")
        if args.tag == "main":
            out_alias = RESULTS / "th12-summary.json"
            out_alias.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"Wrote {out_alias}")


if __name__ == "__main__":
    main()
