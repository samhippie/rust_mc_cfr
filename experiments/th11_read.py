"""Topic T11 reader: computes pre-registered verdicts, exact CIs, censoring counts, and exports CSVs.

Reads raw JSONL from F:/claude-hdd-scratch/theory/T11/ and exports compact summaries to
code/rust_mc_cfr-lab/results/th11-*.csv (plus th11-summary.json).
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HOME = Path("F:/claude-hdd-scratch/theory/T11")
RES = Path(__file__).resolve().parent.parent / "results"


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def t_ci95(vals):
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    m = float(arr.mean())
    if n < 2:
        return m, (m, m), n
    sd = float(arr.std(ddof=1))
    hw = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return m, (m - hw, m + hw), n


def ols_slope(xs, ys):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    xc = x - x.mean()
    return float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))


def analyze_t11a(cohort: str, path: Path, out_rows):
    rows = load_jsonl(path)
    if not rows:
        return None
    # Index by (seed, eps)
    by_seed = {}
    for r in rows:
        eps_r = round(float(r["eps"]), 12)
        di = r["deltas"].index(0.01) if 0.01 in r["deltas"] else 1
        rec = dict(
            cohort=cohort,
            used=bool(r.get("used", cohort != "fresh")),
            seed=int(r["seed"]),
            eps=float(r["eps"]),
            horizon=int(r["horizon"]),
            wait_last_01=int(r["wait_last"][di]),
            cens_last_01=bool(r["cens_last"][di]),
            first_last_01=int(r["first_last"][di]),
            wait_avg_01=int(r["wait_avg"][di]),
            cens_avg_01=bool(r["cens_avg"][di]),
            wait_last_001=int(r["wait_last"][2]) if len(r["wait_last"]) > 2 else -1,
            cens_last_001=bool(r["cens_last"][2]) if len(r["cens_last"]) > 2 else False,
            final_ev_last=float(r["final_ev_last"]),
            final_nc_last=float(r["final_nc_last"]) if r.get("final_nc_last") is not None else float("nan"),
            max_burst_last=float(r["max_burst_last"]),
            max_burst_step=int(r["max_burst_step"]),
            elapsed_ms=float(r["elapsed_ms"]),
        )
        out_rows.append(rec)
        by_seed.setdefault(rec["seed"], {})[eps_r] = rec

    eps_vals = sorted({round(r["eps"], 12) for r in out_rows if r["cohort"] == cohort}, reverse=True)
    log_inv_eps = [math.log10(1.0 / e) for e in eps_vals]

    slopes_last = []
    slopes_avg = []
    cens_draws_last = 0
    cens_draws_avg = 0
    cens_by_eps = {f"{e:.6g}": 0 for e in eps_vals}
    for s in sorted(by_seed):
        d = by_seed[s]
        if any(e not in d for e in eps_vals):
            continue
        any_c_last = False
        any_c_avg = False
        for e in eps_vals:
            if d[e]["cens_last_01"]:
                any_c_last = True
                cens_by_eps[f"{e:.6g}"] += 1
            if d[e]["cens_avg_01"]:
                any_c_avg = True
        if any_c_last:
            cens_draws_last += 1
        else:
            slopes_last.append(ols_slope(log_inv_eps, [math.log10(d[e]["wait_last_01"]) for e in eps_vals]))
        if any_c_avg:
            cens_draws_avg += 1
        else:
            slopes_avg.append(ols_slope(log_inv_eps, [math.log10(d[e]["wait_avg_01"]) for e in eps_vals]))

    n_total = len(by_seed)
    cens_frac = cens_draws_last / n_total if n_total else 1.0
    m_l, ci_l, n_l = t_ci95(slopes_last) if slopes_last else (float("nan"), (float("nan"), float("nan")), 0)
    m_a, ci_a, n_a = t_ci95(slopes_avg) if slopes_avg else (float("nan"), (float("nan"), float("nan")), 0)

    # Pre-registered verdict (strictly only meaningful for fresh n=12)
    if cens_frac > 0.20 or n_l == 0:
        verdict = "Undecided (>20% censored)"
    elif ci_l[0] >= 1.75 and ci_l[1] <= 2.25:
        verdict = "O(1/eps^2)"
    elif ci_l[0] >= 0.75 and ci_l[1] <= 1.25:
        verdict = "~1/eps"
    else:
        verdict = "Undecided"

    # Per-eps medians (uncensored only + all)
    meds_last = {}
    for e in eps_vals:
        ws = [by_seed[s][e]["wait_last_01"] for s in by_seed if e in by_seed[s] and not by_seed[s][e]["cens_last_01"]]
        meds_last[f"{e:.6g}"] = float(np.median(ws)) if ws else float("nan")

    return dict(
        cohort=cohort,
        n_seeds=n_total,
        cens_draws_last=cens_draws_last,
        cens_frac_last=cens_frac,
        cens_by_eps=cens_by_eps,
        slope_last_mean=m_l,
        slope_last_ci95=list(ci_l),
        slope_last_n=n_l,
        slopes_last=[round(x, 4) for x in slopes_last],
        slope_avg_mean=m_a,
        slope_avg_ci95=list(ci_a),
        slope_avg_n=n_a,
        medians_uncens_last=meds_last,
        burst_count_gt_001=sum(1 for s in by_seed for e in by_seed[s] if by_seed[s][e]["max_burst_last"] > 0.001),
        max_burst_overall=max(by_seed[s][e]["max_burst_last"] for s in by_seed for e in by_seed[s]),
        verdict=verdict if cohort == "fresh" else f"diagnostic_only ({verdict})",
    )


def analyze_t11b_gapb(path: Path):
    rows = load_jsonl(path)
    if not rows:
        return None
    out_csv = RES / "th11-gapb.csv"
    cols = [
        "name", "seed", "depth_cls", "eps", "model", "exec_eps", "nodes", "infosets",
        "range", "size", "e_final", "e_avg_final", "max_r", "final_r",
        "max_cut", "max_raw_ex", "max_resid", "rel_resid_size_range", "rel_resid_size",
        "max_ratio_snap", "max_ratio_final", "snap_at_worst_final", "growth_max", "growth_same",
        "worst_p", "worst_k", "worst_r2", "worst_nocut", "worst_cut",
        "max_phi_drop", "min_id2_margin", "max_w_ratio", "max_w_ratio_large", "nan_flag", "wall_s",
    ]
    enriched = []
    for r in rows:
        e = dict(r)
        e["rel_resid_size_range"] = r["max_resid"] / max(r["size"] * r["range"], 1e-30)
        e["rel_resid_size"] = r["max_resid"] / max(r["size"], 1e-30)
        enriched.append(e)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in sorted(enriched, key=lambda x: x["seed"]):
            w.writerow({c: e[c] for c in cols})

    d1 = [e for e in enriched if e["depth_cls"] == "depth1"]
    d2 = [e for e in enriched if e["depth_cls"] == "depth2"]

    def stats_grp(grp):
        ratios = [e["max_ratio_final"] for e in grp]
        raw_ex = [e["max_raw_ex"] for e in grp]
        cuts = [e["max_cut"] for e in grp]
        rel_sr = [e["rel_resid_size_range"] for e in grp]
        rel_s = [e["rel_resid_size"] for e in grp]
        gt15 = sum(1 for e in grp if e["max_ratio_final"] > 1.5)
        gt20 = sum(1 for e in grp if e["max_ratio_final"] > 2.0)
        gt20_g2_same = sum(1 for e in grp if e["max_ratio_final"] > 2.0 and e["snap_at_worst_final"] > 0 and e["max_ratio_final"] / e["snap_at_worst_final"] >= 2.0)
        gt20_g2_max = sum(1 for e in grp if e["max_ratio_final"] > 2.0 and e["max_ratio_snap"] > 0 and e["max_ratio_final"] / e["max_ratio_snap"] >= 2.0)
        top = sorted(grp, key=lambda e: e["max_ratio_final"], reverse=True)[:5]
        return dict(
            n=len(grp),
            nan_count=sum(e["nan_flag"] for e in grp),
            raw_ex_gt0=sum(1 for x in raw_ex if x > 0.0),
            max_raw_ex=max(raw_ex),
            max_cut=max(cuts),
            ratio_10k_max=max(e["max_ratio_snap"] for e in grp),
            ratio_100k_med=float(np.median(ratios)),
            ratio_100k_p95=float(np.percentile(ratios, 95)),
            ratio_100k_max=max(ratios),
            gt_1_5=gt15,
            gt_2_0=gt20,
            gt_2_0_and_grow2x_same=gt20_g2_same,
            gt_2_0_and_grow2x_max=gt20_g2_max,
            resid_fail_sr=sum(1 for x in rel_sr if x > 1e-12),
            max_rel_resid_sr=max(rel_sr),
            resid_fail_s=sum(1 for x in rel_s if x > 1e-12),
            max_rel_resid_s=max(rel_s),
            max_phi_drop=max(e["max_phi_drop"] for e in grp),
            min_id2_margin=min(e["min_id2_margin"] for e in grp),
            max_w_ratio=max(e["max_w_ratio"] for e in grp),
            max_w_ratio_large=max(e["max_w_ratio_large"] for e in grp),
            e_final_ge_1e8=sum(1 for e in grp if e["e_final"] >= 1e-8),
            top5=[dict(name=e["name"], eps=e["eps"], model=e["model"], r10k=e["max_ratio_snap"],
                       snap_at_w=e["snap_at_worst_final"], r100k=e["max_ratio_final"],
                       g_max=e["growth_max"], g_same=e["growth_same"], raw_ex=e["max_raw_ex"]) for e in top],
        )

    s_all = stats_grp(enriched)
    s_d1 = stats_grp(d1)
    s_d2 = stats_grp(d2)

    if s_d2["gt_2_0_and_grow2x_max"] / max(s_d2["n"], 1) > 0.10:
        verdict_max = "Empirical NO (unbounded cut-term growth)"
    elif s_all["gt_1_5"] == 0:
        verdict_max = "Empirical Bounded (candidate for proof)"
    else:
        verdict_max = "Undecided"

    if s_d2["gt_2_0_and_grow2x_same"] / max(s_d2["n"], 1) > 0.10:
        verdict_same = "Empirical NO (unbounded cut-term growth)"
    elif s_all["gt_1_5"] == 0:
        verdict_same = "Empirical Bounded (candidate for proof)"
    else:
        verdict_same = "Undecided"

    return dict(
        all=s_all,
        depth1=s_d1,
        depth2=s_d2,
        verdict_using_max_ratio=verdict_max,
        verdict_using_same_place=verdict_same,
        tot_wall_s=sum(e["wall_s"] for e in enriched),
    )


def analyze_t11b_p2_50m(path: Path):
    rows = load_jsonl(path)
    if not rows:
        return None
    out_csv = RES / "th11-p2-50m.csv"
    cols = ["name", "seed", "amp", "passes", "solved", "e_final", "e_avg_final", "e_max_tail", "flips_last10p", "max_r", "final_r", "wall_s"]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["seed"]):
            w.writerow({c: r[c] for c in cols})
    return [dict(name=r["name"], passes=r["passes"], solved=r["solved"], e_final=r["e_final"],
                 e_avg_final=r["e_avg_final"], flips_last10p=r["flips_last10p"], max_r=r["max_r"],
                 wall_s=r["wall_s"], traces=r.get("traces", [])) for r in sorted(rows, key=lambda x: x["seed"])]


def main():
    RES.mkdir(parents=True, exist_ok=True)
    summary = {}

    a_rows = []
    s_used = analyze_t11a("used", HOME / "t11a_used.jsonl", a_rows)
    s_fresh = analyze_t11a("fresh", HOME / "t11a_fresh.jsonl", a_rows)
    if a_rows:
        out_csv = RES / "th11-d-neither.csv"
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(a_rows[0].keys()))
            w.writeheader()
            w.writerows(a_rows)
    if s_used:
        summary["T11A_used"] = s_used
    if s_fresh:
        summary["T11A_fresh"] = s_fresh

    d9_rows = load_jsonl(HOME / "t11a_used_d9.jsonl")
    if d9_rows:
        summary["T11A_used_d9_extra"] = d9_rows

    s_gapb = analyze_t11b_gapb(HOME / "t11b_gapb.jsonl")
    if s_gapb:
        summary["T11B_gapb"] = s_gapb

    s_p2 = analyze_t11b_p2_50m(HOME / "t11b_p2_50m.jsonl")
    if s_p2:
        summary["T11B_p2_50m"] = s_p2

    (RES / "th11-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
