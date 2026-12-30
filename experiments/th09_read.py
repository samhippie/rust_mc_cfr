"""Theory Batch 2 T9: Pre-registered reader for E1-E3 and S1-S4 (with 29 Dec 2026 pre-run amendments).

Implements exact decision lines from topics/theory/batch-02/T9.md:
  - Right-censored handling: NEVER plugs horizon cap into OLS. If >20% censored on a decade/cell -> Undecided.
  - E1: UC median + 95% CI (and raw max) of |slope| for /fitmin:1e-9 and /fitmin:1e-13 separately.
  - E2: Non-local PDCFR+ last-iterate per-digit (1e-4 -> 1e-5) decade slope across eps in {0.1, 0.0316, 0.01}
        (NN === D_coupled_s2 deduplicated; EN/NE target band [0.50, 1.20]).
  - E3: CFR+ & UC parity on EN/NE/LN/NL/D_coupled_s2 (=== NN) (delta=0.01, avg and last).
  - S1: cfr_es asymptotic slope at PRIMARY delta=0.15 (secondary delta=0.10 reported where uncensored).
  - S2a: Baseline effect m(cfr_es) - m(cfr_esb) on one & neither, delta=0.15 (and 0.10 secondary).
  - S2b: Fading effect m(cfr_esb) - m(dcfr_esb) on one & neither, delta=0.15 (and 0.10 secondary).
  - S3: cfr_os vs cfr_es on neither, EQUAL-NODES deciding clock (plus equal-traversals & equal-time).
  - S4: Floor effect m(plus_es) - m(cfr_es) on split & neither, delta=0.15 (and 0.10 secondary).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

DATA_DIR = "F:/claude-hdd-scratch/theory/T09/phase_b"
OUT_JSON = "code/rust_mc_cfr-lab/results/th09-summary.json"


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean_ci95(xs):
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0)
    m = float(np.mean(xs))
    if n == 1:
        return (m, m, m, 1)
    se = float(np.std(xs, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    return (m, m - tcrit * se, m + tcrit * se, n)


def median_ci95_boot(xs, seed=0, n_boot=4000):
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return (np.nan, np.nan, np.nan, 0)
    med = float(np.median(xs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(xs), size=(n_boot, len(xs)))
    boots = np.median(xs[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (med, float(lo), float(hi), len(xs))


def ols_slope_uncensored(eps_vals, y_vals, cens_flags):
    """Fit log10(y) vs log10(1/eps) ONLY if zero points censored; return (slope, cens_frac)."""
    cf = float(np.mean(cens_flags))
    if any(cens_flags) or any(y <= 0 for y in y_vals):
        return None, cf
    x = np.log10(1.0 / np.asarray(eps_vals, dtype=float))
    y = np.log10(np.asarray(y_vals, dtype=float))
    slope = float(np.polyfit(x, y, 1)[0])
    return slope, cf


def end_slope(eps_a, ya, ca, eps_b, yb, cb):
    if ca or cb or ya <= 0 or yb <= 0:
        return None
    return float((np.log10(yb) - np.log10(ya)) / (np.log10(1.0 / eps_b) - np.log10(1.0 / eps_a)))


def read_e1(uc_rows):
    out = {}
    for fitmin in ("fitmin_1e-9", "fitmin_1e-13"):
        abs_slopes = []
        cens_cnt = 0
        tot_cnt = 0
        for kind in ("split", "both"):
            by_draw = {}
            for r in uc_rows:
                if r["family"] == "one_stage" and r["kind"] == kind and r["fitmin"] == fitmin:
                    by_draw.setdefault(r["draw"], []).append(r)
            for d, recs in sorted(by_draw.items()):
                recs.sort(key=lambda x: -x["eps"])
                idx_01 = recs[0]["deltas"].index(0.01)
                eps = [x["eps"] for x in recs]
                ws = [x["wait_last"][idx_01] for x in recs]
                cs = [x["cens_last"][idx_01] for x in recs]
                tot_cnt += 1
                s, _ = ols_slope_uncensored(eps, ws, cs)
                if s is None:
                    cens_cnt += 1
                else:
                    abs_slopes.append(abs(s))
        med, lo, hi, n = median_ci95_boot(abs_slopes)
        rmax = float(np.max(abs_slopes)) if abs_slopes else np.nan
        if tot_cnt == 0 or cens_cnt / max(tot_cnt, 1) > 0.20:
            verdict = "Undecided (censored >20% or missing)"
        elif hi <= 0.05 and (fitmin != "fitmin_1e-13" or rmax <= 0.05):
            verdict = "YES"
        elif lo >= 0.15:
            verdict = "NO"
        else:
            verdict = "Undecided"
        out[fitmin] = {"median": med, "ci95": [lo, hi], "raw_max": rmax, "n": n, "cens": cens_cnt, "verdict": verdict}
    return out


def read_e2(exact_rows):
    # Pre-run amendment: NN === D_coupled_s2 deduplicated; eps in {0.1, 0.0316, 0.01}; EN/NE band [0.50, 1.20].
    classes = ("D_event_only_s2", "D_coupled_s2", "EN", "NE", "LN", "NL")
    res = {}
    for kind in classes:
        by_draw = {}
        for r in exact_rows:
            if r["family"] == "two_stage" and r["kind"] == kind and r["rule"] == "pdcfr+" and r["eps"] >= 0.009:
                by_draw.setdefault(r["draw"], []).append(r)
        slopes = []
        cens_draws = 0
        tot_draws = len(by_draw)
        for d, recs in sorted(by_draw.items()):
            recs.sort(key=lambda x: -x["eps"])
            i4 = recs[0]["deltas"].index(1e-4)
            i5 = recs[0]["deltas"].index(1e-5)
            eps = [x["eps"] for x in recs]
            dw = [x["wait_last"][i5] - x["wait_last"][i4] for x in recs]
            cs = [x["cens_last"][i4] or x["cens_last"][i5] or (x["wait_last"][i5] <= x["wait_last"][i4]) for x in recs]
            s, _ = ols_slope_uncensored(eps, dw, cs)
            if s is None:
                cens_draws += 1
            else:
                slopes.append(s)
        m, lo, hi, n = mean_ci95(slopes)
        cfrac = cens_draws / max(tot_draws, 1)
        res[kind] = {"mean": m, "ci95": [lo, hi], "n": n, "cens_frac": cfrac}

    def inside(k, a, b):
        return res[k]["cens_frac"] <= 0.20 and res[k]["ci95"][0] >= a and res[k]["ci95"][1] <= b

    def outside_by(k, a, b, margin=0.25):
        lo, hi = res[k]["ci95"]
        return res[k]["cens_frac"] <= 0.20 and (hi < a - margin or lo > b + margin)

    ok_dev = inside("D_event_only_s2", 0.80, 1.20)
    ok_dcp = inside("D_coupled_s2", 1.75, 2.25)
    ok_en = inside("EN", 0.50, 1.20)
    ok_ne = inside("NE", 0.50, 1.20)
    ok_ln = inside("LN", 0.80, 1.20)
    ok_nl = inside("NL", 0.80, 1.20)
    any_no = (
        outside_by("D_event_only_s2", 0.80, 1.20)
        or outside_by("D_coupled_s2", 1.75, 2.25)
        or outside_by("EN", 0.50, 1.20)
        or outside_by("NE", 0.50, 1.20)
        or outside_by("LN", 0.80, 1.20)
        or outside_by("NL", 0.80, 1.20)
    )
    any_cens = any(res[k]["cens_frac"] > 0.20 for k in classes)
    if any_cens:
        verdict = "Undecided (>20% censored)"
    elif ok_dev and ok_dcp and ok_en and ok_ne and ok_ln and ok_nl:
        verdict = "YES"
    elif any_no:
        verdict = "NO"
    else:
        verdict = "Undecided"
    return {"classes": res, "verdict": verdict}


def read_e3(exact_rows, uc_rows):
    # Deduplicated: D_coupled_s2 === NN
    e3_kinds = ("EN", "NE", "LN", "NL", "D_coupled_s2")
    res = {"cfr+_avg": {}, "uc_minus_pdcfr+": {}}
    for kind in e3_kinds:
        by_d = {}
        for r in exact_rows:
            if r["family"] == "two_stage" and r["kind"] == kind and r["rule"] == "cfr+" and r["eps"] >= 0.009:
                by_d.setdefault(r["draw"], []).append(r)
        slopes, cens = [], 0
        for d, recs in sorted(by_d.items()):
            recs.sort(key=lambda x: -x["eps"])
            idx = recs[0]["deltas"].index(0.01)
            s, _ = ols_slope_uncensored([x["eps"] for x in recs], [x["wait_avg"][idx] for x in recs], [x["cens_avg"][idx] for x in recs])
            if s is None:
                cens += 1
            else:
                slopes.append(s)
        m, lo, hi, n = mean_ci95(slopes)
        res["cfr+_avg"][kind] = {"mean": m, "ci95": [lo, hi], "n": n, "cens": cens}

        uc_d, pd_d = {}, {}
        for r in uc_rows:
            if r["family"] == "two_stage" and r["kind"] == kind and r["fitmin"] == "fitmin_1e-9" and r["eps"] >= 0.009:
                uc_d.setdefault(r["draw"], []).append(r)
        for r in exact_rows:
            if r["family"] == "two_stage" and r["kind"] == kind and r["rule"] == "pdcfr+" and r["eps"] >= 0.009:
                pd_d.setdefault(r["draw"], []).append(r)
        diffs, cens = [], 0
        for d in sorted(set(uc_d) & set(pd_d)):
            ur = sorted(uc_d[d], key=lambda x: -x["eps"])
            pr = sorted(pd_d[d], key=lambda x: -x["eps"])
            iu = ur[0]["deltas"].index(0.01)
            ip = pr[0]["deltas"].index(0.01)
            su, _ = ols_slope_uncensored([x["eps"] for x in ur], [x["wait_last"][iu] for x in ur], [x["cens_last"][iu] for x in ur])
            sp, _ = ols_slope_uncensored([x["eps"] for x in pr], [x["wait_last"][ip] for x in pr], [x["cens_last"][ip] for x in pr])
            if su is None or sp is None:
                cens += 1
            else:
                diffs.append(su - sp)
        m, lo, hi, n = mean_ci95(diffs)
        res["uc_minus_pdcfr+"][kind] = {"mean": m, "ci95": [lo, hi], "n": n, "cens": cens}
    any_cens = any(res["cfr+_avg"][k]["cens"] > 2 or res["uc_minus_pdcfr+"][k]["cens"] > 2 for k in e3_kinds)
    cfr_ok = all(0.75 <= res["cfr+_avg"][k]["mean"] <= 1.25 for k in e3_kinds)
    uc_ok = all(res["uc_minus_pdcfr+"][k]["ci95"][1] <= 0.10 for k in e3_kinds)
    uc_no = any(res["uc_minus_pdcfr+"][k]["ci95"][0] > 0.25 for k in e3_kinds)
    if any_cens:
        res["verdict"] = "Undecided (>20% censored)"
    elif cfr_ok and uc_ok:
        res["verdict"] = "YES"
    elif uc_no:
        res["verdict"] = "NO"
    else:
        res["verdict"] = "Undecided"
    return res


def sample_slopes_by_draw(sample_rows, mode, kind, clock="traversals", delta=0.25, val_field="lc_trav"):
    by_d = {}
    for r in sample_rows:
        if r["mode"] == mode and r["kind"] == kind and r["clock"] == clock:
            by_d.setdefault(r["draw"], []).append(r)
    full_s, last_s = {}, {}
    cens_last = 0
    for d, recs in sorted(by_d.items()):
        recs.sort(key=lambda x: -x["eps"])
        id_d = recs[0]["deltas"].index(delta)
        eps = [x["eps"] for x in recs]
        ws = [x[val_field][id_d] for x in recs]
        cs = [x["lc_cens"][id_d] for x in recs]
        sf, _ = ols_slope_uncensored(eps, ws, cs)
        # Final half-decade: 0.01 -> 0.00316 (last 2 points on 0.1..0.00316 grid; find exact matches)
        e01 = next((x for x in recs if abs(x["eps"] - 0.01) < 1e-4), None)
        e003 = next((x for x in recs if abs(x["eps"] - 10.0 ** -2.5) < 1e-4), None)
        sl = end_slope(e01["eps"], e01[val_field][id_d], e01["lc_cens"][id_d],
                       e003["eps"], e003[val_field][id_d], e003["lc_cens"][id_d]) if (e01 and e003) else None
        if sf is not None:
            full_s[d] = sf
        if sl is None:
            cens_last += 1
        else:
            last_s[d] = sl
    return full_s, last_s, cens_last, len(by_d)


def read_sampled_at(sample_rows, delta):
    out = {}
    # S1: cfr_es asymptotic slope (final half-decade 0.01->0.00316 & full span)
    s1 = {}
    for kind in ("split", "both", "one", "neither"):
        fs, ls, c_l, tot = sample_slopes_by_draw(sample_rows, "cfr_es", kind, "traversals", delta, "lc_trav")
        m_l, lo_l, hi_l, n_l = mean_ci95(list(ls.values()))
        m_f, lo_f, hi_f, n_f = mean_ci95(list(fs.values()))
        s1[kind] = {"last_half": {"mean": m_l, "ci95": [lo_l, hi_l], "n": n_l, "cens_frac": c_l / max(tot, 1)},
                    "full_span": {"mean": m_f, "ci95": [lo_f, hi_f], "n": n_f}}
    if any(s1[k]["last_half"]["cens_frac"] > 0.20 for k in s1):
        s1_v = "Undecided (>20% censored)"
    elif (all(0.75 <= s1[k]["last_half"]["ci95"][0] and s1[k]["last_half"]["ci95"][1] <= 1.25 for k in ("both", "split"))
          and all(1.65 <= s1[k]["last_half"]["ci95"][0] and s1[k]["last_half"]["ci95"][1] <= 2.35 for k in ("one", "neither"))):
        s1_v = "YES"
    elif any(s1[k]["last_half"]["ci95"][1] < 1.45 for k in ("one", "neither")):
        s1_v = "NO"
    else:
        s1_v = "Undecided"
    out["S1"] = {"subfamilies": s1, "verdict": s1_v}

    def paired_diff(m_a, m_b, kinds, clock="traversals", val_field="lc_trav"):
        res = {}
        for kind in kinds:
            _, la, _, ta = sample_slopes_by_draw(sample_rows, m_a, kind, clock, delta, val_field)
            _, lb, _, tb = sample_slopes_by_draw(sample_rows, m_b, kind, clock, delta, val_field)
            common = sorted(set(la) & set(lb))
            diffs = [la[d] - lb[d] for d in common]
            m, lo, hi, n = mean_ci95(diffs)
            res[kind] = {"mean": m, "ci95": [lo, hi], "n": n, "cens_frac": 1.0 - n / max(max(ta, tb), 1)}
        return res

    def judge_gt30(d):
        if any(v["cens_frac"] > 0.20 for v in d.values()):
            return "Undecided (>20% censored)"
        if all(v["ci95"][0] > 0.30 for v in d.values()):
            return "YES"
        if all(-0.20 <= v["ci95"][0] and v["ci95"][1] <= 0.20 for v in d.values()):
            return "NO"
        return "Undecided"

    def judge_equiv(d):
        if any(v["cens_frac"] > 0.20 for v in d.values()):
            return "Undecided (>20% censored)"
        if all(-0.20 <= v["ci95"][0] and v["ci95"][1] <= 0.20 for v in d.values()):
            return "YES"
        if any(v["ci95"][0] > 0.30 for v in d.values()):
            return "NO"
        return "Undecided"

    ns_rows = []
    for r in sample_rows:
        rr = dict(r)
        rr["lc_time_ns"] = [x * r["ns_per_node"] for x in r["lc_nodes"]]
        ns_rows.append(rr)

    s2a = paired_diff("cfr_es", "cfr_esb", ("one", "neither"))
    s2b = paired_diff("cfr_esb", "dcfr_esb", ("one", "neither"))
    s3_nodes = paired_diff("cfr_os", "cfr_es", ("neither",), clock="nodes", val_field="lc_nodes")
    s3_trav = paired_diff("cfr_os", "cfr_es", ("neither",), clock="traversals", val_field="lc_trav")
    s3_time = {}
    _, la, _, ta = sample_slopes_by_draw(ns_rows, "cfr_os", "neither", "nodes", delta, "lc_time_ns")
    _, lb, _, tb = sample_slopes_by_draw(ns_rows, "cfr_es", "neither", "nodes", delta, "lc_time_ns")
    common = sorted(set(la) & set(lb))
    m, lo, hi, n = mean_ci95([la[d] - lb[d] for d in common])
    s3_time["neither"] = {"mean": m, "ci95": [lo, hi], "n": n, "cens_frac": 1.0 - n / max(max(ta, tb), 1)}
    s4 = paired_diff("plus_es", "cfr_es", ("split", "neither"))

    out["S2a"] = {"subfamilies": s2a, "verdict": judge_gt30(s2a)}
    out["S2b"] = {"subfamilies": s2b, "verdict": judge_gt30(s2b)}
    out["S3"] = {"nodes": s3_nodes, "trav": s3_trav, "time_ns": s3_time, "verdict": judge_equiv(s3_nodes)}
    out["S4"] = {"subfamilies": s4, "verdict": judge_equiv(s4)}
    return out


def read_sampled(sample_rows):
    return {
        "primary_delta_0.15": read_sampled_at(sample_rows, 0.15),
        "secondary_delta_0.10": read_sampled_at(sample_rows, 0.10),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()
    exact_rows = load_jsonl(f"{args.data_dir}/exact.jsonl")
    uc_rows = load_jsonl(f"{args.data_dir}/uc.jsonl")
    sample_rows = load_jsonl(f"{args.data_dir}/sample.jsonl")
    summary = {
        "counts": {"exact": len(exact_rows), "uc": len(uc_rows), "sample": len(sample_rows)},
        "E1": read_e1(uc_rows) if uc_rows else {},
        "E2": read_e2(exact_rows) if exact_rows else {},
        "E3": read_e3(exact_rows, uc_rows) if (exact_rows and uc_rows) else {},
        "sampled": read_sampled(sample_rows) if sample_rows else {},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
