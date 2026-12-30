"""Topic T8 pre-registered reader (P1, P2, P3-SANITY, P3-MAIN, P3-GUARD, and ablations).

    python th08_read.py [sanity|pilot|p1|p2|p3-main|p3-guard|all]

Reads JSONL files from F:/claude-hdd-scratch/theory/T08/. Never modifies any pre-registered line.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import t as t_dist

HOME = Path("F:/claude-hdd-scratch/theory/T08")
FLOOR = 1e-15
SOLVE_TOL = 1e-10


def load_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def clopper_pearson(k, n, conf=0.98):
    """Exact two-sided Clopper-Pearson interval for k successes in n trials."""
    alpha = 1.0 - conf
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def t_ci(vals, conf=0.98):
    """Mean and two-sided t-interval."""
    a = np.asarray(vals, float)
    n = len(a)
    mean = float(a.mean())
    if n < 2:
        return mean, mean, mean
    sd = float(a.std(ddof=1))
    se = sd / math.sqrt(n)
    q = float(t_dist.ppf(0.5 + conf / 2.0, df=n - 1))
    return mean, mean - q * se, mean + q * se


def read_sanity():
    rows = load_jsonl(HOME / "p3_sanity.jsonl")
    if not rows:
        print("P3-SANITY: no data")
        return
    print("=== P3-SANITY (4 used slow trees, NEVER pooled; pass = 4/4 solved by 200k and stay <=1e-10 to 1M) ===")
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm in ["H-plain", "H-brake", "H-brake-R", "H-brake-mild", "H-brake-global", "H-kick"]:
        rs = sorted(by_arm.get(arm, []), key=lambda x: x["name"])
        if not rs:
            continue
        n_ok = sum(1 for r in rs if r["solved"] == 1 and r["t_solve"] >= 0 and r["t_solve"] <= 200_000 and r["nan_flag"] == 0)
        verdict = "PASS" if n_ok == 4 else f"FAIL ({n_ok}/4)"
        print(f"  {arm:14s}: {verdict}")
        for r in rs:
            e200 = r.get("e_200k")
            e200_s = f"{e200:.2e}" if e200 is not None else "n/a"
            print(f"    {r['name']:15s} solved={r['solved']} t_solve={r['t_solve']:7d} e_200k={e200_s:>9s} "
                  f"e_1M={r['e_final']:.2e} triggers={r['brake_triggers']:6d} cap={r['hit_cap']} "
                  f"sym={r['max_sym_diff']:.1e} wall={r['wall_s']:.2f}s cpu={r.get('cpu_s', 0):.2f}s")


def read_pilot():
    rows = load_jsonl(HOME / "p3_pilot.jsonl")
    if not rows:
        print("P3-PILOT: no data")
        return
    unsolved = sum(1 for r in rows if r["solved"] == 0)
    n = len(rows)
    rate = unsolved / n
    gate = "PASS (>=25%)" if rate >= 0.25 else "FAIL (<25% — adjust generator before P3-MAIN)"
    print(f"=== P3-PILOT (10 trees, 943,900-943,909, H-plain, 200k passes): unsolved {unsolved}/{n} = {rate:.1%} -> {gate} ===")
    for r in sorted(rows, key=lambda x: x["name"]):
        print(f"  {r['name']:16s} solved={r['solved']} t_solve={r['t_solve']:7d} e_200k={r['e_final']:.2e} "
              f"flips10p={r['flips_last10p']:.3f} max_R={r['max_r']:.3f} wall={r['wall_s']:.3f}s")


def read_p1(proof_closed=False):
    rows = load_jsonl(HOME / "p1.jsonl")
    if not rows:
        print("P1: no data")
        return
    n = len(rows)
    bad_nan = [r for r in rows if r["nan_flag"] or not math.isfinite(r["final_r"])]
    bad_err = [r for r in rows if r["e_final"] >= 1e-8]
    bad_gb = [r for r in rows if r["gap_b_resid"] > 1e-12 * max(r["size"], 1.0) * max(1.0, r["max_r"] ** 2)]
    raw_gb_pos = sum(1 for r in rows if r["gap_b_raw_ex"] > 1e-12 * r["size"])
    max_w = max(r["max_w_ratio"] for r in rows)
    max_wl = max(r["max_w_ratio_large"] for r in rows)
    max_sr = max(r["max_s_ratio"] for r in rows)
    max_phi = max(r["max_phi_drop"] for r in rows)
    min_id2 = min(r["min_id2_margin"] for r in rows)
    all_num_ok = (n == 400 and not bad_nan and not bad_err and not bad_gb)
    if bad_nan or bad_err:
        verdict = "NO (counterexample candidate — verify in extended precision)"
    elif all_num_ok and proof_closed:
        verdict = "YES"
    else:
        verdict = "UNDECIDED (proof gap remains in T8-proofs.md)" if all_num_ok else "UNDECIDED (incomplete or residual violation)"
    print(f"=== P1 (trembled games, n={n}/400): {verdict} ===")
    print(f"  nan/inf_R={len(bad_nan)}, e_final>=1e-8={len(bad_err)}, gap_b_exact_resid_fail={len(bad_gb)}, "
          f"raw_nocut_exceeded={raw_gb_pos}/{n}")
    print(f"  max_w_ratio={max_w:.3e}, max_w_ratio_large={max_wl:.3e}, max_S_ratio={max_sr:.3e}")
    print(f"  max_phi_drop={max_phi:.2e}, min_id2_margin={min_id2:.2e}")
    print(f"  tot_wall={sum(r['wall_s'] for r in rows):.1f}s, tot_cpu={sum(r.get('cpu_s', 0) for r in rows):.1f}s")


def read_p2():
    rows = load_jsonl(HOME / "p2.jsonl")
    if not rows:
        print("P2: no data")
        return
    r1 = [r for r in rows if r["passes"] == 1_000_000]
    r10 = [r for r in rows if r["passes"] == 10_000_000]
    unsolved_1m = [r for r in r1 if r["solved"] == 0]
    unsolved_10m = [r for r in r10 if r["solved"] == 0]
    print(f"=== P2 (no trembles, offpath_amp_tree, 1M n={len(r1)}/500, 10M n={len(r10)}/20) ===")
    print(f"  1M unsolved={len(unsolved_1m)}/{len(r1)}, max_e={max(r['e_final'] for r in r1):.2e}, max_R={max(r['max_r'] for r in r1):.3e}")
    if r10:
        print(f"  10M unsolved={len(unsolved_10m)}/{len(r10)}, max_e={max(r['e_final'] for r in r10):.2e}, max_R={max(r['max_r'] for r in r10):.3e}")
    print(f"  status: {'OPEN (no proof; inspect unsolved 10M candidates)' if unsolved_10m else 'OPEN (no counterexample found up to 10M)'}")


def _pair_by_arm(rows):
    by = {}
    for r in rows:
        by.setdefault(r["name"], {})[r["arm"]] = r
    return by


def _p3_main_stat(by, arm):
    pairs = [(d["H-plain"], d[arm]) for d in by.values() if "H-plain" in d and arm in d]
    uns = [(p, b) for p, b in pairs if p["solved"] == 0]
    n_u = len(uns)
    k = sum(1 for _, b in uns if b["solved"] == 1 and b["nan_flag"] == 0)
    lo, hi = clopper_pearson(k, n_u, 0.98) if n_u > 0 else (0.0, 1.0)
    if n_u < 25:
        verdict = f"UNDECIDED (n_unsolved={n_u} < 25)"
    elif lo >= 0.70:
        verdict = "YES"
    elif hi < 0.50:
        verdict = "NO"
    else:
        verdict = "UNDECIDED"
    t_ratios = [b["t_solve"] / max(p["t_solve"], 1) for p, b in pairs if p["solved"] and b["solved"]]
    w_ratios = [b["wall_s"] / max(p["wall_s"], 1e-9) for p, b in pairs]
    c_ratios = [b.get("cpu_s", b["wall_s"]) / max(p.get("cpu_s", p["wall_s"]), 1e-9) for p, b in pairs]
    return dict(n=len(pairs), n_u=n_u, k=k, p=k / n_u if n_u else float("nan"), lo=lo, hi=hi, verdict=verdict,
                med_t=float(np.median(t_ratios)) if t_ratios else float("nan"),
                med_w=float(np.median(w_ratios)) if w_ratios else float("nan"),
                med_c=float(np.median(c_ratios)) if c_ratios else float("nan"))


def _p3_guard_stat(by, arm):
    pairs = [(d["H-plain"], d[arm]) for d in by.values() if "H-plain" in d and arm in d]
    logs = [math.log(max(b["e_final"], FLOOR) / max(p["e_final"], FLOOR)) for p, b in pairs]
    mean, lo, hi = t_ci(logs, 0.98)
    bad = sum(1 for p, b in pairs if (b["e_final"] > SOLVE_TOL and b["e_final"] > 10.0 * max(p["e_final"], FLOOR)) or b["nan_flag"])
    n = len(pairs)
    b_lo, b_hi = clopper_pearson(bad, n, 0.98) if n else (0.0, 1.0)
    if lo > 0.30 or b_lo > 0.05:
        verdict = "NO"
    elif hi <= 0.10 and bad <= 1 and b_hi <= 0.08:
        verdict = "YES"
    else:
        verdict = "UNDECIDED"
    w_ratios = [b["wall_s"] / max(p["wall_s"], 1e-9) for p, b in pairs]
    c_ratios = [b.get("cpu_s", b["wall_s"]) / max(p.get("cpu_s", p["wall_s"]), 1e-9) for p, b in pairs]
    return dict(n=n, mean=mean, lo=lo, hi=hi, bad=bad, b_lo=b_lo, b_hi=b_hi, verdict=verdict,
                med_w=float(np.median(w_ratios)) if w_ratios else float("nan"),
                med_c=float(np.median(c_ratios)) if c_ratios else float("nan"))


def read_p3():
    rm = load_jsonl(HOME / "p3_main.jsonl")
    rg = load_jsonl(HOME / "p3_guard.jsonl")
    bm, bg = _pair_by_arm(rm), _pair_by_arm(rg)
    if rm:
        print("=== P3-MAIN (tiny-share cure, 200k passes; 98% Clopper-Pearson) ===")
        for arm in ["H-brake", "H-brake-R", "H-brake-mild", "H-brake-global", "H-kick"]:
            s = _p3_main_stat(bm, arm)
            print(f"  {arm:14s}: {s['k']:3d}/{s['n_u']:3d} ({s['p']:.3f}) 98% CP [{s['lo']:.3f}, {s['hi']:.3f}] -> {s['verdict']} "
                  f"| med pass_ratio={s['med_t']:.3f}, wall_ratio={s['med_w']:.3f}, cpu_ratio={s['med_c']:.3f}")
    else:
        print("P3-MAIN: no data")
    if rg:
        print("=== P3-GUARD (control safety, 100k passes; 98% t-CI & CP) ===")
        for arm in ["H-brake", "H-brake-R", "H-brake-mild", "H-brake-global", "H-kick"]:
            s = _p3_guard_stat(bg, arm)
            print(f"  {arm:14s}: mean ln={s['mean']:+.3f} 98% CI [{s['lo']:+.3f}, {s['hi']:+.3f}], "
                  f">10x worse={s['bad']}/{s['n']} [{s['b_lo']:.3f}, {s['b_hi']:.3f}] -> {s['verdict']} "
                  f"| med wall_ratio={s['med_w']:.3f}, cpu_ratio={s['med_c']:.3f}")
    else:
        print("P3-GUARD: no data")

    # Pre-registered ablation comparisons (95% bands)
    if rm and rg:
        print("=== Ablations (secondary, 95% bands) ===")
        uns_names = [nm for nm, d in bm.items() if "H-plain" in d and d["H-plain"]["solved"] == 0 and "H-brake" in d]
        for other in ["H-brake-R", "H-brake-mild", "H-brake-global", "H-kick"]:
            diffs = [(bm[nm]["H-brake"]["solved"] - bm[nm][other]["solved"]) for nm in uns_names if other in bm[nm]]
            if diffs:
                dm, dlo, dhi = t_ci(diffs, 0.95)
                print(f"  P3-MAIN delta_p(H-brake - {other:12s}) = {dm:+.3f} 95% CI [{dlo:+.3f}, {dhi:+.3f}]")
            gdiffs = [math.log(max(bg[nm]["H-brake"]["e_final"], FLOOR) / max(bg[nm][other]["e_final"], FLOOR))
                      for nm in bg if "H-brake" in bg[nm] and other in bg[nm]]
            if gdiffs:
                gm, glo, ghi = t_ci(gdiffs, 0.95)
                print(f"  P3-GUARD delta_ln(H-brake - {other:11s}) = {gm:+.3f} 95% CI [{glo:+.3f}, {ghi:+.3f}]")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("sanity", "all"):
        read_sanity()
    if what in ("pilot", "all"):
        read_pilot()
    if what in ("p1", "all"):
        read_p1()
    if what in ("p2", "all"):
        read_p2()
    if what in ("p3-main", "p3-guard", "all"):
        read_p3()
