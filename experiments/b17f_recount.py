"""Independent recount of Batch 17F results (Part 1 & Part 2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/b17f")


def t_crit_95(df: int) -> float:
    # Two-sided 95% t critical values (exact to 4 decimals for common small df)
    table = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
             6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281}
    return table.get(df, 1.96)


def t_crit_90(df: int) -> float:
    table = {1: 6.3138, 2: 2.9200, 3: 2.3534, 4: 2.1318, 5: 2.0150,
             6: 1.9432, 7: 1.8946, 8: 1.8595, 9: 1.8331, 10: 1.8125}
    return table.get(df, 1.6449)


def recount_p1():
    f = OUT / "p1" / "results.json"
    if not f.exists():
        print("Part 1 results missing")
        return
    data = json.loads(f.read_text("utf8"))
    print(f"=== PART 1 RECOUNT ({len(data)} rows) ===")
    for rule in ("pdcfr+", "UCF"):
        print(f"\nRule: {rule}")
        for fam in ("A_both", "B_one_silent", "C_delayed_reveal", "D_neither_two_stage"):
            by_eps = {}
            for eps in (1e-1, 1e-2, 1e-3, 1e-4):
                rows = [r for r in data if r["rule"] == rule and r["family"] == fam and r["eps"] == eps]
                assert len(rows) == 10, (rule, fam, eps, len(rows))
                by_eps[eps] = {r["seed_idx"]: r for r in rows}
            meds = {e: float(np.median([r["wait"] for r in by_eps[e].values()])) for e in by_eps}
            cens = {e: sum(not r["finished"] for r in by_eps[e].values()) for e in by_eps}
            # Per-draw log-log slopes across 10 draws (only reporting 90% t-CI where uncensored)
            slopes_str = []
            for hi, lo in ((1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 1e-4)):
                ds = [math.log10(by_eps[lo][s]["wait"] / max(by_eps[hi][s]["wait"], 1)) for s in range(1, 11)]
                m = float(np.mean(ds))
                sd = float(np.std(ds, ddof=1))
                hw = t_crit_90(9) * sd / math.sqrt(10)
                c_note = "*" if (cens[hi] or cens[lo]) else ""
                slopes_str.append(f"{m:.2f}±{hw:.2f}{c_note}")
            cells = "  ".join(f"{e:g}:{meds[e]:,.0f}" + (f"({cens[e]}c)" if cens[e] else "") for e in (1e-1, 1e-2, 1e-3, 1e-4))
            print(f"  {fam:20s} {cells}")
            print(f"    mean decade slopes (±90% t-CI, *=has censored):  1e-1->1e-2: {slopes_str[0]}  1e-2->1e-3: {slopes_str[1]}  1e-3->1e-4: {slopes_str[2]}")


def recount_p2():
    f = OUT / "p2" / "results.json"
    if not f.exists():
        print("Part 2 results missing")
        return
    data = json.loads(f.read_text("utf8"))
    rules = ["rev_snap", "rev_ema", "fwd_ema", "rnad_ema", "rnad_adam0"]
    print(f"\n=== PART 2 RECOUNT ({len(data)} rows) ===")
    game_seeds = sorted({r["game_seed"] for r in data})
    assert len(game_seeds) == 10

    def game_log_mean(rule, sig, key="nc_avg", step="20000"):
        out = {}
        for s in game_seeds:
            rows = [r for r in data if r["game_seed"] == s and r["rule"] == rule and r["sigma"] == sig]
            assert len(rows) == 5
            out[s] = float(np.mean([math.log(max(r["trace"][step][key], 1e-12)) for r in rows]))
        return out

    def collapse_rate(rule, sig, key="collapsed_avg", step="20000"):
        rows = [r for r in data if r["rule"] == rule and r["sigma"] == sig]
        return float(np.mean([r["trace"][step][key] for r in rows]))

    for sig in (0.0, 0.2, 0.5, 1.0):
        print(f"\nSigma = {sig} (step 20,000)")
        for rule in rules:
            gm_avg = math.exp(float(np.mean(list(game_log_mean(rule, sig, "nc_avg").values()))))
            gm_last = math.exp(float(np.mean(list(game_log_mean(rule, sig, "nc_last").values()))))
            ca = collapse_rate(rule, sig, "collapsed_avg")
            cl = collapse_rate(rule, sig, "collapsed_last")
            print(f"  {rule:10s}  nc_avg={gm_avg:.5f}  nc_last={gm_last:.5f}  collapse_avg={ca:.2f}  collapse_last={cl:.2f}")

    # Pre-registered pairwise ratios (95% t-CI across 10 games)
    pairs = [
        ("rev_ema", "rev_snap"),
        ("fwd_ema", "rev_ema"),
        ("rnad_ema", "rev_ema"),
        ("rnad_adam0", "rnad_ema"),
    ]
    print("\nPre-registered pairwise ratios (new / base on 20k EMA NashConv, 95% t-CI over 10 games):")
    for new, base in pairs:
        verdicts = []
        for sig in (0.5, 1.0):
            ln_new = game_log_mean(new, sig, "nc_avg")
            ln_base = game_log_mean(base, sig, "nc_avg")
            diffs = np.array([ln_new[s] - ln_base[s] for s in game_seeds])
            m = float(diffs.mean())
            sd = float(diffs.std(ddof=1))
            hw = t_crit_95(9) * sd / math.sqrt(10)
            ratio, lo, hi = math.exp(m), math.exp(m - hw), math.exp(m + hw)
            dc = collapse_rate(new, sig, "collapsed_avg") - collapse_rate(base, sig, "collapsed_avg")
            verdicts.append((ratio, lo, hi, dc))
            print(f"  {new:10s} / {base:8s} @ sigma={sig}: ratio={ratio:.3f} [{lo:.3f}, {hi:.3f}], d_collapse={dc:+.2f}")
        v05, v10 = verdicts
        if v05[2] < 0.80 and v10[2] < 0.80 and v05[3] <= 0.10 and v10[3] <= 0.10:
            vd = "YES"
        elif v05[0] >= 0.95 or v10[0] >= 0.95 or v05[1] > 0.90 or v10[1] > 0.90:
            vd = "NO"
        else:
            vd = "UNDECIDED"
        print(f"    -> VERDICT: {vd}")


if __name__ == "__main__":
    recount_p1()
    recount_p2()
