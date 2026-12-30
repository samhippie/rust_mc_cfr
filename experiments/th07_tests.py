"""Theory Batch 2 (T7): Phase A unit tests + 1-game/family timing dry run.

Strictly uses trial seeds 941,800-941,899 ONLY. Does NOT touch test seeds 940,000-941,799.
Run through th_slot.py:
  C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th_slot.py \
      --who T07 --most 900 -- C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe \
      code/rust_mc_cfr-lab/experiments/th07_tests.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

# Add T2-recount to import exact reference wiki() without modifying it
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "topics" / "theory" / "batch-01" / "T2-recount"))
import rivals as RT2_rivals  # type: ignore

import th02_games as W
import th03_law as T3
import th05_free as T5
import th07_games as G7
import th07_read as R7
import th07_run as RUN7
import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/T07")
TRIAL = G7.TRIAL_SEED_BASE  # 941,800


def test_1_roundtrip_and_lift() -> dict:
    print("\n=== TEST 1: Round-trip save/load, W.ways() lift exactness, hashing, heuristics ===")
    results = {}
    for idx, (fam, tier) in enumerate([
        ("oshi_zumo", "part_b"),
        ("sheriff", "small"),
        ("battleship", "small"),
        ("poker", "small"),
        ("poker", "part_b"),
    ]):
        label = f"{fam}_{tier}"
        g, h_plans, meta = G7.sample_one(fam, TRIAL + idx, tier, f"trial_t1_{label}", max_nodes=4000)
        # Verify heuristic plans are valid plans
        g.check(h_plans)
        s = G.solve(g, inner=True)
        # Verify lift exactness across ALL rewritten trees in W.ways()
        ws = RUN7.verified_ways(g, s.sigma, lot=TRIAL + 50 + idx)
        max_nc_rel = 0.0
        for wname, (new, sig_new) in ws.items():
            nc = new.nash_conv(new.plans(sig_new))
            rel = nc / max(new.range, 1e-12)
            max_nc_rel = max(max_nc_rel, rel)
            assert rel < 1e-12, f"{label}/{wname}: rel={rel}"
        shifts = [k for k in ws.keys() if any(k.startswith(p) for p in ("presents", "luck", "bets"))]
        results[label] = {
            "nodes": len(g.nodes),
            "n_ways": len(ws),
            "shifts": shifts,
            "max_lift_nc_rel": float(max_nc_rel),
            "rotations": int(G._shares(g, s.used)[0] - s.free[0]),
            "free": [int(x) for x in s.free],
            "val": float(s.value),
        }
        print(f"  PASS {label:18s}: nodes={len(g.nodes):4d}, ways={len(ws):2d}, shifts={len(shifts):2d} ({sorted(set(x.split()[0] for x in shifts))}), max_lift_nc/rng={max_nc_rel:.2e}, rot={results[label]['rotations']}, val={s.value:.4f}")

    # Test structure signature invariance under renaming
    g1, _ = G7.build_sheriff(2, 1, [0, 1, 2], 5.0, 10.0, 2.0, name="name_alpha")
    g2, _ = G7.build_sheriff(2, 1, [0, 1, 2], 5.0, 10.0, 2.0, name="name_beta")
    g3, _ = G7.build_sheriff(2, 1, [0, 1, 2], 5.0, 12.0, 2.0, name="name_gamma")
    assert G7.structure_signature(g1) == G7.structure_signature(g2), "signature differed on identical trees with different names"
    assert G7.structure_signature(g1) != G7.structure_signature(g3), "signature collided on different payoffs"

    # Test feasibility pre-check (matches th_games.py:826 limits: min(n) <= 2500, n0*n1 <= 5e7)
    from types import SimpleNamespace
    too_min = SimpleNamespace(side=[SimpleNamespace(n=2501), SimpleNamespace(n=2501)])
    too_prod = SimpleNamespace(side=[SimpleNamespace(n=2000), SimpleNamespace(n=30_000)])
    assert not G7.feasible_for_analysis(too_min), "failed to reject min(n)=2501"
    assert not G7.feasible_for_analysis(too_prod), "failed to reject n0*n1=6e7"
    ok_g = G.Game.matrix(np.zeros((2, 2)), name="ok")
    assert G7.feasible_for_analysis(ok_g), "feasible_for_analysis rejected 2x2"
    print("  PASS renaming signature & feasibility pre-check")
    return results


def test_2_wiki_noise_sum() -> dict:
    print("\n=== TEST 2: True variance-averaged wiki noise sum vs T2-recount & th02_games.rivals()[0] ===")
    # Use a game where move variances definitely differ (River or Leduc)
    g, _, _ = G7.sample_one("poker", TRIAL + 10, "part_b", "trial_t2_p3s", max_nodes=1200)
    s = G.solve(g, inner=True)
    var_sum, root_sum = R7.wiki_noise_sum(g, s.sigma)
    ref_out, _ = RT2_rivals.wiki(g, s.sigma)
    ref_var, ref_root = float(ref_out[0]), float(ref_out[1])
    old_rival = float(W.rivals(g, s.sigma)[0])
    assert abs(var_sum - ref_var) <= 1e-12 * max(ref_var, 1.0), f"var_sum mismatch: {var_sum} vs {ref_var}"
    assert abs(root_sum - ref_root) <= 1e-12 * max(ref_root, 1.0), f"root_sum mismatch: {root_sum} vs {ref_root}"
    assert abs(root_sum - old_rival) <= 1e-10 * max(old_rival, 1.0), f"root_sum vs old_rival mismatch: {root_sum} vs {old_rival}"
    assert var_sum >= root_sum - 1e-12, f"Jensen violated: var={var_sum} < root={root_sum}"

    # Check on Leduc too where variance gap is well-known (~1.32x vs 1.26x ratio in Batch 1)
    leduc = G.Game.lab("leduc:cap=1")
    sl = G.solve(leduc, inner=True)
    lv, lr = R7.wiki_noise_sum(leduc, sl.sigma)
    lref, _ = RT2_rivals.wiki(leduc, sl.sigma)
    lold = float(W.rivals(leduc, sl.sigma)[0])
    assert abs(lv - float(lref[0])) <= 1e-12 * max(float(lref[0]), 1.0)
    assert abs(lr - lold) <= 1e-9 * max(lold, 1.0)
    assert lv > lr, f"Expected strict Jensen gap on leduc:cap=1, got {lv} vs {lr}"

    # Also smoke-test T2 3-clause formula
    t2_res = R7.t2_three_clause(g, s.sigma, T=500.0, draws=16, rng=np.random.default_rng(TRIAL + 11))
    assert all(np.isfinite(t2_res[k]) for k in ("pull", "free", "price", "told"))
    print(f"  PASS poker3s: var_avg={var_sum:.6f}, roots_avg={root_sum:.6f}, ratio={var_sum/max(root_sum,1e-12):.4f}, match_T2recount_err={abs(var_sum-ref_var):.2e}")
    print(f"  PASS leduc:cap=1: var_avg={lv:.6f}, roots_avg={lr:.6f}, old_rival={lold:.6f}, ratio={lv/lr:.4f}")
    print(f"  PASS T2 3-clause smoke: {t2_res}")
    return {"p3s_var": var_sum, "p3s_root": root_sum, "leduc_var": lv, "leduc_root": lr, "leduc_ratio": lv / lr, "t2": t2_res}


def test_3_sampler() -> dict:
    print("\n=== TEST 3: th07_sampler.exe (>64 branches, zero-reach uniform fallback, ES & OS convergence) ===")
    # 3a: >64-branch matrix game (100 actions for both players)
    rng = np.random.default_rng(TRIAL + 20)
    M = np.zeros((100, 100))
    # Top-left 2x2 is matching pennies; remaining 98 actions are strictly dominated (-1 for p0, +1 for p1)
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = 1.0, -1.0, -1.0, 1.0
    M[2:, :] = -1.0
    M[:, 2:] += 1.0  # dominated for p1 (minimizer)
    # Wait: make (2+, :) bad for p0 and (:, 2+) bad for p1 cleanly
    M = np.zeros((100, 100))
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = 1.0, -1.0, -1.0, 1.0
    M[2:, :2] = -2.0
    M[:2, 2:] = 2.0
    M[2:, 2:] = rng.uniform(-0.5, 0.5, size=(98, 98))
    wide = G.Game.matrix(M, name="wide100")
    wide = G7.roundtrip(wide, name="trial_wide100")

    res = {}
    for mode in ("es", "os:0.6"):
        plans, wall, cens = RUN7.run_sampler(mode, wide, 2000, [TRIAL + 21], tag=f"wide_{mode.replace(':','')}", timeout=60)
        assert not cens and len(plans) == 1
        wide.check(plans[0])
        nc = wide.nash_conv(plans[0]) / wide.range
        res[f"wide100_{mode}"] = {"nc_rel": float(nc), "wall_s": float(wall)}
        print(f"  PASS wide100 ({mode:6s}): nc/range={nc:.4f}, wall={wall:.2f}s (no panic on 100 branches!)")

    # 3b: Zero-reach infoset fallback check
    # Manual zero vector -> uniform strategy
    zvec = np.zeros(wide.side[0].n + wide.side[1].n, dtype=float)
    zplans = RUN7.normalize_sampler_sums(wide, zvec)
    wide.check(zplans)
    assert np.allclose(zplans[0][1:], 1.0 / 100.0) and np.allclose(zplans[1][1:], 1.0 / 100.0)
    # Also on a deeper game with 1 traversal (guaranteed unvisited infosets)
    bs, _, _ = G7.sample_one("battleship", TRIAL + 22, "small", "trial_t3_bs", max_nodes=1000)
    p1_tr, _, cens = RUN7.run_sampler("os:0.6", bs, 1, [TRIAL + 23], tag="bs_1tr", timeout=30)
    assert not cens
    bs.check(p1_tr[0])
    assert all(np.all(np.isfinite(x)) for x in p1_tr[0])
    print("  PASS zero-reach uniform fallback (manual zero vec & 1-traversal battleship)")

    # 3c: Convergence check on Kuhn poker (ES & OS)
    kuhn = G.Game.lab("kuhn")
    for mode, tr in (("es", 5000), ("os:0.6", 20000)):
        pl, wall, cens = RUN7.run_sampler(mode, kuhn, tr, [TRIAL + 24, TRIAL + 25], tag=f"kuhn_{mode.replace(':','')}", timeout=30)
        assert not cens
        ncs = [kuhn.nash_conv(x) / kuhn.range for x in pl]
        assert max(ncs) < 0.08, f"Kuhn {mode} did not converge enough: {ncs}"
        res[f"kuhn_{mode}"] = {"ncs_rel": [float(x) for x in ncs], "wall_s": float(wall)}
        print(f"  PASS Kuhn ({mode:6s}, T={tr:5d}): nc/range={[round(x, 4) for x in ncs]}, wall={wall:.2f}s")
    return res


def test_4_oshi_zumo_and_balance() -> dict:
    print("\n=== TEST 4: Oshi-Zumo non-degeneracy & 0-rot / >=1-rot rates across all 4 families ===")
    stats = {}
    for fi, fam in enumerate(G7.FAMILIES):
        rots, vals, frees = [], [], []
        n_draws = 12 if fam in ("oshi_zumo", "sheriff") else 6
        for j in range(n_draws):
            try:
                g, _, meta = G7.sample_one(fam, TRIAL + 30 + fi * 12 + j, "small", f"trial_d_{fam}_{j}", max_nodes=4000, max_tries=10)
            except RuntimeError:
                continue
            s = G.solve(g, inner=True)
            rots.append(int(G._shares(g, s.used)[0] - s.free[0]))
            vals.append(float(s.value))
            frees.append([int(s.free[0]), int(s.free[1])])
        n_pos = sum(1 for r in rots if r > 0)
        n_zero = sum(1 for r in rots if r == 0)
        n_nondeg = sum(1 for r, v in zip(rots, vals) if r > 0 or abs(v) > 1e-9)
        stats[fam] = {"n": len(rots), "n_zero_rot": n_zero, "n_pos_rot": n_pos, "n_nondeg": n_nondeg, "rots": rots, "vals": [round(v, 3) for v in vals]}
        print(f"  {fam:12s}: n={len(rots):2d}, 0-rot={n_zero:2d}, >=1-rot={n_pos:2d}, nondeg={n_nondeg:2d}, rots={rots}, vals={[round(v, 3) for v in vals]}")
    assert stats["oshi_zumo"]["n_nondeg"] > 0, "oshi_zumo appears degenerate!"
    # Check 0-rot supply across the 4 families (target >= 24 total from max_draws_per_fam=120)
    est_zero_per_120 = sum(120 * stats[f]["n_zero_rot"] / max(stats[f]["n"], 1) for f in G7.FAMILIES)
    est_pos_per_120 = sum(120 * stats[f]["n_pos_rot"] / max(stats[f]["n"], 1) for f in G7.FAMILIES)
    print(f"  Projected draw yield at max_draws_per_fam=120: 0-rot~={est_zero_per_120:.0f}, >=1-rot~={est_pos_per_120:.0f} (need >=24 each)")
    stats["projected_0rot_at_120"] = float(est_zero_per_120)
    stats["projected_pos_at_120"] = float(est_pos_per_120)
    return stats


def test_5_timing_dry_run() -> dict:
    print("\n=== TEST 5: Timing dry run (1 game/family, trial seeds 941,800-941,899 ONLY) ===")
    timing = {"small": {}, "part_b": {}, "large": {}}

    # 5a: Part A small/med + A3 + C (1 game/family)
    for idx, fam in enumerate(G7.FAMILIES):
        g, h_plans, meta = G7.sample_one(fam, TRIAL + 60 + idx, "small", f"dry_s_{fam}", max_nodes=4000)
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        s = G.solve(g, inner=True)
        rot = int(G._shares(g, s.used)[0] - s.free[0])
        _, w_cfrp, _ = RUN7.run_lab_full(tpath, "plus", 10_000, first=10_000, points=1, nc="precise", timeout=60)
        _, w_dcfr, _ = RUN7.run_lab_full(tpath, "dcfr", 10_000, first=10_000, points=1, nc="precise", timeout=60)
        _, w_uc, _ = RUN7.run_lab_full(tpath, RUN7.UC_ALGO, 10_000, stop_abs=1e-10 * g.range, first=100, points=4, nc="precise", timeout=60)
        w_t03 = 0.0
        if rot >= 1:
            _, w_t03, _ = RUN7.run_t03(g, 100_000, [1000], [1000, 75_000, 100_000], tag=f"dry_{fam}", timeout=120)
        # Part C timing (if free != [0,0])
        w_c = 0.0
        if s.free != [0, 0]:
            _, w_es, _ = RUN7.run_sampler("es", g, 2000, [TRIAL + 80, TRIAL + 81, TRIAL + 82, TRIAL + 83], tag=f"dry_es_{fam}", timeout=60)
            _, w_os, _ = RUN7.run_sampler("os:0.6", g, 5000, [TRIAL + 84, TRIAL + 85, TRIAL + 86, TRIAL + 87], tag=f"dry_os_{fam}", timeout=60)
            t0 = time.perf_counter()
            G.run(g, G.RULES["pdcfr+"], 5)
            w_p5 = time.perf_counter() - t0
            jobs = [
                (0, RUN7.PLUS_RULE, 0.0, 0, 0, [500, 1000, 1500, 3000]),
                (0, RUN7.PLUS_RULE, T5.SHARE, 250, 0, [500, 1000]),
                (0, RUN7.HALF_RULE, 0.0, 0, 0, [5000, 10_000]),
            ]
            _, w_t5, _ = RUN7.run_t05([g], jobs, tag=f"dry_t5_{fam}", timeout=60)
            w_c = w_es + w_os + w_p5 + 2.5 * w_t5  # 2.5x covers second solves
        timing["small"][fam] = {
            "nodes": len(g.nodes), "rot": rot, "free": [int(x) for x in s.free],
            "w_cfrp10k": w_cfrp, "w_dcfr10k": w_dcfr, "w_uc": w_uc, "w_t03_100k": w_t03, "w_part_c": w_c,
        }
        print(f"  SMALL {fam:12s} ({len(g.nodes):4d}n, rot={rot:3d}): CFR+={w_cfrp:.2f}s, DCFR={w_dcfr:.2f}s, UC={w_uc:.2f}s, T03={w_t03:.2f}s, C~={w_c:.2f}s")

    # 5b: Part B (1 Oshi-Zumo + 1 3-street poker, <=1,200 nodes)
    for idx, fam in enumerate(("oshi_zumo", "poker")):
        g, _, meta = G7.sample_one(fam, TRIAL + 70 + idx, "part_b", f"dry_b_{fam}", max_nodes=1200)
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        s = G.solve(g, inner=True)
        ws = RUN7.verified_ways(g, s.sigma, lot=TRIAL + 75 + idx)
        # Time B1: 1 way, 8 seeds, 3M nodes (multiply by n_ways for full tree projection)
        df1, w_b1_one, c_b1 = RUN7.run_lab_sampled(tpath, "cfr", "es", "1", 3_000_000, [TRIAL + 88], first=3_000_000, points=1, timeout=60)
        w_b1_tree = w_b1_one * (8 * len(ws) + 8)
        # Time B2: fading + floored at 30M nodes, 1 seed (x4 for 4 paired seeds)
        _, w_fade1, _ = RUN7.run_lab_sampled(tpath, "dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10", 30_000_000, [TRIAL + 89], first=1_000_000, points=1, timeout=120)
        _, w_floor1, _ = RUN7.run_lab_sampled(tpath, "dcfr:2:0.5:1+", "es+even:opp/predict", "1000/hold:10", 30_000_000, [TRIAL + 89], first=1_000_000, points=1, timeout=120)
        w_b2_tree = 4.0 * (w_fade1 + w_floor1)
        timing["part_b"][fam] = {
            "nodes": len(g.nodes), "n_ways": len(ws),
            "w_b1_1seed": w_b1_one, "w_b1_tree_proj": w_b1_tree,
            "w_b2_fade_1seed": w_fade1, "w_b2_floor_1seed": w_floor1, "w_b2_tree_proj": w_b2_tree,
        }
        print(f"  PART_B {fam:11s} ({len(g.nodes):4d}n, {len(ws):2d} ways): B1_1s={w_b1_one:.2f}s (proj {w_b1_tree:.1f}s/tree), B2_fade={w_fade1:.2f}s B2_floor={w_floor1:.2f}s (proj {w_b2_tree:.1f}s/tree)")

    # 5c: Part A large (1 game/family, 100k-250k nodes)
    for idx, fam in enumerate(G7.FAMILIES):
        g, _, meta = G7.sample_one(
            fam, TRIAL + 90 + idx, "large", f"dry_L_{fam}",
            check_feasible=False, min_nodes=100_000, max_nodes=250_000,
        )
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        _, w_d100, c_d100 = RUN7.run_lab_full(tpath, "dcfr", 100, first=100, points=1, nc="precise", timeout=120)
        _, w_c100, c_c100 = RUN7.run_lab_full(tpath, "plus", 100, first=100, points=1, nc="precise", timeout=120)
        # Try DCFR-5000 with 120s timeout; if timed out, time DCFR-200 and extrapolate linearly
        _, w_d5k, c_d5k = RUN7.run_lab_full(tpath, "dcfr", 5000, first=5000, points=1, nc="precise", timeout=120)
        d5k_extrap = False
        if c_d5k:
            d5k_extrap = True
            _, w_d500, c_d500 = RUN7.run_lab_full(tpath, "dcfr", 500, first=500, points=1, nc="precise", timeout=120)
            w_d5k_est = (w_d500 * 10.0) if not c_d500 else (w_d100 * 50.0)
        else:
            w_d5k_est = w_d5k
        _, w_uc, c_uc = RUN7.run_lab_full(tpath, RUN7.UC_ALGO, 5000, stop_abs=1e-10 * g.range, first=100, points=2, nc="precise", timeout=60)
        timing["large"][fam] = {
            "nodes": len(g.nodes), "n0": g.side[0].n, "n1": g.side[1].n,
            "w_dcfr100": w_d100, "w_cfrp100": w_c100,
            "w_dcfr5000": w_d5k_est, "dcfr5000_extrap": d5k_extrap,
            "w_uc": w_uc, "uc_censored_60s": c_uc,
        }
        flag = " (EXTRAP)" if d5k_extrap else ""
        uc_flag = " (TIMEOUT@60s)" if c_uc else ""
        print(f"  LARGE {fam:12s} ({len(g.nodes):6d}n): DCFR-100={w_d100:.2f}s, CFR+-100={w_c100:.2f}s, DCFR-5000={w_d5k_est:.1f}s{flag}, UC={w_uc:.1f}s{uc_flag}")

    # Project total Phase B core-hours
    avg_a1 = np.mean([v["w_cfrp10k"] + v["w_dcfr10k"] + v["w_uc"] for v in timing["small"].values()])
    proj_a1_s = 48 * avg_a1  # 24 0-rot + 24 >=1-rot
    pos_t03 = [v["w_t03_100k"] for v in timing["small"].values() if v["rot"] >= 1]
    proj_a3_s = 24 * (np.mean(pos_t03) if pos_t03 else 0.0)
    proj_c_s = 36 * np.mean([v["w_part_c"] for v in timing["small"].values()])  # rough ~36 free trees
    large_counts = {"oshi_zumo": 3, "sheriff": 2, "battleship": 2, "poker": 3}
    proj_a2_s = sum(
        large_counts[f] * (timing["large"][f]["w_dcfr100"] + timing["large"][f]["w_cfrp100"] + timing["large"][f]["w_dcfr5000"] + timing["large"][f]["w_uc"])
        for f in G7.FAMILIES
    )
    proj_b1_s = 12 * (timing["part_b"]["oshi_zumo"]["w_b1_tree_proj"] + timing["part_b"]["poker"]["w_b1_tree_proj"])
    proj_b2_s = 12 * (timing["part_b"]["oshi_zumo"]["w_b2_tree_proj"] + timing["part_b"]["poker"]["w_b2_tree_proj"])
    total_s = proj_a1_s + proj_a2_s + proj_a3_s + proj_b1_s + proj_b2_s + proj_c_s
    proj = {
        "A1_core_hr": proj_a1_s / 3600.0,
        "A2_core_hr": proj_a2_s / 3600.0,
        "A3_core_hr": proj_a3_s / 3600.0,
        "B1_core_hr": proj_b1_s / 3600.0,
        "B2_core_hr": proj_b2_s / 3600.0,
        "C_core_hr": proj_c_s / 3600.0,
        "TOTAL_core_hr": total_s / 3600.0,
        "exceeds_0_60_cap": bool(total_s / 3600.0 > 0.60),
    }
    timing["projected_phase_b"] = proj
    print("\n=== PROJECTED PHASE B CORE-HOURS (cap: 0.60 core-hr) ===")
    for k, v in proj.items():
        if k == "exceeds_0_60_cap":
            continue
        print(f"  {k:15s}: {v:.4f}")
    if proj["exceeds_0_60_cap"]:
        print(f"  *** WARNING: Projected Phase B ({proj['TOTAL_core_hr']:.3f} core-hr) EXCEEDS 0.60 core-hr cap! ***")
    else:
        print(f"  OK: Projected Phase B ({proj['TOTAL_core_hr']:.3f} core-hr) <= 0.60 core-hr cap.")
    return timing


def main() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    report = {
        "test_1": test_1_roundtrip_and_lift(),
        "test_2": test_2_wiki_noise_sum(),
        "test_3": test_3_sampler(),
        "test_4": test_4_oshi_zumo_and_balance(),
        "test_5": test_5_timing_dry_run(),
    }
    out_file = HOME / "phase_a_report.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Phase A report to {out_file}")


if __name__ == "__main__":
    main()
