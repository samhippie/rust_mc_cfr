"""Unit tests for Topic T17 (th17_games, th17_run, th17_read).

Verifies all pre-registered requirements and critic adjustments BEFORE committing or
running any test seed (977,000–977,899):
  1. Exact >=95% order-statistic binomial median CI coverage & tightness for EVERY
     n in {6..72} (explicitly {12, 18, 24, 36, 48, 72}).
  2. Exact Clopper-Pearson 95% CI verified directly against scipy.stats.binom for
     all k in 0..n (n in {12, 24, 48}) + J1 verdict non-overlap at n=48.
  3. All 11 arms (8 main + 3 continuity controls): exact rules (CFR+ = RULES["plus"],
     HalfPCFR+ = Rule(floor=True, theta=0.5, gamma=2.0), DCFR = RULES["dcfr"],
     LCFR+ = Rule(alpha=1.0, beta=None, gamma=1.0, floor=True) != RULES["linear"]),
     exact scale invariance under 9.0 * A.
  4. Pass-1 r0 tie flags (`zero_m1_reached`, `top_tie_reached`, `zero_m1`, `top_tie`,
     `pos_top_tie_reached`) are IDENTICAL across all 4 rules (cfrplus, half, dcfr, lcfr)
     on synthetic tie/unreached games AND real multi-equilibrium trees (from T15 trial).
  5. Read-only T15 dedup ingestion catches T15 (main + trial), T12, T10, and card-renamed
     twins WITHOUT mutating F:/claude-hdd-scratch/theory/T15/dedup_index.json (verified
     by sha256 + mtime).
  6. Deterministic pre-registered 12-game (3x4 cell) continuity control subset selection
     matches strictly the first 3 accepted games per (family, trait) cell.
  7. All J1 & J2 verdict branches, >=20% nonconv -> UNDECIDED, exact Fisher 2x2 test,
     cross-rule Jaccard overlap, and seed block boundaries (977,000–977,999).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import binom, fisher_exact

import th_games as G
import th17_games as TG
import th17_read as TR
import th17_run as TRUN


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exact_binomial_median_ci_coverage():
    """Assert exact symmetric binomial coverage >= 0.95 and tightness for all n in 6..72."""
    for n in range(6, 73):
        xs = list(range(1, n + 1))
        med, lo, hi, cov, lo_idx, hi_idx = TR.median_ci_exact(xs, alpha=0.05)

        assert lo_idx + hi_idx == n - 1, f"asymmetric at n={n}: {(lo_idx, hi_idx)}"
        assert lo == xs[lo_idx] and hi == xs[hi_idx]
        assert lo <= med <= hi

        k_lo = lo_idx + 1
        k_hi = hi_idx
        indep_cov = float(binom.cdf(k_hi, n, 0.5) - binom.cdf(k_lo - 1, n, 0.5))
        assert abs(cov - indep_cov) < 1e-12, f"n={n}: cov={cov} vs scipy={indep_cov}"
        assert indep_cov >= 0.95, f"BUG at n={n}: coverage {indep_cov:.6f} < 0.95"

        if lo_idx + 1 <= (n - 1) // 2:
            tighter = float(binom.cdf(hi_idx - 1, n, 0.5) - binom.cdf(lo_idx + 1, n, 0.5))
            assert tighter < 0.95, f"n={n}: interval not tight ({tighter:.6f})"

    expected_ref = {
        12: (2, 9),
        18: (4, 13),
        24: (6, 17),
        36: (11, 24),
        48: (16, 31),
        72: (27, 44),
    }
    for n, (exp_lo, exp_hi) in expected_ref.items():
        _, _, _, cov, lo_idx, hi_idx = TR.median_ci_exact(list(range(n)), alpha=0.05)
        assert (lo_idx, hi_idx) == (exp_lo, exp_hi), f"n={n}: got {(lo_idx, hi_idx)}, exp {(exp_lo, exp_hi)}"
        assert cov >= 0.95

    print("PASS: test_exact_binomial_median_ci_coverage (all n in 6..72 >= 95% & tight)")


def test_clopper_pearson_ci_and_j1_nonoverlap():
    """Verify exact Clopper-Pearson 95% CI against scipy.stats.binom and J1 non-overlap at n=48."""
    alpha = 0.05
    for n in (12, 24, 48):
        for k in range(n + 1):
            p_hat, lo, hi = TR.clopper_pearson_ci(k, n, alpha=alpha)
            assert abs(p_hat - k / n) < 1e-15
            assert 0.0 <= lo <= p_hat <= hi <= 1.0
            if k == 0:
                assert lo == 0.0
            else:
                tail_lo = float(binom.sf(k - 1, n, lo))
                assert abs(tail_lo - alpha / 2.0) < 1e-10, f"n={n}, k={k}: tail_lo={tail_lo}"
            if k == n:
                assert hi == 1.0
            else:
                tail_hi = float(binom.cdf(k, n, hi))
                assert abs(tail_hi - alpha / 2.0) < 1e-10, f"n={n}, k={k}: tail_hi={tail_hi}"

    verdicts_48 = []
    for k in range(49):
        _, lo, hi = TR.clopper_pearson_ci(k, 48, alpha=0.05)
        assert not (lo >= 0.05 and hi < 0.10), f"OVERLAP at n=48, k={k}: [{lo}, {hi}]"
        verdicts_48.append(TR.verdict_j1(lo, hi, 0.0))
    assert verdicts_48[0] == "RARE_ABSENT"
    assert verdicts_48[1] == "UNDECIDED"
    assert verdicts_48[6] == "UNDECIDED"
    assert verdicts_48[7] == "PREVALENT"
    print("PASS: test_clopper_pearson_ci_and_j1_nonoverlap")


def test_all_11_arms_rules_and_scale_invariance():
    """Verify all 8 main + 3 continuity arms match exact rules and are scale invariant."""
    assert len(TRUN.MAIN_ARMS) == 8
    assert len(TRUN.CONT_ARMS) == 3
    assert len(TRUN.ARMS) == 11

    assert TRUN.ARM_BY_NAME["cfrplus_r0"].rule == G.RULES["plus"]
    assert TRUN.ARM_BY_NAME["half_r0"].rule == G.Rule(floor=True, theta=0.5, gamma=2.0)
    assert TRUN.ARM_BY_NAME["dcfr_r0"].rule == G.RULES["dcfr"]
    assert TRUN.ARM_BY_NAME["lcfr_r0"].rule == G.Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)
    assert TRUN.ARM_BY_NAME["lcfr_r0"].rule != G.RULES["linear"]

    for rk in ("cfrplus", "half", "dcfr", "lcfr"):
        r0 = TRUN.ARM_BY_NAME[f"{rk}_r0"]
        s8 = TRUN.ARM_BY_NAME[f"{rk}_1e8"]
        assert r0.init_mode == "r0" and r0.eps_mult == 0.0 and not r0.is_continuity
        assert s8.init_mode == "sym" and s8.eps_mult == 1e-8 and not s8.is_continuity
        assert r0.rule == s8.rule

    for rk in ("cfrplus", "dcfr", "lcfr"):
        s6 = TRUN.ARM_BY_NAME[f"{rk}_1e6"]
        assert s6.init_mode == "sym" and s6.eps_mult == 1e-6 and s6.is_continuity
        assert s6.rule == TRUN.ARM_BY_NAME[f"{rk}_r0"].rule

    A = np.array([[2.0, -1.0, 0.5], [-1.0, 1.5, -0.5], [0.0, -0.5, 1.0]])
    g1 = G.Game.matrix(A, name="scale1")
    g9 = G.Game.matrix(9.0 * A, name="scale9")
    for arm in TRUN.ARMS:
        r1 = TRUN.run_one_arm(g1, arm, passes=40)
        r9 = TRUN.run_one_arm(g9, arm, passes=40)
        for p in (0, 1):
            assert np.allclose(r1["x_end_avg"][p], r9["x_end_avg"][p], atol=1e-12), f"scale fail {arm.name}"
            assert np.allclose(r1["x_end_last"][p], r9["x_end_last"][p], atol=1e-12), f"scale fail {arm.name}"

    print("PASS: test_all_11_arms_rules_and_scale_invariance")


def test_pass1_r0_tie_flags_identical_across_all_4_rules():
    """Verify pass-1 r0 zero_m1_reached & tie flags are IDENTICAL across all 4 rules."""
    r0_arms = [TRUN.ARM_BY_NAME[f"{rk}_r0"] for rk in TRUN.RULE_KEYS]

    # 1. Synthetic games covering zero_m1, nonzero top_tie, unreached P1 zero_m1, and unique top
    synth_games = [
        ("tie_zero", G.Game.matrix([[1.0, -1.0], [-1.0, 1.0]], name="tie_zero"), (1, 1, 0)),
        ("tie_top", G.Game.matrix([[3.0, 0.0], [3.0, 0.0], [-3.0, 0.0]], name="tie_top"), (0, 1, 1)),
        (
            "unreached_p1",
            G.Game.from_tree(
                G.Decision(
                    0,
                    "root",
                    {
                        "a": G.Decision(1, "after_a", {"x": G.End(3.0), "y": G.End(1.0)}),
                        "b": G.Decision(1, "after_b", {"x": G.End(-2.0), "y": G.End(-4.0)}),
                    },
                ),
                name="unreached_p1",
            ),
            (0, 0, 0),
        ),
        ("tie_uniq", G.Game.matrix([[4.0, 1.0], [0.0, -1.0]], name="tie_uniq"), (0, 0, 0)),
    ]

    for gname, g, (exp_zr, exp_tr, exp_ptr) in synth_games:
        tuples = []
        for arm in r0_arms:
            tf = TRUN.run_one_arm(g, arm, passes=2)["tie_flags"]
            assert (tf["zero_m1_reached"], tf["top_tie_reached"], tf["pos_top_tie_reached"]) == (
                exp_zr,
                exp_tr,
                exp_ptr,
            ), f"{gname}/{arm.name}: got {(tf['zero_m1_reached'], tf['top_tie_reached'], tf['pos_top_tie_reached'])}"
            tuples.append(TRUN._tie_key_tuple(tf))
        assert len(set(tuples)) == 1, f"{gname}: mismatch across rules {tuples}"

    # 2. Real multi-equilibrium trees from T15 trial_manifest.json (read-only, no fresh seeds touched!)
    m15_trial = json.loads((TG.T15_HOME / "trial_manifest.json").read_text(encoding="utf-8"))
    checked = 0
    for rec in m15_trial["manifest"]:
        g = TG.rebuild_game_from_rec(rec)
        tuples = [TRUN._tie_key_tuple(TRUN.run_one_arm(g, arm, passes=2)["tie_flags"]) for arm in r0_arms]
        assert len(set(tuples)) == 1, f"real game {rec['id']}: mismatch across rules {tuples}"
        checked += 1
    assert checked == len(m15_trial["manifest"]) and checked >= 4

    print(f"PASS: test_pass1_r0_tie_flags_identical_across_all_4_rules (4 synthetic + {checked} real trees)")


def test_t15_readonly_dedup_ingestion():
    """Verify T15 read-only dedup catches T15/T12/T10/twins WITHOUT mutating T15/dedup_index.json."""
    t15_idx_path = TG.T15_HOME / "dedup_index.json"
    assert t15_idx_path.exists(), f"missing {t15_idx_path}"
    hash_before = _sha256(t15_idx_path)
    mtime_before = t15_idx_path.stat().st_mtime_ns

    TG.HOME.mkdir(parents=True, exist_ok=True)
    tmp_cache = TG.HOME / "_test_dedup_index.json"
    try:
        idx = TG.build_dedup_index(cache_path=tmp_cache, force=True)

        # Verify T15/dedup_index.json was strictly READ-ONLY
        assert _sha256(t15_idx_path) == hash_before, "T15/dedup_index.json content was mutated!"
        assert t15_idx_path.stat().st_mtime_ns == mtime_before, "T15/dedup_index.json mtime changed!"

        # Verify inherited + T15 manifest counts
        assert idx.meta.get("t10_main_added", 0) == 72, f"missing T10 main: {idx.meta}"
        assert idx.meta.get("t12_main_added", 0) == 48, f"missing T12 main: {idx.meta}"
        assert idx.meta.get("t15_main_added", 0) == 48, f"missing T15 main: {idx.meta}"
        assert idx.meta.get("t15_trial_added", 0) >= 1, f"missing T15 trial: {idx.meta}"

        # Catch actual T15 main games (both two_stage and natural)
        m15_main = json.loads((TG.T15_HOME / "main_manifest.json").read_text(encoding="utf-8"))
        for rec in (m15_main["manifest"][0], m15_main["manifest"][-1]):
            g_t15 = TG.rebuild_game_from_rec(rec)
            is_dup, _ = idx.has_game(g_t15)
            assert is_dup, f"T17 dedup FAILED to catch T15 main game {rec['id']}!"

        # Catch actual T15 trial game
        m15_trial = json.loads((TG.T15_HOME / "trial_manifest.json").read_text(encoding="utf-8"))
        g_t15_tr = TG.rebuild_game_from_rec(m15_trial["manifest"][0])
        is_dup_tr, _ = idx.has_game(g_t15_tr)
        assert is_dup_tr, f"T17 dedup FAILED to catch T15 trial game {m15_trial['manifest'][0]['id']}!"

        # Catch actual T12 main game
        m12 = json.loads((TG.T12_HOME / "main_manifest.json").read_text(encoding="utf-8"))
        g_t12 = TG.rebuild_game_from_rec(m12["manifest"][0])
        is_dup12, _ = idx.has_game(g_t12)
        assert is_dup12, f"T17 dedup FAILED to catch T12 game {m12['manifest'][0]['id']}!"

        # Card-rename / scaling twin invariance
        g1 = G.Game.lab("signal:seed=9723")
        g2 = G.Game.lab("signal:seed=9723+scale:3")
        g3 = G.Game.lab("signal:seed=9723+noise:0.0001:920007")
        assert TG.game_signature(g1) == TG.game_signature(g2)
        assert TG.game_signature(g1) != TG.game_signature(g3)
    finally:
        if tmp_cache.exists():
            tmp_cache.unlink()

    print("PASS: test_t15_readonly_dedup_ingestion (T15 untouched, catches T15/T12/T10/twins)")


def test_continuity_subset_selection_deterministic():
    """Verify 12-game (3x4 cell) continuity subset selects strictly the first 3 accepted games per cell."""
    manifest = []
    # Interleave cells to test ordering independence from grouping
    for i in range(12):
        for fam, trait in TG.CELLS:
            manifest.append({
                "id": f"{fam[:2]}-{trait}-{i:02d}",
                "family": fam,
                "trait": trait,
            })

    sub1 = TG.select_continuity_subset(manifest, k_per_cell=3)
    sub2 = TG.select_continuity_subset(manifest, k_per_cell=3)
    assert sub1 == sub2, "continuity subset selection not deterministic!"
    assert len(sub1) == 12, f"expected 12 games, got {len(sub1)}"

    by_id = {r["id"]: r for r in manifest}
    for fam, trait in TG.CELLS:
        cell_all = [r["id"] for r in manifest if r["family"] == fam and r["trait"] == trait]
        cell_picked = [gid for gid in sub1 if by_id[gid]["family"] == fam and by_id[gid]["trait"] == trait]
        assert cell_picked == cell_all[:3], f"cell {(fam, trait)}: got {cell_picked}, expected {cell_all[:3]}"

    # Also check k_per_cell=1 (4 games) and k_per_cell=0 (0 games)
    assert len(TG.select_continuity_subset(manifest, k_per_cell=1)) == 4
    assert TG.select_continuity_subset(manifest, k_per_cell=0) == []

    print("PASS: test_continuity_subset_selection_deterministic (exact first 3 per 4 cells = 12)")


def test_verdicts_fisher_jaccard_and_seed_blocks():
    """Verify all J1 & J2 verdict branches, Fisher exact test, Jaccard overlap, and seed blocks."""
    # J1: PREVALENT (cp_lo >= 0.05), RARE_ABSENT (cp_hi < 0.10), UNDECIDED, nonconv >= 0.20
    assert TR.verdict_j1(0.050, 0.250, 0.0) == "PREVALENT"
    assert TR.verdict_j1(0.060, 0.280, 0.19) == "PREVALENT"
    assert TR.verdict_j1(0.060, 0.280, 0.20) == "UNDECIDED"
    assert TR.verdict_j1(0.000, 0.074, 0.0) == "RARE_ABSENT"
    assert TR.verdict_j1(0.000, 0.099, 0.19) == "RARE_ABSENT"
    assert TR.verdict_j1(0.000, 0.099, 0.20) == "UNDECIDED"
    assert TR.verdict_j1(0.000, 0.100, 0.0) == "UNDECIDED"  # boundary 0.10 is not < 0.10
    assert TR.verdict_j1(0.047, 0.252, 0.0) == "UNDECIDED"  # k=6/48

    # J2: INTRINSIC_DIVERGENCE (ci_lo > 0.03), COLLAPSES (ci_hi <= 0.01), UNDECIDED
    assert TR.verdict_j2(0.031, 0.090, 0.0, cov=0.97) == "INTRINSIC_DIVERGENCE"
    assert TR.verdict_j2(0.030, 0.090, 0.0, cov=0.97) == "UNDECIDED"  # boundary 0.03 is not > 0.03
    assert TR.verdict_j2(0.031, 0.090, 0.20, cov=0.97) == "UNDECIDED"
    assert TR.verdict_j2(0.031, 0.090, 0.0, cov=0.94) == "UNDECIDED"
    assert TR.verdict_j2(0.000, 0.010, 0.0, cov=0.97) == "COLLAPSES"  # boundary 0.01 IS <= 0.01
    assert TR.verdict_j2(0.001, 0.008, 0.19, cov=0.95) == "COLLAPSES"
    assert TR.verdict_j2(0.001, 0.011, 0.0, cov=0.97) == "UNDECIDED"
    assert TR.verdict_j2(0.001, 0.008, 0.20, cov=0.97) == "UNDECIDED"
    assert TR.verdict_j2(0.015, 0.050, 0.0, cov=0.97) == "UNDECIDED"

    # Exact 2x2 Fisher test verified directly against scipy.stats.fisher_exact
    fake_rows = (
        [{"j": 1, "t": 1}] * 8
        + [{"j": 1, "t": 0}] * 0
        + [{"j": 0, "t": 1}] * 20
        + [{"j": 0, "t": 0}] * 20
    )
    ct = TR.contingency_2x2(fake_rows, "j", "t")
    _, exp_p2 = fisher_exact([[8, 0], [20, 20]], alternative="two-sided")
    _, exp_pg = fisher_exact([[8, 0], [20, 20]], alternative="greater")
    assert (ct["jump1_tie1"], ct["jump1_tie0"], ct["jump0_tie1"], ct["jump0_tie0"]) == (8, 0, 20, 20)
    assert abs(ct["fisher_p_two_sided"] - exp_p2) < 1e-12
    assert abs(ct["fisher_p_greater"] - exp_pg) < 1e-12
    assert abs(ct["rate_given_tie"] - 8 / 28) < 1e-5
    assert ct["rate_given_notie"] == 0.0

    # Jaccard overlap tests
    j_same = TR.jaccard_overlap({"a", "b", "c"}, {"a", "b", "c"}, 48)
    assert j_same["jaccard"] == 1.0 and j_same["exact_agree"] == 48
    j_part = TR.jaccard_overlap({"a", "b", "c"}, {"b", "c", "d"}, 48)
    assert abs(j_part["jaccard"] - 0.5) < 1e-6 and j_part["exact_agree"] == 46
    assert j_part["both"] == ["b", "c"] and j_part["only_a"] == ["a"] and j_part["only_b"] == ["d"]
    j_disj = TR.jaccard_overlap({"a"}, {"b"}, 48)
    assert j_disj["jaccard"] == 0.0 and j_disj["exact_agree"] == 46
    j_empty = TR.jaccard_overlap(set(), set(), 48)
    assert math.isnan(j_empty["jaccard"]) and j_empty["exact_agree"] == 48

    # Seed blocks strictly match topics/theory/used-games.md
    assert (TG.TEST_START, TG.TEST_END) == (977_000, 977_899)
    assert (TG.TRIAL_START, TG.TRIAL_END) == (977_900, 977_999)
    assert TG.TEST_END < TG.TRIAL_START
    assert TG.TEST_START > 976_999
    assert TG.TRIAL_END < 978_000
    print("PASS: test_verdicts_fisher_jaccard_and_seed_blocks")


def main():
    test_exact_binomial_median_ci_coverage()
    test_clopper_pearson_ci_and_j1_nonoverlap()
    test_all_11_arms_rules_and_scale_invariance()
    test_pass1_r0_tie_flags_identical_across_all_4_rules()
    test_t15_readonly_dedup_ingestion()
    test_continuity_subset_selection_deterministic()
    test_verdicts_fisher_jaccard_and_seed_blocks()
    print("ALL T17 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
