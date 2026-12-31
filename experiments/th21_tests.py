"""Unit tests for Topic T21 (th21_games, th21_run, th21_read).

Verifies all pre-registered requirements BEFORE committing or running any trial/test seed (987,000–987,999):
  1. All 8 arms (exact 2x2 alpha in {1.5, None} x neg_mode in {beta=0, hard_floor}, gamma=1.0 fixed,
     each at both S_0 = 1e-8*range and exact R_0 = 0):
     - A1_B0 == Rule(alpha=1.5,  beta=0.0,  gamma=1.0, floor=False)
     - A1_FL == Rule(alpha=1.5,  beta=None, gamma=1.0, floor=True)
     - A0_B0 == Rule(alpha=None, beta=0.0,  gamma=1.0, floor=False)
     - A0_FL == G.RULES["plus"] == Rule(alpha=None, beta=None, gamma=1.0, floor=True)
     - Exact discount factor, hard-floor enforcement, gamma=1 linear averaging weight,
       and exact 9.0*A payoff scale invariance across all 8 arms.
  2. Pass-1 r0 tie-flag identity across all 4 r0 rules on 4 synthetic games AND real trees
     from T19 trial_manifest.json (strictly read-only, no fresh seeds touched).
  3. Read-only T19 dedup ingestion catches T19 (main + trial), T17, T15, T12, T10, and
     card-renamed twins WITHOUT mutating ANY file under F:/claude-hdd-scratch/theory/T19/
     (verified by sha256 + mtime_ns).
  4. Exact >=95% order-statistic binomial median CI coverage & tightness for every n in 6..72,
     explicitly confirming n = 48 -> 0-based [16, 31], 1-based [17, 32], coverage = 97.07%.
  5. Exact Clopper-Pearson 95% CI verified against scipy.stats.binom for n in {12, 24, 48}.
  6. All P1, P2, P3, and P4 verdict branches (including exact boundaries, >=20% non-conv,
     cov < 0.95, Fisher two-sided direction, and r0_zero_m1_unreached_only decomposition).
  7. Seed block boundaries strictly match topics/theory/used-games.md (987,000–987,999).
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
import th21_games as TG
import th21_read as TR
import th21_run as TRUN


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_8_arms_factorial_rules_and_scale_invariance():
    """Verify exact 2x2 factorial rules (gamma=1.0 fixed), mechanics, and 9*A scale invariance."""
    assert len(TRUN.ARMS) == 8
    assert set(TRUN.ARM_BY_NAME.keys()) == {
        "A1_B0_r0",
        "A1_B0_1e8",
        "A1_FL_r0",
        "A1_FL_1e8",
        "A0_B0_r0",
        "A0_B0_1e8",
        "A0_FL_r0",
        "A0_FL_1e8",
    }

    r_a1_b0 = TRUN.ARM_BY_NAME["A1_B0_r0"].rule
    r_a1_fl = TRUN.ARM_BY_NAME["A1_FL_r0"].rule
    r_a0_b0 = TRUN.ARM_BY_NAME["A0_B0_r0"].rule
    r_a0_fl = TRUN.ARM_BY_NAME["A0_FL_r0"].rule

    assert r_a1_b0 == G.Rule(alpha=1.5, beta=0.0, gamma=1.0, floor=False)
    assert r_a1_fl == G.Rule(alpha=1.5, beta=None, gamma=1.0, floor=True)
    assert r_a0_b0 == G.Rule(alpha=None, beta=0.0, gamma=1.0, floor=False)
    assert r_a0_fl == G.RULES["plus"]
    assert r_a0_fl == G.Rule(alpha=None, beta=None, gamma=1.0, floor=True)

    # Pairings of r0 and 1e8 arms
    for rk in TRUN.RULE_KEYS:
        a0 = TRUN.ARM_BY_NAME[f"{rk}_r0"]
        a8 = TRUN.ARM_BY_NAME[f"{rk}_1e8"]
        assert a0.init_mode == "r0" and a0.eps_mult == 0.0
        assert a8.init_mode == "sym" and a8.eps_mult == 1e-8
        assert a0.rule == a8.rule

    # Exact discounting mechanics at t = 4 (4^1.5 = 8 -> d+ = 8/9; beta=0 -> d- = 0.5)
    R_vec = np.array([0.0, 4.0, -4.0, 0.0, 2.0, -6.0])
    assert np.allclose(r_a1_b0.discounted(R_vec, 4), [0.0, 4.0 * 8 / 9, -2.0, 0.0, 2.0 * 8 / 9, -3.0], atol=1e-15)
    assert np.allclose(r_a1_fl.discounted(R_vec, 4), [0.0, 4.0 * 8 / 9, -4.0, 0.0, 2.0 * 8 / 9, -6.0], atol=1e-15)
    assert np.allclose(r_a0_b0.discounted(R_vec, 4), [0.0, 4.0, -2.0, 0.0, 2.0, -3.0], atol=1e-15)
    assert np.allclose(r_a0_fl.discounted(R_vec, 4), R_vec, atol=1e-15)

    # Hard floor enforced on A1_FL and A0_FL; negative regrets retained on A1_B0 and A0_B0
    g_mat = G.Game.matrix([[2.0, -1.0], [-1.0, 1.5], [-5.0, -5.0]], name="floor_check")
    for r_fl in (r_a1_fl, r_a0_fl):
        st = G.run(g_mat, r_fl, 10)
        assert all(float(np.min(st.R[p])) >= 0.0 for p in (0, 1)), f"hard floor violated: {r_fl}"
    for r_b0 in (r_a1_b0, r_a0_b0):
        st = G.run(g_mat, r_b0, 10)
        assert any(float(np.min(st.R[p])) < 0.0 for p in (0, 1)), f"beta=0 should keep negative regrets: {r_b0}"

    # Linear averaging weight gamma = 1.0 fixed across ALL 4 factorial rules
    for r in (r_a1_b0, r_a1_fl, r_a0_b0, r_a0_fl):
        for t in (1, 5, 17):
            assert r.weight(t) == float(t), f"gamma != 1 for {r}"

    # Exact scale invariance under 9.0 * A across all 8 arms
    A = np.array([[2.0, -1.0, 0.5], [-1.0, 1.5, -0.5], [0.0, -0.5, 1.0]])
    g1 = G.Game.matrix(A, name="scale1")
    g9 = G.Game.matrix(9.0 * A, name="scale9")
    for arm in TRUN.ARMS:
        r1 = TRUN.run_one_arm(g1, arm, passes=40)
        r9 = TRUN.run_one_arm(g9, arm, passes=40)
        for p in (0, 1):
            assert np.allclose(r1["x_end_avg"][p], r9["x_end_avg"][p], atol=1e-12), f"scale fail {arm.name}"
            assert np.allclose(r1["x_end_last"][p], r9["x_end_last"][p], atol=1e-12), f"scale fail {arm.name}"

    print("PASS: test_all_8_arms_factorial_rules_and_scale_invariance")


def test_pass1_r0_tie_flags_identical_across_all_4_rules():
    """Verify pass-1 r0 tie flags are IDENTICAL across all 4 factorial r0 arms."""
    r0_arms = [TRUN.ARM_BY_NAME[f"{rk}_r0"] for rk in TRUN.RULE_KEYS]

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
            ), f"{gname}/{arm.name}: mismatch"
            tuples.append(TRUN._tie_key_tuple(tf))
        assert len(set(tuples)) == 1, f"{gname}: mismatch across rules {tuples}"

    # Real multi-equilibrium trees from T19 trial_manifest.json (strictly read-only!)
    m19_trial = json.loads((TG.T19_HOME / "trial_manifest.json").read_text(encoding="utf-8"))
    checked = 0
    for rec in m19_trial["manifest"]:
        g = TG.rebuild_game_from_rec(rec)
        tuples = [TRUN._tie_key_tuple(TRUN.run_one_arm(g, arm, passes=2)["tie_flags"]) for arm in r0_arms]
        assert len(set(tuples)) == 1, f"real game {rec['id']}: mismatch across rules {tuples}"
        checked += 1
    assert checked == len(m19_trial["manifest"]) and checked >= 4

    print(f"PASS: test_pass1_r0_tie_flags_identical_across_all_4_rules (4 synthetic + {checked} real T19 trial trees)")


def test_t19_readonly_dedup_ingestion():
    """Verify T19 read-only dedup catches T19/T17/T15/T12/T10/twins WITHOUT mutating T19 files."""
    t19_files = [
        TG.T19_HOME / "dedup_index.json",
        TG.T19_HOME / "main_manifest.json",
        TG.T19_HOME / "trial_manifest.json",
    ]
    for p in t19_files:
        assert p.exists(), f"missing {p}"
    before = {p: (_sha256(p), p.stat().st_mtime_ns) for p in t19_files}

    TG.HOME.mkdir(parents=True, exist_ok=True)
    tmp_cache = TG.HOME / "_test_dedup_index.json"
    try:
        idx = TG.build_dedup_index(cache_path=tmp_cache, force=True)

        # Verify ALL T19 files were strictly READ-ONLY
        for p in t19_files:
            assert _sha256(p) == before[p][0], f"{p} content was mutated!"
            assert p.stat().st_mtime_ns == before[p][1], f"{p} mtime changed!"

        # Verify inherited + T19 manifest counts
        assert idx.meta.get("t10_main_added", 0) == 72, f"missing T10 main: {idx.meta}"
        assert idx.meta.get("t12_main_added", 0) == 48, f"missing T12 main: {idx.meta}"
        assert idx.meta.get("t15_main_added", 0) == 48, f"missing T15 main: {idx.meta}"
        assert idx.meta.get("t17_main_added", 0) == 48, f"missing T17 main: {idx.meta}"
        assert idx.meta.get("t19_main_added", 0) == 48, f"missing T19 main: {idx.meta}"
        assert idx.meta.get("t19_trial_added", 0) >= 1, f"missing T19 trial: {idx.meta}"

        # Catch actual T19 main games (two_stage and natural)
        m19_main = json.loads((TG.T19_HOME / "main_manifest.json").read_text(encoding="utf-8"))
        for rec in (m19_main["manifest"][0], m19_main["manifest"][-1]):
            g_t19 = TG.rebuild_game_from_rec(rec)
            is_dup, _ = idx.has_game(g_t19)
            assert is_dup, f"T21 dedup FAILED to catch T19 main game {rec['id']}!"

        # Catch actual T19 trial game
        m19_trial = json.loads((TG.T19_HOME / "trial_manifest.json").read_text(encoding="utf-8"))
        g_t19_tr = TG.rebuild_game_from_rec(m19_trial["manifest"][0])
        is_dup_tr, _ = idx.has_game(g_t19_tr)
        assert is_dup_tr, f"T21 dedup FAILED to catch T19 trial game {m19_trial['manifest'][0]['id']}!"

        # Catch actual T17 main game
        m17 = json.loads((TG.T17_HOME / "main_manifest.json").read_text(encoding="utf-8"))
        g_t17 = TG.rebuild_game_from_rec(m17["manifest"][0])
        is_dup17, _ = idx.has_game(g_t17)
        assert is_dup17, f"T21 dedup FAILED to catch T17 game {m17['manifest'][0]['id']}!"

        # Card-rename / scaling twin invariance
        g1 = G.Game.lab("signal:seed=9723")
        g2 = G.Game.lab("signal:seed=9723+scale:3")
        g3 = G.Game.lab("signal:seed=9723+noise:0.0001:920007")
        assert TG.game_signature(g1) == TG.game_signature(g2)
        assert TG.game_signature(g1) != TG.game_signature(g3)
    finally:
        if tmp_cache.exists():
            tmp_cache.unlink()

    print("PASS: test_t19_readonly_dedup_ingestion (T19 untouched, catches T19/T17/T15/T12/T10/twins)")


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

    # Explicitly confirm n = 48 -> 0-based [16, 31], coverage = 97.07%
    _, _, _, cov48, lo48, hi48 = TR.median_ci_exact(list(range(48)), alpha=0.05)
    assert (lo48, hi48) == (16, 31), f"n=48 indices wrong: {(lo48, hi48)}"
    exp_cov48 = 1.0 - 2.0 * sum(math.comb(48, k) for k in range(17)) / (1 << 48)
    assert abs(cov48 - exp_cov48) < 1e-15 and abs(cov48 - 0.9707) < 1e-4, f"n=48 coverage wrong: {cov48}"

    print("PASS: test_exact_binomial_median_ci_coverage (n=48 -> [16,31], cov=97.07%; all n=6..72 pass)")


def test_clopper_pearson_ci():
    """Verify exact Clopper-Pearson 95% CI against scipy.stats.binom for n in {12, 24, 48}."""
    alpha = 0.05
    for n in (12, 24, 48):
        for k in range(n + 1):
            p_hat, lo, hi = TR.clopper_pearson_ci(k, n, alpha=alpha)
            assert abs(p_hat - k / n) < 1e-15
            assert 0.0 <= lo <= p_hat <= hi <= 1.0
            if k == 0:
                assert lo == 0.0
            else:
                assert abs(float(binom.sf(k - 1, n, lo)) - alpha / 2.0) < 1e-10
            if k == n:
                assert hi == 1.0
            else:
                assert abs(float(binom.cdf(k, n, hi)) - alpha / 2.0) < 1e-10
    print("PASS: test_clopper_pearson_ci")


def test_p1_p2_p3_p4_verdicts_fisher_and_seed_blocks():
    """Verify every P1, P2, P3, P4 verdict branch, Fisher exact test, and seed blocks."""
    # P1 / P2 branches
    assert TR.verdict_p1_p2(0.031, 0.090, 0.0, cov=0.97) == "MAJOR DRIVER (>0.03)"
    assert TR.verdict_p1_p2(0.030, 0.090, 0.0, cov=0.97) == "INTERMEDIATE / UNDECIDED"
    assert TR.verdict_p1_p2(0.031, 0.090, 0.20, cov=0.97) == "INTERMEDIATE / UNDECIDED"
    assert TR.verdict_p1_p2(0.031, 0.090, 0.0, cov=0.94) == "INTERMEDIATE / UNDECIDED"
    assert TR.verdict_p1_p2(0.000, 0.010, 0.0, cov=0.97) == "NEGLIGIBLE (<=0.01)"
    assert TR.verdict_p1_p2(0.000, 0.0101, 0.0, cov=0.97) == "INTERMEDIATE / UNDECIDED"
    assert TR.verdict_p1_p2(0.015, 0.045, 0.0, cov=0.97) == "INTERMEDIATE / UNDECIDED"

    # P3 branches
    assert TR.verdict_p3(0.011, 0.050, 0.0, cov=0.97) == "NON-ADDITIVE / ORTHOGONAL"
    assert TR.verdict_p3(0.010, 0.050, 0.0, cov=0.97) == "UNDECIDED"
    assert TR.verdict_p3(0.011, 0.050, 0.20, cov=0.97) == "UNDECIDED"
    assert TR.verdict_p3(-0.010, 0.010, 0.0, cov=0.97) == "APPROXIMATELY ADDITIVE"
    assert TR.verdict_p3(-0.005, 0.005, 0.0, cov=0.97) == "APPROXIMATELY ADDITIVE"
    assert TR.verdict_p3(-0.011, 0.005, 0.0, cov=0.97) == "UNDECIDED"
    assert TR.verdict_p3(-0.005, 0.011, 0.0, cov=0.97) == "UNDECIDED"
    assert TR.verdict_p3(-0.040, -0.015, 0.0, cov=0.97) == "UNDECIDED"

    # P4 branches & exact 2x2 Fisher test
    assert TR.verdict_p4(0.01, 0.0, 0.30, 0.05) == ("ASSOCIATED", "higher in reached=1")
    assert TR.verdict_p4(0.01, 0.0, 0.05, 0.30) == ("ASSOCIATED", "higher in reached=0")
    assert TR.verdict_p4(0.05, 0.0, 0.30, 0.05) == ("NO CLEAR ASSOCIATION", "higher in reached=1")
    assert TR.verdict_p4(0.01, 0.20, 0.30, 0.05) == ("UNDECIDED", "undecided")

    fake_rows = (
        [{"j": 1, "t": 1}] * 8
        + [{"j": 1, "t": 0}] * 0
        + [{"j": 0, "t": 1}] * 16
        + [{"j": 0, "t": 0}] * 24
    )
    ct = TR.contingency_2x2(fake_rows, "j", "t")
    _, exp_p2 = fisher_exact([[8, 0], [16, 24]], alternative="two-sided")
    assert (ct["jump1_tie1"], ct["jump1_tie0"], ct["jump0_tie1"], ct["jump0_tie0"]) == (8, 0, 16, 24)
    assert abs(ct["fisher_p_two_sided"] - exp_p2) < 1e-12
    assert abs(ct["rate_given_tie"] - 8 / 24) < 1e-12
    assert ct["rate_given_notie"] == 0.0

    # Seed blocks strictly match topics/theory/used-games.md (987,000–987,999)
    assert (TG.TEST_START, TG.TEST_END) == (987_000, 987_899)
    assert (TG.TRIAL_START, TG.TRIAL_END) == (987_900, 987_999)
    assert TG.TEST_END < TG.TRIAL_START
    assert TG.TEST_START > 986_999
    assert TG.TRIAL_END < 988_000
    print("PASS: test_p1_p2_p3_p4_verdicts_fisher_and_seed_blocks")


def main():
    test_all_8_arms_factorial_rules_and_scale_invariance()
    test_pass1_r0_tie_flags_identical_across_all_4_rules()
    test_t19_readonly_dedup_ingestion()
    test_exact_binomial_median_ci_coverage()
    test_clopper_pearson_ci()
    test_p1_p2_p3_p4_verdicts_fisher_and_seed_blocks()
    print("ALL T21 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
