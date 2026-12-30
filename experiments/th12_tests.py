"""Unit tests for Topic T12 (th12_games, th12_run, th12_read).

Verifies all pre-registered requirements and critic fixes BEFORE running any
test seed (964,000–965,899):
  1. Exact >=95% order-statistic binomial median CI coverage for EVERY n in
     {6..72} (explicitly {12, 18, 24, 36, 48, 72}) — never repeats th10_read's
     <95% off-by-one bug!
  2. Critic Fix #1: lcfr_r0 == Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)
     (!= unfloored G.RULES["linear"]), matches explicit linear-weighted RM+
     (R_tilde <- [R_tilde + t * m_t]+), and dcfr_r0 == G.RULES["dcfr"].
  3. Critic Fix #2: half_tiny_025 / half_tiny_400 use s0, s1 in {1e-5, 4e-5}*range,
     scale invariance holds, and S_0 / max|m_1| accurately detects low-reach infosets.
  4. Dedup inherits Batch 1 pool + used + T10 (961k–962k) games and identifies
     card-renamed/scaled twins.
  5. Reader verdicts (G1, G2, G3) and non-convergence separation (never plugs 1.0).
  6. Seed block disjointness from T10 (961k–962k), T11 (963k), T13 (966k).
"""

from __future__ import annotations

import json
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import binom

import th_games as G
import th12_games as TG
import th12_read as TR
import th12_run as TRUN


def test_exact_binomial_median_ci_coverage():
    """Assert exact symmetric binomial coverage P(k_lo <= Bin(n, 0.5) <= k_hi) >= 0.95 for all n >= 6."""
    # 1. Verify every n in 6..72 (covering 12, 18, 24, 36, 48, 72 and any partial converged n)
    for n in range(6, 73):
        xs = list(range(1, n + 1))
        med, lo, hi, cov, lo_idx, hi_idx = TR.median_ci_exact(xs, alpha=0.05)

        assert lo_idx + hi_idx == n - 1, f"asymmetric indices at n={n}: {(lo_idx, hi_idx)}"
        assert lo == xs[lo_idx] and hi == xs[hi_idx]
        assert lo <= med <= hi

        # Independent scipy binomial check:
        # 1-indexed order stats [X_(j), X_(k)] have j = lo_idx + 1, k = hi_idx + 1 = n - lo_idx.
        # Exact coverage for population median is P(j <= Bin(n, 0.5) <= k - 1) = P(lo_idx + 1 <= B <= hi_idx).
        k_lo = lo_idx + 1
        k_hi = hi_idx
        indep_cov = float(binom.cdf(k_hi, n, 0.5) - binom.cdf(k_lo - 1, n, 0.5))
        assert abs(cov - indep_cov) < 1e-12, f"n={n}: cov={cov} vs scipy={indep_cov}"
        assert indep_cov >= 0.95, f"BUG at n={n}: exact coverage {indep_cov:.6f} < 0.95!"

        # Tightness: stepping inward by 1 must drop coverage strictly below 0.95
        if lo_idx + 1 <= (n - 1) // 2:
            tighter_cov = float(binom.cdf(hi_idx - 1, n, 0.5) - binom.cdf(lo_idx + 1, n, 0.5))
            assert tighter_cov < 0.95, f"n={n}: interval not tight (lo_idx+1 still gives {tighter_cov:.6f})"

    # 2. Cross-check against RT10 exact reference indices (recount-summary.md)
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
        exp_cov = 1.0 - 2.0 * sum(math.comb(n, j) for j in range(exp_lo + 1)) / float(1 << n)
        assert abs(cov - exp_cov) < 1e-12, f"n={n}: got cov={cov}, exp={exp_cov}"
        assert cov >= 0.95

    # 3. Edge cases n < 6: returns [min, max] with honest true coverage (< 0.95)
    for n in (2, 3, 4, 5):
        _, lo, hi, cov, lo_idx, hi_idx = TR.median_ci_exact(list(range(n)), alpha=0.05)
        assert (lo_idx, hi_idx) == (0, n - 1)
        assert abs(cov - (1.0 - 2.0 / (2**n))) < 1e-12
    print("PASS: test_exact_binomial_median_ci_coverage (all n in 6..72 >= 95% & tight)")


def test_critic_fix1_lcfr_and_dcfr_arms():
    """Critic Fix #1: lcfr_r0 is explicitly floored Linear CFR+ (not unfloored RULES['linear'])."""
    lcfr = TRUN.ARM_BY_NAME["lcfr_r0"]
    dcfr = TRUN.ARM_BY_NAME["dcfr_r0"]
    half = TRUN.ARM_BY_NAME["half_r0"]
    cfrp = TRUN.ARM_BY_NAME["cfrplus_r0"]

    # Exact rule parameters
    assert lcfr.rule == G.Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)
    assert lcfr.rule != G.RULES["linear"], "lcfr_r0 must NOT be unfloored RULES['linear']"
    assert lcfr.rule.floor is True
    assert dcfr.rule == G.RULES["dcfr"]
    assert dcfr.rule == G.Rule(alpha=1.5, beta=0, gamma=2, floor=False, theta=0.0)
    assert half.rule == G.Rule(floor=True, theta=0.5, gamma=2.0)
    assert cfrp.rule == G.Rule(floor=True, theta=0.0, gamma=1.0)

    # All four r0 arms start at exact R_0 = 0, m = 0, uniform pass 1
    A = np.array([[2.0, -1.0, 0.5], [-1.0, 1.5, -0.5], [0.0, -0.5, 1.0]])
    g = G.Game.matrix(A, name="test_lcfr_eq")
    for arm in (half, cfrp, dcfr, lcfr):
        st = TRUN.make_initial_state(g, arm)
        assert st.t == 0
        for p in (0, 1):
            assert np.all(st.R[p] == 0.0)
            assert np.all(st.m[p] == 0.0)
            assert np.allclose(st.current()[p], g.uniform()[p], atol=1e-15)

    # Verify lcfr_r0 matches explicit linear-weighted RM+ (R_tilde <- [R_tilde + t * m_t]+)
    st_lcfr = TRUN.make_initial_state(g, lcfr)
    R_tilde = [np.zeros(side.n) for side in g.side]
    X_tilde = [np.zeros(side.n) for side in g.side]
    for t in range(1, 41):
        # Manual linear-weighted alternating RM+
        sig = [g.side[p].share(np.maximum(R_tilde[p], 0.0)) for p in (0, 1)]
        met = list(sig)
        for p, side in enumerate(g.side):
            m_p = side.regrets(g.gradient(p, g.side[1 - p].plan(met[1 - p])), sig[p])
            R_tilde[p] = np.maximum(R_tilde[p] + float(t) * m_p, 0.0)
            X_tilde[p] = X_tilde[p] + float(t) * side.plan(sig[p])
            met[p] = side.share(np.maximum(R_tilde[p], 0.0))

        st_lcfr.step()
        avg_tilde = g.strategies(X_tilde)
        cur_tilde = [g.side[p].share(np.maximum(R_tilde[p], 0.0)) for p in (0, 1)]
        for p in (0, 1):
            assert np.allclose(st_lcfr.current()[p], cur_tilde[p], atol=1e-12), f"cur mismatch at t={t}"
            assert np.allclose(st_lcfr.average()[p], avg_tilde[p], atol=1e-12), f"avg mismatch at t={t}"
            # Also confirm R_lcfr == R_tilde / t (exact telescoping of t/(t+1) discount!)
            assert np.allclose(st_lcfr.R[p], R_tilde[p] / float(t), atol=1e-12), f"R scale mismatch at t={t}"

    # Verify lcfr_r0 actually differs from unfloored RULES['linear'] on this game
    st_unfloored = G.State(g, G.RULES["linear"])
    for _ in range(40):
        st_unfloored.step()
    diff_floor = max(np.max(np.abs(st_lcfr.average()[p] - st_unfloored.average()[p])) for p in (0, 1))
    assert diff_floor > 1e-3, f"expected lcfr_r0 != unfloored linear, diff={diff_floor}"
    print("PASS: test_critic_fix1_lcfr_and_dcfr_arms")


def test_critic_fix2_tiny_starts_and_m1_logging():
    """Critic Fix #2: genuinely tiny starts (1e-5 vs 4e-5 * range), scale invariance, S_0/max|m_1| audit."""
    a025 = TRUN.ARM_BY_NAME["half_tiny_025"]
    a400 = TRUN.ARM_BY_NAME["half_tiny_400"]
    assert a025.s0_mult == 1e-5 and a025.s1_mult == 4e-5
    assert a400.s0_mult == 4e-5 and a400.s1_mult == 1e-5
    assert abs((a025.s0_mult / a025.s1_mult) - 0.25) < 1e-15
    assert abs((a400.s0_mult / a400.s1_mult) - 4.0) < 1e-15

    # 1. Scale invariance of trajectories AND S_0 / max|m_1| ratios
    A = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [-1.0, -1.0, 0.0]])
    g1 = G.Game.matrix(A, name="tiny_scale1")
    g7 = G.Game.matrix(7.0 * A, name="tiny_scale7")
    r1 = TRUN.run_one_arm(g1, a025, passes=50)
    r7 = TRUN.run_one_arm(g7, a025, passes=50)
    for p in (0, 1):
        assert np.allclose(r1["x_end_avg"][p], r7["x_end_avg"][p], atol=1e-12)
        assert np.allclose(r1["x_end_last"][p], r7["x_end_last"][p], atol=1e-12)
    assert abs(r1["S0_over_max_m1_global"] - r7["S0_over_max_m1_global"]) < 1e-12
    assert abs(r1["S0_over_m1_info_max"] - r7["S0_over_m1_info_max"]) < 1e-12

    # 2. Low-reach infoset detection: 1% chance branch vs 99% chance branch
    def make_branch(key, scale):
        return G.Decision(0, key, {"a": G.End(scale), "b": G.End(-scale)})

    rare_tree = G.Game.from_tree(
        G.Chance([(0.99, make_branch("hi", 1.0)), (0.01, make_branch("lo", 1.0))]),
        name="rare_check",
    )
    rr = TRUN.run_one_arm(rare_tree, a025, passes=5)
    # Global max|m_1| is ~0.99; low-reach infoset max|m_1| is ~0.01 -> info_max ~ 99x larger than global!
    assert rr["S0_over_m1_info_max"] > 10.0 * rr["S0_over_max_m1_global"]
    assert rr["S0_over_m1_info_max"] < 1e-2  # 1e-5 * 2 / 0.01 = 2e-3
    print("PASS: test_critic_fix2_tiny_starts_and_m1_logging")


def test_dedup_includes_t10_and_twins():
    """Verify T12 dedup inherits Batch 1 pool + used + T10 games and catches twins."""
    idx = TG.build_dedup_index(force=False)
    assert idx.meta.get("t10_main_added", 0) == 72, f"expected 72 T10 main games in dedup, got {idx.meta}"

    # Pick first T10 main game and verify dedup catches it immediately
    mdata = json.loads((TG.T10_HOME / "main_manifest.json").read_text(encoding="utf-8"))
    rec0 = mdata["manifest"][0]
    g_t10 = TG.rebuild_game_from_rec(rec0)
    is_dup, _ = idx.has_game(g_t10)
    assert is_dup, f"T12 dedup FAILED to catch T10 main game {rec0['id']}!"

    # Also verify Batch 1 pool / card-rename twin detection
    g1 = G.Game.lab("signal:seed=9723")
    g2 = G.Game.lab("signal:seed=9723+scale:3")
    g3 = G.Game.lab("signal:seed=9723+noise:0.0001:920007")
    assert TG.game_signature(g1) == TG.game_signature(g2)
    assert TG.game_signature(g1) != TG.game_signature(g3)
    print("PASS: test_dedup_includes_t10_and_twins")


def test_reader_verdicts_and_seed_blocks():
    """Verify G1/G2/G3 verdict gates, >=20% non-convergence -> UNDECIDED, and seed block boundaries."""
    # G1: WASHES_OUT (<=0.05), PERSISTS (>=0.10), else or nc>=20% UNDECIDED
    assert TR.verdict_g1(0.01, 0.049, 0.0) == "WASHES_OUT"
    assert TR.verdict_g1(0.01, 0.050, 0.19) == "WASHES_OUT"
    assert TR.verdict_g1(0.01, 0.049, 0.20) == "UNDECIDED"
    assert TR.verdict_g1(0.100, 0.200, 0.0) == "PERSISTS"
    assert TR.verdict_g1(0.150, 0.250, 0.25) == "UNDECIDED"
    assert TR.verdict_g1(0.04, 0.08, 0.0) == "UNDECIDED"
    assert TR.verdict_g1(0.06, 0.12, 0.0) == "UNDECIDED"

    # G2: AGREE (<=0.03), DIVERGE (>=0.08), else or nc>=20% UNDECIDED
    assert TR.verdict_g2(0.005, 0.030, 0.0) == "AGREE"
    assert TR.verdict_g2(0.005, 0.030, 0.20) == "UNDECIDED"
    assert TR.verdict_g2(0.080, 0.150, 0.10) == "DIVERGE"
    assert TR.verdict_g2(0.080, 0.150, 0.21) == "UNDECIDED"
    assert TR.verdict_g2(0.02, 0.05, 0.0) == "UNDECIDED"

    # G3: AGREE (<=0.05), DIVERGE (>=0.12), else or nc>=20% UNDECIDED
    assert TR.verdict_g3(0.01, 0.050, 0.0) == "AGREE"
    assert TR.verdict_g3(0.01, 0.050, 0.20) == "UNDECIDED"
    assert TR.verdict_g3(0.120, 0.220, 0.05) == "DIVERGE"
    assert TR.verdict_g3(0.120, 0.220, 0.20) == "UNDECIDED"
    assert TR.verdict_g3(0.04, 0.11, 0.0) == "UNDECIDED"

    # Seed block boundaries strictly match topics/theory/used-games.md
    assert (TG.TEST_START, TG.TEST_END) == (964_000, 965_899)
    assert (TG.TRIAL_START, TG.TRIAL_END) == (965_900, 965_999)
    assert TG.TEST_END < TG.TRIAL_START
    # Strictly disjoint from T10 (961k-962k), T11 (963k), T13 (966k)
    assert TG.TEST_START > 963_999
    assert TG.TRIAL_END < 966_000
    print("PASS: test_reader_verdicts_and_seed_blocks")


def main():
    test_exact_binomial_median_ci_coverage()
    test_critic_fix1_lcfr_and_dcfr_arms()
    test_critic_fix2_tiny_starts_and_m1_logging()
    test_dedup_includes_t10_and_twins()
    test_reader_verdicts_and_seed_blocks()
    print("ALL T12 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
