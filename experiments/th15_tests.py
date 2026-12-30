"""Unit tests for Topic T15 (th15_games, th15_run, th15_read).

Verifies all pre-registered requirements and critic fixes BEFORE committing or
running any test seed (973,000–973,899):
  1. Exact >=95% order-statistic binomial median CI coverage & tightness for EVERY
     n in {6..72} (explicitly {12, 18, 24, 36, 48, 72}).
  2. Exact Clopper-Pearson 95% CI verified directly against scipy.stats.binom for
     all k in 0..n (n in {12, 24, 48}) + non-overlap of W2 verdicts at n=48.
  3. Critic Fix W1: exact T5 weak-opponent normalized surplus on hand-solved games,
     denom <= 1e-6 * range skipping & counting (e.g. Matching Pennies where uniform
     is exact NE -> skipped!), arm-independence of 0.2-trembled sol.x, and exact
     affine payoff invariance (c * A + d).
  4. All 7 arms: lcfr_r0 == Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)
     (!= RULES["linear"]), dcfr_r0 == RULES["dcfr"], symmetric tiny starts
     s0 = s1 = eps * range for eps in {1e-8, 1e-6, 1e-4} with exact scale invariance.
  5. Critic Fix T15-B: pass-1 tie flags (zero_m1, top_tie, pos_top_tie) on synthetic
     games covering exact zero m_1, nonzero tied top actions, strict unique top action,
     and scale invariance.
  6. Dedup inherits Batch 1 pool + used + T10 (72 main) + T12 (48 main + 7 trial)
     and catches actual T10 & T12 games plus card-renamed twins.
  7. Reader verdicts W1 (separate per-contrast) & W2, >=20% nonconv -> UNDECIDED,
     2x2 contingency table math, and seed block boundaries (973,000–973,999).
"""

from __future__ import annotations

import json
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import binom

import th_games as G
import th15_games as TG
import th15_read as TR
import th15_run as TRUN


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


def test_clopper_pearson_ci_and_w2_nonoverlap():
    """Verify exact Clopper-Pearson 95% CI against scipy.stats.binom and W2 verdict non-overlap at n=48."""
    alpha = 0.05
    for n in (12, 24, 48):
        for k in range(n + 1):
            p_hat, lo, hi = TR.clopper_pearson_ci(k, n, alpha=alpha)
            assert abs(p_hat - k / n) < 1e-15
            assert 0.0 <= lo <= p_hat <= hi <= 1.0
            if k == 0:
                assert lo == 0.0
            else:
                # P(Bin(n, lo) >= k) == alpha / 2
                tail_lo = float(binom.sf(k - 1, n, lo))
                assert abs(tail_lo - alpha / 2.0) < 1e-10, f"n={n}, k={k}: tail_lo={tail_lo}"
            if k == n:
                assert hi == 1.0
            else:
                # P(Bin(n, hi) <= k) == alpha / 2
                tail_hi = float(binom.cdf(k, n, hi))
                assert abs(tail_hi - alpha / 2.0) < 1e-10, f"n={n}, k={k}: tail_hi={tail_hi}"

    # Verify at n=48 that PREVALENT (lo >= 0.05) and RARE_ABSENT (hi < 0.10) can NEVER overlap
    verdicts_48 = []
    for k in range(49):
        _, lo, hi = TR.clopper_pearson_ci(k, 48, alpha=0.05)
        assert not (lo >= 0.05 and hi < 0.10), f"OVERLAP at n=48, k={k}: [{lo}, {hi}]"
        verdicts_48.append(TR.verdict_w2(lo, hi, 0.0))
    assert verdicts_48[0] == "RARE_ABSENT"
    assert verdicts_48[1] == "UNDECIDED"
    assert verdicts_48[6] == "UNDECIDED"
    assert verdicts_48[7] == "PREVALENT"
    print("PASS: test_clopper_pearson_ci_and_w2_nonoverlap")


def test_critic_fix_w1_welfare_and_denom_skip():
    """Verify exact T5 weak-opponent surplus formula, denom <= 1e-6*range skipping, and affine invariance."""
    # Case 1: Matching Pennies — uniform IS the exact unique NE!
    # Every fixed weak opponent (uniform, cfr10=uniform, tremble_ne=uniform) has denom = 0 -> ALL 6 cells skipped!
    mp = G.Game.matrix([[1.0, -1.0], [-1.0, 1.0]], name="mp_test")
    sol_mp, st_mp = TG.solve_checked(mp)
    assert sol_mp is not None, st_mp
    ctx_mp = TRUN.build_welfare_context(mp, sol_mp)
    assert ctx_mp["n_cells_valid"] == 0, f"expected 0 valid cells on MP, got {ctx_mp['n_cells_valid']}"
    assert ctx_mp["n_cells_skipped"] == 6
    assert ctx_mp["skipped_by_opp"] == {"uniform": 2, "cfr10": 2, "tremble_ne": 2}
    w_mp = TRUN.eval_welfare(ctx_mp, sol_mp.x)
    assert math.isnan(w_mp["welfare_mean"])

    # Case 2: Hand-solved 2x3 game where P0 has multiple equilibria / dominated column for P1
    # Row 0: [1, 1, 5]   (dominates Row 1 vs Col 2; equals Row 1 vs Col 0, 1)
    # Row 1: [1, 1, 2]
    # Wait: make a genuine game where game_value = 0, uniform opponent is strictly suboptimal!
    # A = [[0, 0, 3], [0, 0, 1], [-2, -2, 0]]
    # Against Col 0 or Col 1, Row 0 and Row 1 both get 0 (Row 2 gets -2).
    # Value is 0; any P0 mix on {Row 0, Row 1} is NE; P1 NE is any mix on {Col 0, Col 1} (never Col 2).
    # Against P1 uniform = [1/3, 1/3, 1/3]:
    #   Row 0 gets 1.0 (best reply = 1.0, denom = 1.0)
    #   Row 1 gets 1/3 (share = (1/3 - 0)/1 = 1/3)
    # Against P0 uniform = [1/3, 1/3, 1/3]:
    #   Col 0 gets P0 payoff -2/3 -> P1 payoff +2/3 (best reply = +2/3, denom = 2/3)
    #   Col 1 gets P1 payoff +2/3
    #   Col 2 gets P0 payoff +4/3 -> P1 payoff -4/3
    A = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 1.0], [-2.0, -2.0, 0.0]])
    g = G.Game.matrix(A, name="w1_hand")
    sol, status = TG.solve_checked(g)
    assert sol is not None, status
    assert abs(sol.value - 0.0) < 1e-12

    ctx = TRUN.build_welfare_context(g, sol)
    # Verify uniform cell denoms by hand: p0 denom = 1.0, p1 denom = 2/3
    assert abs(ctx["denoms"]["uniform"][0] - 1.0) < 1e-12
    assert abs(ctx["denoms"]["uniform"][1] - 2.0 / 3.0) < 1e-12
    assert ctx["valid"]["uniform"] == [True, True]

    # Verify tremble_ne uses exact 0.2 tremble on sol.sigma (arm-independent)
    # Since sol.sigma[1] has 0 on Col 2, tremble_ne[1] puts 0.2 * (1/3) = 1/15 on Col 2!
    # So against tremble_ne[1]: Row 0 gets 3/15 = 0.2 (BR = 0.2, denom = 0.2), Row 1 gets 1/15 (share = 1/3)!
    assert abs(ctx["denoms"]["tremble_ne"][0] - 0.2) < 1e-12

    # Evaluate pure Row 0 vs pure Row 1 (both paired with Col 0 for seat 1):
    x_row0 = g.plans([np.array([1.0, 1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0, 0.0])])
    x_row1 = g.plans([np.array([1.0, 0.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0, 0.0])])
    w0 = TRUN.eval_welfare(ctx, x_row0)
    w1 = TRUN.eval_welfare(ctx, x_row1)
    assert abs(w0["share_uniform_p0"] - 1.0) < 1e-12
    assert abs(w1["share_uniform_p0"] - 1.0 / 3.0) < 1e-12
    assert abs(w0["share_uniform_p1"] - 1.0) < 1e-12
    assert abs(w0["share_tremble_ne_p0"] - 1.0) < 1e-12
    assert abs(w1["share_tremble_ne_p0"] - 1.0 / 3.0) < 1e-12

    # Case 3: Affine invariance under c * A + d (c > 0)
    g_aff = G.Game.matrix(7.5 * A - 11.2, name="w1_hand_aff")
    sol_aff, st_aff = TG.solve_checked(g_aff)
    assert sol_aff is not None, st_aff
    ctx_aff = TRUN.build_welfare_context(g_aff, sol_aff)
    w0_aff = TRUN.eval_welfare(ctx_aff, x_row0)
    w1_aff = TRUN.eval_welfare(ctx_aff, x_row1)
    for k in ("welfare_mean", "welfare_uniform", "welfare_cfr10", "welfare_tremble_ne", "welfare_pooled"):
        assert abs(w0[k] - w0_aff[k]) < 1e-10, f"affine mismatch {k}: {w0[k]} vs {w0_aff[k]}"
        assert abs(w1[k] - w1_aff[k]) < 1e-10, f"affine mismatch {k}: {w1[k]} vs {w1_aff[k]}"

    print("PASS: test_critic_fix_w1_welfare_and_denom_skip")


def test_all_7_arms_and_scale_invariance():
    """Verify exact arm rules (lcfr_r0 floored, dcfr_r0, sym eps in {1e-8,1e-6,1e-4}) & scale invariance."""
    assert len(TRUN.ARMS) == 7
    lcfr = TRUN.ARM_BY_NAME["lcfr_r0"]
    dcfr = TRUN.ARM_BY_NAME["dcfr_r0"]
    half = TRUN.ARM_BY_NAME["half_r0"]
    cfrp = TRUN.ARM_BY_NAME["cfrplus_r0"]

    assert lcfr.rule == G.Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)
    assert lcfr.rule != G.RULES["linear"]
    assert dcfr.rule == G.RULES["dcfr"]
    assert half.rule == G.Rule(floor=True, theta=0.5, gamma=2.0)
    assert cfrp.rule == G.Rule(floor=True, theta=0.0, gamma=1.0)

    for name, eps in (("half_sym_1e-8", 1e-8), ("half_sym_1e-6", 1e-6), ("half_sym_1e-4", 1e-4)):
        arm = TRUN.ARM_BY_NAME[name]
        assert arm.init_mode == "sym"
        assert arm.eps_mult == eps
        assert arm.rule == half.rule

    A = np.array([[2.0, -1.0, 0.5], [-1.0, 1.5, -0.5], [0.0, -0.5, 1.0]])
    g1 = G.Game.matrix(A, name="scale1")
    g9 = G.Game.matrix(9.0 * A, name="scale9")
    for arm in TRUN.ARMS:
        r1 = TRUN.run_one_arm(g1, arm, passes=40)
        r9 = TRUN.run_one_arm(g9, arm, passes=40)
        for p in (0, 1):
            assert np.allclose(r1["x_end_avg"][p], r9["x_end_avg"][p], atol=1e-12), f"scale fail {arm.name}"
            assert np.allclose(r1["x_end_last"][p], r9["x_end_last"][p], atol=1e-12), f"scale fail {arm.name}"

    print("PASS: test_all_7_arms_and_scale_invariance")


def test_pass1_tie_flags():
    """Critic Fix T15-B: verify zero_m1 and top_tie flags on exact zero, nonzero top-tie, and unique top."""
    # 1. Exact zero m_1 at P0 (Matching Pennies): both actions get 0 against uniform -> zero_m1=1, top_tie=1, pos_top_tie=0
    g_zero = G.Game.matrix([[1.0, -1.0], [-1.0, 1.0]], name="tie_zero")
    r_z = TRUN.run_one_arm(g_zero, TRUN.ARM_BY_NAME["half_r0"], passes=2)
    tf_z = r_z["tie_flags"]
    assert tf_z["zero_m1"] == 1 and tf_z["zero_m1_p0"] == 1 and tf_z["zero_m1_reached"] == 1
    assert tf_z["top_tie"] == 1 and tf_z["top_tie_reached"] == 1
    assert tf_z["pos_top_tie"] == 0

    # 2. Nonzero tied top actions at P0, strict unique action at P1:
    # A = [[3, 0], [3, 0], [-3, 0]] -> against uniform P1 [0.5, 0.5]:
    #   Row 0 gets 1.5, Row 1 gets 1.5, Row 2 gets -1.5 -> mean = 0.5 -> m_1[0] = [+1.0, +1.0, -2.0]
    #   met[0] = [0.5, 0.5, 0.0] -> against met[0], P1 payoffs are [-3.0, 0.0] -> m_1[1] = [-1.5, +1.5] (unique!)
    # So zero_m1 = 0, top_tie = 1 (p0), pos_top_tie = 1!
    g_top = G.Game.matrix([[3.0, 0.0], [3.0, 0.0], [-3.0, 0.0]], name="tie_top")
    r_t = TRUN.run_one_arm(g_top, TRUN.ARM_BY_NAME["half_r0"], passes=2)
    tf_t = r_t["tie_flags"]
    assert tf_t["zero_m1"] == 0 and tf_t["zero_m1_reached"] == 0, f"expected zero_m1=0, got {tf_t}"
    assert tf_t["top_tie"] == 1 and tf_t["top_tie_reached"] == 1 and tf_t["top_tie_p0"] == 1 and tf_t["top_tie_p1"] == 0
    assert tf_t["pos_top_tie"] == 1

    # 2b. Sequential tree where P0 plays action 'a' on pass 1 and drops 'b' (so P1's infoset under 'b' is unreached!):
    # That unreached P1 infoset gets zero_m1=1 (unreached), while zero_m1_reached=0!
    seq_tree = G.Game.from_tree(
        G.Decision(
            0,
            "root",
            {
                "a": G.Decision(1, "after_a", {"x": G.End(3.0), "y": G.End(1.0)}),
                "b": G.Decision(1, "after_b", {"x": G.End(-2.0), "y": G.End(-4.0)}),
            },
        ),
        name="unreached_p1",
    )
    tf_seq = TRUN.run_one_arm(seq_tree, TRUN.ARM_BY_NAME["half_r0"], passes=2)["tie_flags"]
    assert tf_seq["zero_m1"] == 1 and tf_seq["zero_m1_p1"] == 1 and tf_seq["zero_m1_p0"] == 0
    assert tf_seq["zero_m1_reached"] == 0, f"unreached P1 infoset should NOT trigger zero_m1_reached: {tf_seq}"

    # 3. Strict unique top action at both players:
    # A = [[4, 1], [0, -1]] -> against uniform P1: Row 0 gets 2.5, Row 1 gets -0.5 -> m_1[0] = [+1.5, -1.5]
    # met[0] = [1, 0] -> P1 gets [-4, -1] -> m_1[1] = [-1.5, +1.5]
    g_uniq = G.Game.matrix([[4.0, 1.0], [0.0, -1.0]], name="tie_uniq")
    r_u = TRUN.run_one_arm(g_uniq, TRUN.ARM_BY_NAME["half_r0"], passes=2)
    tf_u = r_u["tie_flags"]
    assert tf_u["zero_m1"] == 0 and tf_u["top_tie"] == 0 and tf_u["any_tie"] == 0

    # 4. Scale invariance of tie flags under 1000 * A
    g_top_big = G.Game.matrix(1000.0 * np.array([[3.0, 0.0], [3.0, 0.0], [-3.0, 0.0]]), name="tie_top_big")
    tf_tb = TRUN.run_one_arm(g_top_big, TRUN.ARM_BY_NAME["half_r0"], passes=2)["tie_flags"]
    assert tf_tb["zero_m1"] == tf_t["zero_m1"] and tf_tb["top_tie"] == tf_t["top_tie"]
    assert tf_tb["pos_top_tie"] == tf_t["pos_top_tie"]
    print("PASS: test_pass1_tie_flags")


def test_dedup_includes_t10_t12_and_twins():
    """Verify T15 dedup inherits Batch 1 pool + used + T10 + T12 manifests and catches twins."""
    idx = TG.build_dedup_index(force=False)
    assert idx.meta.get("t10_main_added", 0) == 72, f"missing T10 main in dedup: {idx.meta}"
    assert idx.meta.get("t12_main_added", 0) == 48, f"missing T12 main in dedup: {idx.meta}"
    assert idx.meta.get("t12_trial_added", 0) >= 1, f"missing T12 trial in dedup: {idx.meta}"

    # Verify catches actual T10 main game
    m10 = json.loads((TG.T10_HOME / "main_manifest.json").read_text(encoding="utf-8"))
    g_t10 = TG.rebuild_game_from_rec(m10["manifest"][0])
    is_dup10, _ = idx.has_game(g_t10)
    assert is_dup10, f"T15 dedup FAILED to catch T10 game {m10['manifest'][0]['id']}!"

    # Verify catches actual T12 main game (both a two_stage and a natural game)
    m12 = json.loads((TG.T12_HOME / "main_manifest.json").read_text(encoding="utf-8"))
    for rec in (m12["manifest"][0], m12["manifest"][-1]):
        g_t12 = TG.rebuild_game_from_rec(rec)
        is_dup12, _ = idx.has_game(g_t12)
        assert is_dup12, f"T15 dedup FAILED to catch T12 game {rec['id']}!"

    # Card-rename / scaling twin detection
    g1 = G.Game.lab("signal:seed=9723")
    g2 = G.Game.lab("signal:seed=9723+scale:3")
    g3 = G.Game.lab("signal:seed=9723+noise:0.0001:920007")
    assert TG.game_signature(g1) == TG.game_signature(g2)
    assert TG.game_signature(g1) != TG.game_signature(g3)
    print("PASS: test_dedup_includes_t10_t12_and_twins")


def test_reader_verdicts_contingency_and_seed_blocks():
    """Verify W1 & W2 verdict gates, >=20% nonconv -> UNDECIDED, 2x2 contingency math, and seed block."""
    # W1: DIFFERS (wholly outside [-0.02, 0.02]), EQUIVALENT (wholly inside [-0.01, 0.01]), UNDECIDED
    assert TR.verdict_w1(0.021, 0.050, 0.0) == "DIFFERS"
    assert TR.verdict_w1(-0.060, -0.021, 0.19) == "DIFFERS"
    assert TR.verdict_w1(0.021, 0.050, 0.20) == "UNDECIDED"
    assert TR.verdict_w1(-0.010, 0.010, 0.0) == "EQUIVALENT"
    assert TR.verdict_w1(-0.005, 0.004, 0.15) == "EQUIVALENT"
    assert TR.verdict_w1(-0.005, 0.004, 0.15, cov=0.875) == "UNDECIDED"
    assert TR.verdict_w1(-0.005, 0.004, 0.20) == "UNDECIDED"
    assert TR.verdict_w1(-0.015, 0.005, 0.0) == "UNDECIDED"
    assert TR.verdict_w1(0.005, 0.030, 0.0) == "UNDECIDED"
    assert TR.verdict_w1(0.020, 0.050, 0.0) == "UNDECIDED"  # boundary 0.02 is not strictly outside [-0.02, 0.02]

    # W2: PREVALENT (cp_lo >= 0.05), RARE_ABSENT (cp_hi < 0.10), UNDECIDED
    assert TR.verdict_w2(0.050, 0.250, 0.0) == "PREVALENT"
    assert TR.verdict_w2(0.060, 0.280, 0.20) == "UNDECIDED"
    assert TR.verdict_w2(0.000, 0.074, 0.0) == "RARE_ABSENT"
    assert TR.verdict_w2(0.000, 0.099, 0.19) == "RARE_ABSENT"
    assert TR.verdict_w2(0.000, 0.099, 0.20) == "UNDECIDED"
    assert TR.verdict_w2(0.010, 0.150, 0.0) == "UNDECIDED"
    assert TR.verdict_w2(0.000, 0.100, 0.0) == "UNDECIDED"  # boundary 0.10 is not < 0.10

    # 2x2 contingency table math
    fake_rows = (
        [{"j": 1, "t": 1}] * 4
        + [{"j": 1, "t": 0}] * 0
        + [{"j": 0, "t": 1}] * 2
        + [{"j": 0, "t": 0}] * 42
    )
    ct = TR.contingency_2x2(fake_rows, "j", "t")
    assert (ct["jump1_tie1"], ct["jump1_tie0"], ct["jump0_tie1"], ct["jump0_tie0"]) == (4, 0, 2, 42)
    assert abs(ct["rate_given_tie"] - 4 / 6) < 1e-5
    assert ct["rate_given_notie"] == 0.0
    assert ct["fisher_p_two_sided"] < 1e-4

    # Seed blocks strictly match topics/theory/used-games.md
    assert (TG.TEST_START, TG.TEST_END) == (973_000, 973_899)
    assert (TG.TRIAL_START, TG.TRIAL_END) == (973_900, 973_999)
    assert TG.TEST_END < TG.TRIAL_START
    # Strictly disjoint from T14 (971k-972k) and RT14-RT15 (974k+)
    assert TG.TEST_START > 972_999
    assert TG.TRIAL_END < 974_000
    print("PASS: test_reader_verdicts_contingency_and_seed_blocks")


def main():
    test_exact_binomial_median_ci_coverage()
    test_clopper_pearson_ci_and_w2_nonoverlap()
    test_critic_fix_w1_welfare_and_denom_skip()
    test_all_7_arms_and_scale_invariance()
    test_pass1_tie_flags()
    test_dedup_includes_t10_t12_and_twins()
    test_reader_verdicts_contingency_and_seed_blocks()
    print("ALL T15 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
