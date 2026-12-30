"""Unit tests for Topic T19 (th19_games, th19_run, th19_read).

Verifies all pre-registered requirements and critic adjustments BEFORE committing or
running any trial/test seed (983,000–983,999):
  1. All 4 DCFR ablation Rule objects + cfrplus_1e8 directional anchor:
     - dcfr_full    == G.RULES["dcfr"]  (alpha=1.5, beta=0.0, gamma=2.0, floor=False)
     - dcfr_floored == Rule(alpha=1.5, beta=None, gamma=2.0, floor=True)  [hard floor]
     - dcfr_nopos   == Rule(alpha=None, beta=0.0, gamma=2.0, floor=False) [d = [1.0, 0.5]]
     - dcfr_linavg  == Rule(alpha=1.5, beta=0.0, gamma=1.0, floor=False)  [gamma = 1]
     - cfrplus_1e8  == G.RULES["plus"]  (floor=True, theta=0.0, gamma=1.0)
     - Exact discount factor, hard-floor, averaging weight, and 9.0*A scale invariance tests.
  2. Pass-1 r0 `zero_m1_reached` & tie-flag identity across all 4 DCFR ablation rules
     on 4 synthetic games AND real multi-equilibrium trees from T17 trial_manifest.json (read-only).
  3. Read-only T17 dedup ingestion catches T17 (main + trial), T15, T12, T10, and card-renamed
     twins WITHOUT mutating ANY file under F:/claude-hdd-scratch/theory/T17/ (sha256 + mtime_ns).
  4. Exact >=95% order-statistic binomial median CI coverage & tightness for EVERY n in 6..72.
  5. Exact Clopper-Pearson 95% CI verified against scipy.stats.binom for n in {12, 24, 48} +
     K1-K3 verdict non-overlap at n = 48.
  6. Exact two-sided binomial sign test (K1q-K3q) verified against scipy.stats.binomtest +
     all K1q-K3q verdict branches (AMPLIFIES, NO_AMPLIFICATION, UNDECIDED, boundaries, >=20% nc).
  7. All K4 verdict branches (MAJOR_DRIVER, NEGLIGIBLE_DRIVER, UNDECIDED, boundaries, >=20% nc,
     cov < 0.95), exact 2x2 Fisher test, Jaccard overlap, and seed block boundaries (983,000–983,999).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import binom, binomtest, fisher_exact

import th_games as G
import th19_games as TG
import th19_read as TR
import th19_run as TRUN


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_9_arms_ablation_rules_and_scale_invariance():
    """Verify all 4 DCFR ablation rules + cfrplus_1e8 mechanics and scale invariance."""
    assert len(TRUN.ARMS) == 9
    assert set(TRUN.ARM_BY_NAME.keys()) == {
        "dcfr_full_r0",
        "dcfr_full_1e8",
        "dcfr_floored_r0",
        "dcfr_floored_1e8",
        "dcfr_nopos_r0",
        "dcfr_nopos_1e8",
        "dcfr_linavg_r0",
        "dcfr_linavg_1e8",
        "cfrplus_1e8",
    }

    r_full = TRUN.ARM_BY_NAME["dcfr_full_r0"].rule
    r_floor = TRUN.ARM_BY_NAME["dcfr_floored_r0"].rule
    r_nopos = TRUN.ARM_BY_NAME["dcfr_nopos_r0"].rule
    r_linavg = TRUN.ARM_BY_NAME["dcfr_linavg_r0"].rule
    r_cfrp = TRUN.ARM_BY_NAME["cfrplus_1e8"].rule

    assert r_full == G.RULES["dcfr"]
    assert r_floor == G.Rule(alpha=1.5, beta=None, gamma=2.0, floor=True)
    assert r_nopos == G.Rule(alpha=None, beta=0.0, gamma=2.0, floor=False)
    assert r_linavg == G.Rule(alpha=1.5, beta=0.0, gamma=1.0, floor=False)
    assert r_cfrp == G.RULES["plus"]

    # Check exact init_mode / eps_mult pairings
    for rk in TRUN.RULE_KEYS_R0:
        a0 = TRUN.ARM_BY_NAME[f"{rk}_r0"]
        a8 = TRUN.ARM_BY_NAME[f"{rk}_1e8"]
        assert a0.init_mode == "r0" and a0.eps_mult == 0.0
        assert a8.init_mode == "sym" and a8.eps_mult == 1e-8
        assert a0.rule == a8.rule
    assert TRUN.ARM_BY_NAME["cfrplus_1e8"].init_mode == "sym"
    assert TRUN.ARM_BY_NAME["cfrplus_1e8"].eps_mult == 1e-8

    # Explicit mechanistic verification of discounted() and weight():
    R_vec = np.array([0.0, 4.0, -4.0, 0.0, 2.0, -6.0])
    # 1) dcfr_nopos: d = [1.0, 0.5] for every t >= 1 (positive unchanged, negative halved)
    for t in (1, 2, 10, 100):
        disc = r_nopos.discounted(R_vec, t)
        expected = np.array([0.0, 4.0, -2.0, 0.0, 2.0, -3.0])
        assert np.allclose(disc, expected, atol=1e-15), f"dcfr_nopos d != [1.0, 0.5] at t={t}: {disc}"
    assert np.allclose(r_nopos.discounted(R_vec, 0), R_vec, atol=1e-15)

    # 2) dcfr_full vs dcfr_floored positive discount at t = 4: c = 4^1.5 = 8 -> d+ = 8/9
    d_full_4 = r_full.discounted(R_vec, 4)
    d_floor_4 = r_floor.discounted(R_vec, 4)
    assert np.allclose(d_full_4, np.array([0.0, 4.0 * 8 / 9, -2.0, 0.0, 2.0 * 8 / 9, -3.0]), atol=1e-15)
    assert np.allclose(d_floor_4, np.array([0.0, 4.0 * 8 / 9, -4.0, 0.0, 2.0 * 8 / 9, -6.0]), atol=1e-15)

    # 3) Hard floor enforced in dcfr_floored step (R >= 0 everywhere), whereas dcfr_full keeps negative R
    g_mat = G.Game.matrix([[2.0, -1.0], [-1.0, 1.5], [-5.0, -5.0]], name="floor_check")
    st_floor = G.run(g_mat, r_floor, 10)
    st_full = G.run(g_mat, r_full, 10)
    assert all(float(np.min(st_floor.R[p])) >= 0.0 for p in (0, 1)), "dcfr_floored failed hard floor!"
    assert any(float(np.min(st_full.R[p])) < 0.0 for p in (0, 1)), "dcfr_full should allow negative regrets!"

    # 4) Averaging weights: dcfr_linavg has gamma=1 (weight(t)=t), others have gamma=2 (weight(t)=t^2)
    for t in (1, 5, 17):
        assert r_linavg.weight(t) == float(t)
        assert r_cfrp.weight(t) == float(t)
        assert r_full.weight(t) == float(t * t)
        assert r_floor.weight(t) == float(t * t)
        assert r_nopos.weight(t) == float(t * t)

    # 5) Exact scale invariance under 9.0 * A across all 9 arms
    A = np.array([[2.0, -1.0, 0.5], [-1.0, 1.5, -0.5], [0.0, -0.5, 1.0]])
    g1 = G.Game.matrix(A, name="scale1")
    g9 = G.Game.matrix(9.0 * A, name="scale9")
    for arm in TRUN.ARMS:
        r1 = TRUN.run_one_arm(g1, arm, passes=40)
        r9 = TRUN.run_one_arm(g9, arm, passes=40)
        for p in (0, 1):
            assert np.allclose(r1["x_end_avg"][p], r9["x_end_avg"][p], atol=1e-12), f"scale fail {arm.name}"
            assert np.allclose(r1["x_end_last"][p], r9["x_end_last"][p], atol=1e-12), f"scale fail {arm.name}"

    print("PASS: test_all_9_arms_ablation_rules_and_scale_invariance")


def test_pass1_r0_tie_flags_identical_across_all_4_rules():
    """Verify pass-1 r0 zero_m1_reached & tie flags are IDENTICAL across all 4 DCFR ablation rules."""
    r0_arms = [TRUN.ARM_BY_NAME[f"{rk}_r0"] for rk in TRUN.RULE_KEYS_R0]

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

    # Real multi-equilibrium trees from T17 trial_manifest.json (read-only, no fresh seeds touched!)
    m17_trial = json.loads((TG.T17_HOME / "trial_manifest.json").read_text(encoding="utf-8"))
    checked = 0
    for rec in m17_trial["manifest"]:
        g = TG.rebuild_game_from_rec(rec)
        tuples = [TRUN._tie_key_tuple(TRUN.run_one_arm(g, arm, passes=2)["tie_flags"]) for arm in r0_arms]
        assert len(set(tuples)) == 1, f"real game {rec['id']}: mismatch across rules {tuples}"
        checked += 1
    assert checked == len(m17_trial["manifest"]) and checked >= 4

    print(f"PASS: test_pass1_r0_tie_flags_identical_across_all_4_rules (4 synthetic + {checked} real T17 trial trees)")


def test_t17_readonly_dedup_ingestion():
    """Verify T17 read-only dedup catches T17/T15/T12/T10/twins WITHOUT mutating T17 files."""
    t17_files = [
        TG.T17_HOME / "dedup_index.json",
        TG.T17_HOME / "main_manifest.json",
        TG.T17_HOME / "trial_manifest.json",
    ]
    for p in t17_files:
        assert p.exists(), f"missing {p}"
    before = {p: (_sha256(p), p.stat().st_mtime_ns) for p in t17_files}

    TG.HOME.mkdir(parents=True, exist_ok=True)
    tmp_cache = TG.HOME / "_test_dedup_index.json"
    try:
        idx = TG.build_dedup_index(cache_path=tmp_cache, force=True)

        # Verify ALL T17 files were strictly READ-ONLY
        for p in t17_files:
            assert _sha256(p) == before[p][0], f"{p} content was mutated!"
            assert p.stat().st_mtime_ns == before[p][1], f"{p} mtime changed!"

        # Verify inherited + T17 manifest counts
        assert idx.meta.get("t10_main_added", 0) == 72, f"missing T10 main: {idx.meta}"
        assert idx.meta.get("t12_main_added", 0) == 48, f"missing T12 main: {idx.meta}"
        assert idx.meta.get("t15_main_added", 0) == 48, f"missing T15 main: {idx.meta}"
        assert idx.meta.get("t17_main_added", 0) == 48, f"missing T17 main: {idx.meta}"
        assert idx.meta.get("t17_trial_added", 0) >= 1, f"missing T17 trial: {idx.meta}"

        # Catch actual T17 main games (both two_stage and natural)
        m17_main = json.loads((TG.T17_HOME / "main_manifest.json").read_text(encoding="utf-8"))
        for rec in (m17_main["manifest"][0], m17_main["manifest"][-1]):
            g_t17 = TG.rebuild_game_from_rec(rec)
            is_dup, _ = idx.has_game(g_t17)
            assert is_dup, f"T19 dedup FAILED to catch T17 main game {rec['id']}!"

        # Catch actual T17 trial game
        m17_trial = json.loads((TG.T17_HOME / "trial_manifest.json").read_text(encoding="utf-8"))
        g_t17_tr = TG.rebuild_game_from_rec(m17_trial["manifest"][0])
        is_dup_tr, _ = idx.has_game(g_t17_tr)
        assert is_dup_tr, f"T19 dedup FAILED to catch T17 trial game {m17_trial['manifest'][0]['id']}!"

        # Catch actual T15 main game
        m15 = json.loads((TG.T15_HOME / "main_manifest.json").read_text(encoding="utf-8"))
        g_t15 = TG.rebuild_game_from_rec(m15["manifest"][0])
        is_dup15, _ = idx.has_game(g_t15)
        assert is_dup15, f"T19 dedup FAILED to catch T15 game {m15['manifest'][0]['id']}!"

        # Card-rename / scaling twin invariance
        g1 = G.Game.lab("signal:seed=9723")
        g2 = G.Game.lab("signal:seed=9723+scale:3")
        g3 = G.Game.lab("signal:seed=9723+noise:0.0001:920007")
        assert TG.game_signature(g1) == TG.game_signature(g2)
        assert TG.game_signature(g1) != TG.game_signature(g3)
    finally:
        if tmp_cache.exists():
            tmp_cache.unlink()

    print("PASS: test_t17_readonly_dedup_ingestion (T17 untouched, catches T17/T15/T12/T10/twins)")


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


def test_clopper_pearson_ci_and_k1_k3_nonoverlap():
    """Verify exact Clopper-Pearson 95% CI against scipy.stats.binom and K1-K3 non-overlap at n=48."""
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
        verdicts_48.append(TR.verdict_k_binary(lo, hi, 0.0))
    assert verdicts_48[0] == "STAYS_IMMUNE"
    assert verdicts_48[1] == "UNDECIDED"
    assert verdicts_48[6] == "UNDECIDED"
    assert verdicts_48[7] == "RESTORES_SINGULARITY"
    print("PASS: test_clopper_pearson_ci_and_k1_k3_nonoverlap")


def test_exact_sign_test_and_k1q_k3q_verdicts():
    """Verify exact two-sided binomial sign test and every K1q-K3q verdict branch."""
    # Verify exact_sign_test_two_sided against direct binomial tail sums
    assert TR.exact_sign_test_two_sided(0, 0) == 1.0
    for n_pos in range(0, 15):
        for n_neg in range(0, 15):
            p = TR.exact_sign_test_two_sided(n_pos, n_neg)
            n = n_pos + n_neg
            if n == 0:
                assert p == 1.0
            else:
                exp = float(binomtest(n_pos, n, 0.5, alternative="two-sided").pvalue)
                assert abs(p - exp) < 1e-15
                k_min = min(n_pos, n_neg)
                manual = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k_min + 1)) / (1 << n))
                assert abs(p - manual) < 1e-14, f"mismatch at ({n_pos},{n_neg}): {p} vs {manual}"

    # Boundary & verdict checks for K1q-K3q:
    # (5, 0) -> p = 2 * 0.5^5 = 0.0625 >= 0.05 -> UNDECIDED
    p50 = TR.exact_sign_test_two_sided(5, 0)
    assert abs(p50 - 0.0625) < 1e-15
    assert TR.verdict_k_sign(5, 0, p50, 0.15, 0.0) == "UNDECIDED"

    # (6, 0) -> p = 2 * 0.5^6 = 0.03125 < 0.05 and n_pos >= 5 -> AMPLIFIES
    p60 = TR.exact_sign_test_two_sided(6, 0)
    assert abs(p60 - 0.03125) < 1e-15
    assert TR.verdict_k_sign(6, 0, p60, 0.15, 0.0) == "AMPLIFIES"
    assert TR.verdict_k_sign(6, 0, p60, 0.15, 0.19) == "AMPLIFIES"
    assert TR.verdict_k_sign(6, 0, p60, 0.15, 0.20) == "UNDECIDED"

    # (0, 6) -> p = 0.03125 < 0.05, but n_pos == 0 (not > n_neg) -> NO_AMPLIFICATION if max <= 0.025, else UNDECIDED
    p06 = TR.exact_sign_test_two_sided(0, 6)
    assert TR.verdict_k_sign(0, 6, p06, 0.020, 0.0) == "NO_AMPLIFICATION"
    assert TR.verdict_k_sign(0, 6, p06, 0.030, 0.0) == "UNDECIDED"

    # (7, 1) -> p = 2*(1+8)/256 = 0.0703125 -> UNDECIDED; (8, 1) -> p = 2*(1+9)/512 = 0.0390625 -> AMPLIFIES
    assert TR.verdict_k_sign(7, 1, TR.exact_sign_test_two_sided(7, 1), 0.15, 0.0) == "UNDECIDED"
    assert TR.verdict_k_sign(8, 1, TR.exact_sign_test_two_sided(8, 1), 0.15, 0.0) == "AMPLIFIES"

    # NO_AMPLIFICATION boundary: n_pos == 0 and max <= 0.025
    assert TR.verdict_k_sign(0, 0, 1.0, 0.025, 0.0) == "NO_AMPLIFICATION"
    assert TR.verdict_k_sign(0, 0, 1.0, 0.0250001, 0.0) == "UNDECIDED"
    assert TR.verdict_k_sign(0, 0, 1.0, 0.015, 0.20) == "UNDECIDED"
    assert TR.verdict_k_sign(1, 0, 1.0, 0.020, 0.0) == "UNDECIDED"

    print("PASS: test_exact_sign_test_and_k1q_k3q_verdicts")


def test_k4_verdicts_fisher_jaccard_and_seed_blocks():
    """Verify all K1-K3, K4 verdict branches, Fisher exact test, Jaccard overlap, and seed blocks."""
    # K1-K3 binary branches
    assert TR.verdict_k_binary(0.050, 0.250, 0.0) == "RESTORES_SINGULARITY"
    assert TR.verdict_k_binary(0.060, 0.280, 0.19) == "RESTORES_SINGULARITY"
    assert TR.verdict_k_binary(0.060, 0.280, 0.20) == "UNDECIDED"
    assert TR.verdict_k_binary(0.000, 0.074, 0.0) == "STAYS_IMMUNE"
    assert TR.verdict_k_binary(0.000, 0.099, 0.19) == "STAYS_IMMUNE"
    assert TR.verdict_k_binary(0.000, 0.099, 0.20) == "UNDECIDED"
    assert TR.verdict_k_binary(0.000, 0.100, 0.0) == "UNDECIDED"
    assert TR.verdict_k_binary(0.047, 0.252, 0.0) == "UNDECIDED"

    # K4 branches: MAJOR_DRIVER (> 0.03), NEGLIGIBLE_DRIVER (<= 0.01), UNDECIDED
    assert TR.verdict_k4(0.031, 0.090, 0.0, cov=0.97) == "MAJOR_DRIVER"
    assert TR.verdict_k4(0.030, 0.090, 0.0, cov=0.97) == "UNDECIDED"  # boundary 0.03 is not > 0.03
    assert TR.verdict_k4(0.031, 0.090, 0.20, cov=0.97) == "UNDECIDED"
    assert TR.verdict_k4(0.031, 0.090, 0.0, cov=0.94) == "UNDECIDED"
    assert TR.verdict_k4(0.000, 0.010, 0.0, cov=0.97) == "NEGLIGIBLE_DRIVER"  # boundary 0.01 IS <= 0.01
    assert TR.verdict_k4(0.001, 0.008, 0.19, cov=0.95) == "NEGLIGIBLE_DRIVER"
    assert TR.verdict_k4(0.001, 0.011, 0.0, cov=0.97) == "UNDECIDED"
    assert TR.verdict_k4(0.001, 0.008, 0.20, cov=0.97) == "UNDECIDED"
    assert TR.verdict_k4(0.015, 0.050, 0.0, cov=0.97) == "UNDECIDED"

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
    assert abs(ct["rate_given_tie"] - 8 / 28) < 1e-12
    assert ct["rate_given_notie"] == 0.0

    # Jaccard overlap tests
    j_same = TR.jaccard_overlap({"a", "b", "c"}, {"a", "b", "c"}, 48)
    assert j_same["jaccard"] == 1.0 and j_same["exact_agree"] == 48
    j_part = TR.jaccard_overlap({"a", "b", "c"}, {"b", "c", "d"}, 48)
    assert abs(j_part["jaccard"] - 0.5) < 1e-12 and j_part["exact_agree"] == 46
    assert j_part["both"] == ["b", "c"] and j_part["only_a"] == ["a"] and j_part["only_b"] == ["d"]
    j_empty = TR.jaccard_overlap(set(), set(), 48)
    assert math.isnan(j_empty["jaccard"]) and j_empty["exact_agree"] == 48

    # Raw float64 preservation check in fmt_ci (no premature 6-dp rounding)
    v = [0.093385032137889] * 12
    ci = TR.fmt_ci(v)
    assert abs(ci["med"] - 0.093385032137889) < 1e-15
    assert abs(ci["hi"] - 0.093385032137889) < 1e-15

    # Seed blocks strictly match topics/theory/used-games.md
    assert (TG.TEST_START, TG.TEST_END) == (983_000, 983_899)
    assert (TG.TRIAL_START, TG.TRIAL_END) == (983_900, 983_999)
    assert TG.TEST_END < TG.TRIAL_START
    assert TG.TEST_START > 982_999
    assert TG.TRIAL_END < 984_000
    print("PASS: test_k4_verdicts_fisher_jaccard_and_seed_blocks")


def main():
    test_all_9_arms_ablation_rules_and_scale_invariance()
    test_pass1_r0_tie_flags_identical_across_all_4_rules()
    test_t17_readonly_dedup_ingestion()
    test_exact_binomial_median_ci_coverage()
    test_clopper_pearson_ci_and_k1_k3_nonoverlap()
    test_exact_sign_test_and_k1q_k3q_verdicts()
    test_k4_verdicts_fisher_jaccard_and_seed_blocks()
    print("ALL T19 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
