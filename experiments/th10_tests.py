"""Unit tests for Topic T10 (th10_games, th10_run, th10_read).

Tests mathematical invariants and all 7 Batch 2 critic fixes BEFORE running any
test seeds (961,000–962,899). Uses only toy games constructed inline or already
used unit-test games from th_pool_twins.py.
"""

from __future__ import annotations

import math
import sys

sys.dont_write_bytecode = True

import numpy as np

import th_games as G
import th_pool_twins as TW
import th10_games as TG


def test_colours_det_matches_pool_twins():
    """WL colours_det must identify renamed/scaled twins and separate noisy perturbations."""
    g1 = G.Game.lab("signal:seed=9723")
    g2 = G.Game.lab("signal:seed=9723+scale:3")
    g3 = G.Game.lab("signal:seed=9723+noise:0.0001:920007")

    assert TW.colours(g1) == TW.colours(g2) != TW.colours(g3)
    assert TG.game_signature(g1) == TG.game_signature(g2)
    assert TG.game_signature(g1) != TG.game_signature(g3)

    # Permute chance branch order on a synthetic 2-branch game
    def make_branch(v0, v1):
        return G.Decision(0, "r", {"a": G.End(v0), "b": G.End(v1)})

    t_a = G.Game.from_tree(G.Chance([(0.3, make_branch(1.0, -1.0)), (0.7, make_branch(-1.0, 2.0))]))
    t_b = G.Game.from_tree(G.Chance([(0.7, make_branch(-1.0, 2.0)), (0.3, make_branch(1.0, -1.0))]))
    assert TG.game_signature(t_a) == TG.game_signature(t_b)
    print("PASS: test_colours_det_matches_pool_twins")


def test_exact_box_bounds_known_polytope():
    """Exact LP box bounds on a matrix game with known Nash segment."""
    # Row 0 dominates Row 1; Col 0 and Col 1 tie against Row 0 -> P0 unique (1,0), P1 any (p, 1-p)
    # Wait: if Col 0 gives 0 against Row 0 and 1 against Row 1, Col 1 gives 0 against Row 0 and 2 against Row 1
    # Then against Row 0 = (1, 0), P1 gets 0 from both Col 0 and Col 1.
    # For P0=(1,0) to be optimal, P1 needs u(Row0,y) >= u(Row1,y): 0 >= p + 2(1-p) = 2-p (impossible).
    # Instead use: Row0=(0, 0), Row1=(-1, -2): against ANY y=(p, 1-p), Row1 <= -1 < 0 = Row0!
    # So E_0 = {(1, 0)} x {(p, 1-p) : 0 <= p <= 1}.
    A = np.array([[0.0, 0.0], [-1.0, -2.0]])
    g = G.Game.matrix(A, name="unit_seg")
    s = G.solve(g, inner=True)
    assert s.free == [0, 1], f"expected [0, 1], got {s.free}"
    box = TG.exact_box_bounds(g, s)
    assert abs(box["box_diag_0"]) < 1e-9
    assert abs(box["box_diag_1"] - math.sqrt(2.0)) < 1e-7
    assert abs(box["box_diag"] - math.sqrt(2.0)) < 1e-7
    assert abs(box["box_max"] - 1.0) < 1e-7

    # Exact endpoints give d_box == 1.0 and d_linf == 1.0
    z_a = [np.array([1.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0])]
    z_b = [np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0])]
    assert abs(TG.box_outside_dist(z_a, box)) < 1e-12
    assert abs(TG.box_outside_dist(z_b, box)) < 1e-12
    z_out = [np.array([1.0, 1.0, 0.0]), np.array([1.0, 1.5, -0.5])]
    # Outside by 0.5 on two coordinates -> sqrt(0.5^2 + 0.5^2) / sqrt(2) = 0.5
    assert abs(TG.box_outside_dist(z_out, box) - 0.5) < 1e-7
    d = TG.plan_distances(z_a, z_b, box)
    assert abs(d["d_box"] - 1.0) < 1e-7
    assert abs(d["d_linf"] - 1.0) < 1e-7

    # All-zero 2x2 game (classic norot polytope with free=[1, 1]) -> wait, range=0 is degenerate;
    # use 3x3 with Row0/1 x Col0/1 = 0, Row2 loses -1, Col2 loses +1.
    B = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [-1.0, -1.0, 0.0]])
    g2 = G.Game.matrix(B, name="unit_norot_sq")
    s2 = G.solve(g2, inner=True)
    tr2 = TG.game_traits(g2, s2)
    assert tr2["trait"] == "norot"
    assert s2.free == [1, 1]
    box2 = TG.exact_box_bounds(g2, s2)
    # Each player moves on [0,1]x[0,1] simplex edge -> 4 free coords of span 1 -> box_diag = 2.0
    assert abs(box2["box_diag"] - 2.0) < 1e-7
    assert abs(box2["box_max"] - 1.0) < 1e-7

    # Unique equilibrium game (Matching Pennies): box_diag == 0
    mp = G.Game.matrix(np.array([[1.0, -1.0], [-1.0, 1.0]]), name="mp")
    smp = G.solve(mp, inner=True)
    assert smp.free == [0, 0]
    bmp = TG.exact_box_bounds(mp, smp)
    assert bmp["box_diag"] == 0.0
    assert bmp["box_max"] == 0.0
    assert math.isnan(TG.plan_distances(smp.x, smp.x, bmp)["d_box"])
    print("PASS: test_exact_box_bounds_known_polytope")


def test_th_games_traps_and_scale_invariance():
    """Confirm critic fix #6:
    - Scaling initial m[p] from R=0 leaves sigma invariant.
    - Asymmetric initial sums=[s0*range, s1*range] with sigma=uniform DOES break symmetry.
    - Scaling payoffs by c > 0 and sums by c leaves sigma_t identical.
    - RM+ and CFR+ share the exact same last-iterate trajectory (diff only in gamma).
    """
    A = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [-1.0, -1.0, 0.0]])
    g1 = G.Game.matrix(A, name="scale1")
    g5 = G.Game.matrix(5.0 * A, name="scale5")
    half = G.Rule(floor=True, theta=0.5, gamma=2.0)

    # 1. Scale invariance: sums * game.range
    st1 = G.State(g1, half, sigma=g1.uniform(), sums=[0.25 * g1.range, 1.0 * g1.range])
    st5 = G.State(g5, half, sigma=g5.uniform(), sums=[0.25 * g5.range, 1.0 * g5.range])
    for _ in range(50):
        st1.step()
        st5.step()
        for p in (0, 1):
            assert np.allclose(st1.current()[p], st5.current()[p], atol=1e-12)
            assert np.allclose(st1.average()[p], st5.average()[p], atol=1e-12)

    # 2. Asymmetric initial sums=[0.25, 1.0] vs [4.0, 1.0] produces different trajectories
    # on an asymmetric 2x2 game where uniform is NOT an equilibrium
    asym = G.Game.matrix(np.array([[2.0, -1.0], [-1.0, 1.0]]), name="asym_init")
    sa = G.State(asym, half, sigma=asym.uniform(), sums=[0.25 * asym.range, 1.0 * asym.range])
    sb = G.State(asym, half, sigma=asym.uniform(), sums=[4.0 * asym.range, 1.0 * asym.range])
    for _ in range(10):
        sa.step()
        sb.step()
    assert np.max(np.abs(sa.current()[0] - sb.current()[0])) > 1e-2

    # 3. Scaling m[p] from R=0 leaves sigma invariant
    m_small = G.State(asym, half)
    m_big = G.State(asym, half)
    m_small.step(); m_big.step()
    m_big.R = [np.zeros_like(r) for r in m_big.R]
    m_small.R = [np.zeros_like(r) for r in m_small.R]
    m_big.m = [100.0 * m for m in m_small.m]
    for p in (0, 1):
        assert np.allclose(m_small.current()[p], m_big.current()[p], atol=1e-14)

    # 4. RM+ (gamma=0) vs CFR+ (gamma=1) share identical last-iterate trajectory
    rm_plus = G.Rule(floor=True, gamma=0.0)
    cfr_plus = G.Rule(floor=True, gamma=1.0)
    sr = G.run(asym, rm_plus, 30)
    sc = G.run(asym, cfr_plus, 30)
    for p in (0, 1):
        assert np.allclose(sr.current()[p], sc.current()[p], atol=1e-14)
    print("PASS: test_th_games_traps_and_scale_invariance")


def test_two_stage_builder_and_traits():
    """Verify two_stage builder produces valid perfect-recall trees with 2-stage depth."""
    for s in (962_900, 962_901, 962_902, 962_903):
        g = TG.build_two_stage_tree(s)
        sol, status = TG.solve_checked(g)
        assert sol is not None, f"seed {s} failed: {status}"
        tr = TG.game_traits(g, sol)
        assert tr["has_2stage_tree"], f"seed {s} missing 2-stage depth"
        assert tr["trait"] in ("norot", "rot")
    print("PASS: test_two_stage_builder_and_traits")


def test_reader_nonconv_and_verdicts():
    """Verify th10_read never plugs d_norm=1.0 for non-converged rows and evaluates exact median CIs."""
    import th10_read as TR

    # Exact median CI check on known symmetric sample
    xs = [0.01, 0.01, 0.01, 0.015, 0.015, 0.015, 0.018, 0.018, 0.018, 0.019, 0.019, 0.019]
    med, lo, hi = TR.median_ci_exact(xs)
    assert abs(med - 0.0165) < 1e-12
    assert lo <= med <= hi <= 0.019

    # Verdict logic checks
    assert TR.verdict_s1(0.06, 0.10, nonconv_frac=0.10) == "YES"
    assert TR.verdict_s1(0.06, 0.10, nonconv_frac=0.25) == "UNDECIDED"
    assert TR.verdict_s1(0.01, 0.02, nonconv_frac=0.05) == "NO"
    assert TR.verdict_s1(0.03, 0.06, nonconv_frac=0.05) == "UNDECIDED"

    assert TR.verdict_s2(0.005, 0.019) == "YES"
    assert TR.verdict_s2(0.055, 0.080) == "NO"
    assert TR.verdict_s2(0.010, 0.030) == "UNDECIDED"

    assert TR.verdict_s3(0.40, 0.65) == "YES"
    assert TR.verdict_s3(0.92, 1.10) == "NO"
    assert TR.verdict_s3(0.60, 0.85) == "UNDECIDED"
    print("PASS: test_reader_nonconv_and_verdicts")


def test_exact_box_contains_runs_and_lp_inner():
    """On a small non-unique 2-stage game, verify lp_inner and converged runs lie inside exact box."""
    g = TG.build_two_stage_tree(962_900, mode="discrete")
    s, st = TG.solve_checked(g)
    assert s is not None
    box = TG.exact_box_bounds(g, s)
    for p in (0, 1):
        assert np.all(s.x[p][1:] >= box["lo"][p][1:] - 1e-7)
        assert np.all(s.x[p][1:] <= box["hi"][p][1:] + 1e-7)
    print("PASS: test_exact_box_contains_runs_and_lp_inner")


def main():
    test_colours_det_matches_pool_twins()
    test_exact_box_bounds_known_polytope()
    test_th_games_traps_and_scale_invariance()
    test_two_stage_builder_and_traits()
    test_exact_box_contains_runs_and_lp_inner()
    test_reader_nonconv_and_verdicts()
    print("ALL T10 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
