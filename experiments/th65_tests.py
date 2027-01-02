"""Mandatory unit tests for Topic T65 (code/rust_mc_cfr-lab/experiments/th65_tests.py).

Verifies all 5 mandatory checks from topics/theory/batch-26/T65.md:
  1. Exact P_chance product matches full-game root-to-H_pub chance reach to <= 1e-14.
  2. Exact w_R matches full-game joint reach under N to <= 1e-14.
  3. Exact nash_conv parity vs lab (t75_solve.exe score) to <= 1e-12.
  4. Fixed-point test (N = pi*, Critic B3 fix):
     - interior-smoothed (1 - 1e-4) * pi* + 1e-4 * uniform: nc(pi^R) <= 2e-3 * span
     - pure pi*: report exact residual and max_gap
  5. Disjoint 8/8 R1-R5 partition check over {False, True}^3.
"""

from __future__ import annotations

import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import numpy as np
import th65_run as T


def test_disjoint_partition() -> None:
    print("[Test 5] Disjoint 8/8 R1-R5 partition over {False, True}^3")
    seen = {}
    counts = {f"R{i}": 0 for i in range(1, 6)}
    for d, l, r in itertools.product((False, True), repeat=3):
        code = T.partition_r1_r5(d, l, r)
        assert code in counts, f"Invalid code {code}"
        seen[(d, l, r)] = code
        counts[code] += 1
        print(f"  D={str(d):5s} L={str(l):5s} R={str(r):5s} -> {code}")
    assert len(seen) == 8
    assert sum(counts.values()) == 8
    assert all(v >= 1 for v in counts.values()), f"Empty partition bucket: {counts}"
    print(f"  PASS: 8/8 disjoint partition, counts={counts}")


def test_game_invariants(gm: dict) -> None:
    seed = gm["seed"]
    tpath = Path(gm["tree_path"])
    duel = T.Duel4(tpath)
    gdir = T.HOME / "games" / str(seed)
    N_flat = np.fromfile(gdir / "N.f64", dtype="<f8")
    star_flat = np.fromfile(gdir / "exact-ne.f64", dtype="<f8")

    print(f"\n=== Testing trial game seed={seed} ===")

    # Check edge parity vs t29_views header
    head = subprocess.run([str(T.VIEWS_EXE), T.game_name(seed)], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    m_edge = re.search(r"edge:\s*([0-9.eE+-]+)", head)
    if m_edge:
        views_edge = float(m_edge.group(1))
        edge_diff = abs(duel.edge - views_edge)
        print(f"  [Extra] edge parity: tree={duel.edge:.15f}, views={views_edge:.15f}, diff={edge_diff:.2e}")
        assert edge_diff <= 1e-12, f"Edge mismatch: {edge_diff}"

    # Check strictly interior rough policy N
    min_bound = 1.0 / (2.0 * (gm["t_rough"] + 1))
    min_n = float(N_flat.min())
    print(f"  [Extra] rough N interiority: min={min_n:.6f}, bound={min_bound:.6f}, t_rough={gm['t_rough']}, nc_N/even={gm['nc_N_over_even']:.4f}")
    assert min_n >= min_bound - 1e-15, f"N violates lower bound: {min_n} < {min_bound}"
    assert 0.10 <= gm["nc_N_over_even"] <= 0.40
    assert gm["edge"] >= 0.25
    assert gm["even_error"] >= 0.05 * duel.span
    assert gm["nc_last_1000"] > 1e-4 * duel.span
    assert gm["nc_star"] <= 1e-6 * duel.span
    assert gm["stage12_tv_max"] >= 0.05

    # Test 1: Exact P_chance product matches full-game root-to-H_pub chance reach to <= 1e-14
    max_chance_diff = 0.0
    # Compute full-game root-to-H_pub chance reach directly via tree walk
    n_hpub = len(duel.all_hpub)
    walk_chance = np.zeros((n_hpub, T.TYPES, T.TYPES), dtype=np.float64)
    for d in range(T.TYPES * T.TYPES):
        t0, t1 = divmod(d, T.TYPES)
        n_s1 = int(duel.child[d])
        for a0_1 in range(T.ACTIONS):
            m1 = int(duel.child[duel.first[n_s1] + a0_1])
            for a1_1 in range(T.ACTIONS):
                c1 = int(duel.child[duel.first[m1] + a1_1])
                for k1, z1 in enumerate(T.NEXT_LEVELS[T.START_LEVEL]):
                    p1 = float(duel.chance[duel.first[c1] + k1])
                    n_s2 = int(duel.child[duel.first[c1] + k1])
                    for a0_2 in range(T.ACTIONS):
                        m2 = int(duel.child[duel.first[n_s2] + a0_2])
                        for a1_2 in range(T.ACTIONS):
                            c2 = int(duel.child[duel.first[m2] + a1_2])
                            for k2 in range(len(T.NEXT_LEVELS[z1])):
                                p2 = float(duel.chance[duel.first[c2] + k2])
                                idx = duel.hpub_index[(a0_1, a1_1, k1, a0_2, a1_2, k2)]
                                walk_chance[idx, t0, t1] = p1 * p2
    max_chance_diff = float(np.abs(walk_chance - duel.P_chance_hpub).max())
    print(f"  [Test 1] P_chance parity: max_diff={max_chance_diff:.2e}")
    assert max_chance_diff <= 1e-14, f"P_chance mismatch: {max_chance_diff}"

    # Test 2: Exact w_R matches full-game joint reach under N to <= 1e-14
    st_N = duel.unpack_strat(N_flat)
    max_wr_diff = 0.0
    for p in (0, 1):
        w_sec, _ = T.build_beliefs(duel, st_N, None, "R", p)
        for idx in range(n_hpub):
            joint = duel.full_reach_prob(N_flat, idx)
            s = float(joint.sum())
            assert s >= T.EPS_FALLBACK, f"Unexpected fallback under interior N at H_pub {idx}"
            joint_norm = joint / s
            diff = float(np.abs(w_sec[idx] - joint_norm).max())
            if diff > max_wr_diff:
                max_wr_diff = diff
    print(f"  [Test 2] w_R parity vs full-game joint reach under N: max_diff={max_wr_diff:.2e}")
    assert max_wr_diff <= 1e-14, f"w_R mismatch: {max_wr_diff}"

    # Test 3: Exact nash_conv parity vs lab Evaluator to <= 1e-12
    max_nc_diff = 0.0
    tmp_strat = T.HOME / "tmp_test_strat.f64"
    for label, strat in (("uniform", duel.even_strat()), ("N", N_flat), ("exact_ne", star_flat)):
        py_nc = duel.nash_conv(strat)
        strat.astype("<f8").tofile(tmp_strat)
        lab_nc = T.score_with_lab(tpath, tmp_strat)
        diff = abs(py_nc - lab_nc)
        max_nc_diff = max(max_nc_diff, diff)
        print(f"  [Test 3] nash_conv ({label:8s}): py={py_nc:.12f}, lab={lab_nc:.12f}, diff={diff:.2e}")
    assert max_nc_diff <= 1e-12, f"nash_conv mismatch: {max_nc_diff}"

    # Test 4: Fixed-point test (N = pi*, Critic B3 fix)
    # (a) Interior-smoothed pi* = (1 - 1e-4) * pi* + 1e-4 * uniform
    eps = 1e-4
    smooth_star = (1.0 - eps) * star_flat + eps * duel.even_strat()
    res_smooth = T.solve_arm(duel, smooth_star, None, "R", tau_rel=T.TAU_REL, gap_rel=T.GAP_REL, max_iters=8000)
    nc_smooth = res_smooth["nc"]
    thresh = 2e-3 * duel.span
    print(
        f"  [Test 4a] Fixed-point R on smoothed pi* (eps=1e-4): "
        f"nc={nc_smooth:.6e} ({nc_smooth/duel.span:.6e}*span, thresh=2e-3*span={thresh:.6e}), "
        f"missed={res_smooth['n_missed_gap']}/{res_smooth['n_subgames']}, max_gap_rel={res_smooth['max_gap_rel']:.2e}, "
        f"{res_smooth['wall_s']:.2f}s"
    )
    assert nc_smooth <= thresh, f"Smoothed fixed-point failed: {nc_smooth} > {thresh}"

    # (b) Pure pi* (report exact residual and max_gap)
    res_pure = T.solve_arm(duel, star_flat, None, "R", tau_rel=T.TAU_REL, gap_rel=T.GAP_REL, max_iters=8000)
    nc_pure = res_pure["nc"]
    print(
        f"  [Test 4b] Fixed-point R on PURE pi*: "
        f"nc={nc_pure:.6e} ({nc_pure/duel.span:.6e}*span), "
        f"missed={res_pure['n_missed_gap']}/{res_pure['n_subgames']}, max_gap_rel={res_pure['max_gap_rel']:.2e}, "
        f"{res_pure['wall_s']:.2f}s"
    )


def main() -> None:
    manifest_path = T.HOME / "selected-trial.json"
    if not manifest_path.exists():
        sys.exit(f"Missing {manifest_path}; run `th65_run.py select --mode trial` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_disjoint_partition()
    for gm in manifest["games"]:
        test_game_invariants(gm)
    print("\nALL MANDATORY T65 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
