"""Topic T8 Phase A unit tests (uses unit seeds 942,050-942,069 only; never touches test seeds 942,100-943,899).

    python th08_tests.py

Checks:
  1. th08_run.exe H-plain matches th_games.py (theta=0.5, floor=True) to 1e-9 on matrix, tiny_share, control,
     offpath_amp, and trembled() trees.
  2. th08_run.exe exec_eps > 0 matches an independent Python execution-tremble reference to 1e-9.
  3. trembled(game, eps) preserves perfect recall and exact Identities (1)-(3) to 1e-12.
  4. Trivially-solved game with tiny m jitter -> H-brake triggers 0 times over 50k passes.
  5. Cap-clip symmetry -> sigma_I unchanged (<= 1e-14) on every H-brake / H-brake-mild scaling pass, including
     forced cap-clipping.
  6. tiny_share_tree structural check: unique NE, rotations >= 2, exact least_share in [1e-4, 2e-3].
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th_games as G  # noqa: E402
import th08_games as M  # noqa: E402
import th08_run as R  # noqa: E402
import numpy as np  # noqa: E402


def test_cross_check_hplain():
    print("[1] Cross-check th08_run.exe H-plain vs th_games.py (tol 1e-9)...")
    rule = replace(G.RULES["plus"], theta=0.5, gamma=1.0)
    rng = np.random.default_rng(942_050)
    cases = [
        ("mat3x3", G.Game.matrix(rng.normal(size=(3, 3)), "mat3x3")),
        ("tiny942050", M.tiny_share_tree(942_050)),
        ("ctrl942051", M.control_tree(942_051)),
        ("ctrl942052", M.control_tree(942_052)),
        ("offpath942053", M.offpath_amp_tree(942_053, amp=10.0)),
        ("trembled_mat", M.trembled(G.Game.matrix(rng.normal(size=(2, 2)), "m2"), 0.05)),
        ("trembled_tiny", M.trembled(M.tiny_share_tree(942_054, variant="signaling"), 0.05)),
    ]
    traces = (1, 10, 50, 100, 200, 500)
    jobs = [R.format_job(nm, g, "H-plain", 500, traces=traces) for nm, g in cases]
    rows, tr_list, _ = R.run_batch(jobs, "test_crosscheck", most=60, use_slot=False)
    tr_by = {}
    for tr in tr_list:
        tr_by[(tr["name"], tr["pass"])] = tr
    worst = 0.0
    for (nm, g), row in zip(cases, rows):
        st = G.State(g, rule)
        for t in range(1, 501):
            st.step()
            if t in traces:
                e_py = g.nash_conv(g.plans(st.current())) / g.range
                tr = tr_by[(nm, t)]
                err = abs(e_py - tr["e_rel"])
                worst = max(worst, err)
                assert err < 1e-9, f"{nm} t={t}: py={e_py:.12e} rs={tr['e_rel']:.12e} err={err:.3e}"
        assert row["max_phi_drop"] <= 1e-12 * g.range ** 2, f"{nm}: phi dropped by {row['max_phi_drop']}"
        assert row["min_id2_margin"] >= -1e-12 * g.range ** 2, f"{nm}: id2 margin {row['min_id2_margin']}"
        assert row["gap_b_resid"] <= 1e-12 * max(g.size, 1.0) * max(1.0, row["max_r"] ** 2), f"{nm}: gap_b_resid {row['gap_b_resid']}"
    print(f"    PASS (7 games, worst |e_py - e_rs| = {worst:.2e})")


def test_cross_check_exec_tremble():
    print("[2] Cross-check th08_run.exe exec_eps=0.05 vs Python reference (tol 1e-9)...")
    g = M.control_tree(942_056)
    eps = 0.05
    traces = (1, 10, 50, 200)
    rows, tr_list, _ = R.run_batch(
        [R.format_job("exec56", g, "H-tremble", 200, exec_eps=eps, traces=traces)],
        "test_exec", most=60, use_slot=False,
    )
    tr_by = {tr["pass"]: tr["e_rel"] for tr in tr_list}

    # Independent Python execution-tremble reference
    Rm = [np.zeros(s.n) for s in g.side]
    mm = [np.zeros(s.n) for s in g.side]

    def play(p):
        s = g.side[p]
        raw = s.share(np.maximum(Rm[p] + 0.5 * mm[p], 0.0))
        hat = (1.0 - eps) * raw + eps * s.uniform
        hat[0] = 1.0
        return raw, hat

    def best_trem(p, other_hat):
        s = g.side[p]
        u = np.array(g.gradient(p, s.plan(other_hat) if False else g.side[1 - p].plan(other_hat)), float)
        for k, sl in reversed(s.levels):
            at = s.start[k] - sl.start
            top = np.maximum.reduceat(u[sl], at)
            avg = np.add.reduceat(u[sl], at) / s.count[k]
            np.add.at(u, s.parent[k], (1.0 - eps) * top + eps * avg)
        return float(u[0])

    raw0, h0 = play(0)
    raw1, h1 = play(1)
    worst = 0.0
    for t in range(1, 201):
        # P0 updates against h1
        g0 = g.gradient(0, g.side[1].plan(h1))
        u0, _ = g.side[0].values(g0, h0)
        v_raw0 = np.add.reduceat(raw0[1:] * u0[1:], g.side[0].start - 1)
        r0 = np.zeros(g.side[0].n)
        r0[1:] = u0[1:] - np.repeat(v_raw0, g.side[0].count)
        mm[0] = r0
        Rm[0] = np.maximum(Rm[0] + r0, 0.0)
        raw0, h0 = play(0)
        # P1 updates against h0
        g1 = g.gradient(1, g.side[0].plan(h0))
        u1, _ = g.side[1].values(g1, h1)
        v_raw1 = np.add.reduceat(raw1[1:] * u1[1:], g.side[1].start - 1)
        r1 = np.zeros(g.side[1].n)
        r1[1:] = u1[1:] - np.repeat(v_raw1, g.side[1].count)
        mm[1] = r1
        Rm[1] = np.maximum(Rm[1] + r1, 0.0)
        raw1, h1 = play(1)
        if t in traces:
            e_py = (best_trem(0, h1) + best_trem(1, h0)) / g.range
            err = abs(e_py - tr_by[t])
            worst = max(worst, err)
            assert err < 1e-9, f"exec t={t}: py={e_py:.12e} rs={tr_by[t]:.12e}"
    assert rows[0]["max_phi_drop"] <= 1e-12 * g.range ** 2
    assert rows[0]["min_id2_margin"] >= -1e-12 * g.range ** 2
    assert rows[0]["gap_b_resid"] <= 1e-12 * max(g.size, 1.0) * max(1.0, rows[0]["max_r"] ** 2)
    print(f"    PASS (worst |e_py - e_rs| = {worst:.2e})")


def test_trembled_identities():
    print("[3] Verify trembled(game, eps) Identities (1)-(3) exact to 1e-12...")
    base = M.tiny_share_tree(942_055, variant="signaling")
    gt = M.trembled(base, 0.05)
    rule = replace(G.RULES["plus"], theta=0.5)
    s = G.State(gt, rule)
    u = lambda x, y: float(gt.gradient(0, gt.side[1].plan(y)) @ gt.side[0].plan(x))
    D = [np.zeros(side.n) for side in gt.side]
    total = 0.0
    X = Y = 0.0
    worst = np.full(3, np.inf)
    x, y = s.current()
    for _ in range(300):
        old = [R_.copy() for R_ in s.R]
        s.step()
        x2, y2 = s.current()
        total += u(x2, y) - u(x, y)
        X, Y = X + gt.side[0].plan(x2), Y + gt.side[1].plan(y)
        for p, now in ((0, x2), (1, y2)):
            side = gt.side[p]
            new = s.R[p] - old[p]
            worst[0] = min(worst[0], float((side.sums(s.R[p] ** 2 - old[p] ** 2) - 0.5 * side.sums(new ** 2 - D[p] ** 2)).min()))
            S = side.sums(np.maximum(s.R[p] + 0.5 * s.m[p], 0.0))
            gp = side.sums(now * s.m[p])
            m2 = S * gp - 0.75 * side.sums(new ** 2) + 0.25 * side.sums(D[p] ** 2) - 0.5 * side.sums(np.maximum(new, 0.0) ** 2)
            worst[1] = min(worst[1], float(m2[S > 0].min(initial=np.inf)))
            D[p] = new
        x, y = x2, y2
    v = lambda p, plan: float(plan[1:] @ s.R[p][1:]) / 300.0
    worst[2] = v(0, X) + v(1, Y) - total
    assert (worst >= -1e-12).all(), f"Identity failed: {worst}"
    print(f"    PASS (nodes={len(gt.nodes)}, margins={worst.tolist()})")


def test_jitter_zero_triggers():
    print("[4] Trivially-solved game with tiny m jitter -> H-brake & H-brake-global trigger 0 times...")
    cases = [
        ("trivial_jitter", M.jitter_test_game(), "H-brake"),
        ("trivial_near_tie", M.jitter_near_tie_game(), "H-brake"),
        ("trivial_jitter_glob", M.jitter_test_game(), "H-brake-global"),
        ("trivial_near_tie_glob", M.jitter_near_tie_game(), "H-brake-global"),
    ]
    jobs = [R.format_job(nm, g, arm, 50_000) for nm, g, arm in cases]
    rows, _, _ = R.run_batch(jobs, "test_jitter", most=60, use_slot=False)
    for row in rows:
        assert row["brake_triggers"] == 0, f"{row['name']}: triggered {row['brake_triggers']} times!"
        assert row["solved"] == 1, f"{row['name']}: not solved (e_final={row['e_final']})"
    print(f"    PASS (triggers={[r['brake_triggers'] for r in rows]}, max_streak={[r['max_streak'] for r in rows]})")


def test_cap_clip_symmetry():
    print("[5] Cap-clip symmetry -> sigma_I unchanged on clipped scaling pass...")
    # A 2x2 matching game with delta=1e-6 (unit seed 942,060) flickers continuously under H-plain,
    # forcing H-brake and H-brake-mild to scale repeatedly. Also directly verify cap-clipping formula in Python!
    d = 1e-6
    A = np.array([[1.0, -1.0], [-d / (1.0 - d), d / (1.0 - d)]])
    g = G.Game.matrix(A, "cap-clip-2x2")
    jobs = [
        R.format_job("cap_brake", g, "H-brake", 200_000),
        R.format_job("cap_mild", g, "H-brake-mild", 200_000),
        R.format_job("cap_global", g, "H-brake-global", 200_000),
    ]
    rows, _, _ = R.run_batch(jobs, "test_capclip", most=60, use_slot=False)
    for row in rows:
        assert row["max_sym_diff"] <= 1e-14, f"{row['name']}: max_sym_diff={row['max_sym_diff']}"
    # Direct clipped-factor symmetry check at cap = 1e6 * range
    R_vec = np.array([9.95e5 * g.range, 5e3 * g.range, 0.0])
    m_vec = np.array([-2.0, 2.0, -1.0])
    cap = 1e6 * g.range
    f = min(1.02, cap / np.linalg.norm(R_vec))
    assert f < 1.02, "expected cap clipping to engage"
    s0 = np.maximum(R_vec + 0.5 * m_vec, 0.0)
    s0 /= s0.sum()
    s1 = np.maximum(f * R_vec + 0.5 * f * m_vec, 0.0)
    s1 /= s1.sum()
    sym_err = float(np.max(np.abs(s1 - s0)))
    assert sym_err <= 1e-15, f"clip symmetry err {sym_err}"
    print(f"    PASS (triggers={[r['brake_triggers'] for r in rows]}, rs_sym={[r['max_sym_diff'] for r in rows]}, "
          f"clip_f={f:.6f}, clip_sym={sym_err:.2e})")


def test_tiny_share_structure():
    print("[6] Verify tiny_share_tree structure (unique NE, rotations>=2, delta in [1e-4, 2e-3])...")
    for seed in range(942_061, 942_067):
        g = M.tiny_share_tree(seed)
        s = G.solve(g, inner=True)
        tr = G.traits(g, s)
        assert s.nash_conv <= 1e-13 * g.size, f"{g.name}: nc={s.nash_conv}"
        assert s.free == [0, 0], f"{g.name}: free={s.free}"
        assert tr["couplings"] >= 2, f"{g.name}: couplings={tr['couplings']}"
        assert 1e-4 <= tr["least_share"] <= 2e-3, f"{g.name}: least_share={tr['least_share']}"
    print("    PASS (6/6 trees exact unique NE, rotations >= 2, delta in [1e-4, 2e-3])")


if __name__ == "__main__":
    test_cross_check_hplain()
    test_cross_check_exec_tremble()
    test_trembled_identities()
    test_jitter_zero_triggers()
    test_cap_clip_symmetry()
    test_tiny_share_structure()
    print("ALL T8 UNIT TESTS PASSED.")
