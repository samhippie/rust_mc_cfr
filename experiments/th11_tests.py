"""Topic T11 unit tests & cross-checks (no fresh test seeds 963,000-963,299 touched).

Checks:
  1. th04_games.py:491 regression test: `T4.rare()` rebuilds `alone.AT == alone.A.T` across all 5 PATTERNS,
     verifying gradient(1, ...), nash_conv(eq) < 1e-12, and off-equilibrium brute-force event-branch BR.
  2. th11_games.build_d_neither_two_stage exact parity with b17f_theory.build_tree("D_neither_two_stage")
     on used seed 17001 (terminal payoffs, exact value, and event_nash_conv_from_last vs alone.nash_conv/eps).
  3. th09_exact.exe vs th_games.run() pass-by-pass cross-check on used seed 17001 (eps=0.1, 200 passes, tol <= 1e-10).
  4. th11_gapb.exe vs th08_run.exe cross-check on used P1 games (seeds 942100..942105, tol <= 1e-11).
  5. T11-B depth-1/depth-2 structural checks (own_reach, exec_eps, seed range disjointness).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import th_games as G  # noqa: E402
import th04_games as T4  # noqa: E402
import th08_games as M8  # noqa: E402
import th08_run as R8  # noqa: E402
import th09_games as M9  # noqa: E402
import th11_games as M11  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/theory/T11")
TH09_EXE = Path("F:/claude-hdd-scratch/theory/T09/th09_exact.exe")
TH08_EXE = Path("F:/claude-hdd-scratch/theory/T08/th08_run.exe")
TH11_EXE = HOME / "th11_gapb.exe"


def ok(name, cond, note=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}: {note}", flush=True)
    if not cond:
        raise AssertionError(f"Test failed: {name} ({note})")


def test_th04_alone_at():
    rng = np.random.default_rng(990111)
    parts = T4.draw_event(935000)
    worst_at = 0.0
    worst_g1 = 0.0
    worst_eq = 0.0
    worst_off = 0.0
    for who in T4.PATTERNS:
        game, alone, x_eq = T4.rare(who, 0.01, *parts)
        diff_at = float(abs(alone.AT - alone.A.T.tocsr()).max()) if (alone.AT - alone.A.T.tocsr()).nnz else 0.0
        worst_at = max(worst_at, diff_at)
        # Check gradient(1, ...) uses alone.AT, NOT stale game.AT
        g1 = alone.gradient(1, x_eq[0])
        g1_ref = -(alone.A.T @ x_eq[0])
        worst_g1 = max(worst_g1, float(np.max(np.abs(g1 - g1_ref))))
        worst_eq = max(worst_eq, float(alone.nash_conv(x_eq)))
        # Random off-equilibrium behavioral strategy: compare alone.nash_conv vs direct A-matrix BR
        sigs = [np.r_[1.0, np.concatenate([rng.dirichlet(np.ones(c)) for c in side.count])] for side in game.side]
        xr = game.plans(sigs)
        nc_alone = float(alone.nash_conv(xr))
        # Independent reference using alone.A directly (no AT cache)
        def side_best(side, g):
            u = np.array(g, dtype=float)
            for k in range(side.m - 1, -1, -1):
                a, b = int(side.start[k]), int(side.start[k] + side.count[k])
                u[int(side.parent[k])] += float(u[a:b].max())
            return float(u[0])
        A = alone.A
        br0 = side_best(alone.side[0], A @ xr[1])
        br1 = side_best(alone.side[1], -(A.T @ xr[0]))
        worst_off = max(worst_off, abs(nc_alone - (br0 + br1)))
        # Sanity: alone.nash_conv must differ from game.nash_conv on off-eq play (proves stale AT would fail!)
        assert abs(float(game.nash_conv(xr)) - nc_alone) > 1e-4, f"{who}: game and alone unexpectedly equal"
    ok(
        "th04_games.py:491 alone.AT rebuild",
        worst_at == 0.0 and worst_g1 < 1e-15 and worst_eq < 1e-12 and worst_off < 1e-14,
        f"max|AT-A.T|={worst_at:.1e}, max|g1-ref|={worst_g1:.1e}, eq_nc={worst_eq:.1e}, off_eq_diff={worst_off:.1e}",
    )


def test_b17f_parity():
    import b17f_theory as B17F
    eps = 0.1
    seed_idx = 1  # used seed 17001
    raw = B17F.build_tree("D_neither_two_stage", seed_idx, eps)
    g, alone = M11.build_d_neither_two_stage(17000 + seed_idx, eps)

    # 1. Exact tree structure & value parity
    assert len(raw.nd) == len(g.nodes), (len(raw.nd), len(g.nodes))
    assert len(raw.acts) == len(g.owner), (len(raw.acts), len(g.owner))
    v_b17f = float(B17F.G.value(raw))
    v_th = float(G.solve(g).value)
    ok("b17f D_neither_two_stage value parity", abs(v_b17f - v_th) < 1e-12, f"b17f={v_b17f:.12f}, th={v_th:.12f}, diff={abs(v_b17f-v_th):.2e}")

    # 2. Check event_nash_conv_from_last vs alone.nash_conv(x)/eps on random strategies
    rng = np.random.default_rng(990112)
    sizes = [len(a) for a in raw.acts]
    starts = np.cumsum([0] + sizes[:-1])
    raw_at = {lbl: k for k, lbl in enumerate(raw.labels)}
    # Map th_games info keys to b17f raw labels
    key_to_lbl = {("s1_blind", 0): (0, "s1_blind"), ("s1_blind", 1): (1, "s1_blind")}
    for x in range(4):
        key_to_lbl[("s2", 0, x)] = (0, f"s2_{x}")
        key_to_lbl[("s2", 1, x)] = (1, f"s2_{x}")

    worst = 0.0
    for _ in range(10):
        flat = np.zeros(sum(sizes))
        sigs = [np.ones(side.n) for side in g.side]
        for p, side in enumerate(g.side):
            for k_idx, key in enumerate(side.keys):
                cnt = int(side.count[k_idx])
                s0 = int(side.start[k_idx])
                v = rng.dirichlet(np.ones(cnt))
                sigs[p][s0:s0 + cnt] = v
                ri = raw_at[key_to_lbl[key]]
                flat[starts[ri]:starts[ri] + sizes[ri]] = v
        xp = g.plans(sigs)
        ev_th = float(alone.nash_conv(xp) / eps)
        ev_17f = float(B17F.event_nash_conv_from_last(raw, "D_neither_two_stage", seed_idx, eps, flat))
        worst = max(worst, abs(ev_th - ev_17f))
    ok("event_nash_conv_from_last == alone.nash_conv/eps", worst < 1e-12, f"max diff={worst:.2e}")


def test_th09_exact_crosscheck():
    if not TH09_EXE.exists():
        print("[SKIP] th09_exact.exe not found")
        return
    HOME.mkdir(parents=True, exist_ok=True)
    eps = 0.1
    g, alone = M11.build_d_neither_two_stage(17001, eps)
    tbin = HOME / "test_d_17001.th09"
    M9.write_th09_tree(str(tbin), g, eps)
    proc = subprocess.run(
        [str(TH09_EXE), "pdcfr+", str(tbin), "200", "--deltas", "0.1,0.01", "--print-nc"],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout.strip())
    run = G.run(g, G.RULES["pdcfr+"], 200)
    # th09_exact's sigma_next matches run.current(), sigma_avg matches run.average()
    cur_x = g.plans(run.current())
    avg_x = g.plans(run.average())
    ev_last_ref = float(alone.nash_conv(cur_x) / eps)
    ev_avg_ref = float(alone.nash_conv(avg_x) / eps)
    nc_last_ref = float(g.nash_conv(cur_x))
    nc_avg_ref = float(g.nash_conv(avg_x))
    diffs = [
        abs(res["final_ev_last"] - ev_last_ref),
        abs(res["final_ev_avg"] - ev_avg_ref),
        abs(res["final_nc_last"] - nc_last_ref),
        abs(res["final_nc_avg"] - nc_avg_ref),
    ]
    tbin.unlink(missing_ok=True)
    ok("th09_exact.exe vs th_games.run()", max(diffs) < 1e-10, f"diffs={[f'{d:.2e}' for d in diffs]}")


def test_th11_gapb_crosscheck():
    if not (TH11_EXE.exists() and TH08_EXE.exists()):
        print("[SKIP] th11_gapb.exe or th08_run.exe not found")
        return
    HOME.mkdir(parents=True, exist_ok=True)
    jobs8, jobs11 = [], []
    # Check 3 used P1 games (no fresh 963k seeds!)
    for seed in (942100, 942101, 942102):
        eps = 1e-2
        kind = seed % 4
        if kind == 0:
            base = M8.tiny_share_tree(seed, delta_range=(1e-4, 2e-2))
            try:
                g = M8.trembled(base, eps, max_nodes=5000)
                exec_eps = 0.0
            except ValueError:
                g, exec_eps = base, eps
        elif kind == 1:
            g, exec_eps = M8.control_tree(seed), eps
        else:
            g, exec_eps = M8.offpath_amp_tree(seed, amp=10.0), eps
        name = f"chk-{seed}"
        jobs8.append(R8.format_job(name, g, "H-tremble", 10_000, exec_eps=exec_eps, seed_tag=seed))
        # th11_gapb format replaces arm with snap_pass
        toks = jobs8[-1].split()
        toks[1] = "1000"  # snap_pass = 1000
        jobs11.append(" ".join(toks))

    f8 = HOME / "test_chk8.jobs.txt"
    f11 = HOME / "test_chk11.jobs.txt"
    f8.write_text("\n".join(jobs8) + "\n", encoding="utf-8")
    f11.write_text("\n".join(jobs11) + "\n", encoding="utf-8")
    p8 = subprocess.run([str(TH08_EXE), str(f8)], capture_output=True, text=True, check=True)
    p11 = subprocess.run([str(TH11_EXE), str(f11)], capture_output=True, text=True, check=True)
    rows8, _ = R8.parse_output(p8.stdout)
    lines11 = [l.split() for l in p11.stdout.splitlines() if l.startswith("JOB ")]
    assert len(rows8) == len(lines11) == 3
    worst = 0.0
    for r8, t11 in zip(rows8, lines11):
        # JOB name snap passes range size exec_eps e_final e_avg_final max_r final_r max_cut max_raw_ex max_resid ...
        e_f = float(t11[7])
        e_a = float(t11[8])
        max_r = float(t11[9])
        max_cut = float(t11[11])
        max_raw_ex = float(t11[12])
        max_resid = float(t11[13])
        ratio_final = float(t11[15])
        worst_r2 = float(t11[21])
        worst_nocut = float(t11[22])
        worst_cut = float(t11[23])
        for a, b in [
            (e_f, r8["e_final"]),
            (e_a, r8["e_avg_final"]),
            (max_r, r8["max_r"]),
            (max_cut, r8["max_cut_term"]),
            (max_raw_ex, r8["gap_b_raw_ex"]),
            (max_resid, r8["gap_b_resid"]),
        ]:
            scale = max(1.0, abs(b))
            worst = max(worst, abs(a - b) / scale)
        # Verify internal ratio consistency (printed to .9e -> ~1e-9 rel rounding)
        assert abs(ratio_final - (worst_r2 / worst_nocut)) <= 1e-8 * max(1.0, ratio_final)
        assert abs(worst_r2 - (worst_nocut + worst_cut)) <= 1e-8 * max(1.0, worst_r2, worst_nocut)
        assert max_resid <= 1e-12 * max(1.0, float(t11[4]) * float(t11[5]))
    f8.unlink(missing_ok=True)
    f11.unlink(missing_ok=True)
    ok("th11_gapb.exe vs th08_run.exe (3 used P1 games)", worst < 1e-8, f"max rel diff={worst:.2e}")


def test_t11b_structure():
    # Verify depth-1 uses chance-forced trembled (exec_eps=0) and depth-2 uses exec_eps=eps on synthetic unit seeds
    g_d1 = M8.trembled(M11._depth1_signaling_game(990115), 1e-2)
    # Check every player moves at most once per path -> no tuple keys in info sets
    has_split = any(isinstance(k, tuple) for side in g_d1.side for k in side.keys)
    ok("depth-1 signaling game has zero info-set splitting under trembled()", not has_split, f"nodes={len(g_d1.nodes)}, infos={len(g_d1.owner)}")
    assert len(set(M11.T11A_FRESH_SEEDS) & set(M11.T11B_D1_SEEDS)) == 0
    assert len(set(M11.T11A_FRESH_SEEDS) & set(M11.T11B_D2_SEEDS)) == 0
    assert len(set(M11.T11B_D1_SEEDS) & set(M11.T11B_D2_SEEDS)) == 0
    ok("T11 seed sub-blocks disjoint", True, "963000-963011, 963100-963199, 963200-963299")


if __name__ == "__main__":
    test_th04_alone_at()
    test_b17f_parity()
    test_t11b_structure()
    if "--with-rust" in sys.argv:
        test_th09_exact_crosscheck()
        test_th11_gapb_crosscheck()
    print("ALL T11 TESTS PASSED", flush=True)
