"""Topic T27: Comprehensive unit tests for games, exact/sampled CLI, learner parity, and reader/verdicts.

Runs in two clean parts matching the two Python venvs:
  1. Lab/stats suite (C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
       python experiments/th27_tests.py lab
  2. PyTorch learner parity suite (C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe):
       python experiments/th27_tests.py torch

Uses only temporary synthetic seeds (outside 1,201,000-1,201,999, e.g. seed=424242) in tempfile.TemporaryDirectory().
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def test_delayed_ease_schedule() -> None:
    import th27_run as R27

    expected = {
        1: 0.10,
        150: 0.10,
        300: 0.10,
        301: 0.10 - 0.09 / 200.0,  # 0.09955
        400: 0.055,
        500: 0.01,
        501: 0.01,
        600: 0.01,
    }
    for t, want in expected.items():
        got = R27.delayed_ease_alpha(t)
        assert abs(got - want) <= 1e-15, f"t={t}: got {got}, want {want}"
    assert R27.delayed_ease_alpha(301) < R27.delayed_ease_alpha(300)
    assert R27.delayed_ease_alpha(499) > R27.delayed_ease_alpha(500)
    print("[PASS] delayed_ease_alpha exact schedule at t in {1, 300, 301, 400, 500, 600}")


def run_lab_tests() -> None:
    import numpy as np
    from scipy import stats
    import th_games as G
    import th27_games as G27
    import th27_run as R27
    import th27_read as RD27

    test_delayed_ease_schedule()

    # 1. Exact analytical M(q, q2) NE, value, range == 2.0 across all q and action flips
    for q in G27.Q_LEVELS:
        for q2 in (0.30, 0.37, 0.45):
            for p0 in (0, 1):
                for p1 in (0, 1):
                    M = G27.payoff_matrix(q, q2, p0, p1)
                    assert abs(float(M.max()) - 1.0) <= 1e-15
                    assert abs(float(M.min()) - (-1.0)) <= 1e-15
                    assert abs(float(M.max() - M.min()) - 2.0) <= 1e-15
                    x1 = np.array([q, 1.0 - q]) if p0 == 0 else np.array([1.0 - q, q])
                    x2 = np.array([q2, 1.0 - q2]) if p1 == 0 else np.array([1.0 - q2, q2])
                    v_p1 = M @ x2
                    v_p2 = x1 @ M
                    v_star = G27.analytical_ne_value(q, q2)
                    assert np.max(np.abs(v_p1 - v_star)) <= 1e-14, (q, q2, v_p1, v_star)
                    assert np.max(np.abs(v_p2 - v_star)) <= 1e-14, (q, q2, v_p2, v_star)
    print("[PASS] M(q, q2) analytical NE, value, min=-1, max=+1, range=2.0 across all q & flips")

    # 2. Exact LP verification, .tree export/load, and lab-cb01a5a.exe CLI on synthetic seed 424242
    bp = G27.draw_base_params(424242)
    assert all(G27.Q2_LO <= x <= G27.Q2_HI for x in bp["q2"])
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for q in G27.Q_LEVELS:
            g_th = G27.build_th_game(bp, q)
            lp = G27.verify_game_lp(g_th, bp, q)
            assert lp["lp_nash_conv"] <= 1e-14
            assert lp["rot"] == 4 and (lp["free0"], lp["free1"]) == (0, 0)
            assert abs(lp["p1_min_eq_share"] - q) <= 1e-12
            if q <= 0.20:
                assert abs(lp["least_share"] - q) <= 1e-12

            # Round-trip .tree export & load
            tp = tdir / f"{g_th.name}.tree"
            g_th.save(str(tp))
            g_re = G.Game.load(str(tp))
            assert len(g_re.nodes) == 29 and len(g_re.end_value) == 16
            sol_re = G.solve(g_re, inner=True)
            assert abs(sol_re.value - lp["lp_value"]) <= 1e-13

            # Verify t29 dict inputs & mapping round-trip
            t29d = G27.build_t29_dict(bp, q)
            assert len(t29d["inputs"]) == 8 and all(len(v) == 6 for v in t29d["inputs"])
            assert t29d["inputs"][0] == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            assert t29d["inputs"][7] == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            sol = G.solve(g_th, inner=True)
            pol_t29 = G27.map_th_sigma_to_t29(g_th, sol.sigma)
            sig_back = G27.map_t29_to_th_sigma(g_th, pol_t29)
            for p in (0, 1):
                assert np.max(np.abs(sig_back[p] - sol.sigma[p])) <= 1e-15

            # Dropped metrics check: exact NE has 0 dropped; zeroing rare action gives 1.0 rare dropped
            dm_eq = G27.dropped_metrics(g_th, sol, sol.sigma, bp)
            assert dm_eq["dropped_1e3"] == 0.0 and dm_eq["dropped_1e3_p1_rare"] == 0.0
            pol_zero = [list(row) for row in pol_t29]
            for s in range(4):
                ra = bp["perm0"][s]
                pol_zero[s][ra] = 0.0
                pol_zero[s][1 - ra] = 1.0
            dm_z = G27.dropped_metrics(g_th, sol, G27.map_t29_to_th_sigma(g_th, pol_zero), bp)
            assert dm_z["dropped_1e3_p1_rare"] == 1.0 and dm_z["dropped_1e3"] == 4.0 / 16.0

        # Verify lab-cb01a5a.exe CLI: info, exact (plus & pdcfr+/guess:cur:1:0.5), sampled (dcfr:2:0.5:1)
        tp02 = tdir / f"{G27.game_name(424242, 0.02)}.tree"
        spec02 = G27.tree_file_spec(tp02)
        info = G27.lab_info(spec02)
        assert info["nodes"] == 29 and info["terminals"] == 16 and info["payoff_range"] == 2.0

        out_ex = R27.lab_cmd(
            "run", "--games", spec02, "--algos", "plus,pdcfr+/guess:cur:1:0.5",
            "--est", "full", "--steps", "200", "--first", "1", "--points", "10", "--nc", "plain", "--jobs", "1",
        )
        rows_ex = R27.parse_csv_rows(out_ex)
        algos_seen = {r["rule"] for r in rows_ex}
        assert algos_seen == {"plus", "pdcfr+/guess:cur:1:0.5"}, algos_seen

        out_sa = R27.lab_cmd(
            "run", "--games", spec02, "--algos", "dcfr:2:0.5:1", "--est", "es+even:opp/predict",
            "--batch", "nodes:200", "--seeds", "111,112", "--touches", "5800", "--first", "5800",
            "--points", "1", "--at", "2900", "--nc", "plain", "--jobs", "1",
        )
        rows_sa = R27.parse_csv_rows(out_sa)
        assert len(rows_sa) == 4, len(rows_sa)
        assert all(float(r["nash_conv"]) > 0.0 for r in rows_sa)
        print("[PASS] exact LP verification, .tree round-trip, dropped_metrics, and lab-cb01a5a.exe CLI")

        # 3. Dedup filter test: main skips trial_manifest.json base_seed
        tm_path = tdir / "trial_manifest.json"
        G27.build_manifest("trial", tdir / "trial", tm_path, n_bases=1, seed_start=424242, seed_max=424250)
        mm_path = tdir / "main_manifest.json"
        mm = G27.build_manifest(
            "main", tdir / "main", mm_path, trial_manifest=tm_path,
            n_bases=1, seed_start=424242, seed_max=424250,
        )
        assert mm["dup_skipped"] == 1
        assert mm["bases"][0]["base_seed"] == 424243
        print("[PASS] DedupFilter skips trial_manifest.json base_seed/base_hash cleanly")

    # 4. OLS log-log slope exact recovery
    qs = np.array([0.50, 0.20, 0.10, 0.05, 0.02])
    for true_beta in (2.0, 1.0, 0.0, -0.5):
        ys = 100.0 * (qs ** (-true_beta))
        b, r2 = RD27.ols_loglog_slope(qs, ys)
        assert abs(b - true_beta) <= 1e-12, (b, true_beta)
        if true_beta != 0.0:
            assert abs(r2 - 1.0) <= 1e-12
    print("[PASS] ols_loglog_slope exact recovery across beta in {2.0, 1.0, 0.0, -0.5}")

    # 5. Exact df = 7 t-CI check
    vals = np.array([1.8, 1.9, 2.0, 2.1, 2.2, 1.95, 2.05, 2.0])
    ci = RD27.linear_t_ci(vals)
    t_expected = float(stats.t.ppf(0.975, 7))
    assert ci["df"] == 7 and abs(ci["t_crit"] - t_expected) <= 1e-12
    assert abs(t_expected - 2.3646242515927844) <= 1e-12
    se_exp = float(np.std(vals, ddof=1) / math.sqrt(8))
    assert abs(ci["ci_lo"] - (float(np.mean(vals)) - t_expected * se_exp)) <= 1e-12
    assert abs(ci["ci_hi"] - (float(np.mean(vals)) + t_expected * se_exp)) <= 1e-12

    rci = RD27.paired_log_ratio_ci(np.log([2.0] * 8), np.log([1.0] * 8))
    assert abs(rci["ratio"] - 2.0) <= 1e-12 and rci["df"] == 7
    print("[PASS] exact df = 7 95% t-CI (t_crit = 2.364624...)")

    # 6. All X1 / X2 / X3 verdict branches
    assert RD27.verdict_x1(1.60, 2.20) == "QUADRATIC / STEEP SCALING"
    assert RD27.verdict_x1(0.70, 1.20) == "LINEAR / SUB-QUADRATIC"
    assert RD27.verdict_x1(-0.10, 0.40) == "FLAT / NO SCALING"
    assert RD27.verdict_x1(1.20, 1.60) == "UNDECIDED"
    assert RD27.verdict_x1(0.40, 0.90) == "UNDECIDED"

    assert RD27.verdict_x2(1.55, 2.50) == "TINY SHARE HURTS SAMPLED"
    assert RD27.verdict_x2(0.40, 0.70) == "TINY SHARE HELPS SAMPLED"
    assert RD27.verdict_x2(0.80, 1.40) == "NO STRONG SAMPLED EFFECT"
    assert RD27.verdict_x2(1.20, 1.80) == "UNDECIDED"
    assert RD27.verdict_x2(0.60, 0.90) == "UNDECIDED"

    assert RD27.verdict_x3(1.30, 2.10) == "TINY SHARE AMPLIFIES EASING HARM"
    assert RD27.verdict_x3(0.50, 0.75) == "TINY SHARE HELPS EASING"
    assert RD27.verdict_x3(0.90, 1.20) == "UNDECIDED"
    assert RD27.verdict_x3(1.10, 1.40) == "UNDECIDED"
    print("[PASS] all X1, X2, X3 verdict branches")


def run_torch_tests() -> None:
    import random
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th27_run as R27

    torch.set_num_threads(1)
    test_delayed_ease_schedule()

    # Build synthetic q in {0.50, 0.20, 0.10, 0.05, 0.02} t29 JSONs cleanly without numpy (pure stdlib)
    rng = random.Random(424242)
    q2 = [rng.uniform(0.30, 0.45) for _ in range(4)]
    perm0 = [rng.randint(0, 1) for _ in range(4)]
    perm1 = [rng.randint(0, 1) for _ in range(4)]

    def make_synth_dict(q_val: float) -> dict:
        player = [0, 0, 0, 0, 1, 1, 1, 1]
        legal = [[0, 1] for _ in range(8)]
        before = [-1] * 8
        inputs = [[1.0, 0.0, *(1.0 if j == s else 0.0 for j in range(4))] for s in range(4)] + [
            [0.0, 1.0, *(1.0 if j == s else 0.0 for j in range(4))] for s in range(4)
        ]
        chance, value, own = [], [], []
        for s in range(4):
            sc = 2.0 / (1.0 - min(q_val, q2[s]))
            M = [[1.0, 1.0 - (1.0 - q_val) * sc], [1.0 - (1.0 - q2[s]) * sc, 1.0 - (1.0 - q_val - q2[s]) * sc]]
            if perm0[s] == 1:
                M = [M[1], M[0]]
            if perm1[s] == 1:
                M = [[M[0][1], M[0][0]], [M[1][1], M[1][0]]]
            for a0 in (0, 1):
                for a1 in (0, 1):
                    chance.append(0.25)
                    value.append(float(M[a0][a1]))
                    own.append([[s * 2 + a0], [(4 + s) * 2 + a1]])
        return dict(
            game=f"synth_424242_q{int(round(q_val*100)):02d}",
            actions=2, player=player, legal=legal, before=before,
            inputs=inputs, chance=chance, value=value, own=own,
        )

    q_levels = (0.50, 0.20, 0.10, 0.05, 0.02)
    with tempfile.TemporaryDirectory() as td:
        jpaths = {}
        for qv in q_levels:
            p = Path(td) / f"synth_{int(round(qv*100)):02d}.json"
            p.write_text(json.dumps(make_synth_dict(qv)), encoding="utf-8")
            jpaths[qv] = p

        jp = jpaths[0.02]
        # 1. Verify t29_learn.Game exact NE has nash_conv == 0
        g0 = L.Game(str(jp))
        assert g0.NI == 8 and g0.L == 16 and tuple(g0.inputs.shape) == (8, 6)
        ne_pol = torch.zeros((8, 2), dtype=torch.float64)
        for s in range(4):
            ne_pol[s, perm0[s]] = 0.02
            ne_pol[s, 1 - perm0[s]] = 0.98
            ne_pol[4 + s, perm1[s]] = q2[s]
            ne_pol[4 + s, 1 - perm1[s]] = 1.0 - q2[s]
        ne_nc = g0.nash_conv(ne_pol)
        assert abs(ne_nc) <= 1e-14, f"Analytical NE nash_conv={ne_nc}"
        print(f"[PASS] t29_learn.Game loads 6-dim JSON (NI=8, L=16) with analytical NE nc={ne_nc:.2e}")

        # 2. Verify bit-for-bit parity of learn_t27(const) vs t94_trainer.learn on 320 passes
        passes = 320
        seeds = [1201811, 1201812]
        marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
        _, _, _, exact_pols = T.run(g0, alpha=0.10, every=100, passes=passes, keep=set(marks))
        mixed = T.mixed_infosets(g0, exact_pols[marks[-1]])
        o = R27.make_learner_options()

        rows_ref, pol_ref = T.learn(L.Game(str(jp)), seeds, passes, o, exact_pols, mixed)
        rows_c, pol_c = R27.learn_t27(L.Game(str(jp)), seeds, passes, o, exact_pols, mixed, alpha_fn=None)
        assert torch.equal(pol_ref, pol_c), f"max diff = {(pol_ref - pol_c).abs().max().item()}"
        assert len(rows_ref) == len(rows_c)
        for r1, r2 in zip(rows_ref, rows_c):
            assert r1 == r2[1:], f"Row mismatch: {r1} vs {r2[1:]}"
        print("[PASS] learn_t27(const, R=2) matches t94_trainer.learn bit-for-bit (torch.equal) over 320 passes")

        # 3. Verify separate ease (R=2) vs full base-batched R=20 (5 q-levels x 2 arms x 2 seeds):
        #    bit-for-bit parity at q=0.02 + t=300 parity + t=320 divergence!
        kept_e_sep = {}
        _, pol_e_sep = R27.learn_t27(
            L.Game(str(jp)), seeds, passes, o, exact_pols, mixed,
            alpha_fn=R27.delayed_ease_alpha, keep_at=(300, passes), keep=kept_e_sep,
        )
        games_r, seeds_r, arms_r = [], [], []
        for qv in q_levels:
            g_q = L.Game(str(jpaths[qv]))
            for arm in ("const", "ease"):
                for s in seeds:
                    games_r.append(g_q)
                    seeds_r.append(s)
                    arms_r.append(arm)
        kept_20 = {}
        _, pol_20 = R27.learn_t27(
            games_r, seeds_r, passes, o, exact_policies=None, mixed=None,
            alpha_fn=lambda t: [0.10 if a == "const" else R27.delayed_ease_alpha(t) for a in arms_r],
            keep_at=(300, passes), keep=kept_20,
        )
        # q=0.02 is index 4 -> runs 16..17 (const) and 18..19 (ease)
        exact_const_20 = torch.equal(pol_ref, pol_20[16:18])
        exact_ease_20 = torch.equal(pol_e_sep, pol_20[18:20])
        max_c_diff = (pol_ref - pol_20[16:18]).abs().max().item()
        max_e_diff = (pol_e_sep - pol_20[18:20]).abs().max().item()
        print(
            f"[INFO] batched R=20 vs separate R=2 (q=0.02): const torch.equal={exact_const_20} (max_diff={max_c_diff:.2e}), "
            f"ease torch.equal={exact_ease_20} (max_diff={max_e_diff:.2e})"
        )
        assert exact_const_20 and exact_ease_20, (
            f"Batched R=20 differed from R=2: const={max_c_diff:.3e}, ease={max_e_diff:.3e}"
        )
        # Verify t=300 const == ease bit-for-bit on ALL 5 q-levels, and t=320 const != ease
        for qi in range(5):
            assert torch.equal(kept_20[300][4 * qi : 4 * qi + 2], kept_20[300][4 * qi + 2 : 4 * qi + 4])
            assert not torch.equal(kept_20[passes][4 * qi : 4 * qi + 2], kept_20[passes][4 * qi + 2 : 4 * qi + 4])
        print("[PASS] base-batched R=20 matches t94_trainer.learn & separate ease bit-for-bit, identical at t=300, diverges after t=300")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=("lab", "torch"))
    args = ap.parse_args()
    if args.suite == "lab":
        run_lab_tests()
    else:
        run_torch_tests()


if __name__ == "__main__":
    main()
