"""Unit tests for Topic T30.

Verifies before committing code or running any fresh test seed (1,206,000-1,206,799):
  1. Genuine full multi-branching 2-stage 5-action 2-type game geometry on trial block 1,206,900-1,206,999:
     NI=104, seq=261/side, L=2,500, nodes=3,125, range==2.0, LP screen (rot>=1, free=(0,0), mixed>=2),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12) on single policies AND
     exact uniform Kuhn mixture (1/4 each).
  2. Strict TB13 dedup filter (M4):
     - Loads results/th22-games.csv + results/th24-games.csv + results/th26-games.csv + results/th28-games.csv
       (all 32 prior T22+T24+T26+T28 seeds & WL signatures, pairwise disjoint), plus trial_manifest.json = 33,
       and skips seed, CSV, and WL-only collisions.
  3. Bit-for-bit torch.equal parity between batched R = 8 th30_run.learn_t30 (all 4 arms x 2 seeds)
     and standalone t94_trainer.learn (R = 2) on ALL FOUR arms (ent045_static, ent030_static,
     mag100_s05, mag100_s01) across passes = 105 (crossing the t = 100 magnetic refresh with
     heterogeneous every in {10_000, 100} and share in {0.0, 0.05, 0.01}, verifying bypass of
     T.with_share whenever share == 0.0), plus try...finally restoration of L.LAMBDA & L.CLIP,
     AND strict arm distinctness (M3) after 105 passes:
       mag100_s01 != mag100_s05, ent030_static != ent045_static, mag100_s05 != ent045_static (and all other pairs).
  4. Full 1,200-pass live interception of T.loss_of (38,400 minibatches) verifying:
     - Static uniform reference invariance (torch.equal to log_softmax(legal, 0.0), drift == 0.0) on BOTH
       ent045_static and ent030_static across ALL 1,200 passes, while mag100_s05 and mag100_s01 DO refresh
       after t = 100 and differ from each other.
     - Saved float64 checkpoints {600, 900, 1000, 1100, 1200} + uniform Kuhn mix {900, 1000, 1100, 1200}
       cross-verified against th_games.Game.nash_conv / range to <= 1e-12.
  5. Exact w600 (17 ckpts), w1200 (34 ckpts), exact df = 7 t-CI (t_{0.975,7} = 2.364624...),
     ALL AA1 / AA2 / AA3 pre-registered verdict branches, and combined outcome table mapping (B4).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th30_tests.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

TORCH_PYTHON = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
TRIAL_SEED = 1206900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th30_games as G30
    import th30_read as R30

    # 1. Find first passing trial seed in [1206900, 1206999]
    seed = TRIAL_SEED
    while True:
        meta = G30.analyze_game(seed)
        if G30.passes_screen(meta):
            break
        seed += 1
        assert seed <= G30.TRIAL_SEED_MAX, "No passing trial seed found in 1,206,900-1,206,999"

    assert meta["NI"] == 104
    assert meta["seq0"] == 261 and meta["seq1"] == 261
    assert meta["L"] == 2500
    assert meta["nodes"] == 3125
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["mixed_infosets"] >= 2

    g_th = G30.build_th_game(seed)
    t29_dict = G30.build_t29_dict(seed)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # 2. Strict dedup filter tests: trial_manifest.json + th22 + th24 + th26 + th28 (32 -> 33)
    prior_csvs = [
        G30.DEFAULT_TH22_GAMES_CSV,
        G30.DEFAULT_TH24_GAMES_CSV,
        G30.DEFAULT_TH26_GAMES_CSV,
        G30.DEFAULT_TH28_GAMES_CSV,
    ]
    for p in prior_csvs:
        assert p.exists(), f"Missing prior games table: {p}"
    prev_sigs, prev_seeds = G30.load_dedup_filter([], prior_csvs)
    assert len(prev_seeds) == 32 and len(prev_sigs) == 32, (
        f"Expected 32 prior T22+T24+T26+T28 dedup seeds & sigs, got {len(prev_seeds)}, {len(prev_sigs)}"
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_mjson = td_p / "trial_manifest.json"
        G30.select_and_export(
            td_p / "trial",
            seed,
            G30.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=prior_csvs,
        )
        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G30.select_and_export(
            td_p / "main",
            seed,
            G30.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=prior_csvs,
        )
        assert stats_m["initial_dedup_signatures"] == 33
        assert stats_m["initial_dedup_seeds"] == 33
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # Synthetic CSV collision test
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"sim2_a5_t2_{seed}", seed=seed))
        rows_m2, stats_m2 = G30.select_and_export(
            td_p / "main2",
            seed,
            G30.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m2.json",
            dedup_manifests=[],
            dedup_csvs=[fake_csv, *prior_csvs],
        )
        assert stats_m2["dup_skipped"] >= 1, "Dedup filter failed to skip CSV seed!"
        assert rows_m2[0]["seed"] != seed

        # WL-only signature collision skip even when seed is omitted
        t_data = json.loads(t_mjson.read_text(encoding="utf-8"))
        wl_only = dict(
            manifest=[
                dict(num_key=t_data["manifest"][0]["num_key"], col_sig=t_data["manifest"][0]["col_sig"])
            ]
        )
        wl_mjson = td_p / "wl_only.json"
        wl_mjson.write_text(json.dumps(wl_only), encoding="utf-8")
        rows_m3, stats_m3 = G30.select_and_export(
            td_p / "main3",
            seed,
            G30.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

        # Confirm all 4 prior suites are pairwise disjoint (4 x 8 = 32)
        s22_sigs, s22_seeds = G30.load_dedup_filter([], [G30.DEFAULT_TH22_GAMES_CSV])
        s24_sigs, s24_seeds = G30.load_dedup_filter([], [G30.DEFAULT_TH24_GAMES_CSV])
        s26_sigs, s26_seeds = G30.load_dedup_filter([], [G30.DEFAULT_TH26_GAMES_CSV])
        s28_sigs, s28_seeds = G30.load_dedup_filter([], [G30.DEFAULT_TH28_GAMES_CSV])
        assert len(s22_seeds) == 8 and len(s24_seeds) == 8 and len(s26_seeds) == 8 and len(s28_seeds) == 8
        assert len(s22_seeds | s24_seeds | s26_seeds | s28_seeds) == 32
        assert len(s22_sigs | s24_sigs | s26_sigs | s28_sigs) == 32

    # 3. Uniform Kuhn mixture (1/4 each) verification on random behavioral policies
    assert G30.UNIFORM_MIX_WEIGHTS == (0.25, 0.25, 0.25, 0.25)
    rng = random.Random(1206999)
    rand_sigs = []
    rand_t29 = []
    for _ in range(4):
        sig = [np.ones(side.n) for side in g_th.side]
        for p, side in enumerate(g_th.side):
            for i in range(side.m):
                raw_w = [rng.uniform(0.1, 2.0) for _ in range(int(side.count[i]))]
                tot = sum(raw_w)
                s0 = int(side.start[i])
                for a, w in enumerate(raw_w):
                    sig[p][s0 + a] = w / tot
        rand_sigs.append(sig)
        rand_t29.append(G30.map_th_sigma_to_t29(g_th, sig))

    plans_rand = [g_th.plans(s) for s in rand_sigs]
    x_unif, _ = G30.kuhn_weighted_mix_plans(g_th, rand_sigs, G30.UNIFORM_MIX_WEIGHTS)
    for p in (0, 1):
        exp_u = 0.25 * (plans_rand[0][p] + plans_rand[1][p] + plans_rand[2][p] + plans_rand[3][p])
        assert float(np.max(np.abs(x_unif[p] - exp_u))) <= 1e-12
    nc_unif_th = float(g_th.nash_conv(x_unif) / g_th.range)

    # 4. Windows w600 (17) & w1200 (34), exact df = 7 t-CI, ALL AA1/AA2/AA3 verdicts, & combined outcome table
    assert R30.W600_CKPTS[0] == 483 and R30.W600_CKPTS[-1] == 595 and len(R30.W600_CKPTS) == 17
    assert R30.W1200_CKPTS[0] == 966 and R30.W1200_CKPTS[-1] == 1197 and len(R30.W1200_CKPTS) == 34

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.60, 0.70, 0.65, 0.55, 0.62, 0.68, 0.58, 0.64])
    ci = R30.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    assert R30.verdict_aa1(dict(ci_lo=0.50, ci_hi=0.849)) == "S01 BEATS S05"
    assert R30.verdict_aa1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R30.verdict_aa1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R30.verdict_aa1(dict(ci_lo=1.151, ci_hi=1.40)) == "S01 HURTS"

    assert R30.verdict_aa2(dict(ci_lo=0.50, ci_hi=0.849)) == "LOW-SHARE MAGNET BEATS STATIC ENTROPY"
    assert R30.verdict_aa2(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R30.verdict_aa2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R30.verdict_aa2(dict(ci_lo=1.151, ci_hi=1.40)) == "STATIC ENTROPY BEATS LOW-SHARE MAGNET"

    assert R30.verdict_aa3(dict(ci_lo=0.50, ci_hi=0.849)) == "LOWER ENTROPY CUTS QRE FLOOR"
    assert R30.verdict_aa3(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R30.verdict_aa3(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R30.verdict_aa3(dict(ci_lo=1.151, ci_hi=1.40)) == "LOWER ENTROPY HURTS"

    # Combined outcome table rows 1..5
    c1 = R30.map_combined_outcome("S01 BEATS S05", "LOW-SHARE MAGNET BEATS STATIC ENTROPY", "UNDECIDED")
    assert [m["row"] for m in c1["matched_rows"]] == [1]
    c2 = R30.map_combined_outcome("S01 BEATS S05", "UNDECIDED", "UNDECIDED")
    assert [m["row"] for m in c2["matched_rows"]] == [2]
    c2b = R30.map_combined_outcome("S01 BEATS S05", "STATIC ENTROPY BEATS LOW-SHARE MAGNET", "UNDECIDED")
    assert [m["row"] for m in c2b["matched_rows"]] == [2]
    c3 = R30.map_combined_outcome("UNDECIDED", "UNDECIDED", "LOWER ENTROPY CUTS QRE FLOOR")
    assert [m["row"] for m in c3["matched_rows"]] == [3]
    c4 = R30.map_combined_outcome("S01 BEATS S05", "UNDECIDED", "LOWER ENTROPY HURTS")
    assert [m["row"] for m in c4["matched_rows"]] == [2, 4]
    c4b = R30.map_combined_outcome("UNDECIDED", "UNDECIDED", "LOWER ENTROPY HURTS")
    assert [m["row"] for m in c4b["matched_rows"]] == [4]
    c5 = R30.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")
    assert [m["row"] for m in c5["matched_rows"]] == [5]

    payload = dict(
        seed=seed,
        t29_dict=t29_dict,
        rand_pols=rand_t29,
        expected_unif_nc=nc_unif_th,
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, NI=104, seq=261, L=2500, range==2.0, "
        f"rot={meta['rot']}, mixed={meta['mixed_infosets']}, "
        f"dedup (trial + th22 + th24 + th26 + th28 + WL, 33 entries) verified, "
        f"uniform(1/4) Kuhn weights exact, w600(17)/w1200(34)/df=7/AA1-AA3 + combined table verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import math
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th30_run as R30

    torch.set_num_threads(1)
    assert [a["name"] for a in R30.ARMS] == [
        "ent045_static",
        "ent030_static",
        "mag100_s05",
        "mag100_s01",
    ]
    assert R30.SAVE_CKPTS == (600, 900, 1000, 1100, 1200)
    assert R30.MIX_CKPTS == (900, 1000, 1100, 1200)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"sim2_a5_t2_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. Uniform Kuhn mixture parity vs th_games (<= 1e-12)
        plans_rand = [g_t29.plan(torch.tensor(p, dtype=torch.float64)) for p in case["rand_pols"]]
        pm_u = R30.weighted_plan_mix(plans_rand, R30.UNIFORM_WEIGHTS)
        got_u = float(g_t29.nash_conv(g_t29.policy(pm_u)))
        assert abs(got_u - case["expected_unif_nc"]) <= 1e-12, (
            f"Uniform mix mismatch: {abs(got_u - case['expected_unif_nc']):.3e}"
        )

        # 2. Verify try ... finally restoration of BOTH L.LAMBDA and L.CLIP (Pre-Run Critic M3)
        orig_lam, orig_clip = L.LAMBDA, L.CLIP
        L.LAMBDA = 0.77
        L.CLIP = 0.33
        try:
            R30.learn_t30(
                L.Game(str(jpath)),
                [1206991],
                1,
                R30.make_base_options(games=16),
                alpha_r=[0.045],
                every_r=[10_000],
                share_r=[0.0],
                keep_at=(),
                keep=None,
            )
            assert L.LAMBDA == 0.77, f"L.LAMBDA not restored: {L.LAMBDA}"
            assert L.CLIP == 0.33, f"L.CLIP not restored: {L.CLIP}"
        finally:
            L.LAMBDA = orig_lam
            L.CLIP = orig_clip

        # 3. EXACT BIT-FOR-BIT torch.equal PARITY:
        #    Batched R = 8 learn_t30 (all 4 arms x 2 seeds) vs standalone t94_trainer.learn (R = 2)
        #    on ALL FOUR arms (ent045_static, ent030_static, mag100_s05, mag100_s01) across passes = 105
        #    (crossing the t = 100 refresh boundary with heterogeneous every={10_000, 100} and share={0.0, 0.05, 0.01})!
        test_seeds = [1206991, 1206992]
        passes_par = 105
        games_par = 16
        o_base = R30.make_base_options(games=games_par)

        seeds_flat = []
        alpha_r = []
        every_r = []
        share_r = []
        for arm in R30.ARMS:
            for s in test_seeds:
                seeds_flat.append(s)
                alpha_r.append(arm["alpha"])
                every_r.append(arm["every"])
                share_r.append(arm["share"])

        keep_batched = {}
        rows_batched, pol_batched = R30.learn_t30(
            L.Game(str(jpath)),
            seeds_flat,
            passes_par,
            o_base,
            alpha_r=alpha_r,
            every_r=every_r,
            share_r=share_r,
            keep_at=(50, 100, 105),
            keep=keep_batched,
        )

        # Strict arm distinctness assertions after 105 passes (Pre-Run Critic M3)
        arm_slices = {arm["name"]: slice(i * 2, (i + 1) * 2) for i, arm in enumerate(R30.ARMS)}
        required_distinct = (
            ("mag100_s01", "mag100_s05"),
            ("ent030_static", "ent045_static"),
            ("mag100_s05", "ent045_static"),
            ("mag100_s01", "ent045_static"),
            ("mag100_s01", "ent030_static"),
            ("mag100_s05", "ent030_static"),
        )
        distinct_diffs = {}
        for a_name, b_name in required_distinct:
            pa = pol_batched[arm_slices[a_name]]
            pb = pol_batched[arm_slices[b_name]]
            assert not torch.equal(pa, pb), f"Strict arm distinctness FAILED: {a_name} == {b_name} at t=105!"
            diff_ab = float((pa - pb).abs().max().item())
            assert diff_ab > 1e-6, f"Arms {a_name} and {b_name} nearly identical at t=105: diff={diff_ab:.3e}"
            distinct_diffs[f"{a_name}!={b_name}"] = diff_ab

        # Compare ALL FOUR arms against standalone t94_trainer.learn (R = 2)
        marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
        dummy_exact = {t: torch.full((g_t29.NI, g_t29.A), 1.0 / g_t29.A, dtype=torch.float64) for t in marks_par}
        dummy_mixed = torch.ones(g_t29.NI, dtype=torch.bool)
        for arm_idx, arm in enumerate(R30.ARMS):
            arm_name = arm["name"]
            spec = (
                f"{arm_name}=kind:net,noise:1,noisy:all,games:{games_par},"
                f"alpha:{arm['alpha']},share:{arm['share']},every:{arm['every']},touch:0"
            )
            _, o_ref = T.options(spec)
            keep_ref = {}
            rows_ref, pol_ref = T.learn(
                L.Game(str(jpath)),
                test_seeds,
                passes_par,
                o_ref,
                dummy_exact,
                dummy_mixed,
                keep=keep_ref,
                keep_at=(50, 100, 105),
            )
            sl = slice(arm_idx * 2, (arm_idx + 1) * 2)
            assert torch.equal(pol_batched[sl], pol_ref), (
                f"Bit-for-bit parity FAILED for {arm_name}! "
                f"max_diff={(pol_batched[sl] - pol_ref).abs().max().item():.3e}"
            )
            for ck in (50, 100, 105):
                assert torch.equal(keep_batched[ck][sl], keep_ref[ck]), (
                    f"Checkpoint t={ck} parity FAILED for {arm_name}!"
                )
            b_rows = [r for r in rows_batched if arm_idx * 2 <= r[0] < (arm_idx + 1) * 2]
            assert len(b_rows) == len(rows_ref)
            for br, rr in zip(b_rows, rows_ref):
                assert br[1] == rr[0] and br[2] == rr[1]  # seed, t
                assert br[3] == rr[2], f"{arm_name} t={br[2]} level mismatch: {br[3]} vs {rr[2]}"
                assert br[4] == rr[7], f"{arm_name} t={br[2]} bites mismatch"
                assert br[5] == rr[8], f"{arm_name} t={br[2]} moved20 mismatch"
                assert br[6] == rr[9], f"{arm_name} t={br[2]} spread mismatch"

        # 4. FULL 1,200-PASS LIVE INTERCEPTION CHECK (R = 4, 1 seed x 4 arms, games = 16):
        #    - Verify static uniform reference == log_softmax(legal, 0.0) bit-for-bit across ALL 1,200 passes
        #      (38,400 minibatches, drift == 0.0) for BOTH ent045_static and ent030_static!
        #    - Verify mag100_s05 and mag100_s01 DO refresh after t = 100 and differ from each other!
        #    - Export {600, 900, 1000, 1100, 1200} + uniform Kuhn mix {900, 1000, 1100, 1200} for post-check!
        passes_full = 1200
        expected_ref_f32 = torch.log_softmax(
            torch.where(g_t29.legal, 0.0, L.MASKED), 1
        ).to(torch.float32)
        assert float((expected_ref_f32 + math.log(5.0)).abs().max().item()) < 1e-6

        orig_loss_of = T.loss_of
        call_count = [0]
        max_static_ref_drift = [0.0]
        mag_s05_refreshed = [False]
        mag_s01_refreshed = [False]
        mag_toward_differed = [False]

        def checking_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            pass_idx = (call_count[0] - 1) // (2 * L.MINIBATCHES) + 1
            # Runs 0 (ent045_static) and 1 (ent030_static) must stay bit-for-bit uniform on ALL 1,200 passes
            for r_ent in (0, 1):
                if not torch.equal(toward[r_ent], expected_ref_f32):
                    diff = float((toward[r_ent] - expected_ref_f32).abs().max().item())
                    raise AssertionError(
                        f"Static uniform reference changed for run {r_ent} at pass {pass_idx}! diff={diff:.3e}"
                    )
                max_static_ref_drift[0] = max(
                    max_static_ref_drift[0],
                    float((toward[r_ent] - expected_ref_f32).abs().max().item()),
                )
            # Runs 2 (mag100_s05) and 3 (mag100_s01) stay uniform through t=100 and refresh after t=100
            if pass_idx <= 100:
                for r_mag in (2, 3):
                    d_mag = float((toward[r_mag] - expected_ref_f32).abs().max().item())
                    assert d_mag <= 1e-6, f"mag run {r_mag} changed before pass 101 (pass={pass_idx}, diff={d_mag})"
            else:
                if float((toward[2] - expected_ref_f32).abs().max().item()) > 1e-3:
                    mag_s05_refreshed[0] = True
                if float((toward[3] - expected_ref_f32).abs().max().item()) > 1e-3:
                    mag_s01_refreshed[0] = True
                if float((toward[2] - toward[3]).abs().max().item()) > 1e-3:
                    mag_toward_differed[0] = True
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        keep_full = {}
        T.loss_of = checking_loss_of
        try:
            _rows_full, pol_full = R30.learn_t30(
                L.Game(str(jpath)),
                [1206991] * 4,
                passes_full,
                R30.make_base_options(games=16),
                alpha_r=[a["alpha"] for a in R30.ARMS],
                every_r=[a["every"] for a in R30.ARMS],
                share_r=[a["share"] for a in R30.ARMS],
                keep_at=R30.SAVE_CKPTS,
                keep=keep_full,
            )
        finally:
            T.loss_of = orig_loss_of

        expected_calls = passes_full * 2 * L.MINIBATCHES  # 1200 * 2 * 16 = 38,400
        assert call_count[0] == expected_calls, f"Expected {expected_calls} loss_of calls, got {call_count[0]}"
        assert max_static_ref_drift[0] == 0.0
        assert mag_s05_refreshed[0] and mag_s01_refreshed[0], "Positive control failed: magnet arms did not refresh!"
        assert mag_toward_differed[0], "mag100_s05 and mag100_s01 target references did not differ after t=100!"

        # Assert all 4 arms finite and diverged by t = 1,200
        assert torch.isfinite(pol_full).all().item()
        d_ent = float((pol_full[1] - pol_full[0]).abs().max().item())
        d_s05 = float((pol_full[2] - pol_full[0]).abs().max().item())
        d_s01 = float((pol_full[3] - pol_full[2]).abs().max().item())
        assert d_ent > 1e-4, f"ent030_static did not diverge from ent045_static by t=1200: {d_ent}"
        assert d_s05 > 1e-4, f"mag100_s05 did not diverge from ent045_static: {d_s05}"
        assert d_s01 > 1e-4, f"mag100_s01 did not diverge from mag100_s05: {d_s01}"

        # Export saved checkpoints & uniform Kuhn mixtures for post-checks against th_games
        learned_export = []
        for r_idx, arm in enumerate(R30.ARMS):
            ckpts = {}
            t29_nc = {}
            plans_mix = []
            for ck in R30.SAVE_CKPTS:
                pr = keep_full[ck][r_idx].detach().cpu().double()
                pt = pr / pr.sum(1, keepdim=True)
                ckpts[str(ck)] = pt.tolist()
                t29_nc[str(ck)] = float(g_t29.nash_conv(pt))
                if ck in R30.MIX_CKPTS:
                    plans_mix.append(g_t29.plan(pt))
            pm_u = R30.weighted_plan_mix(plans_mix, R30.UNIFORM_WEIGHTS)
            learned_export.append(
                dict(
                    arm=arm["name"],
                    ckpts=ckpts,
                    t29_nc=t29_nc,
                    t29_mix_nc=float(g_t29.nash_conv(g_t29.policy(pm_u))),
                )
            )
        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")

        print(
            f"[PASS] torch checks: uniform mix parity <= 1e-12 | L.LAMBDA/L.CLIP try...finally restored | "
            f"batched R=8 vs t94_trainer.learn R=2 BIT-FOR-BIT torch.equal on ALL 4 arms (105 passes) | "
            f"strict arm distinctness at t=105 verified "
            f"(s01!=s05={distinct_diffs['mag100_s01!=mag100_s05']:.3e}, "
            f"ent30!=ent45={distinct_diffs['ent030_static!=ent045_static']:.3e}, "
            f"s05!=ent45={distinct_diffs['mag100_s05!=ent045_static']:.3e}) | "
            f"static uniform ref verified bit-for-bit over ALL 1,200 passes ({call_count[0]} minibatches, drift=0.0) & "
            f"both magnet arms refreshed & diverged (|ent30-45|={d_ent:.3e}, |s05-ent45|={d_s05:.3e}, |s01-s05|={d_s01:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th30_games as G30
    import th30_read as R30

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G30.build_th_game(case["seed"])
    sol = G.solve(g_th, inner=True)

    max_single_err = 0.0
    max_mix_err = 0.0
    for item in learned:
        sigs_by_ck = {}
        for ck in R30.SAVE_CKPTS:
            sig = G30.map_t29_to_th_sigma(g_th, item["ckpts"][str(ck)])
            nc_ck = float(g_th.nash_conv(g_th.plans(sig)) / g_th.range)
            err_ck = abs(nc_ck - item["t29_nc"][str(ck)])
            max_single_err = max(max_single_err, err_ck)
            assert err_ck <= 1e-12, f"t={ck} parity failed on {item['arm']}: {err_ck:.3e}"
            sigs_by_ck[ck] = sig

        sigs_mix = [sigs_by_ck[ck] for ck in R30.MIX_CKPTS]
        x_mix, sig_mix = G30.kuhn_weighted_mix_plans(g_th, sigs_mix, G30.UNIFORM_MIX_WEIGHTS)
        nc_mix = float(g_th.nash_conv(x_mix) / g_th.range)
        err_mix = abs(nc_mix - item["t29_mix_nc"])
        max_mix_err = max(max_mix_err, err_mix)
        assert err_mix <= 1e-12, f"mix parity failed on {item['arm']}: {err_mix:.3e}"

        dm_m = G30.dropped_metrics(g_th, sol, sig_mix)
        assert 0.0 <= dm_m["dropped_1e3"] <= dm_m["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 4 live 1,200-pass arms verified across all 5 saved ckpts + Kuhn mix "
        f"(max_single={max_single_err:.3e}, max_mix={max_mix_err:.3e}, all <= 1e-12)"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("all", "cfr", "torch", "post"), default="all")
    ap.add_argument("--payload", default=None)
    ap.add_argument("--learned", default=None)
    args = ap.parse_args()

    if args.stage == "cfr":
        run_cfr_checks(args.payload)
    elif args.stage == "torch":
        run_torch_checks(args.payload, args.learned)
    elif args.stage == "post":
        run_post_checks(args.payload, args.learned)
    else:
        with tempfile.TemporaryDirectory() as td:
            payload = str(Path(td) / "th30_test_payload.json")
            learned = str(Path(td) / "th30_learned_policies.json")
            run_cfr_checks(payload)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="-1",
                PYTHONIOENCODING="utf-8",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="1",
            )
            r = subprocess.run(
                [
                    TORCH_PYTHON,
                    str(Path(__file__).resolve()),
                    "--stage",
                    "torch",
                    "--payload",
                    payload,
                    "--learned",
                    learned,
                ],
                env=env,
            )
            if r.returncode != 0:
                sys.exit(r.returncode)
            run_post_checks(payload, learned)
        print("[ALL T30 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
