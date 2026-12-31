"""Unit tests for Topic T31.

Verifies before committing code or running any fresh test seed (1,207,000-1,207,799):
  1. Skewed rare-type stages=8 ladder geometry on trial block 1,207,900-1,207,999:
     P_TYPE=(0.55, 0.25, 0.14, 0.06), nodes=785, NI=64, L=400, range==2.0, LP screen
     (rot>=1, free=(0,0), reach_last>=0.10), exact cond_expl(0..3) decomposition (<= 1e-12),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12).
  2. Strict TB13 dedup filter (Pre-Run Critic B2):
     - Rebuilds WL (num_key, col_sig) signatures for results/th18-games.csv + results/th20-games.csv
       (all 16 prior T18+T20 seeds & WL signatures, pairwise disjoint), plus trial_manifest.json = 17,
       and verifies skipping of seed, CSV, and WL-only collisions.
  3. Bit-for-bit torch.equal parity between batched R = 8 th31_run.learn_t31 (all 4 arms x 2 seeds)
     and standalone t94_trainer.learn (R = 2, L.LAMBDA = 0.95) on ALL FOUR arms
     (ent045_static, mag100_s05, mag100_s01, mag100_s00) across passes = 105 (crossing the t = 100
     refresh with heterogeneous every in {10_000, 100} and share in {0.0, 0.05, 0.01}, bypassing
     T.with_share whenever share == 0.0), plus try...finally restoration of BOTH L.LAMBDA & L.CLIP,
     AND strict arm distinctness across ALL 6 arm pairs after 105 passes (Pre-Run Critic M3).
  4. Full 600-pass live interception of T.loss_of (19,200 minibatches) verifying:
     - Static uniform reference invariance (torch.equal to log_softmax(legal, 0.0), drift == 0.0) on
       ent045_static across ALL 600 passes, while mag100_s05, mag100_s01, and mag100_s00 DO refresh
       after t = 100 and differ pairwise from each other.
     - Saved float64 t = 600 policies cross-verified against th_games.Game.nash_conv / range AND
       exact per-type cond_expl(0..3) decomposition to <= 1e-12, plus CSV parity <= 1e-6 (B3).
  5. Exact w600 (17 ckpts), w300 (8 ckpts), exact df = 7 t-CI (t_{0.975,7} = 2.364624...),
     ALL BB1 / BB2 / BB3 pre-registered verdict branches, and combined outcome table mapping (B4).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th31_tests.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

TORCH_PYTHON = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
TRIAL_SEED = 1207900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th31_games as G31
    import th31_read as R31

    # 1. Find first passing trial seed in [1207900, 1207999]
    seed = TRIAL_SEED
    while True:
        meta = G31.analyze_game(G31.STAGES, seed, p_type=G31.P_TYPE)
        if G31.passes_screen(meta):
            break
        seed += 1
        assert seed <= G31.TRIAL_SEED_MAX, "No passing trial seed found in 1,207,900-1,207,999"

    assert meta["nodes"] == 785
    assert meta["NI"] == 64
    assert meta["L"] == 400
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["reach_last"] >= 0.10

    g_th = G31.build_th_game(G31.STAGES, seed, p_type=G31.P_TYPE)
    t29_dict = G31.build_t29_dict(G31.STAGES, seed, p_type=G31.P_TYPE)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # Exact cond_expl_by_type on LP equilibrium and random behavioral strategy
    ce_sol = G31.cond_expl_by_type(g_th, sol.sigma, p_type=G31.P_TYPE)
    assert ce_sol["decomp_err"] <= 1e-12
    assert max(ce_sol["cond_expl"]) <= 1e-12

    rng = random.Random(1207999)
    rand_sig = [np.ones(side.n, dtype=float) for side in g_th.side]
    for p, side in enumerate(g_th.side):
        for i in range(side.m):
            w0 = rng.uniform(0.05, 2.0)
            w1 = rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig[p][s0] = w0 / (w0 + w1)
            rand_sig[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand = G31.cond_expl_by_type(g_th, rand_sig, p_type=G31.P_TYPE)
    assert ce_rand["decomp_err"] <= 1e-12 and ce_rand["nash_conv"] > 1e-4

    # 2. Strict dedup filter tests: results/th18-games.csv + results/th20-games.csv (16 -> 17 with trial)
    prior_csvs = [G31.DEFAULT_TH18_GAMES_CSV, G31.DEFAULT_TH20_GAMES_CSV]
    for p in prior_csvs:
        assert p.exists(), f"Missing prior games table: {p}"
    prev_sigs, prev_seeds = G31.load_dedup_filter([], prior_csvs)
    assert len(prev_seeds) == 16 and len(prev_sigs) == 16, (
        f"Expected 16 prior T18+T20 dedup seeds & sigs, got {len(prev_seeds)}, {len(prev_sigs)}"
    )

    s18_sigs, s18_seeds = G31.load_dedup_filter([], [G31.DEFAULT_TH18_GAMES_CSV])
    s20_sigs, s20_seeds = G31.load_dedup_filter([], [G31.DEFAULT_TH20_GAMES_CSV])
    assert len(s18_seeds) == 8 and len(s20_seeds) == 8
    assert len(s18_seeds | s20_seeds) == 16 and len(s18_sigs | s20_sigs) == 16

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_mjson = td_p / "trial_manifest.json"
        rows_t, stats_t = G31.select_and_export(
            td_p / "trial",
            seed,
            G31.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=prior_csvs,
        )
        assert stats_t["initial_dedup_signatures"] == 16
        assert stats_t["initial_dedup_seeds"] == 16
        assert rows_t[0]["seed"] == seed

        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G31.select_and_export(
            td_p / "main",
            seed,
            G31.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=prior_csvs,
        )
        assert stats_m["initial_dedup_signatures"] == 17
        assert stats_m["initial_dedup_seeds"] == 17
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # Synthetic CSV collision skip
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "stages", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"ladder_s8_{seed}", stages=8, seed=seed))
        rows_m2, stats_m2 = G31.select_and_export(
            td_p / "main2",
            seed,
            G31.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m2.json",
            dedup_manifests=[],
            dedup_csvs=[fake_csv, *prior_csvs],
        )
        assert stats_m2["dup_skipped"] >= 1, "Dedup filter failed to skip CSV seed!"
        assert rows_m2[0]["seed"] != seed

        # WL-only signature collision skip (even when seed is omitted)
        t_data = json.loads(t_mjson.read_text(encoding="utf-8"))
        wl_only = dict(
            manifest=[
                dict(num_key=t_data["manifest"][0]["num_key"], col_sig=t_data["manifest"][0]["col_sig"])
            ]
        )
        wl_mjson = td_p / "wl_only.json"
        wl_mjson.write_text(json.dumps(wl_only), encoding="utf-8")
        rows_m3, stats_m3 = G31.select_and_export(
            td_p / "main3",
            seed,
            G31.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

    # 3. Windows w600 (17) & w300 (8), exact df = 7 t-CI, ALL BB1/BB2/BB3 verdicts & combined table
    assert R31.W600_CKPTS[0] == 483 and R31.W600_CKPTS[-1] == 595 and len(R31.W600_CKPTS) == 17
    assert R31.W300_CKPTS[0] == 245 and R31.W300_CKPTS[-1] == 294 and len(R31.W300_CKPTS) == 8

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([1.80, 2.10, 1.95, 2.40, 1.75, 2.20, 1.90, 2.05])
    ci = R31.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 0

    # BB1 branches
    assert R31.verdict_bb1(dict(ci_lo=0.50, ci_hi=0.849)) == "STATIC ENTROPY BEATS MAGNET"
    assert R31.verdict_bb1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R31.verdict_bb1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R31.verdict_bb1(dict(ci_lo=1.151, ci_hi=1.60)) == "LOW-SHARE MAGNET BEATS STATIC ENTROPY"

    # BB2 branches
    assert R31.verdict_bb2(dict(ci_lo=2.01, ci_hi=5.00)) == "STATIC ENTROPY BLOWS UP RARE TYPE"
    assert R31.verdict_bb2(dict(ci_lo=1.99, ci_hi=5.00)) == "UNDECIDED"
    assert R31.verdict_bb2(dict(ci_lo=0.80, ci_hi=1.16)) == "UNDECIDED"
    assert R31.verdict_bb2(dict(ci_lo=0.70, ci_hi=1.149)) == "STATIC ENTROPY SAFE ON RARE TYPE"

    # BB3 branches
    assert R31.verdict_bb3(dict(ci_lo=1.51, ci_hi=3.00)) == "ENTROPY WORSE THAN S05 ON RARE TYPE"
    assert R31.verdict_bb3(dict(ci_lo=1.49, ci_hi=3.00)) == "UNDECIDED"
    assert R31.verdict_bb3(dict(ci_lo=0.70, ci_hi=0.851)) == "UNDECIDED"
    assert R31.verdict_bb3(dict(ci_lo=0.50, ci_hi=0.849)) == "ENTROPY BETTER THAN S05 ON RARE TYPE"

    # Combined outcome table rows 1..5 + unlisted
    c1 = R31.map_combined_outcome(
        "LOW-SHARE MAGNET BEATS STATIC ENTROPY",
        "STATIC ENTROPY BLOWS UP RARE TYPE",
        "ENTROPY WORSE THAN S05 ON RARE TYPE",
    )
    assert [m["row"] for m in c1["matched_rows"]] == [1]

    c2 = R31.map_combined_outcome(
        "UNDECIDED",
        "STATIC ENTROPY BLOWS UP RARE TYPE",
        "ENTROPY WORSE THAN S05 ON RARE TYPE",
    )
    assert [m["row"] for m in c2["matched_rows"]] == [2]

    c2b = R31.map_combined_outcome(
        "STATIC ENTROPY BEATS MAGNET",
        "STATIC ENTROPY BLOWS UP RARE TYPE",
        "ENTROPY WORSE THAN S05 ON RARE TYPE",
    )
    assert [m["row"] for m in c2b["matched_rows"]] == [2]

    c3 = R31.map_combined_outcome(
        "LOW-SHARE MAGNET BEATS STATIC ENTROPY",
        "UNDECIDED",
        "UNDECIDED",
    )
    assert [m["row"] for m in c3["matched_rows"]] == [3]

    c4 = R31.map_combined_outcome(
        "STATIC ENTROPY BEATS MAGNET",
        "STATIC ENTROPY SAFE ON RARE TYPE",
        "ENTROPY BETTER THAN S05 ON RARE TYPE",
    )
    assert [m["row"] for m in c4["matched_rows"]] == [4]

    c5 = R31.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")
    assert [m["row"] for m in c5["matched_rows"]] == [5]

    c_unlisted = R31.map_combined_outcome(
        "UNDECIDED",
        "STATIC ENTROPY BLOWS UP RARE TYPE",
        "UNDECIDED",
    )
    assert c_unlisted["matched_rows"] == []

    payload = dict(
        seed=seed,
        t29_dict=t29_dict,
        sol_pol=G31.map_th_sigma_to_t29(g_th, sol.sigma),
        rand_pol=G31.map_th_sigma_to_t29(g_th, rand_sig),
        expected_rand_nc=ce_rand["nash_conv"],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, nodes=785, NI=64, L=400, range==2.0, "
        f"rot={meta['rot']}, reach_last={meta['reach_last']:.3f}, "
        f"cond_expl decomp<=1e-12, dedup (th18+th20=16, +trial=17 + CSV + WL-only) verified, "
        f"w600(17)/w300(8)/df=7/BB1-BB3 + combined table verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th31_run as R31

    torch.set_num_threads(1)
    assert [a["name"] for a in R31.ARMS] == [
        "ent045_static",
        "mag100_s05",
        "mag100_s01",
        "mag100_s00",
    ]

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"ladder_s8_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. NashConv parity vs th_games (<= 1e-12) on LP & random behavioral policy
        sol_nc = float(g_t29.nash_conv(torch.tensor(case["sol_pol"], dtype=torch.float64)))
        assert sol_nc <= 1e-12, f"LP NashConv in t29_learn too large: {sol_nc}"
        rand_nc = float(g_t29.nash_conv(torch.tensor(case["rand_pol"], dtype=torch.float64)))
        assert abs(rand_nc - case["expected_rand_nc"]) <= 1e-12, (
            f"Random policy NashConv parity FAILED: diff={abs(rand_nc - case['expected_rand_nc']):.3e}"
        )

        # 2. Verify try ... finally restoration of BOTH L.LAMBDA and L.CLIP (Pre-Run Critic M3)
        orig_lam, orig_clip = L.LAMBDA, L.CLIP
        L.LAMBDA = 0.77
        L.CLIP = 0.33
        try:
            R31.learn_t31(
                L.Game(str(jpath)),
                [1207991],
                1,
                R31.make_base_options(games=16),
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
        #    Batched R = 8 learn_t31 (all 4 arms x 2 seeds) vs standalone t94_trainer.learn (R = 2, L.LAMBDA = 0.95)
        #    on ALL FOUR arms (ent045_static, mag100_s05, mag100_s01, mag100_s00) across passes = 105
        #    (crossing the t = 100 refresh with heterogeneous every={10_000, 100} and share={0.0, 0.05, 0.01},
        #    verifying bypass of T.with_share whenever share == 0.0)!
        test_seeds = [1207991, 1207992]
        passes_par = 105
        games_par = 16
        o_base = R31.make_base_options(games=games_par)

        seeds_flat = []
        alpha_r = []
        every_r = []
        share_r = []
        for arm in R31.ARMS:
            for s in test_seeds:
                seeds_flat.append(s)
                alpha_r.append(arm["alpha"])
                every_r.append(arm["every"])
                share_r.append(arm["share"])

        keep_batched = {}
        rows_batched, pol_batched = R31.learn_t31(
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

        # Strict arm distinctness across ALL 6 arm pairs after 105 passes (Pre-Run Critic M3)
        arm_names = [a["name"] for a in R31.ARMS]
        arm_slices = {name: slice(i * 2, (i + 1) * 2) for i, name in enumerate(arm_names)}
        distinct_diffs = {}
        pair_count = 0
        for i in range(len(arm_names)):
            for j in range(i + 1, len(arm_names)):
                a_name, b_name = arm_names[i], arm_names[j]
                pa = pol_batched[arm_slices[a_name]]
                pb = pol_batched[arm_slices[b_name]]
                assert not torch.equal(pa, pb), f"Strict arm distinctness FAILED: {a_name} == {b_name} at t=105!"
                diff_ab = float((pa - pb).abs().max().item())
                assert diff_ab > 1e-6, f"Arms {a_name} and {b_name} nearly identical at t=105: diff={diff_ab:.3e}"
                distinct_diffs[f"{a_name}!={b_name}"] = diff_ab
                pair_count += 1
        assert pair_count == 6

        # Compare ALL FOUR arms against standalone t94_trainer.learn (R = 2, with L.LAMBDA = 0.95)
        marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
        dummy_exact = {t: torch.full((g_t29.NI, g_t29.A), 1.0 / g_t29.A, dtype=torch.float64) for t in marks_par}
        dummy_mixed = torch.ones(g_t29.NI, dtype=torch.bool)
        for arm_idx, arm in enumerate(R31.ARMS):
            arm_name = arm["name"]
            spec = (
                f"{arm_name}=kind:net,noise:1,noisy:all,games:{games_par},"
                f"alpha:{arm['alpha']},share:{arm['share']},every:{arm['every']},touch:0"
            )
            _, o_ref = T.options(spec)
            keep_ref = {}
            orig_l = L.LAMBDA
            try:
                L.LAMBDA = R31.LOCKED_LAMBDA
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
            finally:
                L.LAMBDA = orig_l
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

        # 4. FULL 600-PASS LIVE INTERCEPTION CHECK (R = 4, 1 seed x 4 arms, games = 16):
        #    - Verify static uniform reference == log_softmax(legal, 0.0) bit-for-bit across ALL 600 passes
        #      (19,200 minibatches, drift == 0.0) on ent045_static!
        #    - Verify mag100_s05, mag100_s01, mag100_s00 DO refresh after t = 100 and differ pairwise!
        #    - Export float64-normalized t = 600 policies + t29_t600_nc + csv_t600_nc for post-check (B3)!
        passes_full = 600
        expected_ref_f32 = torch.log_softmax(
            torch.where(g_t29.legal, 0.0, L.MASKED), 1
        ).to(torch.float32)
        assert float((expected_ref_f32 + math.log(2.0)).abs().max().item()) < 1e-6

        orig_loss_of = T.loss_of
        call_count = [0]
        max_static_ref_drift = [0.0]
        mag_refreshed = [False, False, False]  # r = 1 (s05), 2 (s01), 3 (s00)
        mag_pairs_differed = [False, False, False]  # (1,2), (1,3), (2,3)

        def checking_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            pass_idx = (call_count[0] - 1) // (2 * L.MINIBATCHES) + 1
            # Run 0 (ent045_static) must stay bit-for-bit uniform on ALL 600 passes
            if not torch.equal(toward[0], expected_ref_f32):
                diff = float((toward[0] - expected_ref_f32).abs().max().item())
                raise AssertionError(
                    f"Static uniform reference changed for ent045_static at pass {pass_idx}! diff={diff:.3e}"
                )
            max_static_ref_drift[0] = max(
                max_static_ref_drift[0],
                float((toward[0] - expected_ref_f32).abs().max().item()),
            )
            # Runs 1, 2, 3 (mag100_s05, mag100_s01, mag100_s00) stay uniform through t=100, then refresh
            if pass_idx <= 100:
                for r_mag in (1, 2, 3):
                    d_mag = float((toward[r_mag] - expected_ref_f32).abs().max().item())
                    assert d_mag <= 1e-6, f"mag run {r_mag} changed before pass 101 (pass={pass_idx}, diff={d_mag})"
            else:
                for idx_m, r_mag in enumerate((1, 2, 3)):
                    if float((toward[r_mag] - expected_ref_f32).abs().max().item()) > 1e-3:
                        mag_refreshed[idx_m] = True
                for idx_p, (ra, rb) in enumerate(((1, 2), (1, 3), (2, 3))):
                    if float((toward[ra] - toward[rb]).abs().max().item()) > 1e-3:
                        mag_pairs_differed[idx_p] = True
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        keep_full = {}
        T.loss_of = checking_loss_of
        try:
            rows_full, pol_full = R31.learn_t31(
                L.Game(str(jpath)),
                [1207991] * 4,
                passes_full,
                R31.make_base_options(games=16),
                alpha_r=[a["alpha"] for a in R31.ARMS],
                every_r=[a["every"] for a in R31.ARMS],
                share_r=[a["share"] for a in R31.ARMS],
                keep_at=(passes_full,),
                keep=keep_full,
            )
        finally:
            T.loss_of = orig_loss_of

        expected_calls = passes_full * 2 * L.MINIBATCHES  # 600 * 2 * 16 = 19,200
        assert call_count[0] == expected_calls, f"Expected {expected_calls} loss_of calls, got {call_count[0]}"
        assert max_static_ref_drift[0] == 0.0
        assert all(mag_refreshed), f"Positive control failed: magnet arms did not refresh! {mag_refreshed}"
        assert all(mag_pairs_differed), f"Magnet target references did not differ pairwise! {mag_pairs_differed}"

        # Assert all 4 arms finite and pairwise distinct at t = 600
        assert torch.isfinite(pol_full).all().item()
        for i in range(4):
            for j in range(i + 1, 4):
                d_ij = float((pol_full[i] - pol_full[j]).abs().max().item())
                assert d_ij > 1e-4, f"Arms {i} and {j} did not diverge by t=600: {d_ij}"

        csv_t600_by_r = {r[0]: float(r[3]) for r in rows_full if r[2] == passes_full}
        learned_export = []
        for r_idx, arm in enumerate(R31.ARMS):
            pr = pol_full[r_idx].detach().cpu().double()
            pt = pr / pr.sum(1, keepdim=True)
            learned_export.append(
                dict(
                    arm=arm["name"],
                    policy=pt.tolist(),
                    t29_t600_nc=float(g_t29.nash_conv(pt)),
                    csv_t600_nc=csv_t600_by_r[r_idx],
                )
            )
        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")

        min_diff_105 = min(distinct_diffs.values())
        print(
            f"[PASS] torch checks: LP & random NC parity <= 1e-12 | L.LAMBDA/L.CLIP try...finally restored | "
            f"batched R=8 vs t94_trainer.learn R=2 BIT-FOR-BIT torch.equal on ALL 4 arms (105 passes) | "
            f"strict arm distinctness across all 6/6 pairs at t=105 (min max-diff={min_diff_105:.3e}) | "
            f"static uniform ref verified bit-for-bit over ALL 600 passes ({call_count[0]} minibatches, drift=0.0) & "
            f"all 3 magnet arms refreshed and diverged pairwise"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th31_games as G31

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G31.build_th_game(G31.STAGES, case["seed"], p_type=G31.P_TYPE)
    sol = G.solve(g_th, inner=True)

    max_decomp_err = 0.0
    max_t29_err = 0.0
    max_csv_err = 0.0
    for item in learned:
        sig = G31.map_t29_to_th_sigma(g_th, item["policy"], stages=G31.STAGES)
        ce = G31.cond_expl_by_type(g_th, sig, p_type=G31.P_TYPE)
        dm = G31.dropped_metrics(g_th, sol, sig, sigma_thresh=0.02)

        t29_err = abs(ce["nash_conv"] - item["t29_t600_nc"])
        csv_err = abs(ce["nash_conv"] - item["csv_t600_nc"])
        max_decomp_err = max(max_decomp_err, ce["decomp_err"])
        max_t29_err = max(max_t29_err, t29_err)
        max_csv_err = max(max_csv_err, csv_err)

        assert ce["decomp_err"] <= 1e-12, f"decomp err failed on {item['arm']}: {ce['decomp_err']:.3e}"
        assert t29_err <= 1e-12, f"t29_t600_nc parity failed on {item['arm']}: {t29_err:.3e}"
        assert csv_err <= 1e-6, f"csv_t600_nc parity failed on {item['arm']}: {csv_err:.3e}"
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 4 live 600-pass arms verified "
        f"(max_decomp={max_decomp_err:.3e} <= 1e-12, max_t29_t600={max_t29_err:.3e} <= 1e-12, "
        f"max_csv_t600={max_csv_err:.3e} <= 1e-6)"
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
            payload = str(Path(td) / "th31_test_payload.json")
            learned = str(Path(td) / "th31_learned_policies.json")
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
        print("[ALL T31 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
