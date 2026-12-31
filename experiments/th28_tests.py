"""Unit tests for Topic T28.

Verifies before committing code or running any fresh test seed (1,203,000-1,203,799):
  1. Genuine full multi-branching 2-stage 5-action 2-type game geometry on trial block 1,203,900-1,203,999:
     NI=104, seq=261/side, L=2,500, nodes=3,125, range==2.0, LP screen (rot>=1, free=(0,0), mixed>=2),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12) on single policies AND
     exact uniform Kuhn mixture (1/4 each).
  2. Strict TB12 dedup filter:
     - Loads trial_manifest.json + results/th22-games.csv + results/th24-games.csv + results/th26-games.csv
       (all 24 prior T22+T24+T26 seeds & WL signatures + trial = 25) and skips seed, CSV, and WL-only collisions.
  3. Exact linear annealing schedule ent045_anneal(t) at t in {1, 600, 601, 800, 1000, 1001, 1200}.
  4. Bit-for-bit torch.equal parity between batched R = 8 th28_run.learn_t28 (all 4 arms x 2 seeds)
     and standalone t94_trainer.learn (R = 2) on all three static arms (ent045_static, mag045, mag100)
     across passes = 105 (crossing the t = 100 magnetic refresh with heterogeneous every in {10_000, 100}
     and share in {0.0, 0.05}, verifying bypass of T.with_share when share == 0.0!).
  5. Full 1,200-pass live interception of T.loss_of (38,400 minibatches) verifying:
     - Static uniform reference invariance (torch.equal to log(1/A), drift == 0.0) on BOTH
       ent045_static and ent045_anneal across ALL 1,200 passes, while mag045 and mag100 DO refresh after t=100.
     - Exact max |ent045_anneal - ent045_static| == 0.0 across ALL logged checkpoints t <= 600 AND
       torch.equal at saved t = 600 policy, followed by clear divergence by t = 1,200.
     - Saved float64 checkpoints {600, 900, 1000, 1100, 1200} + uniform Kuhn mix {900, 1000, 1100, 1200}
       cross-verified against th_games.Game.nash_conv / range to <= 1e-12.
  6. Exact w600 (17 ckpts), w1200 (34 ckpts), exact df = 7 t-CI (t_{0.975,7} = 2.364624...),
     and ALL Y1 / Y2 / Y3 pre-registered verdict branches.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th28_tests.py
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
TRIAL_SEED = 1203900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th28_games as G28
    import th28_read as R28

    # 1. Find first passing trial seed in [1203900, 1203999]
    seed = TRIAL_SEED
    while True:
        meta = G28.analyze_game(seed)
        if G28.passes_screen(meta):
            break
        seed += 1
        assert seed <= G28.TRIAL_SEED_MAX, "No passing trial seed found in 1,203,900-1,203,999"

    assert meta["NI"] == 104
    assert meta["seq0"] == 261 and meta["seq1"] == 261
    assert meta["L"] == 2500
    assert meta["nodes"] == 3125
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["mixed_infosets"] >= 2

    g_th = G28.build_th_game(seed)
    t29_dict = G28.build_t29_dict(seed)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # 2. Strict dedup filter tests: trial_manifest.json + th22 + th24 + th26
    prior_csvs = [
        G28.DEFAULT_TH22_GAMES_CSV,
        G28.DEFAULT_TH24_GAMES_CSV,
        G28.DEFAULT_TH26_GAMES_CSV,
    ]
    for p in prior_csvs:
        assert p.exists(), f"Missing prior games table: {p}"
    prev_sigs, prev_seeds = G28.load_dedup_filter([], prior_csvs)
    assert len(prev_seeds) == 24 and len(prev_sigs) == 24, (
        f"Expected 24 prior T22+T24+T26 dedup seeds & sigs, got {len(prev_seeds)}, {len(prev_sigs)}"
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_mjson = td_p / "trial_manifest.json"
        G28.select_and_export(
            td_p / "trial",
            seed,
            G28.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=prior_csvs,
        )
        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G28.select_and_export(
            td_p / "main",
            seed,
            G28.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=prior_csvs,
        )
        assert stats_m["initial_dedup_signatures"] == 25
        assert stats_m["initial_dedup_seeds"] == 25
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # Synthetic CSV collision test
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"sim2_a5_t2_{seed}", seed=seed))
        rows_m2, stats_m2 = G28.select_and_export(
            td_p / "main2",
            seed,
            G28.TRIAL_SEED_MAX,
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
        rows_m3, stats_m3 = G28.select_and_export(
            td_p / "main3",
            seed,
            G28.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

        # Confirm all 3 prior suites are pairwise disjoint
        s22_sigs, s22_seeds = G28.load_dedup_filter([], [G28.DEFAULT_TH22_GAMES_CSV])
        s24_sigs, s24_seeds = G28.load_dedup_filter([], [G28.DEFAULT_TH24_GAMES_CSV])
        s26_sigs, s26_seeds = G28.load_dedup_filter([], [G28.DEFAULT_TH26_GAMES_CSV])
        assert len(s22_seeds) == 8 and len(s24_seeds) == 8 and len(s26_seeds) == 8
        assert len(s22_seeds | s24_seeds | s26_seeds) == 24
        assert len(s22_sigs | s24_sigs | s26_sigs) == 24

    # 3. Uniform Kuhn mixture (1/4 each) verification on random behavioral policies
    assert G28.UNIFORM_MIX_WEIGHTS == (0.25, 0.25, 0.25, 0.25)
    rng = random.Random(1203999)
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
        rand_t29.append(G28.map_th_sigma_to_t29(g_th, sig))

    plans_rand = [g_th.plans(s) for s in rand_sigs]
    x_unif, _ = G28.kuhn_weighted_mix_plans(g_th, rand_sigs, G28.UNIFORM_MIX_WEIGHTS)
    for p in (0, 1):
        exp_u = 0.25 * (plans_rand[0][p] + plans_rand[1][p] + plans_rand[2][p] + plans_rand[3][p])
        assert float(np.max(np.abs(x_unif[p] - exp_u))) <= 1e-12
    nc_unif_th = float(g_th.nash_conv(x_unif) / g_th.range)

    # 4. Windows w600 (17) & w1200 (34), exact df = 7 t-CI, and ALL Y1 / Y2 / Y3 verdict branches
    assert R28.W600_CKPTS[0] == 483 and R28.W600_CKPTS[-1] == 595 and len(R28.W600_CKPTS) == 17
    assert R28.W1200_CKPTS[0] == 966 and R28.W1200_CKPTS[-1] == 1197 and len(R28.W1200_CKPTS) == 34

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.60, 0.70, 0.65, 0.55, 0.62, 0.68, 0.58, 0.64])
    ci = R28.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    assert R28.verdict_y1(dict(ci_lo=0.50, ci_hi=0.849)) == "ANNEALING CUTS QRE FLOOR"
    assert R28.verdict_y1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R28.verdict_y1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R28.verdict_y1(dict(ci_lo=1.151, ci_hi=1.40)) == "ANNEALING HURTS"

    assert R28.verdict_y2(dict(ci_lo=0.50, ci_hi=0.849)) == "STRONG MAGNET BEATS STATIC ENTROPY"
    assert R28.verdict_y2(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R28.verdict_y2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R28.verdict_y2(dict(ci_lo=1.151, ci_hi=1.40)) == "STATIC ENTROPY STILL BEATS STRONG MAGNET"

    assert R28.verdict_y3(dict(ci_lo=0.50, ci_hi=0.849)) == "ANNEALED ENTROPY BEATS STRONG MAGNET"
    assert R28.verdict_y3(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R28.verdict_y3(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R28.verdict_y3(dict(ci_lo=1.151, ci_hi=1.40)) == "STRONG MAGNET BEATS ANNEALED ENTROPY"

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
        f"dedup (trial + th22 + th24 + th26 + WL, 25 entries) verified, "
        f"uniform(1/4) Kuhn weights exact, w600(17)/w1200(34)/df=7/Y1-Y3 verdicts verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import math
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th28_run as R28

    torch.set_num_threads(1)
    assert [a["name"] for a in R28.ARMS] == [
        "ent045_static",
        "ent045_anneal",
        "mag045",
        "mag100",
    ]
    assert R28.SAVE_CKPTS == (600, 900, 1000, 1100, 1200)
    assert R28.MIX_CKPTS == (900, 1000, 1100, 1200)

    # 1. Exact annealing schedule formula checks at {1, 600, 601, 800, 1000, 1001, 1200}
    expected_schedule = {
        1: 0.045,
        600: 0.045,
        601: 0.045 + (0.005 - 0.045) * 1 / 400.0,
        800: 0.025,
        1000: 0.005,
        1001: 0.005,
        1200: 0.005,
    }
    for t_val, exp_c in expected_schedule.items():
        got_c = R28.anneal_ent_alpha(t_val)
        assert abs(got_c - exp_c) <= 1e-15, f"anneal_ent_alpha({t_val})={got_c} != {exp_c}"
    fn_ann = R28.arm_alpha_fn(R28.ARMS[1])
    for t_val, exp_c in expected_schedule.items():
        assert abs(fn_ann(t_val) - exp_c) <= 1e-15

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"sim2_a5_t2_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 2. Uniform Kuhn mixture parity vs th_games (<= 1e-12)
        plans_rand = [g_t29.plan(torch.tensor(p, dtype=torch.float64)) for p in case["rand_pols"]]
        pm_u = R28.weighted_plan_mix(plans_rand, R28.UNIFORM_WEIGHTS)
        got_u = float(g_t29.nash_conv(g_t29.policy(pm_u)))
        assert abs(got_u - case["expected_unif_nc"]) <= 1e-12, (
            f"Uniform mix mismatch: {abs(got_u - case['expected_unif_nc']):.3e}"
        )

        # 3. EXACT BIT-FOR-BIT torch.equal PARITY:
        #    Batched R = 8 learn_t28 (all 4 arms x 2 seeds) vs standalone t94_trainer.learn (R = 2)
        #    on ALL THREE static arms (ent045_static, mag045, mag100) across passes = 105
        #    (crossing the t = 100 refresh boundary with heterogeneous every={10_000, 100} and share={0.0, 0.05})!
        test_seeds = [1203991, 1203992]
        passes_par = 105
        games_par = 16
        o_base = R28.make_base_options(games=games_par)

        seeds_flat = []
        alpha_fn_r = []
        every_r = []
        share_r = []
        for arm in R28.ARMS:
            fn = R28.arm_alpha_fn(arm)
            for s in test_seeds:
                seeds_flat.append(s)
                alpha_fn_r.append(fn)
                every_r.append(arm["every"])
                share_r.append(arm["share"])

        keep_batched = {}
        rows_batched, pol_batched = R28.learn_t28(
            L.Game(str(jpath)),
            seeds_flat,
            passes_par,
            o_base,
            alpha_fn_r=alpha_fn_r,
            every_r=every_r,
            share_r=share_r,
            keep_at=(50, 100, 105),
            keep=keep_batched,
        )

        # Confirm ent045_anneal == ent045_static bit-for-bit before t=600
        assert torch.equal(pol_batched[0:2], pol_batched[2:4]), "ent045_anneal != ent045_static at t=105!"

        # Compare each static arm against standalone t94_trainer.learn (R = 2)
        marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
        dummy_exact = {t: torch.full((g_t29.NI, g_t29.A), 1.0 / g_t29.A, dtype=torch.float64) for t in marks_par}
        dummy_mixed = torch.ones(g_t29.NI, dtype=torch.bool)
        static_arm_indices = [(0, "ent045_static"), (2, "mag045"), (3, "mag100")]
        for arm_idx, arm_name in static_arm_indices:
            arm = R28.ARMS[arm_idx]
            spec = (
                f"{arm_name}=kind:net,noise:1,noisy:all,games:{games_par},"
                f"alpha:{arm['alpha_start']},share:{arm['share']},every:{arm['every']},touch:0"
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
            # Check logged rows match identically
            b_rows = [r for r in rows_batched if arm_idx * 2 <= r[0] < (arm_idx + 1) * 2]
            assert len(b_rows) == len(rows_ref)
            for br, rr in zip(b_rows, rows_ref):
                assert br[1] == rr[0] and br[2] == rr[1]  # seed, t
                assert br[3] == rr[2], f"{arm_name} t={br[2]} level mismatch: {br[3]} vs {rr[2]}"
                assert br[4] == rr[7], f"{arm_name} t={br[2]} bites mismatch"
                assert br[5] == rr[8], f"{arm_name} t={br[2]} moved20 mismatch"
                assert br[6] == rr[9], f"{arm_name} t={br[2]} spread mismatch"

        # 4. FULL 1,200-PASS LIVE INTERCEPTION CHECK (R = 4, 1 seed x 4 arms, games = 16):
        #    - Verify static uniform reference == log(1/A) bit-for-bit across ALL 1,200 passes
        #      (38,400 minibatches, drift == 0.0) for BOTH ent045_static and ent045_anneal!
        #    - Verify mag045 and mag100 DO refresh after t = 100!
        #    - Verify max |ent045_anneal - ent045_static| == 0.0 through t = 600 (saved policy + CSV rows)!
        #    - Export {600, 900, 1000, 1100, 1200} + uniform Kuhn mix {900, 1000, 1100, 1200} for post-check!
        passes_full = 1200
        expected_ref_f32 = torch.log_softmax(
            torch.where(g_t29.legal, 0.0, L.MASKED), 1
        ).to(torch.float32)
        assert float((expected_ref_f32 + math.log(5.0)).abs().max().item()) < 1e-6

        orig_loss_of = T.loss_of
        call_count = [0]
        max_static_ref_drift = [0.0]
        mag045_refreshed = [False]
        mag100_refreshed = [False]

        def checking_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            pass_idx = (call_count[0] - 1) // (2 * L.MINIBATCHES) + 1
            # Runs 0 (ent045_static) and 1 (ent045_anneal) must stay bit-for-bit uniform on ALL 1,200 passes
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
            # Runs 2 (mag045) and 3 (mag100) stay uniform through t=100 and refresh after t=100
            if pass_idx <= 100:
                for r_mag in (2, 3):
                    d_mag = float((toward[r_mag] - expected_ref_f32).abs().max().item())
                    assert d_mag <= 1e-6, f"mag run {r_mag} changed before pass 101 (pass={pass_idx}, diff={d_mag})"
            else:
                if float((toward[2] - expected_ref_f32).abs().max().item()) > 1e-3:
                    mag045_refreshed[0] = True
                if float((toward[3] - expected_ref_f32).abs().max().item()) > 1e-3:
                    mag100_refreshed[0] = True
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        keep_full = {}
        T.loss_of = checking_loss_of
        try:
            rows_full, pol_full = R28.learn_t28(
                L.Game(str(jpath)),
                [1203991] * 4,
                passes_full,
                R28.make_base_options(games=16),
                alpha_fn_r=[R28.arm_alpha_fn(a) for a in R28.ARMS],
                every_r=[a["every"] for a in R28.ARMS],
                share_r=[a["share"] for a in R28.ARMS],
                keep_at=R28.SAVE_CKPTS,
                keep=keep_full,
            )
        finally:
            T.loss_of = orig_loss_of

        expected_calls = passes_full * 2 * L.MINIBATCHES  # 1200 * 2 * 16 = 38,400
        assert call_count[0] == expected_calls, f"Expected {expected_calls} loss_of calls, got {call_count[0]}"
        assert max_static_ref_drift[0] == 0.0
        assert mag045_refreshed[0] and mag100_refreshed[0], "Positive control failed: magnet arms did not refresh!"

        # Assert exact 0.0 drift between ent045_anneal and ent045_static through t = 600
        assert torch.equal(keep_full[600][0], keep_full[600][1]), (
            f"ent045_anneal != ent045_static at t=600! diff={(keep_full[600][0] - keep_full[600][1]).abs().max().item():.3e}"
        )
        rows_r0 = {r[2]: r[3] for r in rows_full if r[0] == 0 and r[2] <= 600}
        rows_r1 = {r[2]: r[3] for r in rows_full if r[0] == 1 and r[2] <= 600}
        assert rows_r0.keys() == rows_r1.keys()
        max_pre600_row_diff = max(abs(rows_r0[t] - rows_r1[t]) for t in rows_r0)
        assert max_pre600_row_diff == 0.0, f"Pre-600 logged level drift: {max_pre600_row_diff:.3e}"

        # Assert all 4 arms finite and diverged by t = 1,200
        assert torch.isfinite(pol_full).all().item()
        d_ann = float((pol_full[1] - pol_full[0]).abs().max().item())
        d_mag045 = float((pol_full[2] - pol_full[0]).abs().max().item())
        d_mag100 = float((pol_full[3] - pol_full[2]).abs().max().item())
        assert d_ann > 1e-4, f"ent045_anneal did not diverge from ent045_static by t=1200: {d_ann}"
        assert d_mag045 > 1e-4, f"mag045 did not diverge from ent045_static: {d_mag045}"
        assert d_mag100 > 1e-4, f"mag100 did not diverge from mag045: {d_mag100}"

        # Export saved checkpoints & uniform Kuhn mixtures for post-checks against th_games
        learned_export = []
        for r_idx, arm in enumerate(R28.ARMS):
            ckpts = {}
            t29_nc = {}
            plans_mix = []
            for ck in R28.SAVE_CKPTS:
                pr = keep_full[ck][r_idx].detach().cpu().double()
                pt = pr / pr.sum(1, keepdim=True)
                ckpts[str(ck)] = pt.tolist()
                t29_nc[str(ck)] = float(g_t29.nash_conv(pt))
                if ck in R28.MIX_CKPTS:
                    plans_mix.append(g_t29.plan(pt))
            pm_u = R28.weighted_plan_mix(plans_mix, R28.UNIFORM_WEIGHTS)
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
            f"[PASS] torch checks: anneal formula exact | uniform mix parity <= 1e-12 | "
            f"batched R=8 vs t94_trainer.learn R=2 BIT-FOR-BIT torch.equal on ent045_static, mag045, mag100 (105 passes) | "
            f"static uniform ref verified bit-for-bit over ALL 1,200 passes ({call_count[0]} minibatches, drift=0.0) & mag refreshed after t=100 | "
            f"ent045_anneal == ent045_static exact through t=600 (diff=0.0), diverged at t=1200 "
            f"(|ann|={d_ann:.3e}, |mag045|={d_mag045:.3e}, |mag100-mag045|={d_mag100:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th28_games as G28
    import th28_read as R28

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G28.build_th_game(case["seed"])
    sol = G.solve(g_th, inner=True)

    max_single_err = 0.0
    max_mix_err = 0.0
    for item in learned:
        sigs_by_ck = {}
        for ck in R28.SAVE_CKPTS:
            sig = G28.map_t29_to_th_sigma(g_th, item["ckpts"][str(ck)])
            nc_ck = float(g_th.nash_conv(g_th.plans(sig)) / g_th.range)
            err_ck = abs(nc_ck - item["t29_nc"][str(ck)])
            max_single_err = max(max_single_err, err_ck)
            assert err_ck <= 1e-12, f"t={ck} parity failed on {item['arm']}: {err_ck:.3e}"
            sigs_by_ck[ck] = sig

        sigs_mix = [sigs_by_ck[ck] for ck in R28.MIX_CKPTS]
        x_mix, sig_mix = G28.kuhn_weighted_mix_plans(g_th, sigs_mix, G28.UNIFORM_MIX_WEIGHTS)
        nc_mix = float(g_th.nash_conv(x_mix) / g_th.range)
        err_mix = abs(nc_mix - item["t29_mix_nc"])
        max_mix_err = max(max_mix_err, err_mix)
        assert err_mix <= 1e-12, f"mix parity failed on {item['arm']}: {err_mix:.3e}"

        dm_m = G28.dropped_metrics(g_th, sol, sig_mix)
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
            payload = str(Path(td) / "th28_test_payload.json")
            learned = str(Path(td) / "th28_learned_policies.json")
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
        print("[ALL T28 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
