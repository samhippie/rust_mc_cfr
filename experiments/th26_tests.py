"""Unit tests for Topic T26.

Verifies before committing code or running any fresh test seed (1,200,000-1,200,799):
  1. Genuine full multi-branching 2-stage 5-action 2-type game geometry on trial block 1,200,900-1,200,999:
     NI=104, seq=261/side, L=2,500, nodes=3,125, range==2.0, LP screen (rot>=1, free=(0,0), mixed>=2),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12) on single policies AND
     exact uniform Kuhn mixture (1/4 each).
  2. Strict TB11 dedup filter:
     - Loads trial_manifest.json + results/th22-games.csv + results/th24-games.csv (all 16 prior T22+T24
       seeds & WL signatures) and skips any seed or WL-signature collision.
  3. Static uniform reference invariance:
     - Explicitly verifies via live interception of `t94_trainer.loss_of` inside `th22_run.learn_with_pool`
       for ALL passes t = 1..600 when every = 10_000 and share = 0.0 that `toward` (the reference passed
       to loss_of on every minibatch of every pass) stays BIT-FOR-BIT strictly equal to uniform
       `log_softmax(where(game.legal, 0.0, MASKED), 1) == log(1/A)`, while `mag045_ctrl` (every = 100,
       share = 0.05) DOES refresh `toward` after t = 100.
  4. Exact entropy-bonus gradient equivalence (<= 1e-6 across all network parameters):
     - Verifies `torch.autograd.grad` of `alpha * pull / spread` matches `torch.autograd.grad` of
       `(-alpha * H(pi)) / spread` (and full `L.loss_of` matches full PPO+entropy loss) to <= 1e-6 across
       ALL network parameters (both float32 and float64) for c_ent in {0.045, 0.015}.
  5. Live 4-arm smoke test (ent045_ctrl, ent045_pool_eq, ent015_pool_eq, mag045_ctrl) via
     `th22_run.learn_with_pool` (verifying direct reuse without edits), finiteness, divergence, and
     <= 1e-12 cross-verification of saved float64 checkpoints + uniform Kuhn mixtures vs th_games.
  6. Exact w300 (8 ckpts), w600 (17 ckpts), exact df = 7 t-CI (t_{0.975,7} = 2.364624...),
     and ALL W1 / W2 / W3 pre-registered verdict branches.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th26_tests.py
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
TRIAL_SEED = 1200900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th26_games as G26
    import th26_read as R26

    # 1. Find first passing trial seed in [1200900, 1200999]
    seed = TRIAL_SEED
    while True:
        meta = G26.analyze_game(seed)
        if G26.passes_screen(meta):
            break
        seed += 1
        assert seed <= G26.TRIAL_SEED_MAX, "No passing trial seed found in 1,200,900-1,200,999"

    assert meta["NI"] == 104
    assert meta["seq0"] == 261 and meta["seq1"] == 261
    assert meta["L"] == 2500
    assert meta["nodes"] == 3125
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["mixed_infosets"] >= 2

    g_th = G26.build_th_game(seed)
    t29_dict = G26.build_t29_dict(seed)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # 2. Strict dedup filter tests: trial_manifest.json + th22-games.csv + th24-games.csv
    assert G26.DEFAULT_TH22_GAMES_CSV.exists(), f"Missing {G26.DEFAULT_TH22_GAMES_CSV}"
    assert G26.DEFAULT_TH24_GAMES_CSV.exists(), f"Missing {G26.DEFAULT_TH24_GAMES_CSV}"
    prev_sigs, prev_seeds = G26.load_dedup_filter(
        [], [G26.DEFAULT_TH22_GAMES_CSV, G26.DEFAULT_TH24_GAMES_CSV]
    )
    assert len(prev_seeds) == 16 and len(prev_sigs) == 16, (
        f"Expected 16 prior T22+T24 dedup seeds & sigs, got {len(prev_seeds)}, {len(prev_sigs)}"
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # (a) trial_manifest.json + th22-games.csv + th24-games.csv dedup
        t_mjson = td_p / "trial_manifest.json"
        G26.select_and_export(
            td_p / "trial",
            seed,
            G26.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=[G26.DEFAULT_TH22_GAMES_CSV, G26.DEFAULT_TH24_GAMES_CSV],
        )
        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G26.select_and_export(
            td_p / "main",
            seed,
            G26.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=[G26.DEFAULT_TH22_GAMES_CSV, G26.DEFAULT_TH24_GAMES_CSV],
        )
        assert stats_m["initial_dedup_signatures"] == 17
        assert stats_m["initial_dedup_seeds"] == 17
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # (b) Synthetic CSV dedup test verifying a seed present in a CSV is skipped
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"sim2_a5_t2_{seed}", seed=seed))
        rows_m2, stats_m2 = G26.select_and_export(
            td_p / "main2",
            seed,
            G26.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m2.json",
            dedup_manifests=[],
            dedup_csvs=[fake_csv, G26.DEFAULT_TH22_GAMES_CSV, G26.DEFAULT_TH24_GAMES_CSV],
        )
        assert stats_m2["dup_skipped"] >= 1, "Dedup filter failed to skip CSV seed!"
        assert rows_m2[0]["seed"] != seed

        # (c) WL-signature collision skip even when seed is omitted from manifest
        t_data = json.loads(t_mjson.read_text(encoding="utf-8"))
        wl_only = dict(
            manifest=[
                dict(num_key=t_data["manifest"][0]["num_key"], col_sig=t_data["manifest"][0]["col_sig"])
            ]
        )
        wl_mjson = td_p / "wl_only.json"
        wl_mjson.write_text(json.dumps(wl_only), encoding="utf-8")
        rows_m3, stats_m3 = G26.select_and_export(
            td_p / "main3",
            seed,
            G26.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

        # (d) Confirm real T22 and T24 seeds are all present in dedup filter
        s22_sigs, s22_seeds = G26.load_dedup_filter([], [G26.DEFAULT_TH22_GAMES_CSV])
        s24_sigs, s24_seeds = G26.load_dedup_filter([], [G26.DEFAULT_TH24_GAMES_CSV])
        assert len(s22_seeds) == 8 and len(s24_seeds) == 8
        assert s22_seeds.isdisjoint(s24_seeds) and s22_sigs.isdisjoint(s24_sigs)

    # 3. Uniform Kuhn mixture (1/4 each) verification on random behavioral policies
    assert G26.UNIFORM_MIX_WEIGHTS == (0.25, 0.25, 0.25, 0.25)
    rng = random.Random(1200999)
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
        rand_t29.append(G26.map_th_sigma_to_t29(g_th, sig))

    plans_rand = [g_th.plans(s) for s in rand_sigs]
    x_unif, _ = G26.kuhn_weighted_mix_plans(g_th, rand_sigs, G26.UNIFORM_MIX_WEIGHTS)
    for p in (0, 1):
        exp_u = 0.25 * (plans_rand[0][p] + plans_rand[1][p] + plans_rand[2][p] + plans_rand[3][p])
        assert float(np.max(np.abs(x_unif[p] - exp_u))) <= 1e-12
    nc_unif_th = float(g_th.nash_conv(x_unif) / g_th.range)

    # 4. Windows w300 & w600, exact df = 7 t-CI, and ALL W1 / W2 / W3 verdict branches
    assert R26.W300_CKPTS == (245, 252, 259, 266, 273, 280, 287, 294) and len(R26.W300_CKPTS) == 8
    assert R26.W600_CKPTS[0] == 483 and R26.W600_CKPTS[-1] == 595 and len(R26.W600_CKPTS) == 17

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.60, 0.70, 0.65, 0.55, 0.62, 0.68, 0.58, 0.64])
    ci = R26.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    assert R26.verdict_w1(dict(ci_lo=0.50, ci_hi=0.849)) == "POOL HELPS WITH ENTROPY"
    assert R26.verdict_w1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R26.verdict_w1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R26.verdict_w1(dict(ci_lo=1.151, ci_hi=1.40)) == "POOL HURTS WITH ENTROPY"

    assert R26.verdict_w2(dict(ci_lo=0.50, ci_hi=0.849)) == "MAGNET BEATS ENTROPY"
    assert R26.verdict_w2(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R26.verdict_w2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R26.verdict_w2(dict(ci_lo=1.151, ci_hi=1.40)) == "ENTROPY BEATS MAGNET"

    assert R26.verdict_w3(dict(ci_lo=0.50, ci_hi=0.849)) == "ENT+POOL+MIX BEATS MAGNET"
    assert R26.verdict_w3(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R26.verdict_w3(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R26.verdict_w3(dict(ci_lo=1.151, ci_hi=1.40)) == "MAGNET BEATS ENT+POOL+MIX"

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
        f"dedup (trial_manifest + th22-games.csv + th24-games.csv + WL, 17 entries) verified, "
        f"uniform(1/4) Kuhn weights exact, w300(8)/w600(17)/df=7/W1-W3 verdicts verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import math
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th22_run as R22
    import th26_run as R26

    torch.set_num_threads(1)
    assert R26.learn_with_pool is R22.learn_with_pool, "th26_run must reuse th22_run.learn_with_pool directly!"
    assert [a["name"] for a in R26.ARMS] == [
        "ent045_ctrl",
        "ent045_pool_eq",
        "ent015_pool_eq",
        "mag045_ctrl",
    ]

    # Verify static uniform options on all 3 entropy arms
    for arm in R26.ARMS[:3]:
        o = R26.make_options(arm)
        assert o["every"] == 10_000 and o["share"] == 0.0 and o["fall"] == 0
        assert all(t % o["every"] != 0 for t in range(1, 601))
    o_mag = R26.make_options(R26.ARMS[3])
    assert o_mag["alpha"] == 0.045 and o_mag["every"] == 100 and o_mag["share"] == 0.05

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"sim2_a5_t2_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. Uniform Kuhn mixture parity vs th_games (<= 1e-12)
        plans_rand = [g_t29.plan(torch.tensor(p, dtype=torch.float64)) for p in case["rand_pols"]]
        pm_u = R26.weighted_plan_mix(plans_rand, R26.UNIFORM_WEIGHTS)
        got_u = float(g_t29.nash_conv(g_t29.policy(pm_u)))
        assert abs(got_u - case["expected_unif_nc"]) <= 1e-12, (
            f"Uniform mix mismatch: {abs(got_u - case['expected_unif_nc']):.3e}"
        )

        # 2. EXACT GRADIENT EQUIVALENCE TEST (<= 1e-6 across all network parameters):
        #    Compare torch.autograd.grad of (alpha * pull / spread) vs ((-alpha * H(pi)) / spread),
        #    AND full L.loss_of vs explicit PPO + entropy loss, in BOTH float32 (training dtype) and float64!
        grad_errs = {}
        for dtype_name, real in (("float32", torch.float32), ("float64", torch.float64)):
            g_test = L.Game(str(jpath))
            g_test.final = g_test.final.float()
            model = L.Network(g_test, [1200991, 1200992])
            if real == torch.float64:
                model.double()
            model.x = model.x.to(real)
            torch.manual_seed(1200995)
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.35 * torch.randn_like(p))
            params = list(model.parameters())
            R = 2

            with torch.no_grad():
                logits0, values0 = model()
                old = torch.log_softmax(
                    torch.where(g_test.legal, logits0 + 0.3 * torch.randn_like(logits0), L.MASKED), 2
                )
            if real == torch.float32:
                reference = torch.log_softmax(
                    torch.where(g_test.legal, 0.0, L.MASKED), 1
                ).to(real).repeat(R, 1, 1)
            else:
                reference = torch.log_softmax(
                    torch.where(
                        g_test.legal,
                        torch.tensor(0.0, dtype=real),
                        torch.tensor(L.MASKED, dtype=real),
                    ),
                    1,
                ).repeat(R, 1, 1)

            # Confirm reference entries equal log(1/|A_I|) at every legal action
            legal_counts = g_test.legal.sum(1, keepdim=True).to(real)
            expected_log_u = (-legal_counts.log()).expand_as(g_test.legal)
            max_ref_err = float((reference[0][g_test.legal] - expected_log_u[g_test.legal]).abs().max().item())
            assert max_ref_err <= (1e-6 if real == torch.float32 else 1e-15), f"ref != log(1/A): {max_ref_err}"

            # Also verify T.with_share is a no-op on uniform reference (within dtype precision)
            ref_shared = T.with_share(g_test, reference, 0.05)
            max_share_noop = float((ref_shared[g_test.legal.expand_as(ref_shared)] - reference[g_test.legal.expand_as(reference)]).abs().max().item())
            assert max_share_noop <= (1e-6 if real == torch.float32 else 1e-15)

            # Build realistic minibatch
            alpha = torch.tensor([0.045, 0.015], dtype=real)
            spread = torch.tensor([0.27, 0.34], dtype=real)
            parts = []
            gen = torch.Generator().manual_seed(1200996)
            for r in range(R):
                chances = g_test.reach(g_test.plan(old[r].double().exp()))
                ends = chances.cumsum(0)
                leaves = torch.searchsorted(
                    ends, torch.rand(128, dtype=torch.float64, generator=gen) * ends[-1], right=True
                ).clamp_max(g_test.L - 1)
                adv, ret = L.advantages(g_test, values0[r].float())
                adv, ret = adv.to(real), ret.to(real)
                w = torch.bincount(leaves, minlength=g_test.L).to(real)[:, None]
                parts.append(T.sums(g_test, adv, ret, w, real))
            up, down, visits, returns = (torch.stack(x, 1)[0] for x in zip(*parts))

            # (a) Isolated regularization term: alpha * pull / spread vs (-alpha * H(pi)) / spread
            logits_a, _ = model()
            logp_a = torch.log_softmax(torch.where(g_test.legal, logits_a, L.MASKED), 2)
            n_vis = visits.sum(1)
            pull_term = (visits * (logp_a.exp() * (logp_a - reference)).sum(2)).sum(1) / n_vis
            loss_pull = (alpha * pull_term) / spread
            g_pull = torch.autograd.grad(loss_pull.sum(), params)

            logits_b, _ = model()
            logp_b = torch.log_softmax(torch.where(g_test.legal, logits_b, L.MASKED), 2)
            probs_b = logp_b.exp()
            entropy_i = -(probs_b * torch.where(g_test.legal, logp_b, torch.zeros_like(logp_b))).sum(2)
            ent_term = (visits * entropy_i).sum(1) / n_vis
            loss_ent = (-alpha * ent_term) / spread
            g_ent = torch.autograd.grad(loss_ent.sum(), params)

            # Confirm loss values differ ONLY by alpha * log(|A_I|) / spread constant
            log_a_const = (visits * legal_counts.squeeze(1).log()[None, :]).sum(1) / n_vis
            val_diff = float(((loss_pull - loss_ent) - (alpha * log_a_const / spread)).abs().max().item())
            assert val_diff <= (1e-6 if real == torch.float32 else 1e-14), f"KL vs -H+logA diff: {val_diff}"

            max_abs_iso = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g_pull, g_ent))
            flat_a = torch.cat([g.flatten() for g in g_pull])
            flat_b = torch.cat([g.flatten() for g in g_ent])
            rel_iso = float(((flat_a - flat_b).norm() / flat_b.norm()).item())
            assert max_abs_iso <= 1e-6, f"{dtype_name} isolated grad max_abs={max_abs_iso:.3e} > 1e-6!"

            # (b) Full PPO loss: L.loss_of vs explicit PPO + (-alpha * H(pi)) / spread
            loss_full_kl = L.loss_of(g_test, model, old, reference, spread, alpha, up, down, visits, returns)
            g_full_kl = torch.autograd.grad(loss_full_kl.sum(), params)

            logits_c, vals_c = model()
            logp_c = torch.log_softmax(torch.where(g_test.legal, logits_c, L.MASKED), 2)
            ratio_c = (logp_c - old).exp().flatten(1)
            gain_c = (ratio_c.clamp_max(1 + L.CLIP) * up + ratio_c.clamp_min(1 - L.CLIP) * down).sum(1) / n_vis
            ent_c = -(logp_c.exp() * torch.where(g_test.legal, logp_c, torch.zeros_like(logp_c))).sum(2)
            ent_mean_c = (visits * ent_c).sum(1) / n_vis
            err_c = (visits * vals_c * vals_c - 2 * returns * vals_c).sum(1) / n_vis
            loss_full_ent = (-alpha * ent_mean_c - gain_c) / spread + L.VALUE * err_c
            g_full_ent = torch.autograd.grad(loss_full_ent.sum(), params)

            max_abs_full = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g_full_kl, g_full_ent))
            assert max_abs_full <= 1e-6, f"{dtype_name} full grad max_abs={max_abs_full:.3e} > 1e-6!"
            grad_errs[dtype_name] = dict(max_abs_iso=max_abs_iso, rel_iso=rel_iso, max_abs_full=max_abs_full)

        # 3. LIVE FULL 600-PASS REFERENCE INVARIANCE CHECK inside th22_run.learn_with_pool!
        #    Intercept T.loss_of without editing t94_trainer.py or th22_run.py to confirm `toward`
        #    is BIT-FOR-BIT identical to log(1/A) on EVERY minibatch of EVERY pass t = 1..600!
        passes_full = 600
        marks_full = [t for t in range(1, passes_full + 1) if t % 7 == 0 or t % 100 == 0]
        _, _, _, exact_full_ent = T.run(
            g_t29, alpha=0.045, every=10_000, passes=passes_full, keep=set(marks_full)
        )
        mixed_full_ent = T.mixed_infosets(g_t29, exact_full_ent[marks_full[-1]])

        expected_ref_f32 = torch.log_softmax(
            torch.where(g_t29.legal, 0.0, L.MASKED), 1
        ).to(torch.float32).repeat(1, 1, 1)
        # Verify exact value == -log(5) everywhere since all 5 actions are legal in every infoset
        assert float((expected_ref_f32 + math.log(5.0)).abs().max().item()) < 1e-6

        orig_loss_of = T.loss_of
        call_count = [0]
        max_ref_drift = [0.0]

        def checking_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            if not torch.equal(toward, expected_ref_f32):
                diff = float((toward - expected_ref_f32).abs().max().item())
                raise AssertionError(
                    f"Static uniform reference changed at loss_of call #{call_count[0]}! max_diff={diff:.3e}"
                )
            max_ref_drift[0] = max(max_ref_drift[0], float((toward - expected_ref_f32).abs().max().item()))
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        arm_ref_test = dict(R26.ARMS[0], games=16)  # ent045_ctrl with every=10_000, share=0.0, full 600 passes
        T.loss_of = checking_loss_of
        try:
            R26.run_arm(
                L.Game(str(jpath)), [1200991], passes_full, arm_ref_test, exact_full_ent, mixed_full_ent, keep_at=(600,)
            )
        finally:
            T.loss_of = orig_loss_of

        expected_calls = passes_full * 2 * L.MINIBATCHES  # 600 passes * 2 rounds * 16 minibatches = 19,200
        assert call_count[0] == expected_calls, f"Expected {expected_calls} loss_of calls, got {call_count[0]}"
        assert max_ref_drift[0] == 0.0

        # Confirm positive control: mag045_ctrl (every=100, share=0.05) DOES update `toward` after pass 100!
        passes_mag = 105
        marks_mag = [t for t in range(1, passes_mag + 1) if t % 7 == 0 or t % 100 == 0]
        _, _, _, exact_mag = T.run(g_t29, alpha=0.045, every=100, passes=passes_mag, keep=set(marks_mag))
        mixed_mag = T.mixed_infosets(g_t29, exact_mag[marks_mag[-1]])
        mag_calls = [0]
        mag_saw_changed = [False]

        def checking_mag_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
            mag_calls[0] += 1
            pass_idx = (mag_calls[0] - 1) // (2 * L.MINIBATCHES) + 1
            diff = float((toward - expected_ref_f32).abs().max().item())
            if pass_idx <= 100:
                assert diff <= 1e-6, f"mag045_ctrl changed before pass 101 (pass={pass_idx}, diff={diff})"
            else:
                if diff > 1e-3:
                    mag_saw_changed[0] = True
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        T.loss_of = checking_mag_loss_of
        try:
            R26.run_arm(
                L.Game(str(jpath)), [1200991], passes_mag, dict(R26.ARMS[3], games=16), exact_mag, mixed_mag, keep_at=(105,)
            )
        finally:
            T.loss_of = orig_loss_of
        assert mag_saw_changed[0], "Positive control failed: mag045_ctrl did not refresh reference after pass 100!"

        # 4. Live 4-arm smoke run + divergence + export checkpoints & uniform Kuhn mixtures for post-check
        passes = 21
        marks = {7, 14, 21}
        keep_ck = (12, 15, 18, 21)
        exact_short = {}
        learned_export = []
        arm_pols = {}
        for arm_base in R26.ARMS:
            ev_short = 10_000 if arm_base["every"] == 10_000 else 10
            arm_t = dict(arm_base, every=ev_short, pool_from=6, pool_every=3, pool_size=4)
            key = (arm_t["alpha"], arm_t["every"])
            if key not in exact_short:
                _, _, _, exact_short[key] = T.run(
                    g_t29, alpha=arm_t["alpha"], every=arm_t["every"], passes=passes, keep=marks
                )
            mx = T.mixed_infosets(g_t29, exact_short[key][21])
            rows_a, pol_a, kept_a, plog_a, _ = R26.run_arm(
                L.Game(str(jpath)), [1200991], passes, arm_t, exact_short[key], mx, keep_at=keep_ck
            )
            assert torch.isfinite(pol_a).all().item()
            if arm_t["pool_frac"] > 0.0:
                assert [x[0] for x in plog_a] == [6, 9, 12, 15, 18, 21]
                assert [x[1] for x in plog_a] == [1, 2, 3, 4, 4, 4]
                assert plog_a[0][2] is False and all(x[2] is True for x in plog_a[1:])
            arm_pols[arm_t["name"]] = pol_a

            ckpts = {}
            plans_l = []
            for ck in keep_ck:
                pr = kept_a[ck][0].detach().cpu().double()
                pt = pr / pr.sum(1, keepdim=True)
                ckpts[str(ck)] = pt.tolist()
                plans_l.append(g_t29.plan(pt))
            pm_u = R26.weighted_plan_mix(plans_l, R26.UNIFORM_WEIGHTS)
            learned_export.append(
                dict(
                    arm=arm_t["name"],
                    ckpts=ckpts,
                    t29_t21_nc=float(g_t29.nash_conv(torch.tensor(ckpts["21"], dtype=torch.float64))),
                    t29_mix_nc=float(g_t29.nash_conv(g_t29.policy(pm_u))),
                )
            )

        d_pool = float((arm_pols["ent045_pool_eq"] - arm_pols["ent045_ctrl"]).abs().max().item())
        d_ent = float((arm_pols["ent015_pool_eq"] - arm_pols["ent045_pool_eq"]).abs().max().item())
        d_mag = float((arm_pols["mag045_ctrl"] - arm_pols["ent045_ctrl"]).abs().max().item())
        assert d_pool > 1e-4, f"ent045_pool_eq did not diverge from ent045_ctrl: {d_pool}"
        assert d_ent > 1e-4, f"ent015_pool_eq did not diverge from ent045_pool_eq: {d_ent}"
        assert d_mag > 1e-4, f"mag045_ctrl did not diverge from ent045_ctrl: {d_mag}"

        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")
        print(
            f"[PASS] torch checks: uniform mix parity <= 1e-12 | "
            f"grad equiv f32(iso_max={grad_errs['float32']['max_abs_iso']:.3e}, full_max={grad_errs['float32']['max_abs_full']:.3e}) "
            f"f64(iso_max={grad_errs['float64']['max_abs_iso']:.3e}, full_max={grad_errs['float64']['max_abs_full']:.3e}) all <= 1e-6 | "
            f"static uniform ref verified bit-for-bit over ALL 600 passes ({call_count[0]} minibatches, drift=0.0) & mag045 refreshed after t=100 | "
            f"4 live arms finite & distinct (|pool|={d_pool:.3e}, |ent|={d_ent:.3e}, |mag|={d_mag:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th26_games as G26

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G26.build_th_game(case["seed"])
    sol = G.solve(g_th, inner=True)

    max_single_err = 0.0
    max_mix_err = 0.0
    for item in learned:
        sigs = [G26.map_t29_to_th_sigma(g_th, item["ckpts"][str(ck)]) for ck in (12, 15, 18, 21)]
        nc_21 = float(g_th.nash_conv(g_th.plans(sigs[-1])) / g_th.range)
        err_21 = abs(nc_21 - item["t29_t21_nc"])
        max_single_err = max(max_single_err, err_21)
        assert err_21 <= 1e-12

        x_mix, sig_mix = G26.kuhn_weighted_mix_plans(g_th, sigs, G26.UNIFORM_MIX_WEIGHTS)
        nc_mix = float(g_th.nash_conv(x_mix) / g_th.range)
        err_mix = abs(nc_mix - item["t29_mix_nc"])
        max_mix_err = max(max_mix_err, err_mix)
        assert err_mix <= 1e-12

        dm_m = G26.dropped_metrics(g_th, sol, sig_mix)
        assert 0.0 <= dm_m["dropped_1e3"] <= dm_m["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 4 live arms verified "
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
            payload = str(Path(td) / "th26_test_payload.json")
            learned = str(Path(td) / "th26_learned_policies.json")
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
        print("[ALL T26 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
