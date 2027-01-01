"""Unit tests for Topic T34 (Trunk Width Scaling 64->128->256 & Matched-LR Separate Value MLP
on Skewed Rare-Type S=8 Ladders).

Verifies all 5 pre-registered test suites BEFORE committing code or running trial/main:
  Suite 1 (Trainer parity):
    - Bit-for-bit torch.equal parity between learn_vmlp running a shared L.Network and native
      t94_trainer.learn (w64_shared) over 105 passes (crossing t = 100 refresh): final policy,
      intermediate checkpoints (50, 100, 105), and every logged row metric (level, norm_bites,
      moved20, spread).
    - Also verifies dummy-exact_policies vs T.run-fed T.learn bit-for-bit parity on native arms.
  Suite 2 (SeparateValueMLP architectural isolation & exact parameter counts):
    - Zero gradient flows from value loss into policy_net (torch.autograd.grad all None) and
      non-zero gradient flows into value_net.
    - Zero gradient flows from policy/KL loss into value_net (torch.autograd.grad all None) and
      non-zero gradient flows into policy_net.
    - SeparateValueMLP output shapes: logits (R, 64, 2), values (R, 64) (squeezed [..., 0]).
    - Exact parameter counts per run across all 5 arms:
        w64_shared   =  5,251 (1.00x)
        own64_shared =  8,515 (1.62x)
        w64_vmlp     = 10,307 (1.96x)
        w128_shared  = 18,691 (3.56x)
        w256_shared  = 70,147 (13.36x)
      and strict ordering w64_shared < own64_shared < w64_vmlp < w128_shared < w256_shared.
  Suite 3 (B3 fresh L.Game input isolation):
    - Running own64_shared FIRST receives exact torch.eye(64, dtype=torch.float32) ((64, 64)),
      while w64_shared, w128_shared, w256_shared, and w64_vmlp run AFTER receive uncontaminated
      factored (64, 13) inputs matching a fresh L.Game(json_path).inputs bit-for-bit.
  Suite 4 (Arm distinctness & global state restoration):
    - All 5 arms finite & strictly distinct across all 10/10 pairs at t = 105 (max_diff > 1e-6).
    - L.LAMBDA, L.CLIP, and L.WIDTH restored in try ... finally (both normal return and exception).
  Suite 5 (Geometry, post-learned parity, dedup 40->41, and exhaustive 27/27 R1-R8 partition):
    - Trial block geometry (1,212,900-1,212,999): nodes=785, NI=64, L=400, range==2.0,
      exact cond_expl(0..3) decomposition <= 1e-12, and t29 vs th_games NashConv parity <= 1e-12
      on LP equilibrium, random strategy, and all 5 live 105-pass trained arms (plus <= 1e-6 vs CSV).
    - Deterministic dedup loading th18 + th20 + th31 + th32-b + th33 (40 -> 41 with trial),
      unconditional FileNotFoundError on missing CSV or manifest, CSV collision skip, WL-only skip.
    - Exact w600 (17 ckpts), w300 (8 ckpts), df=7 t-CI (t_{0.975,7}=2.364624...), all EE1/EE2/EE3
      boundary branches, and exhaustive 27/27 (EE1, EE2, EE3) triples mapping to exact R1-R8 counts
      (R1:6, R2:3, R3:6, R4:3, R5:6, R6:1, R7:1, R8:1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th34_tests.py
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
from collections import Counter
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

TORCH_PYTHON = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
TRIAL_SEED = 1212900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th34_games as G34
    import th34_read as R34

    # 1. Find first passing trial seed in [1212900, 1212999]
    seed = TRIAL_SEED
    while True:
        meta = G34.analyze_game(G34.STAGES, seed, p_type=G34.P_TYPE)
        if G34.passes_screen(meta):
            break
        seed += 1
        assert seed <= G34.TRIAL_SEED_MAX, "No passing trial seed found in 1,212,900-1,212,999"

    assert meta["nodes"] == 785
    assert meta["NI"] == 64
    assert meta["L"] == 400
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["reach_last"] >= 0.10

    g_th = G34.build_th_game(G34.STAGES, seed, p_type=G34.P_TYPE)
    t29_dict = G34.build_t29_dict(G34.STAGES, seed, p_type=G34.P_TYPE)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # Exact cond_expl_by_type on LP equilibrium and random behavioral strategy
    ce_sol = G34.cond_expl_by_type(g_th, sol.sigma, p_type=G34.P_TYPE)
    assert ce_sol["decomp_err"] <= 1e-12
    assert max(ce_sol["cond_expl"]) <= 1e-12

    rng = random.Random(1212999)
    rand_sig = [np.ones(side.n, dtype=float) for side in g_th.side]
    for p, side in enumerate(g_th.side):
        for i in range(side.m):
            w0 = rng.uniform(0.05, 2.0)
            w1 = rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig[p][s0] = w0 / (w0 + w1)
            rand_sig[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand = G34.cond_expl_by_type(g_th, rand_sig, p_type=G34.P_TYPE)
    assert ce_rand["decomp_err"] <= 1e-12 and ce_rand["nash_conv"] > 1e-4

    # 2. Strict dedup filter tests: th18 + th20 + th31 + th32-b + th33 = 40 -> +trial = 41
    prior_csvs = list(G34.DEFAULT_PRIOR_CSVS)
    assert len(prior_csvs) == 5
    for p in prior_csvs:
        assert p.exists(), f"Missing prior games table: {p}"

    prev_sigs, prev_seeds = G34.load_dedup_filter([], prior_csvs)
    assert len(prev_seeds) == 40 and len(prev_sigs) == 40, (
        f"Expected 40 prior T18+T20+T31+T32-B+T33 dedup seeds & sigs, got {len(prev_seeds)}, {len(prev_sigs)}"
    )

    per_file_sets = [G34.load_dedup_filter([], [p]) for p in prior_csvs]
    assert all(len(s) == 8 and len(k) == 8 for k, s in per_file_sets)

    # Unconditional FileNotFoundError on missing prior CSV or manifest
    missing_path = Path(tempfile.gettempdir()) / "definitely_missing_th34_dedup_file.csv"
    if missing_path.exists():
        missing_path.unlink()
    raised_fnf = False
    try:
        G34.load_dedup_filter([], [missing_path])
    except FileNotFoundError:
        raised_fnf = True
    assert raised_fnf, "load_dedup_filter MUST raise FileNotFoundError on missing CSV!"

    raised_fnf_m = False
    try:
        G34.load_dedup_filter([missing_path], [])
    except FileNotFoundError:
        raised_fnf_m = True
    assert raised_fnf_m, "load_dedup_filter MUST raise FileNotFoundError on missing manifest!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_mjson = td_p / "trial_manifest.json"
        rows_t, stats_t = G34.select_and_export(
            td_p / "trial",
            seed,
            G34.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=prior_csvs,
        )
        assert stats_t["initial_dedup_signatures"] == 40
        assert stats_t["initial_dedup_seeds"] == 40
        assert rows_t[0]["seed"] == seed

        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G34.select_and_export(
            td_p / "main",
            seed,
            G34.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=prior_csvs,
        )
        assert stats_m["initial_dedup_signatures"] == 41
        assert stats_m["initial_dedup_seeds"] == 41
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # Synthetic CSV collision skip
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "stages", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"ladder_s8_{seed}", stages=8, seed=seed))
        rows_m2, stats_m2 = G34.select_and_export(
            td_p / "main2",
            seed,
            G34.TRIAL_SEED_MAX,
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
        rows_m3, stats_m3 = G34.select_and_export(
            td_p / "main3",
            seed,
            G34.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

    # 3. Windows w600 (17) & w300 (8), exact df = 7 t-CI, ALL EE1/EE2/EE3 verdicts & 27/27 R1-R8 partition
    assert R34.W600_CKPTS[0] == 483 and R34.W600_CKPTS[-1] == 595 and len(R34.W600_CKPTS) == 17
    assert R34.W300_CKPTS[0] == 245 and R34.W300_CKPTS[-1] == 294 and len(R34.W300_CKPTS) == 8

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.65, 0.72, 0.68, 0.70, 0.62, 0.74, 0.66, 0.69])
    ci = R34.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    # EE1 boundary branches
    assert R34.verdict_ee1(dict(ci_lo=0.50, ci_hi=0.849)) == "WIDTH HELPS"
    assert R34.verdict_ee1(dict(ci_lo=0.70, ci_hi=0.851)) == "UNDECIDED"
    assert R34.verdict_ee1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R34.verdict_ee1(dict(ci_lo=1.151, ci_hi=1.60)) == "WIDTH HURTS"

    # EE2 boundary branches
    assert R34.verdict_ee2(dict(ci_lo=0.20, ci_hi=0.499)) == "WIDTH SLASHES RARE"
    assert R34.verdict_ee2(dict(ci_lo=0.30, ci_hi=0.501)) == "UNDECIDED"
    assert R34.verdict_ee2(dict(ci_lo=0.80, ci_hi=1.499)) == "UNDECIDED"
    assert R34.verdict_ee2(dict(ci_lo=1.501, ci_hi=2.50)) == "WIDTH HURTS RARE"

    # EE3 boundary branches
    assert R34.verdict_ee3(dict(ci_lo=0.50, ci_hi=0.849)) == "SEPARATE VMLP HELPS"
    assert R34.verdict_ee3(dict(ci_lo=0.70, ci_hi=0.851)) == "UNDECIDED"
    assert R34.verdict_ee3(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R34.verdict_ee3(dict(ci_lo=1.151, ci_hi=1.60)) == "SEPARATE VMLP HURTS"

    # Exhaustive 27/27 (EE1, EE2, EE3) triples -> exactly one of R1-R8
    row_counts = Counter()
    total_triples = 0
    for e1 in R34.EE1_VALUES:
        for e2 in R34.EE2_VALUES:
            for e3 in R34.EE3_VALUES:
                out = R34.map_combined_outcome(e1, e2, e3)
                assert out["row"] in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")
                row_counts[out["row"]] += 1
                total_triples += 1
    assert total_triples == 27
    expected_counts = dict(R1=6, R2=3, R3=6, R4=3, R5=6, R6=1, R7=1, R8=1)
    assert dict(row_counts) == expected_counts, f"Unexpected R1-R8 counts: {dict(row_counts)}"

    # Spot-check every row R1..R8
    assert R34.map_combined_outcome("WIDTH HELPS", "WIDTH HURTS RARE", "UNDECIDED")["row"] == "R1"
    assert R34.map_combined_outcome("WIDTH HURTS", "WIDTH SLASHES RARE", "SEPARATE VMLP HELPS")["row"] == "R1"
    assert R34.map_combined_outcome("WIDTH HELPS", "WIDTH SLASHES RARE", "SEPARATE VMLP HELPS")["row"] == "R2"
    assert R34.map_combined_outcome("UNDECIDED", "WIDTH SLASHES RARE", "SEPARATE VMLP HURTS")["row"] == "R3"
    assert R34.map_combined_outcome("WIDTH HURTS", "UNDECIDED", "SEPARATE VMLP HELPS")["row"] == "R4"
    assert R34.map_combined_outcome("UNDECIDED", "WIDTH HURTS RARE", "UNDECIDED")["row"] == "R5"
    assert R34.map_combined_outcome("UNDECIDED", "UNDECIDED", "SEPARATE VMLP HELPS")["row"] == "R6"
    assert R34.map_combined_outcome("UNDECIDED", "UNDECIDED", "SEPARATE VMLP HURTS")["row"] == "R7"
    assert R34.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R8"

    payload = dict(
        seed=seed,
        t29_dict=t29_dict,
        sol_pol=G34.map_th_sigma_to_t29(g_th, sol.sigma),
        rand_pol=G34.map_th_sigma_to_t29(g_th, rand_sig),
        expected_rand_nc=ce_rand["nash_conv"],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, nodes=785, NI=64, L=400, range==2.0, "
        f"rot={meta['rot']}, reach_last={meta['reach_last']:.3f}, "
        f"cond_expl decomp<=1e-12, dedup (40->41 + FileNotFoundError + CSV + WL-only) verified, "
        f"w600(17)/w300(8)/df=7/EE1-EE3 + 27/27 R1-R8 partition verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th34_run as R34

    torch.set_num_threads(1)
    assert [a["name"] for a in R34.ARMS] == [
        "w64_shared",
        "w128_shared",
        "w256_shared",
        "w64_vmlp",
        "own64_shared",
    ]
    arm_by_name = {a["name"]: a for a in R34.ARMS}

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"ladder_s8_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_ref_orig = L.Game(str(jpath))
        orig_factored_inputs = g_ref_orig.inputs.clone()
        assert tuple(orig_factored_inputs.shape) == (64, 13)
        eye64 = torch.eye(64, dtype=torch.float32)

        # 0. NashConv parity vs th_games (<= 1e-12) on LP & random behavioral policy
        sol_nc = float(g_ref_orig.nash_conv(torch.tensor(case["sol_pol"], dtype=torch.float64)))
        assert sol_nc <= 1e-12, f"LP NashConv in t29_learn too large: {sol_nc}"
        rand_nc = float(g_ref_orig.nash_conv(torch.tensor(case["rand_pol"], dtype=torch.float64)))
        assert abs(rand_nc - case["expected_rand_nc"]) <= 1e-12, (
            f"Random policy NashConv parity FAILED: diff={abs(rand_nc - case['expected_rand_nc']):.3e}"
        )

        # Suite 2a: Exact parameter counts per run across all 5 arms
        param_seeds = [1212991, 1212992]
        observed_params = {}
        for arm in R34.ARMS:
            g_p = L.Game(str(jpath))
            if arm["kind"] == "own":
                g_p.inputs = eye64.clone()
            orig_w = L.WIDTH
            try:
                L.WIDTH = arm["width"]
                if arm["runner"] == "vmlp":
                    m = R34.SeparateValueMLP(g_p, param_seeds, width=arm["width"])
                else:
                    m = L.Network(g_p, param_seeds)
            finally:
                L.WIDTH = orig_w
            ppr = R34.count_params_per_run(m, len(param_seeds))
            observed_params[arm["name"]] = ppr
            assert ppr == R34.EXPECTED_PARAMS_PER_RUN[arm["name"]], (
                f"Param count mismatch on {arm['name']}: got {ppr}, expected {R34.EXPECTED_PARAMS_PER_RUN[arm['name']]}"
            )
        assert (
            observed_params["w64_shared"] == 5_251
            and observed_params["own64_shared"] == 8_515
            and observed_params["w64_vmlp"] == 10_307
            and observed_params["w128_shared"] == 18_691
            and observed_params["w256_shared"] == 70_147
        )
        assert (
            observed_params["w64_shared"]
            < observed_params["own64_shared"]
            < observed_params["w64_vmlp"]
            < observed_params["w128_shared"]
            < observed_params["w256_shared"]
        )

        # Suite 2b: Strict zero cross-trunk gradient isolation on SeparateValueMLP (w64_vmlp)
        g_iso = L.Game(str(jpath))
        vmlp = R34.SeparateValueMLP(g_iso, param_seeds, width=64)
        logits, vals = vmlp()
        assert tuple(logits.shape) == (len(param_seeds), g_iso.NI, g_iso.A), f"Bad logits shape {logits.shape}"
        assert tuple(vals.shape) == (len(param_seeds), g_iso.NI), f"Bad values shape {vals.shape}"

        # Pure value loss -> ZERO gradient into policy_net, NON-ZERO into value_net
        target_v = torch.linspace(-0.5, 0.5, vals.numel()).view_as(vals)
        v_loss = ((vals - target_v) ** 2).mean()
        g_pol_from_v = torch.autograd.grad(v_loss, vmlp.policy_parameters(), retain_graph=True, allow_unused=True)
        g_val_from_v = torch.autograd.grad(v_loss, vmlp.value_parameters(), retain_graph=True, allow_unused=False)
        assert all(g is None for g in g_pol_from_v), "Value loss leaked gradient into policy_net!"
        assert all(g.abs().max().item() > 0.0 for g in g_val_from_v), "Value loss had zero gradient on value_net!"

        # Pure policy/KL loss -> ZERO gradient into value_net, NON-ZERO into policy_net
        logp = torch.log_softmax(torch.where(g_iso.legal, logits, L.MASKED), 2)
        ref_logp = torch.log_softmax(torch.where(g_iso.legal, 0.0, L.MASKED), 1).repeat(len(param_seeds), 1, 1)
        p_loss = (logp.exp() * (logp - ref_logp)).sum() + (logp * torch.linspace(-0.2, 0.3, logp.numel()).view_as(logp)).sum()
        g_val_from_p = torch.autograd.grad(p_loss, vmlp.value_parameters(), retain_graph=True, allow_unused=True)
        g_pol_from_p = torch.autograd.grad(p_loss, vmlp.policy_parameters(), retain_graph=False, allow_unused=False)
        assert all(g is None for g in g_val_from_p), "Policy/KL loss leaked gradient into value_net!"
        assert all(g.abs().max().item() > 0.0 for g in g_pol_from_p), "Policy/KL loss had zero gradient on policy_net!"

        # Suite 4a: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH (normal & exception)
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 99
        try:
            for tag in ("w64_shared", "w128_shared", "w64_vmlp"):
                R34.run_arm(jpath, arm_by_name[tag], seeds=[1212991], passes=1, games=16)
                assert L.LAMBDA == 0.77, f"L.LAMBDA not restored after {tag}: {L.LAMBDA}"
                assert L.CLIP == 0.33, f"L.CLIP not restored after {tag}: {L.CLIP}"
                assert L.WIDTH == 99, f"L.WIDTH not restored after {tag}: {L.WIDTH}"

            # Also verify restoration on exception
            raised_exc = False
            try:
                bad_arm = dict(arm_by_name["w64_shared"], runner="boom")
                R34.run_arm(jpath, bad_arm, seeds=[1212991], passes=1, games=16)
            except ValueError:
                raised_exc = True
            assert raised_exc
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 99
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # Suite 3: B3 fresh L.Game input isolation (run own64_shared FIRST, then all factored arms AFTER)
        observed_inputs = {}
        orig_net_init = L.Network.__init__
        orig_vmlp_init = R34.SeparateValueMLP.__init__
        current_tag = [None]

        def spy_net_init(self, game, seeds):
            observed_inputs[current_tag[0]] = game.inputs.clone()
            return orig_net_init(self, game, seeds)

        def spy_vmlp_init(self, game, seeds, width=64, value_seed_offset=R34.VMLP_VALUE_SEED_OFFSET):
            observed_inputs[current_tag[0]] = game.inputs.clone()
            return orig_vmlp_init(self, game, seeds, width=width, value_seed_offset=value_seed_offset)

        L.Network.__init__ = spy_net_init
        R34.SeparateValueMLP.__init__ = spy_vmlp_init
        try:
            for tag in ("own64_shared", "w64_shared", "w128_shared", "w256_shared", "w64_vmlp"):
                current_tag[0] = tag
                g_arm, _, _, _, _ = R34.run_arm(
                    jpath, arm_by_name[tag], seeds=[1212991], passes=1, games=16
                )
                if tag == "own64_shared":
                    assert tuple(g_arm.inputs.shape) == (64, 64)
                    assert torch.equal(g_arm.inputs, eye64)
                    assert torch.equal(observed_inputs[tag], eye64)
                else:
                    assert tuple(g_arm.inputs.shape) == (64, 13)
                    assert torch.equal(g_arm.inputs, orig_factored_inputs)
                    assert torch.equal(observed_inputs[tag], orig_factored_inputs)
        finally:
            L.Network.__init__ = orig_net_init
            R34.SeparateValueMLP.__init__ = orig_vmlp_init

        # Suite 1: Bit-for-bit torch.equal parity between learn_vmlp(shared L.Network) and native T.learn (w64_shared)
        # over passes = 105 (crossing t = 100 refresh, games = 16, 2 seeds)
        test_seeds = [1212991, 1212992]
        passes_par = 105
        games_par = 16
        marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
        opts_w64 = R34.make_arm_options(arm_by_name["w64_shared"], games=games_par)

        g_native = L.Game(str(jpath))
        uniform = g_native.legal.double() / g_native.legal.sum(1, keepdim=True)
        dummy_exact = {t: uniform for t in marks_par}
        dummy_mixed = torch.zeros(g_native.NI, dtype=torch.bool)

        keep_native, keep_mirror = {}, {}
        orig_l, orig_c, orig_w = L.LAMBDA, L.CLIP, L.WIDTH
        try:
            L.LAMBDA = R34.LOCKED_LAMBDA
            rows_native, pol_native = T.learn(
                g_native, test_seeds, passes_par, opts_w64, dummy_exact, dummy_mixed,
                keep=keep_native, keep_at=(50, 100, 105),
            )
            g_mirror = L.Game(str(jpath))
            rows_mirror, pol_mirror = R34.learn_vmlp(
                g_mirror, test_seeds, passes_par, opts_w64, dummy_exact, dummy_mixed,
                keep=keep_mirror, keep_at=(50, 100, 105),
                model_factory=lambda g, s: L.Network(g, s),
            )
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_l, orig_c, orig_w

        assert torch.equal(pol_native, pol_mirror), (
            f"learn_vmlp(shared L.Network) vs native T.learn parity FAILED! "
            f"max_diff={(pol_native - pol_mirror).abs().max().item():.3e}"
        )
        for ck in (50, 100, 105):
            assert torch.equal(keep_native[ck], keep_mirror[ck]), (
                f"learn_vmlp(shared L.Network) checkpoint t={ck} parity FAILED!"
            )
        assert len(rows_native) == len(rows_mirror)
        for rn, rm in zip(rows_native, rows_mirror):
            assert rn[0] == rm[0] and rn[1] == rm[1]
            assert rn[2] == rm[2], f"t={rn[1]} level mismatch: {rn[2]} vs {rm[2]}"
            assert rn[7] == rm[7], f"t={rn[1]} norm_bites mismatch"
            assert rn[8] == rm[8], f"t={rn[1]} moved20 mismatch"
            assert rn[9] == rm[9], f"t={rn[1]} spread mismatch"

        # Suite 4b: Run ALL 5 T34 arms for passes = 105 (games = 16, 2 seeds):
        #   - Verify finite outputs
        #   - Verify dummy-vs-T.run bit-for-bit parity on native arms
        #   - Verify strict distinctness across ALL 10/10 arm pairs at t = 105
        #   - Export float64-normalized t = 105 policies + t29_nc + csv_nc for post-check
        _, _, _, real_exact_pols = T.run(
            L.Game(str(jpath)),
            alpha=R34.LOCKED_ALPHA,
            every=R34.LOCKED_EVERY,
            passes=passes_par,
            keep=set(marks_par),
        )
        real_mixed = T.mixed_infosets(L.Game(str(jpath)), real_exact_pols[marks_par[-1]])

        arm_pols = {}
        learned_export = []
        for arm in R34.ARMS:
            aname = arm["name"]
            g_arm, opts_arm, rows_arm, pol_arm, _ = R34.run_arm(
                jpath,
                arm,
                seeds=test_seeds,
                passes=passes_par,
                games=games_par,
                keep_at=(105,),
                keep={},
            )
            assert torch.isfinite(pol_arm).all().item(), f"Non-finite policy on {aname}"
            arm_pols[aname] = pol_arm

            # Verify dummy-vs-T.run exact parity for native w64_shared & own64_shared
            if aname in ("w64_shared", "own64_shared"):
                g_ref = L.Game(str(jpath))
                if opts_arm["kind"] == "own":
                    g_ref.inputs = eye64.clone()
                orig_l, orig_c, orig_w = L.LAMBDA, L.CLIP, L.WIDTH
                try:
                    L.LAMBDA = R34.LOCKED_LAMBDA
                    _, pol_real = T.learn(
                        g_ref, test_seeds, passes_par, opts_arm, real_exact_pols, real_mixed
                    )
                finally:
                    L.LAMBDA, L.CLIP, L.WIDTH = orig_l, orig_c, orig_w
                assert torch.equal(pol_arm, pol_real), f"Dummy-vs-T.run parity FAILED on {aname}"

            csv_t105_nc = [r[2] for r in rows_arm if r[0] == test_seeds[0] and r[1] == passes_par][0]
            pr = pol_arm[0].detach().cpu().double()
            pt = pr / pr.sum(1, keepdim=True)
            learned_export.append(
                dict(
                    arm=aname,
                    policy=pt.tolist(),
                    t29_nc=float(g_arm.nash_conv(pt)),
                    csv_nc=float(csv_t105_nc),
                )
            )

        arm_names = [a["name"] for a in R34.ARMS]
        distinct_diffs = {}
        pair_count = 0
        for i in range(len(arm_names)):
            for j in range(i + 1, len(arm_names)):
                a_name, b_name = arm_names[i], arm_names[j]
                pa, pb = arm_pols[a_name], arm_pols[b_name]
                assert not torch.equal(pa, pb), f"Arm distinctness FAILED: {a_name} == {b_name} at t=105!"
                diff_ab = float((pa - pb).abs().max().item())
                assert diff_ab > 1e-6, f"Arms {a_name} & {b_name} nearly identical at t=105: {diff_ab:.3e}"
                distinct_diffs[f"{a_name}!={b_name}"] = diff_ab
                pair_count += 1
        assert pair_count == 10

        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")
        min_diff = min(distinct_diffs.values())
        print(
            f"[PASS] torch checks: LP & random NC parity <= 1e-12 | "
            f"exact param counts (5251/8515/10307/18691/70147) | "
            f"zero cross-trunk gradient on w64_vmlp | "
            f"L.LAMBDA/L.CLIP/L.WIDTH restored in finally (incl. exception) | "
            f"B3 input isolation (own64_shared==eye(64), all 4 factored==(64,13)) | "
            f"learn_vmlp(shared L.Network) BIT-FOR-BIT torch.equal vs native T.learn (105 passes) | "
            f"10/10 arm pairs strictly distinct at t=105 (min max-diff={min_diff:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th34_games as G34

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G34.build_th_game(G34.STAGES, case["seed"], p_type=G34.P_TYPE)
    sol = G.solve(g_th, inner=True)

    max_decomp_err = 0.0
    max_t29_err = 0.0
    max_csv_err = 0.0
    for item in learned:
        sig = G34.map_t29_to_th_sigma(g_th, item["policy"], stages=G34.STAGES)
        ce = G34.cond_expl_by_type(g_th, sig, p_type=G34.P_TYPE)
        dm = G34.dropped_metrics(g_th, sol, sig, sigma_thresh=0.02)

        t29_err = abs(ce["nash_conv"] - item["t29_nc"])
        csv_err = abs(ce["nash_conv"] - item["csv_nc"])
        max_decomp_err = max(max_decomp_err, ce["decomp_err"])
        max_t29_err = max(max_t29_err, t29_err)
        max_csv_err = max(max_csv_err, csv_err)

        assert ce["decomp_err"] <= 1e-12, f"decomp err failed on {item['arm']}: {ce['decomp_err']:.3e}"
        assert t29_err <= 1e-12, f"t29_nc parity failed on {item['arm']}: {t29_err:.3e}"
        assert csv_err <= 1e-6, f"csv_nc parity failed on {item['arm']}: {csv_err:.3e}"
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 5 live 105-pass arms verified "
        f"(max_decomp={max_decomp_err:.3e} <= 1e-12, max_t29_nc={max_t29_err:.3e} <= 1e-12, "
        f"max_csv_nc={max_csv_err:.3e} <= 1e-6)"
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
            payload = str(Path(td) / "th34_test_payload.json")
            learned = str(Path(td) / "th34_learned_policies.json")
            run_cfr_checks(payload)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="-1",
                PYTHONIOENCODING="utf-8",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1",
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
        print("[ALL T34 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
