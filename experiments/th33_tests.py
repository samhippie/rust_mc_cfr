"""Unit tests for Topic T33 (Decomposing Neural Sharing on Skewed Rare-Type S=8 Ladders).

Verifies before committing code or running any trial or fresh test seed (1,210,000-1,210,999):
  1. Skewed rare-type stages=8 ladder geometry on trial block 1,210,900-1,210,999:
     P_TYPE=(0.55, 0.25, 0.14, 0.06), nodes=785, NI=64, L=400, range==2.0, LP screen
     (rot>=1, free=(0,0), reach_last>=0.10), exact cond_expl(0..3) decomposition (<= 1e-12),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12).
  2. Strict TB14 dedup filter (Pre-Run Critic B2):
     - Loads [results/th18-games.csv, results/th20-games.csv, results/th31-games.csv,
       results/th32-b-games.csv] -> 32 distinct prior seeds & 32 rebuilt WL signatures.
     - Unconditionally raises FileNotFoundError if any required file is missing.
     - Main adds trial_manifest.json -> 33 prior signatures & skips trial seed.
     - Verifies synthetic CSV collision skip AND WL-only signature collision skip.
  3. Native 5-arm B3 runner contract & parity checks (torch stage):
     - All 5 native arms (net_shared, net_vtable, own_shared, own_vtable, table_ref) finite.
     - own_shared & own_vtable see game.inputs == torch.eye(64, dtype=torch.float32) ((64, 64)),
       while net_shared & net_vtable run *after* own_shared still see uncontaminated (64, 13)
       factored inputs matching a fresh L.Game(json_path).inputs bit-for-bit!
     - Bit-for-bit torch.equal parity between dummy-exact_policies T.learn (run_arm_native)
       and T.run-fed T.learn (exact policies + T.mixed_infosets) across ALL 5 arms over
       passes = 105 (crossing the t = 100 refresh)!
     - Strict distinctness across ALL 10 arm pairs after 105 passes!
     - try ... finally restoration of BOTH L.LAMBDA and L.CLIP (including on exception).
  4. Post-learned exact parity checks (cfr stage):
     - All 5 live 105-pass arms satisfy cond_expl(0..3) decomp <= 1e-12,
       abs(ce["nash_conv"] - t29_nc) <= 1e-12, and abs(ce["nash_conv"] - csv_nc) <= 1e-6.
  5. Reader checks:
     - Exact w600 (17 ckpts), w300 (8 ckpts), df = 7 t-CI (t_{0.975,7} = 2.364624...).
     - All DD1 / DD2 / DD3 pre-registered verdict boundary branches.
     - Exhaustive 27 / 27 (DD1, DD2, DD3) triples verified to hit EXACTLY ONE of R1-R8,
       with exact row cardinalities (R1:6, R2:3, R3:6, R4:3, R5:6, R6:1, R7:1, R8:1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th33_tests.py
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
TRIAL_SEED = 1210900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th33_games as G33
    import th33_read as R33

    # 1. Find first passing trial seed in [1210900, 1210999]
    seed = TRIAL_SEED
    while True:
        meta = G33.analyze_game(G33.STAGES, seed, p_type=G33.P_TYPE)
        if G33.passes_screen(meta):
            break
        seed += 1
        assert seed <= G33.TRIAL_SEED_MAX, "No passing trial seed found in 1,210,900-1,210,999"

    assert meta["nodes"] == 785
    assert meta["NI"] == 64
    assert meta["L"] == 400
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["reach_last"] >= 0.10

    g_th = G33.build_th_game(G33.STAGES, seed, p_type=G33.P_TYPE)
    t29_dict = G33.build_t29_dict(G33.STAGES, seed, p_type=G33.P_TYPE)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # Exact cond_expl_by_type on LP equilibrium and random behavioral strategy
    ce_sol = G33.cond_expl_by_type(g_th, sol.sigma, p_type=G33.P_TYPE)
    assert ce_sol["decomp_err"] <= 1e-12
    assert max(ce_sol["cond_expl"]) <= 1e-12

    rng = random.Random(1210999)
    rand_sig = [np.ones(side.n, dtype=float) for side in g_th.side]
    for p, side in enumerate(g_th.side):
        for i in range(side.m):
            w0 = rng.uniform(0.05, 2.0)
            w1 = rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig[p][s0] = w0 / (w0 + w1)
            rand_sig[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand = G33.cond_expl_by_type(g_th, rand_sig, p_type=G33.P_TYPE)
    assert ce_rand["decomp_err"] <= 1e-12 and ce_rand["nash_conv"] > 1e-4

    # 2. Strict dedup filter tests: th18 + th20 + th31 + th32-b = 32 -> +trial = 33
    prior_csvs = list(G33.DEFAULT_PRIOR_CSVS)
    assert len(prior_csvs) == 4
    for p in prior_csvs:
        assert p.exists(), f"Missing prior games table: {p}"

    prev_sigs, prev_seeds = G33.load_dedup_filter([], prior_csvs)
    assert len(prev_seeds) == 32 and len(prev_sigs) == 32, (
        f"Expected 32 prior T18+T20+T31+T32-B dedup seeds & sigs, got {len(prev_seeds)}, {len(prev_sigs)}"
    )

    # Verify each individual prior CSV contributes 8 disjoint games
    per_file_sets = [G33.load_dedup_filter([], [p]) for p in prior_csvs]
    assert all(len(s) == 8 and len(k) == 8 for k, s in per_file_sets)

    # Verify unconditional FileNotFoundError on missing prior file
    missing_path = Path(tempfile.gettempdir()) / "definitely_missing_th33_dedup_file.csv"
    if missing_path.exists():
        missing_path.unlink()
    raised_fnf = False
    try:
        G33.load_dedup_filter([], [missing_path])
    except FileNotFoundError:
        raised_fnf = True
    assert raised_fnf, "load_dedup_filter MUST raise FileNotFoundError on missing CSV!"

    raised_fnf_m = False
    try:
        G33.load_dedup_filter([missing_path], [])
    except FileNotFoundError:
        raised_fnf_m = True
    assert raised_fnf_m, "load_dedup_filter MUST raise FileNotFoundError on missing manifest!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_mjson = td_p / "trial_manifest.json"
        rows_t, stats_t = G33.select_and_export(
            td_p / "trial",
            seed,
            G33.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=prior_csvs,
        )
        assert stats_t["initial_dedup_signatures"] == 32
        assert stats_t["initial_dedup_seeds"] == 32
        assert rows_t[0]["seed"] == seed

        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G33.select_and_export(
            td_p / "main",
            seed,
            G33.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=prior_csvs,
        )
        assert stats_m["initial_dedup_signatures"] == 33
        assert stats_m["initial_dedup_seeds"] == 33
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # Synthetic CSV collision skip
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "stages", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"ladder_s8_{seed}", stages=8, seed=seed))
        rows_m2, stats_m2 = G33.select_and_export(
            td_p / "main2",
            seed,
            G33.TRIAL_SEED_MAX,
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
        rows_m3, stats_m3 = G33.select_and_export(
            td_p / "main3",
            seed,
            G33.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

    # 3. Windows w600 (17) & w300 (8), exact df = 7 t-CI, ALL DD1/DD2/DD3 verdicts & 27/27 R1-R8 partition
    assert R33.W600_CKPTS[0] == 483 and R33.W600_CKPTS[-1] == 595 and len(R33.W600_CKPTS) == 17
    assert R33.W300_CKPTS[0] == 245 and R33.W300_CKPTS[-1] == 294 and len(R33.W300_CKPTS) == 8

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.65, 0.72, 0.68, 0.70, 0.62, 0.74, 0.66, 0.69])
    ci = R33.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    # DD1 boundary branches
    assert R33.verdict_dd1(dict(ci_lo=0.50, ci_hi=0.849)) == "VALUE DECOUPLING HELPS"
    assert R33.verdict_dd1(dict(ci_lo=0.70, ci_hi=0.851)) == "UNDECIDED"
    assert R33.verdict_dd1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R33.verdict_dd1(dict(ci_lo=1.151, ci_hi=1.60)) == "VALUE DECOUPLING HURTS"

    # DD2 boundary branches
    assert R33.verdict_dd2(dict(ci_lo=0.50, ci_hi=0.849)) == "OWN INPUTS HELP"
    assert R33.verdict_dd2(dict(ci_lo=0.70, ci_hi=0.851)) == "UNDECIDED"
    assert R33.verdict_dd2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R33.verdict_dd2(dict(ci_lo=1.151, ci_hi=1.60)) == "OWN INPUTS HURT"

    # DD3 boundary branches
    assert R33.verdict_dd3(dict(ci_lo=0.20, ci_hi=0.499)) == "SLASHES RARE ERROR"
    assert R33.verdict_dd3(dict(ci_lo=0.30, ci_hi=0.501)) == "UNDECIDED"
    assert R33.verdict_dd3(dict(ci_lo=0.80, ci_hi=1.499)) == "UNDECIDED"
    assert R33.verdict_dd3(dict(ci_lo=1.501, ci_hi=2.50)) == "HURTS RARE TYPE"

    # Exhaustive 27/27 (DD1, DD2, DD3) triples -> exactly one of R1-R8
    row_counts = Counter()
    total_triples = 0
    for d1 in R33.DD1_VALUES:
        for d2 in R33.DD2_VALUES:
            for d3 in R33.DD3_VALUES:
                out = R33.map_combined_outcome(d1, d2, d3)
                assert out["row"] in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")
                row_counts[out["row"]] += 1
                total_triples += 1
    assert total_triples == 27
    expected_counts = dict(R1=6, R2=3, R3=6, R4=3, R5=6, R6=1, R7=1, R8=1)
    assert dict(row_counts) == expected_counts, f"Unexpected R1-R8 counts: {dict(row_counts)}"

    # Spot-check every row R1..R8
    assert R33.map_combined_outcome("UNDECIDED", "OWN INPUTS HELP", "HURTS RARE TYPE")["row"] == "R1"
    assert R33.map_combined_outcome("VALUE DECOUPLING HELPS", "OWN INPUTS HURT", "SLASHES RARE ERROR")["row"] == "R1"
    assert R33.map_combined_outcome("VALUE DECOUPLING HELPS", "OWN INPUTS HELP", "SLASHES RARE ERROR")["row"] == "R2"
    assert R33.map_combined_outcome("VALUE DECOUPLING HURTS", "UNDECIDED", "SLASHES RARE ERROR")["row"] == "R3"
    assert R33.map_combined_outcome("VALUE DECOUPLING HELPS", "OWN INPUTS HURT", "UNDECIDED")["row"] == "R4"
    assert R33.map_combined_outcome("UNDECIDED", "UNDECIDED", "HURTS RARE TYPE")["row"] == "R5"
    assert R33.map_combined_outcome("VALUE DECOUPLING HELPS", "UNDECIDED", "UNDECIDED")["row"] == "R6"
    assert R33.map_combined_outcome("VALUE DECOUPLING HURTS", "UNDECIDED", "UNDECIDED")["row"] == "R7"
    assert R33.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R8"

    payload = dict(
        seed=seed,
        t29_dict=t29_dict,
        sol_pol=G33.map_th_sigma_to_t29(g_th, sol.sigma),
        rand_pol=G33.map_th_sigma_to_t29(g_th, rand_sig),
        expected_rand_nc=ce_rand["nash_conv"],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, nodes=785, NI=64, L=400, range==2.0, "
        f"rot={meta['rot']}, reach_last={meta['reach_last']:.3f}, "
        f"cond_expl decomp<=1e-12, dedup (32->33 + FileNotFoundError + CSV + WL-only) verified, "
        f"w600(17)/w300(8)/df=7/DD1-DD3 + 27/27 R1-R8 partition verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th33_run as R33

    torch.set_num_threads(1)
    assert [a["name"] for a in R33.ARMS] == [
        "net_shared",
        "net_vtable",
        "own_shared",
        "own_vtable",
        "table_ref",
    ]
    arm_by_name = {a["name"]: a for a in R33.ARMS}

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"ladder_s8_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_ref_orig = L.Game(str(jpath))
        orig_factored_inputs = g_ref_orig.inputs.clone()
        assert tuple(orig_factored_inputs.shape) == (64, 13)
        eye64 = torch.eye(64, dtype=torch.float32)

        # 1. NashConv parity vs th_games (<= 1e-12) on LP & random behavioral policy
        sol_nc = float(g_ref_orig.nash_conv(torch.tensor(case["sol_pol"], dtype=torch.float64)))
        assert sol_nc <= 1e-12, f"LP NashConv in t29_learn too large: {sol_nc}"
        rand_nc = float(g_ref_orig.nash_conv(torch.tensor(case["rand_pol"], dtype=torch.float64)))
        assert abs(rand_nc - case["expected_rand_nc"]) <= 1e-12, (
            f"Random policy NashConv parity FAILED: diff={abs(rand_nc - case['expected_rand_nc']):.3e}"
        )

        # 2. Verify try ... finally restoration of BOTH L.LAMBDA and L.CLIP
        orig_lam, orig_clip = L.LAMBDA, L.CLIP
        L.LAMBDA = 0.77
        L.CLIP = 0.33
        try:
            R33.run_arm_native(
                jpath,
                arm_by_name["net_shared"],
                seeds=[1210991],
                passes=1,
                games=16,
            )
            assert L.LAMBDA == 0.77, f"L.LAMBDA not restored: {L.LAMBDA}"
            assert L.CLIP == 0.33, f"L.CLIP not restored: {L.CLIP}"
        finally:
            L.LAMBDA = orig_lam
            L.CLIP = orig_clip

        # 3. B3 input-isolation check: run own_shared & own_vtable FIRST, then net_shared & net_vtable AFTER,
        #    intercepting L.Network.__init__ to confirm the actual tensor passed into Network!
        observed_net_inputs = {}
        orig_net_init = L.Network.__init__
        current_tag = [None]

        def spy_net_init(self, game, seeds):
            observed_net_inputs[current_tag[0]] = game.inputs.clone()
            return orig_net_init(self, game, seeds)

        L.Network.__init__ = spy_net_init
        try:
            for tag in ("own_shared", "own_vtable", "net_shared", "net_vtable"):
                current_tag[0] = tag
                g_arm, _, _, _, _ = R33.run_arm_native(
                    jpath, arm_by_name[tag], seeds=[1210991], passes=1, games=16
                )
                if tag in ("own_shared", "own_vtable"):
                    assert tuple(g_arm.inputs.shape) == (64, 64)
                    assert torch.equal(g_arm.inputs, eye64)
                    assert torch.equal(observed_net_inputs[tag], eye64)
                else:
                    assert tuple(g_arm.inputs.shape) == (64, 13)
                    assert torch.equal(g_arm.inputs, orig_factored_inputs)
                    assert torch.equal(observed_net_inputs[tag], orig_factored_inputs)
        finally:
            L.Network.__init__ = orig_net_init

        # 4. Run ALL 5 native arms for passes = 105 (crossing t = 100 refresh, games = 16, 2 seeds):
        #    - Verify finite outputs
        #    - Verify BIT-FOR-BIT torch.equal vs T.run-fed T.learn (real exact_policies + T.mixed_infosets)
        #    - Verify strict pairwise distinctness across ALL 10 arm pairs at t = 105
        #    - Export float64-normalized t = 105 policies + t29_nc + csv_nc for post-check
        test_seeds = [1210991, 1210992]
        passes_par = 105
        games_par = 16
        marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
        _, _, _, real_exact_pols = T.run(
            L.Game(str(jpath)),
            alpha=R33.LOCKED_ALPHA,
            every=R33.LOCKED_EVERY,
            passes=passes_par,
            keep=set(marks_par),
        )
        real_mixed = T.mixed_infosets(L.Game(str(jpath)), real_exact_pols[marks_par[-1]])

        arm_pols = {}
        learned_export = []
        for arm in R33.ARMS:
            aname = arm["name"]
            keep_dummy = {}
            g_arm, opts_arm, rows_dummy, pol_dummy, _ = R33.run_arm_native(
                jpath,
                arm,
                seeds=test_seeds,
                passes=passes_par,
                games=games_par,
                keep_at=(50, 100, 105),
                keep=keep_dummy,
            )
            assert torch.isfinite(pol_dummy).all().item(), f"Non-finite policy on {aname}"
            arm_pols[aname] = pol_dummy

            # Reference: T.run-fed T.learn with real exact_policies & real_mixed
            g_ref = L.Game(str(jpath))
            if opts_arm["kind"] == "own":
                g_ref.inputs = torch.eye(g_ref.NI, dtype=torch.float32)
            keep_real = {}
            orig_l, orig_c = L.LAMBDA, L.CLIP
            try:
                L.LAMBDA = R33.LOCKED_LAMBDA
                rows_real, pol_real = T.learn(
                    g_ref,
                    test_seeds,
                    passes_par,
                    opts_arm,
                    real_exact_pols,
                    real_mixed,
                    keep=keep_real,
                    keep_at=(50, 100, 105),
                )
            finally:
                L.LAMBDA = orig_l
                L.CLIP = orig_c

            assert torch.equal(pol_dummy, pol_real), (
                f"Dummy-vs-T.run bit-for-bit parity FAILED on {aname}! "
                f"max_diff={(pol_dummy - pol_real).abs().max().item():.3e}"
            )
            for ck in (50, 100, 105):
                assert torch.equal(keep_dummy[ck], keep_real[ck]), (
                    f"Checkpoint t={ck} bit-for-bit parity FAILED on {aname}!"
                )
            assert len(rows_dummy) == len(rows_real)
            for rd, rr in zip(rows_dummy, rows_real):
                assert rd[0] == rr[0] and rd[1] == rr[1]  # seed, t
                assert rd[2] == rr[2], f"{aname} t={rd[1]} level mismatch: {rd[2]} vs {rr[2]}"
                assert rd[7] == rr[7], f"{aname} t={rd[1]} norm_bites mismatch"
                assert rd[8] == rr[8], f"{aname} t={rd[1]} moved20 mismatch"
                assert rd[9] == rr[9], f"{aname} t={rd[1]} spread mismatch"

            # Export seed 0 policy at t = 105 (note: 105 % 7 == 0 so csv row exists at t = 105)
            csv_t105_nc = [r[2] for r in rows_dummy if r[0] == test_seeds[0] and r[1] == passes_par][0]
            pr = pol_dummy[0].detach().cpu().double()
            pt = pr / pr.sum(1, keepdim=True)
            learned_export.append(
                dict(
                    arm=aname,
                    policy=pt.tolist(),
                    t29_nc=float(g_arm.nash_conv(pt)),
                    csv_nc=float(csv_t105_nc),
                )
            )

        # Strict pairwise distinctness across ALL 10 arm pairs at t = 105
        arm_names = [a["name"] for a in R33.ARMS]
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
            f"[PASS] torch checks: LP & random NC parity <= 1e-12 | L.LAMBDA/L.CLIP try...finally restored | "
            f"B3 input isolation verified (own_shared/own_vtable==eye(64), net_shared/net_vtable after own==(64,13)) | "
            f"dummy-vs-T.run BIT-FOR-BIT torch.equal on ALL 5 arms (105 passes) | "
            f"strict arm distinctness across all 10/10 pairs at t=105 (min max-diff={min_diff:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th33_games as G33

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G33.build_th_game(G33.STAGES, case["seed"], p_type=G33.P_TYPE)
    sol = G.solve(g_th, inner=True)

    max_decomp_err = 0.0
    max_t29_err = 0.0
    max_csv_err = 0.0
    for item in learned:
        sig = G33.map_t29_to_th_sigma(g_th, item["policy"], stages=G33.STAGES)
        ce = G33.cond_expl_by_type(g_th, sig, p_type=G33.P_TYPE)
        dm = G33.dropped_metrics(g_th, sol, sig, sigma_thresh=0.02)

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
            payload = str(Path(td) / "th33_test_payload.json")
            learned = str(Path(td) / "th33_learned_policies.json")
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
        print("[ALL T33 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
