"""Unit tests for Topic T32 (two-domain scheduled uniform share 0.05 -> 0.01).

Verifies BEFORE committing code or running any fresh test seed (1,209,000-1,209,999):
  1. Part A (cyclic A=5) geometry on 1,209,900-1,209,949 (NI=104, seq=261, L=2,500, nodes=3,125,
     range==2.0, rot>=1, free=(0,0), mixed>=2), exact uniform Kuhn mixture (1/4 each), and strict
     dedup against [th22, th24, th26, th28, th30] (40 prior -> 41 with trial_a_manifest.json + CSV + WL).
  2. Part B (skewed S=8 ladder) geometry on 1,209,950-1,209,999 (nodes=785, NI=64, L=400, range==2.0,
     rot>=1, free=(0,0), reach_last>=0.10), exact cond_expl(0..3) decomposition (<= 1e-12), and strict
     dedup against [th18, th20, th31] (24 prior -> 25 with trial_b_manifest.json + CSV + WL).
  3. Reader checks: w300(8), w600(17), w1200(34), exact df=7 t-CI, all CC1-CC4 boundary branches,
     and EXHAUSTIVE verification that all 3^4 = 81 tuples of (CC1, CC2, CC3, CC4) hit EXACTLY ONE
     row of R1-R9 with exact partition counts (1, 3, 4, 4, 9, 18, 12, 18, 12).
  4. PyTorch checks:
     - share_of_t formula checks at t in {1, T/2, T/2+1, 2T/3, 5T/6, 5T/6+1, T} for T in {600, 1200}
       (<= 1e-15), plus assert passes % 6 == 0 on scheduled arms (M2).
     - try...finally restoration of BOTH L.LAMBDA and L.CLIP.
     - Bit-for-bit torch.equal parity: batched R = 8 learn_t32 (4 arms x 2 seeds) vs standalone
       t94_trainer.learn (R = 2, L.LAMBDA = 0.95) on BOTH s05_const and s01_const over 105 passes
       on BOTH domains (Part A cyclic A=5 AND Part B skewed S=8 ladder)!
     - Live full-horizon (T = 600) Part B ladder test verifying EXACT max |s05_to_s01 - s05_const| == 0.0
       and max |s05_step_s01 - s05_const| == 0.0 through t = T/2 = 300 (across all 19,200 minibatches
       and saved t = 300 policies), post-T/2 schedule divergence, and strict 4-arm pairwise distinctness
       across all 6 pairs at t = 600.
     - Live full-horizon (T = 1200) Part A cyclic test verifying exact t = T/2 = 600 identity, strict
       4-arm pairwise distinctness at t = 1200, and exporting {600, 900, 1000, 1100, 1200} + Kuhn mix.
  5. Post-learned cross-checks: exact <= 1e-12 parity (th_games vs t29_learn) on Part A (all 5 ckpts +
     Kuhn mix) and Part B (t = 600 + cond_expl(0..3) decomp <= 1e-12), plus <= 1e-6 CSV parity.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th32_tests.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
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


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th32_games as G32
    import th32_read as R32

    # --- 1. Part A geometry, Kuhn mix, and strict dedup (40 -> 41) ---
    seed_a = G32.A_TRIAL_SEED_START
    while True:
        meta_a = G32.a_analyze_game(seed_a)
        if G32.a_passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= G32.A_TRIAL_SEED_MAX, "No passing Part A trial seed in 1,209,900-1,209,949"

    assert meta_a["NI"] == 104 and meta_a["seq0"] == 261 and meta_a["seq1"] == 261
    assert meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    assert meta_a["rot"] >= 1 and meta_a["free0"] == 0 and meta_a["free1"] == 0 and meta_a["mixed_infosets"] >= 2

    g_a = G32.a_build_th_game(seed_a)
    t29_a = G32.a_build_t29_dict(seed_a)
    sol_a = G.solve(g_a, inner=True)
    assert sol_a.nash_conv <= 1e-12

    prior_a = list(G32.DEFAULT_PART_A_PRIOR_CSVS)
    for p in prior_a:
        assert p.exists(), f"Missing Part A prior CSV: {p}"
    sigs_a, seeds_a = G32.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 40 and len(sigs_a) == 40, (
        f"Expected 40 prior Part A seeds & sigs, got {len(seeds_a)}, {len(sigs_a)}"
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = G32.a_select_and_export(
            td_p / "ta",
            seed_a,
            G32.A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=ta_json,
            dedup_manifests=[],
            dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 40 and stats_ta["initial_dedup_seeds"] == 40
        assert rows_ta[0]["seed"] == seed_a

        rows_ma, stats_ma = G32.a_select_and_export(
            td_p / "ma",
            seed_a,
            G32.A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "ma.json",
            dedup_manifests=[ta_json],
            dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 41 and stats_ma["initial_dedup_seeds"] == 41
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != seed_a

        # WL-only collision skip on Part A
        ta_data = json.loads(ta_json.read_text(encoding="utf-8"))
        wl_a = td_p / "wl_a.json"
        wl_a.write_text(
            json.dumps(dict(manifest=[dict(num_key=ta_data["manifest"][0]["num_key"], col_sig=ta_data["manifest"][0]["col_sig"])])),
            encoding="utf-8",
        )
        rows_wla, stats_wla = G32.a_select_and_export(
            td_p / "wla",
            seed_a,
            G32.A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "wla_m.json",
            dedup_manifests=[wl_a],
            dedup_csvs=[],
        )
        assert stats_wla["initial_dedup_seeds"] == 0 and stats_wla["initial_dedup_signatures"] == 1
        assert stats_wla["dup_skipped"] >= 1 and rows_wla[0]["seed"] != seed_a

    # Random Part A Kuhn uniform mixture parity
    rng = random.Random(1209999)
    rand_sigs_a = []
    rand_t29_a = []
    for _ in range(4):
        sig = [np.ones(side.n) for side in g_a.side]
        for p, side in enumerate(g_a.side):
            for i in range(side.m):
                raw_w = [rng.uniform(0.1, 2.0) for _ in range(int(side.count[i]))]
                tot = sum(raw_w)
                s0 = int(side.start[i])
                for a, w in enumerate(raw_w):
                    sig[p][s0 + a] = w / tot
        rand_sigs_a.append(sig)
        rand_t29_a.append(G32.a_map_th_sigma_to_t29(g_a, sig))
    x_mix_a, _ = G32.a_kuhn_weighted_mix_plans(g_a, rand_sigs_a, G32.A_UNIFORM_MIX_WEIGHTS)
    expected_mix_nc_a = float(g_a.nash_conv(x_mix_a) / g_a.range)

    # --- 2. Part B geometry, cond_expl(0..3), and strict dedup (24 -> 25) ---
    seed_b = G32.B_TRIAL_SEED_START
    while True:
        meta_b = G32.b_analyze_game(G32.B_STAGES, seed_b, p_type=G32.B_P_TYPE)
        if G32.b_passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= G32.B_TRIAL_SEED_MAX, "No passing Part B trial seed in 1,209,950-1,209,999"

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    assert meta_b["rot"] >= 1 and meta_b["free0"] == 0 and meta_b["free1"] == 0 and meta_b["reach_last"] >= 0.10

    g_b = G32.b_build_th_game(G32.B_STAGES, seed_b, p_type=G32.B_P_TYPE)
    t29_b = G32.b_build_t29_dict(G32.B_STAGES, seed_b, p_type=G32.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G32.b_cond_expl_by_type(g_b, sol_b.sigma, p_type=G32.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0 = rng.uniform(0.05, 2.0)
            w1 = rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G32.b_cond_expl_by_type(g_b, rand_sig_b, p_type=G32.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(G32.DEFAULT_PART_B_PRIOR_CSVS)
    for p in prior_b:
        assert p.exists(), f"Missing Part B prior CSV: {p}"
    sigs_b, seeds_b = G32.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 24 and len(sigs_b) == 24, (
        f"Expected 24 prior Part B seeds & sigs, got {len(seeds_b)}, {len(sigs_b)}"
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = G32.b_select_and_export(
            td_p / "tb",
            seed_b,
            G32.B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=tb_json,
            dedup_manifests=[],
            dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 24 and stats_tb["initial_dedup_seeds"] == 24
        assert rows_tb[0]["seed"] == seed_b

        rows_mb, stats_mb = G32.b_select_and_export(
            td_p / "mb",
            seed_b,
            G32.B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "mb.json",
            dedup_manifests=[tb_json],
            dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 25 and stats_mb["initial_dedup_seeds"] == 25
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != seed_b

        # WL-only collision skip on Part B
        tb_data = json.loads(tb_json.read_text(encoding="utf-8"))
        wl_b = td_p / "wl_b.json"
        wl_b.write_text(
            json.dumps(dict(manifest=[dict(num_key=tb_data["manifest"][0]["num_key"], col_sig=tb_data["manifest"][0]["col_sig"])])),
            encoding="utf-8",
        )
        rows_wlb, stats_wlb = G32.b_select_and_export(
            td_p / "wlb",
            seed_b,
            G32.B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "wlb_m.json",
            dedup_manifests=[wl_b],
            dedup_csvs=[],
        )
        assert stats_wlb["initial_dedup_seeds"] == 0 and stats_wlb["initial_dedup_signatures"] == 1
        assert stats_wlb["dup_skipped"] >= 1 and rows_wlb[0]["seed"] != seed_b

    # --- 3. Windows, exact df=7 t-CI, CC1-CC4 verdicts, & ALL 81 R1-R9 tuples ---
    assert len(R32.W300_CKPTS) == 8 and R32.W300_CKPTS[0] == 245 and R32.W300_CKPTS[-1] == 294
    assert len(R32.W600_CKPTS) == 17 and R32.W600_CKPTS[0] == 483 and R32.W600_CKPTS[-1] == 595
    assert len(R32.W1200_CKPTS) == 34 and R32.W1200_CKPTS[0] == 966 and R32.W1200_CKPTS[-1] == 1197

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    ci = R32.paired_log_ratio_ci(np.log([0.7, 0.8, 0.75, 0.65, 0.72, 0.78, 0.68, 0.74]), np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    # CC1-CC4 exact boundary tests
    assert R32.verdict_cc1(dict(ci_lo=0.60, ci_hi=0.849)) == "SCHEDULE BEATS S01"
    assert R32.verdict_cc1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R32.verdict_cc1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R32.verdict_cc1(dict(ci_lo=1.151, ci_hi=1.40)) == "SCHEDULE WORSE THAN S01"

    assert R32.verdict_cc2(dict(ci_lo=0.60, ci_hi=0.849)) == "SCHEDULE BEATS S05"
    assert R32.verdict_cc2(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R32.verdict_cc2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R32.verdict_cc2(dict(ci_lo=1.151, ci_hi=1.40)) == "SCHEDULE HURTS VS S05"

    assert R32.verdict_cc3(dict(ci_lo=0.10, ci_hi=0.499)) == "SLASHES RARE BIAS"
    assert R32.verdict_cc3(dict(ci_lo=0.40, ci_hi=0.501)) == "UNDECIDED"
    assert R32.verdict_cc3(dict(ci_lo=0.849, ci_hi=1.20)) == "UNDECIDED"
    assert R32.verdict_cc3(dict(ci_lo=0.851, ci_hi=1.20)) == "NO RELIEF"

    assert R32.verdict_cc4(dict(ci_lo=0.60, ci_hi=0.849)) == "HELPS"
    assert R32.verdict_cc4(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R32.verdict_cc4(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R32.verdict_cc4(dict(ci_lo=1.151, ci_hi=1.40)) == "HURTS"

    # EXHAUSTIVE 81-tuple verification of R1-R9 partition (Pre-Run Critic B1)
    row_counts = {f"R{i}": 0 for i in range(1, 10)}
    total_tuples = 0
    for c1, c2, c3, c4 in itertools.product(R32.CC1_VALUES, R32.CC2_VALUES, R32.CC3_VALUES, R32.CC4_VALUES):
        res = R32.map_combined_outcome(c1, c2, c3, c4)
        row_counts[res["row"]] += 1
        total_tuples += 1
    assert total_tuples == 81
    expected_counts = dict(R1=1, R2=3, R3=4, R4=4, R5=9, R6=18, R7=12, R8=18, R9=12)
    assert row_counts == expected_counts, f"Partition count mismatch: {row_counts} vs {expected_counts}"
    # Spot check all-UNDECIDED -> R9, strict Pareto -> R1, trade-off broken -> R2
    assert R32.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R9"
    assert R32.map_combined_outcome("SCHEDULE BEATS S01", "SCHEDULE BEATS S05", "SLASHES RARE BIAS", "HELPS")["row"] == "R1"
    assert R32.map_combined_outcome("SCHEDULE BEATS S01", "UNDECIDED", "SLASHES RARE BIAS", "HELPS")["row"] == "R2"

    payload = dict(
        seed_a=seed_a,
        t29_a=t29_a,
        rand_pols_a=rand_t29_a,
        expected_mix_nc_a=expected_mix_nc_a,
        seed_b=seed_b,
        t29_b=t29_b,
        rand_pol_b=G32.b_map_th_sigma_to_t29(g_b, rand_sig_b),
        expected_rand_nc_b=ce_rand_b["nash_conv"],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: Part A trial={seed_a} (40->41 dedup + WL + Kuhn mix) | "
        f"Part B trial={seed_b} (24->25 dedup + WL + cond_expl<=1e-12) | "
        f"w300(8)/w600(17)/w1200(34)/df=7/CC1-CC4 + ALL 81/81 R1-R9 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th32_run as R32

    torch.set_num_threads(1)
    assert [a["name"] for a in R32.ARMS] == ["s05_const", "s01_const", "s05_to_s01", "s05_step_s01"]

    # --- 1. Exact share_of_t formula checks (<= 1e-15) & passes % 6 == 0 guard (M2) ---
    for T_tot in (600, 1200):
        t_half = T_tot // 2
        t_2_3 = (2 * T_tot) // 3
        t_5_6 = (5 * T_tot) // 6
        expected_lin = {
            1: 0.05,
            t_half: 0.05,
            t_half + 1: 0.05 + (0.01 - 0.05) * 1.0 / (T_tot / 3.0),
            t_2_3: 0.03,
            t_5_6: 0.01,
            t_5_6 + 1: 0.01,
            T_tot: 0.01,
        }
        expected_step = {
            1: 0.05,
            t_half: 0.05,
            t_half + 1: 0.01,
            t_2_3: 0.01,
            t_5_6: 0.01,
            t_5_6 + 1: 0.01,
            T_tot: 0.01,
        }
        for ck, exp_v in expected_lin.items():
            got = R32.share_of_t("s05_to_s01", ck, T_tot)
            assert abs(got - exp_v) <= 1e-15, f"s05_to_s01(T={T_tot}, t={ck}): got {got}, exp {exp_v}"
            assert abs(R32.share_of_t("s05_const", ck, T_tot) - 0.05) <= 1e-15
            assert abs(R32.share_of_t("s01_const", ck, T_tot) - 0.01) <= 1e-15
        for ck, exp_v in expected_step.items():
            got = R32.share_of_t("s05_step_s01", ck, T_tot)
            assert abs(got - exp_v) <= 1e-15, f"s05_step_s01(T={T_tot}, t={ck}): got {got}, exp {exp_v}"

    # Verify passes % 6 == 0 guard triggers on non-divisible-by-6 scheduled runs
    for s_arm in ("s05_to_s01", "s05_step_s01"):
        raised = False
        try:
            R32.share_of_t(s_arm, 1, 105)
        except AssertionError:
            raised = True
        assert raised, f"share_of_t({s_arm}, 1, 105) failed to assert passes % 6 == 0!"

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        g_a = L.Game(str(jpath_a))
        g_b = L.Game(str(jpath_b))

        # --- 2. Parity of Kuhn mix (Part A) & random policy (Part B) <= 1e-12 ---
        plans_a = [g_a.plan(torch.tensor(p, dtype=torch.float64)) for p in case["rand_pols_a"]]
        pm_a = R32.weighted_plan_mix(plans_a, R32.PART_A_UNIFORM_WEIGHTS)
        got_mix_a = float(g_a.nash_conv(g_a.policy(pm_a)))
        assert abs(got_mix_a - case["expected_mix_nc_a"]) <= 1e-12
        got_b = float(g_b.nash_conv(torch.tensor(case["rand_pol_b"], dtype=torch.float64)))
        assert abs(got_b - case["expected_rand_nc_b"]) <= 1e-12

        # --- 3. Verify try ... finally restoration of BOTH L.LAMBDA and L.CLIP ---
        orig_lam, orig_clip = L.LAMBDA, L.CLIP
        L.LAMBDA = 0.77
        L.CLIP = 0.33
        try:
            R32.learn_t32(
                L.Game(str(jpath_b)),
                [1209991],
                6,
                R32.make_base_options(games=16),
                arm_r=["s05_to_s01"],
                keep_at=(),
                keep=None,
            )
            assert L.LAMBDA == 0.77, f"L.LAMBDA not restored: {L.LAMBDA}"
            assert L.CLIP == 0.33, f"L.CLIP not restored: {L.CLIP}"
        finally:
            L.LAMBDA = orig_lam
            L.CLIP = orig_clip

        # --- 4. BIT-FOR-BIT torch.equal PARITY ON BOTH DOMAINS (R=8 vs standalone R=2, 105 passes) ---
        #        on BOTH constant arms (s05_const and s01_const)
        for dom_label, jpath, g_t29, par_seeds in (
            ("PartA", jpath_a, g_a, [1209991, 1209992]),
            ("PartB", jpath_b, g_b, [1209993, 1209994]),
        ):
            passes_par = 105
            games_par = 16
            o_base = R32.make_base_options(games=games_par)
            seeds_flat = []
            arm_r = []
            for arm in R32.ARMS:
                for s in par_seeds:
                    seeds_flat.append(s)
                    arm_r.append(arm["name"])

            keep_b = {}
            rows_b, pol_b = R32.learn_t32(
                L.Game(str(jpath)),
                seeds_flat,
                passes_par,
                o_base,
                arm_r=arm_r,
                keep_at=(50, 100, 105),
                keep=keep_b,
                check_div6=False,  # 105-pass constant-arm parity check
            )

            marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            dummy_exact = {t: torch.full((g_t29.NI, g_t29.A), 1.0 / g_t29.A, dtype=torch.float64) for t in marks_par}
            dummy_mixed = torch.ones(g_t29.NI, dtype=torch.bool)
            for arm_idx, (arm_name, sh_val) in enumerate((("s05_const", 0.05), ("s01_const", 0.01))):
                spec = (
                    f"{arm_name}=kind:net,noise:1,noisy:all,games:{games_par},"
                    f"alpha:{R32.LOCKED_ALPHA},share:{sh_val},every:{R32.LOCKED_EVERY},touch:0"
                )
                _, o_ref = T.options(spec)
                keep_ref = {}
                ol = L.LAMBDA
                try:
                    L.LAMBDA = R32.LOCKED_LAMBDA
                    rows_ref, pol_ref = T.learn(
                        L.Game(str(jpath)),
                        par_seeds,
                        passes_par,
                        o_ref,
                        dummy_exact,
                        dummy_mixed,
                        keep=keep_ref,
                        keep_at=(50, 100, 105),
                    )
                finally:
                    L.LAMBDA = ol
                sl = slice(arm_idx * 2, (arm_idx + 1) * 2)
                assert torch.equal(pol_b[sl], pol_ref), (
                    f"{dom_label} bit-for-bit parity FAILED for {arm_name}! "
                    f"max_diff={(pol_b[sl] - pol_ref).abs().max().item():.3e}"
                )
                for ck in (50, 100, 105):
                    assert torch.equal(keep_b[ck][sl], keep_ref[ck]), (
                        f"{dom_label} ckpt t={ck} parity FAILED for {arm_name}!"
                    )
                b_rows = [r for r in rows_b if arm_idx * 2 <= r[0] < (arm_idx + 1) * 2]
                assert len(b_rows) == len(rows_ref)
                for br, rr in zip(b_rows, rows_ref):
                    assert br[1] == rr[0] and br[2] == rr[1]
                    assert br[3] == rr[2] and br[4] == rr[7] and br[5] == rr[8] and br[6] == rr[9]

        # --- 5. LIVE FULL-HORIZON (T = 600) PART B LADDER TEST ---
        # Verify exact max |s05_to_s01 - s05_const| == 0.0 and max |s05_step_s01 - s05_const| == 0.0
        # through t = T/2 = 300 on EVERY minibatch (toward & old) AND saved t = 300 policies,
        # plus strict 4-arm pairwise distinctness at t = 600!
        passes_b = 600
        orig_loss_of = T.loss_of
        call_count = [0]
        max_lin_err_le_half = [0.0]
        max_step_err_le_half = [0.0]
        step_dropped_at_301 = [False]
        lin_decayed_in_mid = [False]

        def checking_loss_b(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            pass_idx = (call_count[0] - 1) // (2 * L.MINIBATCHES) + 1
            # r=0: s05_const, r=1: s01_const, r=2: s05_to_s01, r=3: s05_step_s01
            if pass_idx <= 300:
                d_lin = max(
                    float((old[2] - old[0]).abs().max().item()),
                    float((toward[2] - toward[0]).abs().max().item()),
                )
                d_step = max(
                    float((old[3] - old[0]).abs().max().item()),
                    float((toward[3] - toward[0]).abs().max().item()),
                )
                max_lin_err_le_half[0] = max(max_lin_err_le_half[0], d_lin)
                max_step_err_le_half[0] = max(max_step_err_le_half[0], d_step)
                assert d_lin == 0.0, f"s05_to_s01 drifted from s05_const at pass {pass_idx}: {d_lin}"
                assert d_step == 0.0, f"s05_step_s01 drifted from s05_const at pass {pass_idx}: {d_step}"
            elif pass_idx == 301:
                if float((toward[3] - toward[0]).abs().max().item()) > 1e-3:
                    step_dropped_at_301[0] = True
            elif pass_idx == 400:
                # At t = 400 (share=0.03), toward[2] lies strictly between s05 (0) and step (3, share=0.01)
                if (
                    float((toward[2] - toward[0]).abs().max().item()) > 1e-3
                    and float((toward[2] - toward[3]).abs().max().item()) > 1e-3
                ):
                    lin_decayed_in_mid[0] = True
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        keep_b_full = {}
        T.loss_of = checking_loss_b
        try:
            rows_b_full, pol_b_full = R32.learn_t32(
                L.Game(str(jpath_b)),
                [1209993] * 4,
                passes_b,
                R32.make_base_options(games=16),
                arm_r=[a["name"] for a in R32.ARMS],
                keep_at=(300, 600),
                keep=keep_b_full,
                check_div6=True,
            )
        finally:
            T.loss_of = orig_loss_of

        assert call_count[0] == passes_b * 2 * L.MINIBATCHES
        assert max_lin_err_le_half[0] == 0.0 and max_step_err_le_half[0] == 0.0
        assert float((keep_b_full[300][2] - keep_b_full[300][0]).abs().max().item()) == 0.0
        assert float((keep_b_full[300][3] - keep_b_full[300][0]).abs().max().item()) == 0.0
        assert step_dropped_at_301[0], "s05_step_s01 did not step down at t=301!"
        assert lin_decayed_in_mid[0], "s05_to_s01 did not sit strictly between s05 and step at t=400!"

        assert torch.isfinite(pol_b_full).all().item()
        min_pair_b = 1e9
        for i in range(4):
            for j in range(i + 1, 4):
                d_ij = float((pol_b_full[i] - pol_b_full[j]).abs().max().item())
                assert not torch.equal(pol_b_full[i], pol_b_full[j])
                assert d_ij > 1e-5, f"Part B arms {i},{j} did not diverge at t=600: {d_ij:.3e}"
                min_pair_b = min(min_pair_b, d_ij)

        csv_b_t600 = {r[0]: float(r[3]) for r in rows_b_full if r[2] == 600}
        learned_b = []
        for r_idx, arm in enumerate(R32.ARMS):
            pr = pol_b_full[r_idx].detach().cpu().double()
            pt = pr / pr.sum(1, keepdim=True)
            learned_b.append(
                dict(
                    arm=arm["name"],
                    policy=pt.tolist(),
                    t29_t600_nc=float(g_b.nash_conv(pt)),
                    csv_t600_nc=csv_b_t600[r_idx],
                )
            )

        # --- 6. LIVE FULL-HORIZON (T = 1200) PART A CYCLIC TEST ---
        keep_a_full = {}
        rows_a_full, pol_a_full = R32.learn_t32(
            L.Game(str(jpath_a)),
            [1209991] * 4,
            1200,
            R32.make_base_options(games=16),
            arm_r=[a["name"] for a in R32.ARMS],
            keep_at=R32.PART_A_SAVE_CKPTS,
            keep=keep_a_full,
            check_div6=True,
        )
        assert float((keep_a_full[600][2] - keep_a_full[600][0]).abs().max().item()) == 0.0
        assert float((keep_a_full[600][3] - keep_a_full[600][0]).abs().max().item()) == 0.0
        assert torch.isfinite(pol_a_full).all().item()
        min_pair_a = 1e9
        for i in range(4):
            for j in range(i + 1, 4):
                d_ij = float((pol_a_full[i] - pol_a_full[j]).abs().max().item())
                assert not torch.equal(pol_a_full[i], pol_a_full[j])
                assert d_ij > 1e-5, f"Part A arms {i},{j} did not diverge at t=1200: {d_ij:.3e}"
                min_pair_a = min(min_pair_a, d_ij)

        csv_a_map = {(r[0], r[2]): float(r[3]) for r in rows_a_full if r[2] in R32.PART_A_SAVE_CKPTS}
        learned_a = []
        for r_idx, arm in enumerate(R32.ARMS):
            ckpts = {}
            t29_nc = {}
            csv_nc = {}
            plans_mix = []
            for ck in R32.PART_A_SAVE_CKPTS:
                pr = keep_a_full[ck][r_idx].detach().cpu().double()
                pt = pr / pr.sum(1, keepdim=True)
                ckpts[str(ck)] = pt.tolist()
                t29_nc[str(ck)] = float(g_a.nash_conv(pt))
                csv_nc[str(ck)] = csv_a_map[(r_idx, ck)]
                if ck in R32.PART_A_MIX_CKPTS:
                    plans_mix.append(g_a.plan(pt))
            pm = R32.weighted_plan_mix(plans_mix, R32.PART_A_UNIFORM_WEIGHTS)
            learned_a.append(
                dict(
                    arm=arm["name"],
                    ckpts=ckpts,
                    t29_nc=t29_nc,
                    csv_nc=csv_nc,
                    t29_mix_nc=float(g_a.nash_conv(g_a.policy(pm))),
                )
            )

        Path(learned_out_path).write_text(json.dumps(dict(part_a=learned_a, part_b=learned_b)), encoding="utf-8")
        print(
            f"[PASS] torch checks: share_of_t<=1e-15 & passes%6 guard | L.LAMBDA/L.CLIP restored | "
            f"R=8 vs R=2 BIT-FOR-BIT torch.equal on s05_const & s01_const (105 passes, BOTH Part A & Part B) | "
            f"Part B T=600 exact 0.0 match through t=300 ({call_count[0]} minibatches) & 6/6 distinct (min={min_pair_b:.3e}) | "
            f"Part A T=1200 exact 0.0 match at t=600 & 6/6 distinct (min={min_pair_a:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th32_games as G32
    import th32_read as R32

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))

    # Part A post-checks
    g_a = G32.a_build_th_game(case["seed_a"])
    sol_a = G.solve(g_a, inner=True)
    max_a_ck = 0.0
    max_a_mix = 0.0
    max_a_csv = 0.0
    for item in learned["part_a"]:
        sigs_by_ck = {}
        for ck in R32.PART_A_SAVE_CKPTS:
            sig = G32.a_map_t29_to_th_sigma(g_a, item["ckpts"][str(ck)])
            nc_ck = float(g_a.nash_conv(g_a.plans(sig)) / g_a.range)
            err_ck = abs(nc_ck - item["t29_nc"][str(ck)])
            err_csv = abs(nc_ck - item["csv_nc"][str(ck)])
            max_a_ck = max(max_a_ck, err_ck)
            max_a_csv = max(max_a_csv, err_csv)
            assert err_ck <= 1e-12
            assert err_csv <= 1e-6
            sigs_by_ck[ck] = sig
        sigs_mix = [sigs_by_ck[ck] for ck in R32.PART_A_MIX_CKPTS]
        x_mix, sig_mix = G32.a_kuhn_weighted_mix_plans(g_a, sigs_mix, G32.A_UNIFORM_MIX_WEIGHTS)
        err_mix = abs(float(g_a.nash_conv(x_mix) / g_a.range) - item["t29_mix_nc"])
        max_a_mix = max(max_a_mix, err_mix)
        assert err_mix <= 1e-12
        dm = G32.a_dropped_metrics(g_a, sol_a, sig_mix)
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    # Part B post-checks
    g_b = G32.b_build_th_game(G32.B_STAGES, case["seed_b"], p_type=G32.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    max_b_decomp = 0.0
    max_b_t29 = 0.0
    max_b_csv = 0.0
    for item in learned["part_b"]:
        sig = G32.b_map_t29_to_th_sigma(g_b, item["policy"], stages=G32.B_STAGES)
        ce = G32.b_cond_expl_by_type(g_b, sig, p_type=G32.B_P_TYPE)
        dm = G32.b_dropped_metrics(g_b, sol_b, sig)
        err_t29 = abs(ce["nash_conv"] - item["t29_t600_nc"])
        err_csv = abs(ce["nash_conv"] - item["csv_t600_nc"])
        max_b_decomp = max(max_b_decomp, ce["decomp_err"])
        max_b_t29 = max(max_b_t29, err_t29)
        max_b_csv = max(max_b_csv, err_csv)
        assert ce["decomp_err"] <= 1e-12
        assert err_t29 <= 1e-12
        assert err_csv <= 1e-6
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: "
        f"Part A (max_ckpt={max_a_ck:.2e}, max_mix={max_a_mix:.2e}, max_csv={max_a_csv:.2e}) | "
        f"Part B (max_decomp={max_b_decomp:.2e}, max_t29={max_b_t29:.2e}, max_csv={max_b_csv:.2e})"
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
            payload = str(Path(td) / "th32_test_payload.json")
            learned = str(Path(td) / "th32_learned_policies.json")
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
        print("[ALL T32 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
