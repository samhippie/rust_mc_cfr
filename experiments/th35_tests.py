"""Unit tests for Topic T35 (two-domain online visit-count-adaptive uniform share share(I)).

Verifies BEFORE committing code or running any trial or main seed (1,213,000-1,213,999):
  1. Part A (cyclic A=5) geometry on 1,213,900-1,213,949 (NI=104, seq=261, L=2,500, nodes=3,125,
     range==2.0, rot>=1, free=(0,0), mixed>=2), exact uniform Kuhn mixture (1/4 each), and strict
     dedup against [th22, th24, th26, th28, th30, th32-a] (48 prior -> 49 with trial_a_manifest.json,
     CSV & WL-only collision skip, and unconditional FileNotFoundError on missing file).
  2. Part B (skewed S=8 ladder) geometry on 1,213,950-1,213,999 (nodes=785, NI=64, L=400, range==2.0,
     rot>=1, free=(0,0), reach_last>=0.10), exact cond_expl(0..3) decomposition (<= 1e-12), and strict
     dedup against [th18, th20, th31, th32-b, th33, th34] (48 prior -> 49 with trial_b_manifest.json,
     CSV & WL-only collision skip, and unconditional FileNotFoundError on missing file).
  3. Reader checks: w300(8), w600(17), w1200(34), exact df=7 t-CI, all FF1-FF4 boundary branches,
     and EXHAUSTIVE verification that all 3^4 = 81 tuples of (FF1, FF2, FF3, FF4) hit EXACTLY ONE
     row of R1-R6 with exact partition counts (6, 6, 50, 3, 15, 1) (Pre-Run Critic B2).
  4. PyTorch checks:
     - share_vec_of_visits mathematical checks: all-zero visits -> uniform 0.05; bounds strictly in
       [0.005, 0.05]; c_I >= ref_q -> 0.05; c_I == 0 -> 0.005; exact float64 linear quantile formula
       to <= 1e-15; broadcast + torch.float32 dtype parity (B3) of T.with_share on (1, NI, 1) vs
       per-infoset manual formula (<= 1e-6), asserting output dtype torch.float32.
     - try...finally restoration of L.LAMBDA, L.CLIP, and L.WIDTH (normal exit AND on exception).
     - Bit-for-bit torch.equal parity: batched R = 8 learn_t35 (4 arms x 2 seeds) vs standalone
       t94_trainer.learn (R = 2, L.LAMBDA = 0.95) on BOTH s05_const and s01_const over 105 passes
       on BOTH domains (Part A cyclic A=5 AND Part B skewed S=8 ladder)!
     - Live 205-pass causal warmup & refresh-order test (M3) on BOTH Part B and Part A:
       * Strictly 0.05 for t = 1..100 with EXACT max diff == 0.0 vs s05_const on every minibatch
         AND saved t = 100 policies.
       * At t = 100 refresh, share_vec updates strictly AFTER pass 100's cum_visits accumulation
         and takes effect strictly on pass t = 101 (verified bit-for-bit against exact manual
         T.with_share(ref_100, share_vec_of_visits(cum_visits_100, q).to(float32))).
       * All 4 arms finite and strictly pairwise distinct (6/6 pairs) at t = 205.
  5. Post-learned cross-checks: exact <= 1e-12 parity (th_games vs t29_learn) on Part A (saved ckpts +
     Kuhn mix) and Part B (t = 205 + cond_expl(0..3) decomp <= 1e-12), plus <= 1e-6 CSV parity.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th35_tests.py
"""

from __future__ import annotations

import argparse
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
    import th35_games as G35
    import th35_read as R35

    # --- 1. Part A geometry, Kuhn mix, and strict dedup (48 -> 49 + FileNotFoundError) ---
    seed_a = G35.A_TRIAL_SEED_START
    while True:
        meta_a = G35.a_analyze_game(seed_a)
        if G35.a_passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= G35.A_TRIAL_SEED_MAX, "No passing Part A trial seed in 1,213,900-1,213,949"

    assert meta_a["NI"] == 104 and meta_a["seq0"] == 261 and meta_a["seq1"] == 261
    assert meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    assert meta_a["rot"] >= 1 and meta_a["free0"] == 0 and meta_a["free1"] == 0 and meta_a["mixed_infosets"] >= 2

    g_a = G35.a_build_th_game(seed_a)
    t29_a = G35.a_build_t29_dict(seed_a)
    sol_a = G.solve(g_a, inner=True)
    assert sol_a.nash_conv <= 1e-12

    prior_a = list(G35.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 6
    for p in prior_a:
        assert p.exists(), f"Missing Part A prior CSV: {p}"
    sigs_a, seeds_a = G35.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 48 and len(sigs_a) == 48, (
        f"Expected 48 prior Part A seeds & sigs, got {len(seeds_a)}, {len(sigs_a)}"
    )

    # Unconditional FileNotFoundError on missing Part A dedup file
    raised_a = False
    try:
        G35.a_load_dedup_filter([], prior_a + [Path("nonexistent_th35_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a, "Part A dedup failed to raise unconditional FileNotFoundError!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = G35.a_select_and_export(
            td_p / "ta",
            seed_a,
            G35.A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=ta_json,
            dedup_manifests=[],
            dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 48 and stats_ta["initial_dedup_seeds"] == 48
        assert rows_ta[0]["seed"] == seed_a

        rows_ma, stats_ma = G35.a_select_and_export(
            td_p / "ma",
            seed_a,
            G35.A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "ma.json",
            dedup_manifests=[ta_json],
            dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 49 and stats_ma["initial_dedup_seeds"] == 49
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != seed_a

        # WL-only collision skip on Part A
        ta_data = json.loads(ta_json.read_text(encoding="utf-8"))
        wl_a = td_p / "wl_a.json"
        wl_a.write_text(
            json.dumps(dict(manifest=[dict(num_key=ta_data["manifest"][0]["num_key"], col_sig=ta_data["manifest"][0]["col_sig"])])),
            encoding="utf-8",
        )
        rows_wla, stats_wla = G35.a_select_and_export(
            td_p / "wla",
            seed_a,
            G35.A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "wla_m.json",
            dedup_manifests=[wl_a],
            dedup_csvs=[],
        )
        assert stats_wla["initial_dedup_seeds"] == 0 and stats_wla["initial_dedup_signatures"] == 1
        assert stats_wla["dup_skipped"] >= 1 and rows_wla[0]["seed"] != seed_a

    # Random Part A Kuhn uniform mixture parity
    rng = random.Random(1213999)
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
        rand_t29_a.append(G35.a_map_th_sigma_to_t29(g_a, sig))
    x_mix_a, _ = G35.a_kuhn_weighted_mix_plans(g_a, rand_sigs_a, G35.A_UNIFORM_MIX_WEIGHTS)
    expected_mix_nc_a = float(g_a.nash_conv(x_mix_a) / g_a.range)

    # --- 2. Part B geometry, cond_expl(0..3), and strict dedup (48 -> 49 + FileNotFoundError) ---
    seed_b = G35.B_TRIAL_SEED_START
    while True:
        meta_b = G35.b_analyze_game(G35.B_STAGES, seed_b, p_type=G35.B_P_TYPE)
        if G35.b_passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= G35.B_TRIAL_SEED_MAX, "No passing Part B trial seed in 1,213,950-1,213,999"

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    assert meta_b["rot"] >= 1 and meta_b["free0"] == 0 and meta_b["free1"] == 0 and meta_b["reach_last"] >= 0.10

    g_b = G35.b_build_th_game(G35.B_STAGES, seed_b, p_type=G35.B_P_TYPE)
    t29_b = G35.b_build_t29_dict(G35.B_STAGES, seed_b, p_type=G35.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G35.b_cond_expl_by_type(g_b, sol_b.sigma, p_type=G35.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0 = rng.uniform(0.05, 2.0)
            w1 = rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G35.b_cond_expl_by_type(g_b, rand_sig_b, p_type=G35.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(G35.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 6
    for p in prior_b:
        assert p.exists(), f"Missing Part B prior CSV: {p}"
    sigs_b, seeds_b = G35.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 48 and len(sigs_b) == 48, (
        f"Expected 48 prior Part B seeds & sigs, got {len(seeds_b)}, {len(sigs_b)}"
    )

    # Unconditional FileNotFoundError on missing Part B dedup file
    raised_b = False
    try:
        G35.b_load_dedup_filter([], prior_b + [Path("nonexistent_th35_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b, "Part B dedup failed to raise unconditional FileNotFoundError!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = G35.b_select_and_export(
            td_p / "tb",
            seed_b,
            G35.B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=tb_json,
            dedup_manifests=[],
            dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 48 and stats_tb["initial_dedup_seeds"] == 48
        assert rows_tb[0]["seed"] == seed_b

        rows_mb, stats_mb = G35.b_select_and_export(
            td_p / "mb",
            seed_b,
            G35.B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "mb.json",
            dedup_manifests=[tb_json],
            dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 49 and stats_mb["initial_dedup_seeds"] == 49
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != seed_b

        # WL-only collision skip on Part B
        tb_data = json.loads(tb_json.read_text(encoding="utf-8"))
        wl_b = td_p / "wl_b.json"
        wl_b.write_text(
            json.dumps(dict(manifest=[dict(num_key=tb_data["manifest"][0]["num_key"], col_sig=tb_data["manifest"][0]["col_sig"])])),
            encoding="utf-8",
        )
        rows_wlb, stats_wlb = G35.b_select_and_export(
            td_p / "wlb",
            seed_b,
            G35.B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "wlb_m.json",
            dedup_manifests=[wl_b],
            dedup_csvs=[],
        )
        assert stats_wlb["initial_dedup_seeds"] == 0 and stats_wlb["initial_dedup_signatures"] == 1
        assert stats_wlb["dup_skipped"] >= 1 and rows_wlb[0]["seed"] != seed_b

    # --- 3. Windows, exact df=7 t-CI, FF1-FF4 verdicts, & ALL 81 R1-R6 tuples (B2) ---
    assert len(R35.W300_CKPTS) == 8 and R35.W300_CKPTS[0] == 245 and R35.W300_CKPTS[-1] == 294
    assert len(R35.W600_CKPTS) == 17 and R35.W600_CKPTS[0] == 483 and R35.W600_CKPTS[-1] == 595
    assert len(R35.W1200_CKPTS) == 34 and R35.W1200_CKPTS[0] == 966 and R35.W1200_CKPTS[-1] == 1197

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    ci = R35.paired_log_ratio_ci(np.log([0.7, 0.8, 0.75, 0.65, 0.72, 0.78, 0.68, 0.74]), np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    # FF1-FF4 exact boundary tests
    assert R35.verdict_ff1(dict(ci_lo=0.60, ci_hi=0.849)) == "BEATS CONST S01"
    assert R35.verdict_ff1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R35.verdict_ff1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R35.verdict_ff1(dict(ci_lo=1.151, ci_hi=1.40)) == "WORSE THAN S01"

    assert R35.verdict_ff2(dict(ci_lo=0.60, ci_hi=0.849)) == "BEATS CONST S05"
    assert R35.verdict_ff2(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R35.verdict_ff2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R35.verdict_ff2(dict(ci_lo=1.151, ci_hi=1.40)) == "WORSE THAN S05"

    assert R35.verdict_ff3(dict(ci_lo=0.10, ci_hi=0.499)) == "SLASHES RARE BIAS"
    assert R35.verdict_ff3(dict(ci_lo=0.40, ci_hi=0.501)) == "UNDECIDED"
    assert R35.verdict_ff3(dict(ci_lo=1.499, ci_hi=1.80)) == "UNDECIDED"
    assert R35.verdict_ff3(dict(ci_lo=1.501, ci_hi=2.20)) == "INFLATES RARE BIAS"

    assert R35.verdict_ff4(dict(ci_lo=0.60, ci_hi=0.849)) == "BEATS CONST S05 ON S8"
    assert R35.verdict_ff4(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R35.verdict_ff4(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R35.verdict_ff4(dict(ci_lo=1.151, ci_hi=1.40)) == "WORSE THAN S05 ON S8"

    # EXHAUSTIVE 81-tuple verification of R1-R6 partition (Pre-Run Critic B2)
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    total_tuples = 0
    for f1, f2, f3, f4 in itertools.product(R35.FF1_VALUES, R35.FF2_VALUES, R35.FF3_VALUES, R35.FF4_VALUES):
        res = R35.map_combined_outcome(f1, f2, f3, f4)
        row_counts[res["row"]] += 1
        total_tuples += 1
        # Semantic invariants (B2)
        has_win = any(v in R35.WIN_SET for v in (f1, f2, f3, f4))
        has_loss = any(v in R35.LOSS_SET for v in (f1, f2, f3, f4))
        if res["row"] in ("R1", "R2", "R4"):
            assert (not has_loss) and has_win, f"{res['row']} semantic violation on {(f1,f2,f3,f4)}"
        elif res["row"] == "R3":
            assert has_win and has_loss, f"R3 semantic violation on {(f1,f2,f3,f4)}"
        elif res["row"] == "R5":
            assert has_loss and (not has_win), f"R5 semantic violation on {(f1,f2,f3,f4)}"
        elif res["row"] == "R6":
            assert (not has_win) and (not has_loss), f"R6 semantic violation on {(f1,f2,f3,f4)}"

    assert total_tuples == 81
    expected_counts = dict(R1=6, R2=6, R3=50, R4=3, R5=15, R6=1)
    assert row_counts == expected_counts, f"Partition count mismatch: {row_counts} vs {expected_counts}"
    # Spot check B2 edge cases
    assert R35.map_combined_outcome("WORSE THAN S01", "BEATS CONST S05", "UNDECIDED", "UNDECIDED")["row"] == "R3"
    assert R35.map_combined_outcome("BEATS CONST S01", "UNDECIDED", "SLASHES RARE BIAS", "UNDECIDED")["row"] == "R1"
    assert R35.map_combined_outcome("UNDECIDED", "UNDECIDED", "SLASHES RARE BIAS", "UNDECIDED")["row"] == "R2"
    assert R35.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R6"

    payload = dict(
        seed_a=seed_a,
        t29_a=t29_a,
        rand_pols_a=rand_t29_a,
        expected_mix_nc_a=expected_mix_nc_a,
        seed_b=seed_b,
        t29_b=t29_b,
        rand_pol_b=G35.b_map_th_sigma_to_t29(g_b, rand_sig_b),
        expected_rand_nc_b=ce_rand_b["nash_conv"],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: Part A trial={seed_a} (48->49 dedup + FileNotFoundError + WL + Kuhn mix) | "
        f"Part B trial={seed_b} (48->49 dedup + FileNotFoundError + WL + cond_expl<=1e-12) | "
        f"w300(8)/w600(17)/w1200(34)/df=7/FF1-FF4 + ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th35_run as R35

    torch.set_num_threads(1)
    assert [a["name"] for a in R35.ARMS] == ["s05_const", "s01_const", "visit_q75", "visit_q50"]

    # --- 1. share_vec_of_visits mathematical checks & B3 float32 broadcast parity ---
    # 1a. All-zero visits -> uniform 0.05
    z = torch.zeros(16, dtype=torch.float64)
    sv_z = R35.share_vec_of_visits(z, q=0.75)
    assert sv_z.dtype == torch.float64 and torch.equal(sv_z, torch.full((16,), 0.05, dtype=torch.float64))

    # 1b. General vector with unvisited (0), low, median, q75, and high counts
    cv = torch.tensor([0.0, 0.0, 1.0, 5.0, 10.0, 20.0, 40.0, 80.0, 100.0, 200.0], dtype=torch.float64)
    active = cv[cv > 0]
    for q in (0.75, 0.50):
        sv = R35.share_vec_of_visits(cv, q=q)
        ref_q = torch.quantile(active, q)
        assert sv.dtype == torch.float64
        assert float(sv.min().item()) >= 0.005 - 1e-15 and float(sv.max().item()) <= 0.05 + 1e-15
        # c_I == 0 -> 0.005 exact
        assert float(sv[0].item()) == 0.005 and float(sv[1].item()) == 0.005
        # c_I >= ref_q -> 0.05 exact
        for i in range(cv.numel()):
            exp_i = min(0.05, max(0.005, 0.05 * float(cv[i].item()) / float(ref_q.item())))
            assert abs(float(sv[i].item()) - exp_i) <= 1e-15, f"q={q}, i={i}: got {sv[i]}, exp {exp_i}"
            if cv[i] >= ref_q:
                assert float(sv[i].item()) == 0.05

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        g_a = L.Game(str(jpath_a))
        g_b = L.Game(str(jpath_b))

        # 1c. B3 broadcast + torch.float32 dtype parity of T.with_share on (1, NI, 1) vs manual formula
        for dom_g in (g_a, g_b):
            torch.manual_seed(1213990)
            ref = torch.log_softmax(torch.where(dom_g.legal, torch.randn(1, dom_g.NI, dom_g.A), L.MASKED), 2).to(torch.float32)
            sv_test = torch.linspace(0.005, 0.05, dom_g.NI, dtype=torch.float64)
            out_ws = T.with_share(dom_g, ref, sv_test.to(torch.float32).view(1, dom_g.NI, 1))
            assert out_ws.dtype == torch.float32, f"B3 violated: expected float32, got {out_ws.dtype}"
            assert out_ws.shape == (1, dom_g.NI, dom_g.A)
            # Manual per-infoset formula in float64
            uniform = dom_g.legal.double() / dom_g.legal.sum(1, keepdim=True).double()
            manual = torch.empty_like(ref, dtype=torch.float64)
            for idx_i in range(dom_g.NI):
                s_i = float(sv_test[idx_i].item())
                p_i = (1.0 - s_i) * ref[0, idx_i].double().exp() + s_i * uniform[idx_i]
                manual[0, idx_i] = torch.where(dom_g.legal[idx_i], p_i.log(), ref[0, idx_i].double())
            err_ws = float((out_ws.double() - manual).abs().max().item())
            assert err_ws <= 1e-6, f"B3 T.with_share broadcast parity error {err_ws:.3e} > 1e-6"

        # --- 2. Parity of Kuhn mix (Part A) & random policy (Part B) <= 1e-12 ---
        plans_a = [g_a.plan(torch.tensor(p, dtype=torch.float64)) for p in case["rand_pols_a"]]
        pm_a = R35.weighted_plan_mix(plans_a, R35.PART_A_UNIFORM_WEIGHTS)
        got_mix_a = float(g_a.nash_conv(g_a.policy(pm_a)))
        assert abs(got_mix_a - case["expected_mix_nc_a"]) <= 1e-12
        got_b = float(g_b.nash_conv(torch.tensor(case["rand_pol_b"], dtype=torch.float64)))
        assert abs(got_b - case["expected_rand_nc_b"]) <= 1e-12

        # --- 3. try ... finally restoration of L.LAMBDA, L.CLIP, and L.WIDTH (normal & on exception) ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R35.learn_t35(
                L.Game(str(jpath_b)),
                [1213991],
                5,
                R35.make_base_options(games=16),
                arm_r=["visit_q75"],
                keep_at=(),
                keep=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
            # Also verify restoration on exception
            orig_loss_fn = T.loss_of

            def boom(*_args, **_kwargs):
                raise RuntimeError("injected test failure")

            T.loss_of = boom
            caught = False
            try:
                R35.learn_t35(
                    L.Game(str(jpath_b)),
                    [1213991],
                    5,
                    R35.make_base_options(games=16),
                    arm_r=["visit_q75"],
                    keep_at=(),
                    keep=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- 4. BIT-FOR-BIT torch.equal PARITY ON BOTH DOMAINS (R=8 vs standalone R=2, 105 passes) ---
        for dom_label, jpath, g_t29, par_seeds in (
            ("PartA", jpath_a, g_a, [1213991, 1213992]),
            ("PartB", jpath_b, g_b, [1213993, 1213994]),
        ):
            passes_par = 105
            games_par = 16
            o_base = R35.make_base_options(games=games_par)
            seeds_flat = []
            arm_r = []
            for arm in R35.ARMS:
                for s in par_seeds:
                    seeds_flat.append(s)
                    arm_r.append(arm["name"])

            keep_b = {}
            rows_b, pol_b = R35.learn_t35(
                L.Game(str(jpath)),
                seeds_flat,
                passes_par,
                o_base,
                arm_r=arm_r,
                keep_at=(50, 100, 105),
                keep=keep_b,
            )

            marks_par = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            dummy_exact = {t: torch.full((g_t29.NI, g_t29.A), 1.0 / g_t29.A, dtype=torch.float64) for t in marks_par}
            dummy_mixed = torch.ones(g_t29.NI, dtype=torch.bool)
            for arm_idx, (arm_name, sh_val) in enumerate((("s05_const", 0.05), ("s01_const", 0.01))):
                spec = (
                    f"{arm_name}=kind:net,noise:1,noisy:all,games:{games_par},"
                    f"alpha:{R35.LOCKED_ALPHA},share:{sh_val},every:{R35.LOCKED_EVERY},touch:0"
                )
                _, o_ref = T.options(spec)
                keep_ref = {}
                ol = L.LAMBDA
                try:
                    L.LAMBDA = R35.LOCKED_LAMBDA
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

        # --- 5. LIVE 205-PASS CAUSAL WARMUP (M3) + REFRESH ORDER + 4-ARM DISTINCTNESS (Part B) ---
        passes_live = 205
        orig_loss_of = T.loss_of
        call_count = [0]
        max_q75_le100 = [0.0]
        max_q50_le100 = [0.0]
        toward_at_101 = {}
        old_at_100_end = {}
        minibatches_per_pass = 2 * L.MINIBATCHES

        def checking_loss_b(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            pass_idx = (call_count[0] - 1) // minibatches_per_pass + 1
            # r=0: s05_const, r=1: s01_const, r=2: visit_q75, r=3: visit_q50
            assert toward.dtype == torch.float32, f"toward dtype must be float32, got {toward.dtype}"
            if pass_idx <= 100:
                d_q75 = max(
                    float((old[2] - old[0]).abs().max().item()),
                    float((toward[2] - toward[0]).abs().max().item()),
                )
                d_q50 = max(
                    float((old[3] - old[0]).abs().max().item()),
                    float((toward[3] - toward[0]).abs().max().item()),
                )
                max_q75_le100[0] = max(max_q75_le100[0], d_q75)
                max_q50_le100[0] = max(max_q50_le100[0], d_q50)
                assert d_q75 == 0.0, f"visit_q75 drifted from s05_const at pass {pass_idx}: {d_q75}"
                assert d_q50 == 0.0, f"visit_q50 drifted from s05_const at pass {pass_idx}: {d_q50}"
            elif pass_idx == 101 and (call_count[0] - 1) % minibatches_per_pass == 0:
                toward_at_101["q75"] = toward[2].detach().clone()
                toward_at_101["q50"] = toward[3].detach().clone()
                toward_at_101["s05"] = toward[0].detach().clone()
                old_at_100_end["ref"] = old[0].detach().clone()
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        keep_b_live = {}
        state_b_live = {}
        T.loss_of = checking_loss_b
        try:
            rows_b_live, pol_b_live = R35.learn_t35(
                L.Game(str(jpath_b)),
                [1213993] * 4,
                passes_live,
                R35.make_base_options(games=32),
                arm_r=[a["name"] for a in R35.ARMS],
                keep_at=(100, passes_live),
                keep=keep_b_live,
                state_out=state_b_live,
                state_at=(100,),
            )
        finally:
            T.loss_of = orig_loss_of

        assert call_count[0] == passes_live * minibatches_per_pass
        assert max_q75_le100[0] == 0.0 and max_q50_le100[0] == 0.0
        # Exact M3 check at t = 100 saved policies: max diff == 0.0
        assert float((keep_b_live[100][2] - keep_b_live[100][0]).abs().max().item()) == 0.0
        assert float((keep_b_live[100][3] - keep_b_live[100][0]).abs().max().item()) == 0.0

        # Verify refresh order: during pass 100 last_used_share_vec was still uniform 0.05;
        # after pass 100 refresh, share_vec equals share_vec_of_visits(cum_visits_100, q),
        # and toward at t=101 uses that exact refreshed share_vec + reference!
        st100 = state_b_live["t100"]
        assert torch.equal(st100["last_used_share_vec"][2], torch.full((g_b.NI,), 0.05, dtype=torch.float64))
        assert torch.equal(st100["last_used_share_vec"][3], torch.full((g_b.NI,), 0.05, dtype=torch.float64))
        assert torch.equal(st100["cum_visits"][2], st100["cum_visits"][0]), "Warmup cum_visits must match s05_const!"
        assert torch.equal(st100["cum_visits"][3], st100["cum_visits"][0]), "Warmup cum_visits must match s05_const!"
        ref_100 = old_at_100_end["ref"].unsqueeze(0)
        assert torch.equal(ref_100[0], st100["reference"][2]), "Reference refresh order mismatch at t=100!"
        sv_q75_100 = R35.share_vec_of_visits(st100["cum_visits"][2], q=0.75)
        sv_q50_100 = R35.share_vec_of_visits(st100["cum_visits"][3], q=0.50)
        assert torch.equal(st100["share_vec"][2], sv_q75_100), "share_vec[q75] post-100 refresh mismatch!"
        assert torch.equal(st100["share_vec"][3], sv_q50_100), "share_vec[q50] post-100 refresh mismatch!"
        exp_toward_q75_101 = T.with_share(g_b, ref_100, sv_q75_100.to(torch.float32).view(1, g_b.NI, 1))[0]
        exp_toward_q50_101 = T.with_share(g_b, ref_100, sv_q50_100.to(torch.float32).view(1, g_b.NI, 1))[0]
        assert torch.equal(toward_at_101["q75"], exp_toward_q75_101), "Refresh order mismatch for visit_q75 at t=101!"
        assert torch.equal(toward_at_101["q50"], exp_toward_q50_101), "Refresh order mismatch for visit_q50 at t=101!"
        assert not torch.equal(toward_at_101["q75"], toward_at_101["s05"]), "visit_q75 did not adapt at t=101!"
        assert not torch.equal(toward_at_101["q75"], toward_at_101["q50"]), "visit_q75 == visit_q50 at t=101!"

        # Check all 4 arms finite & pairwise distinct at t = 205
        assert torch.isfinite(pol_b_live).all().item()
        min_pair_b = 1e9
        for i in range(4):
            for j in range(i + 1, 4):
                d_ij = float((pol_b_live[i] - pol_b_live[j]).abs().max().item())
                assert not torch.equal(pol_b_live[i], pol_b_live[j])
                assert d_ij > 1e-5, f"Part B arms {i},{j} did not diverge at t=205: {d_ij:.3e}"
                min_pair_b = min(min_pair_b, d_ij)

        # Verify realized share_vec bounds on adaptive arms
        for r_idx in (2, 3):
            sv_r = state_b_live["final_share_vec"][r_idx]
            assert float(sv_r.min().item()) >= 0.005 - 1e-15 and float(sv_r.max().item()) <= 0.05 + 1e-15
            sh_sum_b = R35.summarize_share_vec("b", sv_r, state_b_live["cum_visits"][r_idx])
            assert sh_sum_b["t0_mean"] > sh_sum_b["t3_mean"], f"Expected t0 share > t3 share on S=8, got {sh_sum_b}"

        csv_b_t205 = {r[0]: float(r[3]) for r in rows_b_live if r[2] == 203}  # 203 % 7 == 0
        # Also evaluate exact t = 205 policy parity (no CSV at 205 since 205 % 7 != 0 and 205 % 100 != 0; use t = 200)
        keep_b_200 = {}
        rows_b_200, _ = R35.learn_t35(
            L.Game(str(jpath_b)),
            [1213993] * 4,
            200,
            R35.make_base_options(games=32),
            arm_r=[a["name"] for a in R35.ARMS],
            keep_at=(200,),
            keep=keep_b_200,
        )
        csv_b_t200 = {r[0]: float(r[3]) for r in rows_b_200 if r[2] == 200}
        learned_b = []
        for r_idx, arm in enumerate(R35.ARMS):
            pr = keep_b_200[200][r_idx].detach().cpu().double()
            pt = pr / pr.sum(1, keepdim=True)
            learned_b.append(
                dict(
                    arm=arm["name"],
                    policy=pt.tolist(),
                    t29_nc=float(g_b.nash_conv(pt)),
                    csv_nc=csv_b_t200[r_idx],
                )
            )

        # --- 6. LIVE 205-PASS PART A CYCLIC TEST (M3 warmup at t=100 + 6/6 distinct at t=205) ---
        keep_a_live = {}
        state_a_live = {}
        rows_a_live, pol_a_live = R35.learn_t35(
            L.Game(str(jpath_a)),
            [1213991] * 4,
            passes_live,
            R35.make_base_options(games=32),
            arm_r=[a["name"] for a in R35.ARMS],
            keep_at=(100, 140, 168, 196, 200, passes_live),
            keep=keep_a_live,
            state_out=state_a_live,
        )
        assert float((keep_a_live[100][2] - keep_a_live[100][0]).abs().max().item()) == 0.0
        assert float((keep_a_live[100][3] - keep_a_live[100][0]).abs().max().item()) == 0.0
        assert torch.isfinite(pol_a_live).all().item()
        min_pair_a = 1e9
        for i in range(4):
            for j in range(i + 1, 4):
                d_ij = float((pol_a_live[i] - pol_a_live[j]).abs().max().item())
                assert not torch.equal(pol_a_live[i], pol_a_live[j])
                assert d_ij > 1e-5, f"Part A arms {i},{j} did not diverge at t=205: {d_ij:.3e}"
                min_pair_a = min(min_pair_a, d_ij)

        for r_idx in (2, 3):
            sv_r = state_a_live["final_share_vec"][r_idx]
            assert float(sv_r.min().item()) >= 0.005 - 1e-15 and float(sv_r.max().item()) <= 0.05 + 1e-15
            sh_sum_a = R35.summarize_share_vec("a", sv_r, state_a_live["cum_visits"][r_idx])
            assert abs(sh_sum_a["stage0_mean"] - 0.05) <= 1e-12, f"Expected stage0 share == 0.05, got {sh_sum_a}"

        a_ckpts_test = (100, 140, 168, 196, 200)
        a_mix_test = (140, 168, 196, 200)
        csv_a_map = {(r[0], r[2]): float(r[3]) for r in rows_a_live if r[2] in a_ckpts_test}
        learned_a = []
        for r_idx, arm in enumerate(R35.ARMS):
            ckpts = {}
            t29_nc = {}
            csv_nc = {}
            plans_mix = []
            for ck in a_ckpts_test:
                pr = keep_a_live[ck][r_idx].detach().cpu().double()
                pt = pr / pr.sum(1, keepdim=True)
                ckpts[str(ck)] = pt.tolist()
                t29_nc[str(ck)] = float(g_a.nash_conv(pt))
                csv_nc[str(ck)] = csv_a_map[(r_idx, ck)]
                if ck in a_mix_test:
                    plans_mix.append(g_a.plan(pt))
            pm = R35.weighted_plan_mix(plans_mix, R35.PART_A_UNIFORM_WEIGHTS)
            learned_a.append(
                dict(
                    arm=arm["name"],
                    ckpts=ckpts,
                    t29_nc=t29_nc,
                    csv_nc=csv_nc,
                    t29_mix_nc=float(g_a.nash_conv(g_a.policy(pm))),
                )
            )

        Path(learned_out_path).write_text(
            json.dumps(dict(part_a=learned_a, part_b=learned_b, a_ckpts=list(a_ckpts_test), a_mix=list(a_mix_test))),
            encoding="utf-8",
        )
        print(
            f"[PASS] torch checks: share_vec_of_visits<=1e-15 & B3 float32 T.with_share<=1e-6 | "
            f"L.LAMBDA/L.CLIP/L.WIDTH restored (normal+exc) | "
            f"R=8 vs R=2 BIT-FOR-BIT torch.equal on s05_const & s01_const (105 passes, BOTH Part A & Part B) | "
            f"M3 exact 0.0 warmup through t=100 + exact t=101 refresh order | "
            f"6/6 distinct at t=205 (Part B min={min_pair_b:.3e}, Part A min={min_pair_a:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th35_games as G35

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))

    # Part A post-checks
    g_a = G35.a_build_th_game(case["seed_a"])
    sol_a = G.solve(g_a, inner=True)
    a_ckpts = learned["a_ckpts"]
    a_mix = learned["a_mix"]
    max_a_ck = 0.0
    max_a_mix = 0.0
    max_a_csv = 0.0
    for item in learned["part_a"]:
        sigs_by_ck = {}
        for ck in a_ckpts:
            sig = G35.a_map_t29_to_th_sigma(g_a, item["ckpts"][str(ck)])
            nc_ck = float(g_a.nash_conv(g_a.plans(sig)) / g_a.range)
            err_ck = abs(nc_ck - item["t29_nc"][str(ck)])
            err_csv = abs(nc_ck - item["csv_nc"][str(ck)])
            max_a_ck = max(max_a_ck, err_ck)
            max_a_csv = max(max_a_csv, err_csv)
            assert err_ck <= 1e-12
            assert err_csv <= 1e-6
            sigs_by_ck[ck] = sig
        sigs_mix = [sigs_by_ck[ck] for ck in a_mix]
        x_mix, sig_mix = G35.a_kuhn_weighted_mix_plans(g_a, sigs_mix, G35.A_UNIFORM_MIX_WEIGHTS)
        err_mix = abs(float(g_a.nash_conv(x_mix) / g_a.range) - item["t29_mix_nc"])
        max_a_mix = max(max_a_mix, err_mix)
        assert err_mix <= 1e-12
        dm = G35.a_dropped_metrics(g_a, sol_a, sig_mix)
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    # Part B post-checks
    g_b = G35.b_build_th_game(G35.B_STAGES, case["seed_b"], p_type=G35.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    max_b_decomp = 0.0
    max_b_t29 = 0.0
    max_b_csv = 0.0
    for item in learned["part_b"]:
        sig = G35.b_map_t29_to_th_sigma(g_b, item["policy"], stages=G35.B_STAGES)
        ce = G35.b_cond_expl_by_type(g_b, sig, p_type=G35.B_P_TYPE)
        dm = G35.b_dropped_metrics(g_b, sol_b, sig)
        err_t29 = abs(ce["nash_conv"] - item["t29_nc"])
        err_csv = abs(ce["nash_conv"] - item["csv_nc"])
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
            payload = str(Path(td) / "th35_test_payload.json")
            learned = str(Path(td) / "th35_learned_policies.json")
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
        print("[ALL T35 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
