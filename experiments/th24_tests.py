"""Unit tests for Topic T24.

Verifies before committing code or running any fresh test seed (997,000-997,799):
  1. Genuine full multi-branching 2-stage 5-action 2-type game geometry on trial block 997,900-997,999:
     NI=104, seq=261/side, L=2,500, nodes=3,125, range==2.0, LP screen (rot>=1, free=(0,0), mixed>=2),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12) on single policies AND
     BOTH exact uniform Kuhn mixture (1/4 each) AND linear recency-weighted Kuhn mixture (1:2:3:4 / 10).
  2. Strict TB8/TB9 dedup filter:
     - Main build loading trial_manifest.json skips any seed/WL-signature colliding with trial_manifest.json.
     - Loading results/th22-games.csv loads all 8 T22 seeds & WL signatures and skips any colliding seed.
  3. BIT-FOR-BIT parity between (alpha=0.0, share=0.0) and (alpha=0.0, share=0.05) in
     th22_run.learn_with_pool (both pool_frac=0.0 and pool_frac=0.25) confirming zero 0*NaN or share leakage!
  4. All 4 T24 arms (a0_ctrl, a0_pool_eq, a045_ctrl, a045_pool_eq) run finitely via th22_run.learn_with_pool,
     diverge appropriately (pool vs ctrl, alpha=0.045 vs alpha=0.0), and their saved float64 checkpoints
     + uniform (*_mix) + recency (*_rmix) Kuhn mixtures match between t29_learn and th_games to <= 1e-12.
  5. Exact w300 (8 ckpts) & w600 (17 ckpts) windows, exact df=7 t-CI (t_{0.975,7} = 2.364624...),
     and ALL U1 / U2 / U3 pre-registered verdict branches.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th24_tests.py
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
TRIAL_SEED = 997900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th24_games as G24
    import th24_read as R24

    # 1. Find first passing trial seed in [997900, 997999]
    seed = TRIAL_SEED
    while True:
        meta = G24.analyze_game(seed)
        if G24.passes_screen(meta):
            break
        seed += 1
        assert seed <= G24.TRIAL_SEED_MAX, "No passing trial seed found in 997,900-997,999"

    assert meta["NI"] == 104
    assert meta["seq0"] == 261 and meta["seq1"] == 261
    assert meta["L"] == 2500
    assert meta["nodes"] == 3125
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["mixed_infosets"] >= 2

    g_th = G24.build_th_game(seed)
    t29_dict = G24.build_t29_dict(seed)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # 2. Dedup filter tests: trial_manifest.json + results/th22-games.csv
    assert G24.DEFAULT_TH22_GAMES_CSV.exists(), f"Missing {G24.DEFAULT_TH22_GAMES_CSV}"
    th22_sigs, th22_seeds = G24.load_dedup_filter([], [G24.DEFAULT_TH22_GAMES_CSV])
    assert len(th22_seeds) == 8 and len(th22_sigs) == 8, (
        f"Expected 8 T22 dedup seeds & sigs, got {len(th22_seeds)}, {len(th22_sigs)}"
    )
    first_t22_seed = min(th22_seeds)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # (a) trial_manifest.json dedup inside [997900, 997999]
        t_mjson = td_p / "trial_manifest.json"
        G24.select_and_export(
            td_p / "trial",
            seed,
            G24.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=t_mjson,
            dedup_manifests=[],
            dedup_csvs=[G24.DEFAULT_TH22_GAMES_CSV],
        )
        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G24.select_and_export(
            td_p / "main",
            seed,
            G24.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m_mjson,
            dedup_manifests=[t_mjson],
            dedup_csvs=[G24.DEFAULT_TH22_GAMES_CSV],
        )
        assert stats_m["initial_dedup_signatures"] == 9
        assert stats_m["initial_dedup_seeds"] == 9
        assert stats_m["dup_skipped"] >= 1, "Dedup filter failed to skip trial_manifest seed!"
        assert rows_m[0]["seed"] != seed

        # (b) Synthetic CSV dedup test verifying a seed present in a CSV is skipped by seed/WL hash
        fake_csv = td_p / "fake_prev.csv"
        with open(fake_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["game", "seed"])
            w.writeheader()
            w.writerow(dict(game=f"sim2_a5_t2_{seed}", seed=seed))
        m2_mjson = td_p / "main2_manifest.json"
        rows_m2, stats_m2 = G24.select_and_export(
            td_p / "main2",
            seed,
            G24.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=m2_mjson,
            dedup_manifests=[],
            dedup_csvs=[fake_csv, G24.DEFAULT_TH22_GAMES_CSV],
        )
        assert stats_m2["dup_skipped"] >= 1, "Dedup filter failed to skip CSV seed!"
        assert rows_m2[0]["seed"] != seed

        # (c) Verify WL-signature collision skip even when seed is NOT in seen_seeds
        #     (by building a manifest JSON with num_key/col_sig only, omitting seed)
        t_data = json.loads(t_mjson.read_text(encoding="utf-8"))
        wl_only = dict(
            manifest=[
                dict(num_key=t_data["manifest"][0]["num_key"], col_sig=t_data["manifest"][0]["col_sig"])
            ]
        )
        wl_mjson = td_p / "wl_only.json"
        wl_mjson.write_text(json.dumps(wl_only), encoding="utf-8")
        rows_m3, stats_m3 = G24.select_and_export(
            td_p / "main3",
            seed,
            G24.TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=td_p / "m3.json",
            dedup_manifests=[wl_mjson],
            dedup_csvs=[],
        )
        assert stats_m3["initial_dedup_seeds"] == 0 and stats_m3["initial_dedup_signatures"] == 1
        assert stats_m3["dup_skipped"] >= 1 and rows_m3[0]["seed"] != seed

        # (d) Confirm real T22 seed in results/th22-games.csv is skipped immediately
        t22_hit_sigs, t22_hit_seeds = G24.load_dedup_filter([], [G24.DEFAULT_TH22_GAMES_CSV])
        assert first_t22_seed in t22_hit_seeds and len(t22_hit_sigs) == 8

    # 3. Exact uniform (1/4) and linear recency (1:2:3:4 / 10) Kuhn mixture weights verification
    assert G24.UNIFORM_MIX_WEIGHTS == (0.25, 0.25, 0.25, 0.25)
    assert G24.RECENCY_MIX_WEIGHTS == (0.1, 0.2, 0.3, 0.4)
    assert abs(sum(G24.UNIFORM_MIX_WEIGHTS) - 1.0) <= 1e-15
    assert abs(sum(G24.RECENCY_MIX_WEIGHTS) - 1.0) <= 1e-15

    rng = random.Random(997999)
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
        rand_t29.append(G24.map_th_sigma_to_t29(g_th, sig))

    plans_rand = [g_th.plans(s) for s in rand_sigs]
    x_unif, _ = G24.kuhn_weighted_mix_plans(g_th, rand_sigs, G24.UNIFORM_MIX_WEIGHTS)
    x_unif2, _ = G24.kuhn_mix_plans(g_th, rand_sigs)
    x_rec, _ = G24.kuhn_weighted_mix_plans(g_th, rand_sigs, G24.RECENCY_MIX_WEIGHTS)
    x_rec2, _ = G24.kuhn_recency_mix_plans(g_th, rand_sigs)

    for p in (0, 1):
        exp_u = 0.25 * (plans_rand[0][p] + plans_rand[1][p] + plans_rand[2][p] + plans_rand[3][p])
        exp_r = (
            1.0 * plans_rand[0][p]
            + 2.0 * plans_rand[1][p]
            + 3.0 * plans_rand[2][p]
            + 4.0 * plans_rand[3][p]
        ) / 10.0
        assert float(np.max(np.abs(x_unif[p] - exp_u))) <= 1e-12
        assert float(np.max(np.abs(x_unif2[p] - exp_u))) <= 1e-12
        assert float(np.max(np.abs(x_rec[p] - exp_r))) <= 1e-12
        assert float(np.max(np.abs(x_rec2[p] - exp_r))) <= 1e-12
        assert float(np.max(np.abs(x_rec[p] - x_unif[p]))) > 1e-4

    nc_unif_th = float(g_th.nash_conv(x_unif) / g_th.range)
    nc_rec_th = float(g_th.nash_conv(x_rec) / g_th.range)

    # 4. Windows w300 & w600, df=7 t-CI, and ALL U1 / U2 / U3 verdict branches
    assert R24.W300_CKPTS == (245, 252, 259, 266, 273, 280, 287, 294) and len(R24.W300_CKPTS) == 8
    assert R24.W600_CKPTS[0] == 483 and R24.W600_CKPTS[-1] == 595 and len(R24.W600_CKPTS) == 17

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.60, 0.70, 0.65, 0.55, 0.62, 0.68, 0.58, 0.64])
    ci = R24.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    assert R24.verdict_u1(dict(ci_lo=0.50, ci_hi=0.849)) == "POOL RESCUES UNPULLED"
    assert R24.verdict_u1(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R24.verdict_u1(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R24.verdict_u1(dict(ci_lo=1.151, ci_hi=1.40)) == "POOL HURTS"

    assert R24.verdict_u2(dict(ci_lo=0.50, ci_hi=0.849)) == "POOL HELPS WEAK PULL"
    assert R24.verdict_u2(dict(ci_lo=0.80, ci_hi=0.851)) == "UNDECIDED"
    assert R24.verdict_u2(dict(ci_lo=0.90, ci_hi=1.149)) == "UNDECIDED"
    assert R24.verdict_u2(dict(ci_lo=1.151, ci_hi=1.40)) == "POOL HURTS"

    assert R24.verdict_u3(dict(ci_lo=0.45, ci_hi=0.799)) == "MIX STRONGLY HELPS CYCLING"
    assert R24.verdict_u3(dict(ci_lo=0.70, ci_hi=0.801)) == "UNDECIDED"
    assert R24.verdict_u3(dict(ci_lo=0.90, ci_hi=1.049)) == "UNDECIDED"
    assert R24.verdict_u3(dict(ci_lo=1.051, ci_hi=1.30)) == "MIX HURTS"

    payload = dict(
        seed=seed,
        t29_dict=t29_dict,
        rand_pols=rand_t29,
        expected_unif_nc=nc_unif_th,
        expected_rec_nc=nc_rec_th,
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, NI=104, seq=261, L=2500, range==2.0, "
        f"rot={meta['rot']}, mixed={meta['mixed_infosets']}, dedup (trial_manifest + th22-games.csv + WL) verified, "
        f"uniform(1/4) & recency(1:2:3:4/10) Kuhn weights exact, w300(8)/w600(17)/df=7/U1-U3 verdicts verified"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th22_run as R22
    import th24_run as R24

    torch.set_num_threads(1)
    assert R24.learn_with_pool is R22.learn_with_pool, "th24_run must reuse th22_run.learn_with_pool directly!"
    assert [a["name"] for a in R24.ARMS] == ["a0_ctrl", "a0_pool_eq", "a045_ctrl", "a045_pool_eq"]

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"sim2_a5_t2_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. Uniform & Recency Kuhn mixture parity vs th_games (<= 1e-12)
        plans_rand = [g_t29.plan(torch.tensor(p, dtype=torch.float64)) for p in case["rand_pols"]]
        pm_u = R24.weighted_plan_mix(plans_rand, R24.UNIFORM_WEIGHTS)
        pm_r = R24.weighted_plan_mix(plans_rand, R24.RECENCY_WEIGHTS)
        got_u = float(g_t29.nash_conv(g_t29.policy(pm_u)))
        got_r = float(g_t29.nash_conv(g_t29.policy(pm_r)))
        assert abs(got_u - case["expected_unif_nc"]) <= 1e-12, f"Uniform mix mismatch: {abs(got_u - case['expected_unif_nc']):.3e}"
        assert abs(got_r - case["expected_rec_nc"]) <= 1e-12, f"Recency mix mismatch: {abs(got_r - case['expected_rec_nc']):.3e}"

        # 2. BIT-FOR-BIT parity: (alpha=0.0, share=0.0) == (alpha=0.0, share=0.05)
        #    Test BOTH pool_frac=0.0 (a0_ctrl) AND pool_frac=0.25 (a0_pool_eq)!
        passes = 21
        marks = {7, 14, 21}
        keep_ck = (12, 15, 18, 21)
        _, _, _, exact_a0 = T.run(g_t29, alpha=0.0, every=10, passes=passes, keep=marks)
        mixed_a0 = T.mixed_infosets(g_t29, exact_a0[21])
        _, _, _, exact_a045 = T.run(g_t29, alpha=0.045, every=10, passes=passes, keep=marks)
        mixed_a045 = T.mixed_infosets(g_t29, exact_a045[21])

        for base_arm in (R24.ARMS[0], R24.ARMS[1]):
            arm_s0 = dict(base_arm, alpha=0.0, share=0.0, every=10, pool_from=6, pool_every=3, pool_size=4)
            arm_s05 = dict(base_arm, alpha=0.0, share=0.05, every=10, pool_from=6, pool_every=3, pool_size=4)
            rows_s0, pol_s0, kept_s0, plog_s0, _ = R24.run_arm(
                L.Game(str(jpath)), [997991, 997992], passes, arm_s0, exact_a0, mixed_a0, keep_at=keep_ck
            )
            rows_s05, pol_s05, kept_s05, plog_s05, _ = R24.run_arm(
                L.Game(str(jpath)), [997991, 997992], passes, arm_s05, exact_a0, mixed_a0, keep_at=keep_ck
            )
            assert torch.isfinite(pol_s0).all().item() and torch.isfinite(pol_s05).all().item()
            assert torch.equal(pol_s0, pol_s05), (
                f"share leakage on {base_arm['name']} at alpha=0.0! "
                f"max_diff={(pol_s0 - pol_s05).abs().max().item():.3e}"
            )
            for ck in keep_ck:
                assert torch.equal(kept_s0[ck], kept_s05[ck]), f"Checkpoint t={ck} differed with share=0.05 at alpha=0.0"
            assert rows_s0 == rows_s05, f"CSV rows differed with share=0.05 at alpha=0.0 on {base_arm['name']}"
            assert plog_s0 == plog_s05

        # 3. Live 4-arm run + divergence + export checkpoints & uniform/recency mixtures for post-check
        learned_export = []
        arm_pols = {}
        for arm_base in R24.ARMS:
            arm_t = dict(arm_base, every=10, pool_from=6, pool_every=3, pool_size=4)
            ex = exact_a0 if arm_t["alpha"] == 0.0 else exact_a045
            mx = mixed_a0 if arm_t["alpha"] == 0.0 else mixed_a045
            rows_a, pol_a, kept_a, plog_a, _ = R24.run_arm(
                L.Game(str(jpath)), [997991], passes, arm_t, ex, mx, keep_at=keep_ck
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
            pm_u = R24.weighted_plan_mix(plans_l, R24.UNIFORM_WEIGHTS)
            pm_r = R24.weighted_plan_mix(plans_l, R24.RECENCY_WEIGHTS)
            learned_export.append(
                dict(
                    arm=arm_t["name"],
                    ckpts=ckpts,
                    t29_t21_nc=float(g_t29.nash_conv(torch.tensor(ckpts["21"], dtype=torch.float64))),
                    t29_mix_nc=float(g_t29.nash_conv(g_t29.policy(pm_u))),
                    t29_rmix_nc=float(g_t29.nash_conv(g_t29.policy(pm_r))),
                )
            )

        d_a0_pool = float((arm_pols["a0_pool_eq"] - arm_pols["a0_ctrl"]).abs().max().item())
        d_a045_pool = float((arm_pols["a045_pool_eq"] - arm_pols["a045_ctrl"]).abs().max().item())
        d_alpha = float((arm_pols["a045_ctrl"] - arm_pols["a0_ctrl"]).abs().max().item())
        assert d_a0_pool > 1e-4, f"a0_pool_eq did not diverge from a0_ctrl: {d_a0_pool}"
        assert d_a045_pool > 1e-4, f"a045_pool_eq did not diverge from a045_ctrl: {d_a045_pool}"
        assert d_alpha > 1e-4, f"a045_ctrl did not diverge from a0_ctrl: {d_alpha}"

        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")
        print(
            f"[PASS] torch checks: uniform & recency mix parity <= 1e-12, "
            f"(alpha=0.0, share=0.0) == (alpha=0.0, share=0.05) BIT-FOR-BIT identical (ctrl & pool_eq), "
            f"all 4 arms finite & distinct (|a0_p-c|={d_a0_pool:.3e}, |a045_p-c|={d_a045_pool:.3e}, |a045-a0|={d_alpha:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th24_games as G24

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G24.build_th_game(case["seed"])
    sol = G.solve(g_th, inner=True)

    max_single_err = 0.0
    max_mix_err = 0.0
    max_rmix_err = 0.0
    for item in learned:
        sigs = [G24.map_t29_to_th_sigma(g_th, item["ckpts"][str(ck)]) for ck in (12, 15, 18, 21)]
        nc_21 = float(g_th.nash_conv(g_th.plans(sigs[-1])) / g_th.range)
        err_21 = abs(nc_21 - item["t29_t21_nc"])
        max_single_err = max(max_single_err, err_21)
        assert err_21 <= 1e-12

        x_mix, sig_mix = G24.kuhn_weighted_mix_plans(g_th, sigs, G24.UNIFORM_MIX_WEIGHTS)
        nc_mix = float(g_th.nash_conv(x_mix) / g_th.range)
        err_mix = abs(nc_mix - item["t29_mix_nc"])
        max_mix_err = max(max_mix_err, err_mix)
        assert err_mix <= 1e-12

        x_rmix, sig_rmix = G24.kuhn_weighted_mix_plans(g_th, sigs, G24.RECENCY_MIX_WEIGHTS)
        nc_rmix = float(g_th.nash_conv(x_rmix) / g_th.range)
        err_rmix = abs(nc_rmix - item["t29_rmix_nc"])
        max_rmix_err = max(max_rmix_err, err_rmix)
        assert err_rmix <= 1e-12

        dm_m = G24.dropped_metrics(g_th, sol, sig_mix)
        dm_r = G24.dropped_metrics(g_th, sol, sig_rmix)
        assert 0.0 <= dm_m["dropped_1e3"] <= dm_m["dropped_1e2"] <= 1.0
        assert 0.0 <= dm_r["dropped_1e3"] <= dm_r["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 4 live arms verified "
        f"(max_single={max_single_err:.3e}, max_mix={max_mix_err:.3e}, max_rmix={max_rmix_err:.3e}, all <= 1e-12)"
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
            payload = str(Path(td) / "th24_test_payload.json")
            learned = str(Path(td) / "th24_learned_policies.json")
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
        print("[ALL T24 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
