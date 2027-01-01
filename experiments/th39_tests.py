"""Unit tests for Topic T39 (magnet refresh cadence every in {50, 100, 200} & continuous ref_ema99).

Verifies BEFORE committing code or running any trial or main seed (1,219,000-1,219,999):
  1. Bit-for-bit torch.equal parity of learn_t39_batched vs native t94_trainer.learn on
     every_100, every_50, AND every_200 for BOTH raw and EMA kept_avg over 205 passes
     (avg_from = 40, avg = 0.99, crossing all 3 refresh cadences!) on BOTH Domain A and Domain B.
  2. Native ref_ema99 parity: verify dummy-exact_policies T.learn (ref:ema, decay:0.99,
     every:1, avg:0.99) matches T.run-fed T.learn bit-for-bit (raw & EMA) over 105 passes on both domains.
  3. All 4 arms finite & 6/6 strictly pairwise distinct at t = 205 (raw & EMA);
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & on injected exception).
  4. Exact cond_expl(0..3) <= 1e-12, deterministic dedup Domain A (80 -> 81) & Domain B
     (80 -> 81, unconditional FileNotFoundError), and exhaustive 81/81 (JJ1,JJ2,JJ3,JJ4) -> R1-R6
     partition check verifying exact counts (12, 15, 3, 9, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th39_tests.py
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
    import th39_games as G39
    import th39_read as R39

    # --- 1. Part A geometry & strict dedup (80 -> 81 + FileNotFoundError) ---
    seed_a = G39.A_TRIAL_SEED_START
    while True:
        meta_a = G39.a_analyze_game(seed_a)
        if G39.a_passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= G39.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G39.a_build_th_game(seed_a)
    t29_a = G39.a_build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(G39.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 10
    sigs_a, seeds_a = G39.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 80 and len(sigs_a) == 80, f"Expected 80 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        G39.a_load_dedup_filter([], prior_a + [Path("nonexistent_th39_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = G39.a_select_and_export(
            td_p / "ta", seed_a, G39.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 80 and stats_ta["initial_dedup_seeds"] == 80
        rows_ma, stats_ma = G39.a_select_and_export(
            td_p / "ma", seed_a, G39.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 81 and stats_ma["initial_dedup_seeds"] == 81
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Part B geometry, cond_expl <= 1e-12 & strict dedup (80 -> 81 + FileNotFoundError) ---
    seed_b = G39.B_TRIAL_SEED_START
    while True:
        meta_b = G39.b_analyze_game(G39.B_STAGES, seed_b, p_type=G39.B_P_TYPE)
        if G39.b_passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= G39.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G39.b_build_th_game(G39.B_STAGES, seed_b, p_type=G39.B_P_TYPE)
    t29_b = G39.b_build_t29_dict(G39.B_STAGES, seed_b, p_type=G39.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G39.b_cond_expl_by_type(g_b, sol_b.sigma, p_type=G39.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1219999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G39.b_cond_expl_by_type(g_b, rand_sig_b, p_type=G39.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(G39.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 10
    sigs_b, seeds_b = G39.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 80 and len(sigs_b) == 80, f"Expected 80 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        G39.b_load_dedup_filter([], prior_b + [Path("nonexistent_th39_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = G39.b_select_and_export(
            td_p / "tb", seed_b, G39.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 80 and stats_tb["initial_dedup_seeds"] == 80
        rows_mb, stats_mb = G39.b_select_and_export(
            td_p / "mb", seed_b, G39.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 81 and stats_mb["initial_dedup_seeds"] == 81
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (JJ1, JJ2, JJ3, JJ4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R39.JJ1_VALUES, R39.JJ2_VALUES, R39.JJ3_VALUES, R39.JJ4_VALUES):
        out = R39.map_combined_outcome(v1, v2, v3, v4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=12, R2=15, R3=3, R4=9, R5=41, R6=1)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (80->81 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (80->81 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th39_run as R39

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Suite 3b: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R39.learn_t39_batched(
                L.Game(str(jpath_b)), [1219991], 4,
                R39.make_arm_options(R39.BATCH_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                every_r=[100], avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_loss_fn = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected")

            T.loss_of = boom
            caught = False
            try:
                R39.learn_t39_batched(
                    L.Game(str(jpath_b)), [1219991], 4,
                    R39.make_arm_options(R39.BATCH_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                    every_r=[100], avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # Also check run_native_ref_ema restores L.LAMBDA / L.CLIP / L.WIDTH on injected exception
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            orig_loss_fn = T.loss_of
            T.loss_of = boom
            caught2 = False
            try:
                R39.run_native_ref_ema(str(jpath_b), [1219991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suites 1, 2, 3a on BOTH domains ---
        passes_par = 205
        avg_from_par = 40
        games_par = 16
        ck_par = (55, 105, 205)

        passes_ema = 105
        ck_ema = (40, 70, 105)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R39.PART_A_SHARE, [1219991, 1219992]),
            ("DomainB", jpath_b, R39.PART_B_SHARE, [1219993, 1219994]),
        ):
            # --- Suite 1: Batched R=6 learn_t39_batched vs native t94_trainer.learn ---
            # over 205 passes (crossing every=50, 100, AND 200!) for raw & EMA
            seeds_flat = list(par_seeds) * 3
            every_r = [100] * 2 + [50] * 2 + [200] * 2
            o_bat = R39.make_arm_options(R39.BATCH_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            R39.learn_t39_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                every_r=every_r, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            for arm_idx, arm_cfg in enumerate(R39.BATCH_ARMS):
                g_nat = L.Game(str(jpath))
                ep_nat, mx_nat = R39.make_dummy_exact_policies(g_nat, passes_par)
                o_nat = R39.make_arm_options(arm_cfg, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
                keep_nat, kavg_nat = {}, {}
                ol = L.LAMBDA
                L.LAMBDA = R39.LOCKED_LAMBDA
                try:
                    T.learn(
                        g_nat, list(par_seeds), passes_par, o_nat,
                        ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                    )
                finally:
                    L.LAMBDA = ol

                sl = slice(arm_idx * 2, arm_idx * 2 + 2)
                for ck in ck_par:
                    assert torch.equal(keep_bat[ck][sl], keep_nat[ck]), f"{dom_label} {arm_cfg['name']} raw mismatch at t={ck}"
                    assert torch.equal(kavg_bat[ck][sl], kavg_nat[ck]), f"{dom_label} {arm_cfg['name']} EMA mismatch at t={ck}"
                    assert torch.isfinite(keep_bat[ck][sl]).all() and torch.isfinite(kavg_bat[ck][sl]).all()

            # --- Suite 2: Native ref_ema99 dummy-exact_policies parity vs T.run-fed T.learn (105 passes) ---
            g_ref = L.Game(str(jpath))
            marks_ema = [t for t in range(1, passes_ema + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_ema, keep=marks_ema, ref="ema", decay=0.99, every=1)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_ema = R39.make_arm_options(R39.EMA_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol = L.LAMBDA
            L.LAMBDA = R39.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_ema, o_ema,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_ema,
                )
            finally:
                L.LAMBDA = ol

            _rows_dum, keep_dum, kavg_dum = R39.run_native_ref_ema(
                str(jpath), list(par_seeds), passes_ema, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_ema, games=games_par,
            )
            for ck in ck_ema:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} ref_ema99 dummy vs real raw mismatch at t={ck}"
                assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} ref_ema99 dummy vs real EMA mismatch at t={ck}"

            # --- Suite 3a: All 4 arms finite & 6/6 strictly pairwise distinct at t = 205 (raw & EMA) ---
            _rows_e205, keep_e205, kavg_e205 = R39.run_native_ref_ema(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=(205,), games=games_par,
            )
            raw_arms = {
                "every_100": keep_bat[205][0:2],
                "every_50": keep_bat[205][2:4],
                "every_200": keep_bat[205][4:6],
                "ref_ema99": keep_e205[205],
            }
            ema_arms = {
                "every_100": kavg_bat[205][0:2],
                "every_50": kavg_bat[205][2:4],
                "every_200": kavg_bat[205][4:6],
                "ref_ema99": kavg_e205[205],
            }
            names = list(raw_arms.keys())
            for nm in names:
                assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
            n_distinct_raw = 0
            n_distinct_ema = 0
            for a, b in itertools.combinations(names, 2):
                dr = (raw_arms[a] - raw_arms[b]).abs().max().item()
                de = (ema_arms[a] - ema_arms[b]).abs().max().item()
                assert dr > 0.0, f"{dom_label} raw {a} == {b}"
                assert de > 0.0, f"{dom_label} ema {a} == {b}"
                n_distinct_raw += 1
                n_distinct_ema += 1
            assert n_distinct_raw == 6 and n_distinct_ema == 6

    print(
        "[PASS] torch checks: bit-for-bit torch.equal parity (every_100, every_50, every_200 raw & EMA, 205 passes, A & B) | "
        "native ref_ema99 dummy-exact_policies == T.run-fed T.learn bit-for-bit (105 passes, raw & EMA, A & B) | "
        "6/6 arms strictly distinct at t=205 raw & EMA | L.LAMBDA/CLIP/WIDTH cleanup verified"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("all", "cfr", "torch"), default="all")
    ap.add_argument("--payload", default=None)
    args = ap.parse_args()

    if args.mode == "cfr":
        assert args.payload
        run_cfr_checks(args.payload)
    elif args.mode == "torch":
        assert args.payload
        run_torch_checks(args.payload)
    else:
        with tempfile.TemporaryDirectory() as td:
            payload = str(Path(td) / "payload.json")
            run_cfr_checks(payload)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[_k] = "1"
            subprocess.run(
                [TORCH_PYTHON, __file__, "--mode", "torch", "--payload", payload],
                check=True,
                env=env,
            )
    print("[ALL T39 TESTS PASSED]")


if __name__ == "__main__":
    main()
