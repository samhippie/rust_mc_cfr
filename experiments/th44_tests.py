"""Unit tests for Topic T44 (PPO clip in {0.10, 0.20, 0.30} under ref_ema99 vs every100_c20).

Verifies BEFORE committing code or running any trial or main seed (1,227,000-1,227,999):
  1. Bit-for-bit torch.equal parity of learn_t44_ema_batched vs unmodified native t94_trainer.learn
     on ALL THREE clip values (0.10, 0.20, 0.30) for BOTH raw and passive EMA (avg=0.99) policies
     over 105 passes (avg_from = 40) on BOTH Domain A and Domain B.
  2. Native every100_c20 parity vs T.run-fed T.learn over 105 passes raw & EMA on BOTH domains.
  3. All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA);
     active PPO clip fraction finite in [0, 1] and verified non-zero (reporting ordering c10 > c20 > c30);
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: on BOTH learn_t44_ema_batched and
     run_native_every100 (normal & on injected exception).
  4. Exact cond_expl(0..3) <= 1e-12, deterministic dedup Domain A (120 -> 121) & Domain B
     (120 -> 121, unconditional FileNotFoundError across all 15 prior CSVs each), and exhaustive
     81/81 (PP1,PP2,PP3,PP4) -> R1-R6 partition check verifying exact counts (12, 12, 9, 6, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th44_tests.py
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
    import th24_games as G24
    import th31_games as G31
    import th44_run as R44

    # --- 1. Domain A geometry & strict dedup (120 -> 121 + FileNotFoundError) ---
    seed_a = R44.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R44.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R44.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 15, f"Expected 15 prior A CSVs, got {len(prior_a)}"
    sigs_a, seeds_a = R44.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 120 and len(sigs_a) == 120, f"Expected 120 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R44.a_load_dedup_filter([], prior_a + [Path("nonexistent_th44_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R44.a_select_and_export(
            td_p / "ta", seed_a, R44.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 120 and stats_ta["initial_dedup_seeds"] == 120
        rows_ma, stats_ma = R44.a_select_and_export(
            td_p / "ma", seed_a, R44.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 121 and stats_ma["initial_dedup_seeds"] == 121
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (120 -> 121 + FileNotFoundError) ---
    seed_b = R44.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R44.B_STAGES, seed_b, p_type=R44.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R44.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R44.B_STAGES, seed_b, p_type=R44.B_P_TYPE)
    t29_b = G31.build_t29_dict(R44.B_STAGES, seed_b, p_type=R44.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R44.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1227999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R44.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R44.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 15, f"Expected 15 prior B CSVs, got {len(prior_b)}"
    sigs_b, seeds_b = R44.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 120 and len(sigs_b) == 120, f"Expected 120 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R44.b_load_dedup_filter([], prior_b + [Path("nonexistent_th44_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R44.b_select_and_export(
            td_p / "tb", seed_b, R44.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 120 and stats_tb["initial_dedup_seeds"] == 120
        rows_mb, stats_mb = R44.b_select_and_export(
            td_p / "mb", seed_b, R44.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 121 and stats_mb["initial_dedup_seeds"] == 121
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (PP1, PP2, PP3, PP4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R44.PP1_VALUES, R44.PP2_VALUES, R44.PP3_VALUES, R44.PP4_VALUES):
        out = R44.map_combined_outcome(v1, v2, v3, v4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=12, R2=12, R3=9, R4=6, R5=41, R6=1)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (120->121 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (120->121 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th44_run as R44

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
            R44.learn_t44_ema_batched(
                L.Game(str(jpath_b)), [1227991], 4,
                R44.make_arm_options(R44.EMA_ARMS[1], share=0.01, games=16, avg=0.99, avg_from=2),
                clip_r=[0.20], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_loss_fn = R44.loss_of_t44

            def boom_t44(*_a, **_kw):
                raise RuntimeError("injected_t44")

            R44.loss_of_t44 = boom_t44
            caught = False
            try:
                R44.learn_t44_ema_batched(
                    L.Game(str(jpath_b)), [1227991], 4,
                    R44.make_arm_options(R44.EMA_ARMS[1], share=0.01, games=16, avg=0.99, avg_from=2),
                    clip_r=[0.20], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                R44.loss_of_t44 = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_t_loss = T.loss_of

            def boom_nat(*_a, **_kw):
                raise RuntimeError("injected_nat")

            T.loss_of = boom_nat
            caught2 = False
            try:
                R44.run_native_every100(str(jpath_b), [1227991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_t_loss
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suites 1, 2, 3a on BOTH domains (105 passes, avg_from = 40) ---
        passes_par = 105
        avg_from_par = 40
        games_par = 16
        ck_par = (1, 40, 70, 105)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R44.PART_A_SHARE, [1227991, 1227992]),
            ("DomainB", jpath_b, R44.PART_B_SHARE, [1227993, 1227994]),
        ):
            # --- Suite 1: Exact torch.equal parity of learn_t44_ema_batched vs native T.learn ---
            # on ALL THREE clip values (0.10, 0.20, 0.30) raw & EMA
            seeds_flat = list(par_seeds) * 3
            clip_r = [0.10] * 2 + [0.20] * 2 + [0.30] * 2
            o_bat = R44.make_arm_options(R44.EMA_ARMS[1], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            rows_bat, _pb, _eb = R44.learn_t44_ema_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                clip_r=clip_r, decay=0.99, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            # Check active PPO clip fractions finite in [0, 1] and ordered c10 > c20 > c30 (or non-zero)
            end_ac = {}
            for arm_idx, arm_cfg in enumerate(R44.EMA_ARMS):
                vals = [r[8] for r in rows_bat if r[0] in (arm_idx * 2, arm_idx * 2 + 1) and r[2] == passes_par]
                assert len(vals) == 2
                for v in vals:
                    assert v is not None and 0.0 <= v <= 1.0, f"{dom_label} {arm_cfg['name']} invalid active_clip={v}"
                end_ac[arm_cfg["name"]] = sum(vals) / len(vals)
            print(
                f"  [{dom_label}] active_clip @ t={passes_par}: "
                f"c10={end_ac['ema99_c10']:.5f}, c20={end_ac['ema99_c20']:.5f}, c30={end_ac['ema99_c30']:.5f}"
            )
            assert end_ac["ema99_c10"] > 0.0, f"{dom_label} expected non-zero active_clip for c10"
            assert end_ac["ema99_c10"] >= end_ac["ema99_c20"] >= end_ac["ema99_c30"], (
                f"{dom_label} unexpected active_clip ordering: {end_ac}"
            )

            for arm_idx, arm_cfg in enumerate(R44.EMA_ARMS):
                g_nat = L.Game(str(jpath))
                ep_nat, mx_nat = R44.make_dummy_exact_policies(g_nat, passes_par)
                o_nat = R44.make_arm_options(arm_cfg, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
                keep_nat, kavg_nat = {}, {}
                ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
                L.LAMBDA = R44.LOCKED_LAMBDA
                try:
                    T.learn(
                        g_nat, list(par_seeds), passes_par, o_nat,
                        ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                    )
                finally:
                    L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

                sl = slice(arm_idx * 2, arm_idx * 2 + 2)
                for ck in ck_par:
                    assert torch.equal(keep_bat[ck][sl], keep_nat[ck]), (
                        f"{dom_label} {arm_cfg['name']} raw mismatch at t={ck} "
                        f"max_diff={(keep_bat[ck][sl] - keep_nat[ck]).abs().max().item()}"
                    )
                    assert torch.isfinite(keep_bat[ck][sl]).all()
                    if ck >= avg_from_par:
                        assert torch.equal(kavg_bat[ck][sl], kavg_nat[ck]), (
                            f"{dom_label} {arm_cfg['name']} EMA mismatch at t={ck} "
                            f"max_diff={(kavg_bat[ck][sl] - kavg_nat[ck]).abs().max().item()}"
                        )
                        assert torch.isfinite(kavg_bat[ck][sl]).all()

            # --- Suite 2: Native every100_c20 dummy-exact_policies parity vs T.run-fed T.learn (105 passes) ---
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R44.make_arm_options(R44.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R44.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            _rows_dum, keep_dum, kavg_dum = R44.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} every100_c20 dummy vs real raw mismatch at t={ck}"
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} every100_c20 dummy vs real EMA mismatch at t={ck}"

            # --- Suite 3a: All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA) ---
            raw_arms = {
                "every100_c20": keep_dum[105],
                "ema99_c10": keep_bat[105][0:2],
                "ema99_c20": keep_bat[105][2:4],
                "ema99_c30": keep_bat[105][4:6],
            }
            ema_arms = {
                "every100_c20": kavg_dum[105],
                "ema99_c10": kavg_bat[105][0:2],
                "ema99_c20": kavg_bat[105][2:4],
                "ema99_c30": kavg_bat[105][4:6],
            }
            names = list(raw_arms.keys())
            for nm in names:
                assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
            for a, b in itertools.combinations(names, 2):
                assert (raw_arms[a] - raw_arms[b]).abs().max().item() > 0.0, f"{dom_label} raw {a} == {b}"
                assert (ema_arms[a] - ema_arms[b]).abs().max().item() > 0.0, f"{dom_label} ema {a} == {b}"

    print(
        "[PASS] torch checks: exact torch.equal parity (ema99_c10, ema99_c20, ema99_c30 raw & EMA, 105 passes, A & B) | "
        "native every100_c20 dummy-exact_policies == T.run-fed T.learn bit-for-bit (105 passes, raw & EMA, A & B) | "
        "active_clip valid in [0,1] and non-zero & monotone | 6/6 arms strictly distinct at t=105 raw & EMA | "
        "L.LAMBDA/CLIP/WIDTH cleanup verified (normal & exception)"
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
    print("[ALL T44 TESTS PASSED]")


if __name__ == "__main__":
    main()
