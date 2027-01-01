"""Unit tests for Topic T36 (two-domain LR annealing + passive EMA avg=0.99).

Verifies BEFORE committing code or running any trial or main seed (1,215,000-1,215,999):
  1. Bit-for-bit torch.equal parity of batched learn_t36 on lr_const (end=1.0, avg=0.99) and
     lr_lin10 (end=0.1, avg=0.99) vs native t94_trainer.learn for BOTH raw weights AND EMA
     kept_avg policies over 105 passes (with avg_from = 40) on BOTH Domain A and Domain B.
  2. Exact lr_r(t) schedule tests (lr_late == 0.001 for t <= T/2, lr_late(T) == 0.0001,
     lr_lin50(T) == 0.00002, lr_late bit-identical to lr_const through t = T/2).
  3. All 4 arms strictly distinct at t = 120 (passes = 120, T/2 = 60, avg_from = 40) for both
     raw and EMA; L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & on exception).
  4. Exact cond_expl(0..3) decomposition <= 1e-12, deterministic dedup Domain A (56 -> 57) &
     Domain B (56 -> 57, unconditional FileNotFoundError), and exhaustive 81/81 (GG1,GG2,GG3,GG4)
     -> R1-R6 partition check verifying exact counts (9, 3, 15, 3, 45, 6).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th36_tests.py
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
    import th36_games as G36
    import th36_read as R36

    # --- 1. Part A geometry & strict dedup (56 -> 57 + FileNotFoundError) ---
    seed_a = G36.A_TRIAL_SEED_START
    while True:
        meta_a = G36.a_analyze_game(seed_a)
        if G36.a_passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= G36.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G36.a_build_th_game(seed_a)
    t29_a = G36.a_build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(G36.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 7
    sigs_a, seeds_a = G36.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 56 and len(sigs_a) == 56, f"Expected 56 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        G36.a_load_dedup_filter([], prior_a + [Path("nonexistent_th36_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = G36.a_select_and_export(
            td_p / "ta", seed_a, G36.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 56 and stats_ta["initial_dedup_seeds"] == 56
        rows_ma, stats_ma = G36.a_select_and_export(
            td_p / "ma", seed_a, G36.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 57 and stats_ma["initial_dedup_seeds"] == 57
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Part B geometry, cond_expl <= 1e-12 & strict dedup (56 -> 57 + FileNotFoundError) ---
    seed_b = G36.B_TRIAL_SEED_START
    while True:
        meta_b = G36.b_analyze_game(G36.B_STAGES, seed_b, p_type=G36.B_P_TYPE)
        if G36.b_passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= G36.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G36.b_build_th_game(G36.B_STAGES, seed_b, p_type=G36.B_P_TYPE)
    t29_b = G36.b_build_t29_dict(G36.B_STAGES, seed_b, p_type=G36.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G36.b_cond_expl_by_type(g_b, sol_b.sigma, p_type=G36.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1215999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G36.b_cond_expl_by_type(g_b, rand_sig_b, p_type=G36.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(G36.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 7
    sigs_b, seeds_b = G36.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 56 and len(sigs_b) == 56, f"Expected 56 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        G36.b_load_dedup_filter([], prior_b + [Path("nonexistent_th36_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = G36.b_select_and_export(
            td_p / "tb", seed_b, G36.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 56 and stats_tb["initial_dedup_seeds"] == 56
        rows_mb, stats_mb = G36.b_select_and_export(
            td_p / "mb", seed_b, G36.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 57 and stats_mb["initial_dedup_seeds"] == 57
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (GG1, GG2, GG3, GG4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for g1, g2, g3, g4 in itertools.product(R36.GG1_VALUES, R36.GG2_VALUES, R36.GG3_VALUES, R36.GG4_VALUES):
        out = R36.map_combined_outcome(g1, g2, g3, g4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=9, R2=3, R3=15, R4=3, R5=45, R6=6)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    # Quick df=7 check
    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (56->57 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (56->57 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th36_run as R36

    torch.set_num_threads(1)

    # --- Suite 2: Exact lr_r(t) schedule tests ---
    for T_len in (120, 600, 1200):
        for t in range(1, T_len + 1):
            assert R36.lr_for_arm("lr_const", t, T_len) == 0.001
            if t <= T_len // 2:
                assert R36.lr_for_arm("lr_late", t, T_len) == 0.001
        assert abs(R36.lr_for_arm("lr_lin10", 1, T_len) - 0.001) <= 1e-15
        assert abs(R36.lr_for_arm("lr_lin10", T_len, T_len) - 0.0001) <= 1e-15
        assert abs(R36.lr_for_arm("lr_late", T_len, T_len) - 0.0001) <= 1e-15
        assert abs(R36.lr_for_arm("lr_lin50", 1, T_len) - 0.001) <= 1e-15
        assert abs(R36.lr_for_arm("lr_lin50", T_len, T_len) - 0.00002) <= 1e-15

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
            R36.learn_t36(
                L.Game(str(jpath_b)), [1215991], 4,
                R36.make_base_options(share=0.01, games=16, avg=0.99, avg_from=2, end=0.1),
                arm_r=["lr_late"], keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
            orig_loss_fn = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected")

            T.loss_of = boom
            caught = False
            try:
                R36.learn_t36(
                    L.Game(str(jpath_b)), [1215991], 4,
                    R36.make_base_options(share=0.01, games=16, avg=0.99, avg_from=2, end=0.1),
                    arm_r=["lr_late"], keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suite 1: Bit-for-bit torch.equal parity on lr_const & lr_lin10 (raw AND EMA) ---
        # passes = 105 (odd! tests M3 guard), avg_from = 40, avg = 0.99, BOTH Domain A & Domain B
        for dom_label, jpath, share_val, par_seeds in (
            ("DomainA", jpath_a, 0.05, [1215991, 1215992]),
            ("DomainB", jpath_b, 0.01, [1215993, 1215994]),
        ):
            passes_par = 105
            avg_from_par = 40
            games_par = 16
            o_base = R36.make_base_options(share=share_val, games=games_par, avg=0.99, avg_from=avg_from_par, end=0.1)
            seeds_flat = par_seeds + par_seeds
            arm_r = ["lr_const"] * 2 + ["lr_lin10"] * 2
            keep_b, kavg_b = {}, {}
            rows_b, pol_b, ema_b = R36.learn_t36(
                L.Game(str(jpath)), seeds_flat, passes_par, o_base,
                arm_r=arm_r, keep_at=(40, 70, 105), keep=keep_b, kept_avg=kavg_b,
            )

            g_tmp = L.Game(str(jpath))
            marks = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            dummy_exact = {t: torch.full((g_tmp.NI, g_tmp.A), 1.0 / g_tmp.A, dtype=torch.float64) for t in marks}
            dummy_mixed = torch.ones(g_tmp.NI, dtype=torch.bool)

            for arm_idx, (arm_name, end_val) in enumerate((("lr_const", 1.0), ("lr_lin10", 0.1))):
                spec = (
                    f"{arm_name}=kind:net,noise:1,noisy:all,games:{games_par},"
                    f"alpha:{R36.LOCKED_ALPHA},share:{share_val},every:{R36.LOCKED_EVERY},touch:0,"
                    f"avg:0.99,avg_from:{avg_from_par},end:{end_val}"
                )
                _, o_ref = T.options(spec)
                keep_ref, kavg_ref = {}, {}
                ol = L.LAMBDA
                try:
                    L.LAMBDA = R36.LOCKED_LAMBDA
                    _rr, pol_ref = T.learn(
                        L.Game(str(jpath)), par_seeds, passes_par, o_ref,
                        dummy_exact, dummy_mixed, keep=keep_ref, kept_avg=kavg_ref, keep_at=(40, 70, 105),
                    )
                finally:
                    L.LAMBDA = ol
                sl = slice(arm_idx * 2, (arm_idx + 1) * 2)
                assert torch.equal(pol_b[sl], pol_ref), f"{dom_label} raw final parity failed for {arm_name}"
                for ck in (40, 70, 105):
                    assert torch.equal(keep_b[ck][sl], keep_ref[ck]), f"{dom_label} raw t={ck} parity failed for {arm_name}"
                    assert torch.equal(kavg_b[ck][sl], kavg_ref[ck]), f"{dom_label} EMA t={ck} parity failed for {arm_name}"

        # --- Suite 2b + 3a: 120-pass causality (lr_late == lr_const through t=60) & 4-arm distinctness at t=120 ---
        for dom_label, jpath, share_val, seed_0 in (
            ("DomainA", jpath_a, 0.05, 1215991),
            ("DomainB", jpath_b, 0.01, 1215993),
        ):
            o_120 = R36.make_base_options(share=share_val, games=16, avg=0.99, avg_from=40, end=0.1)
            keep_120, kavg_120 = {}, {}
            _r120, pol_120, ema_120 = R36.learn_t36(
                L.Game(str(jpath)), [seed_0] * 4, 120, o_120,
                arm_r=[a["name"] for a in R36.ARMS],
                keep_at=(50, 60, 120), keep=keep_120, kept_avg=kavg_120,
            )
            # Exact 0.0 diff of lr_late (idx=2) vs lr_const (idx=0) through t = T/2 = 60
            for ck in (50, 60):
                assert float((keep_120[ck][2] - keep_120[ck][0]).abs().max().item()) == 0.0
                assert float((kavg_120[ck][2] - kavg_120[ck][0]).abs().max().item()) == 0.0
            # All 4 arms strictly pairwise distinct at t = 120 (raw AND EMA)
            for i in range(4):
                for j in range(i + 1, 4):
                    assert not torch.equal(pol_120[i], pol_120[j]), f"{dom_label} raw arms {i},{j} identical at t=120"
                    assert not torch.equal(ema_120[i], ema_120[j]), f"{dom_label} ema arms {i},{j} identical at t=120"

    print(
        "[PASS] torch checks: Suite 1 (BIT-FOR-BIT torch.equal raw+EMA on lr_const & lr_lin10, 105 passes, avg_from=40, BOTH domains) | "
        "Suite 2 (exact lr_r(t) + exact 0.0 lr_late==lr_const through t=T/2) | "
        "Suite 3 (6/6 distinct raw & EMA at t=120 + L.LAMBDA/L.CLIP/L.WIDTH restored normal+exc)"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("all", "cfr", "torch"), default="all")
    ap.add_argument("--payload", default=None)
    args = ap.parse_args()

    if args.stage == "cfr":
        run_cfr_checks(args.payload)
    elif args.stage == "torch":
        run_torch_checks(args.payload)
    else:
        with tempfile.TemporaryDirectory() as td:
            payload = str(Path(td) / "th36_test_payload.json")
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
                [TORCH_PYTHON, str(Path(__file__).resolve()), "--stage", "torch", "--payload", payload],
                env=env,
            )
            if r.returncode != 0:
                sys.exit(r.returncode)
        print("[ALL T36 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
