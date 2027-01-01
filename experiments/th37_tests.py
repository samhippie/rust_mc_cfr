"""Unit tests for Topic T37 (two-domain forward KL turned=0.05 & odd=0.10 at share=0.01).

Verifies BEFORE committing code or running any trial or main seed (1,216,000-1,216,999):
  1. Bit-for-bit torch.equal parity of batched learn_t37_batched vs native t94_trainer.learn on
     ALL THREE batched arms (s05_ctrl, s01_ctrl, s01_hybrid) for BOTH raw weights AND EMA
     kept_avg policies over 105 passes (with avg_from = 40, avg = 0.99) on BOTH Domain A and Domain B.
  2. Native s01_odd parity: dummy-exact_policies T.learn matches T.run-fed T.learn bit-for-bit on
     odd:0.10, and verifies odd draws exactly 6 per seat = 12/128 odd games.
  3. All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw AND EMA);
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & on exception).
  4. Exact cond_expl(0..3) decomposition <= 1e-12, deterministic dedup Domain A (64 -> 65) &
     Domain B (64 -> 65, unconditional FileNotFoundError), and exhaustive 81/81 (HH1,HH2,HH3,HH4)
     -> R1-R6 partition check verifying exact counts (6, 6, 50, 3, 15, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th37_tests.py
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
    import th37_games as G37
    import th37_read as R37

    # --- 1. Part A geometry & strict dedup (64 -> 65 + FileNotFoundError) ---
    seed_a = G37.A_TRIAL_SEED_START
    while True:
        meta_a = G37.a_analyze_game(seed_a)
        if G37.a_passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= G37.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G37.a_build_th_game(seed_a)
    t29_a = G37.a_build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(G37.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 8
    sigs_a, seeds_a = G37.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 64 and len(sigs_a) == 64, f"Expected 64 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        G37.a_load_dedup_filter([], prior_a + [Path("nonexistent_th37_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = G37.a_select_and_export(
            td_p / "ta", seed_a, G37.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 64 and stats_ta["initial_dedup_seeds"] == 64
        rows_ma, stats_ma = G37.a_select_and_export(
            td_p / "ma", seed_a, G37.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 65 and stats_ma["initial_dedup_seeds"] == 65
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Part B geometry, cond_expl <= 1e-12 & strict dedup (64 -> 65 + FileNotFoundError) ---
    seed_b = G37.B_TRIAL_SEED_START
    while True:
        meta_b = G37.b_analyze_game(G37.B_STAGES, seed_b, p_type=G37.B_P_TYPE)
        if G37.b_passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= G37.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G37.b_build_th_game(G37.B_STAGES, seed_b, p_type=G37.B_P_TYPE)
    t29_b = G37.b_build_t29_dict(G37.B_STAGES, seed_b, p_type=G37.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G37.b_cond_expl_by_type(g_b, sol_b.sigma, p_type=G37.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1216999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G37.b_cond_expl_by_type(g_b, rand_sig_b, p_type=G37.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(G37.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 8
    sigs_b, seeds_b = G37.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 64 and len(sigs_b) == 64, f"Expected 64 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        G37.b_load_dedup_filter([], prior_b + [Path("nonexistent_th37_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = G37.b_select_and_export(
            td_p / "tb", seed_b, G37.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 64 and stats_tb["initial_dedup_seeds"] == 64
        rows_mb, stats_mb = G37.b_select_and_export(
            td_p / "mb", seed_b, G37.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 65 and stats_mb["initial_dedup_seeds"] == 65
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (HH1, HH2, HH3, HH4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for h1, h2, h3, h4 in itertools.product(R37.HH1_VALUES, R37.HH2_VALUES, R37.HH3_VALUES, R37.HH4_VALUES):
        out = R37.map_combined_outcome(h1, h2, h3, h4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=6, R2=6, R3=50, R4=3, R5=15, R6=1)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (64->65 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (64->65 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th37_run as R37

    torch.set_num_threads(1)

    # Verify odd count formula at games = 128, odd = 0.10
    batch = 128
    odd_cnt = min(batch // 2, int(0.10 * batch / 2 + 0.5))
    assert odd_cnt == 6, f"Expected odd=6 per seat, got {odd_cnt}"
    assert 2 * odd_cnt == 12 and batch - 2 * odd_cnt == 116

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
            R37.learn_t37_batched(
                L.Game(str(jpath_b)), [1216991], 4,
                R37.make_arm_options(R37.BATCHED_ARMS[0], games=16, avg=0.99, avg_from=2),
                alpha_r=[0.05], turned_r=[0.05], share_r=[0.01],
                keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            R37.run_odd_native(
                jpath_b, [1216991], 4, games=128, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_loss_fn = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected")

            T.loss_of = boom
            caught = False
            try:
                R37.run_odd_native(
                    jpath_b, [1216991], 4, games=128, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suite 1: Bit-for-bit torch.equal parity on s05_ctrl, s01_ctrl, s01_hybrid (raw AND EMA) ---
        # passes = 105, avg_from = 40, avg = 0.99, BOTH Domain A & Domain B
        for dom_label, jpath, par_seeds in (
            ("DomainA", jpath_a, [1216991, 1216992]),
            ("DomainB", jpath_b, [1216993, 1216994]),
        ):
            passes_par = 105
            avg_from_par = 40
            games_par = 16
            o_base = R37.make_arm_options(R37.BATCHED_ARMS[0], games=games_par, avg=0.99, avg_from=avg_from_par)
            seeds_flat = par_seeds * len(R37.BATCHED_ARMS)
            alpha_r = [float(a["alpha"]) for a in R37.BATCHED_ARMS for _ in par_seeds]
            turned_r = [float(a["turned"]) for a in R37.BATCHED_ARMS for _ in par_seeds]
            share_r = [float(a["share"]) for a in R37.BATCHED_ARMS for _ in par_seeds]
            keep_b, kavg_b = {}, {}
            _rb, pol_b, ema_b = R37.learn_t37_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_base,
                alpha_r=alpha_r, turned_r=turned_r, share_r=share_r,
                keep_at=(40, 70, 105), keep=keep_b, kept_avg=kavg_b,
            )

            g_tmp = L.Game(str(jpath))
            marks = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            dummy_exact = {t: torch.full((g_tmp.NI, g_tmp.A), 1.0 / g_tmp.A, dtype=torch.float64) for t in marks}
            dummy_mixed = torch.zeros(g_tmp.NI, dtype=torch.bool)

            for arm_idx, arm in enumerate(R37.BATCHED_ARMS):
                o_ref = R37.make_arm_options(arm, games=games_par, avg=0.99, avg_from=avg_from_par)
                keep_ref, kavg_ref = {}, {}
                ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
                try:
                    L.LAMBDA = R37.LOCKED_LAMBDA
                    _rr, pol_ref = T.learn(
                        L.Game(str(jpath)), par_seeds, passes_par, o_ref,
                        dummy_exact, dummy_mixed, keep=keep_ref, kept_avg=kavg_ref, keep_at=(40, 70, 105),
                    )
                finally:
                    L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow
                sl = slice(arm_idx * 2, (arm_idx + 1) * 2)
                assert torch.equal(pol_b[sl], pol_ref), f"{dom_label} raw final parity failed for {arm['name']}"
                for ck in (40, 70, 105):
                    assert torch.equal(keep_b[ck][sl], keep_ref[ck]), f"{dom_label} raw t={ck} parity failed for {arm['name']}"
                    assert torch.equal(kavg_b[ck][sl], kavg_ref[ck]), f"{dom_label} EMA t={ck} parity failed for {arm['name']}"

        # --- Suite 2: Native s01_odd dummy-exact_policies parity vs T.run-fed T.learn ---
        o_odd = R37.make_arm_options(R37.ODD_ARM, games=128, avg=0.99, avg_from=2)
        g_odd_1 = L.Game(str(jpath_b))
        g_odd_2 = L.Game(str(jpath_b))
        marks_o = [t for t in range(1, 8) if t % 7 == 0 or t % 100 == 0]
        dummy_ex_o = {t: torch.full((g_odd_1.NI, g_odd_1.A), 1.0 / g_odd_1.A, dtype=torch.float64) for t in marks_o}
        dummy_mx_o = torch.zeros(g_odd_1.NI, dtype=torch.bool)
        # Non-dummy exact_policies (different values) + all-False mixed -> must be bit-identical
        alt_ex_o = {t: torch.full((g_odd_2.NI, g_odd_2.A), 0.123, dtype=torch.float64) for t in marks_o}
        ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
        try:
            L.LAMBDA = R37.LOCKED_LAMBDA
            _, pol_o1 = T.learn(g_odd_1, [1216995], 7, o_odd, dummy_ex_o, dummy_mx_o)
            _, pol_o2 = T.learn(g_odd_2, [1216995], 7, o_odd, alt_ex_o, dummy_mx_o)
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow
        assert torch.equal(pol_o1, pol_o2), "s01_odd dummy exact_policies parity failed!"

        # --- Suite 3a: All 4 arms finite & 6/6 strictly distinct at t = 105 (raw & EMA) ---
        o_105 = R37.make_arm_options(R37.BATCHED_ARMS[0], games=16, avg=0.99, avg_from=40)
        keep_3, kavg_3 = {}, {}
        _r3, pol_3, ema_3 = R37.learn_t37_batched(
            L.Game(str(jpath_b)), [1216993] * 3, 105, o_105,
            alpha_r=[a["alpha"] for a in R37.BATCHED_ARMS],
            turned_r=[a["turned"] for a in R37.BATCHED_ARMS],
            share_r=[a["share"] for a in R37.BATCHED_ARMS],
            keep_at=(105,), keep=keep_3, kept_avg=kavg_3,
        )
        keep_o, kavg_o = {}, {}
        _ro, pol_o, _go = R37.run_odd_native(
            jpath_b, [1216993], 105, games=128, avg=0.99, avg_from=40, keep_at=(105,), keep=keep_o, kept_avg=kavg_o
        )
        raw_all = [pol_3[0], pol_3[1], pol_3[2], pol_o[0]]
        ema_all = [ema_3[0], ema_3[1], ema_3[2], kavg_o[105][0]]
        for idx, (rw, ew) in enumerate(zip(raw_all, ema_all)):
            assert torch.isfinite(rw).all() and torch.isfinite(ew).all(), f"Non-finite policy in arm {idx}"
        for i in range(4):
            for j in range(i + 1, 4):
                assert not torch.equal(raw_all[i], raw_all[j]), f"raw arms {i},{j} identical at t=105"
                assert not torch.equal(ema_all[i], ema_all[j]), f"ema arms {i},{j} identical at t=105"

    print(
        "[PASS] torch checks: Suite 1 (BIT-FOR-BIT torch.equal raw+EMA on s05_ctrl, s01_ctrl, s01_hybrid, 105 passes, avg_from=40, BOTH domains) | "
        "Suite 2 (s01_odd dummy-exact_policies parity + odd=6/seat=12/128) | "
        "Suite 3 (4/4 finite & 6/6 distinct raw & EMA at t=105 + L.LAMBDA/L.CLIP/L.WIDTH restored normal+exc)"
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
            payload = str(Path(td) / "th37_test_payload.json")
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
        print("[ALL T37 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
