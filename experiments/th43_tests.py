"""Unit tests for Topic T43 (LR schedule lin10 vs const vs late under ref_ema99 on passive EMA avg=0.99).

Verifies BEFORE committing code or running any trial or main seed (1,225,000-1,225,999):
  1. Strict bit-for-bit torch.equal parity of learn_t43_ema_batched vs unmodified native t94_trainer.learn
     (ref: ema, decay: 0.99, every: 1, avg: 0.99) on BOTH ema99_lin10 (end=0.1) AND ema99_const (end=1.0)
     over 120 passes (avg_from = 40) on BOTH Domain A and Domain B (raw & EMA kept_avg, B2).
  2. Exact schedule causality (B3): at passes = 120 (t_cut = 60), ema99_late matches ema99_const
     bit-for-bit (0.0 diff raw & EMA) through t = 60 and diverges cleanly by t = 120 (6/6 strictly
     pairwise distinct across all 4 arms at t = 120, raw & EMA). Also verifies odd-passes gate strictly
     on "ema99_late" in arm_r.
  3. Native every100_lin10 parity vs T.run-fed T.learn + L.LAMBDA/L.CLIP/L.WIDTH restored in finally:
     on BOTH learn_t43_ema_batched and run_native_every100 (normal & injected exception, M4).
  4. Exact cond_expl(0..3) <= 1e-12, deterministic dedup Domain A (112 -> 113) & Domain B (112 -> 113,
     including th42-{a,b}-games.csv, unconditional FileNotFoundError), and exhaustive 81/81
     (NN1, NN2, NN3, NN4) -> R1-R6 partition check verifying exact counts (12, 12, 9, 6, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th43_tests.py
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
    import th43_run as R43

    # --- 1. Domain A geometry & strict dedup (112 -> 113 + FileNotFoundError) ---
    seed_a = R43.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R43.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R43.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 14, f"Expected 14 prior A CSVs, got {len(prior_a)}"
    assert any(p.name == "th42-a-games.csv" for p in prior_a)
    sigs_a, seeds_a = R43.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 112 and len(sigs_a) == 112, f"Expected 112 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R43.a_load_dedup_filter([], prior_a + [Path("nonexistent_th43_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R43.a_select_and_export(
            td_p / "ta", seed_a, R43.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 112 and stats_ta["initial_dedup_seeds"] == 112
        rows_ma, stats_ma = R43.a_select_and_export(
            td_p / "ma", seed_a, R43.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 113 and stats_ma["initial_dedup_seeds"] == 113
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (112 -> 113 + FileNotFoundError) ---
    seed_b = R43.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R43.B_STAGES, seed_b, p_type=R43.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R43.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R43.B_STAGES, seed_b, p_type=R43.B_P_TYPE)
    t29_b = G31.build_t29_dict(R43.B_STAGES, seed_b, p_type=R43.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R43.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1225999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R43.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R43.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 14, f"Expected 14 prior B CSVs, got {len(prior_b)}"
    assert any(p.name == "th42-b-games.csv" for p in prior_b)
    sigs_b, seeds_b = R43.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 112 and len(sigs_b) == 112, f"Expected 112 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R43.b_load_dedup_filter([], prior_b + [Path("nonexistent_th43_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R43.b_select_and_export(
            td_p / "tb", seed_b, R43.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 112 and stats_tb["initial_dedup_seeds"] == 112
        rows_mb, stats_mb = R43.b_select_and_export(
            td_p / "mb", seed_b, R43.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 113 and stats_mb["initial_dedup_seeds"] == 113
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (NN1, NN2, NN3, NN4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R43.NN1_VALUES, R43.NN2_VALUES, R43.NN3_VALUES, R43.NN4_VALUES):
        out = R43.map_combined_outcome(v1, v2, v3, v4)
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
        f"[PASS] cfr checks: A trial={seed_a} (112->113 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (112->113 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th43_run as R43

    torch.set_num_threads(1)

    # --- Exact lr_for_arm schedule checks (B3) ---
    for T_len in (120, 600, 1200):
        half = T_len // 2
        for t in range(1, T_len + 1):
            assert R43.lr_for_arm("ema99_const", t, T_len) == 0.001
            if t <= half:
                assert R43.lr_for_arm("ema99_late", t, T_len) == 0.001
            else:
                exp = 0.001 * (1.0 - 0.9 * (t - half) / half)
                assert abs(R43.lr_for_arm("ema99_late", t, T_len) - exp) <= 1e-15
        assert abs(R43.lr_for_arm("ema99_lin10", 1, T_len) - 0.001) <= 1e-15
        assert abs(R43.lr_for_arm("ema99_lin10", T_len, T_len) - 0.0001) <= 1e-15
        assert abs(R43.lr_for_arm("ema99_late", T_len, T_len) - 0.0001) <= 1e-15

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Gate check: assert passes % 2 == 0 strictly on "ema99_late" in arm_r ---
        odd_failed = False
        try:
            R43.learn_t43_ema_batched(
                L.Game(str(jpath_b)), [1225991], 5,
                R43.make_arm_options(R43.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                arm_r=["ema99_late"], decay=0.99, avg=0.99, avg_from=2, keep_at=(),
            )
        except AssertionError:
            odd_failed = True
        assert odd_failed, "ema99_late must assert even passes"
        # Non-late arms on odd passes must succeed
        R43.learn_t43_ema_batched(
            L.Game(str(jpath_b)), [1225991, 1225992], 5,
            R43.make_arm_options(R43.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
            arm_r=["ema99_lin10", "ema99_const"], decay=0.99, avg=0.99, avg_from=2, keep_at=(),
        )

        # --- Suite 3b (M4): try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R43.learn_t43_ema_batched(
                L.Game(str(jpath_b)), [1225991], 4,
                R43.make_arm_options(R43.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                arm_r=["ema99_late"], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_loss_fn = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected")

            T.loss_of = boom
            caught = False
            try:
                R43.learn_t43_ema_batched(
                    L.Game(str(jpath_b)), [1225991], 4,
                    R43.make_arm_options(R43.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                    arm_r=["ema99_late"], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            T.loss_of = boom
            caught2 = False
            try:
                R43.run_native_every100(str(jpath_b), [1225991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suites 1, 2, 3a on BOTH domains (passes = 120, t_cut = 60, avg_from = 40) ---
        passes_par = 120
        avg_from_par = 40
        games_par = 16
        ck_par = (1, 40, 60, 90, 120)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R43.PART_A_SHARE, [1225991, 1225992]),
            ("DomainB", jpath_b, R43.PART_B_SHARE, [1225993, 1225994]),
        ):
            # --- Suite 1 (B2): Exact torch.equal parity on ema99_lin10 & ema99_const (120 passes, avg_from=40) ---
            seeds_flat = list(par_seeds) * 3
            arm_r = ["ema99_lin10"] * 2 + ["ema99_const"] * 2 + ["ema99_late"] * 2
            o_bat = R43.make_arm_options(R43.EMA_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            R43.learn_t43_ema_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                arm_r=arm_r, decay=0.99, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            for arm_idx, arm_cfg in ((0, R43.EMA_ARMS[0]), (1, R43.EMA_ARMS[1])):
                g_nat = L.Game(str(jpath))
                ep_nat, mx_nat = R43.make_dummy_exact_policies(g_nat, passes_par)
                o_nat = R43.make_arm_options(arm_cfg, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
                keep_nat, kavg_nat = {}, {}
                ol = L.LAMBDA
                L.LAMBDA = R43.LOCKED_LAMBDA
                try:
                    T.learn(
                        g_nat, list(par_seeds), passes_par, o_nat,
                        ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                    )
                finally:
                    L.LAMBDA = ol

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

            # --- Suite 2 (B3): exact 0.0 diff ema99_late == ema99_const through t_cut = 60 (raw & EMA) ---
            for ck in (1, 40, 60):
                assert float((keep_bat[ck][4:6] - keep_bat[ck][2:4]).abs().max().item()) == 0.0, (
                    f"{dom_label} ema99_late raw diverged from ema99_const at t={ck}"
                )
                if ck >= avg_from_par:
                    assert float((kavg_bat[ck][4:6] - kavg_bat[ck][2:4]).abs().max().item()) == 0.0, (
                        f"{dom_label} ema99_late EMA diverged from ema99_const at t={ck}"
                    )

            # --- Suite 3a: Native every100_lin10 dummy-exact_policies parity vs T.run-fed T.learn (120 passes) ---
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R43.make_arm_options(R43.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol = L.LAMBDA
            L.LAMBDA = R43.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA = ol

            _rows_dum, keep_dum, kavg_dum = R43.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} every100_lin10 dummy vs real raw mismatch at t={ck}"
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} every100_lin10 dummy vs real EMA mismatch at t={ck}"

            # --- 6/6 pairwise distinctness across all 4 arms at t = 120 (raw & EMA) ---
            raw_arms = {
                "every100_lin10": keep_dum[120],
                "ema99_lin10": keep_bat[120][0:2],
                "ema99_const": keep_bat[120][2:4],
                "ema99_late": keep_bat[120][4:6],
            }
            ema_arms = {
                "every100_lin10": kavg_dum[120],
                "ema99_lin10": kavg_bat[120][0:2],
                "ema99_const": kavg_bat[120][2:4],
                "ema99_late": kavg_bat[120][4:6],
            }
            names = list(raw_arms.keys())
            for nm in names:
                assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
            for a, b in itertools.combinations(names, 2):
                assert (raw_arms[a] - raw_arms[b]).abs().max().item() > 0.0, f"{dom_label} raw {a} == {b}"
                assert (ema_arms[a] - ema_arms[b]).abs().max().item() > 0.0, f"{dom_label} ema {a} == {b}"

    print(
        "[PASS] torch checks: B2 BIT-FOR-BIT torch.equal parity (ema99_lin10 & ema99_const, raw & EMA, 120 passes, A & B) | "
        "B3 causality (ema99_late == ema99_const exact 0.0 through t=60, odd-passes gate OK) | "
        "native every100_lin10 dummy-exact_policies == T.run-fed T.learn bit-for-bit | "
        "6/6 arms strictly distinct at t=120 raw & EMA | L.LAMBDA/CLIP/WIDTH cleanup verified (normal & exception)"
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
    print("[ALL T43 TESTS PASSED]")


if __name__ == "__main__":
    main()
