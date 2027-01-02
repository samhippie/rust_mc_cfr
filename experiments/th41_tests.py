"""Unit tests for Topic T41 (ref_ema99 + s01 / visit_q75 vs every100_s05).

Verifies BEFORE committing code or running any trial or main seed (1,222,000-1,222,999):
  1. Domain A geometry, deterministic dedup (96 -> 97 including th40-a-games.csv) + FileNotFoundError.
  2. Domain B geometry, exact cond_expl(0..3) <= 1e-12, deterministic dedup (96 -> 97 including
     th40-b-games.csv) + FileNotFoundError.
  3. Exhaustive 81/81 (LL1, LL2, LL3, LL4) -> R1-R6 partition check verifying exact counts
     (6, 6, 50, 3, 15, 1) and semantic invariants, plus exact df=7 t_crit.
  4. PyTorch checks:
     - share_vec_of_visits bounds/formula & float32 T.with_share broadcast parity (<= 1e-6).
     - L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & injected exception on BOTH
       learn_t41_ema_batched and run_native_every100).
     - Bit-for-bit torch.equal parity of learn_t41_ema_batched vs unmodified native t94_trainer.learn
       (ref:ema, decay:0.99, every:1, avg:0.99) on ema99_s05 AND ema99_s01 (BOTH raw & EMA kept_avg)
       over 105 passes (avg_from = 40) on BOTH Domain A and Domain B.
     - Live 205-pass causality test for ema99_vq75 (BOTH raw & EMA): exact 0.0 diff vs ema99_s05
       through t = 100, exact t = 101 toward verified against share_vec_of_visits(cum_visits_100),
       6/6 pairwise distinct arms at t = 205 (raw & EMA), share_vec strictly in [0.005, 0.05].

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th41_tests.py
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
    import th41_run as R41

    # --- 1. Part A geometry & strict dedup (96 -> 97 + FileNotFoundError) ---
    seed_a = R41.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R41.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R41.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 12
    assert any(p.name == "th40-a-games.csv" for p in prior_a)
    sigs_a, seeds_a = R41.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 96 and len(sigs_a) == 96, f"Expected 96 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R41.a_load_dedup_filter([], prior_a + [Path("nonexistent_th41_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R41.a_select_and_export(
            td_p / "ta", seed_a, R41.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 96 and stats_ta["initial_dedup_seeds"] == 96
        rows_ma, stats_ma = R41.a_select_and_export(
            td_p / "ma", seed_a, R41.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 97 and stats_ma["initial_dedup_seeds"] == 97
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Part B geometry, cond_expl <= 1e-12 & strict dedup (96 -> 97 + FileNotFoundError) ---
    seed_b = R41.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R41.B_STAGES, seed_b, p_type=R41.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R41.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R41.B_STAGES, seed_b, p_type=R41.B_P_TYPE)
    t29_b = G31.build_t29_dict(R41.B_STAGES, seed_b, p_type=R41.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R41.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1222999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R41.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R41.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 12
    assert any(p.name == "th40-b-games.csv" for p in prior_b)
    sigs_b, seeds_b = R41.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 96 and len(sigs_b) == 96, f"Expected 96 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R41.b_load_dedup_filter([], prior_b + [Path("nonexistent_th41_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R41.b_select_and_export(
            td_p / "tb", seed_b, R41.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 96 and stats_tb["initial_dedup_seeds"] == 96
        rows_mb, stats_mb = R41.b_select_and_export(
            td_p / "mb", seed_b, R41.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 97 and stats_mb["initial_dedup_seeds"] == 97
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (LL1, LL2, LL3, LL4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R41.LL1_VALUES, R41.LL2_VALUES, R41.LL3_VALUES, R41.LL4_VALUES):
        out = R41.map_combined_outcome(v1, v2, v3, v4)
        row_counts[out["row"]] += 1
        has_win = any(v in R41.WIN_SET for v in (v1, v2, v3, v4))
        has_loss = any(v in R41.LOSS_SET for v in (v1, v2, v3, v4))
        if out["row"] in ("R1", "R2", "R4"):
            assert (not has_loss) and has_win
        elif out["row"] == "R3":
            assert has_win and has_loss
        elif out["row"] == "R5":
            assert has_loss and (not has_win)
        elif out["row"] == "R6":
            assert (not has_win) and (not has_loss)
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
        f"[PASS] cfr checks: A trial={seed_a} (96->97 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (96->97 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th41_run as R41

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        g_a = L.Game(str(jpath_a))
        g_b = L.Game(str(jpath_b))

        # --- share_vec_of_visits & float32 T.with_share broadcast parity ---
        z = torch.zeros(16, dtype=torch.float64)
        sv_z = R41.share_vec_of_visits(z, q=0.75)
        assert sv_z.dtype == torch.float64 and torch.equal(sv_z, torch.full((16,), 0.05, dtype=torch.float64))
        cv = torch.tensor([0.0, 0.0, 1.0, 5.0, 10.0, 20.0, 40.0, 80.0, 100.0, 200.0], dtype=torch.float64)
        sv = R41.share_vec_of_visits(cv, q=0.75)
        assert float(sv.min().item()) == 0.005 and float(sv.max().item()) == 0.05

        for dom_g in (g_a, g_b):
            torch.manual_seed(1222990)
            ref = torch.log_softmax(torch.where(dom_g.legal, torch.randn(1, dom_g.NI, dom_g.A), L.MASKED), 2).to(torch.float32)
            sv_test = torch.linspace(0.005, 0.05, dom_g.NI, dtype=torch.float64)
            out_ws = T.with_share(dom_g, ref, sv_test.to(torch.float32).view(1, dom_g.NI, 1))
            assert out_ws.dtype == torch.float32
            uniform = dom_g.legal.double() / dom_g.legal.sum(1, keepdim=True).double()
            manual = torch.empty_like(ref, dtype=torch.float64)
            for idx_i in range(dom_g.NI):
                s_i = float(sv_test[idx_i].item())
                p_i = (1.0 - s_i) * ref[0, idx_i].double().exp() + s_i * uniform[idx_i]
                manual[0, idx_i] = torch.where(dom_g.legal[idx_i], p_i.log(), ref[0, idx_i].double())
            assert float((out_ws.double() - manual).abs().max().item()) <= 1e-6

        # --- try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH (normal & injected exc) ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R41.learn_t41_ema_batched(
                L.Game(str(jpath_b)), [1222991], 4,
                R41.make_arm_options(R41.EMA_ARMS[0], share=0.05, games=16, avg=0.99, avg_from=2),
                arm_r=["ema99_vq75"], avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_loss_fn = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected")

            T.loss_of = boom
            caught = False
            try:
                R41.learn_t41_ema_batched(
                    L.Game(str(jpath_b)), [1222991], 4,
                    R41.make_arm_options(R41.EMA_ARMS[0], share=0.05, games=16, avg=0.99, avg_from=2),
                    arm_r=["ema99_vq75"], avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            T.loss_of = boom
            caught2 = False
            try:
                R41.run_native_every100(str(jpath_b), [1222991], 4, share=0.05, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Bit-for-bit torch.equal parity on ema99_s05 & ema99_s01 (raw & EMA, 105 passes, A & B) ---
        passes_par = 105
        avg_from_par = 40
        games_par = 16
        ck_par = (1, 40, 70, 100, 105)

        for dom_label, jpath, par_seeds in (
            ("DomainA", jpath_a, [1222991, 1222992]),
            ("DomainB", jpath_b, [1222993, 1222994]),
        ):
            seeds_flat = list(par_seeds) * 3
            arm_r = ["ema99_s05"] * 2 + ["ema99_s01"] * 2 + ["ema99_vq75"] * 2
            o_bat = R41.make_arm_options(R41.EMA_ARMS[0], share=0.05, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            R41.learn_t41_ema_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                arm_r=arm_r, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            for arm_idx, (arm_cfg, sh_val) in enumerate(((R41.EMA_ARMS[0], 0.05), (R41.EMA_ARMS[1], 0.01))):
                g_nat = L.Game(str(jpath))
                ep_nat, mx_nat = R41.make_dummy_exact_policies(g_nat, passes_par)
                o_nat = R41.make_arm_options(arm_cfg, share=sh_val, games=games_par, avg=0.99, avg_from=avg_from_par)
                keep_nat, kavg_nat = {}, {}
                ol = L.LAMBDA
                L.LAMBDA = R41.LOCKED_LAMBDA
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
                    if ck >= avg_from_par:
                        assert torch.equal(kavg_bat[ck][sl], kavg_nat[ck]), f"{dom_label} {arm_cfg['name']} EMA mismatch at t={ck}"

            # ema99_vq75 matches ema99_s05 with exact 0.0 diff through t = 100 (raw & EMA)
            for ck in (1, 40, 70, 100):
                assert float((keep_bat[ck][4:6] - keep_bat[ck][0:2]).abs().max().item()) == 0.0
                if ck >= avg_from_par:
                    assert float((kavg_bat[ck][4:6] - kavg_bat[ck][0:2]).abs().max().item()) == 0.0

        # --- Live 205-pass causality test (t=100 exact 0.0, t=101 toward verify, 6/6 distinct at t=205) ---
        passes_live = 205
        avg_from_live = 40
        orig_loss_of = T.loss_of
        call_count = [0]
        toward_at_101 = {}
        minibatches_per_pass = 2 * L.MINIBATCHES

        def checking_loss_b(game, model, old, toward, spread, alpha, batch, turned, brake):
            call_count[0] += 1
            pass_idx = (call_count[0] - 1) // minibatches_per_pass + 1
            assert toward.dtype == torch.float32
            if pass_idx <= 100:
                assert float((old[2] - old[0]).abs().max().item()) == 0.0
                assert float((toward[2] - toward[0]).abs().max().item()) == 0.0
            elif pass_idx == 101 and (call_count[0] - 1) % minibatches_per_pass == 0:
                toward_at_101["vq75"] = toward[2].detach().clone()
                toward_at_101["s05"] = toward[0].detach().clone()
            return orig_loss_of(game, model, old, toward, spread, alpha, batch, turned, brake)

        keep_b_live, kavg_b_live, state_b_live = {}, {}, {}
        T.loss_of = checking_loss_b
        try:
            R41.learn_t41_ema_batched(
                L.Game(str(jpath_b)), [1222993] * 3, passes_live,
                R41.make_arm_options(R41.EMA_ARMS[0], share=0.05, games=32, avg=0.99, avg_from=avg_from_live),
                arm_r=["ema99_s05", "ema99_s01", "ema99_vq75"],
                avg=0.99, avg_from=avg_from_live,
                keep_at=(100, passes_live), keep=keep_b_live, kept_avg=kavg_b_live,
                state_out=state_b_live, state_at=(100,),
            )
        finally:
            T.loss_of = orig_loss_of

        assert call_count[0] == passes_live * minibatches_per_pass
        assert float((keep_b_live[100][2] - keep_b_live[100][0]).abs().max().item()) == 0.0
        assert float((kavg_b_live[100][2] - kavg_b_live[100][0]).abs().max().item()) == 0.0

        st100 = state_b_live["t100"]
        assert torch.equal(st100["last_used_share_vec"][2], torch.full((g_b.NI,), 0.05, dtype=torch.float64))
        sv_100 = R41.share_vec_of_visits(st100["cum_visits"][2], q=0.75)
        assert torch.equal(st100["share_vec"][2], sv_100)
        exp_toward_101 = T.with_share(g_b, st100["reference"][2:3], sv_100.to(torch.float32).view(1, g_b.NI, 1))[0]
        assert torch.equal(toward_at_101["vq75"], exp_toward_101)
        assert not torch.equal(toward_at_101["vq75"], toward_at_101["s05"])

        # Compare all 4 arms at t = 205 (raw & EMA) -> 6/6 pairwise distinct
        _rn, keep_n, kavg_n = R41.run_native_every100(
            str(jpath_b), [1222993], passes_live, share=0.05,
            avg=0.99, avg_from=avg_from_live, keep_at=(passes_live,), games=32,
        )
        raw_arms = {
            "every100_s05": keep_n[passes_live][0],
            "ema99_s05": keep_b_live[passes_live][0],
            "ema99_s01": keep_b_live[passes_live][1],
            "ema99_vq75": keep_b_live[passes_live][2],
        }
        ema_arms = {
            "every100_s05": kavg_n[passes_live][0],
            "ema99_s05": kavg_b_live[passes_live][0],
            "ema99_s01": kavg_b_live[passes_live][1],
            "ema99_vq75": kavg_b_live[passes_live][2],
        }
        names = list(raw_arms.keys())
        for nm in names:
            assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
        for a, b in itertools.combinations(names, 2):
            assert (raw_arms[a] - raw_arms[b]).abs().max().item() > 0.0, f"raw {a} == {b}"
            assert (ema_arms[a] - ema_arms[b]).abs().max().item() > 0.0, f"ema {a} == {b}"

        sv_final = state_b_live["final_share_vec"][2]
        assert float(sv_final.min().item()) >= 0.005 - 1e-15 and float(sv_final.max().item()) <= 0.05 + 1e-15

    print(
        "[PASS] torch checks: share_vec_of_visits & float32 T.with_share<=1e-6 | "
        "L.LAMBDA/CLIP/WIDTH cleanup (normal + injected exc) | "
        "exact torch.equal parity (ema99_s05 & ema99_s01 raw & EMA, 105 passes, A & B) | "
        "ema99_vq75 exact 0.0 diff t<=100 + exact t=101 toward + 6/6 distinct at t=205 raw & EMA"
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
    print("[ALL T41 TESTS PASSED]")


if __name__ == "__main__":
    main()
