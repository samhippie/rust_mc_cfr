"""Unit tests for Topic T47 (Payoff-Unit Dynamic Pull --pull-target 0.10 vs Fixed-Norm Pull {0.35, 0.50}
under ref_ema99 vs every100_pt10).

Verifies BEFORE committing code or running any trial or main seed (1,231,000-1,231,999):
  1. Bit-for-bit torch.equal parity of ema99_pt10 vs unmodified native t94_trainer.learn
     (ref: ema, decay = 0.99, alpha = 0.10, raw & EMA, 105 passes, avg_from = 40, BOTH domains).
  2. Exact bit-for-bit torch.equal check of loss_of_t47 fixed-norm arms (fn35, fn50) against standalone
     alpha_norm * pull - gain / spread + L.VALUE * error, PLUS autograd sanity check verifying
     d(loss)/d(pull) == alpha_norm independent of spread (whereas ema99_pt10 has d(loss)/d(pull) == 0.10 / spread).
  3. Native every100_pt10 parity vs T.run-fed T.learn (105 passes, raw & EMA, BOTH domains) +
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & injected exception).
  4. All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA); cond_expl(0..3) <= 1e-12;
     18 prior CSVs dedup 144 -> 145 with unconditional FileNotFoundError; exhaustive 81/81
     (SS1, SS2, SS3, SS4) -> R1-R6 partition check verifying exact counts (12, 12, 9, 6, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th47_tests.py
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
    import th47_run as R47

    # --- 1. Domain A geometry & strict dedup (144 -> 145 + FileNotFoundError) ---
    seed_a = R47.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R47.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R47.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 18, f"Expected 18 prior A CSVs, got {len(prior_a)}"
    sigs_a, seeds_a = R47.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 144 and len(sigs_a) == 144, f"Expected 144 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R47.a_load_dedup_filter([], prior_a + [Path("nonexistent_th47_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R47.a_select_and_export(
            td_p / "ta", seed_a, R47.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 144 and stats_ta["initial_dedup_seeds"] == 144
        rows_ma, stats_ma = R47.a_select_and_export(
            td_p / "ma", seed_a, R47.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 145 and stats_ma["initial_dedup_seeds"] == 145
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (144 -> 145 + FileNotFoundError) ---
    seed_b = R47.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R47.B_STAGES, seed_b, p_type=R47.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R47.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R47.B_STAGES, seed_b, p_type=R47.B_P_TYPE)
    t29_b = G31.build_t29_dict(R47.B_STAGES, seed_b, p_type=R47.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R47.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1231999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R47.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R47.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 18, f"Expected 18 prior B CSVs, got {len(prior_b)}"
    sigs_b, seeds_b = R47.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 144 and len(sigs_b) == 144, f"Expected 144 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R47.b_load_dedup_filter([], prior_b + [Path("nonexistent_th47_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R47.b_select_and_export(
            td_p / "tb", seed_b, R47.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 144 and stats_tb["initial_dedup_seeds"] == 144
        rows_mb, stats_mb = R47.b_select_and_export(
            td_p / "mb", seed_b, R47.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 145 and stats_mb["initial_dedup_seeds"] == 145
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (SS1, SS2, SS3, SS4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R47.SS1_VALUES, R47.SS2_VALUES, R47.SS3_VALUES, R47.SS4_VALUES):
        out = R47.map_combined_outcome(v1, v2, v3, v4)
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
        f"[PASS] cfr checks: A trial={seed_a} (144->145 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (144->145 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th47_run as R47

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Suite 2: Exact bit-for-bit loss_of_t47 check & autograd d(loss)/d(pull) sanity ---
        orig_clip = L.CLIP
        L.CLIP = R47.LOCKED_CLIP
        try:
            g = L.Game(str(jpath_b))
            g.final = g.final.float()
            R = 3
            gen = torch.Generator().manual_seed(1231998)
            logits = torch.randn(R, g.NI, g.A, generator=gen, dtype=torch.float32)
            values = torch.randn(R, g.NI, generator=gen, dtype=torch.float32)
            old = torch.log_softmax(torch.where(g.legal, torch.randn(R, g.NI, g.A, generator=gen), L.MASKED), 2)
            ref = torch.log_softmax(torch.where(g.legal, torch.randn(R, g.NI, g.A, generator=gen), L.MASKED), 2)
            up = torch.rand(R, g.NI * g.A, generator=gen, dtype=torch.float32)
            down = -torch.rand(R, g.NI * g.A, generator=gen, dtype=torch.float32)
            visits = torch.rand(R, g.NI, generator=gen, dtype=torch.float32) + 0.5
            returns = torch.randn(R, g.NI, generator=gen, dtype=torch.float32)

            pull_target_t = torch.tensor([0.10, 0.0, 0.0], dtype=torch.float32)
            fixed_norm_t = torch.tensor([0.0, 0.35, 0.50], dtype=torch.float32)
            is_fixed_norm_t = torch.tensor([False, True, True], dtype=torch.bool)

            for spread_vals in ([0.20, 0.20, 0.20], [0.47, 0.47, 0.47]):
                spread = torch.tensor(spread_vals, dtype=torch.float32)
                loss_vec = R47.loss_of_t47(
                    g, lambda: (logits, values), old, ref, spread,
                    pull_target_t, fixed_norm_t, is_fixed_norm_t,
                    up, down, visits, returns,
                )

                # Compare index 0 bit-for-bit against unmodified L.loss_of
                loss_nat = L.loss_of(
                    g, lambda: (logits, values), old, ref, spread,
                    torch.tensor([0.10, 0.35, 0.50], dtype=torch.float32),
                    up, down, visits, returns,
                )
                assert torch.equal(loss_vec[0], loss_nat[0]), "loss_of_t47[pt10] != L.loss_of bit-for-bit!"

                # Compare indices 1 & 2 bit-for-bit against standalone rblearn formula:
                # alpha_norm * pull - gain / spread + L.VALUE * error
                logp = torch.log_softmax(torch.where(g.legal, logits, L.MASKED), 2)
                ratio = (logp - old).exp().flatten(1)
                n = visits.sum(1)
                gain = (ratio.clamp_max(1 + L.CLIP) * up + ratio.clamp_min(1 - L.CLIP) * down).sum(1) / n
                pull = (visits * (logp.exp() * (logp - ref)).sum(2)).sum(1) / n
                error = (visits * values * values - 2 * returns * values).sum(1) / n
                standalone_fn35 = 0.35 * pull[1] - gain[1] / spread[1] + L.VALUE * error[1]
                standalone_fn50 = 0.50 * pull[2] - gain[2] / spread[2] + L.VALUE * error[2]
                assert torch.equal(loss_vec[1], standalone_fn35), "loss_of_t47[fn35] != standalone bit-for-bit!"
                assert torch.equal(loss_vec[2], standalone_fn50), "loss_of_t47[fn50] != standalone bit-for-bit!"

                # Autograd sanity check: d(loss)/d(pull) == alpha_norm (independent of spread) for fn35/fn50,
                # and == 0.10 / spread for pt10
                pull_leaf = pull.detach().clone().requires_grad_(True)
                g_det = gain.detach()
                e_det = error.detach()
                l_fn = torch.where(
                    is_fixed_norm_t,
                    fixed_norm_t * pull_leaf - g_det / spread,
                    (pull_target_t * pull_leaf - g_det) / spread,
                ) + L.VALUE * e_det
                grad_pull = torch.autograd.grad(l_fn.sum(), pull_leaf)[0]
                expected_gp = torch.tensor([0.10 / spread_vals[0], 0.35, 0.50], dtype=torch.float32)
                max_g_err = (grad_pull - expected_gp).abs().max().item()
                assert max_g_err <= 1e-6, f"d(loss)/d(pull) mismatch: {grad_pull.tolist()} vs {expected_gp.tolist()}"
            print(
                "  [loss_of_t47] bit-for-bit torch.equal vs L.loss_of (pt10) & standalone rblearn formula (fn35, fn50); "
                "autograd d(loss)/d(pull) verified independent of spread for fn35/fn50 and == 0.10/spread for pt10"
            )
        finally:
            L.CLIP = orig_clip

        # --- Suite 3b: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R47.learn_t47_ema_batched(
                L.Game(str(jpath_b)), [1231991], 4,
                R47.make_arm_options(R47.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                pull_target_r=[0.10], fixed_norm_r=[0.0], is_fixed_norm_r=[False],
                decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_fn = R47.loss_of_t47

            def boom_t47(*_a, **_kw):
                raise RuntimeError("injected_t47")

            R47.loss_of_t47 = boom_t47
            caught = False
            try:
                R47.learn_t47_ema_batched(
                    L.Game(str(jpath_b)), [1231991], 4,
                    R47.make_arm_options(R47.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                    pull_target_r=[0.0], fixed_norm_r=[0.35], is_fixed_norm_r=[True],
                    decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                R47.loss_of_t47 = orig_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_t_loss = T.loss_of

            def boom_nat(*_a, **_kw):
                raise RuntimeError("injected_nat")

            T.loss_of = boom_nat
            caught2 = False
            try:
                R47.run_native_every100(str(jpath_b), [1231991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_t_loss
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suites 1, 3a, 4 on BOTH domains (105 passes, avg_from = 40) ---
        passes_par = 105
        avg_from_par = 40
        games_par = 16
        ck_par = (1, 40, 70, 105)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R47.PART_A_SHARE, [1231991, 1231992]),
            ("DomainB", jpath_b, R47.PART_B_SHARE, [1231993, 1231994]),
        ):
            seeds_flat = list(par_seeds) * 3
            pt_r = [0.10] * 2 + [0.0] * 2 + [0.0] * 2
            fn_r = [0.0] * 2 + [0.35] * 2 + [0.50] * 2
            is_fn_r = [False] * 2 + [True] * 2 + [True] * 2
            o_bat = R47.make_arm_options(R47.EMA_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            _rows_bat, _pb, _eb, sp_sums = R47.learn_t47_ema_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                pull_target_r=pt_r, fixed_norm_r=fn_r, is_fixed_norm_r=is_fn_r,
                decay=0.99, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            # Verify spread summary diagnostics for all 6 runs
            assert len(sp_sums) == 6
            for r_idx, ss in enumerate(sp_sums):
                assert ss["spread_min"] > 0.05, f"{dom_label} run {r_idx}: spread_min={ss['spread_min']}"
                if r_idx < 2:
                    assert abs(ss["realized_pull_mean"] - 0.10) <= 1e-12
                elif r_idx < 4:
                    assert abs(ss["realized_pull_mean"] - 0.35 * ss["spread_mean_all"]) <= 1e-9
                else:
                    assert abs(ss["realized_pull_mean"] - 0.50 * ss["spread_mean_all"]) <= 1e-9

            # Exact torch.equal parity of ema99_pt10 (index 0:2) vs unmodified native T.learn
            g_nat = L.Game(str(jpath))
            ep_nat, mx_nat = R47.make_dummy_exact_policies(g_nat, passes_par)
            o_nat = R47.make_arm_options(R47.EMA_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_nat, kavg_nat = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R47.LOCKED_LAMBDA
            try:
                T.learn(
                    g_nat, list(par_seeds), passes_par, o_nat,
                    ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            for ck in ck_par:
                assert torch.equal(keep_bat[ck][0:2], keep_nat[ck]), (
                    f"{dom_label} ema99_pt10 raw mismatch at t={ck} "
                    f"max_diff={(keep_bat[ck][0:2] - keep_nat[ck]).abs().max().item()}"
                )
                assert torch.isfinite(keep_bat[ck][0:2]).all()
                if ck >= avg_from_par:
                    assert torch.equal(kavg_bat[ck][0:2], kavg_nat[ck]), (
                        f"{dom_label} ema99_pt10 EMA mismatch at t={ck} "
                        f"max_diff={(kavg_bat[ck][0:2] - kavg_nat[ck]).abs().max().item()}"
                    )
                    assert torch.isfinite(kavg_bat[ck][0:2]).all()

            # Native every100_pt10 parity vs T.run-fed T.learn
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R47.make_arm_options(R47.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R47.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            _rows_dum, keep_dum, kavg_dum, _sp_dum = R47.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} every100_pt10 dummy vs real raw mismatch at t={ck}"
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} every100_pt10 dummy vs real EMA mismatch at t={ck}"

            # All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA)
            raw_arms = {
                "every100_pt10": keep_dum[105],
                "ema99_pt10": keep_bat[105][0:2],
                "ema99_fn35": keep_bat[105][2:4],
                "ema99_fn50": keep_bat[105][4:6],
            }
            ema_arms = {
                "every100_pt10": kavg_dum[105],
                "ema99_pt10": kavg_bat[105][0:2],
                "ema99_fn35": kavg_bat[105][2:4],
                "ema99_fn50": kavg_bat[105][4:6],
            }
            names = list(raw_arms.keys())
            for nm in names:
                assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
            for a, b in itertools.combinations(names, 2):
                assert (raw_arms[a] - raw_arms[b]).abs().max().item() > 0.0, f"{dom_label} raw {a} == {b}"
                assert (ema_arms[a] - ema_arms[b]).abs().max().item() > 0.0, f"{dom_label} ema {a} == {b}"

    print(
        "[PASS] torch checks: exact torch.equal parity (ema99_pt10 raw & EMA, 105 passes, A & B) | "
        "loss_of_t47 fn35/fn50 exact & autograd d(loss)/d(pull) verified | "
        "native every100_pt10 parity bit-for-bit | 6/6 arms strictly distinct at t=105 raw & EMA | "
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
    print("[ALL T47 TESTS PASSED]")


if __name__ == "__main__":
    main()
