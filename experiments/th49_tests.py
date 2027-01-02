"""Unit tests for Topic T49 (Advantage Centering adv - adv.mean() & Value-Loss Weight
--vf = 2.0 vs 0.5 Under Continuous EMA Magnet ref_ema99).

Verifies BEFORE committing code or running any trial or main seed (1,234,000-1,234,999):
  1. Bit-for-bit torch.equal parity of ema99_base vs native t94_trainer.learn (L.VALUE = 0.5)
     AND ema99_vf20 vs native t94_trainer.learn (L.VALUE = 2.0, restored in finally:) on BOTH
     domains (105 passes, avg_from = 40, raw & EMA).
  2. Exact verification of ema99_ctr: abs((nd * adv_c).sum() / nd.sum()) <= 1e-6 (M2), ret
     bit-for-bit identical to uncentered L.advantages, and ema99_ctr strictly distinct from
     ema99_base at t = 105.
  3. True non-negative weighted critic MSE v_mse >= 0.0 strictly finite across all EMA arms (B3).
  4. Native every100_base parity vs T.run-fed T.learn (105 passes, raw & EMA, BOTH domains) +
     L.LAMBDA / L.CLIP / L.WIDTH / L.VALUE restored in finally: (normal & injected exception).
  5. All 4 arms finite & 6/6 strictly distinct at t = 105 (raw & EMA) on BOTH domains.
  6. Domain B cond_expl(0..3) <= 1e-12; 20 prior CSVs dedup 160 -> 161 with unconditional
     FileNotFoundError on BOTH domains.
  7. Exhaustive 81/81 (VV1, VV2, VV3, VV4) -> R1-R6 partition check verifying exact counts
     (12, 12, 9, 6, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th49_tests.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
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
    import th49_run as R49

    # --- 1. Domain A geometry & strict dedup (20 CSVs: 160 -> 161 + FileNotFoundError) ---
    seed_a = R49.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R49.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R49.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 20, f"Expected 20 prior A CSVs, got {len(prior_a)}"
    sigs_a, seeds_a = R49.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 160 and len(sigs_a) == 160, f"Expected 160 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R49.a_load_dedup_filter([], prior_a + [Path("nonexistent_th49_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R49.a_select_and_export(
            td_p / "ta", seed_a, R49.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 160 and stats_ta["initial_dedup_seeds"] == 160
        rows_ma, stats_ma = R49.a_select_and_export(
            td_p / "ma", seed_a, R49.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 161 and stats_ma["initial_dedup_seeds"] == 161
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (20 CSVs: 160 -> 161 + FileNotFoundError) ---
    seed_b = R49.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R49.B_STAGES, seed_b, p_type=R49.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R49.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R49.B_STAGES, seed_b, p_type=R49.B_P_TYPE)
    t29_b = G31.build_t29_dict(R49.B_STAGES, seed_b, p_type=R49.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R49.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1234999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R49.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R49.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 20, f"Expected 20 prior B CSVs, got {len(prior_b)}"
    sigs_b, seeds_b = R49.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 160 and len(sigs_b) == 160, f"Expected 160 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R49.b_load_dedup_filter([], prior_b + [Path("nonexistent_th49_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R49.b_select_and_export(
            td_p / "tb", seed_b, R49.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 160 and stats_tb["initial_dedup_seeds"] == 160
        rows_mb, stats_mb = R49.b_select_and_export(
            td_p / "mb", seed_b, R49.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 161 and stats_mb["initial_dedup_seeds"] == 161
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (VV1, VV2, VV3, VV4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R49.VV1_VALUES, R49.VV2_VALUES, R49.VV3_VALUES, R49.VV4_VALUES):
        out = R49.map_combined_outcome(v1, v2, v3, v4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=12, R2=12, R3=9, R4=6, R5=41, R6=1)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    assert R49.verdict_vv1({"ci_lo": 0.70, "ci_hi": 0.84}) == "CENTERING HELPS A5"
    assert R49.verdict_vv1({"ci_lo": 0.70, "ci_hi": 0.86}) == "UNDECIDED"
    assert R49.verdict_vv2({"ci_lo": 1.16, "ci_hi": 1.30}) == "CENTERING HURTS S8"
    assert R49.verdict_vv3({"ci_lo": 0.75, "ci_hi": 0.84}) == "HIGH VF HELPS A5"
    assert R49.verdict_vv4({"ci_lo": 1.16, "ci_hi": 1.30}) == "HIGH VF HURTS S8"

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (160->161 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (160->161 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th49_run as R49

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Suite 3b: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE ---
        orig_lam, orig_clip, orig_width, orig_val = L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE
        L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE = 0.77, 0.33, 48, 0.91
        try:
            R49.learn_t49_ema_batched(
                L.Game(str(jpath_b)), [1234991], ["ema99_base"], [False], [0.5], 4,
                R49.make_arm_options(R49.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                decay=0.99, avg=0.99, avg_from=2, keep_at=(),
            )
            assert (L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE) == (0.77, 0.33, 48, 0.91)

            orig_loss_t49 = R49.loss_of_t49

            def boom_t49(*_a, **_kw):
                raise RuntimeError("injected_t49")

            R49.loss_of_t49 = boom_t49
            caught = False
            try:
                R49.learn_t49_ema_batched(
                    L.Game(str(jpath_b)), [1234991], ["ema99_vf20"], [False], [2.0], 4,
                    R49.make_arm_options(R49.EMA_ARMS[2], share=0.01, games=16, avg=0.99, avg_from=2),
                    decay=0.99, avg=0.99, avg_from=2, keep_at=(),
                )
            except RuntimeError:
                caught = True
            finally:
                R49.loss_of_t49 = orig_loss_t49
            assert caught and (L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE) == (0.77, 0.33, 48, 0.91)

            orig_t_loss = T.loss_of
            T.loss_of = boom_t49
            caught2 = False
            try:
                R49.run_native_every100(str(jpath_b), [1234991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_t_loss
            assert caught2 and (L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE) == (0.77, 0.33, 48, 0.91)
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE = orig_lam, orig_clip, orig_width, orig_val

        # --- Direct check that ret is bit-for-bit identical under centering ---
        g_chk = L.Game(str(jpath_b))
        torch.manual_seed(1234995)
        v_chk = torch.randn(g_chk.NI)
        adv_u, ret_u = L.advantages(g_chk, v_chk)
        nd_chk = torch.randint(1, 5, (g_chk.L,)).float()[g_chk.d_leaf]
        mean_chk = (nd_chk * adv_u).sum() / nd_chk.sum()
        adv_c = adv_u - mean_chk
        assert abs(((nd_chk * adv_c).sum() / nd_chk.sum()).item()) <= 1e-6
        w_chk = nd_chk[:g_chk.L].new_zeros(g_chk.L, 4)
        w_chk[:, 0] = torch.randint(0, 3, (g_chk.L,)).float()
        w_chk[:, 1] = torch.randint(0, 3, (g_chk.L,)).float()
        w_chk[:, 2] = torch.randint(0, 3, (g_chk.L,)).float()
        w_chk[:, 3] = torch.randint(0, 3, (g_chk.L,)).float()
        _up_u, _dn_u, vis_u, ret_sum_u = L.sums(g_chk, adv_u, ret_u, w_chk)
        _up_c, _dn_c, vis_c, ret_sum_c = L.sums(g_chk, adv_c, ret_u, w_chk)
        assert torch.equal(vis_u, vis_c)
        assert torch.equal(ret_sum_u, ret_sum_c)

        # --- Suites 1, 2, 3, 4 on BOTH domains (105 passes, avg_from = 40) ---
        passes_par = 105
        avg_from_par = 40
        games_par = 16
        ck_par = (1, 40, 105)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R49.PART_A_SHARE, [1234991, 1234992]),
            ("DomainB", jpath_b, R49.PART_B_SHARE, [1234993, 1234994]),
        ):
            batch_seeds = list(par_seeds) * 3
            batch_names = (
                ["ema99_base"] * len(par_seeds)
                + ["ema99_ctr"] * len(par_seeds)
                + ["ema99_vf20"] * len(par_seeds)
            )
            batch_ctr = [False] * len(par_seeds) + [True] * len(par_seeds) + [False] * len(par_seeds)
            batch_vf = [0.5] * len(par_seeds) + [0.5] * len(par_seeds) + [2.0] * len(par_seeds)

            o_ema = R49.make_arm_options(R49.EMA_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_b, kavg_b, diag_b = {}, {}, []
            _rows_b, _pb, _ab = R49.learn_t49_ema_batched(
                L.Game(str(jpath)), batch_seeds, batch_names, batch_ctr, batch_vf,
                passes_par, o_ema, decay=0.99, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_b, kept_avg=kavg_b, diag_out=diag_b,
            )

            # Check M2 (centered weighted mean <= 1e-6) and B3 (v_mse >= 0.0 finite) across EVERY pass
            assert len(diag_b) == passes_par * len(batch_seeds)
            max_ctr_mean = 0.0
            for d in diag_b:
                assert math.isfinite(d["v_mse"]) and d["v_mse"] >= 0.0, f"{dom_label} bad v_mse: {d}"
                assert math.isfinite(d["adv_mean_norm"]) and d["adv_mean_norm"] >= 0.0
                if d["centered"]:
                    max_ctr_mean = max(max_ctr_mean, abs(d["used_adv_mean"]))
            assert max_ctr_mean <= 1e-6, f"{dom_label} ema99_ctr weighted mean too large: {max_ctr_mean}"

            # 1a. Bit-for-bit torch.equal parity: ema99_base vs native t94_trainer.learn (L.VALUE = 0.5)
            _r_nb, keep_nb, kavg_nb = R49.run_native_arm(
                str(jpath), R49.EMA_ARMS[0], list(par_seeds), passes_par, share=share_v,
                vf=0.5, avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_b[ck][0:2], keep_nb[ck]), (
                    f"{dom_label} ema99_base raw mismatch vs native(vf=0.5) at t={ck} "
                    f"max_diff={(keep_b[ck][0:2] - keep_nb[ck]).abs().max().item()}"
                )
                if ck >= avg_from_par:
                    assert torch.equal(kavg_b[ck][0:2], kavg_nb[ck]), (
                        f"{dom_label} ema99_base EMA mismatch vs native(vf=0.5) at t={ck} "
                        f"max_diff={(kavg_b[ck][0:2] - kavg_nb[ck]).abs().max().item()}"
                    )

            # 1b. Bit-for-bit torch.equal parity: ema99_vf20 vs native t94_trainer.learn (L.VALUE = 2.0)
            _r_nv, keep_nv, kavg_nv = R49.run_native_arm(
                str(jpath), R49.EMA_ARMS[2], list(par_seeds), passes_par, share=share_v,
                vf=2.0, avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_b[ck][4:6], keep_nv[ck]), (
                    f"{dom_label} ema99_vf20 raw mismatch vs native(vf=2.0) at t={ck} "
                    f"max_diff={(keep_b[ck][4:6] - keep_nv[ck]).abs().max().item()}"
                )
                if ck >= avg_from_par:
                    assert torch.equal(kavg_b[ck][4:6], kavg_nv[ck]), (
                        f"{dom_label} ema99_vf20 EMA mismatch vs native(vf=2.0) at t={ck} "
                        f"max_diff={(kavg_b[ck][4:6] - kavg_nv[ck]).abs().max().item()}"
                    )

            # 3a. Native every100_base parity vs T.run-fed T.learn
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R49.make_arm_options(R49.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol, oc, ow, ov = L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE
            try:
                L.LAMBDA = R49.LOCKED_LAMBDA
                L.VALUE = 0.5
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH, L.VALUE = ol, oc, ow, ov

            _r_dum, keep_dum, kavg_dum = R49.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck])
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck])

            # 4. All 4 arms finite & 6/6 strictly distinct at t = 105 (raw & EMA)
            raw_105 = {
                "every100_base": keep_dum[105],
                "ema99_base": keep_b[105][0:2],
                "ema99_ctr": keep_b[105][2:4],
                "ema99_vf20": keep_b[105][4:6],
            }
            ema_105 = {
                "every100_base": kavg_dum[105],
                "ema99_base": kavg_b[105][0:2],
                "ema99_ctr": kavg_b[105][2:4],
                "ema99_vf20": kavg_b[105][4:6],
            }
            for tag, dmap in (("raw", raw_105), ("EMA", ema_105)):
                for nm, tv in dmap.items():
                    assert torch.isfinite(tv).all(), f"{dom_label} {tag} {nm} not finite at t=105"
                for a, b in itertools.combinations(dmap.keys(), 2):
                    diff = (dmap[a] - dmap[b]).abs().max().item()
                    assert diff > 0.0, f"{dom_label} {tag} {a} == {b} at t=105"

    print(
        "[PASS] torch checks: exact torch.equal parity for ema99_base (vf=0.5) & ema99_vf20 (vf=2.0) "
        "vs native t94_trainer.learn on BOTH domains | ema99_ctr weighted mean <= 1e-6 & ret untouched | "
        "v_mse >= 0.0 finite across all passes | all 4 arms finite & 6/6 strictly distinct (raw & EMA) | "
        "L.LAMBDA/CLIP/WIDTH/VALUE restored in finally: (normal & exception)"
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
    print("[ALL T49 TESTS PASSED]")


if __name__ == "__main__":
    main()
