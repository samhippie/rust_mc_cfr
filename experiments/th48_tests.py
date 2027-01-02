"""Unit tests for Topic T48 (Passive Weight-Averaging Schedule --ema in {0.95, 0.99, 0.997}
& Late --ema-from = 2T/3 vs Raw Weights Under ref_ema99 vs every100_ema99).

Verifies BEFORE committing code or running any trial or main seed (1,233,000-1,233,999):
  1. Bit-for-bit torch.equal parity of raw, ema_95, ema_99, AND ema_997 vs unmodified native
     t94_trainer.learn (ref: ema, decay = 0.99, avg = 0.95 / 0.99 / 0.997, avg_from = 40,
     105 passes, BOTH domains), PLUS bit-for-bit parity of ema_99_late (avg_from = 70) vs
     native t94_trainer.learn (avg = 0.99, avg_from = 70).
  2. Native every100_ema99 parity vs T.run-fed T.learn (105 passes, raw & EMA, BOTH domains) +
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & injected exception).
  3. All 5 ref_ema99 checkpoints finite & pairwise strictly distinct (10/10 pairs) at t = 105
     on BOTH domains; ema_99_late absent/None before t == 70.
  4. Domain B cond_expl(0..3) <= 1e-12; 19 prior CSVs dedup 152 -> 153 with unconditional
     FileNotFoundError on BOTH domains.
  5. Exhaustive 81/81 (EE1, EE2, EE3, EE4) -> R1-R6 partition check verifying exact counts
     (12, 12, 9, 6, 41, 1) plus +/-10% primary and +/-15% sensitivity threshold checks.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th48_tests.py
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
    import th48_run as R48

    # --- 1. Domain A geometry & strict dedup (19 CSVs: 152 -> 153 + FileNotFoundError) ---
    seed_a = R48.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R48.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R48.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 19, f"Expected 19 prior A CSVs, got {len(prior_a)}"
    sigs_a, seeds_a = R48.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 152 and len(sigs_a) == 152, f"Expected 152 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R48.a_load_dedup_filter([], prior_a + [Path("nonexistent_th48_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R48.a_select_and_export(
            td_p / "ta", seed_a, R48.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 152 and stats_ta["initial_dedup_seeds"] == 152
        rows_ma, stats_ma = R48.a_select_and_export(
            td_p / "ma", seed_a, R48.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 153 and stats_ma["initial_dedup_seeds"] == 153
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (19 CSVs: 152 -> 153 + FileNotFoundError) ---
    seed_b = R48.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R48.B_STAGES, seed_b, p_type=R48.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R48.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R48.B_STAGES, seed_b, p_type=R48.B_P_TYPE)
    t29_b = G31.build_t29_dict(R48.B_STAGES, seed_b, p_type=R48.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R48.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1233999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R48.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R48.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 19, f"Expected 19 prior B CSVs, got {len(prior_b)}"
    sigs_b, seeds_b = R48.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 152 and len(sigs_b) == 152, f"Expected 152 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R48.b_load_dedup_filter([], prior_b + [Path("nonexistent_th48_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R48.b_select_and_export(
            td_p / "tb", seed_b, R48.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 152 and stats_tb["initial_dedup_seeds"] == 152
        rows_mb, stats_mb = R48.b_select_and_export(
            td_p / "mb", seed_b, R48.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 153 and stats_mb["initial_dedup_seeds"] == 153
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (EE1, EE2, EE3, EE4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R48.EE1_VALUES, R48.EE2_VALUES, R48.EE3_VALUES, R48.EE4_VALUES):
        out = R48.map_combined_outcome(v1, v2, v3, v4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=12, R2=12, R3=9, R4=6, R5=41, R6=1)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    # Verify +/-10% primary bands and +/-15% sensitivity bands
    assert R48.verdict_ee1({"ci_lo": 0.80, "ci_hi": 0.89}, lo=0.90, hi=1.10) == "FAST EMA HELPS A5"
    assert R48.verdict_ee1({"ci_lo": 0.80, "ci_hi": 0.89}, lo=0.85, hi=1.15) == "UNDECIDED"
    assert R48.verdict_ee2({"ci_lo": 1.12, "ci_hi": 1.25}, lo=0.90, hi=1.10) == "FAST EMA HURTS S8"
    assert R48.verdict_ee2({"ci_lo": 1.12, "ci_hi": 1.25}, lo=0.85, hi=1.15) == "UNDECIDED"
    assert R48.verdict_ee3({"ci_lo": 0.75, "ci_hi": 0.84}, lo=0.85, hi=1.15) == "SLOW EMA HELPS A5"
    assert R48.verdict_ee4({"ci_lo": 1.16, "ci_hi": 1.30}, lo=0.85, hi=1.15) == "SLOW EMA HURTS S8"

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (152->153 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (152->153 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts} | +/-10% & +/-15% bands verified"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th48_run as R48

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Suite 2b: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R48.learn_t48_ema_multi(
                L.Game(str(jpath_b)), [1233991], 4,
                R48.make_arm_options(R48.EMA_ARM, share=0.01, games=16, avg=0.99, avg_from=2),
                trackers=R48.default_trackers(4, avg_from=2, late_from=3),
                decay=0.99, keep_at=(), keep=None, kept_trackers=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_t_loss = T.loss_of

            def boom_t48(*_a, **_kw):
                raise RuntimeError("injected_t48")

            T.loss_of = boom_t48
            caught = False
            try:
                R48.learn_t48_ema_multi(
                    L.Game(str(jpath_b)), [1233991], 4,
                    R48.make_arm_options(R48.EMA_ARM, share=0.01, games=16, avg=0.99, avg_from=2),
                    trackers=R48.default_trackers(4, avg_from=2, late_from=3),
                    decay=0.99, keep_at=(), keep=None, kept_trackers=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_t_loss
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            T.loss_of = boom_t48
            caught2 = False
            try:
                R48.run_native_every100(str(jpath_b), [1233991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_t_loss
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suites 1, 2a, 3 on BOTH domains (105 passes, avg_from = 40, late_from = 70) ---
        passes_par = 105
        avg_from_par = 40
        late_from_par = 70
        games_par = 16
        ck_par = (1, 40, 70, 105)
        trackers_par = R48.default_trackers(passes_par, avg_from=avg_from_par, late_from=late_from_par)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R48.PART_A_SHARE, [1233991, 1233992]),
            ("DomainB", jpath_b, R48.PART_B_SHARE, [1233993, 1233994]),
        ):
            o_ema = R48.make_arm_options(R48.EMA_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_multi, ktr_multi = {}, {}
            _rows_m, _pm, _trm = R48.learn_t48_ema_multi(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_ema,
                trackers=trackers_par, decay=0.99,
                keep_at=ck_par, keep=keep_multi, kept_trackers=ktr_multi,
            )

            # ema_99_late must NOT exist before t == 70
            assert 1 not in ktr_multi["ema_99_late"] and 40 not in ktr_multi["ema_99_late"]
            assert 70 in ktr_multi["ema_99_late"] and 105 in ktr_multi["ema_99_late"]
            # At t == 40, ema_95 == ema_99 == ema_997 == raw (just initialized!)
            assert torch.equal(ktr_multi["ema_95"][40], keep_multi[40])
            assert torch.equal(ktr_multi["ema_99"][40], keep_multi[40])
            assert torch.equal(ktr_multi["ema_997"][40], keep_multi[40])
            # At t == 70, ema_99_late == raw (just initialized!)
            assert torch.equal(ktr_multi["ema_99_late"][70], keep_multi[70])

            # Bit-for-bit torch.equal parity vs unmodified native t94_trainer.learn for ALL 4 trackers
            for cname, dec, af in trackers_par:
                g_nat = L.Game(str(jpath))
                ep_nat, mx_nat = R48.make_dummy_exact_policies(g_nat, passes_par)
                o_nat = R48.make_arm_options(R48.EMA_ARM, share=share_v, games=games_par, avg=dec, avg_from=af)
                keep_nat, kavg_nat = {}, {}
                ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
                L.LAMBDA = R48.LOCKED_LAMBDA
                try:
                    T.learn(
                        g_nat, list(par_seeds), passes_par, o_nat,
                        ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                    )
                finally:
                    L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

                for ck in ck_par:
                    assert torch.equal(keep_multi[ck], keep_nat[ck]), (
                        f"{dom_label} raw mismatch vs native (avg={dec}, af={af}) at t={ck}"
                    )
                    if ck >= af:
                        assert torch.equal(ktr_multi[cname][ck], kavg_nat[ck]), (
                            f"{dom_label} {cname} mismatch vs native (avg={dec}, af={af}) at t={ck} "
                            f"max_diff={(ktr_multi[cname][ck] - kavg_nat[ck]).abs().max().item()}"
                        )

            # All 5 ref_ema99 checkpoints finite & 10/10 pairwise strictly distinct at t = 105
            ckpts_105 = {
                "raw": keep_multi[105],
                "ema_95": ktr_multi["ema_95"][105],
                "ema_99": ktr_multi["ema_99"][105],
                "ema_997": ktr_multi["ema_997"][105],
                "ema_99_late": ktr_multi["ema_99_late"][105],
            }
            for nm, tval in ckpts_105.items():
                assert torch.isfinite(tval).all(), f"{dom_label} {nm} not finite at t=105"
            for a, b in itertools.combinations(ckpts_105.keys(), 2):
                diff = (ckpts_105[a] - ckpts_105[b]).abs().max().item()
                assert diff > 0.0, f"{dom_label} {a} == {b} at t=105"

            # Native every100_ema99 parity vs T.run-fed T.learn
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R48.make_arm_options(R48.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R48.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            _rows_dum, keep_dum, kavg_dum = R48.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} every100_ema99 dummy vs real raw mismatch at t={ck}"
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} every100_ema99 dummy vs real EMA mismatch at t={ck}"

    print(
        "[PASS] torch checks: exact torch.equal parity for raw, ema_95, ema_99, ema_997 (avg_from=40) "
        "& ema_99_late (avg_from=70) vs native t94_trainer.learn on BOTH domains | "
        "all 5 checkpoints finite & 10/10 strictly distinct at t=105 | "
        "native every100_ema99 parity bit-for-bit | L.LAMBDA/CLIP/WIDTH cleanup verified (normal & exception)"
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
    print("[ALL T48 TESTS PASSED]")


if __name__ == "__main__":
    main()
