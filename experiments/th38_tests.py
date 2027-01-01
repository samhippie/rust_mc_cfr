"""Unit tests for Topic T38 (PPO epochs per batch rounds in {1, 2, 4} & brake = 0.05).

Verifies BEFORE committing code or running any trial or main seed (1,218,000-1,218,999):
  1. Bit-for-bit torch.equal parity of learn_t38(rounds=2, brake=0.0) vs native t94_trainer.learn
     AND learn_t38(rounds=2, brake=0.05) vs native t94_trainer.learn (brake:0.05) for BOTH raw
     and EMA kept_avg over 105 passes (avg_from = 40, avg = 0.99) on BOTH Domain A and Domain B.
  2. Exact T.loss_of batch-zero guard: verify brake = tensor([0., 0., 0.05, 0.05]) on rounds=4
     matches separate brake=None (ep4 alone) bit-for-bit (torch.equal) over 105 passes.
  3. All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA);
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & on injected exception).
  4. Exact cond_expl(0..3) <= 1e-12, deterministic dedup Domain A (72 -> 73) & Domain B
     (72 -> 73, unconditional FileNotFoundError), and exhaustive 81/81 (II1,II2,II3,II4) -> R1-R6
     partition check verifying exact counts (12, 3, 9, 12, 44, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th38_tests.py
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
    import th38_games as G38
    import th38_read as R38

    # --- 1. Part A geometry & strict dedup (72 -> 73 + FileNotFoundError) ---
    seed_a = G38.A_TRIAL_SEED_START
    while True:
        meta_a = G38.a_analyze_game(seed_a)
        if G38.a_passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= G38.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G38.a_build_th_game(seed_a)
    t29_a = G38.a_build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(G38.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 9
    sigs_a, seeds_a = G38.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 72 and len(sigs_a) == 72, f"Expected 72 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        G38.a_load_dedup_filter([], prior_a + [Path("nonexistent_th38_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = G38.a_select_and_export(
            td_p / "ta", seed_a, G38.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 72 and stats_ta["initial_dedup_seeds"] == 72
        rows_ma, stats_ma = G38.a_select_and_export(
            td_p / "ma", seed_a, G38.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 73 and stats_ma["initial_dedup_seeds"] == 73
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Part B geometry, cond_expl <= 1e-12 & strict dedup (72 -> 73 + FileNotFoundError) ---
    seed_b = G38.B_TRIAL_SEED_START
    while True:
        meta_b = G38.b_analyze_game(G38.B_STAGES, seed_b, p_type=G38.B_P_TYPE)
        if G38.b_passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= G38.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G38.b_build_th_game(G38.B_STAGES, seed_b, p_type=G38.B_P_TYPE)
    t29_b = G38.b_build_t29_dict(G38.B_STAGES, seed_b, p_type=G38.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G38.b_cond_expl_by_type(g_b, sol_b.sigma, p_type=G38.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1218999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G38.b_cond_expl_by_type(g_b, rand_sig_b, p_type=G38.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(G38.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 9
    sigs_b, seeds_b = G38.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 72 and len(sigs_b) == 72, f"Expected 72 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        G38.b_load_dedup_filter([], prior_b + [Path("nonexistent_th38_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = G38.b_select_and_export(
            td_p / "tb", seed_b, G38.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 72 and stats_tb["initial_dedup_seeds"] == 72
        rows_mb, stats_mb = G38.b_select_and_export(
            td_p / "mb", seed_b, G38.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 73 and stats_mb["initial_dedup_seeds"] == 73
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (II1, II2, II3, II4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R38.II1_VALUES, R38.II2_VALUES, R38.II3_VALUES, R38.II4_VALUES):
        out = R38.map_combined_outcome(v1, v2, v3, v4)
        row_counts[out["row"]] += 1
    expected_counts = dict(R1=12, R2=3, R3=9, R4=12, R5=44, R6=1)
    assert sum(row_counts.values()) == 81
    assert row_counts == expected_counts, f"R1-R6 count mismatch: {row_counts} vs {expected_counts}"

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    Path(payload_path).write_text(
        json.dumps(dict(seed_a=seed_a, t29_a=t29_a, seed_b=seed_b, t29_b=t29_b)),
        encoding="utf-8",
    )
    print(
        f"[PASS] cfr checks: A trial={seed_a} (72->73 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (72->73 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th38_run as R38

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
            R38.learn_t38(
                L.Game(str(jpath_b)), [1218991], 4,
                R38.make_arm_options(R38.ARMS[2], share=0.01, games=16, avg=0.99, avg_from=2),
                rounds=4, brake_r=[0.05], avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_loss_fn = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected")

            T.loss_of = boom
            caught = False
            try:
                R38.learn_t38(
                    L.Game(str(jpath_b)), [1218991], 4,
                    R38.make_arm_options(R38.ARMS[2], share=0.01, games=16, avg=0.99, avg_from=2),
                    rounds=4, brake_r=[0.05], avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_loss_fn
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suite 1: Bit-for-bit torch.equal parity vs native t94_trainer.learn ---
        # rounds=2, brake=0.0 AND brake=0.05, raw AND EMA kept_avg, 105 passes, avg_from=40, BOTH domains
        passes_par = 105
        avg_from_par = 40
        games_par = 16
        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R38.PART_A_SHARE, [1218991, 1218992]),
            ("DomainB", jpath_b, R38.PART_B_SHARE, [1218993, 1218994]),
        ):
            g_tmp = L.Game(str(jpath))
            marks = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            uniform = g_tmp.legal.double() / g_tmp.legal.sum(1, keepdim=True)
            exact_pols = {t: uniform for t in marks}
            mixed = torch.zeros(g_tmp.NI, dtype=torch.bool)

            for brk_val in (0.0, 0.05):
                arm_cfg = dict(name=f"par_{brk_val}", rounds=2, brake=brk_val)
                o = R38.make_arm_options(arm_cfg, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
                keep_ours, kavg_ours = {}, {}
                R38.learn_t38(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o,
                    rounds=2, brake_r=[brk_val] * len(par_seeds),
                    avg=0.99, avg_from=avg_from_par,
                    keep_at=(40, 70, 105), keep=keep_ours, kept_avg=kavg_ours,
                )

                keep_nat, kavg_nat = {}, {}
                ol = L.LAMBDA
                L.LAMBDA = R38.LOCKED_LAMBDA
                try:
                    T.learn(
                        L.Game(str(jpath)), list(par_seeds), passes_par, o,
                        exact_pols, mixed, keep=keep_nat, kept_avg=kavg_nat, keep_at=(40, 70, 105),
                    )
                finally:
                    L.LAMBDA = ol

                for ck in (40, 70, 105):
                    assert torch.equal(keep_ours[ck], keep_nat[ck]), f"{dom_label} brk={brk_val} raw mismatch at t={ck}"
                    assert torch.equal(kavg_ours[ck], kavg_nat[ck]), f"{dom_label} brk={brk_val} EMA mismatch at t={ck}"
                    assert torch.isfinite(keep_ours[ck]).all() and torch.isfinite(kavg_ours[ck]).all()

        # --- Suite 2: Batched brake=[0, 0, 0.05, 0.05] matches separate brake=None on ep4 bit-for-bit ---
        # AND Suite 3a: All 4 arms finite & 6/6 strictly pairwise distinct at t=105 (raw & EMA)
        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R38.PART_A_SHARE, [1218991, 1218992]),
            ("DomainB", jpath_b, R38.PART_B_SHARE, [1218993, 1218994]),
        ):
            o_ep4 = R38.make_arm_options(R38.ARMS[2], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_sep, kavg_sep = {}, {}
            R38.learn_t38(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_ep4,
                rounds=4, brake_r=[0.0, 0.0],
                avg=0.99, avg_from=avg_from_par,
                keep_at=(105,), keep=keep_sep, kept_avg=kavg_sep,
            )

            keep_bat, kavg_bat = {}, {}
            R38.learn_t38(
                L.Game(str(jpath)), list(par_seeds) * 2, passes_par, o_ep4,
                rounds=4, brake_r=[0.0, 0.0, 0.05, 0.05],
                avg=0.99, avg_from=avg_from_par,
                keep_at=(105,), keep=keep_bat, kept_avg=kavg_bat,
            )
            assert torch.equal(keep_bat[105][:2], keep_sep[105]), f"{dom_label} ep4 batch-zero raw mismatch"
            assert torch.equal(kavg_bat[105][:2], kavg_sep[105]), f"{dom_label} ep4 batch-zero EMA mismatch"

            o_ep1 = R38.make_arm_options(R38.ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            o_ep2 = R38.make_arm_options(R38.ARMS[1], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_1, kavg_1 = {}, {}
            keep_2, kavg_2 = {}, {}
            R38.learn_t38(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_ep1,
                rounds=1, brake_r=[0.0, 0.0], avg=0.99, avg_from=avg_from_par,
                keep_at=(105,), keep=keep_1, kept_avg=kavg_1,
            )
            R38.learn_t38(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_ep2,
                rounds=2, brake_r=[0.0, 0.0], avg=0.99, avg_from=avg_from_par,
                keep_at=(105,), keep=keep_2, kept_avg=kavg_2,
            )

            raw_arms = {
                "ep1": keep_1[105],
                "ep2": keep_2[105],
                "ep4": keep_bat[105][:2],
                "ep4_brk": keep_bat[105][2:],
            }
            ema_arms = {
                "ep1": kavg_1[105],
                "ep2": kavg_2[105],
                "ep4": kavg_bat[105][:2],
                "ep4_brk": kavg_bat[105][2:],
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
        "[PASS] torch checks: bit-for-bit torch.equal parity (rounds=2, brake=0.0 & 0.05, raw & EMA, 105 passes, A & B) | "
        "batched brake=[0,0,0.05,0.05] == separate brake=None bit-for-bit on ep4 | "
        "6/6 arms strictly distinct raw & EMA | L.LAMBDA/CLIP/WIDTH cleanup verified"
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
    print("[ALL T38 TESTS PASSED]")


if __name__ == "__main__":
    main()
