"""Unit tests for Topic T46 (True Zero-Sum R-NaD Reward Transform under ref_ema99 vs every100_kl).

Verifies BEFORE committing code or running any trial or main seed (1,230,000-1,230,999):
  1. Bit-for-bit torch.equal parity of ema99_kl (eta_rnad = 0) vs unmodified native t94_trainer.learn
     (raw & EMA, 105 passes, avg_from = 40, BOTH domains), plus advantages_rnad(..., step_r=0) ==
     t29_learn.advantages(...) bit-for-bit.
  2. Exact zero-sum check (step_r[:L] + step_r[L:]).abs().max() == 0 and brute-force per-leaf GAE
     check (max_err <= 1e-6) for eta_rnad = 0.10 on BOTH domains (including clamp(-10, 10) on extreme
     log-ratios!), plus assert torch.equal(game.valid[:L], game.valid[L:]) on both domains.
  3. Native every100_kl parity vs T.run-fed T.learn (105 passes, raw & EMA, BOTH domains) +
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: (normal & injected exception).
  4. All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA); cond_expl(0..3) <= 1e-12;
     dedup 136 -> 137 (17 prior CSVs each) with unconditional FileNotFoundError; exhaustive 81/81
     (RR1, RR2, RR3, RR4) -> R1-R6 partition check verifying exact counts (12, 12, 9, 6, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th46_tests.py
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
    import th46_run as R46

    # --- 1. Domain A geometry & strict dedup (136 -> 137 + FileNotFoundError) ---
    seed_a = R46.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R46.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R46.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 17, f"Expected 17 prior A CSVs, got {len(prior_a)}"
    sigs_a, seeds_a = R46.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 136 and len(sigs_a) == 136, f"Expected 136 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R46.a_load_dedup_filter([], prior_a + [Path("nonexistent_th46_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R46.a_select_and_export(
            td_p / "ta", seed_a, R46.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 136 and stats_ta["initial_dedup_seeds"] == 136
        rows_ma, stats_ma = R46.a_select_and_export(
            td_p / "ma", seed_a, R46.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 137 and stats_ma["initial_dedup_seeds"] == 137
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (136 -> 137 + FileNotFoundError) ---
    seed_b = R46.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R46.B_STAGES, seed_b, p_type=R46.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R46.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R46.B_STAGES, seed_b, p_type=R46.B_P_TYPE)
    t29_b = G31.build_t29_dict(R46.B_STAGES, seed_b, p_type=R46.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R46.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1230999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R46.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R46.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 17, f"Expected 17 prior B CSVs, got {len(prior_b)}"
    sigs_b, seeds_b = R46.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 136 and len(sigs_b) == 136, f"Expected 136 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R46.b_load_dedup_filter([], prior_b + [Path("nonexistent_th46_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R46.b_select_and_export(
            td_p / "tb", seed_b, R46.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 136 and stats_tb["initial_dedup_seeds"] == 136
        rows_mb, stats_mb = R46.b_select_and_export(
            td_p / "mb", seed_b, R46.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 137 and stats_mb["initial_dedup_seeds"] == 137
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (RR1, RR2, RR3, RR4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R46.RR1_VALUES, R46.RR2_VALUES, R46.RR3_VALUES, R46.RR4_VALUES):
        out = R46.map_combined_outcome(v1, v2, v3, v4)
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
        f"[PASS] cfr checks: A trial={seed_a} (136->137 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (136->137 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def _brute_force_gae(game, values, step_r, lam: float):
    """Brute-force per-leaf trajectory GAE calculation (independent reference implementation)."""
    import torch

    adv_out = []
    ret_out = []
    n_rows, n_steps = game.valid.shape
    for row in range(n_rows):
        valid_ks = [k for k in range(n_steps) if bool(game.valid[row, k].item())]
        m = len(valid_ks)
        if m == 0:
            continue
        vals = [float(values[int(game.infosets[row, k].item())].item()) for k in valid_ks]
        rs = [float(step_r[row, k].item()) for k in valid_ks]
        final_r = float(game.final[row].item())
        deltas = []
        for j in range(m):
            v_next = vals[j + 1] if (j + 1 < m) else final_r
            deltas.append(rs[j] + v_next - vals[j])
        for j in range(m):
            a_j = 0.0
            for u in range(j, m):
                a_j += (lam ** (u - j)) * deltas[u]
            adv_out.append(a_j)
            ret_out.append(a_j + vals[j])
    return torch.tensor(adv_out, dtype=torch.float64), torch.tensor(ret_out, dtype=torch.float64)


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th46_run as R46

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Suite 2: Zero-sum, valid symmetry, clamp(-10, 10), and brute-force GAE check on BOTH domains ---
        orig_lam = L.LAMBDA
        L.LAMBDA = R46.LOCKED_LAMBDA
        try:
            for dom_label, jpath in (("DomainA", jpath_a), ("DomainB", jpath_b)):
                g = L.Game(str(jpath))
                g.final = g.final.float()
                L_leaves = g.L
                assert torch.equal(g.valid[:L_leaves], g.valid[L_leaves:]), f"{dom_label}: valid not symmetric!"

                gen = torch.Generator().manual_seed(1230998)
                values = torch.randn(g.NI, generator=gen, dtype=torch.float32)

                # advantages_rnad(..., zeros) == L.advantages(...) bit-for-bit
                zeros_sr = torch.zeros_like(g.valid, dtype=torch.float32)
                adv_ref, ret_ref = L.advantages(g, values)
                adv_z, ret_z = R46.advantages_rnad(g, values, step_r=zeros_sr)
                assert torch.equal(adv_z, adv_ref), f"{dom_label}: advantages_rnad(zeros) != L.advantages (adv)"
                assert torch.equal(ret_z, ret_ref), f"{dom_label}: advantages_rnad(zeros) != L.advantages (ret)"

                # Normal log-ratios (eta_rnad = 0.10)
                old_r = torch.log_softmax(torch.where(g.legal, torch.randn(g.NI, g.A, generator=gen), L.MASKED), 1)
                toward_r = torch.log_softmax(torch.where(g.legal, torch.randn(g.NI, g.A, generator=gen), L.MASKED), 1)
                step_r, mean_abs_sr, chit = R46.compute_rnad_step_rewards(g, old_r, toward_r, 0.10)
                zs_err = (step_r[:L_leaves] + step_r[L_leaves:]).abs().max().item()
                assert zs_err == 0.0, f"{dom_label}: non-zero zero-sum error {zs_err}"
                assert mean_abs_sr > 0.0 and 0.0 <= chit <= 1.0

                adv_rn, ret_rn = R46.advantages_rnad(g, values, step_r=step_r)
                adv_bf, ret_bf = _brute_force_gae(g, values, step_r, R46.LOCKED_LAMBDA)
                max_adv_err = (adv_rn.double() - adv_bf).abs().max().item()
                max_ret_err = (ret_rn.double() - ret_bf).abs().max().item()
                assert max_adv_err <= 1e-6 and max_ret_err <= 1e-6, (
                    f"{dom_label}: GAE mismatch adv={max_adv_err} ret={max_ret_err}"
                )

                # Extreme log-ratios testing clamp(-10, 10)
                old_ext = torch.where(g.legal, torch.randn(g.NI, g.A, generator=gen) * 25.0, 0.0)
                toward_ext = torch.where(g.legal, torch.randn(g.NI, g.A, generator=gen) * 25.0, 0.0)
                sr_ext, msr_ext, chit_ext = R46.compute_rnad_step_rewards(g, old_ext, toward_ext, 0.10)
                assert (sr_ext[:L_leaves] + sr_ext[L_leaves:]).abs().max().item() == 0.0
                # Max possible |step_r| = eta * (10 - (-10)) = 0.10 * 20 = 2.0
                assert sr_ext.abs().max().item() <= 0.10 * 20.0 + 1e-6, f"Clamp violated: max={sr_ext.abs().max().item()}"
                assert chit_ext > 0.0, f"{dom_label}: expected clamp hits > 0 on extreme log-ratios"
                print(
                    f"  [{dom_label}] R-NaD check: zero_sum_err={zs_err:.1e}, "
                    f"bf_adv_err={max_adv_err:.2e}, bf_ret_err={max_ret_err:.2e}, "
                    f"ext_max_sr={sr_ext.abs().max().item():.4f}, ext_clamp_hit={chit_ext:.4f}"
                )
        finally:
            L.LAMBDA = orig_lam

        # --- Suite 3b: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R46.learn_t46_ema_batched(
                L.Game(str(jpath_b)), [1230991], 4,
                R46.make_arm_options(R46.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                alpha_r=[0.10], eta_r=[0.0], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_t_loss = T.loss_of

            def boom_t46(*_a, **_kw):
                raise RuntimeError("injected_t46")

            T.loss_of = boom_t46
            caught = False
            try:
                R46.learn_t46_ema_batched(
                    L.Game(str(jpath_b)), [1230991], 4,
                    R46.make_arm_options(R46.EMA_ARMS[0], share=0.01, games=16, avg=0.99, avg_from=2),
                    alpha_r=[0.05], eta_r=[0.05], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_t_loss
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_t_loss = T.loss_of

            def boom_nat(*_a, **_kw):
                raise RuntimeError("injected_nat")

            T.loss_of = boom_nat
            caught2 = False
            try:
                R46.run_native_every100(str(jpath_b), [1230991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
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
            ("DomainA", jpath_a, R46.PART_A_SHARE, [1230991, 1230992]),
            ("DomainB", jpath_b, R46.PART_B_SHARE, [1230993, 1230994]),
        ):
            seeds_flat = list(par_seeds) * 3
            alpha_r = [0.10] * 2 + [0.05] * 2 + [0.0] * 2
            eta_r = [0.0] * 2 + [0.05] * 2 + [0.10] * 2
            o_bat = R46.make_arm_options(R46.EMA_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            rows_bat, _pb, _eb = R46.learn_t46_ema_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                alpha_r=alpha_r, eta_r=eta_r, decay=0.99, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            # Verify diagnostics for step_r across arms
            for arm_idx, arm_cfg in enumerate(R46.EMA_ARMS):
                end_r = [r for r in rows_bat if r[0] in (arm_idx * 2, arm_idx * 2 + 1) and r[2] == passes_par]
                assert len(end_r) == 2
                sr_mean = sum(r[7] for r in end_r) / 2
                if arm_cfg["eta_rnad"] == 0.0:
                    assert sr_mean == 0.0
                else:
                    assert sr_mean > 0.0, f"{dom_label} {arm_cfg['name']} expected |step_r| > 0"

            # Exact torch.equal parity of ema99_kl (index 0:2) vs unmodified native T.learn
            g_nat = L.Game(str(jpath))
            ep_nat, mx_nat = R46.make_dummy_exact_policies(g_nat, passes_par)
            o_nat = R46.make_arm_options(R46.EMA_ARMS[0], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_nat, kavg_nat = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R46.LOCKED_LAMBDA
            try:
                T.learn(
                    g_nat, list(par_seeds), passes_par, o_nat,
                    ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            for ck in ck_par:
                assert torch.equal(keep_bat[ck][0:2], keep_nat[ck]), (
                    f"{dom_label} ema99_kl raw mismatch at t={ck} "
                    f"max_diff={(keep_bat[ck][0:2] - keep_nat[ck]).abs().max().item()}"
                )
                assert torch.isfinite(keep_bat[ck][0:2]).all()
                if ck >= avg_from_par:
                    assert torch.equal(kavg_bat[ck][0:2], kavg_nat[ck]), (
                        f"{dom_label} ema99_kl EMA mismatch at t={ck} "
                        f"max_diff={(kavg_bat[ck][0:2] - kavg_nat[ck]).abs().max().item()}"
                    )
                    assert torch.isfinite(kavg_bat[ck][0:2]).all()

            # Native every100_kl parity vs T.run-fed T.learn
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R46.make_arm_options(R46.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R46.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            _rows_dum, keep_dum, kavg_dum = R46.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} every100_kl dummy vs real raw mismatch at t={ck}"
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} every100_kl dummy vs real EMA mismatch at t={ck}"

            # All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA)
            raw_arms = {
                "every100_kl": keep_dum[105],
                "ema99_kl": keep_bat[105][0:2],
                "ema99_rnad_split": keep_bat[105][2:4],
                "ema99_rnad_pure": keep_bat[105][4:6],
            }
            ema_arms = {
                "every100_kl": kavg_dum[105],
                "ema99_kl": kavg_bat[105][0:2],
                "ema99_rnad_split": kavg_bat[105][2:4],
                "ema99_rnad_pure": kavg_bat[105][4:6],
            }
            names = list(raw_arms.keys())
            for nm in names:
                assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
            for a, b in itertools.combinations(names, 2):
                assert (raw_arms[a] - raw_arms[b]).abs().max().item() > 0.0, f"{dom_label} raw {a} == {b}"
                assert (ema_arms[a] - ema_arms[b]).abs().max().item() > 0.0, f"{dom_label} ema {a} == {b}"

    print(
        "[PASS] torch checks: exact torch.equal parity (ema99_kl raw & EMA, 105 passes, A & B; "
        "advantages_rnad(zeros) == L.advantages) | zero-sum err==0 & brute-force GAE err<=1e-6 & clamp(-10,10) | "
        "native every100_kl parity bit-for-bit | 6/6 arms strictly distinct at t=105 raw & EMA | "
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
    print("[ALL T46 TESTS PASSED]")


if __name__ == "__main__":
    main()
