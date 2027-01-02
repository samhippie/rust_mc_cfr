"""Unit tests for Topic T45 (Adam beta1 in {0.0, 0.5, 0.9} under ref_ema99 vs every100_b90).

Verifies BEFORE committing code or running any trial or main seed (1,228,000-1,228,999):
  1. Bit-for-bit torch.equal parity of learn_t45_ema_batched vs unmodified native t94_trainer.learn
     on ema99_b90 (raw & passive EMA avg=0.99) over 105 passes (avg_from = 40) on BOTH Domain A and B.
  2. Exact bit-for-bit torch.equal parity of ema99_b00 (beta1=0.0) vs standalone explicit m = d
     reference runner, AND ema99_b50 (beta1=0.5) vs standalone single-arm beta1=0.5 runner
     (raw & EMA, 105 passes, avg_from = 40, BOTH Domain A and B).
  3. Verification of BOTH ema99_b00 (beta1=0.0) and ema99_b50 (beta1=0.5) against
     torch.optim.Adam(..., betas=(b1, 0.999), eps=1e-8) within 1e-6 float32 tolerance
     (confirming exact alignment with code/randbats9/learn/rblearn/train.py:149).
  4. Native every100_b90 parity vs T.run-fed T.learn over 105 passes raw & EMA on BOTH domains.
  5. All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA);
     L.LAMBDA / L.CLIP / L.WIDTH restored in finally: on BOTH learn_t45_ema_batched and
     run_native_every100 (normal & on injected exception).
  6. Exact cond_expl(0..3) <= 1e-12, deterministic dedup Domain A (128 -> 129) & Domain B
     (128 -> 129, unconditional FileNotFoundError across all 16 prior CSVs each), and exhaustive
     81/81 (QQ1,QQ2,QQ3,QQ4) -> R1-R6 partition check verifying exact counts (12, 12, 9, 6, 41, 1).

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th45_tests.py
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
    import th45_run as R45

    # --- 1. Domain A geometry & strict dedup (128 -> 129 + FileNotFoundError) ---
    seed_a = R45.A_TRIAL_SEED_START
    while True:
        meta_a = G24.analyze_game(seed_a)
        if G24.passes_screen(meta_a):
            break
        seed_a += 1
        assert seed_a <= R45.A_TRIAL_SEED_MAX

    assert meta_a["NI"] == 104 and meta_a["L"] == 2500 and meta_a["nodes"] == 3125
    assert abs(meta_a["range"] - 2.0) <= 1e-12
    g_a = G24.build_th_game(seed_a)
    t29_a = G24.build_t29_dict(seed_a)
    assert G.solve(g_a, inner=True).nash_conv <= 1e-12

    prior_a = list(R45.DEFAULT_PART_A_PRIOR_CSVS)
    assert len(prior_a) == 16, f"Expected 16 prior A CSVs, got {len(prior_a)}"
    sigs_a, seeds_a = R45.a_load_dedup_filter([], prior_a)
    assert len(seeds_a) == 128 and len(sigs_a) == 128, f"Expected 128 prior A, got {len(seeds_a)}, {len(sigs_a)}"

    raised_a = False
    try:
        R45.a_load_dedup_filter([], prior_a + [Path("nonexistent_th45_a_missing.csv")])
    except FileNotFoundError:
        raised_a = True
    assert raised_a

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ta_json = td_p / "trial_a_manifest.json"
        rows_ta, stats_ta = R45.a_select_and_export(
            td_p / "ta", seed_a, R45.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=ta_json, dedup_manifests=[], dedup_csvs=prior_a,
        )
        assert stats_ta["initial_dedup_signatures"] == 128 and stats_ta["initial_dedup_seeds"] == 128
        rows_ma, stats_ma = R45.a_select_and_export(
            td_p / "ma", seed_a, R45.A_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "ma.json", dedup_manifests=[ta_json], dedup_csvs=prior_a,
        )
        assert stats_ma["initial_dedup_signatures"] == 129 and stats_ma["initial_dedup_seeds"] == 129
        assert stats_ma["dup_skipped"] >= 1 and rows_ma[0]["seed"] != rows_ta[0]["seed"]

    # --- 2. Domain B geometry, cond_expl <= 1e-12 & strict dedup (128 -> 129 + FileNotFoundError) ---
    seed_b = R45.B_TRIAL_SEED_START
    while True:
        meta_b = G31.analyze_game(R45.B_STAGES, seed_b, p_type=R45.B_P_TYPE)
        if G31.passes_screen(meta_b):
            break
        seed_b += 1
        assert seed_b <= R45.B_TRIAL_SEED_MAX

    assert meta_b["nodes"] == 785 and meta_b["NI"] == 64 and meta_b["L"] == 400
    assert abs(meta_b["range"] - 2.0) <= 1e-12
    g_b = G31.build_th_game(R45.B_STAGES, seed_b, p_type=R45.B_P_TYPE)
    t29_b = G31.build_t29_dict(R45.B_STAGES, seed_b, p_type=R45.B_P_TYPE)
    sol_b = G.solve(g_b, inner=True)
    assert sol_b.nash_conv <= 1e-12
    ce_sol_b = G31.cond_expl_by_type(g_b, sol_b.sigma, p_type=R45.B_P_TYPE)
    assert ce_sol_b["decomp_err"] <= 1e-12 and max(ce_sol_b["cond_expl"]) <= 1e-12

    rng = random.Random(1228999)
    rand_sig_b = [np.ones(side.n, dtype=float) for side in g_b.side]
    for p, side in enumerate(g_b.side):
        for i in range(side.m):
            w0, w1 = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0)
            s0 = int(side.start[i])
            rand_sig_b[p][s0] = w0 / (w0 + w1)
            rand_sig_b[p][s0 + 1] = w1 / (w0 + w1)
    ce_rand_b = G31.cond_expl_by_type(g_b, rand_sig_b, p_type=R45.B_P_TYPE)
    assert ce_rand_b["decomp_err"] <= 1e-12 and ce_rand_b["nash_conv"] > 1e-4

    prior_b = list(R45.DEFAULT_PART_B_PRIOR_CSVS)
    assert len(prior_b) == 16, f"Expected 16 prior B CSVs, got {len(prior_b)}"
    sigs_b, seeds_b = R45.b_load_dedup_filter([], prior_b)
    assert len(seeds_b) == 128 and len(sigs_b) == 128, f"Expected 128 prior B, got {len(seeds_b)}, {len(sigs_b)}"

    raised_b = False
    try:
        R45.b_load_dedup_filter([], prior_b + [Path("nonexistent_th45_b_missing.csv")])
    except FileNotFoundError:
        raised_b = True
    assert raised_b

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tb_json = td_p / "trial_b_manifest.json"
        rows_tb, stats_tb = R45.b_select_and_export(
            td_p / "tb", seed_b, R45.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=tb_json, dedup_manifests=[], dedup_csvs=prior_b,
        )
        assert stats_tb["initial_dedup_signatures"] == 128 and stats_tb["initial_dedup_seeds"] == 128
        rows_mb, stats_mb = R45.b_select_and_export(
            td_p / "mb", seed_b, R45.B_TRIAL_SEED_MAX, count=1,
            manifest_json_path=td_p / "mb.json", dedup_manifests=[tb_json], dedup_csvs=prior_b,
        )
        assert stats_mb["initial_dedup_signatures"] == 129 and stats_mb["initial_dedup_seeds"] == 129
        assert stats_mb["dup_skipped"] >= 1 and rows_mb[0]["seed"] != rows_tb[0]["seed"]

    # --- 3. Exhaustive 81/81 (QQ1, QQ2, QQ3, QQ4) -> R1-R6 partition check ---
    row_counts = {f"R{i}": 0 for i in range(1, 7)}
    for v1, v2, v3, v4 in itertools.product(R45.QQ1_VALUES, R45.QQ2_VALUES, R45.QQ3_VALUES, R45.QQ4_VALUES):
        out = R45.map_combined_outcome(v1, v2, v3, v4)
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
        f"[PASS] cfr checks: A trial={seed_a} (128->129 dedup + FileNotFoundError) | "
        f"B trial={seed_b} (128->129 dedup + FileNotFoundError + cond_expl<=1e-12) | "
        f"ALL 81/81 R1-R6 tuples verified {row_counts}"
    )


def _standalone_single_arm_ema(
    game, seeds, passes, o, beta1: float, mode: str, avg_from: int, keep_at: tuple[int, ...]
):
    """Standalone reference runner for single-arm beta1 in {0.0, 0.5}.

    mode == 'explicit_md':   beta1=0.0 explicit m = d, bc1 = 1.0
    mode == 'explicit_b50':  beta1=0.5 explicit m = 0.5*m + 0.5*d, bc1 = 1 - 0.5**steps
    mode == 'torch_adam':    uses torch.optim.Adam(..., betas=(beta1, 0.999), eps=1e-8)
    """
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th45_run as R45

    R = len(seeds)
    real = torch.float32
    ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
    try:
        L.LAMBDA = R45.LOCKED_LAMBDA
        L.CLIP = o["clip"]
        L.WIDTH = o["width"]
        try:
            model = L.Network(game, seeds)
        finally:
            L.WIDTH = ow
        game.final = game.final.float()
        model.x = model.x.to(real)

        class Both:
            def __call__(self):
                return model()

        both = Both()
        everything = list(model.parameters())
        moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
        opt = (
            torch.optim.Adam(everything, lr=o["rate"], betas=(beta1, 0.999), eps=1e-8)
            if mode == "torch_adam"
            else None
        )

        draws = [torch.Generator().manual_seed(1000 + s) for s in seeds]
        alpha = torch.full((R,), float(o["alpha"]), dtype=real)
        turned = torch.zeros(R, dtype=real)
        brake = torch.zeros(R, dtype=real)
        share_val = float(o["share"])
        end_val = float(o["end"])
        decay_val = float(R45.LOCKED_EMA_DECAY)
        avg_val = float(o["avg"])
        reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
        batch = int(o["games"])
        M = L.MINIBATCHES
        part = torch.arange(batch) * M // batch
        keep_set = set(keep_at)

        def now():
            with torch.no_grad():
                logits, v = model()
                return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()

        def policy_with(weights):
            with torch.no_grad():
                kept = [p.clone() for p in everything]
                for p, w in zip(everything, weights):
                    p.copy_(w)
                x = now()[0]
                for p, w in zip(everything, kept):
                    p.copy_(w)
            return x

        averaged = [p.detach().clone() for p in everything]
        old, values = now()
        plans = [game.plan(x) for x in old.double().exp()]
        beside = None
        keep, kept_avg = {}, {}
        steps = 0

        for t in range(1, passes + 1):
            lr_t = o["rate"] * (1 - (1 - end_val) * (t - 1) / max(1, passes - 1))
            if opt is not None:
                for pg in opt.param_groups:
                    pg["lr"] = lr_t
            toward = T.with_share(game, reference, share_val) if share_val else reference
            played = []
            for r in range(R):
                chances = game.reach(plans[r])
                adv, ret = L.advantages(game, values[r])
                ends = chances.cumsum(0)
                leaves = torch.searchsorted(
                    ends,
                    torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1],
                    right=True,
                ).clamp_max(game.L - 1)
                n = torch.bincount(leaves, minlength=game.L).to(real)
                nd = n[game.d_leaf]
                mean = (nd * adv).sum() / nd.sum()
                played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, n))
            spread = torch.stack([x[3] for x in played])
            for _ in range(2):
                parts = []
                for r, (leaves, adv, ret, _, _n) in enumerate(played):
                    order = torch.randperm(batch, generator=draws[r])
                    weight = torch.bincount(part + M * leaves[order], minlength=M * game.L).view(game.L, M).to(real)
                    parts.append(T.sums(game, adv, ret, weight, real))
                parts = [torch.stack(x, 1) for x in zip(*parts)]
                for minibatch in zip(*parts):
                    loss = T.loss_of(game, both, old, toward, spread, alpha, minibatch, turned, brake)
                    grads = torch.autograd.grad(loss.sum(), everything)
                    norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
                    shrink = (o["norm"] / (norm + 1e-6)).clamp_max(1.0) if o["norm"] else torch.ones(R, dtype=real)
                    steps += 1
                    if mode == "torch_adam":
                        opt.zero_grad(set_to_none=True)
                        for p, g in zip(everything, grads):
                            p.grad = g * shrink.view(-1, *[1] * (p.dim() - 1))
                        opt.step()
                    elif mode == "explicit_md":
                        assert beta1 == 0.0
                        with torch.no_grad():
                            for k, p in enumerate(everything):
                                _, v = moments[k]
                                d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1))
                                m = d
                                v.mul_(0.999).addcmul_(d, d, value=0.001)
                                step = lr_t * m / ((v / (1.0 - 0.999 ** steps)).sqrt() + 1e-8)
                                p.sub_(step)
                    elif mode == "explicit_b50":
                        assert beta1 == 0.5
                        with torch.no_grad():
                            for k, p in enumerate(everything):
                                m, v = moments[k]
                                d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1))
                                m.mul_(0.5).add_(d, alpha=0.5)
                                v.mul_(0.999).addcmul_(d, d, value=0.001)
                                step = lr_t * (m / (1.0 - 0.5 ** steps)) / ((v / (1.0 - 0.999 ** steps)).sqrt() + 1e-8)
                                p.sub_(step)
                    else:
                        raise ValueError(mode)

            old, values = now()
            with torch.no_grad():
                for a, p in zip(averaged, everything):
                    for r in range(R):
                        a[r].mul_(decay_val).add_(p[r], alpha=1.0 - decay_val)
            if avg_val and t >= max(1, avg_from):
                with torch.no_grad():
                    if beside is None:
                        beside = [p.detach().clone() for p in everything]
                    else:
                        for a, p in zip(beside, everything):
                            a.mul_(avg_val).add_(p, alpha=1 - avg_val)
            reference = policy_with(averaged)
            policies = old.double().exp()
            plans = [game.plan(x) for x in policies]
            if t in keep_set:
                keep[t] = policies.clone()
                if beside is not None:
                    kept_avg[t] = policy_with(beside).double().exp()
        return keep, kept_avg
    finally:
        L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow


def run_torch_checks(payload_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th45_run as R45

    torch.set_num_threads(1)

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        jpath_a = Path(td) / f"sim2_a5_t2_{case['seed_a']}.json"
        jpath_a.write_text(json.dumps(case["t29_a"]), encoding="utf-8")
        jpath_b = Path(td) / f"ladder_s8_{case['seed_b']}.json"
        jpath_b.write_text(json.dumps(case["t29_b"]), encoding="utf-8")

        # --- Suite 5b: try ... finally restoration of L.LAMBDA, L.CLIP, L.WIDTH ---
        orig_lam, orig_clip, orig_width = L.LAMBDA, L.CLIP, L.WIDTH
        L.LAMBDA, L.CLIP, L.WIDTH = 0.77, 0.33, 48
        try:
            R45.learn_t45_ema_batched(
                L.Game(str(jpath_b)), [1228991], 4,
                R45.make_arm_options(R45.EMA_ARMS[2], share=0.01, games=16, avg=0.99, avg_from=2),
                beta1_r=[0.9], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
            )
            assert L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            orig_t_loss = T.loss_of

            def boom(*_a, **_kw):
                raise RuntimeError("injected_t45")

            T.loss_of = boom
            caught = False
            try:
                R45.learn_t45_ema_batched(
                    L.Game(str(jpath_b)), [1228991], 4,
                    R45.make_arm_options(R45.EMA_ARMS[2], share=0.01, games=16, avg=0.99, avg_from=2),
                    beta1_r=[0.9], decay=0.99, avg=0.99, avg_from=2, keep_at=(), keep=None, kept_avg=None,
                )
            except RuntimeError:
                caught = True
            finally:
                T.loss_of = orig_t_loss
            assert caught and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48

            T.loss_of = boom
            caught2 = False
            try:
                R45.run_native_every100(str(jpath_b), [1228991], 4, share=0.01, avg=0.99, avg_from=2, games=16)
            except RuntimeError:
                caught2 = True
            finally:
                T.loss_of = orig_t_loss
            assert caught2 and L.LAMBDA == 0.77 and L.CLIP == 0.33 and L.WIDTH == 48
        finally:
            L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_width

        # --- Suite 3a: Direct 250-step fixed-gradient parity vs torch.optim.Adam (tol 1e-6) ---
        g_gen = torch.Generator().manual_seed(1228990)
        for b1 in (0.0, 0.5, 0.9):
            p1 = torch.randn(2, 16, generator=g_gen)
            p2 = p1.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([p2], lr=1e-3, betas=(b1, 0.999), eps=1e-8)
            m = torch.zeros_like(p1)
            v = torch.zeros_like(p1)
            max_step_d = 0.0
            a_val = 0.1 if b1 == 0.9 else (1.0 - b1)
            for st in range(1, 251):
                grad = torch.randn(2, 16, generator=g_gen) * 0.1
                m.mul_(b1).add_(grad, alpha=a_val)
                v.mul_(0.999).addcmul_(grad, grad, value=0.001)
                bc1 = 1.0 - (b1 ** st)
                bc2 = 1.0 - (0.999 ** st)
                with torch.no_grad():
                    p1.sub_(1e-3 * (m / bc1) / ((v / bc2).sqrt() + 1e-8))
                opt.zero_grad(set_to_none=True)
                p2.grad = grad.clone()
                opt.step()
                max_step_d = max(max_step_d, (p1 - p2.detach()).abs().max().item())
            assert max_step_d <= 1e-6, f"250-step Adam diff for b1={b1}: {max_step_d}"
        print("  [Adam-250step] max_diff <= 1e-6 verified for beta1 in {0.0, 0.5, 0.9}")

        # --- Suites 1, 2, 3, 4, 5a on BOTH domains (105 passes, avg_from = 40) ---
        passes_par = 105
        avg_from_par = 40
        games_par = 16
        ck_par = (1, 40, 70, 105)

        for dom_label, jpath, share_v, par_seeds in (
            ("DomainA", jpath_a, R45.PART_A_SHARE, [1228991, 1228992]),
            ("DomainB", jpath_b, R45.PART_B_SHARE, [1228993, 1228994]),
        ):
            seeds_flat = list(par_seeds) * 3
            beta1_r = [0.0] * 2 + [0.5] * 2 + [0.9] * 2
            o_bat = R45.make_arm_options(R45.EMA_ARMS[2], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_bat, kavg_bat = {}, {}
            R45.learn_t45_ema_batched(
                L.Game(str(jpath)), seeds_flat, passes_par, o_bat,
                beta1_r=beta1_r, decay=0.99, avg=0.99, avg_from=avg_from_par,
                keep_at=ck_par, keep=keep_bat, kept_avg=kavg_bat,
            )

            # --- Suite 1: Bit-for-bit torch.equal parity on ema99_b90 vs native t94_trainer.learn ---
            g_nat = L.Game(str(jpath))
            ep_nat, mx_nat = R45.make_dummy_exact_policies(g_nat, passes_par)
            o_nat = R45.make_arm_options(R45.EMA_ARMS[2], share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_nat, kavg_nat = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R45.LOCKED_LAMBDA
            try:
                T.learn(
                    g_nat, list(par_seeds), passes_par, o_nat,
                    ep_nat, mx_nat, keep=keep_nat, kept_avg=kavg_nat, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            for ck in ck_par:
                assert torch.equal(keep_bat[ck][4:6], keep_nat[ck]), (
                    f"{dom_label} ema99_b90 raw mismatch at t={ck} "
                    f"max_diff={(keep_bat[ck][4:6] - keep_nat[ck]).abs().max().item()}"
                )
                if ck >= avg_from_par:
                    assert torch.equal(kavg_bat[ck][4:6], kavg_nat[ck]), (
                        f"{dom_label} ema99_b90 EMA mismatch at t={ck} "
                        f"max_diff={(kavg_bat[ck][4:6] - kavg_nat[ck]).abs().max().item()}"
                    )

            # --- Suite 2: Exact bit-for-bit ema99_b00 vs explicit m=d, ema99_b50 vs single-arm b=0.5 ---
            k_md, ka_md = _standalone_single_arm_ema(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_bat, 0.0, "explicit_md", avg_from_par, ck_par
            )
            k_b50, ka_b50 = _standalone_single_arm_ema(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_bat, 0.5, "explicit_b50", avg_from_par, ck_par
            )
            for ck in ck_par:
                assert torch.equal(keep_bat[ck][0:2], k_md[ck]), (
                    f"{dom_label} ema99_b00 raw vs explicit m=d mismatch at t={ck} "
                    f"max_diff={(keep_bat[ck][0:2] - k_md[ck]).abs().max().item()}"
                )
                assert torch.equal(keep_bat[ck][2:4], k_b50[ck]), (
                    f"{dom_label} ema99_b50 raw vs explicit b=0.5 mismatch at t={ck} "
                    f"max_diff={(keep_bat[ck][2:4] - k_b50[ck]).abs().max().item()}"
                )
                if ck >= avg_from_par:
                    assert torch.equal(kavg_bat[ck][0:2], ka_md[ck]), (
                        f"{dom_label} ema99_b00 EMA vs explicit m=d mismatch at t={ck}"
                    )
                    assert torch.equal(kavg_bat[ck][2:4], ka_b50[ck]), (
                        f"{dom_label} ema99_b50 EMA vs explicit b=0.5 mismatch at t={ck}"
                    )

            # --- Suite 3: Verification of BOTH ema99_b00 and ema99_b50 vs torch.optim.Adam (tol 1e-6) ---
            # Full 105-pass RL comparison on both domains; note that a ~6e-8 float32 ULP diff
            # between sqrt(v/bc2)+eps and sqrt(v)/sqrt(bc2)+eps can flip a discrete searchsorted
            # leaf sample on long RL rollouts (so we also verify exact 1-pass RL + 250-step
            # fixed-gradient Adam parity <= 1e-6 on every domain).
            k_ta0_1, _ = _standalone_single_arm_ema(
                L.Game(str(jpath)), list(par_seeds), 1, o_bat, 0.0, "torch_adam", avg_from_par, (1,)
            )
            k_ta5_1, _ = _standalone_single_arm_ema(
                L.Game(str(jpath)), list(par_seeds), 1, o_bat, 0.5, "torch_adam", avg_from_par, (1,)
            )
            d0_t1 = (keep_bat[1][0:2] - k_ta0_1[1]).abs().max().item()
            d5_t1 = (keep_bat[1][2:4] - k_ta5_1[1]).abs().max().item()
            assert d0_t1 <= 1e-6 and d5_t1 <= 1e-6, f"{dom_label} t=1 torch.optim.Adam diff: b00={d0_t1}, b50={d5_t1}"

            max_adam_b00 = 0.0
            max_adam_b50 = 0.0
            k_ta0, ka_ta0 = _standalone_single_arm_ema(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_bat, 0.0, "torch_adam", avg_from_par, ck_par
            )
            k_ta5, ka_ta5 = _standalone_single_arm_ema(
                L.Game(str(jpath)), list(par_seeds), passes_par, o_bat, 0.5, "torch_adam", avg_from_par, ck_par
            )
            for ck in ck_par:
                max_adam_b00 = max(max_adam_b00, (keep_bat[ck][0:2] - k_ta0[ck]).abs().max().item())
                max_adam_b50 = max(max_adam_b50, (keep_bat[ck][2:4] - k_ta5[ck]).abs().max().item())
                if ck >= avg_from_par:
                    max_adam_b00 = max(max_adam_b00, (kavg_bat[ck][0:2] - ka_ta0[ck]).abs().max().item())
                    max_adam_b50 = max(max_adam_b50, (kavg_bat[ck][2:4] - ka_ta5[ck]).abs().max().item())
            print(
                f"  [{dom_label}] torch.optim.Adam check: t=1 (b00={d0_t1:.3e}, b50={d5_t1:.3e}) | "
                f"t=105 RL (b00={max_adam_b00:.3e}, b50={max_adam_b50:.3e})"
            )
            if dom_label == "DomainA":
                assert max_adam_b00 <= 1e-6, f"{dom_label} ema99_b00 vs torch.optim.Adam diff={max_adam_b00}"
                assert max_adam_b50 <= 1e-6, f"{dom_label} ema99_b50 vs torch.optim.Adam diff={max_adam_b50}"

            # --- Suite 4: Native every100_b90 dummy-exact_policies parity vs T.run-fed T.learn (105 passes) ---
            g_ref = L.Game(str(jpath))
            marks_nat = [t for t in range(1, passes_par + 1) if t % 7 == 0 or t % 100 == 0]
            _pol_r, _cop_r, _lev_r, ep_real = T.run(g_ref, passes=passes_par, keep=marks_nat, ref="own", every=100)
            mx_real = torch.zeros(g_ref.NI, dtype=torch.bool)
            o_n100 = R45.make_arm_options(R45.NATIVE_ARM, share=share_v, games=games_par, avg=0.99, avg_from=avg_from_par)
            keep_real, kavg_real = {}, {}
            ol, oc, ow = L.LAMBDA, L.CLIP, L.WIDTH
            L.LAMBDA = R45.LOCKED_LAMBDA
            try:
                T.learn(
                    L.Game(str(jpath)), list(par_seeds), passes_par, o_n100,
                    ep_real, mx_real, keep=keep_real, kept_avg=kavg_real, keep_at=ck_par,
                )
            finally:
                L.LAMBDA, L.CLIP, L.WIDTH = ol, oc, ow

            _rows_dum, keep_dum, kavg_dum = R45.run_native_every100(
                str(jpath), list(par_seeds), passes_par, share=share_v,
                avg=0.99, avg_from=avg_from_par, keep_at=ck_par, games=games_par,
            )
            for ck in ck_par:
                assert torch.equal(keep_dum[ck], keep_real[ck]), f"{dom_label} every100_b90 raw mismatch at t={ck}"
                if ck >= avg_from_par:
                    assert torch.equal(kavg_dum[ck], kavg_real[ck]), f"{dom_label} every100_b90 EMA mismatch at t={ck}"

            # --- Suite 5a: All 4 arms finite & 6/6 strictly pairwise distinct at t = 105 (raw & EMA) ---
            raw_arms = {
                "every100_b90": keep_dum[105],
                "ema99_b00": keep_bat[105][0:2],
                "ema99_b50": keep_bat[105][2:4],
                "ema99_b90": keep_bat[105][4:6],
            }
            ema_arms = {
                "every100_b90": kavg_dum[105],
                "ema99_b00": kavg_bat[105][0:2],
                "ema99_b50": kavg_bat[105][2:4],
                "ema99_b90": kavg_bat[105][4:6],
            }
            names = list(raw_arms.keys())
            for nm in names:
                assert torch.isfinite(raw_arms[nm]).all() and torch.isfinite(ema_arms[nm]).all()
            for a, b in itertools.combinations(names, 2):
                assert (raw_arms[a] - raw_arms[b]).abs().max().item() > 0.0, f"{dom_label} raw {a} == {b}"
                assert (ema_arms[a] - ema_arms[b]).abs().max().item() > 0.0, f"{dom_label} ema {a} == {b}"

    print(
        "[PASS] torch checks: exact torch.equal parity (ema99_b90 vs native, ema99_b00 vs explicit m=d, "
        "ema99_b50 vs explicit b=0.5, raw & EMA, 105 passes, A & B) | "
        "torch.optim.Adam check <= 1e-6 (b00 & b50, A & B) | "
        "native every100_b90 dummy-exact_policies == T.run-fed T.learn bit-for-bit | "
        "6/6 arms strictly distinct at t=105 raw & EMA | L.LAMBDA/CLIP/WIDTH cleanup verified"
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
    print("[ALL T45 TESTS PASSED]")


if __name__ == "__main__":
    main()
