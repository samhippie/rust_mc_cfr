"""Unit tests for Topic T16.

Verifies before running any test seed (975,000-975,999):
  1. Exact range == 2.0 (low=-1.0, high=+1.0), exact size (nodes=785, NI=64, L=400), LP screen,
     and t29_learn.Game.nash_conv parity with th_games.Game.nash_conv / range (<= 1e-12) on trial seed 976,900.
  2. share = 0.0 runs cleanly in t94_trainer.learn across a reference-copy boundary with strictly finite,
     non-NaN losses/levels/spreads/norm_bites/moved20 for both alpha=0.045 and alpha=0.10.
  3. L.LAMBDA = 0.95 is actually applied (diverges from L.LAMBDA = 0.0 live and restores cleanly).
  4. Exact paired t-CI (df = 7, t_{0.975,7} = 2.3646242515927844), checkpoint windows (8 and 28 checkpoints),
     and H1, H2, H3 verdict logic across all branches.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th16_tests.py
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

TORCH_PYTHON = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
# Strictly inside trial seed block 976,900-976,999 (never touches test seeds 975,000-975,999)
TRIAL_SEED = 976900
STAGES = 8


def map_th_sigma_to_t29(g_th, sigma, stages=STAGES, k_types=4):
    import th16_games as G16

    ni = 2 * stages * k_types
    pol = [[0.0, 0.0] for _ in range(ni)]
    for p in (0, 1):
        side = g_th.side[p]
        for idx, (typ, stage) in enumerate(side.keys):
            acts = side.acts[idx]
            s0 = side.start[idx]
            p_stop = float(sigma[p][s0 + acts.index("stop")])
            p_esc = float(sigma[p][s0 + acts.index("esc")])
            t29_i = G16.infoset_index(p, stage, typ, k_types)
            pol[t29_i] = [p_stop, p_esc]
    return pol


def run_cfr_checks(payload_path):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th16_games as G16
    import th16_read as R16

    # Find first passing trial seed in 976,900-976,920
    seed = TRIAL_SEED
    while True:
        meta = G16.analyze_game(STAGES, seed)
        if G16.passes_screen(meta):
            break
        seed += 1
        assert seed <= 976920, "No passing trial seed found in 976,900-976,920"

    assert meta["nodes"] == 785
    assert meta["NI"] == 64
    assert meta["L"] == 400
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert abs(meta["low"] - (-1.0)) <= 1e-12
    assert abs(meta["high"] - 1.0) <= 1e-12
    assert meta["rot"] >= 1
    assert meta["free0"] == 0 and meta["free1"] == 0
    assert meta["reach_last"] >= 0.10

    g_th = G16.build_th_game(STAGES, seed)
    t29_dict = G16.build_t29_dict(STAGES, seed)
    assert abs((max(t29_dict["value"]) - min(t29_dict["value"])) - 2.0) <= 1e-12

    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    rng = random.Random(976999)
    policies_to_check = []
    unif = g_th.uniform()
    policies_to_check.append(
        ("uniform", map_th_sigma_to_t29(g_th, unif), g_th.nash_conv(g_th.plans(unif)) / g_th.range)
    )
    policies_to_check.append(
        ("exact_ne", map_th_sigma_to_t29(g_th, sol.sigma), g_th.nash_conv(sol.x) / g_th.range)
    )
    for r_idx in range(5):
        sig = [np.ones(side.n) for side in g_th.side]
        for p, side in enumerate(g_th.side):
            for i in range(side.m):
                q = rng.uniform(0.05, 0.95)
                s0 = side.start[i]
                sig[p][s0] = q
                sig[p][s0 + 1] = 1.0 - q
        nc_over_range = g_th.nash_conv(g_th.plans(sig)) / g_th.range
        policies_to_check.append((f"rand_{r_idx}", map_th_sigma_to_t29(g_th, sig), nc_over_range))

    # Checkpoint window checks: exact 8 and 28 checkpoints
    assert R16.W300_CKPTS == (245, 252, 259, 266, 273, 280, 287, 294)
    assert len(R16.W300_CKPTS) == 8
    assert R16.W1000_CKPTS[0] == 805 and R16.W1000_CKPTS[-1] == 994
    assert len(R16.W1000_CKPTS) == 28
    assert all(t % 7 == 0 and 800 < t <= 1000 for t in R16.W1000_CKPTS)

    # Exact t-CI check (df = 7, t_{0.975,7} = 2.3646242515927844)
    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.50, 0.60, 0.55, 0.45, 0.52, 0.58, 0.48, 0.50])
    y = np.zeros(8)
    ci = R16.paired_log_ratio_ci(x, y)
    assert ci["n"] == 8 and ci["df"] == 7
    assert abs(ci["t_crit"] - 2.3646242515927844) < 1e-12
    mean_d = float(np.mean(x))
    se_d = float(np.std(x, ddof=1)) / math.sqrt(8)
    assert abs(ci["ratio"] - math.exp(mean_d)) < 1e-12
    assert abs(ci["ci_lo"] - math.exp(mean_d - expected_t7 * se_d)) < 1e-12
    assert abs(ci["ci_hi"] - math.exp(mean_d + expected_t7 * se_d)) < 1e-12
    assert ci["wins"] == 8

    # Verdict logic tests across every branch
    # H1: < 0.85 STRONG PULL HELPS, > 1.00 STILL HARMS, else UNDECIDED
    assert R16.verdict_h1(dict(ci_lo=0.50, ci_hi=0.84)) == "STRONG PULL HELPS"
    assert R16.verdict_h1(dict(ci_lo=0.70, ci_hi=0.86)) == "UNDECIDED"
    assert R16.verdict_h1(dict(ci_lo=0.90, ci_hi=1.05)) == "UNDECIDED"
    assert R16.verdict_h1(dict(ci_lo=1.01, ci_hi=1.80)) == "STILL HARMS"

    # H2: < 0.85 CATCHES UP WITH COPIES, > 0.95 PERSISTS / WORSENS, else UNDECIDED
    assert R16.verdict_h2(dict(ci_lo=0.55, ci_hi=0.84)) == "CATCHES UP WITH COPIES"
    assert R16.verdict_h2(dict(ci_lo=0.80, ci_hi=0.96)) == "UNDECIDED"
    assert R16.verdict_h2(dict(ci_lo=0.86, ci_hi=0.94)) == "UNDECIDED"
    assert R16.verdict_h2(dict(ci_lo=0.96, ci_hi=1.20)) == "PERSISTS / WORSENS"

    # H3: < 0.85 SHARE HELPS, > 1.15 SHARE HURTS / FLOOR, else UNDECIDED
    assert R16.verdict_h3(dict(ci_lo=0.40, ci_hi=0.84)) == "SHARE HELPS"
    assert R16.verdict_h3(dict(ci_lo=0.80, ci_hi=1.10)) == "UNDECIDED"
    assert R16.verdict_h3(dict(ci_lo=0.90, ci_hi=1.20)) == "UNDECIDED"
    assert R16.verdict_h3(dict(ci_lo=1.16, ci_hi=2.10)) == "SHARE HURTS / FLOOR"

    payload = dict(
        stages=STAGES,
        seed=seed,
        t29_dict=t29_dict,
        policies=[dict(name=nm, pol=pol, expected_nc=float(nc)) for nm, pol, nc in policies_to_check],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, nodes=785, NI=64, L=400, range==2.0, "
        f"LP NE<=1e-12, w300=8 & w1000=28 ckpts, df=7 t-CI & H1/H2/H3 verdicts"
    )


def run_torch_checks(payload_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th16_run as R16

    torch.set_num_threads(1)
    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"ladder_s{case['stages']}_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. Exact range == 2.0 and NashConv parity <= 1e-12
        span = float((g_t29.value.max() - g_t29.value.min()).item())
        assert abs(span - 2.0) <= 1e-12, f"t29 value range != 2.0: {span}"
        for item in case["policies"]:
            pol = torch.tensor(item["pol"], dtype=torch.float64)
            got = g_t29.nash_conv(pol)
            exp = item["expected_nc"]
            diff = abs(got - exp)
            assert diff <= 1e-12, (
                f"NashConv mismatch on {item['name']}: t29={got:.15e}, th/range={exp:.15e}, diff={diff:.3e}"
            )
            if item["name"] == "exact_ne":
                assert got <= 1e-12

        # 2. Verify all 4 ARMS options and share=0.0 finiteness across a reference copy boundary
        assert len(R16.ARMS) == 4
        assert [a["name"] for a in R16.ARMS] == ["weak_s0", "strong_s0", "weak_s05", "strong_s05"]
        assert all(abs(a["lam"] - 0.95) <= 1e-12 for a in R16.ARMS)

        passes = 14
        marks = {7, 14}
        _, _, _, ex_w = T.run(g_t29, alpha=0.045, every=5, passes=passes, keep=marks)
        _, _, _, ex_s = T.run(g_t29, alpha=0.10, every=5, passes=passes, keep=marks)
        mixed_w = T.mixed_infosets(g_t29, ex_w[14])
        mixed_s = T.mixed_infosets(g_t29, ex_s[14])

        pols = {}
        for arm in R16.ARMS:
            # Use every=5 so reference=old.clone() is triggered twice (at t=5 and t=10)
            arm_test = dict(arm, every=5)
            opts = R16.make_options(arm_test, games_per_pass=400)
            assert abs(opts["share"] - arm["share"]) <= 1e-12
            assert abs(opts["alpha"] - arm["alpha"]) <= 1e-12
            ex = ex_w if arm["alpha"] == 0.045 else ex_s
            mx = mixed_w if arm["alpha"] == 0.045 else mixed_s
            rows, pol, _ = R16.run_arm_with_lambda(
                L.Game(str(jpath)), [976991], passes, opts, arm["lam"], ex, mx
            )
            assert len(rows) == 2  # t=7 and t=14
            assert torch.isfinite(pol).all().item()
            for r in rows:
                for val in (r[2], r[7], r[8], r[9]):
                    assert math.isfinite(float(val))
            pols[arm["name"]] = (rows, pol)

        # Confirm share=0.0 differs from share=0.05 (so share=0.0 actually takes the non-share branch)
        diff_s = float((pols["strong_s0"][1] - pols["strong_s05"][1]).abs().max().item())
        assert diff_s > 1e-5, f"strong_s0 and strong_s05 did not differ: {diff_s}"

        # 3. Verify L.LAMBDA=0.95 is actually applied and restored cleanly
        old_lam = L.LAMBDA
        opts_w0 = R16.make_options(dict(R16.ARMS[0], every=5), games_per_pass=400)
        rows0, pol0, _ = R16.run_arm_with_lambda(
            L.Game(str(jpath)), [976991], passes, opts_w0, 0.0, ex_w, mixed_w
        )
        rows95, pol95, _ = R16.run_arm_with_lambda(
            L.Game(str(jpath)), [976991], passes, opts_w0, 0.95, ex_w, mixed_w
        )
        assert L.LAMBDA == old_lam, "L.LAMBDA was not restored after run_arm_with_lambda"
        lam_pol_diff = float((pol95 - pol0).abs().max().item())
        lam_nc_diff = abs(rows95[-1][2] - rows0[-1][2])
        assert lam_pol_diff > 1e-4, f"L.LAMBDA=0.95 vs 0.0 did not diverge: {lam_pol_diff}"
        assert lam_nc_diff > 1e-5, f"L.LAMBDA=0.95 vs 0.0 NashConv did not diverge: {lam_nc_diff}"

        print(
            f"[PASS] torch checks: NashConv parity <= 1e-12, share=0.0 finite across ref copies "
            f"(max|pol_s0-pol_s05|={diff_s:.3e}), L.LAMBDA=0.95 live "
            f"(max|pol95-pol0|={lam_pol_diff:.3e}, |nc95-nc0|={lam_nc_diff:.3e})"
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
            payload = str(Path(td) / "th16_test_payload.json")
            run_cfr_checks(payload)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="-1",
                PYTHONIOENCODING="utf-8",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="1",
            )
            r = subprocess.run(
                [TORCH_PYTHON, str(Path(__file__).resolve()), "--stage", "torch", "--payload", payload],
                env=env,
            )
            if r.returncode != 0:
                sys.exit(r.returncode)
        print("[ALL T16 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
