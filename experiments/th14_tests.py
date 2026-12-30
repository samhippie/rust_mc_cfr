"""Unit tests for Topic T14 (Critic Fixes 1, 2, 3, and statistical reader verification).

Run all tests via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th14_tests.py

This runs the `cfr` checks (th_games exact LP, bounded size, range == 2.0, reader CIs) and
automatically invokes `C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe` for the `torch` checks
(exact NashConv parity <= 1e-12 with th_games, and lambda=0.0 vs lambda=0.95 GAE + training divergence).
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
# Strictly inside trial seed block 972,900-972,999 (never touches test seeds 971,000-972,899)
TEST_CASES = [(2, 972901), (4, 972900), (8, 972900)]


def map_th_sigma_to_t29(g_th, sigma, stages, k_types=4):
    """Map th_games strategy pair sigma -> (NI, 2) policy table in th14_games infoset order."""
    import th14_games as G14

    ni = 2 * stages * k_types
    pol = [[0.0, 0.0] for _ in range(ni)]
    for p in (0, 1):
        side = g_th.side[p]
        for idx, (typ, stage) in enumerate(side.keys):
            acts = side.acts[idx]
            s0 = side.start[idx]
            p_stop = float(sigma[p][s0 + acts.index("stop")])
            p_esc = float(sigma[p][s0 + acts.index("esc")])
            t29_i = G14.infoset_index(p, stage, typ, k_types)
            pol[t29_i] = [p_stop, p_esc]
    return pol


def run_cfr_checks(payload_path):
    import numpy as np
    import th_games as G
    import th14_games as G14
    import th14_read as R14

    rng = random.Random(972999)
    cases_payload = []

    for stages, seed in TEST_CASES:
        g_th = G14.build_th_game(stages, seed)
        t29_dict = G14.build_t29_dict(stages, seed)
        meta = G14.analyze_game(stages, seed)

        # Critic Fix 1: bounded branching
        assert meta["nodes"] <= 1500, f"nodes too large: {meta['nodes']}"
        assert meta["NI"] <= 250, f"NI too large: {meta['NI']}"
        assert meta["L"] <= 500, f"L too large: {meta['L']}"
        assert meta["rot"] >= 1, f"expected rot >= 1 on trial case ({stages}, {seed})"
        assert meta["free0"] == 0 and meta["free1"] == 0
        assert meta["reach_last"] >= 0.10

        # Critic Fix 2: exact range == 2.0 normalization
        assert abs(g_th.range - 2.0) <= 1e-12, f"th_games range != 2.0: {g_th.range}"
        assert abs(g_th.low - (-1.0)) <= 1e-12, f"low != -1.0: {g_th.low}"
        assert abs(g_th.high - 1.0) <= 1e-12, f"high != +1.0: {g_th.high}"
        assert abs((max(t29_dict["value"]) - min(t29_dict["value"])) - 2.0) <= 1e-12

        # Solve LP exactly
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12, f"LP nash_conv too large: {sol.nash_conv}"

        # Build test policies: uniform, exact NE, and 5 random strategies
        policies_to_check = []
        unif = g_th.uniform()
        policies_to_check.append(
            ("uniform", map_th_sigma_to_t29(g_th, unif, stages), g_th.nash_conv(g_th.plans(unif)) / g_th.range)
        )
        policies_to_check.append(
            ("exact_ne", map_th_sigma_to_t29(g_th, sol.sigma, stages), g_th.nash_conv(sol.x) / g_th.range)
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
            policies_to_check.append((f"rand_{r_idx}", map_th_sigma_to_t29(g_th, sig, stages), nc_over_range))

        cases_payload.append(
            dict(
                stages=stages,
                seed=seed,
                t29_dict=t29_dict,
                policies=[dict(name=nm, pol=pol, expected_nc=float(nc)) for nm, pol, nc in policies_to_check],
            )
        )

    # Check statistical reader functions on synthetic data
    a = np.log([0.5, 0.6, 0.55, 0.45, 0.52, 0.58, 0.48, 0.50])
    b = np.zeros(8)
    ci = R14.paired_log_ratio_ci(a, b)
    assert abs(ci["ratio"] - math.exp(float(np.mean(a)))) < 1e-12
    assert ci["ci_lo"] < ci["ratio"] < ci["ci_hi"] < 0.85
    assert ci["wins"] == 8
    assert R14.verdict_l1(ci) == "SURVIVES"
    assert R14.verdict_l2(ci) == "HELPS"

    d8 = np.log([0.50, 0.55, 0.48, 0.52, 0.51, 0.49, 0.53, 0.47])
    d2 = np.log([0.90, 0.95, 0.88, 0.92, 0.91, 0.89, 0.93, 0.87])
    inter = R14.welch_interaction_ci(d8, d2)
    assert inter["ci_hi"] < 0.85
    assert R14.verdict_l3(inter) == "GROWS WITH LENGTH"

    Path(payload_path).write_text(json.dumps(cases_payload), encoding="utf-8")
    print("[PASS] cfr checks: bounded branching, exact range==2.0, LP solve, reader CIs & verdicts")


def run_torch_checks(payload_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th14_run as R14

    torch.set_num_threads(1)
    cases = json.loads(Path(payload_path).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        for case in cases:
            stages, seed = case["stages"], case["seed"]
            jpath = Path(td) / f"ladder_s{stages}_{seed}.json"
            jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
            g_t29 = L.Game(str(jpath))

            # Critic Fix 2: exact range == 2.0 on torch tensor and exact NashConv parity <= 1e-12
            span = float((g_t29.value.max() - g_t29.value.min()).item())
            assert abs(span - 2.0) <= 1e-12, f"t29 value range != 2.0: {span}"
            for item in case["policies"]:
                pol = torch.tensor(item["pol"], dtype=torch.float64)
                got = g_t29.nash_conv(pol)
                exp = item["expected_nc"]
                diff = abs(got - exp)
                assert diff <= 1e-12, (
                    f"NashConv mismatch on s={stages}, seed={seed}, {item['name']}: "
                    f"t29={got:.15e}, th/range={exp:.15e}, diff={diff:.3e}"
                )
                if item["name"] == "exact_ne":
                    assert got <= 1e-12, f"Exact NE NashConv > 1e-12: {got}"

            # Critic Fix 3a: lambda=0.0 vs lambda=0.95 exact GAE/TD check
            torch.manual_seed(972998)
            vals = torch.randn(g_t29.NI, dtype=torch.float32) * 0.4
            old_lam = L.LAMBDA
            try:
                L.LAMBDA = 0.0
                adv0, ret0 = L.advantages(g_t29, vals)
                L.LAMBDA = 0.95
                adv95, ret95 = L.advantages(g_t29, vals)
            finally:
                L.LAMBDA = old_lam

            max_adv_diff = float((adv95 - adv0).abs().max().item())
            max_ret_diff = float((ret95 - ret0).abs().max().item())
            assert max_adv_diff > 0.05, f"lambda=0 vs 0.95 adv diff too small at S={stages}: {max_adv_diff}"
            assert max_ret_diff > 0.05, f"lambda=0 vs 0.95 ret diff too small at S={stages}: {max_ret_diff}"

            # Verify hand-computed 1-step TD (lambda=0) vs GAE(0.95) on a full-length leaf row
            full_rows = (g_t29.valid.sum(1) == stages).nonzero()[:, 0]
            assert len(full_rows) > 0
            row_idx = int(full_rows[0].item())
            row_infosets = g_t29.infosets[row_idx].tolist()
            final_r = float(g_t29.final[row_idx].item())
            # Compute expected GAE for lam=0 and lam=0.95 manually along this trajectory
            for lam_test, got_adv, got_ret in ((0.0, adv0, ret0), (0.95, adv95, ret95)):
                exp_a = [0.0] * stages
                after = 0.0
                later = final_r
                for k in reversed(range(stages)):
                    vk = float(vals[row_infosets[k]].item())
                    a_k = later - vk + lam_test * after
                    exp_a[k] = a_k
                    after = a_k
                    later = vk
                mask_row = g_t29.d_row == row_idx
                got_a_row = got_adv[mask_row].tolist()
                got_r_row = got_ret[mask_row].tolist()
                for k in range(stages):
                    vk = float(vals[row_infosets[k]].item())
                    assert abs(got_a_row[k] - exp_a[k]) < 1e-5
                    assert abs(got_r_row[k] - (exp_a[k] + vk)) < 1e-5

            # Critic Fix 3b: actual training trajectory diverges between lambda=0.0 and lambda=0.95
            if stages == 8:
                passes = 7
                marks = {7}
                _, _, _, ex = T.run(g_t29, alpha=0.045, every=100, passes=passes, keep=marks)
                mixed = T.mixed_infosets(g_t29, ex[7])
                opts = R14.make_options(R14.ARMS[0], games_per_pass=400)
                rows0, pol0, _ = R14.run_arm_with_lambda(
                    L.Game(str(jpath)), [972991], passes, opts, 0.0, ex, mixed
                )
                rows95, pol95, _ = R14.run_arm_with_lambda(
                    L.Game(str(jpath)), [972991], passes, opts, 0.95, ex, mixed
                )
                assert L.LAMBDA == old_lam, "L.LAMBDA was not restored after run_arm_with_lambda!"
                pol_diff = float((pol95 - pol0).abs().max().item())
                nc_diff = abs(rows95[-1][2] - rows0[-1][2])
                assert pol_diff > 1e-4, f"Policies did not diverge for lam=0 vs 0.95: {pol_diff}"
                assert nc_diff > 1e-5, f"NashConv did not diverge for lam=0 vs 0.95: {nc_diff}"
                print(
                    f"[PASS] torch trajectory divergence (S=8, 7 passes): "
                    f"max|pol95-pol0|={pol_diff:.4e}, |nc95-nc0|={nc_diff:.4e}"
                )

    print("[PASS] torch checks: NashConv parity <= 1e-12 across S={2,4,8}, GAE lambda=0.0 vs 0.95 exact & live")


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
            payload = str(Path(td) / "th14_test_payload.json")
            run_cfr_checks(payload)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run(
                [TORCH_PYTHON, str(Path(__file__).resolve()), "--stage", "torch", "--payload", payload],
                env=env,
            )
            if r.returncode != 0:
                sys.exit(r.returncode)
        print("[ALL T14 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
