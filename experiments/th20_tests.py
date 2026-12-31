"""Unit tests for Topic T20 (intermediate uniform share 0.01 vs 0.05 vs 0.00 on thin stages=8 ladders).

Verifies before committing code or running any test seed (985,000-985,999):
  1. Exact T18 parity: P_TYPE = (0.55, 0.25, 0.14, 0.06), nodes=785, NI=64, L=400, range==2.0,
     deterministic LP screen on trial seed block 986,900-986,999, exact cond_expl(t) decomposition
     <= 1e-12, and t29_learn vs th_games NashConv parity <= 1e-12.
  2. All 6 arms (strong_s00, strong_s01, strong_s05, weak_s00, weak_s01, weak_s05) run cleanly at
     games=128, lam=0.95 with strictly finite outputs, share=0.01 strictly differs from both 0.00 and 0.05,
     and live learned policies match t29_learn NashConv to <= 1e-12.
  3. Exact df=7 paired t-CI (t_{0.975,7}=2.364624251593), w600=17 ckpts {483..595}, all N1/N2/N3
     verdict branches, combined interpretation mapping, and arithmetic-mean sensitivity helper.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th20_tests.py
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
# Strictly inside trial seed block 986,900-986,999 (never touches test seeds 985,000-985,999)
TRIAL_SEED = 986900
STAGES = 8


def run_cfr_checks(payload_path):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th20_games as G20
    import th20_read as R20

    assert G20.P_TYPE == (0.55, 0.25, 0.14, 0.06)
    assert G20.TEST_SEED_START == 985000 and G20.TEST_SEED_MAX == 985999
    assert G20.TRIAL_SEED_START == 986900 and G20.TRIAL_SEED_MAX == 986999

    seed = TRIAL_SEED
    while True:
        meta = G20.analyze_game(STAGES, seed)
        if G20.passes_screen(meta):
            break
        seed += 1
        assert seed <= 986999, "No passing trial seed found in 986,900-986,999"

    assert meta["nodes"] == 785 and meta["NI"] == 64 and meta["L"] == 400
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert meta["rot"] >= 1 and meta["free0"] == 0 and meta["free1"] == 0 and meta["reach_last"] >= 0.10

    g_th = G20.build_th_game(STAGES, seed)
    t29_dict = G20.build_t29_dict(STAGES, seed)
    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    rng = random.Random(986999)
    policies_to_check = []
    for nm, sig in (("uniform", g_th.uniform()), ("exact_ne", sol.sigma)):
        ce = G20.cond_expl_by_type(g_th, sig, p_type=G20.P_TYPE)
        assert ce["decomp_err"] <= 1e-12
        policies_to_check.append((nm, G20.map_th_sigma_to_t29(g_th, sig), ce["nash_conv"]))

    for r_idx in range(3):
        sig = [np.ones(side.n) for side in g_th.side]
        for p, side in enumerate(g_th.side):
            for i in range(side.m):
                q = rng.uniform(0.05, 0.95)
                s0 = side.start[i]
                sig[p][s0] = q
                sig[p][s0 + 1] = 1.0 - q
        ce = G20.cond_expl_by_type(g_th, sig, p_type=G20.P_TYPE)
        assert ce["decomp_err"] <= 1e-12
        policies_to_check.append((f"rand_{r_idx}", G20.map_th_sigma_to_t29(g_th, sig), ce["nash_conv"]))

    # Checkpoint windows & df=7 t-CI
    assert len(R20.W600_CKPTS) == 17 and R20.W600_CKPTS[0] == 483 and R20.W600_CKPTS[-1] == 595
    assert len(R20.W300_CKPTS) == 8 and R20.W300_CKPTS[0] == 245 and R20.W300_CKPTS[-1] == 294
    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12

    x = np.log([0.50, 0.60, 0.55, 0.45, 0.52, 0.58, 0.48, 0.50])
    y = np.zeros(8)
    ci = R20.paired_log_ratio_ci(x, y)
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    # Arithmetic diff helper check
    ad = R20.paired_arith_diff_ci([1.0, 2.0, 1.5, 1.2, 1.8, 1.1, 1.4, 1.6], [4.0] * 8)
    assert ad["df"] == 7 and ad["wins"] == 8 and abs(ad["ratio_of_means"] - (11.6 / 32.0)) < 1e-12

    # All N1 / N2 / N3 verdict branches & combined interpretation
    assert R20.verdict_n1(dict(ci_lo=0.50, ci_hi=0.84)) == "HELPS"
    assert R20.verdict_n1(dict(ci_lo=0.70, ci_hi=0.86)) == "UNDECIDED"
    assert R20.verdict_n1(dict(ci_lo=1.05, ci_hi=1.50)) == "UNDECIDED"
    assert R20.verdict_n1(dict(ci_lo=1.16, ci_hi=1.90)) == "HURTS"

    assert R20.verdict_n2(dict(ci_lo=0.10, ci_hi=0.49)) == "SLASHES RARE BIAS"
    assert R20.verdict_n2(dict(ci_lo=0.20, ci_hi=0.51)) == "UNDECIDED"
    assert R20.verdict_n2(dict(ci_lo=0.60, ci_hi=0.90)) == "UNDECIDED"
    assert R20.verdict_n2(dict(ci_lo=0.86, ci_hi=1.30)) == "NO RELIEF"

    assert R20.verdict_n3(dict(ci_lo=0.50, ci_hi=0.84)) == "BEATS ZERO"
    assert R20.verdict_n3(dict(ci_lo=0.80, ci_hi=1.10)) == "UNDECIDED"
    assert R20.verdict_n3(dict(ci_lo=1.16, ci_hi=1.80)) == "WORSE THAN ZERO"

    assert "sweet spot" in R20.combined_interpretation("HELPS", "SLASHES RARE BIAS", "UNDECIDED")
    assert "sweet spot" in R20.combined_interpretation("HELPS", "SLASHES RARE BIAS", "BEATS ZERO")
    assert "Partial relief" in R20.combined_interpretation("HELPS", "SLASHES RARE BIAS", "WORSE THAN ZERO")
    assert "insufficient" in R20.combined_interpretation("UNDECIDED", "SLASHES RARE BIAS", "UNDECIDED")
    assert "insufficient" in R20.combined_interpretation("HELPS", "NO RELIEF", "UNDECIDED")

    payload = dict(
        stages=STAGES,
        seed=seed,
        t29_dict=t29_dict,
        policies=[dict(name=nm, pol=pol, expected_nc=float(nc)) for nm, pol, nc in policies_to_check],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, P_TYPE={G20.P_TYPE}, range==2.0, "
        f"LP NE<=1e-12, w600=17 ckpts, df=7 t-CI & all N1/N2/N3 verdict branches"
    )


def run_torch_checks(payload_path, learned_out_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th20_run as R20

    torch.set_num_threads(1)
    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"ladder_s{case['stages']}_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        for item in case["policies"]:
            pol = torch.tensor(item["pol"], dtype=torch.float64)
            got = g_t29.nash_conv(pol)
            diff = abs(got - item["expected_nc"])
            assert diff <= 1e-12, f"NashConv mismatch on {item['name']}: diff={diff:.3e}"

        assert len(R20.ARMS) == 6
        assert [a["name"] for a in R20.ARMS] == [
            "strong_s00",
            "strong_s01",
            "strong_s05",
            "weak_s00",
            "weak_s01",
            "weak_s05",
        ]
        assert R20.DEFAULT_TEST_SEEDS == (986001, 986002)
        assert R20.DEFAULT_GAMES_PER_PASS == 128 and R20.DEFAULT_PASSES == 600
        assert all(abs(a["lam"] - 0.95) <= 1e-12 for a in R20.ARMS)

        passes = 14
        marks = {7, 14}
        _, _, _, ex_w = T.run(g_t29, alpha=0.045, every=5, passes=passes, keep=marks)
        _, _, _, ex_s = T.run(g_t29, alpha=0.10, every=5, passes=passes, keep=marks)
        mixed_w = T.mixed_infosets(g_t29, ex_w[14])
        mixed_s = T.mixed_infosets(g_t29, ex_s[14])

        pols = {}
        learned_export = []
        for arm in R20.ARMS:
            arm_test = dict(arm, every=5)
            opts = R20.make_options(arm_test, games_per_pass=128)
            assert opts["games"] == 128
            assert abs(opts["share"] - arm["share"]) <= 1e-12
            assert abs(opts["alpha"] - arm["alpha"]) <= 1e-12
            ex = ex_w if arm["alpha"] == 0.045 else ex_s
            mx = mixed_w if arm["alpha"] == 0.045 else mixed_s
            rows, pol, _ = R20.run_arm_with_lambda(
                L.Game(str(jpath)), [986991], passes, opts, arm["lam"], ex, mx
            )
            assert len(rows) == 2 and torch.isfinite(pol).all().item()
            pols[arm["name"]] = pol
            learned_export.append(
                dict(
                    arm=arm["name"],
                    pol=pol[0].detach().cpu().double().tolist(),
                    t29_nc=float(rows[-1][2]),
                )
            )

        d01_00 = float((pols["strong_s01"] - pols["strong_s00"]).abs().max().item())
        d01_05 = float((pols["strong_s01"] - pols["strong_s05"]).abs().max().item())
        assert d01_00 > 1e-5, f"strong_s01 and strong_s00 did not differ: {d01_00}"
        assert d01_05 > 1e-5, f"strong_s01 and strong_s05 did not differ: {d01_05}"

        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")
        print(
            f"[PASS] torch checks: 6 arms finite at games=128, lam=0.95 "
            f"(max|s01-s00|={d01_00:.3e}, max|s01-s05|={d01_05:.3e})"
        )


def run_post_learned_checks(payload_path, learned_path):
    import th_games as G
    import th20_games as G20

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G20.build_th_game(case["stages"], case["seed"], p_type=G20.P_TYPE)
    sol = G.solve(g_th, inner=True)

    max_par = 0.0
    max_dec = 0.0
    for item in learned:
        sig = G20.map_t29_to_th_sigma(g_th, item["pol"], stages=case["stages"])
        ce = G20.cond_expl_by_type(g_th, sig, p_type=G20.P_TYPE)
        dm = G20.dropped_metrics(g_th, sol, sig, sigma_thresh=0.02)
        par = abs(ce["nash_conv"] - item["t29_nc"])
        max_par = max(max_par, par)
        max_dec = max(max_dec, ce["decomp_err"])
        assert par <= 1e-12, f"Parity mismatch on {item['arm']}: {par:.3e}"
        assert ce["decomp_err"] <= 1e-12
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 6 live learned policies verified "
        f"(max_parity={max_par:.3e} <= 1e-12, max_decomp={max_dec:.3e} <= 1e-12)"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("all", "cfr", "torch", "post"), default="all")
    ap.add_argument("--payload", default=None)
    ap.add_argument("--learned", default=None)
    args = ap.parse_args()

    if args.stage == "cfr":
        run_cfr_checks(args.payload)
    elif args.stage == "torch":
        run_torch_checks(args.payload, args.learned)
    elif args.stage == "post":
        run_post_learned_checks(args.payload, args.learned)
    else:
        with tempfile.TemporaryDirectory() as td:
            payload = str(Path(td) / "th20_test_payload.json")
            learned = str(Path(td) / "th20_learned_policies.json")
            run_cfr_checks(payload)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="-1",
                PYTHONIOENCODING="utf-8",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="1",
            )
            r = subprocess.run(
                [
                    TORCH_PYTHON,
                    str(Path(__file__).resolve()),
                    "--stage",
                    "torch",
                    "--payload",
                    payload,
                    "--learned",
                    learned,
                ],
                env=env,
            )
            if r.returncode != 0:
                sys.exit(r.returncode)
            run_post_learned_checks(payload, learned)
        print("[ALL T20 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
