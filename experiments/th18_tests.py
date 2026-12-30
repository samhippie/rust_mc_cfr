"""Unit tests for Topic T18.

Verifies before committing code or running any test seed (981,000-981,999):
  1. Skewed P_TYPE = (0.55, 0.25, 0.14, 0.06) sums to 1.0, exact range == 2.0 (low=-1.0, high=+1.0),
     exact size (nodes=785, NI=64, L=400), chance weights == P_TYPE[t0]*P_TYPE[t1], deterministic LP screen,
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12) on trial seed 982,900+.
  2. Exact per-type decomposition sum_{t=0}^3 P_TYPE[t] * cond_expl(t) == NashConv (<= 1e-12) and
     cond_expl(t) >= -1e-15 on uniform, LP NE, 5 random policies, AND live learned policies from t94_trainer.
  3. dropped_1e3 & dropped_1e2 calculation on exact LP policy (0.0) and synthetic perturbed policies
     (exact expected fractions matching < 1e-3 and < 1e-2).
  4. games = 128 (8 games/minibatch) + share = 0.0 & 0.05 + alpha in {0.045, 0.10} + L.LAMBDA = 0.95
     runs cleanly across reference-copy boundaries with strictly finite non-NaN outputs, live share=0.0
     and L.LAMBDA=0.95 divergence, clean restoration, and saved-policy NashConv parity <= 1e-12.
  5. Exact df = 7 paired t-CI (t_{0.975,7} = 2.3646242515927844), 17-ckpt w600 window {483..595},
     8-ckpt w300 window {245..294}, and all M1 / M2 / M3 verdict branches.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th18_tests.py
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
# Strictly inside trial seed block 982,900-982,999 (never touches test seeds 981,000-981,999)
TRIAL_SEED = 982900
STAGES = 8


def run_cfr_checks(payload_path):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th18_games as G18
    import th18_read as R18

    # 1. Verify skewed prior P_TYPE
    assert G18.P_TYPE == (0.55, 0.25, 0.14, 0.06)
    assert abs(sum(G18.P_TYPE) - 1.0) <= 1e-12

    # Find first passing trial seed in 982,900-982,999
    seed = TRIAL_SEED
    while True:
        meta = G18.analyze_game(STAGES, seed)
        if G18.passes_screen(meta):
            break
        seed += 1
        assert seed <= 982999, "No passing skewed trial seed found in 982,900-982,999"

    assert meta["nodes"] == 785
    assert meta["NI"] == 64
    assert meta["L"] == 400
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert abs(meta["low"] - (-1.0)) <= 1e-12
    assert abs(meta["high"] - 1.0) <= 1e-12
    assert meta["rot"] >= 1
    assert meta["free0"] == 0 and meta["free1"] == 0
    assert meta["reach_last"] >= 0.10

    g_th = G18.build_th_game(STAGES, seed)
    t29_dict = G18.build_t29_dict(STAGES, seed)
    assert abs((max(t29_dict["value"]) - min(t29_dict["value"])) - 2.0) <= 1e-12

    # Verify chance weights match P_TYPE[t0] * P_TYPE[t1] (25 leaves per (t0, t1) pair at stages=8)
    leaves_per_pair = 3 * STAGES + 1
    assert leaves_per_pair * 16 == 400
    for idx_pair, (t0, t1) in enumerate((a, b) for a in range(4) for b in range(4)):
        exp_p = G18.P_TYPE[t0] * G18.P_TYPE[t1]
        got_slice = t29_dict["chance"][idx_pair * leaves_per_pair : (idx_pair + 1) * leaves_per_pair]
        assert all(abs(c - exp_p) <= 1e-15 for c in got_slice), f"chance mismatch at ({t0},{t1})"
    assert abs(t29_dict["chance"][0] - 0.55 * 0.55) <= 1e-15
    assert abs(t29_dict["chance"][-1] - 0.06 * 0.06) <= 1e-15

    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # 2. Verify NashConv parity payloads AND exact per-type cond_expl(t) decomposition on uniform, NE, random
    rng = random.Random(982999)
    policies_to_check = []
    unif = g_th.uniform()
    for nm, sig in (("uniform", unif), ("exact_ne", sol.sigma)):
        ce = G18.cond_expl_by_type(g_th, sig, p_type=G18.P_TYPE)
        assert ce["decomp_err"] <= 1e-12
        assert all(v >= -1e-15 for v in ce["cond_expl"])
        if nm == "exact_ne":
            assert all(abs(v) <= 1e-12 for v in ce["cond_expl"])
        t29_pol = G18.map_th_sigma_to_t29(g_th, sig)
        # Round-trip mapping check
        sig_rt = G18.map_t29_to_th_sigma(g_th, t29_pol)
        for p in (0, 1):
            assert float(np.max(np.abs(sig_rt[p] - sig[p]))) <= 1e-15
        policies_to_check.append((nm, t29_pol, ce["nash_conv"]))

    for r_idx in range(5):
        sig = [np.ones(side.n) for side in g_th.side]
        for p, side in enumerate(g_th.side):
            for i in range(side.m):
                q = rng.uniform(0.05, 0.95)
                s0 = side.start[i]
                sig[p][s0] = q
                sig[p][s0 + 1] = 1.0 - q
        ce = G18.cond_expl_by_type(g_th, sig, p_type=G18.P_TYPE)
        assert ce["decomp_err"] <= 1e-12
        assert all(v >= -1e-15 for v in ce["cond_expl"])
        policies_to_check.append((f"rand_{r_idx}", G18.map_th_sigma_to_t29(g_th, sig), ce["nash_conv"]))

    # 3. Verify dropped_1e3 & dropped_1e2 on LP policy (0.0) and synthetic perturbed policies
    dm_ne = G18.dropped_metrics(g_th, sol, sol.sigma, sigma_thresh=0.02)
    assert dm_ne["n_lp_used"] >= 10
    assert dm_ne["dropped_1e3"] == 0.0 and dm_ne["dropped_1e2"] == 0.0

    # Collect LP-used actions and perturb exact counts: 2 actions -> 1e-4 (<1e-3 & <1e-2), 3 actions -> 5e-3 (<1e-2 only)
    used_locs = []
    for p in (0, 1):
        side = g_th.side[p]
        r_opp = g_th.reach(p, sol.x)
        for i in range(side.m):
            if sol.x[p][side.parent[i]] > 0.0 and r_opp[i] > 0.0:
                s0 = int(side.start[i])
                for a in range(int(side.count[i])):
                    if float(sol.sigma[p][s0 + a]) > 0.02:
                        used_locs.append((p, i, s0, a))
    assert len(used_locs) == dm_ne["n_lp_used"]
    # Pick 5 distinct infosets so setting one action doesn't affect another picked LP-used action
    picked = []
    seen_is = set()
    for loc in used_locs:
        if (loc[0], loc[1]) not in seen_is:
            seen_is.add((loc[0], loc[1]))
            picked.append(loc)
        if len(picked) == 5:
            break
    assert len(picked) == 5
    synth = [v.copy() for v in sol.sigma]
    for k_idx, (p, _i, s0, a) in enumerate(picked):
        val = 1e-4 if k_idx < 2 else 5e-3
        other = 1 - a
        synth[p][s0 + a] = val
        synth[p][s0 + other] = 1.0 - val
    dm_syn = G18.dropped_metrics(g_th, sol, synth, sigma_thresh=0.02)
    assert dm_syn["n_dropped_1e3"] == 2, f"expected 2 dropped_1e3, got {dm_syn['n_dropped_1e3']}"
    assert dm_syn["n_dropped_1e2"] == 5, f"expected 5 dropped_1e2, got {dm_syn['n_dropped_1e2']}"
    assert abs(dm_syn["dropped_1e3"] - 2.0 / dm_ne["n_lp_used"]) <= 1e-15
    assert abs(dm_syn["dropped_1e2"] - 5.0 / dm_ne["n_lp_used"]) <= 1e-15

    # 4. Checkpoint windows: exact 8 (w300) and 17 (w600) checkpoints
    assert R18.W300_CKPTS == (245, 252, 259, 266, 273, 280, 287, 294)
    assert len(R18.W300_CKPTS) == 8
    assert R18.W600_CKPTS[0] == 483 and R18.W600_CKPTS[-1] == 595
    assert len(R18.W600_CKPTS) == 17
    assert all(t % 7 == 0 and 480 < t <= 600 for t in R18.W600_CKPTS)

    # 5. Exact df=7 paired t-CI check
    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.50, 0.60, 0.55, 0.45, 0.52, 0.58, 0.48, 0.50])
    y = np.zeros(8)
    ci = R18.paired_log_ratio_ci(x, y)
    assert ci["n"] == 8 and ci["df"] == 7
    assert abs(ci["t_crit"] - 2.3646242515927844) < 1e-12
    mean_d = float(np.mean(x))
    se_d = float(np.std(x, ddof=1)) / math.sqrt(8)
    assert abs(ci["ratio"] - math.exp(mean_d)) < 1e-12
    assert abs(ci["ci_lo"] - math.exp(mean_d - expected_t7 * se_d)) < 1e-12
    assert abs(ci["ci_hi"] - math.exp(mean_d + expected_t7 * se_d)) < 1e-12
    assert ci["wins"] == 8

    # 6. Verdict logic tests across EVERY branch of M1, M2, M3
    assert R18.verdict_m1(dict(ci_lo=0.40, ci_hi=0.84)) == "SHARE HELPS / F31 RECOVERS"
    assert R18.verdict_m1(dict(ci_lo=0.80, ci_hi=0.86)) == "UNDECIDED"
    assert R18.verdict_m1(dict(ci_lo=1.05, ci_hi=1.80)) == "UNDECIDED"
    assert R18.verdict_m1(dict(ci_lo=1.16, ci_hi=2.10)) == "SHARE STILL HURTS / FLOOR"

    for vfn in (R18.verdict_m2, R18.verdict_m3):
        assert vfn(dict(ci_lo=0.50, ci_hi=0.84)) == "STRONG PULL HELPS"
        assert vfn(dict(ci_lo=0.70, ci_hi=0.86)) == "UNDECIDED"
        assert vfn(dict(ci_lo=1.05, ci_hi=1.50)) == "UNDECIDED"
        assert vfn(dict(ci_lo=1.16, ci_hi=2.50)) == "WEAK PULL STILL WINS"

    payload = dict(
        stages=STAGES,
        seed=seed,
        t29_dict=t29_dict,
        policies=[dict(name=nm, pol=pol, expected_nc=float(nc)) for nm, pol, nc in policies_to_check],
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, P_TYPE={G18.P_TYPE}, nodes=785, NI=64, L=400, range==2.0, "
        f"LP NE<=1e-12, cond_expl decomp<=1e-12, dropped_1e3/1e2 exact (n_used={dm_ne['n_lp_used']}), "
        f"w300=8 & w600=17 ckpts, df=7 t-CI & M1/M2/M3 verdicts"
    )


def run_torch_checks(payload_path, learned_out_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th18_run as R18

    torch.set_num_threads(1)
    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"ladder_s{case['stages']}_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. Exact range == 2.0 and NashConv parity <= 1e-12 under skewed P_TYPE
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

        # 2. Verify all 4 ARMS at games=128 (8 games/minibatch) & share=0.0 finiteness across ref copies
        assert len(R18.ARMS) == 4
        assert [a["name"] for a in R18.ARMS] == ["weak_s0", "strong_s0", "weak_s05", "strong_s05"]
        assert all(abs(a["lam"] - 0.95) <= 1e-12 for a in R18.ARMS)
        assert R18.DEFAULT_GAMES_PER_PASS == 128
        assert R18.DEFAULT_PASSES == 600
        assert R18.DEFAULT_TEST_SEEDS == (982001, 982002)

        passes = 14
        marks = {7, 14}
        _, _, _, ex_w = T.run(g_t29, alpha=0.045, every=5, passes=passes, keep=marks)
        _, _, _, ex_s = T.run(g_t29, alpha=0.10, every=5, passes=passes, keep=marks)
        mixed_w = T.mixed_infosets(g_t29, ex_w[14])
        mixed_s = T.mixed_infosets(g_t29, ex_s[14])

        pols = {}
        learned_export = []
        for arm in R18.ARMS:
            arm_test = dict(arm, every=5)
            opts = R18.make_options(arm_test, games_per_pass=128)
            assert opts["games"] == 128
            assert abs(opts["share"] - arm["share"]) <= 1e-12
            assert abs(opts["alpha"] - arm["alpha"]) <= 1e-12
            ex = ex_w if arm["alpha"] == 0.045 else ex_s
            mx = mixed_w if arm["alpha"] == 0.045 else mixed_s
            rows, pol, _ = R18.run_arm_with_lambda(
                L.Game(str(jpath)), [982991], passes, opts, arm["lam"], ex, mx
            )
            assert len(rows) == 2
            assert torch.isfinite(pol).all().item()
            for r in rows:
                for val in (r[2], r[7], r[8], r[9]):
                    assert math.isfinite(float(val))
            pols[arm["name"]] = (rows, pol)
            learned_export.append(
                dict(
                    arm=arm["name"],
                    pol=pol[0].detach().cpu().double().tolist(),
                    t29_nc=float(rows[-1][2]),
                )
            )

        # Confirm share=0.0 differs from share=0.05
        diff_s = float((pols["strong_s0"][1] - pols["strong_s05"][1]).abs().max().item())
        assert diff_s > 1e-5, f"strong_s0 and strong_s05 did not differ: {diff_s}"

        # 3. Verify L.LAMBDA=0.95 is applied and restored cleanly at games=128
        old_lam = L.LAMBDA
        opts_w0 = R18.make_options(dict(R18.ARMS[0], every=5), games_per_pass=128)
        rows0, pol0, _ = R18.run_arm_with_lambda(
            L.Game(str(jpath)), [982991], passes, opts_w0, 0.0, ex_w, mixed_w
        )
        rows95, pol95, _ = R18.run_arm_with_lambda(
            L.Game(str(jpath)), [982991], passes, opts_w0, 0.95, ex_w, mixed_w
        )
        assert L.LAMBDA == old_lam, "L.LAMBDA was not restored"
        lam_pol_diff = float((pol95 - pol0).abs().max().item())
        lam_nc_diff = abs(rows95[-1][2] - rows0[-1][2])
        assert lam_pol_diff > 1e-4, f"L.LAMBDA=0.95 vs 0.0 did not diverge: {lam_pol_diff}"
        assert lam_nc_diff > 1e-5, f"L.LAMBDA=0.95 vs 0.0 NashConv did not diverge: {lam_nc_diff}"

        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")
        print(
            f"[PASS] torch checks: skewed NashConv parity <= 1e-12, games=128 + share=0.0 finite "
            f"(max|pol_s0-pol_s05|={diff_s:.3e}), L.LAMBDA=0.95 live "
            f"(max|pol95-pol0|={lam_pol_diff:.3e}, |nc95-nc0|={lam_nc_diff:.3e})"
        )


def run_post_learned_checks(payload_path, learned_path):
    """Verify exact cond_expl(t) decomposition and NashConv parity <= 1e-12 on live learned policies."""
    import th_games as G
    import th18_games as G18

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G18.build_th_game(case["stages"], case["seed"], p_type=G18.P_TYPE)
    sol = G.solve(g_th, inner=True)

    max_par = 0.0
    max_dec = 0.0
    for item in learned:
        sig = G18.map_t29_to_th_sigma(g_th, item["pol"], stages=case["stages"])
        ce = G18.cond_expl_by_type(g_th, sig, p_type=G18.P_TYPE)
        dm = G18.dropped_metrics(g_th, sol, sig, sigma_thresh=0.02)
        par = abs(ce["nash_conv"] - item["t29_nc"])
        max_par = max(max_par, par)
        max_dec = max(max_dec, ce["decomp_err"])
        assert par <= 1e-12, f"Learned policy parity mismatch on {item['arm']}: {par:.3e}"
        assert ce["decomp_err"] <= 1e-12
        assert all(v >= -1e-15 for v in ce["cond_expl"])
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned policy checks: 4 live learned policies verified "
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
            payload = str(Path(td) / "th18_test_payload.json")
            learned = str(Path(td) / "th18_learned_policies.json")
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
        print("[ALL T18 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
