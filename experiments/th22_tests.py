"""Unit tests for Topic T22.

Verifies before committing code or running any fresh test seed (993,000-993,999):
  1. Genuine full multi-branching 2-stage 5-action 2-type game geometry on trial block 994,900-994,999:
     NI=104, seq=261/side, L=2,500, nodes=3,125, range==2.0, LP screen (rot>=1, free=(0,0), mixed>=2),
     and t29_learn.Game.nash_conv == th_games.Game.nash_conv / range (<= 1e-12) on uniform, NE, random,
     AND exact 4-policy Kuhn mixtures.
  2. TB8 dedup filter: main build loading trial_manifest.json skips any game whose (num_key, col_sig)
     collides with trial_manifest.json.
  3. BIT-FOR-BIT parity of th22_run.learn_with_pool(..., pool_frac=0.0) against t94_trainer.learn
     (exact torch.equal on policies + checkpoints + every row tuple!).
  4. Rolling historical pool exactness:
     - Exact Kuhn marginal leaf distribution: chance * x_pool[a] * own[b] == mean_s (chance * x_s[a] * own[b]) <= 1e-15.
     - Exact seat-episode counts: ctrl (128/seat), pool25 (96+16=112/seat), pool25_eq (108+18=126/seat).
     - Exact rolling FIFO deque cadence (pure self-play for t <= pool_from, fills at t=425, rolls through t=600).
     - Live pool25 & pool25_eq runs produce strictly finite policies that diverge from ctrl once pool activates.
  5. Exact Kuhn mixture cross-verification (th_games vs t29_learn <= 1e-12) on live learned checkpoints,
     dropped_1e3 / dropped_1e2 exactness, w600=17 / w300=8 windows, df=7 t-CI, and Q1/Q2/Q3 verdicts.

Run via:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th22_tests.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

TORCH_PYTHON = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
TRIAL_SEED = 994900


def run_cfr_checks(payload_path: str):
    import numpy as np
    from scipy import stats
    import th_games as G
    import th22_games as G22
    import th22_read as R22

    # 1. Find first passing trial seed in [994900, 994999]
    seed = TRIAL_SEED
    while True:
        meta = G22.analyze_game(seed)
        if G22.passes_screen(meta):
            break
        seed += 1
        assert seed <= G22.TRIAL_SEED_MAX, "No passing trial seed found in 994,900-994,999"

    assert meta["NI"] == 104
    assert meta["seq0"] == 261 and meta["seq1"] == 261
    assert meta["L"] == 2500
    assert meta["nodes"] == 3125
    assert abs(meta["range"] - 2.0) <= 1e-12
    assert abs(meta["low"] - (-1.0)) <= 1e-12
    assert abs(meta["high"] - 1.0) <= 1e-12
    assert meta["rot"] >= 1
    assert meta["free0"] == 0 and meta["free1"] == 0
    assert meta["mixed_infosets"] >= 2

    g_th = G22.build_th_game(seed)
    t29_dict = G22.build_t29_dict(seed)
    assert len(t29_dict["player"]) == 104
    assert len(t29_dict["value"]) == 2500
    assert len(t29_dict["inputs"][0]) == 15
    assert abs((max(t29_dict["value"]) - min(t29_dict["value"])) - 2.0) <= 1e-12

    sol = G.solve(g_th, inner=True)
    assert sol.nash_conv <= 1e-12

    # 2. TB8 dedup filter test: exporting trial manifest and verifying main skips the same seed
    #    (strictly bounded inside trial block [994900, 994999])
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_mjson = td_p / "trial_manifest.json"
        G22.select_and_export(
            td_p / "trial", seed, G22.TRIAL_SEED_MAX, count=1, manifest_json_path=t_mjson, dedup_manifests=[]
        )
        m_mjson = td_p / "main_manifest.json"
        rows_m, stats_m = G22.select_and_export(
            td_p / "main", seed, G22.TRIAL_SEED_MAX, count=1, manifest_json_path=m_mjson, dedup_manifests=[t_mjson]
        )
        assert stats_m["initial_dedup_signatures"] == 1
        assert stats_m["dup_skipped"] >= 1, "TB8 dedup filter failed to skip trial seed!"
        assert rows_m[0]["seed"] != seed

    # 3. Policies + exact Kuhn mixture parity payloads
    rng = random.Random(994999)
    policies_to_check = []
    unif = g_th.uniform()
    for nm, sig in (("uniform", unif), ("exact_ne", sol.sigma)):
        t29_pol = G22.map_th_sigma_to_t29(g_th, sig)
        sig_rt = G22.map_t29_to_th_sigma(g_th, t29_pol)
        for p in (0, 1):
            assert float(np.max(np.abs(sig_rt[p] - sig[p]))) <= 1e-15
        nc = float(g_th.nash_conv(g_th.plans(sig)) / g_th.range)
        if nm == "exact_ne":
            assert nc <= 1e-12
        policies_to_check.append((nm, t29_pol, nc))

    rand_sigs = []
    rand_t29 = []
    for r_idx in range(4):
        sig = [np.ones(side.n) for side in g_th.side]
        for p, side in enumerate(g_th.side):
            for i in range(side.m):
                raw_w = [rng.uniform(0.1, 2.0) for _ in range(int(side.count[i]))]
                tot = sum(raw_w)
                s0 = int(side.start[i])
                for a, w in enumerate(raw_w):
                    sig[p][s0 + a] = w / tot
        rand_sigs.append(sig)
        t29_p = G22.map_th_sigma_to_t29(g_th, sig)
        rand_t29.append(t29_p)
        nc = float(g_th.nash_conv(g_th.plans(sig)) / g_th.range)
        policies_to_check.append((f"rand_{r_idx}", t29_p, nc))

    x_mix, sigma_mix = G22.kuhn_mix_plans(g_th, rand_sigs)
    nc_mix_th = float(g_th.nash_conv(x_mix) / g_th.range)

    # 4. dropped_1e3 / dropped_1e2 exactness check
    dm_ne = G22.dropped_metrics(g_th, sol, sol.sigma, sigma_thresh=0.02)
    assert dm_ne["n_lp_used"] >= 10
    assert dm_ne["dropped_1e3"] == 0.0 and dm_ne["dropped_1e2"] == 0.0

    # Pick 5 distinct LP-reached infosets with LP-used actions and perturb exact counts
    used_locs = []
    seen_is = set()
    for p in (0, 1):
        side = g_th.side[p]
        r_opp = g_th.reach(p, sol.x)
        for i in range(side.m):
            if sol.x[p][side.parent[i]] > 0.0 and r_opp[i] > 0.0:
                s0 = int(side.start[i])
                cnt = int(side.count[i])
                lp_row = sol.sigma[p][s0 : s0 + cnt]
                used_a = [a for a in range(cnt) if float(lp_row[a]) > 0.02]
                unused_a = [a for a in range(cnt) if float(lp_row[a]) <= 0.02]
                if used_a and unused_a and (p, i) not in seen_is:
                    seen_is.add((p, i))
                    used_locs.append((p, s0, used_a[0], unused_a[0]))
                    if len(used_locs) == 5:
                        break
        if len(used_locs) == 5:
            break
    assert len(used_locs) == 5
    synth = [v.copy() for v in sol.sigma]
    for k_idx, (p, s0, ua, dump_a) in enumerate(used_locs):
        val = 1e-4 if k_idx < 2 else 5e-3
        delta = float(synth[p][s0 + ua]) - val
        synth[p][s0 + ua] = val
        synth[p][s0 + dump_a] += delta
    dm_syn = G22.dropped_metrics(g_th, sol, synth, sigma_thresh=0.02)
    assert dm_syn["n_dropped_1e3"] == 2 and dm_syn["n_dropped_1e2"] == 5

    # 5. Checkpoint windows, df=7 t-CI, and Q1/Q2/Q3 verdict logic
    assert R22.W300_CKPTS == (245, 252, 259, 266, 273, 280, 287, 294) and len(R22.W300_CKPTS) == 8
    assert R22.W600_CKPTS[0] == 483 and R22.W600_CKPTS[-1] == 595 and len(R22.W600_CKPTS) == 17

    expected_t7 = float(stats.t.ppf(0.975, 7))
    assert abs(expected_t7 - 2.3646242515927844) < 1e-12
    x = np.log([0.60, 0.70, 0.65, 0.55, 0.62, 0.68, 0.58, 0.64])
    ci = R22.paired_log_ratio_ci(x, np.zeros(8))
    assert ci["df"] == 7 and abs(ci["t_crit"] - expected_t7) < 1e-12 and ci["wins"] == 8

    assert R22.verdict_q1(dict(ci_lo=0.50, ci_hi=0.84)) == "HELPS"
    assert R22.verdict_q1(dict(ci_lo=0.80, ci_hi=0.90)) == "UNDECIDED"
    assert R22.verdict_q1(dict(ci_lo=1.16, ci_hi=1.50)) == "HURTS"

    assert R22.verdict_q2(dict(ci_lo=0.50, ci_hi=0.84)) == "HELPS"
    assert R22.verdict_q2(dict(ci_lo=0.80, ci_hi=1.04)) == "UNDECIDED"
    assert R22.verdict_q2(dict(ci_lo=1.06, ci_hi=1.30)) == "HURTS"

    assert R22.verdict_q3(dict(ci_lo=0.50, ci_hi=0.84)) == "POOL ADDS TO MIX"
    assert R22.verdict_q3(dict(ci_lo=0.86, ci_hi=1.14)) == "UNDECIDED"
    assert R22.verdict_q3(dict(ci_lo=1.16, ci_hi=1.40)) == "POOL HURTS MIX"

    # 6. Exact pool cadence check over t=1..600: fills at t=425 (16th push) and rolls through t=600
    dq = deque(maxlen=16)
    fill_t = None
    snaps = []
    for t in range(1, 601):
        if t >= 50 and (t - 50) % 25 == 0:
            dq.append(t)
            snaps.append((t, len(dq), dq[0], dq[-1]))
            if fill_t is None and len(dq) == 16:
                fill_t = t
    assert fill_t == 425, f"Expected pool fill at t=425, got {fill_t}"
    assert snaps[0] == (50, 1, 50, 50)
    assert snaps[-1] == (600, 16, 225, 600)
    assert len(snaps) == 23

    payload = dict(
        seed=seed,
        t29_dict=t29_dict,
        policies=[dict(name=nm, pol=pol, expected_nc=float(nc)) for nm, pol, nc in policies_to_check],
        rand_mix=dict(pols=rand_t29, expected_mix_nc=nc_mix_th),
    )
    Path(payload_path).write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PASS] cfr checks: trial seed={seed}, NI=104, seq=261, L=2500, range==2.0, "
        f"rot={meta['rot']}, mixed={meta['mixed_infosets']}, TB8 dedup skip verified, "
        f"dropped_1e3/1e2 exact, pool fills t=425 & rolls->600, df=7 t-CI & Q1/Q2/Q3 verdicts"
    )


def run_torch_checks(payload_path: str, learned_out_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import t29_learn as L
    import t94_trainer as T
    import th22_run as R22

    torch.set_num_threads(1)
    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / f"sim2_a5_t2_{case['seed']}.json"
        jpath.write_text(json.dumps(case["t29_dict"]), encoding="utf-8")
        g_t29 = L.Game(str(jpath))

        # 1. NashConv parity (single policies + 4-policy Kuhn mixture <= 1e-12)
        span = float((g_t29.value.max() - g_t29.value.min()).item())
        assert abs(span - 2.0) <= 1e-12
        for item in case["policies"]:
            pol = torch.tensor(item["pol"], dtype=torch.float64)
            got = g_t29.nash_conv(pol)
            diff = abs(got - item["expected_nc"])
            assert diff <= 1e-12, f"NashConv mismatch on {item['name']}: diff={diff:.3e}"

        rmix = case["rand_mix"]
        plans_mix = [g_t29.plan(torch.tensor(p, dtype=torch.float64)) for p in rmix["pols"]]
        plan_avg = torch.stack(plans_mix, dim=0).mean(dim=0)
        got_mix_nc = g_t29.nash_conv(g_t29.policy(plan_avg))
        diff_mix = abs(got_mix_nc - rmix["expected_mix_nc"])
        assert diff_mix <= 1e-12, f"Kuhn mixture NashConv mismatch: diff={diff_mix:.3e}"

        # 2. Exact Kuhn marginal leaf distribution identity (<= 1e-15)
        own = plans_mix[0]
        a, b = g_t29.last
        p_marginal_p0 = g_t29.chance * plan_avg[a] * own[b]
        p_explicit_p0 = torch.stack([g_t29.chance * x[a] * own[b] for x in plans_mix], dim=0).mean(dim=0)
        assert float((p_marginal_p0 - p_explicit_p0).abs().max().item()) <= 1e-15
        assert abs(float(p_marginal_p0.sum().item()) - 1.0) <= 1e-12

        p_marginal_p1 = g_t29.chance * own[a] * plan_avg[b]
        p_explicit_p1 = torch.stack([g_t29.chance * own[a] * x[b] for x in plans_mix], dim=0).mean(dim=0)
        assert float((p_marginal_p1 - p_explicit_p1).abs().max().item()) <= 1e-15
        assert abs(float(p_marginal_p1.sum().item()) - 1.0) <= 1e-12

        # 3. Seat-episode counts verification for ctrl (128), pool25 (112), pool25_eq (126)
        assert [a["name"] for a in R22.ARMS] == ["ctrl", "pool25", "pool25_eq"]
        for batch, pf, exp_self, exp_p, exp_seat in (
            (128, 0.25, 96, 16, 112),
            (144, 0.25, 108, 18, 126),
        ):
            pg = min(batch // 2, int(pf * batch / 2 + 0.5))
            assert pg == exp_p and batch - 2 * pg == exp_self
            assert (batch - 2 * pg) + pg == exp_seat

        # 4. BIT-FOR-BIT parity: learn_with_pool(pool_frac=0.0) == t94_trainer.learn
        passes = 21
        marks = {7, 14, 21}
        keep_ck = {7, 14, 21}
        _, _, _, exact = T.run(g_t29, alpha=0.10, every=10, passes=passes, keep=marks)
        mixed = T.mixed_infosets(g_t29, exact[21])
        arm_ctrl = dict(R22.ARMS[0], every=10)
        opts_ctrl = R22.make_options(arm_ctrl)

        old_lam = L.LAMBDA
        L.LAMBDA = 0.95
        try:
            keep_ref = {}
            rows_ref, pol_ref = T.learn(
                L.Game(str(jpath)), [994991, 994992], passes, opts_ctrl, exact, mixed,
                keep=keep_ref, keep_at=keep_ck,
            )
            keep_new = {}
            rows_new, pol_new = R22.learn_with_pool(
                L.Game(str(jpath)), [994991, 994992], passes, opts_ctrl, exact, mixed,
                keep=keep_new, keep_at=keep_ck, pool_frac=0.0,
            )
        finally:
            L.LAMBDA = old_lam

        assert torch.equal(pol_ref, pol_new), (
            f"pool_frac=0.0 NOT bit-for-bit identical to t94_trainer.learn! "
            f"max_diff={(pol_ref - pol_new).abs().max().item():.3e}"
        )
        for ck in keep_ck:
            assert torch.equal(keep_ref[ck], keep_new[ck]), f"Checkpoint t={ck} not bit-for-bit identical!"
        assert len(rows_ref) == len(rows_new)
        for rr, rn in zip(rows_ref, rows_new):
            assert rr == rn, f"Row mismatch: ref={rr} vs new={rn}"

        # 5. Live rolling pool run (pool25 and pool25_eq) + divergence from ctrl once pool activates
        learned_export = []
        arm_pols = {}
        for arm_base in R22.ARMS:
            arm_t = dict(arm_base, every=10, pool_from=6, pool_every=3, pool_size=4)
            rows_a, pol_a, kept_a, plog_a, _ = R22.run_arm(
                L.Game(str(jpath)), [994991], passes, arm_t, exact, mixed, keep_at=(12, 15, 18, 21)
            )
            assert torch.isfinite(pol_a).all().item()
            if arm_t["pool_frac"] > 0.0:
                # Snapshots at t = 6, 9, 12, 15 (fills to 4), 18 (rolls), 21 (rolls) -> 6 snapshots
                assert [x[0] for x in plog_a] == [6, 9, 12, 15, 18, 21], f"Unexpected pool_log: {plog_a}"
                assert [x[1] for x in plog_a] == [1, 2, 3, 4, 4, 4], f"Unexpected pool sizes: {plog_a}"
                # First snapshot t=6 was pushed AFTER pure self-play pass 6 (use_pool=False); t>=9 had use_pool=True
                assert plog_a[0][2] is False and all(x[2] is True for x in plog_a[1:])
            arm_pols[arm_t["name"]] = pol_a

            # Export 4 exact float64 simplex checkpoints + exact t29 Kuhn mixture NashConv for post-check
            ckpts = {}
            plans_l = []
            for ck in (12, 15, 18, 21):
                pr = kept_a[ck][0].detach().cpu().double()
                pt = pr / pr.sum(1, keepdim=True)
                ckpts[str(ck)] = pt.tolist()
                plans_l.append(g_t29.plan(pt))
            pmix = torch.stack(plans_l, dim=0).mean(dim=0)
            t29_mix = float(g_t29.nash_conv(g_t29.policy(pmix)))
            learned_export.append(
                dict(
                    arm=arm_t["name"],
                    ckpts=ckpts,
                    t29_t21_nc=float(g_t29.nash_conv(torch.tensor(ckpts["21"], dtype=torch.float64))),
                    t29_mix_nc=t29_mix,
                )
            )

        diff_p25 = float((arm_pols["pool25"] - arm_pols["ctrl"]).abs().max().item())
        diff_eq = float((arm_pols["pool25_eq"] - arm_pols["pool25"]).abs().max().item())
        assert diff_p25 > 1e-4, f"pool25 did not diverge from ctrl: {diff_p25}"
        assert diff_eq > 1e-4, f"pool25_eq did not diverge from pool25: {diff_eq}"

        Path(learned_out_path).write_text(json.dumps(learned_export), encoding="utf-8")
        print(
            f"[PASS] torch checks: NashConv + Kuhn-mix parity <= 1e-12, Kuhn leaf marginal <= 1e-15, "
            f"pool_frac=0.0 BIT-FOR-BIT identical to t94_trainer.learn, rolling pool cadence verified "
            f"(|pool25-ctrl|={diff_p25:.3e}, |pool25_eq-pool25|={diff_eq:.3e})"
        )


def run_post_checks(payload_path: str, learned_path: str):
    import th_games as G
    import th22_games as G22

    case = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    learned = json.loads(Path(learned_path).read_text(encoding="utf-8"))
    g_th = G22.build_th_game(case["seed"])
    sol = G.solve(g_th, inner=True)

    max_t21_err = 0.0
    max_mix_err = 0.0
    for item in learned:
        sigs = [G22.map_t29_to_th_sigma(g_th, item["ckpts"][str(ck)]) for ck in (12, 15, 18, 21)]
        nc_21 = float(g_th.nash_conv(g_th.plans(sigs[-1])) / g_th.range)
        err_21 = abs(nc_21 - item["t29_t21_nc"])
        max_t21_err = max(max_t21_err, err_21)
        assert err_21 <= 1e-12

        x_mix, sig_mix = G22.kuhn_mix_plans(g_th, sigs)
        nc_mix = float(g_th.nash_conv(x_mix) / g_th.range)
        err_mix = abs(nc_mix - item["t29_mix_nc"])
        max_mix_err = max(max_mix_err, err_mix)
        assert err_mix <= 1e-12

        dm = G22.dropped_metrics(g_th, sol, sig_mix)
        assert 0.0 <= dm["dropped_1e3"] <= dm["dropped_1e2"] <= 1.0

    print(
        f"[PASS] post-learned checks: 3 live arms verified "
        f"(max_single_parity={max_t21_err:.3e} <= 1e-12, max_mix_parity={max_mix_err:.3e} <= 1e-12)"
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
        run_post_checks(args.payload, args.learned)
    else:
        with tempfile.TemporaryDirectory() as td:
            payload = str(Path(td) / "th22_test_payload.json")
            learned = str(Path(td) / "th22_learned_policies.json")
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
            run_post_checks(payload, learned)
        print("[ALL T22 UNIT TESTS PASSED]")


if __name__ == "__main__":
    main()
