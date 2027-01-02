"""Unit tests for Topic T60 (Out-of-Family Validation of ref_ema99 x odd=0.10
on 2-Round Betting Thin Poker signal).

Verifies before any main sweep:
  1. Exhaustive R1-R6 partition over all 27 triples of (S1, S2, S3).
  2. Exact shape (1160, 1160, 3, 5580), range=2.0, nc_unif > 0.05, table: Some(,
     and nuts_count > 0 assertions on the trial signal JSON.
  3. Independent float64 numpy nash_conv parity vs t29_learn.Game.nash_conv (<= 1e-14).
  4. 5-pass smoke test of all 4 arms (including odd:0.10 with noise:1, noisy:all, touch:0)
     via unmodified t94_trainer.learn with avg_from=2 verifying keep and kept_avg.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th60_tests.py --game-json PATH
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import torch
import t29_learn as L
import th60_run as R60

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("HELPS", "HURTS", "UNDECIDED")
    for s1, s2, s3 in itertools.product(vals, repeat=3):
        out = R60.map_combined_outcome(s1, s2, s3)
        row = out["row"]
        assert row in ("R1", "R2", "R3a", "R3b", "R4", "R5", "R6")
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 27
    assert counts == {"R1": 3, "R2": 1, "R3a": 2, "R3b": 3, "R4": 9, "R5": 8, "R6": 1}, counts
    # Spot checks
    assert R60.map_combined_outcome("HELPS", "HELPS", "UNDECIDED")["row"] == "R1"
    assert R60.map_combined_outcome("HELPS", "UNDECIDED", "HELPS")["row"] == "R1"
    assert R60.map_combined_outcome("HELPS", "HELPS", "HELPS")["row"] == "R1"
    assert R60.map_combined_outcome("HELPS", "UNDECIDED", "UNDECIDED")["row"] == "R2"
    assert R60.map_combined_outcome("HELPS", "HELPS", "HURTS")["row"] == "R3a"
    assert R60.map_combined_outcome("HELPS", "HURTS", "HELPS")["row"] == "R3a"
    assert R60.map_combined_outcome("HELPS", "HURTS", "UNDECIDED")["row"] == "R3b"
    assert R60.map_combined_outcome("HELPS", "UNDECIDED", "HURTS")["row"] == "R3b"
    assert R60.map_combined_outcome("HELPS", "HURTS", "HURTS")["row"] == "R3b"
    assert R60.map_combined_outcome("HURTS", "HELPS", "HELPS")["row"] == "R4"
    assert R60.map_combined_outcome("UNDECIDED", "HELPS", "UNDECIDED")["row"] == "R5"
    assert R60.map_combined_outcome("UNDECIDED", "UNDECIDED", "HURTS")["row"] == "R5"
    assert R60.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R6"
    print(f"[PASS] R1-R6 partition: 27/27 triples mapped, counts={dict(sorted(counts.items()))}", flush=True)


def test_shape_parity_and_nuts(game_json: str) -> None:
    game = L.Game(game_json)
    assert game.NI == R60.EXPECTED_NI, f"NI={game.NI}"
    assert game.A == R60.EXPECTED_A, f"A={game.A}"
    assert game.L == R60.EXPECTED_L, f"L={game.L}"
    v_range = float((game.value.max() - game.value.min()).item())
    assert abs(v_range - R60.EXPECTED_RANGE) < 1e-6, f"range={v_range}"

    policies = [game.legal.double() / game.legal.sum(1, keepdim=True)]
    torch.manual_seed(1239999)
    for _ in range(3):
        logits = torch.randn(game.NI, game.A, dtype=torch.float64)
        pol = torch.softmax(torch.where(game.legal, logits, -1e30), dim=1)
        policies.append(pol)

    t29_ncs = [float(game.nash_conv(p)) for p in policies]
    assert t29_ncs[0] > 0.05, f"nc_uniform={t29_ncs[0]} <= 0.05"
    payload = json.dumps([p.tolist() for p in policies])
    script = (
        f"import json, sys, numpy as np\n"
        f"sys.path.insert(0, r'{SCRIPT_DIR}')\n"
        f"import th60_run as R\n"
        f"import t71_views\n"
        f"raw_g = json.loads(open(r'{game_json}', encoding='utf-8').read())\n"
        f"rules, _ = t71_views.states(raw_g['game'], exe=R.FROZEN_VIEWS)\n"
        f"assert 'table: Some(' in rules, f'Missing table: Some( in rules: {{rules}}'\n"
        f"gd = R.load_game_np(r'{game_json}')\n"
        f"assert gd['NI'] == R.EXPECTED_NI\n"
        f"assert int(gd['choice_mask'].sum()) == R.EXPECTED_CHOICE_INFOSETS\n"
        f"assert gd['A'] == R.EXPECTED_A\n"
        f"assert gd['L'] == R.EXPECTED_L\n"
        f"assert abs((gd['value'].max() - gd['value'].min()) - R.EXPECTED_RANGE) < 1e-6\n"
        f"assert gd['nuts_count'] > 0, 'nuts_count == 0'\n"
        f"pols = json.loads(sys.stdin.read())\n"
        f"res = []\n"
        f"for p in pols:\n"
        f"    pa = np.asarray(p, dtype=np.float64)\n"
        f"    nc = R.np_nash_conv(gd, pa)\n"
        f"    diag = R.policy_choice_diagnostics(gd, pa)\n"
        f"    res.append(dict(nc=nc, nuts_fold_mean=diag['nuts_fold_mean'], nuts_fold_gt05=diag['nuts_fold_gt05']))\n"
        f"print(json.dumps(dict(nuts_count=gd['nuts_count'], table_seed=R._extract_table_seed(rules), res=res)))"
    )
    out = subprocess.run([CFR_LAB_PY, "-c", script], input=payload, text=True, capture_output=True, check=True)
    data = json.loads(out.stdout)

    max_nc_err = 0.0
    for idx, (ref_nc, item) in enumerate(zip(t29_ncs, data["res"])):
        nc_err = abs(item["nc"] - ref_nc)
        max_nc_err = max(max_nc_err, nc_err)
        assert nc_err <= 1e-14, f"pol {idx}: nc_err={nc_err:.3e} > 1e-14"
        assert 0.0 <= item["nuts_fold_mean"] <= 1.0
        assert 0.0 <= item["nuts_fold_gt05"] <= 1.0

    print(
        f"[PASS] Shape/range/table:Some/nuts + float64 parity: "
        f"NI={game.NI}, choice={R60.EXPECTED_CHOICE_INFOSETS}, A={game.A}, L={game.L}, "
        f"table_seed={data['table_seed']}, nc_unif={t29_ncs[0]:.6f}, nuts_count={data['nuts_count']}, "
        f"max_nc_err={max_nc_err:.3e}",
        flush=True,
    )


def test_smoke_all_4_arms(game_json: str) -> None:
    torch.set_num_threads(1)
    # Verify locked option dictionary for all 4 arms
    for arm in R60.ARMS:
        o = R60.make_arm_options(arm)
        assert o["kind"] == "net" and o["width"] == 64 and o["games"] == 49880
        assert o["noise"] == 1 and o["noisy"] == "all" and o["touch"] == 0
        assert abs(o["alpha"] - 0.10) < 1e-12
        assert o["share"] == 0.05 and o["rate"] == 0.001
        assert o["end"] == 0.1 and o["clip"] == 0.2 and o["norm"] == 1.0
        assert o["avg"] == 0.99 and o["avg_from"] == 200
        assert o["ref"] == arm["ref"] and o["every"] == arm["every"]
        assert abs(o["odd"] - arm["odd"]) < 1e-12
        if arm["ref"] == "ema":
            assert abs(o["decay"] - 0.99) < 1e-12

    # 5-pass smoke test of all 4 arms via unmodified t94_trainer.learn with avg_from=2
    seeds = [1239801, 1239802]
    for arm in R60.ARMS:
        rows, keep_nat, kavg_nat = R60.run_arm_native(
            game_json,
            arm,
            seeds,
            passes=5,
            share=0.05,
            avg=0.99,
            avg_from=2,
            keep_at=(3, 5),
            games=2000,
            end=0.1,
        )
        assert set(keep_nat.keys()) == {3, 5}, f"{arm['name']} missing raw ckpts: {keep_nat.keys()}"
        assert set(kavg_nat.keys()) == {3, 5}, f"{arm['name']} missing ema ckpts: {kavg_nat.keys()}"
        for ck in (3, 5):
            assert keep_nat[ck].shape == (2, R60.EXPECTED_NI, R60.EXPECTED_A)
            assert kavg_nat[ck].shape == (2, R60.EXPECTED_NI, R60.EXPECTED_A)
            assert torch.isfinite(keep_nat[ck]).all() and torch.isfinite(kavg_nat[ck]).all()
            assert float((keep_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
            assert float((kavg_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
        print(f"  [PASS] 5-pass smoke {arm['name']:14s} (odd={arm['odd']:.2f}, ckpts={sorted(keep_nat.keys())})", flush=True)
    print("[PASS] All 4 arms verified via unmodified t94_trainer.learn (avg_from=2)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-json", required=True)
    args = p.parse_args()
    test_r1_r6_partition()
    test_shape_parity_and_nuts(args.game_json)
    test_smoke_all_4_arms(args.game_json)
    print("[ALL T60 TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
