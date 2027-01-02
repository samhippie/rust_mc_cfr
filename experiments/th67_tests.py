"""Unit tests for Topic T67 (Breaking Thin Poker's Best-Pass Floor -- 16x Batch Size
games=4096 x Stronger Continuous Pull alpha=0.25 Under ref_ema99).

Verifies before any main sweep:
  1. Exhaustive, strictly disjoint R1-R6 partition (1+2+6+6+11+1=27) over all 27 triples of (B1, B2, B3).
  2. Exact shape (1160, 1160, 3, 5580), range=2.0, nc_unif > 0.05, table: Some(,
     and nuts_count == 210 assertions on the trial signal JSON.
  3. Independent float64 numpy nash_conv parity vs t29_learn.Game.nash_conv (<= 1e-14).
  4. 5-pass smoke test of all 4 arms (thin_256, batch_16x, strong_batch4x, strong_batch16x)
     via unmodified t94_trainer.learn with avg_from=2 verifying keep and kept_avg.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th67_tests.py --game-json PATH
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
import th67_run as R67

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("HELPS", "HURTS", "UNDECIDED")
    for b1, b2, b3 in itertools.product(vals, repeat=3):
        out = R67.map_combined_outcome(b1, b2, b3)
        row = out["row"]
        assert row in ("R1", "R2", "R3", "R4", "R5", "R6")
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 27
    # T67.md exact disjoint 27/27 partition counts: 1 + 2 + 6 + 6 + 11 + 1 = 27
    assert counts == {"R1": 1, "R2": 2, "R3": 6, "R4": 6, "R5": 11, "R6": 1}, counts

    # Spot checks
    assert R67.map_combined_outcome("HELPS", "HELPS", "HELPS")["row"] == "R1"
    assert R67.map_combined_outcome("HELPS", "UNDECIDED", "HELPS")["row"] == "R2"
    assert R67.map_combined_outcome("HELPS", "HURTS", "HELPS")["row"] == "R2"
    assert R67.map_combined_outcome("UNDECIDED", "HELPS", "HELPS")["row"] == "R3"
    assert R67.map_combined_outcome("UNDECIDED", "HELPS", "UNDECIDED")["row"] == "R3"
    assert R67.map_combined_outcome("HURTS", "UNDECIDED", "HELPS")["row"] == "R3"
    assert R67.map_combined_outcome("HELPS", "HELPS", "UNDECIDED")["row"] == "R4"
    assert R67.map_combined_outcome("HELPS", "HURTS", "HURTS")["row"] == "R4"
    assert R67.map_combined_outcome("HELPS", "UNDECIDED", "HURTS")["row"] == "R4"
    assert R67.map_combined_outcome("HURTS", "UNDECIDED", "UNDECIDED")["row"] == "R5"
    assert R67.map_combined_outcome("UNDECIDED", "HELPS", "HURTS")["row"] == "R5"
    assert R67.map_combined_outcome("UNDECIDED", "HURTS", "HELPS")["row"] == "R5"
    assert R67.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R6"
    print(f"[PASS] R1-R6 partition: 27/27 triples mapped, counts={dict(sorted(counts.items()))}", flush=True)


def test_shape_parity_and_nuts(game_json: str) -> None:
    game = L.Game(game_json)
    assert game.NI == R67.EXPECTED_NI, f"NI={game.NI}"
    assert game.A == R67.EXPECTED_A, f"A={game.A}"
    assert game.L == R67.EXPECTED_L, f"L={game.L}"
    v_range = float((game.value.max() - game.value.min()).item())
    assert abs(v_range - R67.EXPECTED_RANGE) < 1e-6, f"range={v_range}"

    policies = [game.legal.double() / game.legal.sum(1, keepdim=True)]
    torch.manual_seed(1249999)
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
        f"import th67_run as R\n"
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
        f"assert gd['nuts_count'] == R.EXPECTED_NUTS_COUNT, f'nuts_count={{gd[\"nuts_count\"]}} != {{R.EXPECTED_NUTS_COUNT}}'\n"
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
        f"NI={game.NI}, choice={R67.EXPECTED_CHOICE_INFOSETS}, A={game.A}, L={game.L}, "
        f"table_seed={data['table_seed']}, nc_unif={t29_ncs[0]:.6f}, nuts_count={data['nuts_count']}, "
        f"max_nc_err={max_nc_err:.3e}",
        flush=True,
    )


def test_smoke_all_4_arms(game_json: str) -> None:
    torch.set_num_threads(1)
    # Verify locked option dictionary for all 4 arms
    expected = {
        "thin_256": (256, 0.001, 0.10),
        "batch_16x": (4096, 0.001, 0.10),
        "strong_batch4x": (1024, 0.001, 0.25),
        "strong_batch16x": (4096, 0.001, 0.25),
    }
    assert set(R67.ARM_NAMES) == set(expected.keys())
    for arm in R67.ARMS:
        g_exp, lr_exp, a_exp = expected[arm["name"]]
        o = R67.make_arm_options(arm)
        assert o["kind"] == "net" and o["width"] == 64
        assert o["noise"] == 1 and o["noisy"] == "all" and o["touch"] == 0
        assert o["odd"] == 0.0
        assert o["games"] == g_exp
        assert abs(o["rate"] - lr_exp) < 1e-12
        assert abs(o["alpha"] - a_exp) < 1e-12
        assert o["share"] == 0.05
        assert o["end"] == 0.1 and o["clip"] == 0.2 and o["norm"] == 1.0
        assert o["avg"] == 0.99 and o["avg_from"] == 200
        assert o["ref"] == "ema" and o["every"] == 1
        assert abs(o["decay"] - 0.99) < 1e-12

    # 5-pass smoke test of all 4 arms via unmodified t94_trainer.learn with avg_from=2
    seeds = [1249801, 1249802]
    for arm in R67.ARMS:
        rows, keep_nat, kavg_nat = R67.run_arm_native(
            game_json,
            arm,
            seeds,
            passes=5,
            share=0.05,
            avg=0.99,
            avg_from=2,
            keep_at=(3, 5),
            end=0.1,
        )
        assert set(keep_nat.keys()) == {3, 5}, f"{arm['name']} missing raw ckpts: {keep_nat.keys()}"
        assert set(kavg_nat.keys()) == {3, 5}, f"{arm['name']} missing ema ckpts: {kavg_nat.keys()}"
        for ck in (3, 5):
            assert keep_nat[ck].shape == (2, R67.EXPECTED_NI, R67.EXPECTED_A)
            assert kavg_nat[ck].shape == (2, R67.EXPECTED_NI, R67.EXPECTED_A)
            assert torch.isfinite(keep_nat[ck]).all() and torch.isfinite(kavg_nat[ck]).all()
            assert float((keep_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
            assert float((kavg_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
        print(
            f"  [PASS] 5-pass smoke {arm['name']:15s} (games={arm['games']:4d}, lr={arm['rate']:.4f}, alpha={arm['alpha']:.2f}, ckpts={sorted(keep_nat.keys())})",
            flush=True,
        )
    print("[PASS] All 4 arms verified via unmodified t94_trainer.learn (avg_from=2)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-json", required=True)
    args = p.parse_args()
    test_r1_r6_partition()
    test_shape_parity_and_nuts(args.game_json)
    test_smoke_all_4_arms(args.game_json)
    print("[ALL T67 TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
