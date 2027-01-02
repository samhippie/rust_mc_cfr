"""Unit tests for Topic T59 (Out-of-Family Validation of ref_ema99 x alpha in {0.10, 0.25}
on Deep Sequential Skewed Liar's Dice-4).

Verifies before any main sweep:
  1. Exhaustive R1-R6 partition over all 27 triples of (D1, D2, D3).
  2. Exact shape/chance/range/prior assertions on the trial Liar's Dice-4 JSON.
  3. Independent float64 numpy nash_conv parity vs t29_learn.Game.nash_conv (<= 1e-14).
  4. Seat-specific die extraction and exact additive own-hand regret decomposition (B2)
     parity vs t29_learn.Game.nash_conv (<= 1e-14).
  5. 5-pass smoke test of all 4 arms via unmodified t94_trainer.learn with exact
     checkpoint recovery (keep & kept_avg) and locked option verification.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th59_tests.py --game-json PATH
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
import th59_run as R59

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("HELPS", "HURTS", "UNDECIDED")
    for d1, d2, d3 in itertools.product(vals, repeat=3):
        out = R59.map_combined_outcome(d1, d2, d3)
        row = out["row"]
        assert row in ("R1", "R2", "R3a", "R3b", "R4", "R5", "R6")
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 27
    assert counts == {"R1": 3, "R2": 6, "R3a": 6, "R3b": 9, "R4": 1, "R5": 1, "R6": 1}, counts
    # Spot checks
    assert R59.map_combined_outcome("HELPS", "HELPS", "UNDECIDED")["row"] == "R1"
    assert R59.map_combined_outcome("HELPS", "UNDECIDED", "HURTS")["row"] == "R2"
    assert R59.map_combined_outcome("UNDECIDED", "HELPS", "HELPS")["row"] == "R2"
    assert R59.map_combined_outcome("HELPS", "HURTS", "UNDECIDED")["row"] == "R3a"
    assert R59.map_combined_outcome("HURTS", "HELPS", "HELPS")["row"] == "R3a"
    assert R59.map_combined_outcome("HURTS", "HURTS", "UNDECIDED")["row"] == "R3b"
    assert R59.map_combined_outcome("UNDECIDED", "HURTS", "HELPS")["row"] == "R3b"
    assert R59.map_combined_outcome("UNDECIDED", "UNDECIDED", "HELPS")["row"] == "R4"
    assert R59.map_combined_outcome("UNDECIDED", "UNDECIDED", "HURTS")["row"] == "R5"
    assert R59.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R6"
    print(f"[PASS] R1-R6 partition: 27/27 triples mapped, counts={dict(sorted(counts.items()))}", flush=True)


def test_shape_parity_and_b2(game_json: str) -> None:
    game = L.Game(game_json)
    assert game.NI == R59.EXPECTED_NI, f"NI={game.NI}"
    assert game.A == R59.EXPECTED_A, f"A={game.A}"
    assert game.L == R59.EXPECTED_L, f"L={game.L}"
    assert abs(float(game.chance.sum().item()) - R59.EXPECTED_CHANCE_SUM) < 1e-6
    v_range = float((game.value.max() - game.value.min()).item())
    assert abs(v_range - R59.EXPECTED_RANGE) < 1e-6

    policies = [game.legal.double() / game.legal.sum(1, keepdim=True)]
    torch.manual_seed(1237999)
    for _ in range(3):
        logits = torch.randn(game.NI, game.A, dtype=torch.float64)
        pol = torch.softmax(torch.where(game.legal, logits, -1e30), dim=1)
        policies.append(pol)

    t29_ncs = [float(game.nash_conv(p)) for p in policies]
    payload = json.dumps([p.tolist() for p in policies])
    script = (
        f"import json, sys, numpy as np\n"
        f"sys.path.insert(0, r'{SCRIPT_DIR}')\n"
        f"import th59_run as R\n"
        f"gd = R.load_game_np(r'{game_json}')\n"
        f"pols = json.loads(sys.stdin.read())\n"
        f"res = []\n"
        f"assert int(gd['choice_mask'].sum()) == R.EXPECTED_CHOICE_INFOSETS\n"
        f"assert abs(gd['chance_sum'] - R.EXPECTED_CHANCE_SUM) < 1e-6\n"
        f"assert abs((gd['value'].max() - gd['value'].min()) - R.EXPECTED_RANGE) < 1e-6\n"
        f"for p in pols:\n"
        f"    pa = np.asarray(p, dtype=np.float64)\n"
        f"    nc = R.np_nash_conv(gd, pa)\n"
        f"    b2 = R.die_face_regret_decomposition(gd, pa)\n"
        f"    res.append(dict(nc=nc, b2_err=b2['parity_err'], ece_rare=b2['ece_rare'], ce_rare=b2['ce_rare'], ece_comm=b2['ece_common'], ce_comm=b2['ce_common']))\n"
        f"print(json.dumps(dict(priors=gd['priors'].tolist(), d_rare=gd['d_rare'], d_comm=gd['d_comm'], res=res)))"
    )
    out = subprocess.run([CFR_LAB_PY, "-c", script], input=payload, text=True, capture_output=True, check=True)
    data = json.loads(out.stdout)

    max_nc_err = 0.0
    max_b2_err = 0.0
    for idx, (ref_nc, item) in enumerate(zip(t29_ncs, data["res"])):
        nc_err = abs(item["nc"] - ref_nc)
        max_nc_err = max(max_nc_err, nc_err)
        max_b2_err = max(max_b2_err, item["b2_err"])
        assert nc_err <= 1e-14, f"pol {idx}: nc_err={nc_err:.3e} > 1e-14"
        assert item["b2_err"] <= 1e-14, f"pol {idx}: b2_err={item['b2_err']:.3e} > 1e-14"
        assert item["ce_rare"] >= item["ece_rare"] - 1e-14
        assert item["ce_comm"] >= item["ece_comm"] - 1e-14

    print(
        f"[PASS] Shape/chance/range + float64 parity + B2 regret decomp: "
        f"NI={game.NI}, A={game.A}, L={game.L}, max_nc_err={max_nc_err:.3e}, max_b2_err={max_b2_err:.3e}, "
        f"d_rare={data['d_rare']}, d_comm={data['d_comm']}, "
        f"p0_min={min(data['priors'][0]):.4f}, p0_max={max(data['priors'][0]):.4f}, "
        f"p1_min={min(data['priors'][1]):.4f}, p1_max={max(data['priors'][1]):.4f}",
        flush=True,
    )


def test_smoke_all_4_arms(game_json: str) -> None:
    torch.set_num_threads(1)
    # Verify locked option dictionary for all 4 arms
    for arm in R59.ARMS:
        o = R59.make_arm_options(arm)
        assert o["kind"] == "net" and o["width"] == 64 and o["games"] == 49880
        assert o["touch"] == 0 and o["share"] == 0.05 and o["rate"] == 0.001
        assert o["end"] == 0.1 and o["clip"] == 0.2 and o["norm"] == 1.0
        assert o["avg"] == 0.99 and o["avg_from"] == 200
        assert o["ref"] == arm["ref"] and o["every"] == arm["every"]
        assert abs(o["alpha"] - arm["alpha"]) < 1e-12
        if arm["ref"] == "ema":
            assert abs(o["decay"] - 0.99) < 1e-12

    # 5-pass smoke test of all 4 arms via unmodified t94_trainer.learn
    seeds = [1237801, 1237802]
    for arm in R59.ARMS:
        rows, keep_nat, kavg_nat = R59.run_arm_native(
            game_json,
            arm,
            seeds,
            passes=5,
            share=0.05,
            avg=0.99,
            avg_from=0,
            keep_at=(0, 3, 5),
            games=2000,
            end=0.1,
        )
        assert set(keep_nat.keys()) == {0, 3, 5}, f"{arm['name']} missing raw ckpts: {keep_nat.keys()}"
        assert set(kavg_nat.keys()) == {0, 3, 5}, f"{arm['name']} missing ema ckpts: {kavg_nat.keys()}"
        for ck in (0, 3, 5):
            assert keep_nat[ck].shape == (2, R59.EXPECTED_NI, R59.EXPECTED_A)
            assert kavg_nat[ck].shape == (2, R59.EXPECTED_NI, R59.EXPECTED_A)
            assert torch.isfinite(keep_nat[ck]).all() and torch.isfinite(kavg_nat[ck]).all()
            assert float((keep_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
            assert float((kavg_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
        # Verify pass 0 checkpoint exists; note t94_trainer logs at t % 7 == 0 or t % 100 == 0
        print(f"  [PASS] 5-pass smoke {arm['name']:13s} (rows={len(rows)}, ckpts={sorted(keep_nat.keys())})", flush=True)
    print("[PASS] All 4 arms verified via unmodified t94_trainer.learn", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-json", required=True)
    args = p.parse_args()
    test_r1_r6_partition()
    test_shape_parity_and_b2(args.game_json)
    test_smoke_all_4_arms(args.game_json)
    print("[ALL T59 TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
