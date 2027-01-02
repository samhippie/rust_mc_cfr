"""Unit tests for Topic T69 (3x Learning Rate x Pass-Start KL Brake
clip=0, brake=4.0 Under ref_ema99 in Thin Poker signal).

Verifies before any main sweep:
  1. Exhaustive, strictly disjoint R1-R6 partition (9+18+9+21+21+3=81) over all 81
     4-tuples of (K1, K2, K3, K4) in {HELPS, HURTS, UNDECIDED}^4.
  2. Exact seed disjointness from prior T60/T62/T64/T67 runs.
  3. Locked options verified for all 4 arms: o["every"] == 1 (B4), o["avg_from"] == 200 (M4),
     o["touch"] == 1 (m4), exact (rate, clip, brake) values.
  4. t94_trainer.py and t29_learn.py SHA-256 unchanged (untouched).
  5. Leaf-derived facing-bet nuts mask parity with th67_run.py (210 infosets), exact shape,
     range=2.0, table: Some(, nc_unif > 0.05, and float64 nash_conv parity <= 1e-14.
  6. Non-zero KL brake gradient when brake=4.0 and touch=1 (direct test through T.loss_of).
  7. L.CLIP is properly restored after clip=0 arms inside run_arm_native.
  8. 5-pass smoke test of all 4 arms via unmodified t94_trainer.learn with avg_from=2.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th69_tests.py --game-json PATH
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import subprocess
import sys
import types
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
import t94_trainer as T
import th69_run as R69

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
EXPECTED_T94_SHA256 = "c77c83ceadebcbc1573649e82cfeda1f0ba11cb231c6e013b46bd568a24a3540"
EXPECTED_T29_SHA256 = "e165d5c89e71fe84276eafb56db64d29cd631793f499354568f09af1c166c3c0"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def test_trainer_untouched() -> None:
    t94 = _sha256(SCRIPT_DIR / "t94_trainer.py")
    t29 = _sha256(SCRIPT_DIR / "t29_learn.py")
    assert t94 == EXPECTED_T94_SHA256, f"t94_trainer.py modified! {t94} != {EXPECTED_T94_SHA256}"
    assert t29 == EXPECTED_T29_SHA256, f"t29_learn.py modified! {t29} != {EXPECTED_T29_SHA256}"
    print("[PASS] Shared trainers untouched (t94_trainer.py, t29_learn.py SHA-256 verified)", flush=True)


def test_seed_disjointness() -> None:
    prior_seeds: set[int] = set()
    for name in ("th60-games.csv", "th62-games.csv", "th64-games.csv", "th67-games.csv"):
        p = R69.RESULTS_DIR / name
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    prior_seeds.add(int(row["seed"]))
    assert len(prior_seeds) > 0, "Expected prior seed files to be non-empty"
    t69_range = set(range(1252000, 1253000))
    overlap = prior_seeds & t69_range
    assert not overlap, f"Seed overlap with T60/T62/T64/T67: {sorted(overlap)}"
    print(f"[PASS] Seed disjointness: T69 [1252000, 1252999] disjoint from {len(prior_seeds)} T60/T62/T64/T67 seeds", flush=True)


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("HELPS", "HURTS", "UNDECIDED")
    for k1, k2, k3, k4 in itertools.product(vals, repeat=4):
        out = R69.map_combined_outcome(k1, k2, k3, k4)
        row = out["row"]
        assert row in ("R1", "R2", "R3", "R4", "R5", "R6")
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 81
    expected_counts = {"R1": 9, "R2": 18, "R3": 9, "R4": 21, "R5": 21, "R6": 3}
    assert counts == expected_counts, f"{counts} != {expected_counts}"

    # Verify pairwise disjointness explicitly by checking each rule predicate directly
    H, X, U = "HELPS", "HURTS", "UNDECIDED"
    for k1, k2, k3, k4 in itertools.product(vals, repeat=4):
        hits = []
        if k3 == H and k4 == H:
            hits.append("R1")
        if k3 == H and k4 != H:
            hits.append("R2")
        if k3 != H and (k1 == H or k2 == H) and k1 != X and k2 != X and k3 != X:
            hits.append("R3")
        if k3 != H and k1 != H and k2 != H and (k1 == X or k2 == X or k3 == X):
            hits.append("R4")
        if k3 != H and (k1 == H or k2 == H) and (k1 == X or k2 == X or k3 == X):
            hits.append("R5")
        if k1 == U and k2 == U and k3 == U:
            hits.append("R6")
        assert len(hits) == 1, f"Tuple {(k1, k2, k3, k4)} matched rules {hits}"
    print(f"[PASS] R1-R6 partition: 81/81 4-tuples disjoint & exhaustive, counts={dict(sorted(counts.items()))}", flush=True)


def test_shape_parity_and_nuts_with_th67(game_json: str) -> None:
    game = L.Game(game_json)
    assert game.NI == R69.EXPECTED_NI
    assert game.A == R69.EXPECTED_A
    assert game.L == R69.EXPECTED_L
    v_range = float((game.value.max() - game.value.min()).item())
    assert abs(v_range - R69.EXPECTED_RANGE) < 1e-6

    policies = [game.legal.double() / game.legal.sum(1, keepdim=True)]
    torch.manual_seed(1252999)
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
        f"import th69_run as R69, th67_run as R67, t71_views\n"
        f"raw_g = json.loads(open(r'{game_json}', encoding='utf-8').read())\n"
        f"rules, _ = t71_views.states(raw_g['game'], exe=R69.FROZEN_VIEWS)\n"
        f"assert 'table: Some(' in rules, f'Missing table: Some( in rules: {{rules}}'\n"
        f"gd69 = R69.load_game_np(r'{game_json}')\n"
        f"gd67 = R67.load_game_np(r'{game_json}')\n"
        f"assert gd69['nuts_count'] == R69.EXPECTED_NUTS_COUNT\n"
        f"assert np.array_equal(gd69['nuts_infosets'], gd67['nuts_infosets']), 'nuts mask mismatch vs th67_run.py'\n"
        f"pols = json.loads(sys.stdin.read())\n"
        f"res = []\n"
        f"for p in pols:\n"
        f"    pa = np.asarray(p, dtype=np.float64)\n"
        f"    nc = R69.np_nash_conv(gd69, pa)\n"
        f"    d69 = R69.policy_choice_diagnostics(gd69, pa)\n"
        f"    d67 = R67.policy_choice_diagnostics(gd67, pa)\n"
        f"    assert abs(d69['nuts_fold_mean'] - d67['nuts_fold_mean']) <= 1e-15\n"
        f"    assert abs(d69['nuts_fold_gt05'] - d67['nuts_fold_gt05']) <= 1e-15\n"
        f"    res.append(dict(nc=nc, nuts_fold_mean=d69['nuts_fold_mean'], nuts_fold_gt05=d69['nuts_fold_gt05']))\n"
        f"print(json.dumps(dict(nuts_count=gd69['nuts_count'], table_seed=R69._extract_table_seed(rules), res=res)))"
    )
    out = subprocess.run([CFR_LAB_PY, "-c", script], input=payload, text=True, capture_output=True, check=True)
    data = json.loads(out.stdout)

    max_nc_err = 0.0
    for idx, (ref_nc, item) in enumerate(zip(t29_ncs, data["res"])):
        nc_err = abs(item["nc"] - ref_nc)
        max_nc_err = max(max_nc_err, nc_err)
        assert nc_err <= 1e-14, f"pol {idx}: nc_err={nc_err:.3e} > 1e-14"

    print(
        f"[PASS] Shape/table:Some/nuts parity vs th67_run.py: "
        f"NI={game.NI}, A={game.A}, L={game.L}, table_seed={data['table_seed']}, "
        f"nc_unif={t29_ncs[0]:.6f}, nuts_count={data['nuts_count']}, max_nc_err={max_nc_err:.3e}",
        flush=True,
    )


def test_kl_brake_gradient_touch1(game_json: str) -> None:
    """Verify brake=4.0 contributes a strictly non-zero gradient under touch=1."""
    torch.set_num_threads(1)
    game = L.Game(game_json)
    at = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=torch.long)
    legal_sub = game.legal[at]
    sub_game = types.SimpleNamespace(legal=legal_sub)

    R, n_at, A = 2, at.shape[1], game.A
    torch.manual_seed(1252998)
    logits = torch.randn(R, n_at, A, dtype=torch.float32, requires_grad=True)
    values = torch.zeros(R, n_at, dtype=torch.float32, requires_grad=True)
    old = torch.log_softmax(torch.where(legal_sub, torch.randn(R, n_at, A), L.MASKED), 2).detach()
    toward = old.clone()
    spread = torch.ones(R, dtype=torch.float32)
    alpha = torch.full((R,), 0.10, dtype=torch.float32)
    up = torch.zeros(R, n_at * A)
    down = torch.zeros(R, n_at * A)
    visits = torch.ones(R, n_at)
    returns = torch.zeros(R, n_at)
    batch = (up, down, visits, returns)

    loss_no_brake = T.loss_of(sub_game, lambda: (logits, values), old, toward, spread, alpha, batch, None, None)
    g0 = torch.autograd.grad(loss_no_brake.sum(), logits, retain_graph=True)[0]
    brake_t = torch.full((R,), 4.0, dtype=torch.float32)
    loss_brake = T.loss_of(sub_game, lambda: (logits, values), old, toward, spread, alpha, batch, None, brake_t)
    g1 = torch.autograd.grad(loss_brake.sum(), logits)[0]
    diff_norm = float((g1 - g0).norm().item())
    assert diff_norm > 1e-4, f"KL brake gradient diff too small under touch=1: {diff_norm}"
    print(f"[PASS] Non-zero KL brake gradient with touch=1 & brake=4.0: ||g_brake - g_base||={diff_norm:.6e}", flush=True)


def test_options_clip_restore_and_smoke(game_json: str) -> None:
    torch.set_num_threads(1)
    expected = {
        "base_clip": (0.001, 0.2, 0.0),
        "hi_lr_clip": (0.003, 0.2, 0.0),
        "brake_std_lr": (0.001, 0.0, 4.0),
        "hi_lr_brake": (0.003, 0.0, 4.0),
    }
    assert set(R69.ARM_NAMES) == set(expected.keys())
    for arm in R69.ARMS:
        lr_exp, clip_exp, brake_exp = expected[arm["name"]]
        o = R69.make_arm_options(arm)
        assert o["kind"] == "net" and o["width"] == 64
        assert o["noise"] == 1 and o["noisy"] == "all" and o["touch"] == 1
        assert o["odd"] == 0.0 and o["turned"] == 0.0
        assert o["games"] == 256
        assert abs(o["rate"] - lr_exp) < 1e-12
        assert abs(o["clip"] - clip_exp) < 1e-12
        assert abs(o["brake"] - brake_exp) < 1e-12
        assert abs(o["alpha"] - 0.10) < 1e-12
        assert o["share"] == 0.05
        assert o["end"] == 0.1 and o["norm"] == 1.0
        assert o["avg"] == 0.99 and o["avg_from"] == 200
        assert o["ref"] == "ema" and o["every"] == 1
        assert abs(o["decay"] - 0.99) < 1e-12

    orig_clip = L.CLIP
    orig_lambda = L.LAMBDA
    orig_width = L.WIDTH
    seeds = [1252801, 1252802]
    for arm in R69.ARMS:
        rows, keep_nat, kavg_nat = R69.run_arm_native(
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
        assert L.CLIP == orig_clip, f"L.CLIP not restored after {arm['name']}: {L.CLIP} != {orig_clip}"
        assert L.LAMBDA == orig_lambda, f"L.LAMBDA not restored after {arm['name']}"
        assert L.WIDTH == orig_width, f"L.WIDTH not restored after {arm['name']}"
        assert set(keep_nat.keys()) == {3, 5}
        assert set(kavg_nat.keys()) == {3, 5}
        for ck in (3, 5):
            assert keep_nat[ck].shape == (2, R69.EXPECTED_NI, R69.EXPECTED_A)
            assert kavg_nat[ck].shape == (2, R69.EXPECTED_NI, R69.EXPECTED_A)
            assert torch.isfinite(keep_nat[ck]).all() and torch.isfinite(kavg_nat[ck]).all()
            assert float((keep_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
            assert float((kavg_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
        print(
            f"  [PASS] 5-pass smoke {arm['name']:12s} (lr={arm['rate']:.4f}, clip={arm['clip']:.1f}, brake={arm['brake']:.1f}, L.CLIP={L.CLIP})",
            flush=True,
        )
    print("[PASS] All 4 arms verified via unmodified t94_trainer.learn (every=1, avg_from=200, L.CLIP restored)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-json", required=True)
    args = p.parse_args()
    test_trainer_untouched()
    test_seed_disjointness()
    test_r1_r6_partition()
    test_shape_parity_and_nuts_with_th67(args.game_json)
    test_kl_brake_gradient_touch1(args.game_json)
    test_options_clip_restore_and_smoke(args.game_json)
    print("[ALL T69 TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
