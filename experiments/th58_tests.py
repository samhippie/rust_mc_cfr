"""Unit tests for Topic T58 (Goofspiel-4 out-of-family validation of ref_ema99 & zero-sum R-NaD).

Verifies before any main sweep:
  1. Exhaustive R1-R6 partition over all 27 triples of (G1, G2, G3).
  2. Exact zero-sum R-NaD symmetry: step_r[:L] + step_r[L:] == 0 identically,
     torch.equal(game.valid[:L], game.valid[L:]), forced round k=3 has zero reward delta.
  3. advantages_rnad(..., step_r=None) matches t29_learn.advantages bit-for-bit.
  4. Independent float64 numpy nash_conv matches t29_learn.Game.nash_conv <= 1e-14.
  5. ema99_kl (eta=0) matches unmodified t94_trainer.learn(ref='ema', decay=0.99, every=1, alpha=0.10, ...)
     to <= 1e-6 float32 / <= 1e-12 exact eval on the trial Goofspiel-4 over 10 passes.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th58_tests.py --game-json PATH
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
import t94_trainer as T
import th58_run as R58

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("HELPS", "HURTS", "UNDECIDED")
    for g1, g2, g3 in itertools.product(vals, repeat=3):
        out = R58.map_combined_outcome(g1, g2, g3)
        row = out["row"]
        assert row in ("R1", "R2", "R3a", "R3b", "R4", "R5", "R6")
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 27
    # Sanity checks:
    assert R58.map_combined_outcome("HELPS", "HELPS", "UNDECIDED")["row"] == "R1"
    assert R58.map_combined_outcome("HELPS", "UNDECIDED", "UNDECIDED")["row"] == "R2"
    assert R58.map_combined_outcome("HELPS", "HELPS", "HURTS")["row"] == "R3a"
    assert R58.map_combined_outcome("HELPS", "HURTS", "UNDECIDED")["row"] == "R3b"
    assert R58.map_combined_outcome("HURTS", "HELPS", "HELPS")["row"] == "R4"
    assert R58.map_combined_outcome("UNDECIDED", "HELPS", "UNDECIDED")["row"] == "R5"
    assert R58.map_combined_outcome("UNDECIDED", "UNDECIDED", "UNDECIDED")["row"] == "R6"
    print(f"[PASS] R1-R6 partition: 27/27 triples mapped, counts={dict(sorted(counts.items()))}", flush=True)


def test_rnad_symmetry_and_advantages(game_json: str) -> None:
    game = L.Game(game_json)
    assert game.NI == R58.EXPECTED_NI
    assert game.A == R58.EXPECTED_A
    assert game.L == R58.EXPECTED_L
    assert torch.equal(game.valid[:game.L], game.valid[game.L:])

    torch.manual_seed(1236999)
    raw1 = torch.randn(game.NI, game.A, dtype=torch.float32) * 3.0
    raw2 = torch.randn(game.NI, game.A, dtype=torch.float32) * 3.0
    old_r = torch.log_softmax(torch.where(game.legal, raw1, L.MASKED), dim=1)
    toward_r = torch.log_softmax(torch.where(game.legal, raw2, L.MASKED), dim=1)

    step_r, ma_all, ma_c, ch_all, ch_c = R58.compute_rnad_step_rewards(game, old_r, toward_r, eta_val=0.10)
    zero_sum_err = float((step_r[:game.L] + step_r[game.L:]).abs().max().item())
    assert zero_sum_err == 0.0, f"Non-zero R-NaD symmetry error: {zero_sum_err}"
    # Forced final round k=3 must have exact zero reward transform
    forced_err = float(step_r[:, 3].abs().max().item())
    assert forced_err == 0.0, f"Forced round k=3 step_r should be 0, got {forced_err}"
    assert ma_all > 0.0 and ma_c > 0.0
    assert abs(ma_c / ma_all - 4.0 / 3.0) < 1e-6, f"Expected choice/all ratio 4/3, got {ma_c / ma_all}"

    # advantages_rnad(..., step_r=None) bit-for-bit parity with L.advantages
    vals = torch.randn(game.NI, dtype=torch.float32)
    a_ref, r_ref = L.advantages(game, vals)
    a_new, r_new = R58.advantages_rnad(game, vals, step_r=None)
    assert torch.equal(a_ref, a_new), "advantages_rnad(step_r=None) adv mismatch!"
    assert torch.equal(r_ref, r_new), "advantages_rnad(step_r=None) ret mismatch!"

    # advantages_rnad with explicit zero step_r matches L.advantages bit-for-bit
    a_z, r_z = R58.advantages_rnad(game, vals, step_r=torch.zeros_like(step_r))
    assert torch.equal(a_ref, a_z), "advantages_rnad(step_r=0) adv mismatch!"
    assert torch.equal(r_ref, r_z), "advantages_rnad(step_r=0) ret mismatch!"

    print(
        f"[PASS] R-NaD symmetry & advantages: zero_sum_err={zero_sum_err:.1e}, forced_k3_err={forced_err:.1e}, "
        f"|sr| all={ma_all:.4f} ch={ma_c:.4f}, clamp all={ch_all:.4f} ch={ch_c:.4f}",
        flush=True,
    )


def test_numpy_nash_conv_parity(game_json: str) -> None:
    game = L.Game(game_json)
    policies = [game.legal.double() / game.legal.sum(1, keepdim=True)]
    torch.manual_seed(42)
    for _ in range(3):
        logits = torch.randn(game.NI, game.A, dtype=torch.float64)
        pol = torch.softmax(torch.where(game.legal, logits, -1e30), dim=1)
        policies.append(pol)
    payload = json.dumps([p.tolist() for p in policies])
    script = (
        f"import json, sys, numpy as np; sys.path.insert(0, r'{SCRIPT_DIR}'); "
        f"import th58_run as R; gd = R.load_game_np(r'{game_json}'); "
        f"pols = json.loads(sys.stdin.read()); "
        f"print(json.dumps([R.np_nash_conv(gd, np.asarray(p, dtype=np.float64)) for p in pols]))"
    )
    out = subprocess.run([CFR_LAB_PY, "-c", script], input=payload, text=True, capture_output=True, check=True)
    np_ncs = json.loads(out.stdout)
    max_err = max(abs(nc_np - float(game.nash_conv(p))) for nc_np, p in zip(np_ncs, policies))
    assert max_err <= 1e-14, f"Float64 nash_conv parity failed: max_err={max_err}"
    print(f"[PASS] Float64 numpy nash_conv parity: max_err={max_err:.3e} (<= 1e-14)", flush=True)


def test_ema99_kl_parity(game_json: str, passes: int = 10) -> None:
    seeds = [1236801, 1236802]
    o = R58.make_arm_options(R58.ARM_BY_NAME["ema99_kl"], share=R58.LOCKED_SHARE, games=2048, avg=0.99, avg_from=1, end=0.1)

    # 1. Batched exact-parity runner (R=2, eta=0)
    g1 = L.Game(game_json)
    keep_b, kavg_b = {}, {}
    rows_b, pol_b, ema_b = R58.learn_t58_ema_batched(
        g1,
        seeds,
        passes,
        o,
        alpha_r=[0.10, 0.10],
        eta_r=[0.0, 0.0],
        decay=0.99,
        avg=0.99,
        avg_from=1,
        keep_at=(passes,),
        keep=keep_b,
        kept_avg=kavg_b,
    )

    # 2. Unmodified native t94_trainer.learn
    g2 = L.Game(game_json)
    exact_pols, mixed = R58.make_dummy_exact_policies(g2, passes)
    keep_n, kavg_n = {}, {}
    orig_lam, orig_clip, orig_w = L.LAMBDA, L.CLIP, L.WIDTH
    try:
        L.LAMBDA = R58.LOCKED_LAMBDA
        rows_n, pol_n = T.learn(
            g2,
            seeds,
            passes,
            o,
            exact_pols,
            mixed,
            keep=keep_n,
            kept_avg=kavg_n,
            keep_at=(passes,),
        )
    finally:
        L.LAMBDA, L.CLIP, L.WIDTH = orig_lam, orig_clip, orig_w

    max_pol_err = float((pol_b - pol_n).abs().max().item())
    max_ema_err = float((ema_b - kavg_n[passes]).abs().max().item())
    g_eval = L.Game(game_json)
    max_nc_err = 0.0
    max_enc_err = 0.0
    for r in range(len(seeds)):
        max_nc_err = max(max_nc_err, abs(g_eval.nash_conv(pol_b[r]) - g_eval.nash_conv(pol_n[r])))
        max_enc_err = max(max_enc_err, abs(g_eval.nash_conv(ema_b[r]) - g_eval.nash_conv(kavg_n[passes][r])))

    assert max_pol_err <= 1e-6, f"ema99_kl raw policy mismatch: {max_pol_err}"
    assert max_ema_err <= 1e-6, f"ema99_kl avg policy mismatch: {max_ema_err}"
    assert max_nc_err <= 1e-12, f"ema99_kl raw nash_conv mismatch: {max_nc_err}"
    assert max_enc_err <= 1e-12, f"ema99_kl avg nash_conv mismatch: {max_enc_err}"
    print(
        f"[PASS] ema99_kl parity ({passes} passes): max_pol_err={max_pol_err:.3e}, max_ema_err={max_ema_err:.3e}, "
        f"max_nc_err={max_nc_err:.3e}, max_enc_err={max_enc_err:.3e}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--game-json", required=True)
    p.add_argument("--passes", type=int, default=10)
    args = p.parse_args()

    test_r1_r6_partition()
    test_rnad_symmetry_and_advantages(args.game_json)
    test_numpy_nash_conv_parity(args.game_json)
    test_ema99_kl_parity(args.game_json, passes=args.passes)
    print("[ALL TH58 TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
