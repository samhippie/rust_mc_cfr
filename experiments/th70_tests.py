"""Unit tests for Topic T70 (Cross-Family Safety Screen of 3x Learning Rate x
Pass-Start KL Brake clip=0, brake=4.0 Under ref_ema99 Across Cyclic A=5 and Skewed S=8).

Verifies before any main sweep:
  1. t94_trainer.py and t29_learn.py SHA-256 unchanged (untouched).
  2. Exact seed disjointness of T70 [1254000, 1254999] from all prior TB11-TB28
     results/*-games.csv (including th49-a-games.csv and th49-b-games.csv).
  3. Exhaustive, strictly disjoint 81/81 R1-R6 partition (9+18+9+21+21+3=81).
  4. Exhaustive, strictly disjoint 27/27 Cross-Family Safety Verdict partition
     (SAFE_CROSS_FAMILY_WIN=6, SAFE_RARE_ONLY_WIN=1, SAFE_FLAT=1,
      CROSSOVER_OR_RARE_BLOWUP=19).
  5. Locked options verified for all 4 arms in both Domain A (share=0.05, avg_from=400)
     and Domain B (share=0.01, avg_from=200): every=1, touch=1, ref=ema, decay=0.99,
     games=128, alpha=0.10, norm=1.0, end=0.1, exact (rate, clip, brake).
  6. L.CLIP, L.LAMBDA, and L.WIDTH restored after clip=0 arms inside run_arm_native.
  7. 5-pass smoke test on Domain A & Domain B trial game JSONs via unmodified
     t94_trainer.learn.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th70_tests.py \
        --a-game-json PATH --b-game-json PATH
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import os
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
import th70_run as R70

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
    files_checked = 0
    for p in sorted(R70.RESULTS_DIR.glob("th*-games.csv")):
        if p.name.startswith("th70-"):
            continue
        files_checked += 1
        with open(p, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            col = "seed" if "seed" in (reader.fieldnames or []) else "game_seed"
            if col not in (reader.fieldnames or []):
                continue
            for row in reader:
                try:
                    prior_seeds.add(int(row[col]))
                except (ValueError, TypeError):
                    pass
    assert (R70.RESULTS_DIR / "th49-a-games.csv").exists()
    assert (R70.RESULTS_DIR / "th49-b-games.csv").exists()
    assert files_checked > 0 and len(prior_seeds) > 0
    t70_range = set(range(1254000, 1255000))
    overlap = prior_seeds & t70_range
    assert not overlap, f"Seed overlap with prior results: {sorted(overlap)}"
    print(
        f"[PASS] Seed disjointness: T70 [1254000, 1254999] disjoint from {len(prior_seeds)} seeds across {files_checked} CSVs (incl. th49-a/b)",
        flush=True,
    )


def test_r1_r6_partition() -> None:
    vals = ("HELPS", "HURTS", "UNDECIDED")
    H, X, U = "HELPS", "HURTS", "UNDECIDED"
    counts: dict[str, int] = {}
    for k1, k2, k3, k4 in itertools.product(vals, repeat=4):
        out = R70.map_combined_outcome(k1, k2, k3, k4)
        row = out["row"]
        assert row in ("R1", "R2", "R3", "R4", "R5", "R6")
        counts[row] = counts.get(row, 0) + 1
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
    assert sum(counts.values()) == 81
    expected_counts = {"R1": 9, "R2": 18, "R3": 9, "R4": 21, "R5": 21, "R6": 3}
    assert counts == expected_counts, f"{counts} != {expected_counts}"
    print(f"[PASS] R1-R6 partition: 81/81 4-tuples disjoint & exhaustive, counts={dict(sorted(counts.items()))}", flush=True)


def test_cross_family_safety_partition() -> None:
    vals = ("HELPS", "HURTS", "UNDECIDED")
    H, X, U = "HELPS", "HURTS", "UNDECIDED"
    counts: dict[str, int] = {}
    for a5, s8, ce3 in itertools.product(vals, repeat=3):
        out = R70.map_cross_family_safety(a5, s8, ce3)
        v = out["verdict"]
        counts[v] = counts.get(v, 0) + 1
        hits = []
        if (a5 == H or s8 == H) and a5 != X and s8 != X and ce3 != X:
            hits.append("SAFE_CROSS_FAMILY_WIN")
        if a5 == U and s8 == U and ce3 == H:
            hits.append("SAFE_RARE_ONLY_WIN")
        if a5 == U and s8 == U and ce3 == U:
            hits.append("SAFE_FLAT")
        if a5 == X or s8 == X or ce3 == X:
            hits.append("CROSSOVER_OR_RARE_BLOWUP")
        assert len(hits) == 1 and hits[0] == v, f"Tuple {(a5, s8, ce3)} matched {hits}, got {v}"
    assert sum(counts.values()) == 27
    expected = {
        "SAFE_CROSS_FAMILY_WIN": 6,
        "SAFE_RARE_ONLY_WIN": 1,
        "SAFE_FLAT": 1,
        "CROSSOVER_OR_RARE_BLOWUP": 19,
    }
    assert counts == expected, f"{counts} != {expected}"
    print(f"[PASS] Cross-Family Safety partition: 27/27 3-tuples disjoint & exhaustive, counts={counts}", flush=True)


def test_options() -> None:
    expected = {
        "base_clip": (0.001, 0.2, 0.0),
        "hi_lr_clip": (0.003, 0.2, 0.0),
        "brake_std_lr": (0.001, 0.0, 4.0),
        "hi_lr_brake": (0.003, 0.0, 4.0),
    }
    assert set(R70.ARM_NAMES) == set(expected.keys())
    for dom, exp_share, exp_af in (("a", 0.05, 400), ("b", 0.01, 200)):
        for arm in R70.ARMS:
            lr_exp, clip_exp, brake_exp = expected[arm["name"]]
            o = R70.make_arm_options(arm, share=exp_share, avg=0.99, avg_from=exp_af, end=0.1)
            assert o["kind"] == "net" and o["width"] == 64
            assert o["noise"] == 1 and o["noisy"] == "all" and o["touch"] == 1
            assert o["odd"] == 0.0 and o["turned"] == 0.0
            assert o["games"] == 128
            assert abs(o["rate"] - lr_exp) < 1e-12
            assert abs(o["clip"] - clip_exp) < 1e-12
            assert abs(o["brake"] - brake_exp) < 1e-12
            assert abs(o["alpha"] - 0.10) < 1e-12
            assert abs(o["share"] - exp_share) < 1e-12
            assert o["end"] == 0.1 and o["norm"] == 1.0
            assert o["avg"] == 0.99 and o["avg_from"] == exp_af
            assert o["ref"] == "ema" and o["every"] == 1
            assert abs(o["decay"] - 0.99) < 1e-12
    print("[PASS] Options verified for all 4 arms on Domain A (share=0.05, avg_from=400, every=1) & Domain B (share=0.01, avg_from=200, every=1)", flush=True)


def test_smoke_and_restore(dom: str, game_json: str, share: float, seeds: list[int]) -> None:
    torch.set_num_threads(1)
    orig_clip = L.CLIP
    orig_lambda = L.LAMBDA
    orig_width = L.WIDTH
    for arm in R70.ARMS:
        rows, keep_nat, kavg_nat = R70.run_arm_native(
            game_json,
            arm,
            seeds,
            passes=5,
            share=share,
            avg=0.99,
            avg_from=2,
            keep_at=(3, 5),
            end=0.1,
        )
        assert L.CLIP == orig_clip, f"L.CLIP not restored after {dom}/{arm['name']}: {L.CLIP} != {orig_clip}"
        assert L.LAMBDA == orig_lambda, f"L.LAMBDA not restored after {dom}/{arm['name']}"
        assert L.WIDTH == orig_width, f"L.WIDTH not restored after {dom}/{arm['name']}"
        assert set(keep_nat.keys()) == {3, 5}
        assert set(kavg_nat.keys()) == {3, 5}
        for ck in (3, 5):
            assert torch.isfinite(keep_nat[ck]).all() and torch.isfinite(kavg_nat[ck]).all()
            assert float((keep_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
            assert float((kavg_nat[ck].sum(dim=2) - 1.0).abs().max().item()) <= 1e-6
    print(f"[PASS] 5-pass smoke + L.CLIP/L.LAMBDA/L.WIDTH restore on Domain {dom.upper()} (all 4 arms, share={share})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-game-json", default=None)
    p.add_argument("--b-game-json", default=None)
    args = p.parse_args()
    test_trainer_untouched()
    test_seed_disjointness()
    test_r1_r6_partition()
    test_cross_family_safety_partition()
    test_options()
    if args.a_game_json:
        test_smoke_and_restore("a", args.a_game_json, share=0.05, seeds=[1254801, 1254802])
    if args.b_game_json:
        test_smoke_and_restore("b", args.b_game_json, share=0.01, seeds=[1254803, 1254804])
    print("[ALL T70 TESTS PASSED]", flush=True)


if __name__ == "__main__":
    main()
