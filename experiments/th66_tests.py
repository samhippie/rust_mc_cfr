"""Unit and smoke tests for Topic T66 (th66_run.py).

Verifies:
  1. Disjoint 9/9 R1-R6 partition when G_learn=True (and R0 when G_learn=False).
  2. Game invariants on trial & main manifests:
     - C=2,048, NI=4,096, A=3, L=18,432, D=9
     - reach(uniform).sum() == 1.0
     - exact leaf range == 2.0 in [-1, 1]
     - u0_min_ne_prob >= 0.15
     - nc_uniform >= 0.08, nc_const_best >= 0.08, mean_tv >= 0.10
     - all 4,096 inputs unique
  3. Exact float64 nash_conv parity vs t29_learn.Game.nash_conv (max abs diff < 1e-12).
  4. 5-pass touch=1 smoke test on all 4 arms via unmodified t94_trainer.learn.

Usage:
  cfr-lab:   python th66_tests.py --mode math --trial-manifest ... --main-manifest ...
  t29-torch: python th66_tests.py --mode torch --trial-manifest ...
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th66_run as R


def test_partition() -> None:
    verdicts = ("HELPS", "UNDECIDED", "HURTS")
    counts = {f"R{i}": 0 for i in range(1, 7)}
    for p1 in verdicts:
        for p2 in verdicts:
            out_fail = R.map_combined_outcome(False, p1, p2)
            assert out_fail["row"] == "R0", f"Expected R0 for g_learn=False, got {out_fail}"
            out_ok = R.map_combined_outcome(True, p1, p2)
            assert out_ok["row"] in counts, f"Unexpected row {out_ok}"
            counts[out_ok["row"]] += 1

    expected = dict(R1=1, R2=2, R3=1, R4=1, R5=3, R6=1)
    assert counts == expected, f"Partition mismatch: {counts} != {expected}"
    assert sum(counts.values()) == 9
    print(f"[PASS] exact 9/9 disjoint R1-R6 partition: {counts} (+ R0 when G_learn=False)")


def test_manifests(trial_manifest: Path, main_manifest: Path | None) -> None:
    import numpy as np

    to_check = [("trial", trial_manifest)]
    if main_manifest is not None and main_manifest.exists():
        to_check.append(("main", main_manifest))

    for label, mpath in to_check:
        rows = list(csv.DictReader(open(mpath, encoding="utf-8")))
        assert len(rows) >= 1, f"Empty manifest {mpath}"
        for row in rows:
            gdict = json.loads(Path(row["json_path"]).read_text(encoding="utf-8"))
            assert gdict["c_contexts"] == R.C_CONTEXTS
            assert len(gdict["player"]) == R.NI
            assert gdict["actions"] == R.ACTIONS
            assert len(gdict["value"]) == R.L_LEAVES
            assert len(gdict["chance"]) == R.L_LEAVES
            assert len(gdict["inputs"]) == R.NI
            assert all(len(x) == R.FEAT_DIM for x in gdict["inputs"])

            vals = np.asarray(gdict["value"], dtype=np.float64)
            v_min, v_max = float(vals.min()), float(vals.max())
            assert abs(v_min - (-1.0)) < R.RANGE_TOL, f"vmin={v_min}"
            assert abs(v_max - 1.0) < R.RANGE_TOL, f"vmax={v_max}"
            assert abs((v_max - v_min) - R.EXPECTED_RANGE) < R.RANGE_TOL

            ch = np.asarray(gdict["chance"], dtype=np.float64)
            assert abs(float(ch.sum()) / (R.ACTIONS * R.ACTIONS) - 1.0) < R.REACH_TOL
            assert float(np.max(np.abs(ch - (1.0 / R.C_CONTEXTS)))) < 1e-15

            uniq = len({tuple(x) for x in gdict["inputs"]})
            assert uniq == R.NI, f"unique inputs {uniq} != {R.NI}"

            # Check unit-sphere z(c)
            z = np.asarray([x[1:] for x in gdict["inputs"][: R.C_CONTEXTS]], dtype=np.float64)
            norms = np.linalg.norm(z, axis=1)
            assert float(np.max(np.abs(norms - 1.0))) < 1e-12

            # Check selection criteria from manifest
            assert float(row["u0_min_ne_prob"]) >= R.U0_INTERIOR_MIN
            assert float(row["nc_uniform"]) >= R.NC_UNIFORM_MIN
            assert float(row["nc_const_best"]) >= R.NC_CONST_BEST_MIN
            assert float(row["mean_tv"]) >= R.MEAN_TV_MIN

            # Recompute nc_uniform independently
            unif = np.full((R.NI, R.ACTIONS), 1.0 / R.ACTIONS, dtype=np.float64)
            nc_u = R.nash_conv_np(gdict, unif)
            assert abs(nc_u - float(row["nc_uniform"])) < 1e-11
        print(f"[PASS] manifest invariants ({label}): {len(rows)} game(s) verified")


def test_torch_parity_and_smoke(trial_manifest: Path) -> None:
    import torch
    import t29_learn as L
    import t94_trainer as T

    rows = list(csv.DictReader(open(trial_manifest, encoding="utf-8")))
    row = rows[0]
    gpath = row["json_path"]
    gdict = json.loads(Path(gpath).read_text(encoding="utf-8"))
    game = L.Game(gpath)

    # 1. reach(uniform).sum() == 1.0
    unif_t = torch.full((game.NI, game.A), 1.0 / game.A, dtype=torch.float64)
    reach_sum = float(game.reach(game.plan(unif_t)).sum().item())
    assert abs(reach_sum - 1.0) < 1e-12, f"torch reach sum={reach_sum}"

    # 2. Exact float64 nash_conv parity vs t29_learn.Game.nash_conv on uniform + 3 random policies
    def nc_pure_py(gd, pol_list):
        c = int(gd["c_contexts"])
        vals = gd["value"]
        total = 0.0
        for ci in range(c):
            base = ci * 9
            p0 = pol_list[ci]
            p1 = pol_list[c + ci]
            br0 = max(vals[base + a0 * 3] * p1[0] + vals[base + a0 * 3 + 1] * p1[1] + vals[base + a0 * 3 + 2] * p1[2] for a0 in range(3))
            br1 = min(p0[0] * vals[base + a1] + p0[1] * vals[base + 3 + a1] + p0[2] * vals[base + 6 + a1] for a1 in range(3))
            total += br0 - br1
        return 0.5 * total / c

    test_pols = [("uniform", unif_t)]
    gen = torch.Generator().manual_seed(1248999)
    for k in range(3):
        logits = torch.randn((game.NI, game.A), dtype=torch.float64, generator=gen) * 1.5
        test_pols.append((f"rand_{k}", torch.softmax(logits, dim=1)))

    max_diff = 0.0
    for name, pol_t in test_pols:
        nc_torch = float(game.nash_conv(pol_t))
        nc_py = nc_pure_py(gdict, pol_t.tolist())
        diff = abs(nc_torch - nc_py)
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"nash_conv parity mismatch on {name}: torch={nc_torch}, py={nc_py}, diff={diff}"
    print(f"[PASS] float64 nash_conv parity vs t29_learn.Game.nash_conv (max_diff={max_diff:.3e}, reach_sum={reach_sum:.12f})")

    # 3. 5-pass touch=1 smoke test on all 4 arms
    arms = R.build_arms(table_rate=0.03)
    with tempfile.TemporaryDirectory() as tmpd:
        for arm in arms:
            out_path = Path(tmpd) / f"smoke_{arm['name']}.json"
            task = dict(
                base_idx=0,
                base_seed=int(row["base_seed"]),
                arm_cfg=arm,
                game_name=row["game_name"],
                json_path=gpath,
                seeds=[1248801, 1248802],
                passes=5,
                out_path=str(out_path),
                force=True,
            )
            res = R._run_one_task(task)
            assert res["status"] == "done" and out_path.exists()
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            assert "5" in payload["policies_last"]
            pol = payload["policies_last"]["5"]
            assert len(pol) == 2 and len(pol[0]) == R.NI and len(pol[0][0]) == R.ACTIONS
            # Check no NaNs
            for r_pol in pol:
                for row_p in r_pol:
                    s = sum(row_p)
                    assert abs(s - 1.0) < 1e-6, f"Bad prob sum {s} in {arm['name']}"
            print(f"[PASS] 5-pass touch=1 smoke test {arm['name']}: wall={res['wall_s']:.2f}s core={res['core_s']:.2f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("math", "torch"), required=True)
    p.add_argument("--trial-manifest", required=True)
    p.add_argument("--main-manifest", default=None)
    args = p.parse_args()

    if args.mode == "math":
        test_partition()
        test_manifests(Path(args.trial_manifest), Path(args.main_manifest) if args.main_manifest else None)
    else:
        test_torch_parity_and_smoke(Path(args.trial_manifest))


if __name__ == "__main__":
    main()
