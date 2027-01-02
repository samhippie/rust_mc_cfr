"""Unit tests for Topic T63 (Look-Alike Count M in {1, 4, 16, 64} at Equal Push).

Verifies before any main sweep:
  1. Exhaustive, disjoint R1-R6 partition over all 27 triples of (L1, L2, L3).
  2. Exact geometric invariants across all M in {1, 4, 16, 64} (norm^2=10, orthogonal IDs,
     dist=2.0, cos=0.80, zero mean ID for M in {4,16,64}, all M+2 inputs unique).
  3. Full-game LP NE checks (range=2.0, dom_margin>=0.40, opp_a0>=0.70, opp_a2<0.05,
     target_a2>=0.999999, nc_ne<1e-9) and identical nash_conv(uniform) across M <= 1e-14.
  4. Independent float64 numpy nash_conv parity vs t29_learn.Game.nash_conv (<= 1e-14).
  5. 5-pass smoke test (avg_from=2) on all 4 arms incl. table_ctrl via unmodified
     t94_trainer.learn verifying keep and kept_avg outputs.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th63_tests.py --manifest PATH
"""

from __future__ import annotations

import argparse
import csv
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
import th63_run as R63

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("MORE_HURTS", "MORE_HELPS", "FLAT")
    for l1, l2, l3 in itertools.product(vals, repeat=3):
        out = R63.map_combined_outcome(l1, l2, l3)
        row = out["row"]
        assert row in ("R1", "R2", "R3", "R4", "R5", "R6"), f"Unexpected row {row}"
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 27
    assert counts == {"R1": 9, "R2": 9, "R3": 6, "R4": 1, "R5": 1, "R6": 1}, counts

    assert R63.map_combined_outcome("MORE_HURTS", "FLAT", "FLAT")["row"] == "R1"
    assert R63.map_combined_outcome("FLAT", "MORE_HURTS", "MORE_HELPS")["row"] == "R1"
    assert R63.map_combined_outcome("MORE_HELPS", "FLAT", "FLAT")["row"] == "R2"
    assert R63.map_combined_outcome("MORE_HURTS", "MORE_HELPS", "FLAT")["row"] == "R3"
    assert R63.map_combined_outcome("MORE_HELPS", "MORE_HURTS", "MORE_HURTS")["row"] == "R3"
    assert R63.map_combined_outcome("FLAT", "FLAT", "MORE_HURTS")["row"] == "R4"
    assert R63.map_combined_outcome("FLAT", "FLAT", "MORE_HELPS")["row"] == "R5"
    assert R63.map_combined_outcome("FLAT", "FLAT", "FLAT")["row"] == "R6"
    print(f"[PASS] R1-R6 partition: 27/27 triples mapped, counts={dict(sorted(counts.items()))}", flush=True)


def test_geometry_lp_and_nc_parity(manifest_path: str) -> None:
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    by_base: dict[int, list[dict]] = {}
    for r in rows:
        by_base.setdefault(int(r["base_seed"]), []).append(r)
    assert len(by_base) >= 1, "Empty manifest"

    for bs, brows in sorted(by_base.items()):
        ms = sorted(int(r["m"]) for r in brows)
        assert ms == list(R63.M_VALUES), f"Base {bs} missing M values: {ms}"
        nc_unifs_t29 = []
        json_paths = {}
        for r in sorted(brows, key=lambda x: int(x["m"])):
            m = int(r["m"])
            jpath = r["json_path"]
            json_paths[str(m)] = jpath
            g = L.Game(jpath)
            assert g.NI == m + 2, f"NI={g.NI} != {m + 2}"
            assert g.A == R63.ACTIONS, f"A={g.A}"
            assert g.L == 9 * (m + 1), f"L={g.L}"
            v_range = float((g.value.max() - g.value.min()).item())
            assert abs(v_range - R63.EXPECTED_RANGE) < 1e-12, f"range={v_range}"

            # Check uniform nash_conv via t29_learn
            unif = g.legal.double() / g.legal.sum(1, keepdim=True)
            nc_u = float(g.nash_conv(unif))
            nc_unifs_t29.append(nc_u)

            # Random policies for parity check against numpy in cfr-lab
            torch.manual_seed(bs + m)
            pols = [unif.tolist()]
            t29_vals = [nc_u]
            for _ in range(2):
                logits = torch.randn(g.NI, g.A, dtype=torch.float64)
                p = torch.softmax(torch.where(g.legal, logits, -1e30), dim=1)
                pols.append(p.tolist())
                t29_vals.append(float(g.nash_conv(p)))

            # Call cfr-lab for numpy geometry, LP NE verification, and nash_conv parity
            check_code = (
                f"import json, sys, numpy as np\n"
                f"sys.path.insert(0, r'{SCRIPT_DIR}')\n"
                f"import th63_run as R\n"
                f"g = json.loads(open(r'{jpath}', encoding='utf-8').read())\n"
                f"R.verify_geometric_invariants(g)\n"
                f"u_t = np.asarray(g['u_target'], dtype=np.float64)\n"
                f"u_o = np.asarray(g['u_opp'], dtype=np.float64)\n"
                f"dom = float(np.min(u_t[2,:] - np.maximum(u_t[0,:], u_t[1,:])))\n"
                f"assert dom >= {R63.DOM_MARGIN_MIN}, f'dom_margin={{dom}}'\n"
                f"rng_val = float(max(u_t.max(), u_o.max()) - min(u_t.min(), u_o.min()))\n"
                f"assert abs(rng_val - 2.0) < 1e-12, f'range={{rng_val}}'\n"
                f"pi0t, pi0o, pi1, val, nc_ne = R.solve_reduced_bayesian_ne(u_t, u_o, R.P_TARGET)\n"
                f"assert nc_ne < 1e-9, f'nc_ne={{nc_ne}}'\n"
                f"assert pi0o[0] >= {R63.OPP_A0_MIN}, f'opp_a0={{pi0o[0]}}'\n"
                f"assert pi0o[2] < {R63.OPP_A2_MAX}, f'opp_a2={{pi0o[2]}}'\n"
                f"assert pi0t[2] >= {R63.TARGET_A2_MIN}, f'tgt_a2={{pi0t[2]}}'\n"
                f"pols = json.loads(sys.stdin.read())\n"
                f"t29_vals = {t29_vals!r}\n"
                f"max_err = max(abs(R.nash_conv_np(g, p) - tv) for p, tv in zip(pols, t29_vals))\n"
                f"assert max_err <= 1e-14, f'nc parity err={{max_err}}'\n"
                f"print(f'OK dom={{dom:.4f}} opp_a0={{pi0o[0]:.4f}} opp_a2={{pi0o[2]:.4f}} tgt_a2={{pi0t[2]:.6f}} nc_ne={{nc_ne:.2e}} max_err={{max_err:.2e}}')\n"
            )
            res = subprocess.run(
                [CFR_LAB_PY, "-c", check_code],
                input=json.dumps(pols),
                text=True,
                capture_output=True,
                check=True,
            )
            print(f"  [PASS] base={bs} M={m:2d}: {res.stdout.strip()}", flush=True)

        spread = max(nc_unifs_t29) - min(nc_unifs_t29)
        assert spread <= R63.NC_UNIF_TOL, f"Base {bs} nc_uniform spread={spread} > {R63.NC_UNIF_TOL}"
        print(f"[PASS] base={bs} nc_uniform identical across M: spread={spread:.2e} (val={nc_unifs_t29[0]:.10f})", flush=True)


def test_smoke_4_arms(manifest_path: str) -> None:
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    m1_row = next(r for r in rows if int(r["m"]) == 1)
    m64_row = next(r for r in rows if int(r["m"]) == 64)

    for arm in R63.ARMS:
        jpath = m64_row["json_path"] if arm["name"] == "table_ctrl" else m1_row["json_path"]
        game = L.Game(jpath)
        parts = [
            f"kind:{arm['kind']}",
            f"width:{R63.LOCKED_WIDTH}",
            f"noise:{arm['noise']}",
            f"games:{arm['games']}",
            f"rate:{arm['rate']}",
            f"end:{R63.LOCKED_END}",
            f"norm:{arm['norm']}",
            f"ref:{arm['ref']}",
            f"every:{arm['every']}",
            f"alpha:{R63.LOCKED_ALPHA}",
            f"share:{R63.LOCKED_SHARE}",
            f"clip:{R63.LOCKED_CLIP}",
            f"avg:{R63.LOCKED_AVG}",
            f"avg_from:2",
            "touch:0",
        ]
        if arm["decay"] is not None:
            parts.append(f"decay:{arm['decay']}")
        _, o = T.options(f"{arm['name']}=" + ",".join(parts))

        _, _, _, exact = T.run(game, alpha=o["alpha"], every=o["every"], passes=5, keep={5})
        mixed = T.mixed_infosets(game, exact[5])
        keep, kept_avg = {}, {}
        T.learn(
            game,
            list(R63.DEFAULT_TRAIN_SEEDS),
            5,
            o,
            exact,
            mixed,
            keep=keep,
            kept_avg=kept_avg,
            keep_at=(5,),
        )
        for name, d in (("keep", keep), ("kept_avg", kept_avg)):
            assert 5 in d, f"{arm['name']} missing {name}[5]"
            p = d[5]
            assert p.shape == (2, game.NI, game.A), f"{arm['name']} {name} shape {p.shape}"
            assert torch.isfinite(p).all(), f"{arm['name']} {name} non-finite"
            assert (p >= 0.0).all(), f"{arm['name']} {name} negative prob"
            row_sums = p.sum(dim=2)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), f"{arm['name']} {name} bad row sums"
        print(f"  [PASS] smoke 5-pass {arm['name']:16s} (NI={game.NI}): keep & kept_avg valid", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    test_r1_r6_partition()
    test_geometry_lp_and_nc_parity(args.manifest)
    test_smoke_4_arms(args.manifest)
    print("[ALL PASS] th63_tests.py", flush=True)


if __name__ == "__main__":
    main()
