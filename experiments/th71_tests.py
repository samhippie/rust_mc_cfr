"""Unit tests for Topic T71 (P_target=0.01: Proximity x Look-Alike Count M x Sampling Noise).

Verifies before any main sweep:
  1. Exhaustive, pairwise-disjoint R1-R6 partition over all 81 (D1, D2, D3, D4) tuples
     (R1=15, R2=4, R3=8, R4=30, R5=8, R6=16).
  2. Config invariants: every==1, ref==ema, decay==0.99, touch==0 across all 10 configs;
     table_ctrl has norm==0.0, rate==0.003333, touch==0, noise==0.
  3. Exact geometric & probability invariants across all (prox, M) games:
     P_target==0.01, sum(P_opp)==0.99, P1==[1,0..0] disjoint, cos==0.0 (far) / 0.9700 (near),
     identical linear margin beta==sqrt(0.03) for M=1 and M=16, mean id(k)==0 for M=16,
     payoff_range==2.0, LP NE bounds, identical nc_uniform across (prox, M).
  4. Independent float64 numpy nash_conv parity vs t29_learn.Game.nash_conv (<= 1e-14).
  5. 5-pass smoke test (avg_from=2) on representative neural & table_ctrl configs via
     unmodified t94_trainer.learn.

Run under t29-torch venv:
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th71_tests.py --manifest PATH
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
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
import th71_run as R71

CFR_LAB_PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"


def test_r1_r6_partition() -> None:
    counts: dict[str, int] = {}
    vals = ("W", "B", "F")
    for d1, d2, d3, d4 in itertools.product(vals, repeat=4):
        out = R71.map_combined_outcome(d1, d2, d3, d4)
        row = out["row"]
        assert row in ("R1", "R2", "R3", "R4", "R5", "R6"), f"Unexpected row {row}"
        counts[row] = counts.get(row, 0) + 1
    assert sum(counts.values()) == 81
    expected = {"R1": 15, "R2": 4, "R3": 8, "R4": 30, "R5": 8, "R6": 16}
    assert counts == expected, f"Got {counts}, expected {expected}"
    print(f"[PASS] R1-R6 partition: 81/81 tuples mapped, counts={dict(sorted(counts.items()))}", flush=True)


def test_config_invariants() -> None:
    assert len(R71.CONFIGS) == 10
    n_net = sum(1 for c in R71.CONFIGS if not c["is_ctrl"])
    n_ctrl = sum(1 for c in R71.CONFIGS if c["is_ctrl"])
    assert n_net == 8 and n_ctrl == 2
    for cfg in R71.CONFIGS:
        o = R71._build_trainer_options(cfg)
        assert o["every"] == 1, f"{cfg['name']} every={o['every']}"
        assert o["ref"] == "ema", f"{cfg['name']} ref={o['ref']}"
        assert abs(o["decay"] - 0.99) < 1e-12, f"{cfg['name']} decay={o['decay']}"
        assert o["touch"] == 0, f"{cfg['name']} touch={o['touch']}"
        if cfg["is_ctrl"]:
            assert cfg["kind"] == "table"
            assert o["norm"] == 0.0, f"{cfg['name']} norm={o['norm']}"
            assert abs(o["rate"] - 0.003333) < 1e-9, f"{cfg['name']} rate={o['rate']}"
            assert o["noise"] == 0, f"{cfg['name']} noise={o['noise']}"
        else:
            assert cfg["kind"] == "net"
            assert abs(o["norm"] - 1.0) < 1e-12
            assert abs(o["rate"] - 0.001) < 1e-12
            assert o["width"] == 64
    print("[PASS] config invariants: 8 neural + 2 table_ctrl (every=1, ref=ema, decay=0.99, touch=0, table norm=0.0)", flush=True)


def test_geometry_lp_and_nc_parity(manifest_path: str) -> None:
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    by_base: dict[int, list[dict]] = {}
    for r in rows:
        by_base.setdefault(int(r["base_seed"]), []).append(r)
    assert len(by_base) >= 1, "Empty manifest"

    for bs, brows in sorted(by_base.items()):
        keys = sorted((r["prox"], int(r["m"])) for r in brows)
        expected_keys = sorted((p, m) for p in R71.PROX_VALUES for m in R71.M_VALUES)
        assert keys == expected_keys, f"Base {bs} missing keys: {keys}"
        nc_unifs_t29 = []
        for r in sorted(brows, key=lambda x: (x["prox"], int(x["m"]))):
            prox, m = r["prox"], int(r["m"])
            jpath = r["json_path"]
            g = L.Game(jpath)
            assert g.NI == m + 2, f"NI={g.NI} != {m + 2}"
            assert g.A == R71.ACTIONS
            assert g.L == 9 * (m + 1)
            v_range = float((g.value.max() - g.value.min()).item())
            assert abs(v_range - R71.EXPECTED_RANGE) < 1e-12, f"range={v_range}"

            unif = g.legal.double() / g.legal.sum(1, keepdim=True)
            nc_u = float(g.nash_conv(unif))
            nc_unifs_t29.append(nc_u)

            torch.manual_seed(bs + m + (100 if prox == "near" else 0))
            pols = [unif.tolist()]
            t29_vals = [nc_u]
            for _ in range(2):
                logits = torch.randn(g.NI, g.A, dtype=torch.float64)
                p = torch.softmax(torch.where(g.legal, logits, -1e30), dim=1)
                pols.append(p.tolist())
                t29_vals.append(float(g.nash_conv(p)))

            check_code = (
                f"import json, sys, numpy as np\n"
                f"sys.path.insert(0, r'{SCRIPT_DIR}')\n"
                f"import th71_run as R\n"
                f"g = json.loads(open(r'{jpath}', encoding='utf-8').read())\n"
                f"R.verify_geometric_invariants(g)\n"
                f"u_t = np.asarray(g['u_target'], dtype=np.float64)\n"
                f"u_o = np.asarray(g['u_opp'], dtype=np.float64)\n"
                f"dom = float(np.min(u_t[2,:] - np.maximum(u_t[0,:], u_t[1,:])))\n"
                f"assert dom >= {R71.DOM_MARGIN_MIN}, f'dom_margin={{dom}}'\n"
                f"rng_val = float(max(u_t.max(), u_o.max()) - min(u_t.min(), u_o.min()))\n"
                f"assert abs(rng_val - 2.0) < 1e-12, f'range={{rng_val}}'\n"
                f"pi0t, pi0o, pi1, val, nc_ne = R.solve_reduced_bayesian_ne(u_t, u_o, R.P_TARGET)\n"
                f"assert nc_ne < 1e-9, f'nc_ne={{nc_ne}}'\n"
                f"assert pi0o[0] >= {R71.OPP_A0_MIN}, f'opp_a0={{pi0o[0]}}'\n"
                f"assert pi0o[2] <= {R71.OPP_A2_MAX}, f'opp_a2={{pi0o[2]}}'\n"
                f"assert pi0t[2] >= {R71.TARGET_A2_MIN}, f'tgt_a2={{pi0t[2]}}'\n"
                f"pols = json.loads(sys.stdin.read())\n"
                f"t29_vals = {t29_vals!r}\n"
                f"max_err = max(abs(R.nash_conv_np(g, p) - tv) for p, tv in zip(pols, t29_vals))\n"
                f"assert max_err <= 1e-14, f'nc parity err={{max_err}}'\n"
                f"print(f'OK cos={{R.EXPECTED_COS[g[\"prox\"]]:.4f}} beta={{g[\"beta_feat\"]:.6f}} dom={{dom:.4f}} opp_a0={{pi0o[0]:.4f}} opp_a2={{pi0o[2]:.4f}} tgt_a2={{pi0t[2]:.6f}} nc_ne={{nc_ne:.2e}} max_err={{max_err:.2e}}')\n"
            )
            res = subprocess.run(
                [CFR_LAB_PY, "-c", check_code],
                input=json.dumps(pols),
                text=True,
                capture_output=True,
                check=True,
            )
            print(f"  [PASS] base={bs} {prox:4s} M={m:2d}: {res.stdout.strip()}", flush=True)

        spread = max(nc_unifs_t29) - min(nc_unifs_t29)
        assert spread <= R71.NC_UNIF_TOL, f"Base {bs} nc_uniform spread={spread}"
        print(f"[PASS] base={bs} nc_uniform identical across (prox, M): spread={spread:.2e}", flush=True)


def test_smoke_configs(manifest_path: str) -> None:
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    by_key = {(r["prox"], int(r["m"])): r for r in rows}

    for cname in ("far_M1_n0", "near_M16_n1", "table_near_M1", "table_near_M16"):
        cfg = R71.CONFIG_BY_NAME[cname]
        jpath = by_key[(cfg["prox"], cfg["m"])]["json_path"]
        game = L.Game(jpath)
        o = R71._build_trainer_options(cfg)
        o["avg_from"] = 2

        _, _, _, exact = T.run(game, alpha=o["alpha"], every=o["every"], passes=5, keep={5})
        mixed = T.mixed_infosets(game, exact[5])
        keep, kept_avg = {}, {}
        T.learn(
            game,
            list(R71.DEFAULT_TRAIN_SEEDS),
            5,
            o,
            exact,
            mixed,
            keep=keep,
            kept_avg=kept_avg,
            keep_at=(5,),
        )
        for name, d in (("keep", keep), ("kept_avg", kept_avg)):
            assert 5 in d, f"{cname} missing {name}[5]"
            p = d[5]
            assert p.shape == (2, game.NI, game.A)
            assert torch.isfinite(p).all()
            assert (p >= 0.0).all()
            row_sums = p.sum(dim=2)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)
        print(f"  [PASS] smoke 5-pass {cname:16s} (NI={game.NI}): keep & kept_avg valid", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    test_r1_r6_partition()
    test_config_invariants()
    test_geometry_lp_and_nc_parity(args.manifest)
    test_smoke_configs(args.manifest)
    print("[ALL PASS] th71_tests.py", flush=True)


if __name__ == "__main__":
    main()
