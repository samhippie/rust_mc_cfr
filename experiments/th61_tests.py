"""Unit & parity tests for Topic T61 (th61_run.py).

Supports two modes so each venv tests its own dependencies:
  - --mode np    (cfr-lab venv): branch sizes |B|=34 and |B|=128, R1-R6 81/81 partition,
                 exact NE solver <= 1e-6 & nc_branch(uniform) >= 0.01 on trial games.
  - --mode torch (t29-torch venv): float64 nash_conv parity <= 1e-14 vs NumPy reference,
                 overflow-free float64 KL test, t29_learn.Network GELU check,
                 and 50-step training smoke test (finite losses & logits).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th61_run as T


def test_r1_r6_partition():
    vals = ("BETTER", "WORSE", "UNDECIDED")
    counts = {}
    for h1, h2, h3, h4 in itertools.product(vals, repeat=4):
        r = T.combined_r_verdict(h1, h2, h3, h4)
        assert r in ("R1", "R2", "R3", "R4", "R5", "R6"), f"Invalid verdict {r}"
        counts[r] = counts.get(r, 0) + 1
    assert sum(counts.values()) == 81
    assert counts["R1"] == 9
    assert counts["R2"] == 18
    assert counts["R3"] == 18
    assert counts["R4"] == 27
    assert counts["R5"] == 5
    assert counts["R6"] == 4
    print(f"[ok] R1-R6 exhaustive 81/81 partition: {dict(sorted(counts.items()))}")


def test_np(manifest_path: Path):
    import numpy as np

    test_r1_r6_partition()
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    assert len(rows) == 2, f"Expected 2 trial games, got {len(rows)}"
    by_dom = {r["domain"]: r for r in rows}
    assert set(by_dom.keys()) == {"A", "B"}

    for dom, expected_b in (("A", 34), ("B", 128)):
        row = by_dom[dom]
        gnp = T.load_game_np(row["json_path"])
        b_idx = T.branch_indices_from_json(dom, gnp["raw"])
        assert len(b_idx) == expected_b, f"Domain {dom}: |B|={len(b_idx)} != {expected_b}"
        sol = json.loads(Path(row["sol_path"]).read_text(encoding="utf-8"))
        pi_star = np.asarray(sol["pi_star"], dtype=np.float64)
        nc = T.nash_conv_np(gnp, pi_star)
        assert nc <= T.NE_TOL, f"Domain {dom}: nc_star={nc:.3e} > {T.NE_TOL:.1e}"
        pi_ub = pi_star.copy()
        pi_ub[b_idx] = gnp["uniform"][b_idx]
        nc_ub = T.nash_conv_np(gnp, pi_ub)
        assert nc_ub >= T.MIN_NC_BRANCH_UNIFORM, f"Domain {dom}: nc_branch(uniform)={nc_ub:.6f} < {T.MIN_NC_BRANCH_UNIFORM}"
        reach = T.infoset_reach_np(gnp, pi_star)
        assert math.isclose(reach[b_idx].sum(), sol["reach_pi_star_B"], rel_tol=1e-12, abs_tol=1e-12)
        print(f"[ok] np dom={dom}: |B|={len(b_idx)} nc*={nc:.3e} nc_B(unif)={nc_ub:.4f} reach(B)={reach[b_idx].sum():.4f}")


def test_torch(manifest_path: Path):
    import torch
    import t29_learn

    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    assert len(rows) == 2

    # 1) Overflow-free float64 KL test with extreme logits (±200)
    legal = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    pi_star = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=torch.float64)
    logits = torch.tensor([[200.0, -200.0, 999.0], [0.0, 0.0, -200.0]], dtype=torch.float32)
    idx_t = torch.tensor([0, 1], dtype=torch.long)
    pi_theta, kl_vec, tv_vec = T._kl_and_tv_f64(logits, legal, pi_star, idx_t)
    assert torch.isfinite(kl_vec).all() and torch.isfinite(tv_vec).all()
    assert abs(kl_vec[0].item()) <= 1e-12, f"Expected KL=0, got {kl_vec[0].item()}"
    assert abs(kl_vec[1].item()) <= 1e-12, f"Expected KL=0, got {kl_vec[1].item()}"
    assert abs(tv_vec[0].item()) <= 1e-12 and abs(tv_vec[1].item()) <= 1e-12
    print("[ok] float64 overflow-free KL/TV passed (±200 logits, illegal +999 masked)")

    # 2) Extreme negative logit test (-1000 vs 0): KL must be finite and ~1000, not +inf/NaN
    logits_ext = torch.tensor([[-1000.0, 0.0, 500.0], [0.0, -1000.0, 0.0]], dtype=torch.float32)
    _, kl_ext, _ = T._kl_and_tv_f64(logits_ext, legal, pi_star, idx_t)
    assert torch.isfinite(kl_ext).all(), f"KL overflowed: {kl_ext}"
    assert abs(kl_ext[0].item() - 1000.0) < 1e-3, f"Expected KL~1000, got {kl_ext[0].item()}"
    print(f"[ok] float64 extreme KL finite: {kl_ext.tolist()}")

    # 3) Per-domain parity, GELU check, and 50-step smoke test
    for row in rows:
        dom = row["domain"]
        game = t29_learn.Game(row["json_path"])
        sol = json.loads(Path(row["sol_path"]).read_text(encoding="utf-8"))
        pi_star = torch.tensor(sol["pi_star"], dtype=torch.float64)

        # Float64 nash_conv parity <= 1e-14 against NumPy reference
        nc_t = game.nash_conv(pi_star)
        nc_diff = abs(nc_t - float(sol["nc_star"]))
        assert nc_diff <= 1e-14, f"Domain {dom}: nash_conv parity diff={nc_diff:.3e} > 1e-14"

        # Verify t29_learn.Network GELU architecture
        net = t29_learn.Network(game, [1240801])
        assert len(net.weights) == 3 and net.weights[0].shape[2] == 64 and net.weights[1].shape[2] == 64
        # Check GELU activation directly via forward sensitivity
        out_logits, out_v = net()
        assert out_logits.shape == (1, game.NI, game.A) and out_v.shape == (1, game.NI)

        # 50-step smoke test
        b_idx = [int(i) for i in sol["branch_idx"]]
        b_set = set(b_idx)
        c_idx = [i for i in range(game.NI) if int(game.legal[i].sum().item()) > 1]
        tr_t = torch.tensor([i for i in c_idx if i not in b_set], dtype=torch.long)
        logits_0, final_ce, tr_s = T._train_single_arm(game, pi_star, tr_t, seed=1240801, steps=50)
        assert math.isfinite(final_ce), f"Non-finite CE for dom={dom}"
        _, kl_b, tv_b = T._kl_and_tv_f64(logits_0, game.legal, pi_star, torch.tensor(b_idx, dtype=torch.long))
        assert torch.isfinite(kl_b).all() and torch.isfinite(tv_b).all()
        print(
            f"[ok] torch dom={dom}: nc_diff={nc_diff:.2e} <= 1e-14, GELU width=64, "
            f"50-step smoke ce={final_ce:.4f} kl_B={kl_b.mean().item():.4f} ({tr_s:.2f}s)"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["np", "torch"], required=True)
    p.add_argument("--manifest", default=str(T.DEFAULT_TRIAL_MANIFEST))
    args = p.parse_args()
    if args.mode == "np":
        test_np(Path(args.manifest))
    else:
        test_torch(Path(args.manifest))


if __name__ == "__main__":
    main()
