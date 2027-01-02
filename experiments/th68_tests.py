"""Unit tests for Theory Batch 28 Topic T68 (th68_run.py).

Run with:
  C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th68_tests.py
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th68_run as R


def test_tree_and_payoff_consistency() -> None:
    """Check 30 leaves/ctx, 12 infosets/ctx, reach sum == 1.0, value in [-1, 1], unique inputs."""
    gdict, meta = R.build_kuhn_game(seed=1251900, c_contexts=R.C_CONTEXTS)
    assert len(gdict["player"]) == R.NI == 12288
    assert len(gdict["value"]) == R.L_LEAVES == 30720
    assert len(gdict["own"]) == R.L_LEAVES == 30720
    assert len(gdict["chance"]) == R.L_LEAVES == 30720
    assert len(gdict["inputs"][0]) == R.FEAT_DIM == 16
    assert gdict["actions"] == R.ACTIONS == 2
    assert meta["unique_inputs"] == R.NI
    assert meta["value_min"] >= -1.0 - 1e-12
    assert meta["value_max"] <= 1.0 + 1e-12
    # Reach under uniform policy sums to 1.0
    pays = R.extract_payoffs_from_game(gdict)
    rs = R.uniform_reach_sum(pays, gdict)
    assert abs(rs - 1.0) < 1e-12, f"uniform_reach_sum={rs}"
    # Check nc_unif and nc_const_best on a 1024-context draw (pre-sweep amended thresholds)
    unif = np.full((R.NI, R.ACTIONS), 0.5, dtype=np.float64)
    nc_u = R.nash_conv_np(pays, unif)
    assert nc_u >= 0.10, f"nc_unif={nc_u} < 0.10"
    cb = R.solve_nc_const_best(pays)
    assert cb["nc_const_best"] >= 0.06, f"nc_const_best={cb['nc_const_best']} < 0.06"
    assert abs(cb["nc_const_best"] - cb["nc_check"]) < 1e-9, (
        f"LP vs policy check gap: {cb['nc_const_best']} vs {cb['nc_check']}"
    )
    print(
        f"[PASS] tree_and_payoff_consistency: NI={R.NI} L={R.L_LEAVES} "
        f"range={meta['payoff_range']:.6f} nc_unif={nc_u:.6f} nc_const_best={cb['nc_const_best']:.6f} "
        f"sdom_min_frac={meta['strict_dom_min_frac']:.4f}"
    )


def test_per_context_identity_independent_tree() -> None:
    """Verify (1/C) sum_c nash_conv_c(pi_c) == exact tree-traversal NashConv on random policies."""
    c_small = 32
    gdict, _ = R.build_kuhn_game(seed=1251901, c_contexts=c_small)
    pays = R.extract_payoffs_from_game(gdict)
    ni = c_small * R.INFOSETS_PER_CTX
    rng = np.random.default_rng(42)

    # Independent general-purpose extensive-form NashConv on serialized JSON
    def tree_nc(pol: np.ndarray) -> float:
        chance = np.asarray(gdict["chance"], dtype=np.float64)
        value = np.asarray(gdict["value"], dtype=np.float64)
        before = gdict["before"]
        player = gdict["player"]
        own = gdict["own"]
        # Realization plan
        x = np.zeros(ni * 2 + 1, dtype=np.float64)
        x[-1] = 1.0
        for i in range(ni):
            b = before[i]
            prev = x[-1] if b < 0 else x[b]
            x[i * 2 + 0] = prev * pol[i, 0]
            x[i * 2 + 1] = prev * pol[i, 1]
        last0 = np.array([leaf[0][-1] for leaf in own], dtype=np.int64)
        last1 = np.array([leaf[1][-1] for leaf in own], dtype=np.int64)
        total = 0.0
        for p in (0, 1):
            g = np.zeros(ni * 2 + 1, dtype=np.float64)
            pay = (value if p == 0 else -value) * chance * x[last1 if p == 0 else last0]
            np.add.at(g, last0 if p == 0 else last1, pay)
            # Process deeper infosets first (h=3 before h=0)
            for i in range(ni - 1, -1, -1):
                if player[i] != p:
                    continue
                best = max(g[i * 2 + 0], g[i * 2 + 1])
                b = before[i]
                g[b if b >= 0 else -1] += best
            total += g[-1]
        return float(total / 2.0)

    for trial in range(5):
        logits = rng.standard_normal((ni, 2))
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        pol = ex / ex.sum(axis=1, keepdims=True)
        nc_ctx = float(R.per_context_nash_conv(pays, pol).mean())
        nc_tr = tree_nc(pol)
        err = abs(nc_ctx - nc_tr)
        assert err < 1e-12, f"trial={trial} err={err}"
    print("[PASS] per_context_identity_independent_tree (max err < 1e-12)")


def test_highs_lp_lower_bound() -> None:
    """Verify nc_const_best <= game.nash_conv(pi_const) - 0 for 200 random context-blind policies."""
    c_small = 64
    gdict, _ = R.build_kuhn_game(seed=1251902, c_contexts=c_small)
    pays = R.extract_payoffs_from_game(gdict)
    cb = R.solve_nc_const_best(pays)
    nc_star = cb["nc_const_best"]
    assert abs(nc_star - cb["nc_check"]) < 1e-10
    rng = np.random.default_rng(7)
    min_gap = float("inf")
    for _ in range(200):
        probs = rng.uniform(0.0, 1.0, size=(R.H_SLOTS, R.N_CARDS))
        pol = np.zeros((c_small, R.H_SLOTS, R.N_CARDS, 2), dtype=np.float64)
        pol[:, :, :, 0] = 1.0 - probs[None, :, :]
        pol[:, :, :, 1] = probs[None, :, :]
        nc = R.nash_conv_np(pays, pol.reshape(-1, 2))
        gap = nc - nc_star
        min_gap = min(min_gap, gap)
        assert gap >= -1e-9, f"Random const policy beat LP optimum! nc={nc} < nc_star={nc_star}"
    print(f"[PASS] highs_lp_lower_bound (200 random const policies, min_gap={min_gap:.6f})")


def test_ema_arms_every_eq_1() -> None:
    """Assert o['every'] == 1 for all ref=ema arms (Critic B1)."""
    arms = R.build_arms(0.01)
    ema_arms = [a for a in arms if a["ref"] == "ema"]
    assert len(ema_arms) == 2
    for a in ema_arms:
        assert a["every"] == 1, f"{a['name']} has every={a['every']}"
        assert a["decay"] == 0.99
    assert {a["share"] for a in ema_arms} == {0.01, 0.05}
    print("[PASS] ema_arms_every_eq_1")


def test_disjoint_18_case_rule_table() -> None:
    """Exhaustive 2 x 3 x 3 = 18-case check of R0-R4b partition (Critic B2)."""
    counts: dict[str, int] = {}
    for g_valid, p0, p1 in itertools.product(
        (False, True),
        ("HELPS", "UNDECIDED", "HURTS"),
        ("HELPS", "UNDECIDED", "HURTS"),
    ):
        res = R.map_combined_outcome(g_valid, p0, p1)
        row = res["row"]
        assert row in {"R0", "R1", "R2", "R3", "R4a", "R4b"}
        counts[row] = counts.get(row, 0) + 1
        if not g_valid:
            assert row == "R0"
        elif p1 == "HURTS":
            assert row == "R3"
        elif p0 == "HELPS" and p1 == "HELPS":
            assert row == "R1"
        elif p0 == "HELPS" and p1 == "UNDECIDED":
            assert row == "R2"
        elif p0 != "HELPS" and p1 == "HELPS":
            assert row == "R4a"
        else:
            assert row == "R4b"
    assert sum(counts.values()) == 18
    assert counts == {"R0": 9, "R1": 1, "R2": 1, "R3": 3, "R4a": 2, "R4b": 2}, f"Bad counts: {counts}"
    print(f"[PASS] disjoint_18_case_rule_table: {counts}")


def test_card_order_inference_and_diagnostics() -> None:
    """Verify infer_card_order_from_game matches exact metadata and diagnostics run cleanly."""
    c_small = 32
    gdict, meta = R.build_kuhn_game(seed=1251903, c_contexts=c_small)
    inferred = R.infer_card_order_from_game(gdict)
    assert np.array_equal(inferred["k_max"], meta["k_max"])
    assert np.array_equal(inferred["k_min"], meta["k_min"])
    assert np.array_equal(inferred["strict_dom_min"], meta["strict_dom_min"])
    pays = R.extract_payoffs_from_game(gdict)
    pol = np.full((c_small * R.INFOSETS_PER_CTX, 2), 0.5, dtype=np.float64)
    rng = np.random.default_rng(123)
    seen = rng.integers(0, 8, size=c_small * R.INFOSETS_PER_CTX)
    diag = R.compute_sparsity_diagnostics(pays, inferred, pol, seen)
    assert abs(diag["nc_mean"] - R.nash_conv_np(pays, pol)) < 1e-12
    assert abs(diag["cb_max_call_err_overall"] - 0.5) < 1e-12
    assert abs(diag["cb_min_fold_err_overall"] - 0.5) < 1e-12
    total_ctx = sum(v["count"] for v in diag["ctx_nc_by_min_cb_visits"].values())
    assert total_ctx == c_small
    print("[PASS] card_order_inference_and_diagnostics")


def test_shared_trainers_untouched() -> None:
    """Ensure t29_learn.py and t94_trainer.py have zero local modifications."""
    lab_root = SCRIPT_DIR.parent
    out = subprocess.check_output(
        ["git", "-C", str(lab_root), "status", "--porcelain", "experiments/t29_learn.py", "experiments/t94_trainer.py"],
        text=True,
    ).strip()
    assert out == "", f"Shared trainer modified:\n{out}"
    print("[PASS] shared_trainers_untouched")


def test_torch_trainer_smoke_and_seen_totals() -> None:
    """Optional fast smoke test using t29-torch venv verifying kept_seen totals, o['every']==1, and torch parity."""
    torch_py = Path("C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe")
    if not torch_py.exists():
        print("[SKIP] torch_trainer_smoke_and_seen_totals (t29-torch missing)")
        return
    c_small = 16
    with tempfile.TemporaryDirectory() as td:
        gpath = Path(td) / "g.json"
        gdict, _ = R.build_kuhn_game(seed=1251904, c_contexts=c_small)
        gpath.write_text(json.dumps(gdict), encoding="utf-8")
        pays = R.extract_payoffs_from_game(gdict)
        nc_unif_np = R.nash_conv_np(pays, np.full((c_small * R.INFOSETS_PER_CTX, 2), 0.5, dtype=np.float64))
        code = f"""
import sys, torch
sys.path.insert(0, r"{SCRIPT_DIR}")
import t29_learn as L, t94_trainer as T, th68_run as R
g = L.Game(r"{gpath}")
assert g.NI == {c_small * 12} and g.L == {c_small * 30}
# Verify (1/C) sum_c nc_c == game.nash_conv(pol) on torch
pol = torch.full((g.NI, g.A), 0.5, dtype=torch.float64)
err = abs(g.nash_conv(pol) - {nc_unif_np!r})
assert err < 1e-12, f"torch parity err={{err}}"
# Verify o['every'] == 1 for EMA arms
for a in R.build_arms(0.01):
    if a['ref'] == 'ema':
        parts = [f"kind:{{a['kind']}}", f"width:{{a['width']}}", "noise:1", "games:64",
                 f"rate:{{a['rate']}}", "end:0.1", "norm:1.0", f"ref:{{a['ref']}}",
                 f"every:{{a['every']}}", "alpha:0.10", f"share:{{a['share']}}",
                 "clip:0.2", "avg:0.99", "avg_from:100", "touch:1", "rounds:2", f"decay:{{a['decay']}}"]
        _, o = T.options(a['name'] + "=" + ",".join(parts))
        assert o['every'] == 1, f"{{a['name']}} every={{o['every']}}"
# Verify kept_seen totals on 3-pass smoke run (64 games/pass -> 192 games; each leaf visits 2 or 3 infosets)
_, o = T.options("smoke=kind:net,width:64,noise:1,games:64,rate:0.001,end:0.1,norm:1.0,ref:ema,every:1,alpha:0.10,share:0.05,clip:0.2,avg:0.99,avg_from:1,touch:1,rounds:2,decay:0.99")
dummy = torch.full((g.NI, g.A), 0.5, dtype=torch.float64)
kept_seen = {{}}
T.learn(g, [1251801, 1251802], 3, o, {{3: dummy}}, torch.zeros(g.NI, dtype=torch.bool), kept_seen=kept_seen, keep_at=(3,))
s = kept_seen[3]
assert s.shape == (2, g.NI)
totals = s.sum(dim=1).tolist()
for tot in totals:
    assert 2 * 3 * 64 <= tot <= 3 * 3 * 64, f"Bad visit total={{tot}}"
print(f"[PASS] torch_trainer_smoke_and_seen_totals (parity_err={{err:.2e}}, totals={{totals}})")
"""
        res = subprocess.run([str(torch_py), "-c", code], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Smoke test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        print(res.stdout.strip())


def main() -> None:
    test_tree_and_payoff_consistency()
    test_per_context_identity_independent_tree()
    test_highs_lp_lower_bound()
    test_ema_arms_every_eq_1()
    test_disjoint_18_case_rule_table()
    test_card_order_inference_and_diagnostics()
    test_shared_trainers_untouched()
    test_torch_trainer_smoke_and_seen_totals()
    print("\nALL T68 UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
