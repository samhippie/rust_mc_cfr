"""Topic T13 pre-run unit tests (NEVER touches reserved test seeds 966,000-966,599).

Checks:
  1. Seed block bounds & disjointness (966,000-966,489, 966,490-966,492, 966,500-966,599).
  2. T13-A Oshi-Zumo builder parity with th07_games (zero writes to T07/), T7 sig dedup loader,
     and live lab-edf5768.exe check on used B_oshi_zumo_1.tree (1M + 10M points).
  3. T13-B non-degenerate D_neither_two_stage generator on used seeds 17001-17005:
       - 17001 properly rejected (pure stage-1) when require_nondeg=True
       - 17002 passes free==[0,0], strictly mixed stage-1, unit event range == 1.0
       - stage-2 infosets strictly event-only (0 nodes in usual subtree)
       - th09_exact.exe vs th_games.run(pdcfr+, 200) exact parity < 1e-13 on used seed 17002
  4. T13-A & T13-B pre-registered reader verdicts on synthetic datasets (YES / NO / CONFIRMED /
     REFUTED / Undecided / censoring / exact power-law equal-time interpolation).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import th_games as G  # noqa: E402
import th07_games as G7  # noqa: E402
import th09_games as M9  # noqa: E402
import th13_games as G13  # noqa: E402
import th13_read as R13  # noqa: E402
import th13_run as U13  # noqa: E402

TMP = G13.HOME / "test_tmp"


def test_seed_blocks() -> None:
    a_games = set(range(G13.T13A_GAME_SEED_START, G13.T13A_GAME_SEED_END + 1))
    a_samp = set(G13.T13A_SAMPLE_SEEDS)
    b_seeds = set(range(G13.T13B_SEED_START, G13.T13B_SEED_END + 1))
    assert min(a_games) >= 966_000 and max(a_games) <= 966_499
    assert min(a_samp) >= 966_000 and max(a_samp) <= 966_499
    assert len(a_samp) == 3
    assert a_games.isdisjoint(a_samp)
    assert min(b_seeds) >= 966_500 and max(b_seeds) <= 966_599
    assert (a_games | a_samp).isdisjoint(b_seeds)
    print("PASS test_seed_blocks")


def test_t13a_builder_and_lab() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    # Use T7 trial seed 941,800 (NEVER 966k)
    rng = np.random.default_rng(941_800)
    params = G7.draw_oshi_zumo_params(rng, "part_b")
    p1 = TMP / "oz_trial.tree"
    g1 = G13.build_oshi_zumo_t13(**params, name="oz_trial", tree_path=p1)
    assert 20 <= len(g1.nodes) <= 1200
    assert p1.exists()
    # Dedup loader against T7 (read-only)
    t07_sigs = G13.load_t07_oshi_zumo_sigs()
    assert len(t07_sigs) >= 20, f"Expected >=20 T7 oshi_zumo sigs, got {len(t07_sigs)}"
    # Verify exact lab-edf5768.exe two-checkpoint output (1M & 10M) on used T7 B_oshi_zumo_1.tree
    used_tree = G13.T07_TREE_DIR / "B_oshi_zumo_1.tree"
    assert used_tree.exists(), f"Missing {used_tree}"
    df, wall, cens = U13.run_lab_sampled_t13a(used_tree, "dcfr:2:0.5:1", [941_410], touches=10_000_000, first=1_000_000, points=1)
    assert not cens and df is not None and len(df) == 2, f"Expected 2 rows (1M, 10M), got {len(df) if df is not None else None}"
    snaps = [int(min((1_000_000, 10_000_000), key=lambda x: abs(np.log(max(float(t), 1.0) / x)))) for t in df["touches"]]
    assert snaps == [1_000_000, 10_000_000], f"Unexpected snaps: {snaps}"
    assert "seconds" in df.columns and (df["seconds"] > 0).all()
    print(f"PASS test_t13a_builder_and_lab (t07_sigs={len(t07_sigs)}, wall={wall:.2f}s)")


def test_t13b_generator_and_th09_parity() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    # Used seed 17001 has pure stage-1 after adding V=0.6*_mat2x2 -> must fail assertion
    failed_17001 = False
    try:
        G13.build_d_neither_nondeg(17001, 0.1, require_nondeg=True)
    except AssertionError:
        failed_17001 = True
    assert failed_17001, "Expected used seed 17001 to fail non-degenerate stage-1 assertion"

    # Used seed 17002 must pass and have unit event range
    g, alone, ev_alone, meta = G13.build_d_neither_nondeg(17002, 0.1, require_nondeg=True)
    assert meta["ok"] and meta["free"] == [0, 0]
    assert abs(ev_alone.range - 1.0) < 1e-12
    assert meta["min_s1_share"] > 0.1

    # Verify stage-2 infosets are strictly event-only (0 nodes in usual subtree)
    kind = g.nodes["kind"]
    edges = g.nodes["edges"]
    info = g.nodes["info"]
    first = np.cumsum(edges) - edges
    usual_root = int(g.child[0])
    ev_root = int(g.child[1])
    usual_infos = set()
    stack = [usual_root]
    while stack:
        u = stack.pop()
        if kind[u] >= 2:
            usual_infos.add(int(info[u]))
        for e in range(int(first[u]), int(first[u] + edges[u])):
            stack.append(int(g.child[e]))
    ev_infos = set()
    stack = [ev_root]
    while stack:
        u = stack.pop()
        if kind[u] >= 2:
            ev_infos.add(int(info[u]))
        for e in range(int(first[u]), int(first[u] + edges[u])):
            stack.append(int(g.child[e]))
    assert len(usual_infos) == 2, f"Expected 2 blind stage-1 infosets in usual subtree, got {len(usual_infos)}"
    assert len(ev_infos - usual_infos) == 8, f"Expected 8 event-only stage-2 infosets, got {len(ev_infos - usual_infos)}"

    # Exact parity between th09_exact.exe and th_games.run(pdcfr+, 200)
    tb = TMP / "d_17002.th09"
    csv_out = TMP / "d_17002.csv"
    M9.write_th09_tree(str(tb), g, 0.1)
    p = subprocess.run(
        [str(U13.TH09_EXE), "pdcfr+", str(tb), "200", "--deltas", "0.1,0.01", "--curve-csv", str(csv_out), "--print-nc"],
        capture_output=True, text=True, check=True,
    )
    import json
    rec = json.loads(p.stdout.strip())
    run_py = G.run(g, G.RULES["pdcfr+"], 200)
    ev_last_py = alone.nash_conv(g.plans(run_py.current())) / 0.1
    ev_avg_py = alone.nash_conv(g.plans(run_py.average())) / 0.1
    diff_last = abs(float(rec["final_ev_last"]) - ev_last_py)
    diff_avg = abs(float(rec["final_ev_avg"]) - ev_avg_py)
    assert diff_last < 1e-13 and diff_avg < 1e-13, f"Parity mismatch: last={diff_last:.2e}, avg={diff_avg:.2e}"
    print(f"PASS test_t13b_generator_and_th09_parity (diff_last={diff_last:.2e}, diff_avg={diff_avg:.2e})")


def _synth_t13a_df(n_trees: int, ratio_10m: float, wall_flr_mult: float = 1.0, n_cens: int = 0) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(12345)
    for i in range(n_trees):
        cens = i < n_cens
        base_1m = 1e-4 * (1.0 + 0.1 * i)
        # Power-law slope -2: err(N) = c * N^{-2} -> err(10M) = err(1M) / 100
        jitter = float(np.exp(rng.normal(0.0, 0.03)))
        for s in (1, 2, 3):
            for arm, mult, wm in (("fading", 1.0, 1.0), ("floored", ratio_10m * jitter, wall_flr_mult)):
                for bud, scale in ((1_000_000, 1.0), (10_000_000, 0.01)):
                    rows.append({
                        "tree": f"T{i:02d}", "game_seed": i, "nodes_tree": 400, "rot": 0, "kappa": 0.01,
                        "arm": arm, "seed": s, "nodes": bud, "actual_touches": bud, "steps": bud // 10,
                        "seconds": (0.05 if bud == 1_000_000 else 0.5) * wm,
                        "error": base_1m * scale * mult, "error_last": 0.0,
                        "wall_s": 1.5 * wm, "censored": cens,
                    })
    return pd.DataFrame(rows)


def test_t13a_reader() -> None:
    s_yes, pg_yes = R13.read_t13a(_synth_t13a_df(16, 1.50, wall_flr_mult=1.10))
    assert s_yes["verdict"] == "YES", s_yes
    # Exact power-law slope -2: if floored is 1.10x slower, at equal time floored gets 1/1.10 nodes -> 1.10^2 = 1.21x MORE error!
    # So equal-time ratio should be ~ 1.50 * 1.21 = 1.815
    assert abs(s_yes["equal_time_wall_s"]["geo_mean_ratio"] / s_yes["equal_nodes"]["10000000"]["geo_mean_ratio"] - 1.21) < 0.01
    assert abs(s_yes["equal_time_solver_sec"]["geo_mean_ratio"] / s_yes["equal_nodes"]["10000000"]["geo_mean_ratio"] - 1.21) < 0.01
    assert s_yes["emp_settled_count"] == 16

    s_no, _ = R13.read_t13a(_synth_t13a_df(16, 1.02))
    assert s_no["verdict"] == "NO", s_no

    s_mid, _ = R13.read_t13a(_synth_t13a_df(16, 1.20))
    assert s_mid["verdict"] == "Undecided", s_mid

    s_lown, _ = R13.read_t13a(_synth_t13a_df(8, 1.50))
    assert s_lown["verdict"] == "Undecided", s_lown

    s_cens, _ = R13.read_t13a(_synth_t13a_df(16, 1.50, n_cens=4))
    assert s_cens["verdict"] == "Undecided", s_cens
    print("PASS test_t13a_reader")


def _synth_t13b_rows(slopes: list[float], n_cens: int = 0) -> list[dict]:
    rows = []
    eps_list = [0.1, 10.0 ** -1.5, 0.01]
    for i, sl in enumerate(slopes):
        for e in eps_list:
            cens = (i < n_cens) and (e == 0.01)
            w = 5_000_000 if cens else int(round(10.0 * ((1.0 / e) ** sl)))
            rows.append({
                "seed": 1000 + i, "eps": e, "horizon": 5_000_000, "steps": w,
                "deltas": [0.1, 0.01, 1e-3, 1e-4],
                "wait_last": [max(1, w // 2), w, w, w],
                "cens_last": [False, cens, cens, cens],
                "first_last": [1, max(1, w // 2), w, w],
                "wait_avg": [1, max(1, w // 2), w, w],
                "cens_avg": [False, False, False, False],
                "final_ev_last": 1e-8, "final_ev_avg": 1e-8, "final_nc_last": 1e-9,
                "max_burst_last": 0.0, "max_burst_step": 0, "elapsed_ms": 10.0,
            })
    return rows


def test_t13b_reader() -> None:
    # 12/12 ~ 2.0 -> CONFIRMED
    s_ok, _, _ = R13.read_t13b(_synth_t13b_rows([2.0 + 0.02 * (i - 5.5) for i in range(12)]))
    assert s_ok["verdict"] == "CONFIRMED O(1/eps^2)", s_ok
    assert s_ok["n_slopes_ge_160"] == 12

    # 9/12 ~ 1.0, 3/12 ~ 2.0 (bimodal like T11-A) -> Undecided
    s_bi, _, _ = R13.read_t13b(_synth_t13b_rows([1.0] * 9 + [2.0] * 3))
    assert s_bi["verdict"] == "Undecided", s_bi

    # 12/12 ~ 1.0 -> REFUTED
    s_ref, _, _ = R13.read_t13b(_synth_t13b_rows([1.0 + 0.02 * (i - 5.5) for i in range(12)]))
    assert s_ref["verdict"] == "REFUTED (~1/eps persists)", s_ref

    # 9/12 >= 1.60, 3/12 = 1.50 (mean ~ 1.88, CI inside [1.75, 2.25]?) -> fails >=10/12 check -> Undecided
    s_cnt, _, _ = R13.read_t13b(_synth_t13b_rows([2.05] * 9 + [1.55] * 3))
    assert s_cnt["n_slopes_ge_160"] == 9 and s_cnt["verdict"] == "Undecided", s_cnt

    # 3/12 censored (> 20%) -> Undecided
    s_cens, _, _ = R13.read_t13b(_synth_t13b_rows([2.0] * 12, n_cens=3))
    assert s_cens["verdict"] == "Undecided", s_cens
    print("PASS test_t13b_reader")


def main() -> None:
    try:
        test_seed_blocks()
        test_t13a_builder_and_lab()
        test_t13b_generator_and_th09_parity()
        test_t13a_reader()
        test_t13b_reader()
        print("ALL T13 UNIT TESTS PASSED")
    finally:
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
