"""Topic T25 unit tests (zero fresh test seeds touched; uses kuhn & synthetic arrays).

Verifies:
  1. Disjoint seed partition invariants across all 4 cells (main 998,000-998,799,
     sampling/timing 998,800-998,899, trial 998,900-998,999) and duel.rs 5e6 terminal cap.
  2. Pinned lab binary exists, is executable, and parses all T25 CLI flags cleanly:
     --algos dcfr:2:0.5:1 & cfr+, --est es+even:opp/predict & os:0.6+even:all/predict,
     --batch nodes:5000, --nc plain & precise.
  3. Export & cached `.tree` loading (`file:<path>` -> `GameTree::load`):
     - `lab info file:<path>` matches `lab info kuhn` identically.
     - `lab run --games file:<path>` matches `lab run --games kuhn` bit-for-bit across
       `cfr+` full screen and `dcfr:2:0.5:1` (`es` and `os`, `plain` and `precise`).
     - `|plain - precise| <= 1e-12` on `kuhn`.
  4. Warmup-row discard logic.
  5. DedupFilter catches duplicate seed, game name, and exported tree hash from BOTH
     `trial_manifest.json` AND `results/th23-games.csv` (36 T23 rows).
  6. Exact `marks_of` calculation for `{T1, T3, T10, w10}` and capped `timing_touches == 4_000_000`.
  7. Paired `df = 5` `t`-CI (`t_{0.975,5} = 2.570582`) exact parity against `scipy.stats.ttest_1samp`
     to `<= 1e-12`.
  8. All pre-registered verdict branches for `V1`-`V4`.

CLI:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/th25_tests.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th25_games as G
import th25_read as RD
import th25_run as R


def test_seed_partitions_and_grid() -> None:
    assert len(G.CELLS) == 4
    expected_specs = {
        "s2_a16": (2, 16, 256, 2_359_296),
        "s3_a5":  (3,  5, 125, 1_687_500),
        "s4_a3":  (4,  3,  81, 2_125_764),
        "s5_a2":  (5,  2,  32,   995_328),
    }
    used_main: set[int] = set()
    used_trial: set[int] = set()
    for c in G.CELLS:
        s, a, leaves, max_t = expected_specs[c["cell"]]
        assert (c["stages"], c["actions"], c["es_leaves"], c["max_terminals"]) == (s, a, leaves, max_t), c
        assert c["types"] == 2
        assert c["max_terminals"] <= 5_000_000, c
        m_lo, m_hi = c["main_seeds"]
        t_lo, t_hi = c["trial_seeds"]
        assert 998000 <= m_lo <= m_hi <= 998799, c
        assert 998900 <= t_lo <= t_hi <= 998999, c
        m_set = set(range(m_lo, m_hi + 1))
        t_set = set(range(t_lo, t_hi + 1))
        assert not (used_main & m_set), f"overlapping main seeds in {c['cell']}"
        assert not (used_trial & t_set), f"overlapping trial seeds in {c['cell']}"
        used_main |= m_set
        used_trial |= t_set
    all_sampling = [R.WARMUP_SEED, *R.EVAL_SEEDS, *R.TIME_SEEDS_TRIAL, R.TIME_SEED_MAIN]
    assert len(all_sampling) == len(set(all_sampling)), "duplicate sampling seeds"
    assert all(998800 <= s <= 998899 for s in all_sampling)
    assert len(R.EVAL_SEEDS) == 3
    assert R.TIMING_TOUCHES == 4_000_000
    print("PASS test_seed_partitions_and_grid")


def test_tree_cache_and_cli_kuhn() -> None:
    assert G.LAB_BIN.exists(), f"Missing {G.LAB_BIN}"
    sha = G.binary_sha256(G.LAB_BIN)
    assert len(sha) == 64

    info_direct = G.lab_info("kuhn")
    assert info_direct["nodes"] == 55 and info_direct["terminals"] == 30 and info_direct["payoff_range"] == 4.0

    with tempfile.TemporaryDirectory() as td:
        tpath = Path(td) / "kuhn_cached.tree"
        h1 = G.lab_export("kuhn", tpath)
        h2 = G.file_sha256_prefix(tpath, 16)
        assert h1 == h2 and len(h1) == 16
        tspec = G.tree_file_spec(tpath)

        # Verify lab info on cached file: path matches direct kuhn identically
        info_cached = G.lab_info(tspec)
        for k in (
            "nodes", "terminals", "chance_nodes", "infosets_p1", "infosets_p2",
            "infosets", "actions_total", "max_actions", "depth", "payoff_min",
            "payoff_max", "payoff_range", "uniform_nash_conv",
        ):
            assert info_cached[k] == info_direct[k], (k, info_cached[k], info_direct[k])

        # Verify cfr+ full screen parity between direct kuhn and cached .tree
        scr_direct = G.screen_unsettled("kuhn", info_direct["payoff_range"], steps=25, algo="cfr+")
        scr_cached = G.screen_unsettled(tspec, info_cached["payoff_range"], steps=25, algo="cfr+")
        assert scr_direct["screen_nash_conv"] == scr_cached["screen_nash_conv"]
        assert scr_direct["screen_nash_conv_last"] == scr_cached["screen_nash_conv_last"]
        assert scr_cached["unsettled"] is True

        # Verify dcfr:2:0.5:1 es/os bit-for-bit parity (direct vs cached .tree) AND plain vs precise <= 1e-12
        for est_key, est_flag in R.ESTIMATORS.items():
            out_dir = G.lab_cmd(
                "run", "--games", "kuhn", "--algos", R.RULE, "--est", est_flag,
                "--batch", R.PRIMARY_CLOCK, "--seeds", "998801", "--touches", "20000",
                "--first", "20000", "--points", "1", "--at", "5000,10000",
                "--jobs", "1", "--nc", "plain",
            )
            out_cache_plain = G.lab_cmd(
                "run", "--games", tspec, "--algos", R.RULE, "--est", est_flag,
                "--batch", R.PRIMARY_CLOCK, "--seeds", "998801", "--touches", "20000",
                "--first", "20000", "--points", "1", "--at", "5000,10000",
                "--jobs", "1", "--nc", "plain",
            )
            out_cache_prec = G.lab_cmd(
                "run", "--games", tspec, "--algos", R.RULE, "--est", est_flag,
                "--batch", R.PRIMARY_CLOCK, "--seeds", "998801", "--touches", "20000",
                "--first", "20000", "--points", "1", "--at", "5000,10000",
                "--jobs", "1", "--nc", "precise",
            )
            r_dir = G.parse_csv_rows(out_dir)
            r_pl = G.parse_csv_rows(out_cache_plain)
            r_pr = G.parse_csv_rows(out_cache_prec)
            assert len(r_dir) == len(r_pl) == len(r_pr) == 3
            for a, b, c in zip(r_dir, r_pl, r_pr):
                # Direct vs cached .tree: bit-for-bit identical
                assert a["steps"] == b["steps"] and a["touches"] == b["touches"]
                assert a["nash_conv"] == b["nash_conv"] and a["nash_conv_last"] == b["nash_conv_last"]
                assert a["value"] == b["value"]
                assert b["game"] == tspec
                assert b["nc_mode"] == "plain" and c["nc_mode"] == "precise"
                # Plain vs precise: exact same trajectory, |plain - precise| <= 1e-12
                assert b["steps"] == c["steps"] and b["touches"] == c["touches"]
                assert abs(float(b["nash_conv"]) - float(c["nash_conv"])) <= 1e-12
                assert abs(float(b["nash_conv_last"]) - float(c["nash_conv_last"])) <= 1e-12

    print(f"PASS test_tree_cache_and_cli_kuhn (sha256={sha[:16]}...)")


def test_warmup_discard_and_dedup() -> None:
    rows = [{"seed": str(s)} for s in (998800, 998811, 998812)]
    warm, kept = R.discard_warmup_row(rows, expected_len=3)
    assert warm["seed"] == "998800" and [x["seed"] for x in kept] == ["998811", "998812"]

    with tempfile.TemporaryDirectory() as td:
        mpath = Path(td) / "trial_manifest.json"
        mpath.write_text(
            json.dumps({
                "games": [{
                    "seed": 998900,
                    "game": "duel:seed=998900:types=2:stages=2:actions=16",
                    "tree_hash": "deadbeef01234567",
                }]
            }),
            encoding="utf-8",
        )
        df = G.DedupFilter()
        assert df.load_manifest(mpath) == 1
        assert G.T23_GAMES_CSV.exists(), f"Missing {G.T23_GAMES_CSV}"
        assert df.load_csv(G.T23_GAMES_CSV) == 36
        assert df.loaded_count == 37
        # Trial entry caught
        assert df.is_dup_pre(998900, "other")
        assert df.is_dup_pre(998001, "duel:seed=998900:types=2:stages=2:actions=16")
        assert df.is_dup_hash("deadbeef01234567")
        # T23 entry caught (first row of th23-games.csv: seed 995000, hash 22bf50205ad817ad)
        assert df.is_dup_pre(995000, "other")
        assert df.is_dup_hash("22bf50205ad817ad")
        # Fresh entry passes
        assert not df.is_dup_pre(998000, "duel:seed=998000:types=2:stages=2:actions=16")
        assert not df.is_dup_hash("0000000000000000")
    print("PASS test_warmup_discard_and_dedup")


def test_marks_of() -> None:
    m_os = R.marks_of(1000, "os", ns_os=50.0, ns_es=25.0)
    m_es = R.marks_of(1000, "es", ns_os=50.0, ns_es=25.0)
    assert m_os == {"w10": 10000, "T1": 1000, "T3": 3000, "T10": 10000}
    assert m_es == {"w10": 10000, "T1": 2000, "T3": 6000, "T10": 20000}
    m_es2 = R.marks_of(1000, "es", ns_os=41.0, ns_es=30.0)
    assert m_es2["T10"] == math.ceil(10 * 1000 * (41.0 / 30.0))
    assert m_es2["T1"] == math.ceil(1 * 1000 * (41.0 / 30.0))
    assert m_es2["T3"] == math.ceil(3 * 1000 * (41.0 / 30.0))
    print("PASS test_marks_of")


def test_stats_and_verdicts() -> None:
    x = [-0.42, -0.35, -0.51, -0.28, -0.47, -0.39]
    res = RD.paired_log_t_ci(x)
    assert res["df"] == 5
    assert abs(res["t_crit"] - 2.570581835636314) < 1e-12
    sp = stats.ttest_1samp(x, 0.0)
    assert abs(res["t_stat"] - float(sp.statistic)) < 1e-12
    assert abs(res["p_value"] - float(sp.pvalue)) < 1e-12
    ci_sp = sp.confidence_interval(0.95)
    assert abs(res["ci_lo"] - math.exp(ci_sp.low)) < 1e-12
    assert abs(res["ci_hi"] - math.exp(ci_sp.high)) < 1e-12

    assert RD.verdict_V(1.16, 2.00) == "OUTCOME INVERTS"
    assert RD.verdict_V(0.50, 0.84) == "EXT STILL WINS"
    assert RD.verdict_V(0.86, 1.14) == "UNDECIDED / CROSSOVER ZONE"
    assert RD.verdict_V(0.80, 1.20) == "UNDECIDED / CROSSOVER ZONE"
    assert RD.verdict_V(float("nan"), float("nan")) == "TRIAL_ONLY"
    print("PASS test_stats_and_verdicts")


def main() -> None:
    test_seed_partitions_and_grid()
    test_tree_cache_and_cli_kuhn()
    test_warmup_discard_and_dedup()
    test_marks_of()
    test_stats_and_verdicts()
    print("\nALL T25 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
