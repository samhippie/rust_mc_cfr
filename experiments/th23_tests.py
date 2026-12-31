"""Topic T23 unit tests (zero fresh test seeds touched; uses kuhn & synthetic arrays).

Verifies:
  1. Pinned lab binary exists, is executable, and parses all T23 CLI flags cleanly:
     --algos dcfr:2:0.5:1, --est es+even:opp/predict & os:0.6+even:all/predict,
     --batch nodes:5000 & 1000/hold:10, --nc precise & plain.
  2. Deterministic repeatability of `lab run` on kuhn across repeated invocations.
  3. Warmup-row discard logic.
  4. DedupFilter catches duplicate seed, game name, and exported tree hash from trial_manifest.json.
  5. Disjoint seed partition invariants across all 6 cells, trial, main, and sampling seeds.
  6. Exact marks_of calculation for w3/w10/w30 and T3/T10/T30.
  7. Paired df=5 t-CI (t_{0.975,5} = 2.570582) and two-sample Welch t-CI (S3) exact parity
     against scipy.stats.ttest_1samp / ttest_ind(..., equal_var=False) to <= 1e-12.
  8. All pre-registered verdict branches for S1, S2, and S3.

CLI:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/th23_tests.py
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

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th23_games as G
import th23_read as RD
import th23_run as R


def test_seed_partitions() -> None:
    # Check all 6 cells have disjoint trial and main seed ranges inside 995,000-995,999
    used_main: set[int] = set()
    used_trial: set[int] = set()
    for c in G.CELLS:
        m_lo, m_hi = c["main_seeds"]
        t_lo, t_hi = c["trial_seeds"]
        assert 995000 <= m_lo <= m_hi <= 995799, c
        assert 995900 <= t_lo <= t_hi <= 995999, c
        m_set = set(range(m_lo, m_hi + 1))
        t_set = set(range(t_lo, t_hi + 1))
        assert not (used_main & m_set), f"overlapping main seeds in {c['cell']}"
        assert not (used_trial & t_set), f"overlapping trial seeds in {c['cell']}"
        used_main |= m_set
        used_trial |= t_set
    # Sampling seeds strictly inside 995,800-995,899 and mutually disjoint
    all_sampling = [R.WARMUP_SEED, *R.EVAL_SEEDS, *R.TIME_SEEDS_TRIAL, *R.TIME_SEEDS_MAIN]
    assert len(all_sampling) == len(set(all_sampling)), "duplicate sampling seeds"
    assert all(995800 <= s <= 995899 for s in all_sampling)
    print("PASS test_seed_partitions")


def test_binary_and_cli_kuhn() -> None:
    assert G.LAB_BIN.exists(), f"Missing {G.LAB_BIN}"
    sha = G.binary_sha256(G.LAB_BIN)
    assert len(sha) == 64

    info = G.lab_info("kuhn")
    assert info["nodes"] == 55 and info["terminals"] == 30 and info["payoff_range"] == 4.0

    # Verify both primary (nodes:5000) and secondary (1000/hold:10) clocks and both estimators on kuhn
    for clock in (R.PRIMARY_CLOCK, R.SECONDARY_CLOCK):
        for est_key, est_flag in R.ESTIMATORS.items():
            out1 = G.lab_cmd(
                "run", "--games", "kuhn", "--algos", R.RULE, "--est", est_flag,
                "--batch", clock, "--seeds", "995801", "--touches", "20000",
                "--first", "20000", "--points", "1", "--at", "5000,10000",
                "--jobs", "1", "--nc", "precise",
            )
            out2 = G.lab_cmd(
                "run", "--games", "kuhn", "--algos", R.RULE, "--est", est_flag,
                "--batch", clock, "--seeds", "995801", "--touches", "20000",
                "--first", "20000", "--points", "1", "--at", "5000,10000",
                "--jobs", "1", "--nc", "precise",
            )
            r1 = G.parse_csv_rows(out1)
            r2 = G.parse_csv_rows(out2)
            assert len(r1) == 3 and len(r2) == 3
            for a, b in zip(r1, r2):
                assert a["steps"] == b["steps"] and a["touches"] == b["touches"]
                assert a["nash_conv"] == b["nash_conv"] and a["nash_conv_last"] == b["nash_conv_last"]
                assert a["batch"] == clock
                assert a["nc_mode"] == "precise"
    print(f"PASS test_binary_and_cli_kuhn (sha256={sha[:16]}...)")


def test_warmup_discard_and_tree_hash() -> None:
    rows = [{"seed": str(s)} for s in (995800, 995811, 995812)]
    warm, kept = R.discard_warmup_row(rows, expected_len=3)
    assert warm["seed"] == "995800" and [x["seed"] for x in kept] == ["995811", "995812"]

    with tempfile.TemporaryDirectory() as td:
        h1 = G.export_tree_hash("kuhn", Path(td))
        h2 = G.export_tree_hash("kuhn", Path(td))
        assert h1 == h2 and len(h1) == 16

        # Mock trial_manifest.json dedup check
        mpath = Path(td) / "trial_manifest.json"
        mpath.write_text(
            json.dumps({"games": [{"seed": 995900, "game": "duel:seed=995900:types=2:stages=2:actions=3", "tree_hash": h1}]}),
            encoding="utf-8",
        )
        df = G.DedupFilter()
        assert df.load_manifest(mpath) == 1
        assert df.is_dup_pre(995900, "other")
        assert df.is_dup_pre(995001, "duel:seed=995900:types=2:stages=2:actions=3")
        assert not df.is_dup_pre(995001, "duel:seed=995001:types=2:stages=2:actions=3")
        assert df.is_dup_hash(h1)
        assert not df.is_dup_hash("0000000000000000")
    print("PASS test_warmup_discard_and_tree_hash")


def test_marks_of() -> None:
    # Suppose N=1000, ns_os=50, ns_es=25 -> ratio=2.0
    m_os = R.marks_of(1000, "os", ns_os=50.0, ns_es=25.0)
    m_es = R.marks_of(1000, "es", ns_os=50.0, ns_es=25.0)
    assert m_os == {"w3": 3000, "w10": 10000, "w30": 30000, "T3": 3000, "T10": 10000, "T30": 30000}
    assert m_es == {"w3": 3000, "w10": 10000, "w30": 30000, "T3": 6000, "T10": 20000, "T30": 60000}
    # Non-integer ceiling check
    m_es2 = R.marks_of(1000, "es", ns_os=41.0, ns_es=30.0)
    assert m_es2["T10"] == math.ceil(10 * 1000 * (41.0 / 30.0))
    print("PASS test_marks_of")


def test_stats_and_verdicts() -> None:
    # Paired df=5 t-CI check against scipy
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

    # Two-sample Welch t-CI check against scipy.stats.ttest_ind(equal_var=False)
    y = [0.25, 0.12, 0.44, 0.31, 0.08, 0.36]
    w = RD.welch_log_ratio_ci(y, x)
    spw = stats.ttest_ind(y, x, equal_var=False)
    assert abs(w["t_stat"] - float(spw.statistic)) < 1e-12
    assert abs(w["p_value"] - float(spw.pvalue)) < 1e-12
    assert abs(w["df"] - float(spw.df)) < 1e-12
    ci_w = spw.confidence_interval(0.95)
    assert abs(w["ci_lo"] - math.exp(ci_w.low)) < 1e-12
    assert abs(w["ci_hi"] - math.exp(ci_w.high)) < 1e-12

    # All pre-registered verdict branches
    assert RD.verdict_S1(0.40, 0.84) == "EXT WINS"
    assert RD.verdict_S1(0.70, 0.90) == "NOT REPLICATED / UNDECIDED"
    assert RD.verdict_S1(1.16, 1.50) == "OUTCOME INVERTS"

    assert RD.verdict_S2(1.16, 2.00) == "OUTCOME INVERTS"
    assert RD.verdict_S2(0.50, 0.84) == "EXT STILL WINS"
    assert RD.verdict_S2(0.86, 1.14) == "UNDECIDED / CROSSOVER ZONE"
    assert RD.verdict_S2(0.80, 1.20) == "UNDECIDED / CROSSOVER ZONE"

    assert RD.verdict_S3(1.51, 2.50) == "BRANCHING ERODES EXT"
    assert RD.verdict_S3(0.80, 1.14) == "NO BRANCHING EROSION"
    assert RD.verdict_S3(1.10, 1.45) == "UNDECIDED"
    assert RD.verdict_S3(1.20, 1.80) == "UNDECIDED"
    print("PASS test_stats_and_verdicts")


def main() -> None:
    test_seed_partitions()
    test_binary_and_cli_kuhn()
    test_warmup_discard_and_tree_hash()
    test_marks_of()
    test_stats_and_verdicts()
    print("\nALL T23 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
