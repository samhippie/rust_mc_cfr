"""Topic T29: Comprehensive unit tests for p2_rare & two_sided games, shared dedup,
lab-cb01a5a.exe exact/sampled (es + os) CLI, censorship handling, df = 7 t-CI, and Z1/Z2/Z3 verdicts.

Uses only synthetic seeds outside 1,204,000-1,204,999 (e.g. 429100, 429200) inside tempfile.TemporaryDirectory().

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe via th_slot.py):
    python experiments/th29_tests.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def run_all_tests() -> None:
    import numpy as np
    import pandas as pd
    from scipy import stats

    import th_games as G
    import th29_games as G29
    import th29_run as R29
    import th29_read as RD29

    # 1. payoff_matrix validation guard & analytical NE across p2_rare (including q2 == 0.50!) & two_sided
    for q1, q2 in (
        (0.30, 0.50), (0.45, 0.50), (0.37, 0.20), (0.42, 0.02),  # p2_rare (q2 == 0.50 allowed!)
        (0.50, 0.35),                                             # symmetric guard (q1 == 0.50 allowed!)
        (0.35, 0.35 * 1.15), (0.35, 0.35 * 0.85),                 # two_sided top
        (0.02, 0.02 * 1.15), (0.02, 0.02 * 0.85),                 # two_sided bottom
    ):
        for p0 in (0, 1):
            for p1 in (0, 1):
                M = G29.payoff_matrix(q1, q2, p0, p1)
                assert abs(float(M.max()) - 1.0) <= 1e-15
                assert abs(float(M.min()) - (-1.0)) <= 1e-15
                assert abs(float(M.max() - M.min()) - 2.0) <= 1e-15
                x1 = np.array([q1, 1.0 - q1]) if p0 == 0 else np.array([1.0 - q1, q1])
                x2 = np.array([q2, 1.0 - q2]) if p1 == 0 else np.array([1.0 - q2, q2])
                v_star = G29.analytical_ne_value(q1, q2)
                assert np.max(np.abs((M @ x2) - v_star)) <= 1e-14
                assert np.max(np.abs((x1 @ M) - v_star)) <= 1e-14

    for bad_q1, bad_q2 in ((0.50, 0.50), (0.0, 0.20), (0.20, 0.0), (0.55, 0.20), (0.20, 0.55), (-0.1, 0.2)):
        raised = False
        try:
            G29.payoff_matrix(bad_q1, bad_q2)
        except ValueError:
            raised = True
        assert raised, f"payoff_matrix should reject ({bad_q1}, {bad_q2})"
    print("[PASS] payoff_matrix guard (accepts q2=0.50 when q1<0.50 & two_sided; rejects (0.5,0.5) & out-of-range)")

    # 2. Exact LP verification & .tree round-trip on both families (synthetic seeds 429100 & 429200)
    bp_p2 = G29.draw_base_params("p2_rare", 429100)
    bp_2s = G29.draw_base_params("two_sided", 429200)
    assert all(G29.Q1_LO <= x <= G29.Q1_HI for x in bp_p2["q1"])
    assert all(G29.M_LO <= x <= G29.M_HI for x in bp_2s["m"])

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for fam, bp in (("p2_rare", bp_p2), ("two_sided", bp_2s)):
            for q in G29.FAMILY_CONFIG[fam]["q_levels"]:
                g_th = G29.build_th_game(fam, bp, q)
                lp = G29.verify_game_lp(g_th, fam, bp, q)
                assert lp["lp_nash_conv"] <= 1e-14
                assert lp["rot"] == 4 and (lp["free0"], lp["free1"]) == (0, 0)
                if fam == "p2_rare":
                    assert abs(lp["p2_min_eq_share"] - q) <= 1e-12
                    if q <= 0.20:
                        assert abs(lp["least_share"] - q) <= 1e-12
                else:
                    assert abs(lp["p1_min_eq_share"] - q) <= 1e-12
                    expected_least = min(q, min(q * m for m in bp["m"]))
                    assert abs(lp["least_share"] - expected_least) <= 1e-12

                tp = tdir / f"{g_th.name}.tree"
                g_th.save(str(tp))
                g_re = G.Game.load(str(tp))
                assert len(g_re.nodes) == 29 and len(g_re.end_value) == 16
                sol_re = G.solve(g_re, inner=True)
                assert abs(sol_re.value - lp["lp_value"]) <= 1e-13
        print("[PASS] exact LP invariants & .tree round-trip on both p2_rare (q=0.50..0.02) & two_sided (q=0.35..0.02)")

        # 3. lab-cb01a5a.exe CLI: info, exact (plus & pdcfr+/guess:cur:1:0.5), sampled es & os!
        tp_test = tdir / f"{G29.game_name('two_sided', 429200, 0.02)}.tree"
        spec_test = G29.tree_file_spec(tp_test)
        info = G29.lab_info(spec_test)
        assert info["nodes"] == 29 and info["terminals"] == 16 and info["payoff_range"] == 2.0

        out_ex = R29.lab_cmd(
            "run", "--games", spec_test, "--algos", "plus,pdcfr+/guess:cur:1:0.5",
            "--est", "full", "--steps", "300", "--first", "1", "--points", "10", "--nc", "plain", "--jobs", "1",
        )
        rows_ex = R29.parse_csv_rows(out_ex)
        assert {r["rule"] for r in rows_ex} == {"plus", "pdcfr+/guess:cur:1:0.5"}
        assert all("nash_conv_last" in r for r in rows_ex)

        for est_tag, est_spec in R29.SAMPLED_ESTS:
            out_sa = R29.lab_cmd(
                "run", "--games", spec_test, "--algos", R29.SAMPLED_ALGO, "--est", est_spec,
                "--batch", R29.SAMPLED_BATCH, "--seeds", "111,112", "--touches", "5800",
                "--first", "5800", "--points", "1", "--at", "2900", "--nc", "plain", "--jobs", "1",
            )
            rows_sa = R29.parse_csv_rows(out_sa)
            assert len(rows_sa) == 4, (est_tag, len(rows_sa))
            assert all(float(r["nash_conv"]) > 0.0 for r in rows_sa), est_tag
            touches_seen = sorted({int(r["touches"]) for r in rows_sa})
            assert len(touches_seen) == 2 and touches_seen[0] >= 2900 and touches_seen[1] >= 5800, touches_seen
        print("[PASS] lab-cb01a5a.exe CLI verified for info, plus, pdcfr+/guess:cur:1:0.5, es+even:opp/predict, and os:0.6+even:all/predict")

        # 4. Shared DedupFilter.load_csv (results/th27-games.csv) + load_manifest (trial_manifest.json)
        assert G29.DEFAULT_TH27_CSV.exists(), f"Missing {G29.DEFAULT_TH27_CSV}"
        df_check = G29.DedupFilter()
        n_th27 = df_check.load_csv(G29.DEFAULT_TH27_CSV)
        assert n_th27 == 40, f"Expected 40 rows in th27-games.csv, got {n_th27}"
        assert 1201000 in df_check.base_seeds and "rt_b1201000_q50" in df_check.games
        assert "53c43f1c7da0954d" in df_check.tree_hashes

        # Build synthetic trial manifest and verify main build skips BOTH trial seeds AND th27 seed 1201000!
        tm_path = tdir / "trial_manifest.json"
        G29.build_manifest(
            "trial", tdir / "trial", tm_path,
            trial_manifest=None, th27_csv=G29.DEFAULT_TH27_CSV,
            n_bases_per_family=1,
            seed_overrides=dict(p2_rare=(429100, 429110), two_sided=(429200, 429210)),
        )
        mm_path = tdir / "main_manifest.json"
        mm = G29.build_manifest(
            "main", tdir / "main", mm_path,
            trial_manifest=tm_path, th27_csv=G29.DEFAULT_TH27_CSV,
            n_bases_per_family=1,
            seed_overrides=dict(p2_rare=(1201000, 1201010), two_sided=(429200, 429210)),
        )
        # p2_rare skips 1201000..1201007 (all 8 T27 bases!) -> selects 1201008; two_sided skips 429200 -> selects 429201
        p2_seed = [b["base_seed"] for b in mm["bases"] if b["family"] == "p2_rare"][0]
        ts_seed = [b["base_seed"] for b in mm["bases"] if b["family"] == "two_sided"][0]
        assert p2_seed == 1201008, f"Expected p2_rare to skip T27 1201000..1201007 -> 1201008, got {p2_seed}"
        assert ts_seed == 429201, f"Expected two_sided to skip trial 429200 -> 429201, got {ts_seed}"
        assert mm["dup_skipped"] == 9, f"Expected 8 (T27) + 1 (trial) = 9 skipped, got {mm['dup_skipped']}"
        print("[PASS] shared DedupFilter.load_csv(th27-games.csv) + load_manifest(trial) skips T27 & trial bases across both families")

    # 5. OLS log-log slope & exact df = 7 t-CI checks
    for qs in (G29.FAMILY_CONFIG["p2_rare"]["q_levels"], G29.FAMILY_CONFIG["two_sided"]["q_levels"]):
        qarr = np.array(qs, dtype=float)
        for true_beta in (2.0, 1.0, 0.0, -1.2):
            ys = 50.0 * (qarr ** (-true_beta))
            b, r2 = RD29.ols_loglog_slope(qarr, ys)
            assert abs(b - true_beta) <= 1e-12, (b, true_beta)
            if true_beta != 0.0:
                assert abs(r2 - 1.0) <= 1e-12

    vals = np.array([1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 1.95, 2.05])
    ci = RD29.linear_t_ci(vals)
    t_exp = float(stats.t.ppf(0.975, 7))
    assert ci["df"] == 7 and abs(ci["t_crit"] - 2.3646242515927844) <= 1e-12
    se_exp = float(np.std(vals, ddof=1) / math.sqrt(8))
    assert abs(ci["ci_lo"] - (float(np.mean(vals)) - t_exp * se_exp)) <= 1e-12
    assert abs(ci["ci_hi"] - (float(np.mean(vals)) + t_exp * se_exp)) <= 1e-12
    print("[PASS] OLS log-log recovery on both q grids & exact df = 7 t-CI (t_crit = 2.364624...)")

    # 6. Strict censorship handling test: censored run must NEVER be imputed into OLS & must trigger "CENSORED"
    synth_games = []
    synth_rows = []
    for fam in G29.FAMILIES:
        qlv = G29.FAMILY_CONFIG[fam]["q_levels"]
        for b in range(2):
            for q in qlv:
                gname = f"s_{fam}_{b}_{int(round(q*100)):02d}"
                synth_games.append(dict(family=fam, base_idx=b, base_seed=100 + b, q=q, q_tag=G29.q_tag(q), game=gname))
                for algo in RD29.EXACT_ALGOS:
                    # Make two_sided pdcfr+ base 1 q=0.02 censor at 500,000 (> 1e-4)
                    censor_this = (fam == "two_sided" and algo == "pdcfr+/guess:cur:1:0.5" and b == 1 and q == 0.02)
                    p_hit = int(round(10.0 / q))
                    synth_rows.append(dict(
                        family=fam, base_idx=b, base_seed=100 + b, q=q, q_tag=G29.q_tag(q), game=gname,
                        algo=algo, steps=p_hit,
                        nash_conv_norm=(2e-4 if censor_this else 5e-5),
                        nash_conv_last_norm=(5e-5 if algo != "plus" else 1e-2),
                        seconds=0.01,
                    ))
                    synth_rows.append(dict(
                        family=fam, base_idx=b, base_seed=100 + b, q=q, q_tag=G29.q_tag(q), game=gname,
                        algo=algo, steps=500000,
                        nash_conv_norm=(2e-4 if censor_this else 1e-6),
                        nash_conv_last_norm=(1e-6 if algo != "plus" else 1e-2),
                        seconds=0.05,
                    ))
    synth_manifest = dict(games=synth_games)
    _, ex_sum = RD29.read_exact_df(pd.DataFrame(synth_rows), synth_manifest)
    blk_ok = ex_sum["p2_rare"]["pdcfr+/guess:cur:1:0.5"]["1e4"]
    blk_cens = ex_sum["two_sided"]["pdcfr+/guess:cur:1:0.5"]["1e4"]
    blk_plus_last = ex_sum["p2_rare"]["plus"]["last_1e4"]
    assert blk_ok["n_censored"] == 0 and abs(blk_ok["slope"]["mean"] - 1.0) <= 1e-2
    assert blk_cens["n_censored"] == 1 and blk_cens["n_bases_complete"] == 1
    assert math.isnan(blk_cens["per_base_slopes"][1]), "Censored base MUST be NaN, never imputed!"
    assert math.isnan(blk_cens["slope"]["mean"]), "Primary slope with censorship MUST be NaN!"
    assert RD29.verdict_z1_z2(1.0, 1.1, n_censored=1) == "CENSORED"
    assert blk_plus_last["n_censored"] == 10 and blk_plus_last["n_bases_complete"] == 0
    print("[PASS] strict censorship handling (no OLS imputation, NaN for censored base, CENSORED verdict)")

    # 7. All Z1 / Z2 / Z3 verdict branches + equal-work es/os smoke test
    assert RD29.verdict_z1_z2(1.55, 2.10) == "QUADRATIC / STEEP SCALING"
    assert RD29.verdict_z1_z2(0.75, 1.15) == "LINEAR / SUB-QUADRATIC"
    assert RD29.verdict_z1_z2(-0.40, 0.45) == "FLAT / NO SCALING"
    assert RD29.verdict_z1_z2(1.20, 1.60) == "UNDECIDED"
    assert RD29.verdict_z1_z2(0.40, 0.80) == "UNDECIDED"
    assert RD29.verdict_z1_z2(math.nan, math.nan) == "TRIAL_ONLY"
    assert RD29.verdict_z1_z2(1.80, 2.20, n_censored=1) == "CENSORED"

    assert RD29.verdict_z3(1.55, 2.40) == "TINY SHARE HURTS OS"
    assert RD29.verdict_z3(0.40, 0.70) == "TINY SHARE HELPS OS"
    assert RD29.verdict_z3(0.75, 1.50) == "NO STRONG OS EFFECT"
    assert RD29.verdict_z3(1.20, 1.80) == "UNDECIDED"
    assert RD29.verdict_z3(0.60, 0.90) == "UNDECIDED"
    assert RD29.verdict_z3(math.nan, math.nan) == "TRIAL_ONLY"

    # Equal-work (nodes) es/os reader smoke test
    sa_rows = []
    for fam in G29.FAMILIES:
        for b in range(2):
            for q in G29.FAMILY_CONFIG[fam]["q_levels"]:
                gname = f"s_{fam}_{b}_{int(round(q*100)):02d}"
                for est_tag, est_spec in R29.SAMPLED_ESTS:
                    mult = 1.0 if est_tag == "es" else 2.0
                    for mark, tw in (("w1000", 1000), ("w10000", 10000)):
                        for seed in (1, 2):
                            sa_rows.append(dict(
                                family=fam, base_idx=b, base_seed=100 + b, q=q, q_tag=G29.q_tag(q), game=gname,
                                est_tag=est_tag, est=est_spec, mark=mark, target_work=tw, seed=seed,
                                nash_conv=2.0 * mult * 1e-3, nash_conv_norm=mult * 1e-3, work=float(tw), steps=100,
                            ))
    _, sa_sum = RD29.read_sampled_df(pd.DataFrame(sa_rows), synth_manifest)
    eq = sa_sum["two_sided"]["es_over_os_equal_work_nodes"]["w1000"]
    assert eq["comparison_basis"] == "equal-work (nodes)"
    assert abs(eq["by_q"]["0.02"]["ratio"] - 0.5) <= 1e-12
    print("[PASS] all Z1/Z2/Z3 verdict branches & equal-work (nodes) es/os reader verified")
    print("\nALL T29 UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
