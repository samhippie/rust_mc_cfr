"""Standalone independent recount (RT29) for Theory Batch 29 (T70, T71, L27).

Does NOT import th70_run.py or th71_run.py. Recomputes all statistics,
confidence intervals, p-values, gates, and verdicts independently in float64
directly from raw JSON/CSV files.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import pathlib
import re
import subprocess
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[3]
LAB = ROOT / "code" / "rust_mc_cfr-lab"
RESULTS = LAB / "results"
SR_LEAN = ROOT / "code" / "sr-lean"
SCRATCH_ROOT = pathlib.Path("F:/claude-hdd-scratch/theory")
T70_MAIN = SCRATCH_ROOT / "T70" / "main"
T70_TRIAL = SCRATCH_ROOT / "T70" / "trial"
T71_MAIN = SCRATCH_ROOT / "T71" / "main"
T71_TRIAL = SCRATCH_ROOT / "T71" / "trial"
SLOTS_CSV = SCRATCH_ROOT / "runs.csv"
AXIOM_LOG = ROOT / "topics" / "theory" / "batch-29" / "checks" / "rt29-verify-axioms.txt"

TALLY = {"PASS": 0, "FAIL": 0, "NOTE": 0}


def check(status: str, label: str, detail: str = "") -> None:
    assert status in TALLY
    TALLY[status] += 1
    suffix = f" | {detail}" if detail else ""
    print(f"[{status}] {label}{suffix}")


def git_out(repo: pathlib.Path, *args: str) -> str:
    p = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.strip()


def git_is_ancestor(repo: pathlib.Path, older: str, newer: str) -> bool:
    p = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer],
        capture_output=True,
        text=True,
    )
    return p.returncode == 0


def paired_log_contrast(
    log_num: Sequence[float],
    log_den: Sequence[float],
    band_lo: float = 0.85,
    band_hi: float = 1.15,
    win_min: int = 6,
    lose_max: int = 2,
    helps_label: str = "HELPS",
    hurts_label: str = "HURTS",
    flat_label: str = "UNDECIDED",
) -> Dict[str, object]:
    ln = np.asarray(log_num, dtype=np.float64)
    ld = np.asarray(log_den, dtype=np.float64)
    assert ln.shape == ld.shape and ln.ndim == 1
    n = int(ln.shape[0])
    df = n - 1
    logs = ln - ld
    ratios = np.exp(logs)
    log_mean = float(np.mean(logs))
    log_sd = float(np.std(logs, ddof=1))
    log_se = float(log_sd / math.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=df))
    if log_se == 0.0:
        t_stat = 0.0 if log_mean == 0.0 else math.copysign(math.inf, log_mean)
        p_two = 1.0 if log_mean == 0.0 else 0.0
    else:
        t_stat = float(log_mean / log_se)
        p_two = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    gm = float(np.exp(log_mean))
    ci_lo = float(np.exp(log_mean - t_crit * log_se))
    ci_hi = float(np.exp(log_mean + t_crit * log_se))
    wins = int(np.sum(logs < 0.0))
    losses = int(np.sum(logs > 0.0))
    if ci_hi < band_lo and wins >= win_min:
        verdict = helps_label
    elif ci_lo > band_hi and wins <= lose_max:
        verdict = hurts_label
    else:
        verdict = flat_label
    return {
        "n": n,
        "df": df,
        "t_crit": t_crit,
        "t_stat": t_stat,
        "log_mean": log_mean,
        "log_sd": log_sd,
        "log_se": log_se,
        "ratio": gm,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "wins": wins,
        "losses": losses,
        "p_two_sided": p_two,
        "verdict": verdict,
    }


def t70_rule(k1: str, k2: str, k3: str, k4: str) -> Tuple[str, str]:
    hits = []
    if k3 == "HELPS" and k4 == "HELPS":
        hits.append(("R1", "HI_LR + BRAKE SYNERGISTICALLY WIN"))
    if k3 == "HELPS" and k4 != "HELPS":
        hits.append(("R2", "HI_LR + BRAKE WIN"))
    if (
        k3 != "HELPS"
        and (k1 == "HELPS" or k2 == "HELPS")
        and k1 != "HURTS"
        and k2 != "HURTS"
        and k3 != "HURTS"
    ):
        hits.append(("R3", "SINGLE LEVER WINS"))
    if (
        k3 != "HELPS"
        and k1 != "HELPS"
        and k2 != "HELPS"
        and (k1 == "HURTS" or k2 == "HURTS" or k3 == "HURTS")
    ):
        hits.append(("R4", "HI_LR / BRAKE HURTS"))
    if (
        k3 != "HELPS"
        and (k1 == "HELPS" or k2 == "HELPS")
        and (k1 == "HURTS" or k2 == "HURTS" or k3 == "HURTS")
    ):
        hits.append(("R5", "MIXED TRADE-OFF"))
    if k1 == "UNDECIDED" and k2 == "UNDECIDED" and k3 == "UNDECIDED":
        hits.append(("R6", "UNDECIDED / FLAT"))
    assert len(hits) == 1, f"Non-disjoint or uncovered T70 tuple ({k1}, {k2}, {k3}, {k4}): {hits}"
    return hits[0]


def t70_cross_family_safety(v_a5: str, v_s8: str, v_ce3: str) -> str:
    hits = []
    if (v_a5 == "HELPS" or v_s8 == "HELPS") and v_a5 != "HURTS" and v_s8 != "HURTS" and v_ce3 != "HURTS":
        hits.append("SAFE_CROSS_FAMILY_WIN")
    if v_a5 == "UNDECIDED" and v_s8 == "UNDECIDED" and v_ce3 == "HELPS":
        hits.append("SAFE_RARE_ONLY_WIN")
    if v_a5 == "UNDECIDED" and v_s8 == "UNDECIDED" and v_ce3 == "UNDECIDED":
        hits.append("SAFE_FLAT")
    if v_a5 == "HURTS" or v_s8 == "HURTS" or v_ce3 == "HURTS":
        hits.append("CROSSOVER_OR_RARE_BLOWUP")
    assert len(hits) == 1, f"Non-disjoint or uncovered safety tuple ({v_a5}, {v_s8}, {v_ce3}): {hits}"
    return hits[0]


def t71_rule(d1: str, d2: str, d3: str, d4: str) -> Tuple[str, str]:
    hits = []
    if d1 == "WORSE" and (d2 == "WORSE" or d4 == "WORSE"):
        hits.append(("R1", "PROXIMITY AND LOOK-ALIKE COUNT BOTH DRIVE RARE HOLES"))
    if d1 == "WORSE" and d2 != "WORSE" and d4 != "WORSE" and d3 == "WORSE":
        hits.append(("R2", "PROXIMITY + NOISE DRIVE RARE HOLES (COUNT INVARIANT)"))
    if d1 == "WORSE" and d2 != "WORSE" and d4 != "WORSE" and d3 != "WORSE":
        hits.append(("R3", "PROXIMITY ALONE DRIVES RARE HOLES (COUNT INVARIANT)"))
    if d1 != "WORSE" and (d2 == "WORSE" or d4 == "WORSE"):
        hits.append(("R4", "LOOK-ALIKE COUNT DRIVES RARE HOLES WITHOUT PROXIMITY PENALTY"))
    if d1 != "WORSE" and d2 != "WORSE" and d4 != "WORSE" and d3 == "WORSE":
        hits.append(("R5", "SAMPLING NOISE ALONE DRIVES RARE-TARGET ERROR"))
    if d1 != "WORSE" and d2 != "WORSE" and d3 != "WORSE" and d4 != "WORSE":
        hits.append(("R6", "NO FACTOR WORSENED RARE-TARGET ERROR (ALL FLAT OR BETTER)"))
    assert len(hits) == 1, f"Non-disjoint or uncovered T71 tuple ({d1}, {d2}, {d3}, {d4}): {hits}"
    return hits[0]


def section_1_git_hygiene() -> None:
    print("\n=== 1. SHARED-CODE & GIT HYGIENE ===")
    for rel in ["experiments/t29_learn.py", "experiments/t94_trainer.py"]:
        diff = git_out(LAB, "diff", "--stat", "HEAD", "--", rel)
        diff_prev = git_out(LAB, "diff", "--stat", "933c50a..HEAD", "--", rel)
        ok = (diff == "") and (diff_prev == "")
        check("PASS" if ok else "FAIL", f"{rel} untouched since RT28 (933c50a)", f"diff='{diff_prev}'")

    lean_diff = git_out(SR_LEAN, "diff", "--stat", "19550c1..67197d2")
    changed_files = [
        line.split("|")[0].strip()
        for line in lean_diff.splitlines()
        if "|" in line
    ]
    allowed_lean = {"SrLean.lean", "SrLean/RegularizedOMWU.lean", "verify_axioms.lean"}
    t1_26_untouched = set(changed_files).issubset(allowed_lean)
    check(
        "PASS" if t1_26_untouched else "FAIL",
        "Lean Tiers 1-26 untouched vs 19550c1",
        f"changed={sorted(changed_files)}",
    )

    t70_ok = git_is_ancestor(LAB, "d8168b3", "09d0c7c")
    check("PASS" if t70_ok else "FAIL", "T70 pre-sweep commit (d8168b3) precedes results commit (09d0c7c)")
    t71_ok = git_is_ancestor(LAB, "90a30e5", "2030fe5")
    check("PASS" if t71_ok else "FAIL", "T71 pre-sweep commit (90a30e5) precedes results commit (2030fe5)")


def section_2_seed_disjointness() -> None:
    print("\n=== 2. SEED DISJOINTNESS ===")
    # T70 Domain A & B main seeds from CSVs
    a_seeds = []
    with open(RESULTS / "th70-a-games.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a_seeds.append(int(r["seed"]))
    b_seeds = []
    with open(RESULTS / "th70-b-games.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            b_seeds.append(int(r["seed"]))

    a_ok = len(a_seeds) == 8 and len(set(a_seeds)) == 8 and all(1254000 <= s <= 1254399 for s in a_seeds)
    check("PASS" if a_ok else "FAIL", "T70 Domain A main seeds in [1254000, 1254399]", f"n={len(a_seeds)}, seeds={a_seeds}")

    b_ok = len(b_seeds) == 8 and len(set(b_seeds)) == 8 and all(1254400 <= s <= 1254799 for s in b_seeds)
    check("PASS" if b_ok else "FAIL", "T70 Domain B main seeds in [1254400, 1254799]", f"n={len(b_seeds)}, seeds={b_seeds}")

    # Check T70 training seeds from raw policy JSONs
    t70_a_train = set()
    for p in sorted((T70_MAIN / "runs_a").glob("*_policies.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        for s in j["seeds"]:
            t70_a_train.add(int(s))
    t70_b_train = set()
    for p in sorted((T70_MAIN / "runs_b").glob("*_policies.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        for s in j["seeds"]:
            t70_b_train.add(int(s))
    t70_tr_all = t70_a_train | t70_b_train
    tr_ok = t70_tr_all == {1254801, 1254802, 1254803, 1254804}
    check("PASS" if tr_ok else "FAIL", "T70 training seeds exact [1254801..1254804]", f"A={sorted(t70_a_train)}, B={sorted(t70_b_train)}")

    # Check T70 trial seeds if trial manifests exist
    trial_seeds_70 = []
    for sub in ["games_a/manifest.csv", "games_b/manifest.csv"]:
        mp = T70_TRIAL / sub
        if mp.exists():
            with open(mp, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if "seed" in r:
                        trial_seeds_70.append(int(r["seed"]))
    tr70_ok = len(trial_seeds_70) > 0 and all(1254900 <= s <= 1254999 for s in trial_seeds_70)
    check("PASS" if tr70_ok else "FAIL", "T70 trial seeds in [1254900, 1254999]", f"seeds={trial_seeds_70}")

    # Check T70 disjoint from prior CSVs incl. th49-a/b-games.csv
    prior_t70_seeds = set()
    for p in sorted(RESULTS.glob("th*-games.csv")):
        if p.name.startswith("th70") or p.name.startswith("th71"):
            continue
        with open(p, encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for col in ("seed", "game_seed", "base_seed"):
                if rd.fieldnames and col in rd.fieldnames:
                    f.seek(0)
                    for r in csv.DictReader(f):
                        try:
                            prior_t70_seeds.add(int(r[col]))
                        except Exception:
                            pass
                    break
    t70_all = set(a_seeds) | set(b_seeds) | t70_tr_all | set(trial_seeds_70)
    overlap_70 = t70_all & prior_t70_seeds
    check(
        "PASS" if not overlap_70 else "FAIL",
        "T70 seeds disjoint from prior th*-games.csv (incl. th49-a/b-games.csv)",
        f"prior_checked={len(prior_t70_seeds)}, overlap={sorted(overlap_70)}",
    )

    # T71 seeds from th71-summary.json & th71-games.csv
    d71 = json.loads((RESULTS / "th71-summary.json").read_text(encoding="utf-8"))
    t71_base = [int(s) for s in d71["base_seeds"]]
    t71_train = [int(s) for s in d71["train_seeds"]]
    t71_base_ok = len(t71_base) == 8 and len(set(t71_base)) == 8 and all(1255000 <= s <= 1255399 for s in t71_base)
    check("PASS" if t71_base_ok else "FAIL", "T71 main base seeds in [1255000, 1255399]", f"seeds={t71_base}")
    t71_tr_ok = t71_train == [1255801, 1255802]
    check("PASS" if t71_tr_ok else "FAIL", "T71 training seeds exact [1255801, 1255802]", f"seeds={t71_train}")

    trial_seeds_71 = set()
    mp71 = T71_TRIAL / "trial_manifest.csv"
    if mp71.exists():
        with open(mp71, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if "base_seed" in r:
                    trial_seeds_71.add(int(r["base_seed"]))
    tr71_ok = len(trial_seeds_71) > 0 and all(1255900 <= s <= 1255999 for s in trial_seeds_71)
    check("PASS" if tr71_ok else "FAIL", "T71 trial seeds in [1255900, 1255999]", f"seeds={sorted(trial_seeds_71)}")

    # Check T71 disjoint from T63 and all prior batches (and T70)
    t71_all = set(t71_base) | set(t71_train) | trial_seeds_71
    overlap_71 = t71_all & (prior_t70_seeds | t70_all)
    check(
        "PASS" if not overlap_71 else "FAIL",
        "T71 seeds disjoint from T63, T70, and all prior th*-games.csv",
        f"overlap={sorted(overlap_71)}",
    )


def section_3_t70_recount() -> None:
    print("\n=== 3. T70 INDEPENDENT RAW RECOUNT ===")
    # Rule table exhaustiveness & disjointness
    states_t70 = ("HELPS", "UNDECIDED", "HURTS")
    counts_r = {}
    for tup in itertools.product(states_t70, repeat=4):
        r, _ = t70_rule(*tup)
        counts_r[r] = counts_r.get(r, 0) + 1
    check(
        "PASS" if sum(counts_r.values()) == 81 else "FAIL",
        "T70 R1-R6 table exhaustive & pairwise disjoint (81/81)",
        f"counts={dict(sorted(counts_r.items()))}",
    )

    counts_s = {}
    for tup in itertools.product(states_t70, repeat=3):
        v = t70_cross_family_safety(*tup)
        counts_s[v] = counts_s.get(v, 0) + 1
    expected_s = {
        "SAFE_CROSS_FAMILY_WIN": 6,
        "SAFE_RARE_ONLY_WIN": 1,
        "SAFE_FLAT": 1,
        "CROSSOVER_OR_RARE_BLOWUP": 19,
    }
    check(
        "PASS" if counts_s == expected_s else "FAIL",
        "T70 Cross-Family Safety table exhaustive & disjoint (27/27)",
        f"counts={counts_s}",
    )

    summary = json.loads((RESULTS / "th70-summary.json").read_text(encoding="utf-8"))
    floor = float(summary["floor"])
    floor_sens = float(summary["floor_sens"])
    assert abs(floor - 1e-17) == 0.0 and abs(floor_sens - 1e-12) == 0.0

    # Verify raw configs & load Domain A and Domain B raw metrics
    sys.path.insert(0, str(LAB / "experiments"))
    import th31_games as G31

    arms = ["base_clip", "hi_lr_clip", "brake_std_lr", "hi_lr_brake"]
    b_p_type = [0.55, 0.25, 0.14, 0.06]

    a_files = sorted((T70_MAIN / "runs_a").glob("*_policies.json"))
    b_files = sorted((T70_MAIN / "runs_b").glob("*_policies.json"))
    assert len(a_files) == 8 and len(b_files) == 8

    # Check hyperparameters from raw JSONs
    a_cfg_ok = True
    b_cfg_ok = True
    a_log_ema = {arm: [] for arm in arms}
    a_log_ema_f12 = {arm: [] for arm in arms}
    for p in a_files:
        j = json.loads(p.read_text(encoding="utf-8"))
        if not (j["every"] == 1 and abs(j["share"] - 0.05) < 1e-15 and j["passes"] == 1200 and j["avg_from"] == 400):
            a_cfg_ok = False
        for arm in arms:
            vals = [float(j["arms"][arm]["seeds"][str(s)]["t29_ema_ckpt_nc"]["1200"]) for s in j["seeds"]]
            a_log_ema[arm].append(float(np.mean(np.log(np.maximum(vals, floor)))))
            a_log_ema_f12[arm].append(float(np.mean(np.log(np.maximum(vals, floor_sens)))))
    check("PASS" if a_cfg_ok else "FAIL", "T70 Domain A raw config (every=1, share=0.05, passes=1200, avg_from=400)")

    b_log_ema = {arm: [] for arm in arms}
    b_log_ema_f12 = {arm: [] for arm in arms}
    b_log_ce3 = {arm: [] for arm in arms}
    b_log_ce3_f12 = {arm: [] for arm in arms}
    for p in b_files:
        j = json.loads(p.read_text(encoding="utf-8"))
        if not (j["every"] == 1 and abs(j["share"] - 0.01) < 1e-15 and j["passes"] == 600 and j["avg_from"] == 200):
            b_cfg_ok = False
        g_th = G31.build_th_game(8, int(j["game_seed"]), p_type=b_p_type)
        for arm in arms:
            vals_nc = []
            vals_ce3 = []
            for s in j["seeds"]:
                entry = j["arms"][arm]["seeds"][str(s)]
                vals_nc.append(float(entry["t29_ema_ckpt_nc"]["600"]))
                esig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"]["600"], dtype=np.float64))
                ce = G31.cond_expl_by_type(g_th, esig, p_type=b_p_type)
                vals_ce3.append(float(ce["cond_expl"][3]))
            b_log_ema[arm].append(float(np.mean(np.log(np.maximum(vals_nc, floor)))))
            b_log_ema_f12[arm].append(float(np.mean(np.log(np.maximum(vals_nc, floor_sens)))))
            b_log_ce3[arm].append(float(np.mean(np.log(np.maximum(vals_ce3, floor)))))
            b_log_ce3_f12[arm].append(float(np.mean(np.log(np.maximum(vals_ce3, floor_sens)))))
    check("PASS" if b_cfg_ok else "FAIL", "T70 Domain B raw config (every=1, share=0.01, passes=600, avg_from=200)")

    # Parity helper
    contrasts_spec = [
        ("K1", "hi_lr_clip", "base_clip"),
        ("K2", "brake_std_lr", "base_clip"),
        ("K3", "hi_lr_brake", "base_clip"),
        ("K4", "hi_lr_brake", "hi_lr_clip"),
    ]
    max_err_all = 0.0

    def verify_endpoint(dom_key: str, ep_name: str, data_map: Dict[str, List[float]], suffix: str, is_sens: bool = False) -> Dict[str, str]:
        nonlocal max_err_all
        stored_c = summary[dom_key]["contrasts"]
        verdicts = {}
        print(f"  -- {ep_name} --")
        for cid, na, da in contrasts_spec:
            r = paired_log_contrast(data_map[na], data_map[da], band_lo=0.85, band_hi=1.15, win_min=6, lose_max=2)
            s_key = f"{cid}_{na}_over_{da}_{suffix}"
            st = stored_c[s_key]
            errs = [
                abs(r["ratio"] - float(st["ratio"])),
                abs(r["ci_lo"] - float(st["ci_lo"])),
                abs(r["ci_hi"] - float(st["ci_hi"])),
                abs(r["p_two_sided"] - float(st["p_two_sided"])),
            ]
            me = max(errs)
            max_err_all = max(max_err_all, me)
            assert r["wins"] == int(st["wins"]), f"wins mismatch {s_key}: {r['wins']} vs {st['wins']}"
            if not is_sens:
                assert r["verdict"] == st["verdict"], f"verdict mismatch {s_key}: {r['verdict']} vs {st['verdict']}"
            verdicts[cid] = str(r["verdict"])
            print(
                f"     {cid} ({na}/{da}): GM={r['ratio']:.6f} 95%CI=[{r['ci_lo']:.6f}, {r['ci_hi']:.6f}] "
                f"wins={r['wins']}/8 p={r['p_two_sided']:.3e} verdict={r['verdict']} max_err={me:.2e}"
            )
        if not is_sens:
            row, label = t70_rule(verdicts["K1"], verdicts["K2"], verdicts["K3"], verdicts["K4"])
            st_comb = summary[dom_key][f"combined_{ep_name}"]
            ok_comb = (row == st_comb["row"] and label == st_comb["label"])
            check(
                "PASS" if ok_comb else "FAIL",
                f"T70 {ep_name} R1-R6 verdict match",
                f"{row}: {label} (stored={st_comb['row']}: {st_comb['label']})",
            )
        return verdicts

    # Also load CSV ema_level at t=1200 (A) and t=600 (B) for exact <1e-12 parity check
    a_csv_log_ema = {arm: [] for arm in arms}
    a_csv_log_ema_f12 = {arm: [] for arm in arms}
    for p in a_files:
        cp = p.with_name(p.name.replace("_policies.json", ".csv"))
        rows_by = {}
        with open(cp, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["t"]) == 1200:
                    rows_by[(r["arm"], int(r["train_seed"]))] = float(r["ema_level"])
        j = json.loads(p.read_text(encoding="utf-8"))
        for arm in arms:
            vals = [rows_by[(arm, int(s))] for s in j["seeds"]]
            a_csv_log_ema[arm].append(float(np.mean(np.log(np.maximum(vals, floor)))))
            a_csv_log_ema_f12[arm].append(float(np.mean(np.log(np.maximum(vals, floor_sens)))))

    b_csv_log_ema = {arm: [] for arm in arms}
    b_csv_log_ema_f12 = {arm: [] for arm in arms}
    for p in b_files:
        cp = p.with_name(p.name.replace("_policies.json", ".csv"))
        rows_by = {}
        with open(cp, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["t"]) == 600:
                    rows_by[(r["arm"], int(r["train_seed"]))] = float(r["ema_level"])
        j = json.loads(p.read_text(encoding="utf-8"))
        for arm in arms:
            vals = [rows_by[(arm, int(s))] for s in j["seeds"]]
            b_csv_log_ema[arm].append(float(np.mean(np.log(np.maximum(vals, floor)))))
            b_csv_log_ema_f12[arm].append(float(np.mean(np.log(np.maximum(vals, floor_sens)))))

    va = verify_endpoint("domain_a", "A5_ema_t1200", a_csv_log_ema, "A5_ema_t1200")
    verify_endpoint("domain_a", "A5_ema_t1200_f12", a_csv_log_ema_f12, "A5_ema_t1200_f12", is_sens=True)
    vb = verify_endpoint("domain_b", "S8_ema_t600", b_csv_log_ema, "S8_ema_t600")
    verify_endpoint("domain_b", "S8_ema_t600_f12", b_csv_log_ema_f12, "S8_ema_t600_f12", is_sens=True)
    vc = verify_endpoint("domain_b", "S8_ce_t3", b_log_ce3, "S8_ce_t3")
    verify_endpoint("domain_b", "S8_ce_t3_f12", b_log_ce3_f12, "S8_ce_t3_f12", is_sens=True)

    # Cross-check raw policies.json t29_ema_ckpt_nc vs CSV ema_level (rounding tolerance ~1e-6)
    max_json_csv_diff = 0.0
    for arm in arms:
        for i in range(8):
            max_json_csv_diff = max(
                max_json_csv_diff,
                abs(a_log_ema[arm][i] - a_csv_log_ema[arm][i]),
                abs(b_log_ema[arm][i] - b_csv_log_ema[arm][i]),
            )
    check(
        "PASS" if max_json_csv_diff < 1e-5 else "FAIL",
        "T70 raw _policies.json t29_ema_ckpt_nc vs CSV ema_level cross-check",
        f"max_log_diff={max_json_csv_diff:.3e} (CSV formatted to ~10 sig figs)",
    )

    check("PASS" if max_err_all < 1e-12 else "FAIL", "T70 float64 parity across all primary & sensitivity contrasts", f"max_err={max_err_all:.3e}")

    for cid, label_key in [
        ("K3", "cross_family_safety_hi_lr_brake"),
        ("K1", "cross_family_safety_hi_lr_clip"),
        ("K2", "cross_family_safety_brake_std_lr"),
    ]:
        rec_tup = [va[cid], vb[cid], vc[cid]]
        rec_v = t70_cross_family_safety(*rec_tup)
        st_obj = summary[label_key]
        ok = (rec_tup == st_obj["tuple"] and rec_v == st_obj["verdict"])
        check(
            "PASS" if ok else "FAIL",
            f"T70 Cross-Family Safety {label_key} ({cid})",
            f"tuple={rec_tup} -> {rec_v}",
        )


def section_4_t71_recount() -> None:
    print("\n=== 4. T71 INDEPENDENT RAW RECOUNT ===")
    states_t71 = ("WORSE", "FLAT/U", "BETTER")
    counts_r = {}
    for tup in itertools.product(states_t71, repeat=4):
        r, _ = t71_rule(*tup)
        counts_r[r] = counts_r.get(r, 0) + 1
    expected_r = {"R1": 15, "R2": 4, "R3": 8, "R4": 30, "R5": 8, "R6": 16}
    check(
        "PASS" if counts_r == expected_r else "FAIL",
        "T71 R1-R6 table exhaustive & pairwise disjoint (81/81)",
        f"counts={dict(sorted(counts_r.items()))}",
    )

    summary = json.loads((RESULTS / "th71-summary.json").read_text(encoding="utf-8"))
    floor_p = float(summary["floor_primary"])
    floor_s = float(summary["floor_sens"])
    assert abs(floor_p - 1e-6) == 0.0 and abs(floor_s - 1e-9) == 0.0

    # Load raw th71-games.csv
    by_cfg: Dict[str, Dict[int, List[Dict[str, str]]]] = {}
    with open(RESULTS / "th71-games.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check("PASS" if len(rows) == 160 else "FAIL", "th71-games.csv row count == 160 (10 cfgs x 8 bases x 2 seeds)", f"rows={len(rows)}")

    for r in rows:
        cfg = r["cfg_name"]
        bidx = int(r["base_idx"])
        by_cfg.setdefault(cfg, {}).setdefault(bidx, []).append(r)

    def seed_gm_logs(cfg: str, col: str, floor: float) -> List[float]:
        out = []
        for bidx in range(8):
            rs = by_cfg[cfg][bidx]
            assert len(rs) == 2
            vals = [max(float(x[col]), floor) for x in rs]
            out.append(float(np.mean(np.log(vals))))
        return out

    # Contrasts D1-D4
    d_specs = [
        ("D1", "near_M1_n0", "far_M1_n0"),
        ("D2", "near_M16_n0", "near_M1_n0"),
        ("D3", "near_M1_n1", "near_M1_n0"),
        ("D4", "near_M16_n1", "near_M1_n1"),
    ]
    max_err_71 = 0.0
    d_verdicts = {}
    for did, num_cfg, den_cfg in d_specs:
        r_p = paired_log_contrast(
            seed_gm_logs(num_cfg, "cond_expl_target_ema", floor_p),
            seed_gm_logs(den_cfg, "cond_expl_target_ema", floor_p),
            band_lo=0.80,
            band_hi=1.25,
            win_min=6,
            lose_max=2,
            helps_label="BETTER",
            hurts_label="WORSE",
            flat_label="FLAT/U",
        )
        r_s = paired_log_contrast(
            seed_gm_logs(num_cfg, "cond_expl_target_ema", floor_s),
            seed_gm_logs(den_cfg, "cond_expl_target_ema", floor_s),
            band_lo=0.80,
            band_hi=1.25,
            win_min=6,
            lose_max=2,
            helps_label="BETTER",
            hurts_label="WORSE",
            flat_label="FLAT/U",
        )
        st = summary["contrasts"][did]
        st_p = st["primary_f6"]
        st_s = st["sens_f9"]
        errs = [
            abs(r_p["ratio"] - float(st_p["geo_mean_ratio"])),
            abs(r_p["ci_lo"] - float(st_p["ci_lo"])),
            abs(r_p["ci_hi"] - float(st_p["ci_hi"])),
            abs(r_p["p_two_sided"] - float(st_p["p_two_sided"])),
            abs(r_s["ratio"] - float(st_s["geo_mean_ratio"])),
            abs(r_s["ci_lo"] - float(st_s["ci_lo"])),
            abs(r_s["ci_hi"] - float(st_s["ci_hi"])),
            abs(r_s["p_two_sided"] - float(st_s["p_two_sided"])),
        ]
        me = max(errs)
        max_err_71 = max(max_err_71, me)
        assert r_p["losses"] == int(st_p["n_worse"]), f"{did} worse mismatch: {r_p['losses']} vs {st_p['n_worse']}"
        assert r_p["wins"] == int(st_p["n_better"]), f"{did} better mismatch: {r_p['wins']} vs {st_p['n_better']}"
        v_map = {"WORSE": "W", "BETTER": "B", "FLAT/U": "F"}
        assert v_map[str(r_p["verdict"])] == st_p["verdict"], f"{did} verdict mismatch"
        assert v_map[str(r_s["verdict"])] == st_s["verdict"], f"{did} sens verdict mismatch"
        d_verdicts[did] = str(r_p["verdict"])
        print(
            f"  {did} ({num_cfg}/{den_cfg}): GM={r_p['ratio']:.6f} 95%CI=[{r_p['ci_lo']:.6f}, {r_p['ci_hi']:.6f}] "
            f"worse={r_p['losses']}/8 better={r_p['wins']}/8 p={r_p['p_two_sided']:.3e} verdict={r_p['verdict']} "
            f"(sens_1e-9 GM={r_s['ratio']:.6f} [{r_s['ci_lo']:.6f}, {r_s['ci_hi']:.6f}] {r_s['verdict']}) max_err={me:.2e}"
        )

    check("PASS" if max_err_71 < 1e-12 else "FAIL", "T71 float64 parity on D1-D4", f"max_err={max_err_71:.3e}")

    row, label = t71_rule(d_verdicts["D1"], d_verdicts["D2"], d_verdicts["D3"], d_verdicts["D4"])
    st_out = summary["combined_outcome"]
    ok_out = (row == st_out["row"] and label == st_out["label"])
    check(
        "PASS" if ok_out else "FAIL",
        "T71 R1-R6 combined outcome match",
        f"{row}: {label} (stored={st_out['row']}: {st_out['label']})",
    )

    # table_ctrl equal-push check
    tc = paired_log_contrast(
        seed_gm_logs("table_near_M16", "cond_expl_target_ema", floor_p),
        seed_gm_logs("table_near_M1", "cond_expl_target_ema", floor_p),
        band_lo=0.99,
        band_hi=1.01,
    )
    tc_in_band = (0.99 <= tc["ci_lo"] and tc["ci_hi"] <= 1.01)
    check(
        "PASS" if tc_in_band else "FAIL",
        "T71 table_ctrl equal-push GM & 95% CI in [0.99, 1.01]",
        f"GM={tc['ratio']:.9f} 95%CI=[{tc['ci_lo']:.9f}, {tc['ci_hi']:.9f}]",
    )

    # far look-alike ratios
    for fr_key, n_cfg, d_cfg in [
        ("far_M16_n0_over_far_M1_n0", "far_M16_n0", "far_M1_n0"),
        ("far_M16_n1_over_far_M1_n1", "far_M16_n1", "far_M1_n1"),
    ]:
        fr = paired_log_contrast(
            seed_gm_logs(n_cfg, "cond_expl_target_ema", floor_p),
            seed_gm_logs(d_cfg, "cond_expl_target_ema", floor_p),
            band_lo=0.80,
            band_hi=1.25,
        )
        st_fr = summary["far_ratios"][fr_key]
        r_key = "geo_mean_ratio" if "geo_mean_ratio" in st_fr else "ratio"
        err_fr = abs(fr["ratio"] - float(st_fr[r_key]))
        check(
            "PASS" if err_fr < 1e-12 else "FAIL",
            f"T71 {fr_key}",
            f"GM={fr['ratio']:.6f} 95%CI=[{fr['ci_lo']:.6f}, {fr['ci_hi']:.6f}] worse={fr['losses']}/8 err={err_fr:.2e}",
        )

    # 8-cell hole diagnostics
    print("  -- 8-cell hole diagnostics (recomputed from th71-games.csv) --")
    neural_cells = [
        "far_M1_n0", "far_M16_n0", "near_M1_n0", "near_M16_n0",
        "far_M1_n1", "far_M16_n1", "near_M1_n1", "near_M16_n1",
    ]
    diag_max_err = 0.0
    for c in neural_cells:
        c_rows = [r for b in range(8) for r in by_cfg[c][b]]
        assert len(c_rows) == 16
        ce_gm = float(np.exp(np.mean(seed_gm_logs(c, "cond_expl_target_ema", floor_p))))
        p_opt = np.asarray([float(r["p_opt_target_ema"]) for r in c_rows], dtype=np.float64)
        nll = np.asarray([float(r["nll_target_ema"]) for r in c_rows], dtype=np.float64)
        d50 = float(np.mean([int(r["drop_lt50"]) for r in c_rows]))
        d05 = float(np.mean([int(r["drop_lt05"]) for r in c_rows]))
        st_c = summary["cell_summary"][c]
        diag_max_err = max(
            diag_max_err,
            abs(ce_gm - float(st_c["cond_expl_target_gm"])),
            abs(float(np.mean(p_opt)) - float(st_c["p_opt_target_mean"])),
            abs(float(np.min(p_opt)) - float(st_c["p_opt_target_min"])),
            abs(float(np.mean(nll)) - float(st_c["nll_target_mean"])),
            abs(d50 - float(st_c["drop_lt50_frac"])),
            abs(d05 - float(st_c["drop_lt05_frac"])),
        )
        print(
            f"     {c:12s}: ce_gm={ce_gm:.3e} p_opt_mean={np.mean(p_opt):.5f} p_opt_min={np.min(p_opt):.5f} "
            f"nll_mean={np.mean(nll):.4f} drop50={d50:.4f} drop05={d05:.4f}"
        )
    check("PASS" if diag_max_err < 1e-12 else "FAIL", "T71 8-cell diagnostic parity", f"max_err={diag_max_err:.3e}")


def section_5_l27_lean() -> None:
    print("\n=== 5. L27 LEAN 4 AUDIT (code/sr-lean @ 67197d2) ===")
    head_hash = git_out(SR_LEAN, "rev-parse", "--short", "HEAD")
    check("PASS" if head_hash == "67197d2" else "NOTE", "code/sr-lean HEAD commit", f"HEAD={head_hash}")

    reg_omwu = (SR_LEAN / "SrLean" / "RegularizedOMWU.lean").read_text(encoding="utf-8")
    n_sorry = len(re.findall(r"\bsorry\b", reg_omwu))
    n_axiom = len(re.findall(r"^\s*axiom\b", reg_omwu, re.MULTILINE))
    n_set_opt = len(re.findall(r"^\s*set_option\b", reg_omwu, re.MULTILINE))
    n_thm_t27 = len(re.findall(r"^theorem ", reg_omwu, re.MULTILINE))
    check(
        "PASS" if (n_sorry == 0 and n_axiom == 0 and n_set_opt == 0) else "FAIL",
        "SrLean/RegularizedOMWU.lean static hygiene (0 sorry / 0 axiom / 0 set_option)",
        f"sorry={n_sorry}, axiom={n_axiom}, set_option={n_set_opt}",
    )
    check("PASS" if n_thm_t27 == 22 else "FAIL", "Exact 22 ^theorem declarations in RegularizedOMWU.lean", f"count={n_thm_t27}")

    total_strict = 0
    for p in sorted((SR_LEAN / "SrLean").glob("*.lean")):
        txt = p.read_text(encoding="utf-8")
        total_strict += len(re.findall(r"^theorem ", txt, re.MULTILINE))
    check("PASS" if total_strict == 659 else "FAIL", "Exact 659 strict ^theorem declarations across SrLean/*.lean", f"count={total_strict}")

    if not AXIOM_LOG.exists():
        check("FAIL", "Live verify_axioms.lean log present", f"missing {AXIOM_LOG}")
        return
    ax_txt = AXIOM_LOG.read_text(encoding="utf-8")
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    # Parse lines of form: '<name>' depends on axioms: [...]
    pattern = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]", re.MULTILINE)
    matches = pattern.findall(ax_txt)
    bad = []
    for name, ax_str in matches:
        axs = {a.strip() for a in ax_str.split(",") if a.strip()}
        if not axs.issubset(allowed):
            bad.append((name, sorted(axs)))
    names = {n for n, _ in matches}
    has_all = "all_axioms_check" in names and "tier27_axioms_check" in names
    exit_ok = "th_slot: exit 0," in ax_txt
    va_txt = (SR_LEAN / "verify_axioms.lean").read_text(encoding="utf-8")
    all_sec = va_txt[va_txt.index("theorem all_axioms_check"):]
    tiers_bundled = all(f"tier{k}_axioms_check" in all_sec for k in range(9, 28)) and "Tier1to8Props" in va_txt
    check(
        "PASS" if (len(matches) == 24 and has_all and exit_ok and tiers_bundled and not bad) else "FAIL",
        "Live verify_axioms.lean: exit 0, all_axioms_check (Tiers 1-27) + tier27 + 22 Reg-OMWU theorems strictly in [propext, Classical.choice, Quot.sound]",
        f"parsed={len(matches)}, has_all={has_all}, tiers_bundled={tiers_bundled}, exit_ok={exit_ok}, non_standard={len(bad)}",
    )


def section_6_compute_budget() -> None:
    print("\n=== 6. COMPUTE BUDGET AUDIT (runs.csv) ===")
    caps = {"T70": 0.80, "T71": 0.65, "L27": 0.15, "RT29": 0.05}
    sums = {k: 0.0 for k in caps}
    n_rows = {k: 0 for k in caps}
    with open(SLOTS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            who = r.get("who", "")
            # th_slot.py writes core_s column
            cs_raw = r.get("core_s", r.get("cpu_s", "0"))
            try:
                cs = float(cs_raw)
            except ValueError:
                cs = 0.0
            for k in caps:
                if who.startswith(k):
                    sums[k] += cs / 3600.0
                    n_rows[k] += 1
                    break

    total = sum(sums.values())
    for k in ["T70", "T71", "L27", "RT29"]:
        ok = sums[k] <= caps[k]
        check(
            "PASS" if ok else "FAIL",
            f"Budget {k} <= {caps[k]:.2f} core-hr",
            f"used={sums[k]:.4f} core-hr ({n_rows[k]} runs)",
        )
    check(
        "PASS" if total <= 1.65 else "FAIL",
        "Total TB29 compute budget <= 1.65 core-hr",
        f"used={total:.4f} / 1.6500 core-hr",
    )


def main() -> int:
    print("=== RT29 STANDALONE INDEPENDENT RECOUNT (Theory Batch 29: T70, T71, L27) ===")
    section_1_git_hygiene()
    section_2_seed_disjointness()
    section_3_t70_recount()
    section_4_t71_recount()
    section_5_l27_lean()
    section_6_compute_budget()
    print(f"\n=== FINAL TALLY: {TALLY['PASS']} PASS, {TALLY['FAIL']} FAIL, {TALLY['NOTE']} NOTE ===")
    return 0 if TALLY["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
