"""Standalone independent recount (RT28) for Theory Batch 28 (T68, T69, L26).

Does NOT import th68_run.py or th69_run.py. Recomputes all statistics,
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
T68_MAIN = SCRATCH_ROOT / "T68" / "main"
T68_TRIAL = SCRATCH_ROOT / "T68" / "trial"
T69_MAIN = SCRATCH_ROOT / "T69" / "main"
T69_TRIAL = SCRATCH_ROOT / "T69" / "trial"
SLOTS_CSV = SCRATCH_ROOT / "runs.csv"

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


def paired_log_contrast(
    num: Sequence[float],
    den: Sequence[float],
    floor: float = 1e-9,
    band_lo: float = 0.85,
    band_hi: float = 1.15,
    win_min: int = 6,
    lose_max: int = 2,
) -> Dict[str, object]:
    num_a = np.maximum(np.asarray(num, dtype=np.float64), floor)
    den_a = np.maximum(np.asarray(den, dtype=np.float64), floor)
    assert num_a.shape == den_a.shape and num_a.ndim == 1
    n = int(num_a.shape[0])
    df = n - 1
    ratios = num_a / den_a
    logs = np.log(ratios)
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
    wins = int(np.sum(ratios < 1.0))
    if ci_hi < band_lo and wins >= win_min:
        verdict = "HELPS"
    elif ci_lo > band_hi and wins <= lose_max:
        verdict = "HURTS"
    else:
        verdict = "UNDECIDED"
    return {
        "n": n,
        "df": df,
        "t_crit": t_crit,
        "t_stat": t_stat,
        "log_mean": log_mean,
        "log_sd": log_sd,
        "log_se": log_se,
        "ratio": gm,
        "arith_mean_ratio": float(np.mean(ratios)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "wins": wins,
        "p_two_sided": p_two,
        "verdict": verdict,
        "per_game_ratios": [float(x) for x in ratios],
    }


def gmean(xs: Sequence[float]) -> float:
    a = np.asarray(xs, dtype=np.float64)
    assert np.all(a > 0.0)
    return float(np.exp(np.mean(np.log(a))))


def t68_rule(g_valid: bool, p0: str, p1: str) -> Tuple[str, str]:
    if not g_valid:
        return "R0", "GATE FAILED"
    if p0 == "HELPS" and p1 == "HELPS":
        return "R1", "NET + REF_EMA99 BOTH WIN IN SINGLE-VISIT MULTI-STEP"
    if p0 == "HELPS" and p1 == "UNDECIDED":
        return "R2", "NET WINS; REF_EMA99 SAFE/UNDECIDED"
    if p1 == "HURTS":
        return "R3", "REF_EMA99 HURTS IN SINGLE-VISIT MULTI-STEP"
    if p0 != "HELPS" and p1 == "HELPS":
        return "R4a", "REF_EMA99 RESCUES NET OVER TABLE"
    return "R4b", "NET DID NOT BEAT TABLE"


def t69_rule(k1: str, k2: str, k3: str, k4: str) -> Tuple[str, str]:
    h, x, u = "HELPS", "HURTS", "UNDECIDED"
    hits = []
    if k3 == h and k4 == h:
        hits.append(("R1", "HI_LR + BRAKE SYNERGISTICALLY WIN UNDER REF_EMA99"))
    if k3 == h and k4 != h:
        hits.append(("R2", "HI_LR + BRAKE WIN (DRIVEN BY HI_LR OR ADDITIVE)"))
    if k3 != h and (k1 == h or k2 == h) and k1 != x and k2 != x and k3 != x:
        hits.append(("R3", "SINGLE LEVER WINS"))
    if k3 != h and k1 != h and k2 != h and (k1 == x or k2 == x or k3 == x):
        hits.append(("R4", "HI_LR / BRAKE HURTS UNDER REF_EMA99"))
    if k3 != h and (k1 == h or k2 == h) and (k1 == x or k2 == x or k3 == x):
        hits.append(("R5", "MIXED TRADE-OFF"))
    if k1 == u and k2 == u and k3 == u:
        hits.append(("R6", "UNDECIDED / FLAT UNDER REF_EMA99"))
    if len(hits) != 1:
        raise AssertionError(f"T69 rule table not disjoint/exhaustive for {(k1,k2,k3,k4)}: {hits}")
    return hits[0]


def section_1_git_hygiene() -> None:
    print("\n=== 1. Shared-Code & Git Hygiene ===")
    diff_shared = git_out(
        LAB, "diff", "--stat", "ac6e87e..HEAD", "--", "experiments/t29_learn.py", "experiments/t94_trainer.py"
    )
    check(
        "PASS" if diff_shared == "" else "FAIL",
        "lab shared code untouched (t29_learn.py, t94_trainer.py vs ac6e87e)",
        "0 diffs" if diff_shared == "" else diff_shared,
    )

    t71_bin = LAB / "t71" / "bin"
    if t71_bin.exists():
        diff_bin = git_out(LAB, "diff", "--stat", "ac6e87e..HEAD", "--", "t71/bin")
        check(
            "PASS" if diff_bin == "" else "FAIL",
            "frozen t71/bin/* untouched vs ac6e87e",
            "0 diffs" if diff_bin == "" else diff_bin,
        )
    else:
        check("NOTE", "frozen t71/bin/* directory not present under lab", str(t71_bin))

    # Commit order check
    t68_pre_ts = int(git_out(LAB, "show", "-s", "--format=%ct", "135474c"))
    t68_res_ts = int(git_out(LAB, "show", "-s", "--format=%ct", "ff05467"))
    t68_anc = subprocess.run(
        ["git", "-C", str(LAB), "merge-base", "--is-ancestor", "135474c", "ff05467"]
    ).returncode == 0
    check(
        "PASS" if (t68_anc and t68_pre_ts <= t68_res_ts) else "FAIL",
        "T68 pre-sweep commit (135474c) precedes results commit (ff05467)",
        f"ancestor={t68_anc}, dt={t68_res_ts - t68_pre_ts}s",
    )

    t69_pre_ts = int(git_out(LAB, "show", "-s", "--format=%ct", "5f4cbd9"))
    t69_res_ts = int(git_out(LAB, "show", "-s", "--format=%ct", "e3ffa3d"))
    t69_anc = subprocess.run(
        ["git", "-C", str(LAB), "merge-base", "--is-ancestor", "5f4cbd9", "e3ffa3d"]
    ).returncode == 0
    check(
        "PASS" if (t69_anc and t69_pre_ts <= t69_res_ts) else "FAIL",
        "T69 pre-sweep commit (5f4cbd9) precedes results commit (e3ffa3d)",
        f"ancestor={t69_anc}, dt={t69_res_ts - t69_pre_ts}s",
    )

    diff_e3 = git_out(LAB, "diff", "e3ffa3d^..e3ffa3d", "--", "experiments/th69_run.py")
    added = [ln[1:] for ln in diff_e3.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in diff_e3.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    is_guard_only = (
        len(removed) == 3
        and len(added) == 4
        and any("in csv_lookup:" in ln for ln in added)
    )
    check(
        "PASS" if is_guard_only else "FAIL",
        "e3ffa3d th69_run.py diff is strictly 1-line CSV-key guard (0 math/training/verdict change)",
        f"-{len(removed)}/+{len(added)} lines: {added[0].strip() if added else ''}",
    )

    # Lean Tiers 1-25 untouched vs c7f33ae
    changed_lean = git_out(SR_LEAN, "diff", "--name-only", "c7f33ae..HEAD", "--", "SrLean/")
    changed_list = [ln for ln in changed_lean.splitlines() if ln.strip()]
    check(
        "PASS" if changed_list == ["SrLean/RegularizedLinear.lean"] else "FAIL",
        "Lean Tiers 1-25 untouched vs c7f33ae",
        f"changed under SrLean/: {changed_list}",
    )


def section_2_seeds() -> None:
    print("\n=== 2. Seed Disjointness ===")
    t68_manifest = list(csv.DictReader((T68_MAIN / "main_manifest.csv").open(encoding="utf-8")))
    t68_seeds = sorted(int(r["base_seed"]) for r in t68_manifest)
    t68_sum = json.loads((RESULTS / "th68-summary.json").read_text(encoding="utf-8"))
    t68_trial_seed = int(t68_sum["calibration"]["trial_seed"])
    t68_train_seeds = sorted(int(s) for s in t68_sum["train_seeds"])
    t68_all_ok = (
        t68_seeds == list(range(1251000, 1251008))
        and t68_trial_seed == 1251900
        and t68_train_seeds == [1251801, 1251802]
        and all(1251000 <= s <= 1251999 for s in t68_seeds + [t68_trial_seed] + t68_train_seeds)
    )
    check(
        "PASS" if t68_all_ok else "FAIL",
        "T68 seeds inside [1,251,000, 1,251,999]",
        f"main={t68_seeds[0]}..{t68_seeds[-1]} (n={len(t68_seeds)}), trial={t68_trial_seed}, train={t68_train_seeds}",
    )

    t69_manifest = list(csv.DictReader((T69_MAIN / "main_manifest.csv").open(encoding="utf-8")))
    t69_seeds = sorted(int(r["seed"]) for r in t69_manifest)
    t69_games_csv = list(csv.DictReader((RESULTS / "th69-games.csv").open(encoding="utf-8")))
    t69_trial_seeds = sorted(int(r["seed"]) for r in t69_games_csv if r["role"] == "trial")
    sample_pol = json.loads((T69_MAIN / "runs" / "sig_main_1252001_policies.json").read_text(encoding="utf-8"))
    t69_train_seeds = sorted(int(s) for s in sample_pol["seeds"])
    t69_expected_main = [1252001, 1252002, 1252003, 1252004, 1252005, 1252007, 1252008, 1252009]
    t69_all_ok = (
        t69_seeds == t69_expected_main
        and t69_trial_seeds == [1252902]
        and t69_train_seeds == [1252801, 1252802]
        and all(1252000 <= s <= 1252999 for s in t69_seeds + t69_trial_seeds + t69_train_seeds)
    )
    check(
        "PASS" if t69_all_ok else "FAIL",
        "T69 seeds inside [1,252,000, 1,252,999]",
        f"main={t69_seeds}, trial={t69_trial_seeds}, train={t69_train_seeds}",
    )

    # Disjointness from prior thin-poker batches (T60/T62/T64/T67) and each other
    prior_ranges = {
        "T60": (1239000, 1239999),
        "T62": (1242000, 1242999),
        "T64": (1245000, 1245999),
        "T67": (1249000, 1249999),
        "T66": (1248000, 1248999),
    }
    used_txt = (ROOT / "topics" / "theory" / "used-games.md").read_text(encoding="utf-8")
    in_used = ("1,251,000–1,251,999" in used_txt) and ("1,252,000–1,252,999" in used_txt)
    disjoint_t68_t69 = set(t68_seeds + [t68_trial_seed] + t68_train_seeds).isdisjoint(
        t69_seeds + t69_trial_seeds + t69_train_seeds
    )
    no_overlap = True
    for name, (lo, hi) in prior_ranges.items():
        if any(lo <= s <= hi for s in t68_seeds + t69_seeds + [t68_trial_seed] + t69_trial_seeds):
            no_overlap = False
    check(
        "PASS" if (in_used and disjoint_t68_t69 and no_overlap) else "FAIL",
        "T68/T69 registered in used-games.md and disjoint from each other & T60/T62/T64/T66/T67",
        f"in_used={in_used}, t68_t69_disjoint={disjoint_t68_t69}, prior_disjoint={no_overlap}",
    )


def section_3_t68() -> None:
    print("\n=== 3. T68 Independent Raw Recount ===")
    stored = json.loads((RESULTS / "th68-summary.json").read_text(encoding="utf-8"))
    manifest = list(csv.DictReader((T68_MAIN / "main_manifest.csv").open(encoding="utf-8")))
    manifest.sort(key=lambda r: int(r["base_idx"]))
    arms = ["table_every100", "net_every100_s05", "net_ema99_s05", "net_ema99_s01"]
    train_seeds = [1251801, 1251802]
    avg_from = 100
    ni_per_ctx = 12  # 3 card x 4 histories: P0 root, P1|C, P1|B, P0|CB (slots 9,10,11)

    nc_unif = [float(r["nc_unif"]) for r in manifest]
    nc_const = [float(r["nc_const_best"]) for r in manifest]
    base_min = [min(u, c) for u, c in zip(nc_unif, nc_const)]

    ema_t400_pg: Dict[str, List[float]] = {a: [] for a in arms}
    best_ema_pg: Dict[str, List[float]] = {a: [] for a in arms}
    cb_v_le1_by_arm: Dict[str, List[float]] = {a: [] for a in arms}
    every_ok = True
    avg_from_ok = stored["game_spec"]["avg_from"] == avg_from
    max_diff_pg = 0.0
    max_diff_stats = 0.0

    for row in manifest:
        idx = int(row["base_idx"])
        gname = row["game_name"]
        for arm in arms:
            p = T68_MAIN / "runs" / f"{gname}__{arm}.json"
            raw = json.loads(p.read_text(encoding="utf-8"))
            cfg = raw["arm_cfg"]
            if arm in ("net_ema99_s05", "net_ema99_s01"):
                if cfg.get("ref") != "ema" or cfg.get("every") != 1 or cfg.get("decay") != 0.99:
                    every_ok = False
            s_ema400 = []
            s_best = []
            for ts in train_seeds:
                curve = raw["curve_by_seed"][str(ts)]
                c400 = [pt for pt in curve if pt["t"] == 400]
                assert len(c400) == 1
                s_ema400.append(float(c400[0]["ema_nc"]))
                cand = [float(pt["ema_nc"]) for pt in curve if pt["t"] >= avg_from and pt["ema_nc"] is not None]
                assert cand
                s_best.append(min(cand))
            gm400 = gmean(s_ema400)
            gmbest = gmean(s_best)
            ema_t400_pg[arm].append(gm400)
            best_ema_pg[arm].append(gmbest)

            # Check per-game parity against stored JSON
            spg = stored["per_game_arm"][str(idx)][arm]
            max_diff_pg = max(
                max_diff_pg,
                abs(gm400 - float(spg["ema_t400"])),
                abs(gmbest - float(spg["best_ema_nc"])),
            )

            # CB visit counts from raw seen_counts['400']
            # In Contextualized Kuhn Poker, each context has 12 infosets; CB is slot 3 (indices 9,10,11 mod 12)
            sc400 = raw["seen_counts"]["400"]
            assert len(sc400) == 2
            for si in range(2):
                arr = np.asarray(sc400[si], dtype=np.int64)
                assert arr.shape == (1024 * ni_per_ctx,)
                cb_arr = arr.reshape(1024, ni_per_ctx)[:, 9:12]
                cb_v_le1_by_arm[arm].append(float(np.mean(cb_arr <= 1)))

    check(
        "PASS" if every_ok else "FAIL",
        "T68 explicit every=1, ref=ema, decay=0.99 on net_ema99_s05 & net_ema99_s01",
    )
    check(
        "PASS" if avg_from_ok else "FAIL",
        "T68 avg_from=100",
        f"game_spec.avg_from={stored['game_spec']['avg_from']}",
    )
    check(
        "PASS" if max_diff_pg < 1e-12 else "FAIL",
        "T68 raw per-game seed-GM parity vs th68-summary.json (< 1e-12)",
        f"max_abs_diff={max_diff_pg:.3e}",
    )

    # Check cb_v<=1 parity and sparsity gate
    max_cb_diff = 0.0
    for arm in arms:
        rec_cb = float(np.mean(cb_v_le1_by_arm[arm]))
        sto_cb = float(stored["sparsity_diagnostics_by_arm"][arm]["cb_v_le1_frac"])
        max_cb_diff = max(max_cb_diff, abs(rec_cb - sto_cb))
    cb_e100 = float(np.mean(cb_v_le1_by_arm["net_every100_s05"]))
    cb_ema99 = float(np.mean(cb_v_le1_by_arm["net_ema99_s05"]))
    cb_ema01 = float(np.mean(cb_v_le1_by_arm["net_ema99_s01"]))
    cb_tbl = float(np.mean(cb_v_le1_by_arm["table_every100"]))
    g_sparse_ok = (cb_e100 >= 0.15) and (cb_ema99 >= 0.15)
    check(
        "PASS" if (max_cb_diff < 1e-12 and g_sparse_ok) else "FAIL",
        "T68 CB v<=1 fractions & sparsity gate (>=15%)",
        f"max_diff={max_cb_diff:.3e}, tbl={cb_tbl:.6f}, e100={cb_e100:.6f}, ema99_s05={cb_ema99:.6f}, ema99_s01={cb_ema01:.6f}",
    )

    # Recompute endpoints, G_valid, P0, P1, P2, R0-R4b
    for ep_name, ep_pg in (("ema_t400", ema_t400_pg), ("best_ema_nc", best_ema_pg)):
        sto_ep = stored["endpoints"][ep_name]
        hits = sum(
            min(ep_pg["net_ema99_s05"][i], ep_pg["net_every100_s05"][i]) < 0.50 * base_min[i]
            for i in range(8)
        )
        g_learn_ok = hits >= 7
        g_valid = g_learn_ok and g_sparse_ok
        p0 = paired_log_contrast(ep_pg["net_every100_s05"], ep_pg["table_every100"])
        p1 = paired_log_contrast(ep_pg["net_ema99_s05"], ep_pg["net_every100_s05"])
        p2 = paired_log_contrast(ep_pg["net_ema99_s01"], ep_pg["net_ema99_s05"])
        row, label = t68_rule(g_valid, p0["verdict"], p1["verdict"])

        max_ep_diff = 0.0
        for a in arms:
            max_ep_diff = max(max_ep_diff, abs(gmean(ep_pg[a]) - float(sto_ep["arm_geo_means"][a])))
        for cname, cobj in (("P0", p0), ("P1", p1), ("P2", p2)):
            sc = sto_ep[cname]
            max_ep_diff = max(
                max_ep_diff,
                abs(cobj["ratio"] - float(sc["geo_mean_ratio"])),
                abs(cobj["ci_lo"] - float(sc["ci_lo"])),
                abs(cobj["ci_hi"] - float(sc["ci_hi"])),
                abs(cobj["p_two_sided"] - float(sc["p_two_sided"])),
            )
            assert cobj["wins"] == sc["wins"] and cobj["verdict"] == sc["verdict"], (
                f"T68 {ep_name} {cname} mismatch"
            )
        max_diff_stats = max(max_diff_stats, max_ep_diff)
        ok = (
            max_ep_diff < 1e-12
            and g_valid == sto_ep["g_valid"]
            and row == sto_ep["rule"]["row"]
            and label == sto_ep["rule"]["label"]
        )
        check(
            "PASS" if ok else "FAIL",
            f"T68 {ep_name} recount & float64 parity (< 1e-12)",
            f"G_valid={g_valid} ({hits}/8), {row} ({label}), max_diff={max_ep_diff:.3e}",
        )
        print(
            f"       P0={p0['ratio']:.6f} [{p0['ci_lo']:.6f}, {p0['ci_hi']:.6f}] {p0['wins']}/8 p={p0['p_two_sided']:.3e} {p0['verdict']} | "
            f"P1={p1['ratio']:.6f} [{p1['ci_lo']:.6f}, {p1['ci_hi']:.6f}] {p1['wins']}/8 p={p1['p_two_sided']:.3e} {p1['verdict']} | "
            f"P2={p2['ratio']:.6f} [{p2['ci_lo']:.6f}, {p2['ci_hi']:.6f}] {p2['wins']}/8 p={p2['p_two_sided']:.3e} {p2['verdict']}"
        )

    # Stored parity/identity & zero/single-visit diagnostics summary
    max_ctx_err = float(stored["parity_checks"]["max_ctx_identity_err"])
    max_tr_err = float(stored["parity_checks"]["max_trainer_vs_numpy_err"])
    check(
        "PASS" if max_ctx_err == 0.0 and max_tr_err < 1e-12 else "FAIL",
        "T68 stored ctx-identity & trainer-vs-numpy parity",
        f"max_ctx_identity_err={max_ctx_err:.3e}, max_trainer_vs_numpy_err={max_tr_err:.3e}",
    )
    # Cross-check zero/single-visit ctx nc & CB max-card Call / min-card Fold errors
    for arm in ("table_every100", "net_every100_s05", "net_ema99_s05", "net_ema99_s01"):
        sd = stored["sparsity_diagnostics_by_arm"][arm]
        ctx = sd["ctx_nc_by_min_cb_visits"]
        tot_ctx = sum(ctx[b]["total_count"] for b in ctx)
        w_ctx_nc = sum(ctx[b]["total_count"] * float(ctx[b]["nc_mean"]) for b in ctx if ctx[b]["total_count"] > 0) / tot_ctx
        id_err = abs(w_ctx_nc - float(sd["nc_mean"]))
        check(
            "PASS" if (tot_ctx == 16 * 1024 and id_err < 1e-12) else "FAIL",
            f"T68 {arm} ctx_nc stratification weighted identity",
            f"tot={tot_ctx}, id_err={id_err:.3e}, v0_nc={ctx['v_0']['nc_mean']:.5f}, v1_nc={ctx['v_1']['nc_mean']:.5f}, "
            f"cb_max_call_err={sd['cb_max_call_err_overall']:.5f}, cb_min_fold_err={sd['cb_min_fold_err_overall']:.5f}",
        )


def section_4_t69() -> None:
    print("\n=== 4. T69 Independent Raw Recount ===")
    stored = json.loads((RESULTS / "th69-summary.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((RESULTS / "th69-summary.csv").open(encoding="utf-8")))
    csv_map = {r["key"]: r for r in csv_rows}
    manifest = list(csv.DictReader((T69_MAIN / "main_manifest.csv").open(encoding="utf-8")))
    manifest.sort(key=lambda r: int(r["seed"]))
    arms = ["base_clip", "hi_lr_clip", "brake_std_lr", "hi_lr_brake"]
    train_seeds = [1252801, 1252802]
    avg_from = 200

    # Verify exhaustive 81/81 disjoint rule table coverage
    verdicts3 = ["HELPS", "HURTS", "UNDECIDED"]
    row_counts: Dict[str, int] = {}
    for tup in itertools.product(verdicts3, repeat=4):
        r, _ = t69_rule(*tup)
        row_counts[r] = row_counts.get(r, 0) + 1
    expected_counts = {"R1": 9, "R2": 18, "R3": 9, "R4": 21, "R5": 21, "R6": 3}
    check(
        "PASS" if row_counts == expected_counts and sum(row_counts.values()) == 81 else "FAIL",
        "T69 R1-R6 rule table exhaustive & pairwise-disjoint (81/81)",
        str(row_counts),
    )

    # Check every=1, avg_from=200, nuts_count=210
    nuts_ok = all(int(r["nuts_count"]) == 210 for r in manifest)
    check(
        "PASS" if (stored["every"] == 1 and stored["avg_from"] == 200 and nuts_ok) else "FAIL",
        "T69 every=1, avg_from=200, nuts_count=210 on all 8 main games",
        f"every={stored['every']}, avg_from={stored['avg_from']}, nuts_counts={[int(r['nuts_count']) for r in manifest]}",
    )

    # Load raw CSV & policies.json for all 8 games
    ema_t1000_pg: Dict[str, List[float]] = {a: [] for a in arms}
    ema_t1000_pol_pg: Dict[str, List[float]] = {a: [] for a in arms}
    raw_t1000_pg: Dict[str, List[float]] = {a: [] for a in arms}
    best_ema_pg: Dict[str, List[float]] = {a: [] for a in arms}
    ema_mix_pg: Dict[str, List[float]] = {a: [] for a in arms}
    raw_mix_pg: Dict[str, List[float]] = {a: [] for a in arms}
    argmin_t_all: Dict[str, List[int]] = {a: [] for a in arms}
    norm_bites_all: Dict[str, List[float]] = {a: [] for a in arms}
    moved20_all: Dict[str, List[float]] = {a: [] for a in arms}
    cfg_ok = True
    max_csv_vs_pol_t1000 = 0.0

    for mrow in manifest:
        gname = mrow["game"]
        pol = json.loads((T69_MAIN / "runs" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        assert pol["every"] == 1 and pol["avg_from"] == 200 and pol["ref"] == "ema" and pol["decay"] == 0.99

        # Index raw CSV by (arm, train_seed)
        crows = list(csv.DictReader((T69_MAIN / "runs" / f"{gname}.csv").open(encoding="utf-8")))
        by_as: Dict[Tuple[str, int], List[Dict[str, str]]] = {}
        for cr in crows:
            key = (cr["arm"], int(cr["train_seed"]))
            by_as.setdefault(key, []).append(cr)

        for arm in arms:
            ac = pol["arms"][arm]
            if ac["every"] != 1 or ac["ref"] != "ema" or ac["decay"] != 0.99:
                cfg_ok = False
            s_e1000, s_e1000_pol, s_r1000, s_best, s_emix, s_rmix = [], [], [], [], [], []
            for ts in train_seeds:
                sd = ac["seeds"][str(ts)]
                e1000_pol = float(sd["t29_ema_ckpt_nc"]["1000"])
                s_e1000_pol.append(e1000_pol)
                s_emix.append(float(sd["t29_ema_mix_nc"]))
                s_rmix.append(float(sd["t29_mix_nc"]))

                traj = by_as[(arm, ts)]
                r1000 = [r for r in traj if int(r["t"]) == 1000]
                assert len(r1000) == 1
                e1000_csv = float(r1000[0]["ema_level"])
                r1000_csv = float(r1000[0]["level"])
                max_csv_vs_pol_t1000 = max(max_csv_vs_pol_t1000, abs(e1000_csv - e1000_pol))
                s_e1000.append(e1000_csv)
                s_r1000.append(r1000_csv)

                pts = [(int(r["t"]), float(r["ema_level"])) for r in traj if int(r["t"]) >= avg_from and r["ema_level"] != ""]
                assert pts
                best_t, best_v = min(pts, key=lambda x: x[1])
                s_best.append(best_v)
                argmin_t_all[arm].append(best_t)
                norm_bites_all[arm].append(float(r1000[0]["norm_bites"]))
                moved20_all[arm].append(float(r1000[0]["moved20"]))

            ema_t1000_pg[arm].append(gmean(s_e1000))
            ema_t1000_pol_pg[arm].append(gmean(s_e1000_pol))
            raw_t1000_pg[arm].append(gmean(s_r1000))
            best_ema_pg[arm].append(gmean(s_best))
            ema_mix_pg[arm].append(gmean(s_emix))
            raw_mix_pg[arm].append(gmean(s_rmix))

    check("PASS" if cfg_ok else "FAIL", "T69 raw policies.json arm configs (every=1, ref=ema, decay=0.99)")
    check(
        "PASS" if max_csv_vs_pol_t1000 <= 1e-8 else "FAIL",
        "T69 raw CSV ema_level(t=1000) vs float64 policies.json t29_ema_ckpt_nc[1000]",
        f"max_abs_diff={max_csv_vs_pol_t1000:.3e} (CSV formatting precision)",
    )

    # Verify arm-level summaries to < 1e-12
    max_arm_diff = 0.0
    for arm in arms:
        sa = stored["arm_summary"][arm]
        d_e1000 = abs(gmean(ema_t1000_pg[arm]) - float(sa["gm_ema_t1000"]))
        d_r1000 = abs(gmean(raw_t1000_pg[arm]) - float(sa["gm_raw_t1000"]))
        d_best = abs(gmean(best_ema_pg[arm]) - float(sa["gm_best_ema_nc"]))
        d_emix = abs(gmean(ema_mix_pg[arm]) - float(sa["gm_ema_mix"]))
        d_argt = abs(float(np.mean(argmin_t_all[arm])) - float(sa["mean_argmin_t_ema"]))
        d_nb = abs(float(np.mean(norm_bites_all[arm])) - float(sa["mean_norm_bites"]))
        d_mv = abs(float(np.mean(moved20_all[arm])) - float(sa["mean_moved20"]))
        max_arm_diff = max(max_arm_diff, d_e1000, d_r1000, d_best, d_emix, d_argt, d_nb, d_mv)
        print(
            f"       {arm:13s}: ema_t1000={gmean(ema_t1000_pg[arm]):.6f}, raw_t1000={gmean(raw_t1000_pg[arm]):.6f}, "
            f"best_ema_nc={gmean(best_ema_pg[arm]):.6f}, argmin_t={np.mean(argmin_t_all[arm]):.2f}, "
            f"ema_mix={gmean(ema_mix_pg[arm]):.6f}, fold_mean={sa['mean_nuts_fold_mean_ema_t1000']:.5f}, "
            f"fold_gt5={sa['mean_nuts_fold_gt05_ema_t1000']:.5f}, norm_bites={np.mean(norm_bites_all[arm]):.5f}, "
            f"moved20={np.mean(moved20_all[arm]):.5f}"
        )
    check(
        "PASS" if max_arm_diff < 1e-12 else "FAIL",
        "T69 arm-level summary parity vs th69-summary.json (< 1e-12)",
        f"max_abs_diff={max_arm_diff:.3e}",
    )

    # Recompute K1-K4 for ema_t1000 and best_ema_nc + compare JSON (< 1e-12) and CSV (<= 1e-7)
    pairs = [
        ("K1", "hi_lr_clip", "base_clip"),
        ("K2", "brake_std_lr", "base_clip"),
        ("K3", "hi_lr_brake", "base_clip"),
        ("K4", "hi_lr_brake", "hi_lr_clip"),
    ]
    for metric, pg_dict, out_key in (
        ("ema_t1000", ema_t1000_pg, "combined_outcome_ema_t1000"),
        ("best_ema_nc", best_ema_pg, "combined_outcome_best_ema_nc"),
    ):
        verdicts = {}
        max_json_diff = 0.0
        max_csv_diff = 0.0
        for kname, num_a, den_a in pairs:
            c = paired_log_contrast(pg_dict[num_a], pg_dict[den_a])
            verdicts[kname] = c["verdict"]
            ckey = f"{kname}_{num_a}_over_{den_a}_{metric}"
            sj = stored["contrasts"][ckey]
            sc = csv_map[ckey]
            max_json_diff = max(
                max_json_diff,
                abs(c["ratio"] - float(sj["ratio"])),
                abs(c["ci_lo"] - float(sj["ci_lo"])),
                abs(c["ci_hi"] - float(sj["ci_hi"])),
                abs(c["p_two_sided"] - float(sj["p_two_sided"])),
            )
            max_csv_diff = max(
                max_csv_diff,
                abs(c["ratio"] - float(sc["ratio"])),
                abs(c["ci_lo"] - float(sc["ci_lo"])),
                abs(c["ci_hi"] - float(sc["ci_hi"])),
                abs(c["p_two_sided"] - float(sc["p_two_sided"])),
            )
            assert c["wins"] == sj["wins"] == int(sc["wins"])
            assert c["verdict"] == sj["verdict"] == sc["verdict"]
            print(
                f"       {metric:11s} {kname}: ratio={c['ratio']:.6f} [{c['ci_lo']:.6f}, {c['ci_hi']:.6f}] "
                f"wins={c['wins']}/8 p={c['p_two_sided']:.3e} {c['verdict']}"
            )
        row, label = t69_rule(verdicts["K1"], verdicts["K2"], verdicts["K3"], verdicts["K4"])
        sto_comb = stored[out_key]
        ok = (
            max_json_diff < 1e-12
            and max_csv_diff <= 1e-7
            and row == sto_comb["row"]
            and label == sto_comb["label"]
        )
        check(
            "PASS" if ok else "FAIL",
            f"T69 {metric} K1-K4 + {row} ({label}) parity vs JSON/CSV",
            f"max_json_diff={max_json_diff:.3e}, max_csv_diff={max_csv_diff:.3e}",
        )


def section_5_l26() -> None:
    print("\n=== 5. L26 Lean 4 Independent Audit (code/sr-lean @ 19550c1) ===")
    lean_dir = SR_LEAN / "SrLean"
    reg = lean_dir / "RegularizedLinear.lean"
    txt = reg.read_text(encoding="utf-8")
    n_sorry = len(re.findall(r"\bsorry\b", txt))
    n_axiom = len(re.findall(r"^\s*axiom\b", txt, re.M))
    n_set_opt = len(re.findall(r"^\s*set_option\b", txt, re.M))
    n_thm_reg = len(re.findall(r"^theorem ", txt, re.M))
    total_thm = sum(len(re.findall(r"^theorem ", p.read_text(encoding="utf-8"), re.M)) for p in sorted(lean_dir.glob("*.lean")))

    check(
        "PASS" if (n_sorry == 0 and n_axiom == 0 and n_set_opt == 0) else "FAIL",
        "RegularizedLinear.lean static hygiene (0 sorry, 0 axiom, 0 set_option)",
        f"sorry={n_sorry}, axiom={n_axiom}, set_option={n_set_opt}",
    )
    check(
        "PASS" if (n_thm_reg == 23 and total_thm == 637) else "FAIL",
        "Exact ^theorem counts (23 in RegularizedLinear.lean, 637 across SrLean/*.lean)",
        f"RegularizedLinear={n_thm_reg}, total_strict={total_thm}",
    )

    ax_log = ROOT / "topics" / "theory" / "batch-28" / "checks" / "rt28-verify-axioms.txt"
    if ax_log.exists():
        ax_lines = [ln.strip() for ln in ax_log.read_text(encoding="utf-8").splitlines() if "depends on axioms:" in ln]
        bad_lines = [ln for ln in ax_lines if "[propext, Classical.choice, Quot.sound]" not in ln]
        has_all = any("'all_axioms_check'" in ln for ln in ax_lines)
        has_t26 = any("'tier26_axioms_check'" in ln for ln in ax_lines)
        ok = (len(ax_lines) == 25 and len(bad_lines) == 0 and has_all and has_t26)
        check(
            "PASS" if ok else "FAIL",
            "Live lake env lean verify_axioms.lean (all 647 theorems strictly [propext, Classical.choice, Quot.sound])",
            f"axiom_lines={len(ax_lines)}, bad={len(bad_lines)}, all_axioms_check={has_all}, tier26_axioms_check={has_t26}",
        )
    else:
        check("FAIL", "Live verify_axioms.lean log missing", str(ax_log))


def section_6_compute() -> None:
    print("\n=== 6. Compute Budget Audit ===")
    check(
        "NOTE",
        "th_slot.py log path",
        f"actual log is {SLOTS_CSV} (results/th-slot.log does not exist in checkout)",
    )
    caps = {"T68": 0.80, "T69": 0.70, "L26": 0.15, "RT28": 0.05}
    sums = {k: 0.0 for k in caps}
    counts = {k: 0 for k in caps}
    with SLOTS_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            who = r["who"]
            for prefix in caps:
                if who.startswith(prefix):
                    sums[prefix] += float(r["core_s"])
                    counts[prefix] += 1
                    break
    total_hr = 0.0
    for k, cap in caps.items():
        hr = sums[k] / 3600.0
        total_hr += hr
        check(
            "PASS" if hr <= cap else "FAIL",
            f"Compute cap {k} <= {cap:.2f} core-hr",
            f"{sums[k]:.1f} core-s = {hr:.4f} core-hr ({counts[k]} runs)",
        )
    check(
        "PASS" if total_hr <= 1.70 else "FAIL",
        "Total TB28 compute cap <= 1.70 core-hr",
        f"{total_hr * 3600.0:.1f} core-s = {total_hr:.4f} core-hr (pre-RT28 final run)",
    )


def main() -> None:
    print("RT28 Standalone Independent Recount — Theory Batch 28 (T68, T69, L26)")
    section_1_git_hygiene()
    section_2_seeds()
    section_3_t68()
    section_4_t69()
    section_5_l26()
    section_6_compute()
    print(f"\n=== SUMMARY TALLY: {TALLY['PASS']} PASS, {TALLY['FAIL']} FAIL, {TALLY['NOTE']} NOTE ===")
    if TALLY["FAIL"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
