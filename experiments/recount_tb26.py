"""Standalone Independent Recount for Theory Batch 26 (T64, T65, L24).

Hard rule: Does NOT import th64_run.py or th65_run.py (or their test modules).
Reads raw files directly from disk and cross-checks against results/*.csv and
results/*-summary.json, Lean source files, git diffs, and runs.csv.

Outputs a full check-by-check ledger to stdout and optionally saves it via --out.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
LAB_REPO = REPO_ROOT / "code" / "rust_mc_cfr-lab"
LEAN_REPO = REPO_ROOT / "code" / "sr-lean"
RESULTS_DIR = LAB_REPO / "results"
T64_HOME = Path("F:/claude-hdd-scratch/theory/t64")
T65_HOME = Path("F:/claude-hdd-scratch/theory/t65")
RUNS_CSV = Path("F:/claude-hdd-scratch/theory/runs.csv")
FROZEN_VIEWS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")


class Ledger:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.n_pass = 0
        self.n_fail = 0
        self.n_note = 0

    def log(self, text: str = "") -> None:
        self.lines.append(text)
        print(text, flush=True)

    def check(self, cond: bool, label: str, detail: str = "") -> bool:
        tag = "PASS" if cond else "FAIL"
        if cond:
            self.n_pass += 1
        else:
            self.n_fail += 1
        msg = f"[{tag}] {label}" + (f" | {detail}" if detail else "")
        self.log(msg)
        return cond

    def note(self, label: str, detail: str = "") -> None:
        self.n_note += 1
        msg = f"[NOTE] {label}" + (f" | {detail}" if detail else "")
        self.log(msg)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _git_diff_names(repo: Path, rev_range: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", rev_range],
        text=True,
        capture_output=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _paired_log_stats(num: np.ndarray, den: np.ndarray, floor: float = 1e-9) -> dict:
    assert len(num) == len(den) and len(num) >= 2
    n = len(num)
    df = n - 1
    d = np.log(np.maximum(num, floor)) - np.log(np.maximum(den, floor))
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
        p_val = 1.0 if mean == 0.0 else 0.0
    else:
        t_stat = mean / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    ci_lo = math.exp(mean - t_crit * se)
    ci_hi = math.exp(mean + t_crit * se)
    wins = int(np.sum(num < den))
    return dict(
        n=n,
        df=df,
        t_crit=t_crit,
        t_stat=t_stat,
        log_mean=mean,
        log_sd=sd,
        log_se=se,
        ratio=math.exp(mean),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        wins=wins,
        p_two_sided=p_val,
    )


def _paired_arith_stats(num: np.ndarray, den: np.ndarray) -> dict:
    n = len(num)
    df = n - 1
    diff = num - den
    mean_num = float(np.mean(num))
    mean_den = float(np.mean(den))
    mean_diff = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    t_stat = mean_diff / se if se > 0 else (0.0 if mean_diff == 0 else math.copysign(math.inf, mean_diff))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df)) if se > 0 else (1.0 if mean_diff == 0 else 0.0)
    return dict(
        n=n,
        df=df,
        mean_num=mean_num,
        mean_den=mean_den,
        ratio_of_means=mean_num / mean_den,
        mean_diff=mean_diff,
        diff_ci_lo=mean_diff - t_crit * se,
        diff_ci_hi=mean_diff + t_crit * se,
        t_stat=t_stat,
        p_two_sided=p_val,
        wins=int(np.sum(num < den)),
    )


def _verdict_t64(st: dict) -> str:
    if st["ci_hi"] < 0.85 and st["wins"] >= 6:
        return "HELPS"
    if st["ci_lo"] > 1.15 and st["wins"] <= 2:
        return "HURTS"
    return "UNDECIDED"


def _map_t64_r1_r6(c1: str, c2: str, c3: str) -> str:
    if c1 == "HELPS" and c2 == "HELPS" and c3 == "HELPS":
        return "R1"
    if (c2 == "HELPS" or c3 == "HELPS") and c2 != "HURTS" and c3 != "HURTS":
        return "R2"
    if c1 == "HELPS" and c2 != "HELPS" and c3 != "HELPS":
        return "R3"
    if {c2, c3} == {"HELPS", "HURTS"}:
        return "R4"
    if "HELPS" not in (c1, c2, c3) and "HURTS" in (c1, c2, c3):
        return "R5"
    if c1 == "UNDECIDED" and c2 == "UNDECIDED" and c3 == "UNDECIDED":
        return "R6"
    raise AssertionError(f"Unmapped T64 triple: {(c1, c2, c3)}")


def _verdict_t65(st: dict) -> str:
    if st["ci_hi"] < 0.85 and st["wins"] >= 12:
        return "HELPS"
    if st["ci_lo"] > 1.15 and st["wins"] <= 4:
        return "HURTS"
    return "UNDECIDED"


def _map_t65_r1_r5(d_h: bool, l_h: bool, r_h: bool) -> str:
    if l_h and not d_h:
        return "R1"
    if d_h and l_h:
        return "R2"
    if r_h and not l_h and not d_h:
        return "R3"
    if d_h and not l_h:
        return "R4"
    return "R5"


def _load_signal_game(json_path: Path) -> dict:
    g = json.loads(json_path.read_text(encoding="utf-8"))
    A = int(g["actions"])
    NI = len(g["player"])
    player = np.asarray(g["player"], dtype=np.int64)
    inputs = np.asarray(g["inputs"], dtype=np.float64)
    legal = np.zeros((NI, A), dtype=bool)
    for i, kinds in enumerate(g["legal"]):
        legal[i, kinds] = True
    chance = np.asarray(g["chance"], dtype=np.float64)
    value = np.asarray(g["value"], dtype=np.float64)
    own = g["own"]
    L = len(value)
    last = [
        np.asarray([leaf[p][-1] if leaf[p] else A * NI for leaf in own], dtype=np.int64)
        for p in (0, 1)
    ]
    before_raw = np.asarray(g["before"], dtype=np.int64)
    before = np.asarray([b if b >= 0 else A * NI for b in before_raw], dtype=np.int64)
    depth = [0] * NI
    for i in range(NI):
        b, d = int(before_raw[i]), 0
        while b >= 0:
            b, d = int(before_raw[b // A]), d + 1
        depth[i] = d
    levels = [
        np.asarray([i for i in range(NI) if depth[i] == d], dtype=np.int64)
        for d in range(max(depth) + 1)
    ]
    legal_counts = legal.sum(axis=1)
    choice_mask = legal_counts > 1

    # Leaf-derived Round-1 unbeatable-hand (nuts) mask
    showdown_by_slot: dict[int, list[int]] = {}
    for ell, leaf in enumerate(own):
        if any((int(sl) % A) == 0 for p in (0, 1) for sl in leaf[p]):
            continue
        for p in (0, 1):
            for sl in leaf[p]:
                showdown_by_slot.setdefault(int(sl), []).append(ell)
    nuts_idx = []
    for i in range(NI):
        if int(inputs[i, 2]) != 1:
            continue
        if not (bool(legal[i, 0]) and bool(legal[i, 1])):
            continue
        leaves_ell = showdown_by_slot.get(i * A + 1, [])
        if not leaves_ell:
            continue
        p = int(player[i])
        pays = value[leaves_ell] if p == 0 else -value[leaves_ell]
        if bool(np.all(pays > 0.0)):
            nuts_idx.append(i)

    return dict(
        raw=g,
        A=A,
        NI=NI,
        L=L,
        player=player,
        inputs=inputs,
        legal=legal,
        legal_counts=legal_counts,
        choice_mask=choice_mask,
        chance=chance,
        value=value,
        last=last,
        before=before,
        levels=levels,
        nuts_idx=np.asarray(nuts_idx, dtype=np.int64),
    )


def _sig_plan(gd: dict, policy: np.ndarray) -> np.ndarray:
    NI, A = gd["NI"], gd["A"]
    x = np.zeros(NI * A + 1, dtype=np.float64)
    x[-1] = 1.0
    ar = np.arange(A, dtype=np.int64)
    for level in gd["levels"]:
        idx = level[:, None] * A + ar[None, :]
        x[idx] = x[gd["before"][level]][:, None] * policy[level]
    return x


def _sig_pol_from_plan(gd: dict, plan: np.ndarray) -> np.ndarray:
    NI, A = gd["NI"], gd["A"]
    x = plan[:-1].reshape(NI, A)
    tot = x.sum(axis=1, keepdims=True)
    unif = gd["legal"].astype(np.float64) / gd["legal_counts"][:, None]
    return np.where(tot > 0.0, x / np.maximum(tot, 1e-300), unif)


def _sig_nash_conv(gd: dict, policy: np.ndarray) -> float:
    NI, A = gd["NI"], gd["A"]
    plan = _sig_plan(gd, policy)
    total = 0.0
    for p in (0, 1):
        g_arr = np.zeros(NI * A + 1, dtype=np.float64)
        pay = (gd["value"] if p == 0 else -gd["value"]) * gd["chance"] * plan[gd["last"][1 - p]]
        np.add.at(g_arr, gd["last"][p], pay)
        for level in reversed(gd["levels"]):
            mine = level[gd["player"][level] == p]
            if len(mine) == 0:
                continue
            vals = np.where(gd["legal"][mine], g_arr[:-1].reshape(NI, A)[mine], -math.inf).max(axis=1)
            np.add.at(g_arr, gd["before"][mine], vals)
        total += float(g_arr[-1])
    return total / 2.0


def _sig_nuts(gd: dict, policy: np.ndarray) -> tuple[float, float]:
    probs = policy[gd["nuts_idx"], 0]
    return float(np.mean(probs)), float(np.mean(probs > 0.05))


def _check_table_some(game_str: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [str(FROZEN_VIEWS), game_str],
        text=True,
        capture_output=True,
        check=True,
    )
    txt = proc.stdout + proc.stderr
    has_table = "table: Some(" in txt
    m = re.search(r"table:\s*Some\((\d+)\)", txt)
    return has_table, (m.group(1) if m else "")


def audit_hygiene(L: Ledger) -> None:
    L.log("\n=== 1. SHARED-CODE & SEED HYGIENE ===")
    lab_diff = _git_diff_names(LAB_REPO, "13ccaf8..HEAD")
    forbidden_prefixes = (
        "experiments/t29_learn.py",
        "experiments/t94_trainer.py",
        "experiments/t75_",
        "experiments/t81_",
        "t71/bin/",
    )
    bad_edits = [f for f in lab_diff if f.startswith(forbidden_prefixes)]
    expected_lab = {
        "experiments/th64_run.py",
        "experiments/th64_tests.py",
        "experiments/th65_run.py",
        "experiments/th65_tests.py",
        "results/th64-games.csv",
        "results/th64-summary.csv",
        "results/th64-summary.json",
        "results/th65-games.csv",
        "results/th65-summary.csv",
        "results/th65-summary.json",
    }
    L.check(len(bad_edits) == 0, "lab shared-code zero edits", f"bad={bad_edits}")
    L.check(
        set(lab_diff) == expected_lab and len(lab_diff) == 10,
        "lab diff matches exact 10 TB26 files",
        f"count={len(lab_diff)}, extra={sorted(set(lab_diff)-expected_lab)}, missing={sorted(expected_lab-set(lab_diff))}",
    )

    # Check T64 & T65 seed reservations
    t64_manifest = list(csv.DictReader((T64_HOME / "main" / "main_manifest.csv").open(encoding="utf-8")))
    t64_seeds = [int(r["seed"]) for r in t64_manifest]
    t64_train_seeds: set[int] = set()
    for r in t64_manifest:
        pj = T64_HOME / "main" / "runs" / f"{r['game']}_policies.json"
        d = json.loads(pj.read_text(encoding="utf-8"))
        for s in d["seeds"]:
            t64_train_seeds.add(int(s))
    all_t64_seeds = set(t64_seeds) | t64_train_seeds

    t65_sel = json.loads((T65_HOME / "selected-main.json").read_text(encoding="utf-8"))
    t65_seeds = {int(g["seed"]) for g in t65_sel["games"]}

    L.check(
        all(1_245_000 <= s <= 1_245_999 for s in all_t64_seeds) and len(t64_seeds) == 8,
        "T64 seeds in [1,245,000, 1,245,999]",
        f"game_seeds={sorted(t64_seeds)}, train_seeds={sorted(t64_train_seeds)}",
    )
    L.check(
        all(1_246_000 <= s <= 1_246_999 for s in t65_seeds) and len(t65_seeds) == 16,
        "T65 seeds in [1,246,000, 1,246,999]",
        f"n={len(t65_seeds)}, min={min(t65_seeds)}, max={max(t65_seeds)}",
    )
    L.check(
        len(all_t64_seeds & t65_seeds) == 0,
        "T64 and T65 seeds strictly disjoint",
        f"overlap={sorted(all_t64_seeds & t65_seeds)}",
    )


def audit_t64(L: Ledger) -> None:
    L.log("\n=== 2. T64 INDEPENDENT RECOUNT (RAW FILES -> SUMMARY) ===")
    # Partition 27/27 disjointness
    counts: dict[str, int] = {}
    for c1, c2, c3 in itertools.product(("HELPS", "HURTS", "UNDECIDED"), repeat=3):
        r = _map_t64_r1_r6(c1, c2, c3)
        counts[r] = counts.get(r, 0) + 1
    L.check(
        counts == {"R1": 1, "R2": 8, "R3": 4, "R4": 6, "R5": 7, "R6": 1} and sum(counts.values()) == 27,
        "T64 R1-R6 disjoint 27/27 partition",
        f"counts={dict(sorted(counts.items()))}",
    )

    manifest_rows = list(csv.DictReader((T64_HOME / "main" / "main_manifest.csv").open(encoding="utf-8")))
    games_csv_all = list(csv.DictReader((RESULTS_DIR / "th64-games.csv").open(encoding="utf-8")))
    games_csv_rows = [r for r in games_csv_all if r["role"] == "main"]
    games_csv_trial = [r for r in games_csv_all if r["role"] == "trial"]
    summary_ref = json.loads((RESULTS_DIR / "th64-summary.json").read_text(encoding="utf-8"))

    L.check(
        len(manifest_rows) == 8 and len(games_csv_rows) == 8 and len(games_csv_trial) == 1,
        "T64 manifest & games.csv row count (8 main + 1 trial)",
        f"manifest={len(manifest_rows)}, csv_main={len(games_csv_rows)}, csv_trial={len(games_csv_trial)}",
    )

    # Cross-check manifest vs th64-games.csv
    max_gcsv_err = 0.0
    for mr, gr in zip(manifest_rows, games_csv_rows):
        for col in ("role", "game", "seed", "table_seed", "generator", "sha256", "NI", "choice_infosets", "A", "L", "nuts_count"):
            if mr[col] != gr[col]:
                max_gcsv_err = math.inf
        for col in ("range", "value_min", "value_max", "nc_uniform"):
            max_gcsv_err = max(max_gcsv_err, abs(float(mr[col]) - float(gr[col])))
    L.check(max_gcsv_err <= 1e-8, "T64 main_manifest.csv vs results/th64-games.csv", f"max_err={max_gcsv_err:.3e}")

    # Verify SHA-256, table: Some(, shape, nuts directly from game JSON files
    shas: set[str] = set()
    shape_ok = True
    table_ok = True
    table_detail: list[str] = []
    game_data: dict[str, dict] = {}
    for mr in manifest_rows:
        gpath = Path(mr["json_path"])
        raw_bytes = gpath.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        shas.add(sha)
        if sha != mr["sha256"]:
            shape_ok = False
        gd = _load_signal_game(gpath)
        game_data[mr["game"]] = gd
        vrange = float(gd["value"].max() - gd["value"].min())
        if not (
            gd["NI"] == 1160
            and int(gd["choice_mask"].sum()) == 1160
            and gd["A"] == 3
            and gd["L"] == 5580
            and abs(vrange - 2.0) < 1e-12
            and len(gd["nuts_idx"]) == 210
        ):
            shape_ok = False
        if FROZEN_VIEWS.exists():
            ok_tbl, tseed = _check_table_some(gd["raw"]["game"])
            if not ok_tbl or tseed != mr["table_seed"]:
                table_ok = False
                table_detail.append(f"{mr['game']}:ok={ok_tbl},tseed={tseed}!={mr['table_seed']}")
        else:
            table_ok = False
            table_detail.append("FROZEN_VIEWS missing")

    L.check(len(shas) == 8, "T64 8/8 unique SHA-256 from game JSON bytes", f"unique={len(shas)}")
    L.check(shape_ok, "T64 shape/range/nuts/SHA match", "NI=1160, A=3, L=5580, range=2.0, nuts=210")
    L.check(table_ok, "T64 8/8 table: Some(...) & table_seed verified via frozen t29_views", f"issues={table_detail}")

    # Load all raw policies JSONs & raw per-game CSVs
    arms = ("thin_256", "batch_4x", "half_lr", "strong_pull")
    mix_ckpts = ("700", "800", "900", "1000")
    max_nc_err = 0.0
    max_mix_err = 0.0
    max_csv_t1000_err = 0.0

    ema_t1000: dict[str, list[float]] = {a: [] for a in arms}
    ema_t1000_ar: dict[str, list[float]] = {a: [] for a in arms}
    raw_t1000: dict[str, list[float]] = {a: [] for a in arms}
    raw_t1000_ar: dict[str, list[float]] = {a: [] for a in arms}
    best_ema_nc: dict[str, list[float]] = {a: [] for a in arms}
    best_ema_nc_ar: dict[str, list[float]] = {a: [] for a in arms}
    argmin_t_ema: dict[str, list[float]] = {a: [] for a in arms}
    ema_t500: dict[str, list[float]] = {a: [] for a in arms}
    raw_t500: dict[str, list[float]] = {a: [] for a in arms}
    ema_mix: dict[str, list[float]] = {a: [] for a in arms}
    raw_mix: dict[str, list[float]] = {a: [] for a in arms}
    nuts_mean_ema: dict[str, list[float]] = {a: [] for a in arms}
    nuts_gt05_ema: dict[str, list[float]] = {a: [] for a in arms}
    nuts_mean_raw: dict[str, list[float]] = {a: [] for a in arms}
    nuts_gt05_raw: dict[str, list[float]] = {a: [] for a in arms}

    for mr in manifest_rows:
        gname = mr["game"]
        gd = game_data[gname]
        pjson = json.loads((T64_HOME / "main" / "runs" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        rcsv_rows = list(csv.DictReader((T64_HOME / "main" / "runs" / f"{gname}.csv").open(encoding="utf-8")))
        seeds = [str(s) for s in pjson["seeds"]]
        assert len(seeds) == 2

        # Index raw CSV trajectories by (arm, train_seed)
        traj_ema: dict[tuple[str, str], dict[int, float]] = {}
        traj_raw: dict[tuple[str, str], dict[int, float]] = {}
        for row in rcsv_rows:
            key = (row["arm"], row["train_seed"])
            t = int(row["t"])
            if row["level"] != "":
                traj_raw.setdefault(key, {})[t] = float(row["level"])
            if row["ema_level"] != "":
                traj_ema.setdefault(key, {})[t] = float(row["ema_level"])

        for arm in arms:
            a_ema1000, a_raw1000, a_best, a_arg = [], [], [], []
            a_ema500, a_raw500, a_emamix, a_rawmix = [], [], [], []
            a_nm_e, a_ng_e, a_nm_r, a_ng_r = [], [], [], []
            for s in seeds:
                sd = pjson["arms"][arm]["seeds"][s]
                # Check all saved checkpoints for independent float64 nc parity
                for ck in ("300", "400", "500", "700", "800", "900", "1000"):
                    pol_r = np.asarray(sd["ckpts"][ck], dtype=np.float64)
                    pol_e = np.asarray(sd["ema_ckpts"][ck], dtype=np.float64)
                    nc_r = _sig_nash_conv(gd, pol_r)
                    nc_e = _sig_nash_conv(gd, pol_e)
                    max_nc_err = max(max_nc_err, abs(nc_r - float(sd["t29_ckpt_nc"][ck])))
                    max_nc_err = max(max_nc_err, abs(nc_e - float(sd["t29_ema_ckpt_nc"][ck])))
                    if ck == "1000":
                        a_raw1000.append(nc_r)
                        a_ema1000.append(nc_e)
                        nm_e, ng_e = _sig_nuts(gd, pol_e)
                        nm_r, ng_r = _sig_nuts(gd, pol_r)
                        a_nm_e.append(nm_e)
                        a_ng_e.append(ng_e)
                        a_nm_r.append(nm_r)
                        a_ng_r.append(ng_r)
                        max_csv_t1000_err = max(max_csv_t1000_err, abs(nc_r - traj_raw[(arm, s)][1000]))
                        max_csv_t1000_err = max(max_csv_t1000_err, abs(nc_e - traj_ema[(arm, s)][1000]))
                    if ck == "500":
                        a_raw500.append(nc_r)
                        a_ema500.append(nc_e)

                # 4-ckpt sequence-form mix
                plan_r_mix = sum(0.25 * _sig_plan(gd, np.asarray(sd["ckpts"][ck], dtype=np.float64)) for ck in mix_ckpts)
                plan_e_mix = sum(0.25 * _sig_plan(gd, np.asarray(sd["ema_ckpts"][ck], dtype=np.float64)) for ck in mix_ckpts)
                nc_r_mix = _sig_nash_conv(gd, _sig_pol_from_plan(gd, plan_r_mix))
                nc_e_mix = _sig_nash_conv(gd, _sig_pol_from_plan(gd, plan_e_mix))
                max_mix_err = max(max_mix_err, abs(nc_r_mix - float(sd["t29_mix_nc"])))
                max_mix_err = max(max_mix_err, abs(nc_e_mix - float(sd["t29_ema_mix_nc"])))
                a_rawmix.append(nc_r_mix)
                a_emamix.append(nc_e_mix)

                # best_ema_nc over raw CSV trajectory (t >= 200)
                ema_pts = [(t, v) for t, v in traj_ema[(arm, s)].items() if t >= 200]
                t_best, v_best = min(ema_pts, key=lambda kv: (kv[1], kv[0]))
                a_best.append(v_best)
                a_arg.append(float(t_best))

            # Per-game geometric mean over R=2 seeds (with FLOOR=1e-9)
            def _gm2(vals: list[float], floor: float = 1e-9) -> float:
                return math.exp(0.5 * (math.log(max(vals[0], floor)) + math.log(max(vals[1], floor))))

            ema_t1000[arm].append(_gm2(a_ema1000))
            ema_t1000_ar[arm].append(0.5 * sum(a_ema1000))
            raw_t1000[arm].append(_gm2(a_raw1000))
            raw_t1000_ar[arm].append(0.5 * sum(a_raw1000))
            best_ema_nc[arm].append(_gm2(a_best))
            best_ema_nc_ar[arm].append(0.5 * sum(a_best))
            argmin_t_ema[arm].append(0.5 * sum(a_arg))
            ema_t500[arm].append(_gm2(a_ema500))
            raw_t500[arm].append(_gm2(a_raw500))
            ema_mix[arm].append(_gm2(a_emamix))
            raw_mix[arm].append(_gm2(a_rawmix))
            nuts_mean_ema[arm].append(0.5 * sum(a_nm_e))
            nuts_gt05_ema[arm].append(0.5 * sum(a_ng_e))
            nuts_mean_raw[arm].append(0.5 * sum(a_nm_r))
            nuts_gt05_raw[arm].append(0.5 * sum(a_ng_r))

    L.check(max_nc_err <= 1e-12, "T64 independent float64 nc vs t29_ckpt_nc/ema_ckpt_nc", f"max_err={max_nc_err:.3e}")
    L.check(max_mix_err <= 1e-12, "T64 independent 4-ckpt seq-form mix vs t29_mix_nc", f"max_err={max_mix_err:.3e}")
    L.check(max_csv_t1000_err <= 1e-8, "T64 raw CSV t=1000 vs recomputed policies JSON", f"max_err={max_csv_t1000_err:.3e}")

    # Compare arm summaries vs th64-summary.json
    max_arm_err = 0.0
    for arm in arms:
        ref = summary_ref["arm_summary"][arm]
        got = {
            "gm_ema_t1000": math.exp(float(np.mean(np.log(np.maximum(ema_t1000[arm], 1e-9))))),
            "gm_raw_t1000": math.exp(float(np.mean(np.log(np.maximum(raw_t1000[arm], 1e-9))))),
            "gm_best_ema_nc": math.exp(float(np.mean(np.log(np.maximum(best_ema_nc[arm], 1e-9))))),
            "mean_argmin_t_ema": float(np.mean(argmin_t_ema[arm])),
            "gm_ema_mix": math.exp(float(np.mean(np.log(np.maximum(ema_mix[arm], 1e-9))))),
            "gm_raw_mix": math.exp(float(np.mean(np.log(np.maximum(raw_mix[arm], 1e-9))))),
            "mean_nuts_fold_mean_ema_t1000": float(np.mean(nuts_mean_ema[arm])),
            "mean_nuts_fold_gt05_ema_t1000": float(np.mean(nuts_gt05_ema[arm])),
            "mean_nuts_fold_mean_raw_t1000": float(np.mean(nuts_mean_raw[arm])),
            "mean_nuts_fold_gt05_raw_t1000": float(np.mean(nuts_gt05_raw[arm])),
        }
        for k, v in got.items():
            max_arm_err = max(max_arm_err, abs(v - float(ref[k])))
        L.log(
            f"  T64 arm {arm:11s}: ema_t1000={got['gm_ema_t1000']:.6f}, best_ema_nc={got['gm_best_ema_nc']:.6f} "
            f"(argmin={got['mean_argmin_t_ema']:.2f}), ema_mix={got['gm_ema_mix']:.6f}, "
            f"nuts_ema_mean={got['mean_nuts_fold_mean_ema_t1000']:.6f}, nuts_ema_gt05={got['mean_nuts_fold_gt05_ema_t1000']:.6f}"
        )
    L.check(max_arm_err <= 1e-8, "T64 arm_summary parity vs th64-summary.json", f"max_err={max_arm_err:.3e}")

    # Recompute co-primary C1-C3, head-to-head, equal-LR, FLOOR=1e-12, arith sensitivity
    arr = lambda d, a: np.asarray(d[a], dtype=np.float64)
    contrast_specs = [
        ("C1_batch_4x_over_thin_256_ema_t1000", arr(ema_t1000, "batch_4x"), arr(ema_t1000, "thin_256"), 1e-9, True),
        ("C2_half_lr_over_thin_256_ema_t1000", arr(ema_t1000, "half_lr"), arr(ema_t1000, "thin_256"), 1e-9, True),
        ("C3_strong_pull_over_thin_256_ema_t1000", arr(ema_t1000, "strong_pull"), arr(ema_t1000, "thin_256"), 1e-9, True),
        ("C1_batch_4x_over_thin_256_best_ema_nc", arr(best_ema_nc, "batch_4x"), arr(best_ema_nc, "thin_256"), 1e-9, True),
        ("C2_half_lr_over_thin_256_best_ema_nc", arr(best_ema_nc, "half_lr"), arr(best_ema_nc, "thin_256"), 1e-9, True),
        ("C3_strong_pull_over_thin_256_best_ema_nc", arr(best_ema_nc, "strong_pull"), arr(best_ema_nc, "thin_256"), 1e-9, True),
        ("half_lr_over_batch_4x_ema_t1000", arr(ema_t1000, "half_lr"), arr(ema_t1000, "batch_4x"), 1e-9, False),
        ("strong_pull_over_batch_4x_ema_t1000", arr(ema_t1000, "strong_pull"), arr(ema_t1000, "batch_4x"), 1e-9, False),
        ("strong_pull_over_half_lr_ema_t1000", arr(ema_t1000, "strong_pull"), arr(ema_t1000, "half_lr"), 1e-9, False),
        ("eq_lr_half_lr_t1000_over_thin_256_t500_ema", arr(ema_t1000, "half_lr"), arr(ema_t500, "thin_256"), 1e-9, False),
        ("eq_lr_half_lr_t1000_over_thin_256_t500_raw", arr(raw_t1000, "half_lr"), arr(raw_t500, "thin_256"), 1e-9, False),
        ("C1_batch_4x_over_thin_256_ema_t1000_f12", arr(ema_t1000, "batch_4x"), arr(ema_t1000, "thin_256"), 1e-12, False),
        ("C2_half_lr_over_thin_256_ema_t1000_f12", arr(ema_t1000, "half_lr"), arr(ema_t1000, "thin_256"), 1e-12, False),
        ("C3_strong_pull_over_thin_256_ema_t1000_f12", arr(ema_t1000, "strong_pull"), arr(ema_t1000, "thin_256"), 1e-12, False),
    ]
    max_c_err = 0.0
    max_c_where = ""
    v_ema = {}
    v_best = {}
    for name, num, den, flr, has_v in contrast_specs:
        st = _paired_log_stats(num, den, floor=flr)
        ref = summary_ref["contrasts"][name]
        for k in ("ratio", "ci_lo", "ci_hi", "t_stat", "p_two_sided"):
            err = abs(st[k] - float(ref[k]))
            if err > max_c_err:
                max_c_err = err
                max_c_where = f"{name}.{k}"
        assert st["wins"] == int(ref["wins"]), f"{name}: wins {st['wins']} != {ref['wins']}"
        vstr = ""
        if has_v:
            v = _verdict_t64(st)
            assert v == ref["verdict"], f"{name}: verdict {v} != {ref['verdict']}"
            vstr = f" verdict={v}"
            if name.endswith("_ema_t1000"):
                v_ema[name[:2]] = v
            elif name.endswith("_best_ema_nc"):
                v_best[name[:2]] = v
        L.log(
            f"  T64 {name}: ratio={st['ratio']:.6f} [{st['ci_lo']:.6f}, {st['ci_hi']:.6f}] "
            f"wins={st['wins']}/8 p={st['p_two_sided']:.4e}{vstr}"
        )

    L.check(max_c_err <= 1e-6, "T64 contrast stats parity vs th64-summary.json (<=1e-6; raw CSV %.10e rounding)", f"max_err={max_c_err:.3e} at {max_c_where}")
    r_ema = _map_t64_r1_r6(v_ema["C1"], v_ema["C2"], v_ema["C3"])
    r_best = _map_t64_r1_r6(v_best["C1"], v_best["C2"], v_best["C3"])
    L.check(
        r_ema == summary_ref["combined_outcome_ema_t1000"]["row"] == "R2",
        "T64 ema_t1000 combined outcome",
        f"triple={(v_ema['C1'], v_ema['C2'], v_ema['C3'])} -> {r_ema}",
    )
    L.check(
        r_best == summary_ref["combined_outcome_best_ema_nc"]["row"] == "R6",
        "T64 best_ema_nc combined outcome",
        f"triple={(v_best['C1'], v_best['C2'], v_best['C3'])} -> {r_best}",
    )

    # Arithmetic sensitivity parity (per-game arithmetic mean over R=2 seeds)
    arith_specs = [
        ("C1_ema_t1000", arr(ema_t1000_ar, "batch_4x"), arr(ema_t1000_ar, "thin_256")),
        ("C2_ema_t1000", arr(ema_t1000_ar, "half_lr"), arr(ema_t1000_ar, "thin_256")),
        ("C3_ema_t1000", arr(ema_t1000_ar, "strong_pull"), arr(ema_t1000_ar, "thin_256")),
        ("C1_best_ema_nc", arr(best_ema_nc_ar, "batch_4x"), arr(best_ema_nc_ar, "thin_256")),
        ("C2_best_ema_nc", arr(best_ema_nc_ar, "half_lr"), arr(best_ema_nc_ar, "thin_256")),
        ("C3_best_ema_nc", arr(best_ema_nc_ar, "strong_pull"), arr(best_ema_nc_ar, "thin_256")),
    ]
    max_arith_err = 0.0
    max_arith_where = ""
    for name, num, den in arith_specs:
        st = _paired_arith_stats(num, den)
        ref = summary_ref["arith_sensitivity"][name]
        for k in ("mean_num", "mean_den", "ratio_of_means", "mean_diff", "diff_ci_lo", "diff_ci_hi", "t_stat", "p_two_sided"):
            err = abs(st[k] - float(ref[k]))
            if err > max_arith_err:
                max_arith_err = err
                max_arith_where = f"{name}.{k}"
        assert st["wins"] == int(ref["wins"]), f"{name}: wins {st['wins']} != {ref['wins']}"
    L.check(max_arith_err <= 1e-6, "T64 arithmetic sensitivity parity vs th64-summary.json", f"max_err={max_arith_err:.3e} at {max_arith_where}")


def audit_t65(L: Ledger) -> None:
    L.log("\n=== 3. T65 INDEPENDENT RECOUNT (RAW FILES -> SUMMARY) ===")
    # Partition 8/8 disjointness
    p_counts: dict[str, int] = {}
    for d_h, l_h, r_h in itertools.product((False, True), repeat=3):
        p = _map_t65_r1_r5(d_h, l_h, r_h)
        p_counts[p] = p_counts.get(p, 0) + 1
    L.check(sum(p_counts.values()) == 8, "T65 R1-R5 disjoint 8/8 partition", f"counts={dict(sorted(p_counts.items()))}")

    # Note on saved full-game strategy arrays
    strat_files = list((T65_HOME / "results-main").glob("*.f64")) + list((T65_HOME / "results-main").glob("*.npy"))
    if len(strat_files) == 0:
        L.note(
            "T65 raw strategy arrays",
            "0 .f64/.npy files in results-main/ (only per-game JSONs + trees/*.tree saved; "
            "tmp_test_strat.f64 in t65/ root is a single unit-test file, not the 16 main game strategies)",
        )
    else:
        L.note("T65 raw strategy arrays found", f"count={len(strat_files)}")

    sel = json.loads((T65_HOME / "selected-main.json").read_text(encoding="utf-8"))
    games_csv = list(csv.DictReader((RESULTS_DIR / "th65-games.csv").open(encoding="utf-8")))
    summary_ref = json.loads((RESULTS_DIR / "th65-summary.json").read_text(encoding="utf-8"))

    json_paths = sorted((T65_HOME / "results-main").glob("*.json"))
    L.check(len(json_paths) == 16 and len(games_csv) == 16 and len(sel["games"]) == 16, "T65 16 main games present", f"jsons={len(json_paths)}, csv={len(games_csv)}, sel={len(sel['games'])}")

    arms = ("D", "L", "R", "L_sym", "R_drop_p", "R_star")
    rows_by_seed = {int(r["seed"]): r for r in games_csv}
    sel_ok = True
    csv_max_err = 0.0
    nc_N = []
    nc_arm: dict[str, list[float]] = {a: [] for a in arms}
    bad_arm: dict[str, int] = {a: 0 for a in arms}
    missed_arm: dict[str, int] = {a: 0 for a in arms}
    max_gap_rel_arm: dict[str, float] = {a: 0.0 for a in arms}
    first_fixed_arm: dict[str, list[float]] = {a: [] for a in arms}
    second_fixed_arm: dict[str, list[float]] = {a: [] for a in arms}

    for jp in json_paths:
        rec = json.loads(jp.read_text(encoding="utf-8"))
        seed = int(rec["seed"])
        row = rows_by_seed[seed]
        span = float(rec["span"])
        edge = float(rec["edge"])
        even_err = float(rec["even_error"])
        last1000 = float(rec["nc_last_1000"])
        nc_n = float(rec["nc_N"])
        nc_n_even = float(rec["nc_N_over_even"])
        tv_max = float(rec["stage12_tv_max"])
        nc_star = float(rec["nc_star"])

        if not (
            edge >= 0.25
            and even_err >= 0.05 * span
            and last1000 > 1e-4 * span
            and tv_max >= 0.05
            and 0.10 <= nc_n_even <= 0.40
            and nc_star <= 1e-6 * span
            and abs(nc_n / even_err - nc_n_even) <= 1e-12
        ):
            sel_ok = False

        for col in ("span", "edge", "even_error", "nc_last_1000", "nc_N", "nc_N_over_even", "nc_star", "stage12_tv_max", "min_N_action"):
            csv_max_err = max(csv_max_err, abs(float(rec[col]) - float(row[col])))

        nc_N.append(nc_n)
        for a in arms:
            ar = rec["arms"][a]
            nc_a = float(ar["nc"])
            nc_arm[a].append(nc_a)
            bc = int(nc_a > nc_n + 0.10 * even_err)
            if bc != int(ar["bad_case"]) or bc != int(row[f"{a}_bad_case"]):
                sel_ok = False
            bad_arm[a] += bc
            mg = int(ar["n_missed_gap"])
            missed_arm[a] += mg
            max_gap_rel_arm[a] = max(max_gap_rel_arm[a], float(ar["max_gap_rel"]))
            first_fixed_arm[a].append(float(ar["error_first_fixed"]))
            second_fixed_arm[a].append(float(ar["error_second_fixed"]))
            csv_max_err = max(csv_max_err, abs(nc_a - float(row[f"{a}_nc"])))
            csv_max_err = max(csv_max_err, abs(float(ar["ratio_N"]) - float(row[f"{a}_ratio_N"])))
            csv_max_err = max(csv_max_err, abs(float(ar["error_first_fixed"]) - float(row[f"{a}_error_first_fixed"])))
            csv_max_err = max(csv_max_err, abs(float(ar["error_second_fixed"]) - float(row[f"{a}_error_second_fixed"])))

    L.check(sel_ok, "T65 all 16 games satisfy selection constraints", "edge>=0.25, even>=0.05*span, last1000>1e-4*span, tv>=0.05, nc_N/even in [0.10,0.40], nc_star<=1e-6*span")
    L.check(csv_max_err <= 1e-12, "T65 raw results-main/*.json vs results/th65-games.csv", f"max_err={csv_max_err:.3e}")
    L.check(all(missed_arm[a] == 0 for a in arms), "T65 zero missed_gap across all 16 games x 6 arms", f"missed={missed_arm}")
    L.check(all(max_gap_rel_arm[a] <= 1e-6 for a in arms), "T65 max_gap_rel <= 1e-6 across all 6 arms", f"max_gap_rel={ {a: round(max_gap_rel_arm[a], 10) for a in arms} }")

    nc_N_arr = np.asarray(nc_N, dtype=np.float64)
    holds: dict[str, bool] = {}
    max_gate_err = 0.0
    for a in arms:
        ratios = np.asarray(nc_arm[a], dtype=np.float64) / nc_N_arr
        med_r = float(np.median(ratios))
        mean_r = float(np.mean(ratios))
        h = (bad_arm[a] <= 1) and (med_r < 1.0)
        holds[a] = h
        ref = summary_ref["arm_gates"][a]
        max_gate_err = max(max_gate_err, abs(med_r - float(ref["median_ratio_N"])), abs(mean_r - float(ref["mean_ratio_N"])))
        assert bad_arm[a] == int(ref["bad_cases"]) and h == bool(ref["holds"])
        L.log(
            f"  T65 arm {a:8s}: bad={bad_arm[a]}/16, med_ratio_N={med_r:.6f}, mean_ratio_N={mean_r:.6f}, "
            f"holds={h}, med_first_fix={float(np.median(first_fixed_arm[a])):.6f}, "
            f"med_second_fix={float(np.median(second_fixed_arm[a])):.6f}"
        )
    L.check(max_gate_err <= 1e-12, "T65 arm_gates parity vs th65-summary.json", f"max_err={max_gate_err:.3e}")

    triple = (holds["D"], holds["L"], holds["R"])
    part = _map_t65_r1_r5(*triple)
    L.check(
        list(triple) == summary_ref["triple_D_L_R"] and part == summary_ref["partition"] == "R2",
        "T65 (D,L,R) gate & R2 partition",
        f"triple={triple} -> {part}",
    )

    arr = lambda a: np.asarray(nc_arm[a], dtype=np.float64)
    c_specs = [
        ("O1_L_over_D", arr("L"), arr("D")),
        ("O2_R_over_L", arr("R"), arr("L")),
        ("O3_L_over_N", arr("L"), nc_N_arr),
        ("O4_R_over_N", arr("R"), nc_N_arr),
        ("S1_L_sym_over_L", arr("L_sym"), arr("L")),
        ("S2_R_drop_p_over_R", arr("R_drop_p"), arr("R")),
        ("S3_R_star_over_R", arr("R_star"), arr("R")),
    ]
    max_c_err = 0.0
    max_c_add_err = 0.0
    for name, num, den in c_specs:
        st = _paired_log_stats(num, den, floor=1e-9)
        # Additive-floor variant matching th65_run.py: log((num + floor) / (den + floor))
        lr_add = np.log((num + 1e-9) / (den + 1e-9))
        m_add = float(lr_add.mean())
        se_add = float(lr_add.std(ddof=1) / math.sqrt(len(num)))
        tc = float(stats.t.ppf(0.975, df=len(num) - 1))
        gm_add, lo_add, hi_add = math.exp(m_add), math.exp(m_add - tc * se_add), math.exp(m_add + tc * se_add)

        v = _verdict_t65(st)
        ref = summary_ref["contrasts"][name]
        max_c_err = max(max_c_err, abs(st["ratio"] - float(ref["gmean"])), abs(st["ci_lo"] - float(ref["ci_lo"])), abs(st["ci_hi"] - float(ref["ci_hi"])))
        max_c_add_err = max(max_c_add_err, abs(gm_add - float(ref["gmean"])), abs(lo_add - float(ref["ci_lo"])), abs(hi_add - float(ref["ci_hi"])))
        assert st["wins"] == int(ref["wins"]) and v == ref["verdict"]
        L.log(f"  T65 {name:20s}: gmean={gm_add:.6f} [{lo_add:.6f}, {hi_add:.6f}] wins={st['wins']}/16 verdict={v}")
    L.check(max_c_add_err <= 1e-12, "T65 contrast stats parity vs th65-summary.json (additive floor=1e-9)", f"max_err={max_c_add_err:.3e}")
    L.note("T65 floor convention diff (clamp max vs additive +)", f"max_err={max_c_err:.3e} (zero verdict/wins impact)")


def audit_l24(L: Ledger) -> None:
    L.log("\n=== 4. L24 LEAN 4 TIER 24 STATIC VERIFICATION ===")
    lean_diff = _git_diff_names(LEAN_REPO, "4d0a4ce..HEAD")
    expected_lean = {"SrLean.lean", "SrLean/OptimisticRVU.lean", "verify_axioms.lean"}
    L.check(
        set(lean_diff) == expected_lean and len(lean_diff) == 3,
        "sr-lean diff 4d0a4ce..HEAD touches ONLY 3 files",
        f"files={sorted(lean_diff)}",
    )

    opt_file = LEAN_REPO / "SrLean" / "OptimisticRVU.lean"
    opt_text = opt_file.read_text(encoding="utf-8")
    opt_thms = re.findall(r"^theorem\s+(\S+)", opt_text, flags=re.MULTILINE)
    L.check(len(opt_thms) == 22, "SrLean/OptimisticRVU.lean ^theorem count == 22", f"count={len(opt_thms)}")

    lean_files = sorted((LEAN_REPO / "SrLean").glob("*.lean"))
    total_thms = 0
    bad_sorry, bad_axiom, bad_setopt = [], [], []
    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        total_thms += len(re.findall(r"^theorem\s+", txt, flags=re.MULTILINE))
        for lineno, line in enumerate(txt.splitlines(), 1):
            # Ignore single-line doc/line comments starting with -- or inside /- -/ markers
            stripped = line.lstrip()
            if stripped.startswith("--"):
                continue
            code_part = line.split("--", 1)[0]
            if re.search(r"\bsorry\b", code_part):
                bad_sorry.append(f"{lf.name}:{lineno}")
            if re.match(r"^\s*axiom\s+", code_part):
                bad_axiom.append(f"{lf.name}:{lineno}")
            if re.match(r"^\s*set_option\s+", code_part):
                bad_setopt.append(f"{lf.name}:{lineno}")

    L.check(total_thms == 592, "All SrLean/*.lean ^theorem strict count == 592", f"files={len(lean_files)}, count={total_thms}")
    L.check(len(bad_sorry) == 0, "0 sorry across all SrLean/*.lean", f"hits={bad_sorry}")
    L.check(len(bad_axiom) == 0, "0 axiom declarations across all SrLean/*.lean", f"hits={bad_axiom}")
    L.check(len(bad_setopt) == 0, "0 set_option across all SrLean/*.lean", f"hits={bad_setopt}")

    # Count verified theorems in verify_axioms.lean (all_axioms_check + tier24_axioms_check)
    va_text = (LEAN_REPO / "verify_axioms.lean").read_text(encoding="utf-8")
    m_doc = re.search(r"all_axioms_check.*?(\d+)\s+total", va_text, flags=re.DOTALL)
    # Count #print axioms lines for Tier 24 individual theorems + checks
    pa_lines = re.findall(r"^#print axioms\s+(\S+)", va_text, flags=re.MULTILINE)
    # Count theorem references inside tier*_axioms_check proof terms
    tier_checks = re.findall(r"theorem\s+(tier\S+_axioms_check)\b", va_text)
    verified_total = 0
    for tc in tier_checks:
        m_blk = re.search(rf"theorem\s+{re.escape(tc)}\b.*?:=(.*?)(?:\n\n|\Z)", va_text, flags=re.DOTALL)
        if m_blk:
            body = m_blk.group(1)
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", body)
            verified_total += len(toks)
    L.check(
        verified_total == 602,
        "verify_axioms.lean bundled theorem count == 602",
        f"computed={verified_total}, doc_match={m_doc.group(1) if m_doc else None}, print_axioms_count={len(pa_lines)}",
    )


def audit_runs_csv(L: Ledger) -> None:
    L.log("\n=== 5. COMPUTE AUDIT (F:/claude-hdd-scratch/theory/runs.csv) ===")
    caps = {"T64": 1.15, "T65": 0.45, "L24": 0.15, "RT26": 0.05}
    rows = list(csv.DictReader(RUNS_CSV.open(encoding="utf-8")))
    by_who: dict[str, dict] = {k: {"n": 0, "wall_s": 0.0, "core_s": 0.0, "exits": {}} for k in caps}
    for row in rows:
        who = row["who"].strip()
        if who in by_who:
            by_who[who]["n"] += 1
            by_who[who]["wall_s"] += float(row["wall_s"])
            by_who[who]["core_s"] += float(row["core_s"])
            ex = row["exit"].strip()
            by_who[who]["exits"][ex] = by_who[who]["exits"].get(ex, 0) + 1

    total_wall = 0.0
    total_core = 0.0
    for who in ("T64", "T65", "L24", "RT26"):
        d = by_who[who]
        ch = d["core_s"] / 3600.0
        total_wall += d["wall_s"]
        total_core += d["core_s"]
        L.check(
            ch <= caps[who],
            f"runs.csv {who} within cap ({ch:.4f} <= {caps[who]:.2f} core-hr)",
            f"runs={d['n']}, wall_s={d['wall_s']:.1f}, core_s={d['core_s']:.1f}, core_hr={ch:.4f}, exits={d['exits']}",
        )
    tot_ch = total_core / 3600.0
    L.check(
        tot_ch <= 1.80,
        f"runs.csv TB26 total within cap ({tot_ch:.4f} <= 1.80 core-hr)",
        f"wall_s={total_wall:.1f}, core_s={total_core:.1f}, core_hr={tot_ch:.4f}",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None, help="Optional path to save full raw ledger")
    args = ap.parse_args()

    L = Ledger()
    L.log("RT26 — THEORY BATCH 26 INDEPENDENT RECOUNT")
    L.log("==========================================")

    audit_hygiene(L)
    audit_t64(L)
    audit_t65(L)
    audit_l24(L)
    audit_runs_csv(L)

    L.log(f"\nSUMMARY: PASS={L.n_pass} FAIL={L.n_fail} NOTE={L.n_note}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(L.text(), encoding="utf-8")
    return 0 if L.n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
