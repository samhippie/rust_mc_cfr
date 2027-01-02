"""Standalone Independent Recount for Theory Batch 27 (T66, T67, L25).

Hard rule: Does NOT import th66_run.py, th67_run.py, th66_tests.py, or th67_tests.py.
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
from collections import defaultdict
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
T66_HOME = Path("F:/claude-hdd-scratch/theory/t66")
T67_HOME = Path("F:/claude-hdd-scratch/theory/t67")
RUNS_CSV = Path("F:/claude-hdd-scratch/theory/runs.csv")
FROZEN_VIEWS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")

EXPECTED_LAB_FILES = {
    "experiments/th66_run.py",
    "experiments/th66_tests.py",
    "experiments/th67_run.py",
    "experiments/th67_tests.py",
    "results/th66-games.csv",
    "results/th66-summary.csv",
    "results/th66-summary.json",
    "results/th67-games.csv",
    "results/th67-summary.csv",
    "results/th67-summary.json",
}
EXPECTED_LEAN_FILES = {
    "SrLean.lean",
    "SrLean/AlternatingRVU.lean",
    "verify_axioms.lean",
}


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
    mean_log = float(np.mean(d))
    sd_log = float(np.std(d, ddof=1))
    se_log = sd_log / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    if se_log == 0.0:
        t_stat = 0.0 if mean_log == 0.0 else math.copysign(math.inf, mean_log)
        p_val = 1.0 if mean_log == 0.0 else 0.0
    else:
        t_stat = mean_log / se_log
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    ci_lo = math.exp(mean_log - t_crit * se_log)
    ci_hi = math.exp(mean_log + t_crit * se_log)
    wins = int(np.sum(num < den))
    ratio = math.exp(mean_log)
    arith_mean_ratio = float(np.mean(num / np.maximum(den, floor)))
    return dict(
        n=n,
        df=df,
        t_crit=t_crit,
        t_stat=t_stat,
        log_mean=mean_log,
        log_sd=sd_log,
        log_se=se_log,
        ratio=ratio,
        arith_mean_ratio=arith_mean_ratio,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        wins=wins,
        p_two_sided=p_val,
    )


def _verdict_n8(st: dict) -> str:
    if st["ci_hi"] < 0.85 and st["wins"] >= 6:
        return "HELPS"
    if st["ci_lo"] > 1.15 and st["wins"] <= 2:
        return "HURTS"
    return "UNDECIDED"


def _map_t66_r1_r6(p1: str, p2: str) -> str:
    if p1 == "HELPS" and p2 == "HURTS":
        return "R1"
    if p1 == "HELPS" and p2 != "HURTS":
        return "R2"
    if p1 == "UNDECIDED" and p2 == "HURTS":
        return "R3"
    if p1 == "UNDECIDED" and p2 == "HELPS":
        return "R4"
    if p1 == "HURTS":
        return "R5"
    if p1 == "UNDECIDED" and p2 == "UNDECIDED":
        return "R6"
    raise AssertionError(f"Unmapped T66 pair: {(p1, p2)}")


def _map_t67_r1_r6(b1: str, b2: str, b3: str) -> str:
    if b1 == "HELPS" and b2 == "HELPS" and b3 == "HELPS":
        return "R1"
    if b1 == "HELPS" and b3 == "HELPS" and b2 != "HELPS":
        return "R2"
    if b1 != "HELPS" and (b2 == "HELPS" or b3 == "HELPS") and b2 != "HURTS" and b3 != "HURTS":
        return "R3"
    if b1 == "HELPS" and b3 != "HELPS":
        return "R4"
    if b1 == "HURTS" or b2 == "HURTS" or b3 == "HURTS":
        return "R5"
    if b1 == "UNDECIDED" and b2 == "UNDECIDED" and b3 == "UNDECIDED":
        return "R6"
    raise AssertionError(f"Unmapped T67 triple: {(b1, b2, b3)}")


def _load_efg(json_path: Path) -> dict:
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
    )


def _efg_plan(gd: dict, policy: np.ndarray) -> np.ndarray:
    NI, A = gd["NI"], gd["A"]
    x = np.zeros(NI * A + 1, dtype=np.float64)
    x[-1] = 1.0
    ar = np.arange(A, dtype=np.int64)
    for level in gd["levels"]:
        idx = level[:, None] * A + ar[None, :]
        x[idx] = x[gd["before"][level]][:, None] * policy[level]
    return x


def _efg_pol_from_plan(gd: dict, plan: np.ndarray) -> np.ndarray:
    NI, A = gd["NI"], gd["A"]
    x = plan[:-1].reshape(NI, A)
    tot = x.sum(axis=1, keepdims=True)
    unif = gd["legal"].astype(np.float64) / gd["legal_counts"][:, None]
    return np.where(tot > 0.0, x / np.maximum(tot, 1e-300), unif)


def _efg_nash_conv(gd: dict, policy: np.ndarray) -> float:
    NI, A = gd["NI"], gd["A"]
    plan = _efg_plan(gd, policy)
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


def _signal_nuts_idx(gd: dict) -> np.ndarray:
    own = gd["raw"]["own"]
    A, NI = gd["A"], gd["NI"]
    inputs = gd["inputs"]
    legal = gd["legal"]
    player = gd["player"]
    value = gd["value"]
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
    return np.asarray(nuts_idx, dtype=np.int64)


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
    lab_diff = _git_diff_names(LAB_REPO, "621487f..HEAD")
    forbidden_prefixes = (
        "experiments/t29_learn.py",
        "experiments/t94_trainer.py",
        "t71/bin/",
    )
    bad_edits = [f for f in lab_diff if f.startswith(forbidden_prefixes)]
    L.check(
        len(bad_edits) == 0,
        "Lab repo zero edits to t29_learn.py, t94_trainer.py, t71/bin/*",
        f"bad={bad_edits}",
    )
    diff_set = set(lab_diff)
    L.check(
        diff_set == EXPECTED_LAB_FILES,
        "Lab repo diff 621487f..HEAD matches exact 10 TB27 files",
        f"count={len(lab_diff)}, extra={sorted(diff_set - EXPECTED_LAB_FILES)}, missing={sorted(EXPECTED_LAB_FILES - diff_set)}",
    )

    # Seed ranges & disjointness
    t66_manifest = list(csv.DictReader((T66_HOME / "main" / "main_manifest.csv").open(encoding="utf-8")))
    t67_manifest = list(csv.DictReader((T67_HOME / "main" / "main_manifest.csv").open(encoding="utf-8")))
    t66_base = [int(r["base_seed"]) for r in t66_manifest]
    t67_base = [int(r["seed"]) for r in t67_manifest]
    t66_sample_run = json.loads(
        (T66_HOME / "main" / "runs" / f"{t66_manifest[0]['game_name']}__table_every100.json").read_text(encoding="utf-8")
    )
    t66_train = [int(s) for s in t66_sample_run["seeds"]]
    t67_sample_run = json.loads(
        (T67_HOME / "main" / "runs" / f"{t67_manifest[0]['game']}_policies.json").read_text(encoding="utf-8")
    )
    t67_train = [int(s) for s in t67_sample_run["seeds"]]

    t66_all = set(t66_base) | set(t66_train)
    t67_all = set(t67_base) | set(t67_train)
    L.check(
        all(1_248_000 <= s <= 1_248_999 for s in t66_all) and len(t66_base) == len(set(t66_base)) == 8,
        "T66 seeds unique and in 1,248,000-1,248,999",
        f"base={t66_base}, train={t66_train}",
    )
    L.check(
        all(1_249_000 <= s <= 1_249_999 for s in t67_all) and len(t67_base) == len(set(t67_base)) == 8,
        "T67 seeds unique and in 1,249,000-1,249,999",
        f"base={t67_base}, train={t67_train}",
    )
    L.check(
        t66_all.isdisjoint(t67_all),
        "T66 and T67 seed sets strictly disjoint",
        f"overlap={sorted(t66_all & t67_all)}",
    )


def audit_t66(L: Ledger) -> None:
    L.log("\n=== 2. T66 INDEPENDENT RECOUNT ===")
    # Partition disjointness check (9/9 when G_learn=True)
    verdicts = ("HELPS", "UNDECIDED", "HURTS")
    counts: dict[str, int] = defaultdict(int)
    for p1, p2 in itertools.product(verdicts, repeat=2):
        counts[_map_t66_r1_r6(p1, p2)] += 1
    expected_t66 = {"R1": 1, "R2": 2, "R3": 1, "R4": 1, "R5": 3, "R6": 1}
    L.check(
        dict(counts) == expected_t66 and sum(counts.values()) == 9,
        "T66 R1-R6 exact disjoint 9/9 partition",
        f"counts={dict(sorted(counts.items()))}",
    )

    manifest = list(csv.DictReader((T66_HOME / "main" / "main_manifest.csv").open(encoding="utf-8")))
    summary_ref = json.loads((RESULTS_DIR / "th66-summary.json").read_text(encoding="utf-8"))
    games_csv = list(csv.DictReader((RESULTS_DIR / "th66-games.csv").open(encoding="utf-8")))

    L.check(
        len(manifest) == 8 and len(games_csv) == 64,
        "T66 manifest (8 games) & th66-games.csv (64 rows = 8x4x2)",
        f"manifest={len(manifest)}, games_csv={len(games_csv)}",
    )

    # Verify every raw game JSON
    shape_ok = True
    z_max_err = 0.0
    reach_max_err = 0.0
    range_max_err = 0.0
    nc_unif_max_err = 0.0
    min_nc_unif = math.inf
    min_nc_const = math.inf
    games: dict[str, dict] = {}
    nc_unif_by_game: dict[str, float] = {}
    nc_const_by_game: dict[str, float] = {}

    for mr in manifest:
        gname = mr["game_name"]
        gd = _load_efg(Path(mr["json_path"]))
        games[gname] = gd
        C = int(gd["raw"]["c_contexts"])
        D = gd["inputs"].shape[1]
        uniq_in = len({tuple(row.tolist()) for row in gd["inputs"]})
        if not (C == 2048 and gd["NI"] == 4096 and gd["A"] == 3 and gd["L"] == 18432 and D == 9 and uniq_in == 4096):
            shape_ok = False
        z = gd["inputs"][:, 1:]
        z_norm = np.linalg.norm(z, axis=1)
        z_max_err = max(z_max_err, float(np.max(np.abs(z_norm - 1.0))))
        unif = np.full((gd["NI"], gd["A"]), 1.0 / 3.0, dtype=np.float64)
        plan_u = _efg_plan(gd, unif)
        reach_u_sum = float(np.sum(gd["chance"] * plan_u[gd["last"][0]] * plan_u[gd["last"][1]]))
        reach_max_err = max(reach_max_err, abs(reach_u_sum - 1.0))
        vrange = float(gd["value"].max() - gd["value"].min())
        range_max_err = max(range_max_err, abs(vrange - 2.0))
        nc_u = _efg_nash_conv(gd, unif)
        nc_u_m = float(mr["nc_uniform"])
        nc_c_m = float(mr["nc_const_best"])
        nc_unif_max_err = max(nc_unif_max_err, abs(nc_u - nc_u_m))
        min_nc_unif = min(min_nc_unif, nc_u)
        min_nc_const = min(min_nc_const, nc_c_m)
        nc_unif_by_game[gname] = nc_u
        nc_const_by_game[gname] = nc_c_m

    L.check(shape_ok, "T66 8/8 game JSONs C=2048, NI=4096, A=3, L=18432, D=9, 4096 unique inputs")
    L.check(
        z_max_err < 1e-12 and reach_max_err < 1e-12 and range_max_err < 1e-12 and nc_unif_max_err < 1e-10,
        "T66 unit-sphere z(c), reach(unif).sum()==1, range==2.0, nc_uniform parity",
        f"z_err={z_max_err:.2e}, reach_err={reach_max_err:.2e}, range_err={range_max_err:.2e}, nc_u_err={nc_unif_max_err:.2e}",
    )
    L.check(
        min_nc_unif >= 0.08 and min_nc_const >= 0.08,
        "T66 selection nc_uniform>=0.08 & nc_const_best>=0.08",
        f"min_nc_unif={min_nc_unif:.6f}, min_nc_const={min_nc_const:.6f}",
    )

    # Read raw run JSONs and recompute all metrics
    arms = ("table_every100", "net_every100_s05", "net_ema99_s05", "net_ema99_s01")
    mix_ckpts = ("300", "400", "500", "600")
    max_raw600_err = 0.0
    max_games_csv_err = 0.0
    gcsv_idx = {(r["game_name"], r["arm"], r["train_seed"]): r for r in games_csv}

    ema600_gm: dict[str, list[float]] = {a: [] for a in arms}
    ema600_ar: dict[str, list[float]] = {a: [] for a in arms}
    best_gm: dict[str, list[float]] = {a: [] for a in arms}
    best_ar: dict[str, list[float]] = {a: [] for a in arms}
    raw600_gm: dict[str, list[float]] = {a: [] for a in arms}
    mix_avg_gm: dict[str, list[float]] = {a: [] for a in arms}
    mix_last_gm: dict[str, list[float]] = {a: [] for a in arms}
    argmin_list: dict[str, list[float]] = {a: [] for a in arms}

    def _gm(vals: list[float]) -> float:
        return math.exp(float(np.mean(np.log(np.maximum(np.asarray(vals, dtype=np.float64), 1e-9)))))

    for mr in manifest:
        gname = mr["game_name"]
        gd = games[gname]
        for arm in arms:
            rjson = json.loads((T66_HOME / "main" / "runs" / f"{gname}__{arm}.json").read_text(encoding="utf-8"))
            seeds = [str(s) for s in rjson["seeds"]]
            assert len(seeds) == 2
            s_ema600, s_best, s_raw600, s_mix_a, s_mix_l, s_argt = [], [], [], [], [], []
            for s_idx, seed in enumerate(seeds):
                curve = rjson["curve_by_seed"][seed]
                pt600 = [pt for pt in curve if int(pt["t"]) == 600][0]
                ema600 = float(pt600["ema_nc"])
                raw600_curve = float(pt600["raw_nc"])
                pol600 = np.asarray(rjson["policies_last"]["600"][s_idx], dtype=np.float64)
                raw600_recomp = _efg_nash_conv(gd, pol600)
                max_raw600_err = max(max_raw600_err, abs(raw600_recomp - raw600_curve))

                # 4-ckpt mix
                p_avg_mix = sum(np.asarray(rjson["policies_avg"][c][s_idx], dtype=np.float64) for c in mix_ckpts) * 0.25
                p_last_mix = sum(np.asarray(rjson["policies_last"][c][s_idx], dtype=np.float64) for c in mix_ckpts) * 0.25
                mix_a = _efg_nash_conv(gd, p_avg_mix)
                mix_l = _efg_nash_conv(gd, p_last_mix)

                ema_pts = [(int(pt["t"]), float(pt["ema_nc"])) for pt in curve if int(pt["t"]) >= 200 and pt["ema_nc"] is not None]
                best_t, best_v = min(ema_pts, key=lambda kv: (kv[1], kv[0]))

                # Cross-check vs th66-games.csv
                gr = gcsv_idx[(gname, arm, seed)]
                for col, val in (
                    ("ema_t600", ema600),
                    ("best_ema_nc", best_v),
                    ("raw_t600", raw600_recomp),
                    ("mix_avg_4ckpt", mix_a),
                    ("mix_last_4ckpt", mix_l),
                ):
                    max_games_csv_err = max(max_games_csv_err, abs(val - float(gr[col])))
                assert best_t == int(gr["argmin_t"]), f"T66 argmin_t mismatch {gname} {arm} {seed}"

                s_ema600.append(ema600)
                s_best.append(best_v)
                s_raw600.append(raw600_recomp)
                s_mix_a.append(mix_a)
                s_mix_l.append(mix_l)
                s_argt.append(float(best_t))

            ema600_gm[arm].append(_gm(s_ema600))
            ema600_ar[arm].append(0.5 * sum(s_ema600))
            best_gm[arm].append(_gm(s_best))
            best_ar[arm].append(0.5 * sum(s_best))
            raw600_gm[arm].append(_gm(s_raw600))
            mix_avg_gm[arm].append(_gm(s_mix_a))
            mix_last_gm[arm].append(_gm(s_mix_l))
            argmin_list[arm].append(0.5 * sum(s_argt))

    L.check(max_raw600_err < 1e-12, "T66 independent float64 nc vs raw curve t=600", f"max_err={max_raw600_err:.3e}")
    L.check(max_games_csv_err < 1e-10, "T66 raw runs vs results/th66-games.csv parity", f"max_err={max_games_csv_err:.3e}")

    # Arm summaries vs th66-summary.json
    max_arm_err = 0.0
    for arm in arms:
        ref = summary_ref["arm_summary"][arm]
        got = {
            "ema_t600_gm": _gm(ema600_gm[arm]),
            "best_ema_nc_gm": _gm(best_gm[arm]),
            "raw_t600_gm": _gm(raw600_gm[arm]),
            "mix_avg_4ckpt_gm": _gm(mix_avg_gm[arm]),
            "mix_last_4ckpt_gm": _gm(mix_last_gm[arm]),
            "argmin_t_mean": float(np.mean(argmin_list[arm])),
        }
        for k, v in got.items():
            max_arm_err = max(max_arm_err, abs(v - float(ref[k])))
        L.log(
            f"  T66 arm {arm:17s}: ema_t600={got['ema_t600_gm']:.6f}, best_ema={got['best_ema_nc_gm']:.6f} "
            f"(t={got['argmin_t_mean']:.1f}), mix_avg4={got['mix_avg_4ckpt_gm']:.6f}"
        )
    L.check(max_arm_err < 1e-10, "T66 arm_summary parity vs th66-summary.json", f"max_err={max_arm_err:.3e}")

    # Endpoints & G_learn
    max_ep_err = 0.0
    gnames = [mr["game_name"] for mr in manifest]
    thresh = np.asarray([0.50 * min(nc_unif_by_game[g], nc_const_by_game[g]) for g in gnames], dtype=np.float64)

    for ep_name, d_gm, d_ar in (("ema_t600", ema600_gm, ema600_ar), ("best_ema_nc", best_gm, best_ar)):
        ep_ref = summary_ref["endpoints"][ep_name]
        ne = np.asarray(d_gm["net_every100_s05"], dtype=np.float64)
        cond1_hits = int(np.sum(ne <= thresh))
        cond1_pass = cond1_hits >= 7
        pairs = {
            "P0": ("net_every100_s05", "table_every100"),
            "P1": ("net_ema99_s05", "net_every100_s05"),
            "P2": ("net_ema99_s01", "net_ema99_s05"),
        }
        verdicts_ep = {}
        for pname, (num_a, den_a) in pairs.items():
            num_arr = np.asarray(d_gm[num_a], dtype=np.float64)
            den_arr = np.asarray(d_gm[den_a], dtype=np.float64)
            st = _paired_log_stats(num_arr, den_arr, floor=1e-9)
            st12 = _paired_log_stats(num_arr, den_arr, floor=1e-12)
            st_ar = _paired_log_stats(np.asarray(d_ar[num_a]), np.asarray(d_ar[den_a]), floor=1e-9)
            v = _verdict_n8(st)
            verdicts_ep[pname] = v
            pref = ep_ref[pname]
            for s_key, s_got in (("primary", st), ("sens_floor_1e12", st12), ("sens_arith_mean", st_ar)):
                s_ref = pref[s_key]
                max_ep_err = max(
                    max_ep_err,
                    abs(s_got["ratio"] - float(s_ref["geo_mean_ratio"])),
                    abs(s_got["ci_lo"] - float(s_ref["ci_lo"])),
                    abs(s_got["ci_hi"] - float(s_ref["ci_hi"])),
                    abs(s_got["p_two_sided"] - float(s_ref["p_two_sided"])),
                )
                assert s_got["wins"] == int(s_ref["wins"])
                assert _verdict_n8(s_got) == s_ref["verdict"]
            L.log(
                f"  T66 {ep_name:11s} {pname}: ratio={st['ratio']:.6f} [{st['ci_lo']:.6f}, {st['ci_hi']:.6f}] "
                f"wins={st['wins']}/8 p={st['p_two_sided']:.3e} verdict={v} | f12={st12['ratio']:.6f} arith={st_ar['ratio']:.6f}"
            )
        g_learn = cond1_pass and (verdicts_ep["P0"] == "HELPS")
        row = "R0" if not g_learn else _map_t66_r1_r6(verdicts_ep["P1"], verdicts_ep["P2"])
        L.check(
            cond1_hits == int(ep_ref["g_learn_cond1_hits"])
            and g_learn == bool(ep_ref["g_learn"])
            and row == ep_ref["outcome"]["row"] == "R0",
            f"T66 {ep_name} G_learn & outcome",
            f"cond1={cond1_hits}/8, P0={verdicts_ep['P0']}, g_learn={g_learn}, row={row}",
        )
    L.check(max_ep_err < 1e-10, "T66 all contrast/sensitivity stats parity vs th66-summary.json", f"max_err={max_ep_err:.3e}")


def audit_t67(L: Ledger) -> None:
    L.log("\n=== 3. T67 INDEPENDENT RECOUNT ===")
    # Partition disjointness check (27/27)
    verdicts = ("HELPS", "UNDECIDED", "HURTS")
    counts: dict[str, int] = defaultdict(int)
    for b1, b2, b3 in itertools.product(verdicts, repeat=3):
        counts[_map_t67_r1_r6(b1, b2, b3)] += 1
    expected_t67 = {"R1": 1, "R2": 2, "R3": 6, "R4": 6, "R5": 11, "R6": 1}
    L.check(
        dict(counts) == expected_t67 and sum(counts.values()) == 27,
        "T67 R1-R6 exact disjoint 27/27 partition",
        f"counts={dict(sorted(counts.items()))}",
    )

    manifest = list(csv.DictReader((T67_HOME / "main" / "main_manifest.csv").open(encoding="utf-8")))
    summary_ref = json.loads((RESULTS_DIR / "th67-summary.json").read_text(encoding="utf-8"))
    L.check(len(manifest) == 8, "T67 manifest row count (8 main)", f"rows={len(manifest)}")

    shas: set[str] = set()
    shape_ok = True
    table_ok = True
    table_detail: list[str] = []
    game_data: dict[str, dict] = {}
    nuts_by_game: dict[str, np.ndarray] = {}

    for mr in manifest:
        gpath = Path(mr["json_path"])
        sha = hashlib.sha256(gpath.read_bytes()).hexdigest()
        shas.add(sha)
        if sha != mr["sha256"]:
            shape_ok = False
        gd = _load_efg(gpath)
        nidx = _signal_nuts_idx(gd)
        game_data[mr["game"]] = gd
        nuts_by_game[mr["game"]] = nidx
        vrange = float(gd["value"].max() - gd["value"].min())
        if not (
            gd["NI"] == 1160
            and int(gd["choice_mask"].sum()) == 1160
            and gd["A"] == 3
            and gd["L"] == 5580
            and abs(vrange - 2.0) < 1e-12
            and len(nidx) == 210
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

    L.check(len(shas) == 8, "T67 8/8 unique SHA-256 from raw game JSON bytes", f"unique={len(shas)}")
    L.check(shape_ok, "T67 shape/range/nuts/SHA match", "NI=1160, A=3, L=5580, range=2.0, nuts=210")
    L.check(table_ok, "T67 8/8 table: Some(...) & table_seed verified via frozen t29_views", f"issues={table_detail}")

    arms = ("thin_256", "batch_16x", "strong_batch4x", "strong_batch16x")
    mix_ckpts = ("700", "800", "900", "1000")
    max_nc_err = 0.0
    max_mix_err = 0.0
    max_csv_t1000_err = 0.0

    def _gm2(vals: list[float]) -> float:
        return math.exp(0.5 * (math.log(max(vals[0], 1e-9)) + math.log(max(vals[1], 1e-9))))

    def _gm8(vals: list[float]) -> float:
        return math.exp(float(np.mean(np.log(np.maximum(np.asarray(vals, dtype=np.float64), 1e-9)))))

    ema_t1000: dict[str, list[float]] = {a: [] for a in arms}
    ema_t1000_ar: dict[str, list[float]] = {a: [] for a in arms}
    raw_t1000: dict[str, list[float]] = {a: [] for a in arms}
    best_ema_nc: dict[str, list[float]] = {a: [] for a in arms}
    best_ema_nc_ar: dict[str, list[float]] = {a: [] for a in arms}
    argmin_t_ema: dict[str, list[float]] = {a: [] for a in arms}
    ema_mix: dict[str, list[float]] = {a: [] for a in arms}
    raw_mix: dict[str, list[float]] = {a: [] for a in arms}
    nuts_mean_ema: dict[str, list[float]] = {a: [] for a in arms}
    nuts_gt05_ema: dict[str, list[float]] = {a: [] for a in arms}
    nuts_mean_raw: dict[str, list[float]] = {a: [] for a in arms}
    nuts_gt05_raw: dict[str, list[float]] = {a: [] for a in arms}

    for mr in manifest:
        gname = mr["game"]
        gd = game_data[gname]
        nidx = nuts_by_game[gname]
        pjson = json.loads((T67_HOME / "main" / "runs" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        rcsv_rows = list(csv.DictReader((T67_HOME / "main" / "runs" / f"{gname}.csv").open(encoding="utf-8")))
        seeds = [str(s) for s in pjson["seeds"]]
        assert len(seeds) == 2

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
            a_e1000, a_r1000, a_best, a_argt, a_emix, a_rmix = [], [], [], [], [], []
            a_nm_e, a_ng_e, a_nm_r, a_ng_r = [], [], [], []
            for seed in seeds:
                srec = pjson["arms"][arm]["seeds"][seed]
                for ck in srec["ckpts"]:
                    pol = np.asarray(srec["ckpts"][ck], dtype=np.float64)
                    nc = _efg_nash_conv(gd, pol)
                    max_nc_err = max(max_nc_err, abs(nc - float(srec["t29_ckpt_nc"][ck])))
                for ck in srec["ema_ckpts"]:
                    epol = np.asarray(srec["ema_ckpts"][ck], dtype=np.float64)
                    enc = _efg_nash_conv(gd, epol)
                    max_nc_err = max(max_nc_err, abs(enc - float(srec["t29_ema_ckpt_nc"][ck])))

                # 4-ckpt sequence-form mix
                plan_raw_mix = sum(_efg_plan(gd, np.asarray(srec["ckpts"][ck], dtype=np.float64)) for ck in mix_ckpts) * 0.25
                plan_ema_mix = sum(_efg_plan(gd, np.asarray(srec["ema_ckpts"][ck], dtype=np.float64)) for ck in mix_ckpts) * 0.25
                r_mix = _efg_nash_conv(gd, _efg_pol_from_plan(gd, plan_raw_mix))
                e_mix = _efg_nash_conv(gd, _efg_pol_from_plan(gd, plan_ema_mix))
                max_mix_err = max(max_mix_err, abs(r_mix - float(srec["t29_mix_nc"])), abs(e_mix - float(srec["t29_ema_mix_nc"])))

                e1000 = _efg_nash_conv(gd, np.asarray(srec["ema_ckpts"]["1000"], dtype=np.float64))
                r1000 = _efg_nash_conv(gd, np.asarray(srec["ckpts"]["1000"], dtype=np.float64))
                max_csv_t1000_err = max(
                    max_csv_t1000_err,
                    abs(e1000 - traj_ema[(arm, seed)][1000]),
                    abs(r1000 - traj_raw[(arm, seed)][1000]),
                )

                grid = [(t, v) for t, v in traj_ema[(arm, seed)].items() if t >= 200]
                best_t, best_v = min(grid, key=lambda kv: (kv[1], kv[0]))

                epol_1000 = np.asarray(srec["ema_ckpts"]["1000"], dtype=np.float64)
                rpol_1000 = np.asarray(srec["ckpts"]["1000"], dtype=np.float64)
                a_nm_e.append(float(np.mean(epol_1000[nidx, 0])))
                a_ng_e.append(float(np.mean(epol_1000[nidx, 0] > 0.05)))
                a_nm_r.append(float(np.mean(rpol_1000[nidx, 0])))
                a_ng_r.append(float(np.mean(rpol_1000[nidx, 0] > 0.05)))

                a_e1000.append(e1000)
                a_r1000.append(r1000)
                a_best.append(best_v)
                a_argt.append(float(best_t))
                a_emix.append(e_mix)
                a_rmix.append(r_mix)

            ema_t1000[arm].append(_gm2(a_e1000))
            ema_t1000_ar[arm].append(0.5 * sum(a_e1000))
            raw_t1000[arm].append(_gm2(a_r1000))
            best_ema_nc[arm].append(_gm2(a_best))
            best_ema_nc_ar[arm].append(0.5 * sum(a_best))
            argmin_t_ema[arm].append(0.5 * sum(a_argt))
            ema_mix[arm].append(_gm2(a_emix))
            raw_mix[arm].append(_gm2(a_rmix))
            nuts_mean_ema[arm].append(0.5 * sum(a_nm_e))
            nuts_gt05_ema[arm].append(0.5 * sum(a_ng_e))
            nuts_mean_raw[arm].append(0.5 * sum(a_nm_r))
            nuts_gt05_raw[arm].append(0.5 * sum(a_ng_r))

    L.check(max_nc_err <= 1e-12, "T67 independent float64 nc vs t29_ckpt_nc/ema_ckpt_nc", f"max_err={max_nc_err:.3e}")
    L.check(max_mix_err <= 1e-12, "T67 independent 4-ckpt seq-form mix vs t29_mix_nc/ema_mix_nc", f"max_err={max_mix_err:.3e}")
    L.check(max_csv_t1000_err <= 1e-8, "T67 raw CSV t=1000 vs recomputed policies JSON", f"max_err={max_csv_t1000_err:.3e}")

    max_arm_err = 0.0
    for arm in arms:
        ref = summary_ref["arm_summary"][arm]
        got = {
            "gm_ema_t1000": _gm8(ema_t1000[arm]),
            "gm_raw_t1000": _gm8(raw_t1000[arm]),
            "gm_best_ema_nc": _gm8(best_ema_nc[arm]),
            "mean_argmin_t_ema": float(np.mean(argmin_t_ema[arm])),
            "gm_ema_mix": _gm8(ema_mix[arm]),
            "gm_raw_mix": _gm8(raw_mix[arm]),
            "mean_nuts_fold_mean_ema_t1000": float(np.mean(nuts_mean_ema[arm])),
            "mean_nuts_fold_gt05_ema_t1000": float(np.mean(nuts_gt05_ema[arm])),
            "mean_nuts_fold_mean_raw_t1000": float(np.mean(nuts_mean_raw[arm])),
            "mean_nuts_fold_gt05_raw_t1000": float(np.mean(nuts_gt05_raw[arm])),
        }
        for k, v in got.items():
            max_arm_err = max(max_arm_err, abs(v - float(ref[k])))
        L.log(
            f"  T67 arm {arm:15s}: ema_t1000={got['gm_ema_t1000']:.6f}, best_ema={got['gm_best_ema_nc']:.6f} "
            f"(t={got['mean_argmin_t_ema']:.2f}), ema_mix={got['gm_ema_mix']:.6f}, "
            f"nuts_ema_mean={got['mean_nuts_fold_mean_ema_t1000']:.6f}, nuts_gt05={got['mean_nuts_fold_gt05_ema_t1000']:.6f}"
        )
    L.check(max_arm_err <= 1e-8, "T67 arm_summary parity vs th67-summary.json", f"max_err={max_arm_err:.3e}")

    arr = lambda d, a: np.asarray(d[a], dtype=np.float64)
    contrast_specs = [
        ("B1_batch_16x_over_thin_256_ema_t1000", arr(ema_t1000, "batch_16x"), arr(ema_t1000, "thin_256"), 1e-9, True),
        ("B2_strong_batch4x_over_thin_256_ema_t1000", arr(ema_t1000, "strong_batch4x"), arr(ema_t1000, "thin_256"), 1e-9, True),
        ("B3_strong_batch16x_over_thin_256_ema_t1000", arr(ema_t1000, "strong_batch16x"), arr(ema_t1000, "thin_256"), 1e-9, True),
        ("B4_strong_batch16x_over_batch_16x_ema_t1000", arr(ema_t1000, "strong_batch16x"), arr(ema_t1000, "batch_16x"), 1e-9, True),
        ("B1_batch_16x_over_thin_256_best_ema_nc", arr(best_ema_nc, "batch_16x"), arr(best_ema_nc, "thin_256"), 1e-9, True),
        ("B2_strong_batch4x_over_thin_256_best_ema_nc", arr(best_ema_nc, "strong_batch4x"), arr(best_ema_nc, "thin_256"), 1e-9, True),
        ("B3_strong_batch16x_over_thin_256_best_ema_nc", arr(best_ema_nc, "strong_batch16x"), arr(best_ema_nc, "thin_256"), 1e-9, True),
        ("B4_strong_batch16x_over_batch_16x_best_ema_nc", arr(best_ema_nc, "strong_batch16x"), arr(best_ema_nc, "batch_16x"), 1e-9, True),
        ("strong_batch16x_over_strong_batch4x_ema_t1000", arr(ema_t1000, "strong_batch16x"), arr(ema_t1000, "strong_batch4x"), 1e-9, False),
        ("strong_batch16x_over_strong_batch4x_best_ema_nc", arr(best_ema_nc, "strong_batch16x"), arr(best_ema_nc, "strong_batch4x"), 1e-9, False),
        ("strong_batch4x_over_batch_16x_ema_t1000", arr(ema_t1000, "strong_batch4x"), arr(ema_t1000, "batch_16x"), 1e-9, False),
        ("strong_batch4x_over_batch_16x_best_ema_nc", arr(best_ema_nc, "strong_batch4x"), arr(best_ema_nc, "batch_16x"), 1e-9, False),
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
            v = _verdict_n8(st)
            assert v == ref["verdict"], f"{name}: verdict {v} != {ref['verdict']}"
            vstr = f" verdict={v}"
            if name.endswith("_ema_t1000"):
                v_ema[name[:2]] = v
            elif name.endswith("_best_ema_nc"):
                v_best[name[:2]] = v
        L.log(
            f"  T67 {name}: ratio={st['ratio']:.6f} [{st['ci_lo']:.6f}, {st['ci_hi']:.6f}] "
            f"wins={st['wins']}/8 p={st['p_two_sided']:.4e}{vstr}"
        )

    L.check(max_c_err <= 1e-5, "T67 contrast stats parity vs th67-summary.json (<=1e-5; raw CSV %.10e rounding)", f"max_err={max_c_err:.3e} at {max_c_where}")
    r_ema = _map_t67_r1_r6(v_ema["B1"], v_ema["B2"], v_ema["B3"])
    r_best = _map_t67_r1_r6(v_best["B1"], v_best["B2"], v_best["B3"])
    L.check(
        r_ema == summary_ref["combined_outcome_ema_t1000"]["row"] == "R1",
        "T67 ema_t1000 combined outcome",
        f"triple={(v_ema['B1'], v_ema['B2'], v_ema['B3'])} -> {r_ema}",
    )
    L.check(
        r_best == summary_ref["combined_outcome_best_ema_nc"]["row"] == "R4",
        "T67 best_ema_nc combined outcome",
        f"triple={(v_best['B1'], v_best['B2'], v_best['B3'])} -> {r_best}",
    )

    # FLOOR=1e-12 & arith-mean sensitivity (verdict stability check)
    sens_ok = True
    for label, d_gm, d_ar, v_ref in (("ema_t1000", ema_t1000, ema_t1000_ar, v_ema), ("best_ema_nc", best_ema_nc, best_ema_nc_ar, v_best)):
        for bname, num_a, den_a in (
            ("B1", "batch_16x", "thin_256"),
            ("B2", "strong_batch4x", "thin_256"),
            ("B3", "strong_batch16x", "thin_256"),
            ("B4", "strong_batch16x", "batch_16x"),
        ):
            st12 = _paired_log_stats(arr(d_gm, num_a), arr(d_gm, den_a), floor=1e-12)
            star = _paired_log_stats(arr(d_ar, num_a), arr(d_ar, den_a), floor=1e-9)
            if _verdict_n8(st12) != v_ref[bname] or _verdict_n8(star) != v_ref[bname]:
                sens_ok = False
    L.check(sens_ok, "T67 FLOOR=1e-12 & arithmetic-mean sensitivity preserve all 8 primary verdicts (B1-B4 x 2)")


def audit_l25(L: Ledger) -> None:
    L.log("\n=== 4. L25 INDEPENDENT VERIFICATION (code/sr-lean @ HEAD) ===")
    lean_diff = _git_diff_names(LEAN_REPO, "c615f51..HEAD")
    diff_set = set(lean_diff)
    L.check(
        diff_set == EXPECTED_LEAN_FILES,
        "sr-lean diff c615f51..HEAD touches ONLY SrLean.lean, SrLean/AlternatingRVU.lean, verify_axioms.lean",
        f"files={sorted(diff_set)}",
    )

    sr_dir = LEAN_REPO / "SrLean"
    files = sorted(sr_dir.glob("*.lean"))
    total_thm = 0
    t25_thm = 0
    n_sorry = 0
    n_axiom = 0
    n_set_opt = 0
    for f in files:
        txt = f.read_text(encoding="utf-8")
        thms = re.findall(r"^theorem\s+(\S+)", txt, re.M)
        total_thm += len(thms)
        if f.name == "AlternatingRVU.lean":
            t25_thm = len(thms)
        n_sorry += len(re.findall(r"\bsorry\b", txt))
        n_axiom += len(re.findall(r"^axiom\s+", txt, re.M))
        n_set_opt += len(re.findall(r"^set_option\s+", txt, re.M))

    L.check(t25_thm == 22, "AlternatingRVU.lean ^theorem count == 22", f"count={t25_thm}")
    L.check(total_thm == 614, "All SrLean/*.lean strict ^theorem count == 614", f"count={total_thm}, files={len(files)}")
    L.check(
        n_sorry == 0 and n_axiom == 0 and n_set_opt == 0,
        "SrLean/*.lean hygiene (0 sorry, 0 axiom, 0 set_option)",
        f"sorry={n_sorry}, axiom={n_axiom}, set_option={n_set_opt}",
    )

    va_txt = (LEAN_REPO / "verify_axioms.lean").read_text(encoding="utf-8")
    m_all = re.search(r"theorem all_axioms_check[\s\S]*?True", va_txt)
    # Count theorem references inside verify_axioms.lean header comment / tier check
    tier_checks = re.findall(r"tier\d+(?:_to_\d+)?_axioms_check", va_txt)
    L.check(
        "tier25_axioms_check" in tier_checks and "all_axioms_check" in va_txt,
        "verify_axioms.lean includes tier25_axioms_check and all_axioms_check",
        f"found={len(set(tier_checks))} unique tier checks",
    )


def audit_runs_csv(L: Ledger) -> None:
    L.log("\n=== 5. COMPUTE AUDIT (F:/claude-hdd-scratch/theory/runs.csv) ===")
    caps = {"T66": 0.40, "T67": 1.25, "L25": 0.10, "RT27": 0.05}
    agg: dict[str, dict] = {k: {"n": 0, "wall_s": 0.0, "core_s": 0.0, "exits": set()} for k in caps}
    with RUNS_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = r["who"].strip()
            if w in agg:
                agg[w]["n"] += 1
                agg[w]["wall_s"] += float(r["wall_s"])
                agg[w]["core_s"] += float(r["core_s"])
                agg[w]["exits"].add(r["exit"].strip())

    total_core_s = 0.0
    total_wall_s = 0.0
    for who in ("T66", "T67", "L25", "RT27"):
        a = agg[who]
        core_hr = a["core_s"] / 3600.0
        total_core_s += a["core_s"]
        total_wall_s += a["wall_s"]
        cap = caps[who]
        L.check(
            core_hr <= cap,
            f"Compute cap {who} <= {cap:.2f} core-hr",
            f"n={a['n']}, wall_s={a['wall_s']:.1f}, core_s={a['core_s']:.1f}, core_hr={core_hr:.4f}, exits={sorted(a['exits'])}",
        )
    total_hr = total_core_s / 3600.0
    L.check(
        total_hr <= 1.80,
        "Compute cap TB27 TOTAL <= 1.80 core-hr",
        f"wall_s={total_wall_s:.1f}, core_s={total_core_s:.1f}, core_hr={total_hr:.4f}",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None, help="Optional path to save raw ledger")
    args = ap.parse_args()

    L = Ledger()
    L.log("TB27 INDEPENDENT RECOUNT LEDGER (RT27)")
    audit_hygiene(L)
    audit_t66(L)
    audit_t67(L)
    audit_l25(L)
    audit_runs_csv(L)

    L.log(f"\nSUMMARY: PASS={L.n_pass}, FAIL={L.n_fail}, NOTE={L.n_note}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(L.text(), encoding="utf-8")
        print(f"Saved ledger to {args.out}", flush=True)
    if L.n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
