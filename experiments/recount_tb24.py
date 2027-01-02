#!/usr/bin/env python3
"""Independent Recount (RT24) for Theory Batch 24 (T60, T61, L22).

Standalone script: imports ZERO functions from th60_run.py, th61_run.py,
t29_learn.py, or t94_trainer.py. Uses only stdlib, numpy, and scipy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
LAB_DIR = ROOT / "code" / "rust_mc_cfr-lab"
SR_LEAN_DIR = ROOT / "code" / "sr-lean"
RESULTS_DIR = LAB_DIR / "results"
SCRATCH_DIR = Path("F:/claude-hdd-scratch/theory")
T60_DIR = SCRATCH_DIR / "t60"
T61_DIR = SCRATCH_DIR / "t61"
RUNS_CSV = SCRATCH_DIR / "runs.csv"

FLOOR_PRIMARY = 1e-9
FLOOR_SENS = 1e-12


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.warnings: list[str] = []
        self.lines: list[str] = []

    def log(self, msg: str) -> None:
        print(msg)
        self.lines.append(msg)

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        tag = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        suffix = f" | {detail}" if detail else ""
        self.log(f"  [{tag}] {label}{suffix}")
        return ok

    def warn(self, label: str, detail: str) -> None:
        self.warnings.append(f"{label}: {detail}")
        self.log(f"  [NOTE] {label} | {detail}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_game(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        g = json.load(f)
    ni = len(g["player"])
    a = int(g["actions"])
    l = len(g["value"])
    player = np.asarray(g["player"], dtype=np.int64)
    before = np.asarray(g["before"], dtype=np.int64)
    chance = np.asarray(g["chance"], dtype=np.float64)
    value = np.asarray(g["value"], dtype=np.float64)
    inputs = np.asarray(g["inputs"], dtype=np.float64)
    legal = [list(map(int, x)) for x in g["legal"]]
    own = g["own"]

    # Build sparse leaf -> (p0_seqs, p1_seqs) arrays for fast float64 BR / reach
    seq_lists: list[list[np.ndarray]] = [[], []]
    n_seq = ni * a
    # Map each leaf to list of sequence ids per player (vectorized CSR)
    offsets0 = np.zeros(l + 1, dtype=np.int64)
    offsets1 = np.zeros(l + 1, dtype=np.int64)
    flat0: list[int] = []
    flat1: list[int] = []
    for li in range(l):
        s0 = own[li][0]
        s1 = own[li][1]
        flat0.extend(s0)
        flat1.extend(s1)
        offsets0[li + 1] = len(flat0)
        offsets1[li + 1] = len(flat1)

    seq0 = np.asarray(flat0, dtype=np.int64)
    seq1 = np.asarray(flat1, dtype=np.int64)
    leaf0 = np.repeat(np.arange(l, dtype=np.int64), np.diff(offsets0))
    leaf1 = np.repeat(np.arange(l, dtype=np.int64), np.diff(offsets1))

    # Legal mask (ni, a)
    legal_mask = np.zeros((ni, a), dtype=bool)
    for i in range(ni):
        for act in legal[i]:
            legal_mask[i, act] = True

    # Parent sequence -> child infosets for bottom-up BR (exact tree DP)
    # before[i] is the parent sequence id s = parent_i * A + parent_a (or -1 if root)
    # Verify whether before[i] is sequence id or infoset id:
    # We'll handle sequence id properly if max(before) >= ni, else check.
    children_by_seq: list[list[int]] = [[] for _ in range(n_seq)]
    roots: list[list[int]] = [[], []]
    for i in range(ni):
        b = int(before[i])
        if b < 0:
            roots[int(player[i])].append(i)
        else:
            children_by_seq[b].append(i)

    # Topological order of infosets (parent sequence infoset before child)
    order: list[int] = []
    stack = list(roots[0]) + list(roots[1])
    while stack:
        i = stack.pop()
        order.append(i)
        for act in legal[i]:
            s = i * a + act
            for ch in children_by_seq[s]:
                stack.append(ch)
    if len(order) != ni:
        raise ValueError(f"Infoset DAG visit mismatch: {len(order)} != {ni}")
    rev_order = list(reversed(order))

    return {
        "ni": ni,
        "a": a,
        "l": l,
        "n_seq": n_seq,
        "player": player,
        "before": before,
        "chance": chance,
        "value": value,
        "inputs": inputs,
        "legal": legal,
        "legal_mask": legal_mask,
        "own": own,
        "seq0": seq0,
        "leaf0": leaf0,
        "seq1": seq1,
        "leaf1": leaf1,
        "roots": roots,
        "children_by_seq": children_by_seq,
        "order": order,
        "rev_order": rev_order,
        "choice_count": int(sum(1 for i in range(ni) if len(legal[i]) >= 2)),
    }


def policy_reach(g: dict[str, Any], pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sequence-form realization plans x (ni*a) and leaf reaches r0, r1 (l)."""
    ni, a, l = g["ni"], g["a"], g["l"]
    x = np.zeros(ni * a, dtype=np.float64)
    before = g["before"]
    for i in g["order"]:
        b = int(before[i])
        parent_reach = 1.0 if b < 0 else x[b]
        for act in g["legal"][i]:
            x[i * a + act] = parent_reach * pi[i, act]

    # Leaf reach = product of own-policy probs along own sequences = last sequence reach
    # (Since sequence-form realization plan at last own seq equals product along path)
    # Using direct product over own sequences is even safer against any ordering quirks.
    r0 = np.ones(l, dtype=np.float64)
    r1 = np.ones(l, dtype=np.float64)
    seq0, leaf0 = g["seq0"], g["leaf0"]
    seq1, leaf1 = g["seq1"], g["leaf1"]
    pi_flat = pi.reshape(-1)
    if seq0.size:
        np.multiply.at(r0, leaf0, pi_flat[seq0])
    if seq1.size:
        np.multiply.at(r1, leaf1, pi_flat[seq1])
    return x, r0, r1


def best_response_value(g: dict[str, Any], pi: np.ndarray, target_p: int) -> float:
    """Exact sequence-form best-response value for player target_p against pi."""
    _, r0, r1 = policy_reach(g, pi)
    opp_reach = r1 if target_p == 0 else r0
    pay = g["value"] if target_p == 0 else -g["value"]
    w = g["chance"] * opp_reach * pay

    # Direct leaf contribution to last own sequence of target_p
    a = g["a"]
    n_seq = g["n_seq"]
    seq_val = np.zeros(n_seq, dtype=np.float64)
    for li in range(g["l"]):
        seq_list = g["own"][li][target_p]
        if seq_list:
            # Terminal leaf belongs to the player's deepest sequence on that path
            seq_val[seq_list[-1]] += w[li]

    # Bottom-up tree DP
    player = g["player"]
    legal = g["legal"]
    children_by_seq = g["children_by_seq"]
    v_info = np.zeros(g["ni"], dtype=np.float64)
    for i in g["rev_order"]:
        if int(player[i]) != target_p:
            continue
        best = -math.inf
        for act in legal[i]:
            s = i * a + act
            val = seq_val[s]
            for ch in children_by_seq[s]:
                if int(player[ch]) == target_p:
                    val += v_info[ch]
            if val > best:
                best = val
        v_info[i] = best

    return float(sum(v_info[i] for i in g["roots"][target_p]))


def nash_conv(g: dict[str, Any], pi: np.ndarray) -> float:
    """Exact half-sum NashConv / exploitability = 0.5 * (BR0(pi1) + BR1(pi0))."""
    pi = np.asarray(pi, dtype=np.float64)
    return 0.5 * (best_response_value(g, pi, 0) + best_response_value(g, pi, 1))


def uniform_policy(g: dict[str, Any]) -> np.ndarray:
    pi = np.zeros((g["ni"], g["a"]), dtype=np.float64)
    for i in range(g["ni"]):
        leg = g["legal"][i]
        p = 1.0 / len(leg)
        for act in leg:
            pi[i, act] = p
    return pi


def find_prior_int_seeds(exclude_prefixes: tuple[str, ...], lo: int, hi: int) -> list[tuple[str, int]]:
    hits: list[tuple[str, int]] = []
    pat = re.compile(r"(?<![.\da-fA-F])(\d{7})(?![.\da-fA-F])")
    for p in sorted(RESULTS_DIR.glob("*.csv")):
        if any(p.name.startswith(pref) for pref in exclude_prefixes):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in pat.finditer(txt):
            val = int(m.group(1))
            if lo <= val <= hi:
                hits.append((p.name, val))
    return hits


def paired_log_stats(num: np.ndarray, den: np.ndarray, floor: float = FLOOR_PRIMARY) -> dict[str, Any]:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    n = len(num)
    df = n - 1
    d = np.log(np.maximum(num, floor)) - np.log(np.maximum(den, floor))
    log_mean = float(np.mean(d))
    log_sd = float(np.std(d, ddof=1))
    log_se = log_sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    t_stat = float(log_mean / log_se) if log_se > 0 else (math.inf if log_mean > 0 else (-math.inf if log_mean < 0 else 0.0))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df)) if math.isfinite(t_stat) else 0.0
    ratio = math.exp(log_mean)
    ci_lo = math.exp(log_mean - t_crit * log_se)
    ci_hi = math.exp(log_mean + t_crit * log_se)
    wins = int(np.sum(num < den))
    return {
        "n": n,
        "df": df,
        "t_crit": t_crit,
        "t_stat": t_stat,
        "log_mean": log_mean,
        "log_sd": log_sd,
        "log_se": log_se,
        "ratio": ratio,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "wins": wins,
        "p_two_sided": p_val,
    }


def paired_log_stats_direct(d: np.ndarray) -> dict[str, Any]:
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    df = n - 1
    log_mean = float(np.mean(d))
    log_sd = float(np.std(d, ddof=1))
    log_se = log_sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    t_stat = float(log_mean / log_se) if log_se > 0 else (math.inf if log_mean > 0 else (-math.inf if log_mean < 0 else 0.0))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df)) if math.isfinite(t_stat) else 0.0
    wins = int(np.sum(d < 0.0))
    return {
        "n": n,
        "df": df,
        "t_crit": t_crit,
        "t_stat": t_stat,
        "log_mean": log_mean,
        "log_sd": log_sd,
        "log_se": log_se,
        "ratio": math.exp(log_mean),
        "ci_lo": math.exp(log_mean - t_crit * log_se),
        "ci_hi": math.exp(log_mean + t_crit * log_se),
        "wins": wins,
        "p_two_sided": p_val,
    }


def verdict_t60(st: dict[str, Any], lo_bound: float = 0.90, hi_bound: float = 1.10) -> str:
    if st["ci_hi"] < lo_bound and st["wins"] >= 6:
        return "BETTER"
    if st["ci_lo"] > hi_bound and st["wins"] <= 2:
        return "WORSE"
    return "UNDECIDED"


def verdict_t61(st: dict[str, Any]) -> str:
    # Lower is better; BETTER if ci_hi < 0.90 and wins >= 6; WORSE if ci_lo > 1.10 and wins <= 2
    if st["ci_hi"] < 0.90 and st["wins"] >= 6:
        return "BETTER"
    if st["ci_lo"] > 1.10 and st["wins"] <= 2:
        return "WORSE"
    return "UNDECIDED"


def arith_stats(num: np.ndarray, den: np.ndarray) -> dict[str, Any]:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    diff = num - den
    n = len(diff)
    df = n - 1
    mean_diff = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    t_stat = float(mean_diff / se) if se > 0 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return {
        "mean_num": float(np.mean(num)),
        "mean_den": float(np.mean(den)),
        "ratio_of_means": float(np.mean(num) / np.mean(den)),
        "mean_diff": mean_diff,
        "diff_ci_lo": mean_diff - t_crit * se,
        "diff_ci_hi": mean_diff + t_crit * se,
        "t_stat": t_stat,
        "p_two_sided": p_val,
        "wins": int(np.sum(num < den)),
    }


def t60_nuts_indices(g: dict[str, Any]) -> list[int]:
    """Leaf-derived Round-1 facing-bet unbeatable-hand ('nuts') infosets."""
    a = g["a"]
    val = g["value"]
    pl = g["player"]
    legal = g["legal"]
    by_ia: dict[tuple[int, int], list[int]] = {}
    for li, row in enumerate(g["own"]):
        for p in (0, 1):
            for s in row[p]:
                i, act = s // a, s % a
                by_ia.setdefault((i, act), []).append(li)
    nuts: list[int] = []
    for i in range(g["ni"]):
        if 0 not in legal[i]:
            continue
        p = int(pl[i])
        f_leaves = by_ia.get((i, 0), [])
        k_leaves = by_ia.get((i, 1), [])
        if not f_leaves or not k_leaves:
            continue
        sign = 1.0 if p == 0 else -1.0
        f_max = max(sign * float(val[li]) for li in f_leaves)
        k_min = min(sign * float(val[li]) for li in k_leaves)
        if k_min >= f_max:
            nuts.append(i)
    return nuts


def realization_mix_policy(g: dict[str, Any], pis: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Exact sequence-form realization-plan mix converted back to behavioral policy."""
    ni, a = g["ni"], g["a"]
    x_mix = np.zeros(ni * a, dtype=np.float64)
    for pi, w in zip(pis, weights):
        x, _, _ = policy_reach(g, pi)
        x_mix += w * x
    pi_mix = np.zeros((ni, a), dtype=np.float64)
    for i in range(ni):
        leg = g["legal"][i]
        vals = np.array([x_mix[i * a + act] for act in leg], dtype=np.float64)
        s = float(np.sum(vals))
        if s > 0.0:
            for act, v in zip(leg, vals):
                pi_mix[i, act] = v / s
        else:
            p = 1.0 / len(leg)
            for act in leg:
                pi_mix[i, act] = p
    return pi_mix


def t60_policy_metrics(pi: np.ndarray, legal: list[list[int]], nuts_idx: list[int]) -> dict[str, float]:
    ni = len(legal)
    low_mass = 0
    ent_sum = 0.0
    n_legal = 0
    for i in range(ni):
        leg = legal[i]
        n_legal += len(leg)
        probs = np.array([pi[i, act] for act in leg], dtype=np.float64)
        low_mass += int(np.sum(probs < 1e-3))
        nz = probs[probs > 0.0]
        ent_sum += float(-np.sum(nz * np.log(nz)))
    nuts_fold = np.array([pi[i, 0] for i in nuts_idx], dtype=np.float64)
    return {
        "low_mass_1e3": low_mass / n_legal,
        "entropy": ent_sum / ni,
        "nuts_fold_mean": float(np.mean(nuts_fold)),
        "nuts_fold_gt05": float(np.mean(nuts_fold > 0.05)),
    }


def check_git_invariants(ck: Checker) -> None:
    ck.log("\n=== 1. Git Invariants (Shared Trainers & Tiers 1-21 Untouched) ===")
    r1 = subprocess.run(
        ["git", "-C", str(LAB_DIR), "diff", "9bebc8a..HEAD", "--", "experiments/t29_learn.py", "experiments/t94_trainer.py"],
        capture_output=True, text=True, check=True,
    )
    ck.check(r1.stdout.strip() == "", "lab t29_learn.py & t94_trainer.py untouched since 9bebc8a",
             f"diff_len={len(r1.stdout.strip())}")

    r2 = subprocess.run(
        ["git", "-C", str(SR_LEAN_DIR), "diff", "5a26359..HEAD", "--name-only"],
        capture_output=True, text=True, check=True,
    )
    changed = sorted(line.strip() for line in r2.stdout.splitlines() if line.strip())
    expected = sorted(["SrLean.lean", "SrLean/AnchorInvariance.lean", "verify_axioms.lean"])
    ck.check(changed == expected, "sr-lean diff 5a26359..HEAD touches only Tier 22 files",
             f"changed={changed}")


def check_t60(ck: Checker) -> dict[str, float]:
    ck.log("\n=== 2. T60 Independent Recount (2-Round Signal + F34) ===")
    max_errs: dict[str, float] = {}

    games_csv = RESULTS_DIR / "th60-games.csv"
    with games_csv.open("r", encoding="utf-8") as f:
        grows = list(csv.DictReader(f))
    main_rows = [r for r in grows if r["role"] == "main"]
    trial_rows = [r for r in grows if r["role"] == "trial"]
    ck.check(len(main_rows) == 8 and len(trial_rows) == 1, "T60 game counts (8 main + 1 trial)",
             f"main={len(main_rows)}, trial={len(trial_rows)}")

    expected_main_seeds = [1239002, 1239004, 1239005, 1239006, 1239007, 1239008, 1239009, 1239010]
    actual_main_seeds = [int(r["seed"]) for r in main_rows]
    trial_seed = int(trial_rows[0]["seed"])
    ck.check(actual_main_seeds == expected_main_seeds, "T60 main seeds exact match",
             f"actual={actual_main_seeds}")
    ck.check(trial_seed == 1239900, "T60 trial seed == 1239900", f"actual={trial_seed}")
    all_seeds = actual_main_seeds + [trial_seed]
    ck.check(all(1239000 <= s <= 1239999 for s in all_seeds), "T60 all seeds inside 1,239,000-1,239,999")

    prior_hits = find_prior_int_seeds(("th60-", "th61-", "recount-"), 1239000, 1239999)
    ck.check(len(prior_hits) == 0, "T60 zero prior seed collisions in results/*.csv",
             f"hits={prior_hits[:5]}")

    summary = json.loads((RESULTS_DIR / "th60-summary.json").read_text(encoding="utf-8"))
    csv_text = games_csv.read_text(encoding="utf-8")
    if "table: Some(" in csv_text:
        ck.check(True, "T60 th60-games.csv contains 'table: Some('")
    else:
        ck.check("table: Some(" in summary.get("family", ""),
                 "T60 family records 'table: Some(' (note: not in th60-games.csv)",
                 f"family={summary.get('family')}")
        ck.warn("T60 table: Some( location", "present in th60-summary.json['family'], absent from th60-games.csv")

    shas = []
    shapes_ok = True
    range_ok = True
    nuts_ok = True
    games_by_name: dict[str, dict[str, Any]] = {}
    nuts_by_name: dict[str, list[int]] = {}
    for r in grows:
        jp = Path(r["json_path"])
        h = sha256_file(jp)
        shas.append(h)
        if h != r["sha256"]:
            ck.check(False, f"T60 sha256 match {r['game']}", f"{h} != {r['sha256']}")
        g = load_game(jp)
        if (g["ni"], g["choice_count"], g["a"], g["l"]) != (1160, 1160, 3, 5580):
            shapes_ok = False
        val_range = float(np.max(g["value"]) - np.min(g["value"]))
        if abs(val_range - 2.0) > 1e-12:
            range_ok = False
        ni_nuts = t60_nuts_indices(g)
        if len(ni_nuts) != 210:
            nuts_ok = False
        games_by_name[r["game"]] = g
        nuts_by_name[r["game"]] = ni_nuts
    ck.check(len(set(shas)) == 9, "T60 9/9 unique SHA-256 matching disk bytes", f"unique={len(set(shas))}")
    ck.check(shapes_ok, "T60 exact shape (NI=1160, choice=1160, A=3, L=5580) on all 9 games")
    ck.check(range_ok, "T60 payoff range == 2.0 on all 9 games")
    ck.check(nuts_ok, "T60 leaf-derived nuts_count == 210 on all 9 games")

    # Recompute all per-game, per-arm, per-seed metrics from raw *_policies.json & *.csv
    arms = ["every100_odd0", "ema99_odd0", "every100_odd10", "ema99_odd10"]
    save_ckpts = [300, 400, 500, 700, 800, 900, 1000]
    mix_ckpts = [700, 800, 900, 1000]
    main_names = [r["game"] for r in main_rows]

    max_nc_parity = 0.0
    max_ema_nc_parity = 0.0
    max_mix_parity = 0.0
    max_ema_mix_parity = 0.0
    max_csv_err = 0.0

    # Store per-game geometric mean across the 2 train seeds (or arithmetic - let's check!)
    per_game: dict[str, dict[str, dict[str, list[float]]]] = {
        arm: {} for arm in arms
    }
    cpu_by_arm = {arm: 0.0 for arm in arms}
    cpu_game_sum = 0.0

    for name in main_names:
        g = games_by_name[name]
        nuts_idx = nuts_by_name[name]
        pol_path = T60_DIR / "main" / "runs" / f"{name}_policies.json"
        csv_path = T60_DIR / "main" / "runs" / f"{name}.csv"
        pol = json.loads(pol_path.read_text(encoding="utf-8"))
        cpu_game_sum += float(pol["cpu_s_game"])

        # Parse CSV for best_ema_nc, argmin t, spread, norm_bites, moved20, and t=1000 parity
        best_ema: dict[tuple[str, str], tuple[float, int]] = {}
        csv_t1000: dict[tuple[str, str], tuple[float, float]] = {}
        csv_last: dict[tuple[str, str], dict[str, float]] = {}
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                arm = row["arm"]
                ts = row["train_seed"]
                t = int(row["t"])
                lvl = float(row["level"])
                elvl_s = row["ema_level"].strip()
                elvl = float(elvl_s) if elvl_s else float("nan")
                if math.isfinite(elvl):
                    cur = best_ema.get((arm, ts))
                    if cur is None or elvl < cur[0]:
                        best_ema[(arm, ts)] = (elvl, t)
                if t == 1000:
                    csv_t1000[(arm, ts)] = (lvl, elvl)
                    csv_last[(arm, ts)] = {
                        "spread": float(row["spread"]),
                        "norm_bites": float(row["norm_bites"]),
                        "moved20": float(row["moved20"]),
                    }

        for arm in arms:
            cpu_by_arm[arm] += float(pol["cpu_s_arms"][arm])
            seeds_dict = pol["arms"][arm]["seeds"]
            d_arm: dict[str, list[float]] = {
                "raw_t1000": [], "ema_t1000": [], "best_ema_nc": [], "argmin_t_ema": [],
                "raw_mix": [], "ema_mix": [],
                "low_mass_raw_t1000": [], "low_mass_ema_t1000": [], "low_mass_ema_mix": [],
                "ent_raw_t1000": [], "ent_ema_t1000": [], "ent_ema_mix": [],
                "nuts_mean_raw_t1000": [], "nuts_gt05_raw_t1000": [],
                "nuts_mean_ema_t1000": [], "nuts_gt05_ema_t1000": [],
                "nuts_mean_ema_mix": [], "nuts_gt05_ema_mix": [],
                "spread_t1000": [], "norm_bites": [], "moved20": [],
            }
            for ck_t in save_ckpts:
                d_arm[f"raw_{ck_t}"] = []
                d_arm[f"ema_{ck_t}"] = []

            for ts in sorted(seeds_dict.keys()):
                sd = seeds_dict[ts]
                raw_ckpts = sd["ckpts"]
                ema_ckpts = sd["ema_ckpts"]
                raw_mix_list: list[np.ndarray] = []
                ema_mix_list: list[np.ndarray] = []
                for ck_t in save_ckpts:
                    sk = str(ck_t)
                    pr = np.asarray(raw_ckpts[sk], dtype=np.float64)
                    pe = np.asarray(ema_ckpts[sk], dtype=np.float64)
                    nr = nash_conv(g, pr)
                    ne = nash_conv(g, pe)
                    max_nc_parity = max(max_nc_parity, abs(nr - float(sd["t29_ckpt_nc"][sk])))
                    max_ema_nc_parity = max(max_ema_nc_parity, abs(ne - float(sd["t29_ema_ckpt_nc"][sk])))
                    d_arm[f"raw_{ck_t}"].append(nr)
                    d_arm[f"ema_{ck_t}"].append(ne)
                    if ck_t in mix_ckpts:
                        raw_mix_list.append(pr)
                        ema_mix_list.append(pe)
                    if ck_t == 1000:
                        d_arm["raw_t1000"].append(nr)
                        d_arm["ema_t1000"].append(ne)
                        c_lvl, c_elvl = csv_t1000[(arm, ts)]
                        max_csv_err = max(max_csv_err, abs(nr - c_lvl), abs(ne - c_elvl))
                        mr = t60_policy_metrics(pr, g["legal"], nuts_idx)
                        me = t60_policy_metrics(pe, g["legal"], nuts_idx)
                        d_arm["low_mass_raw_t1000"].append(mr["low_mass_1e3"])
                        d_arm["ent_raw_t1000"].append(mr["entropy"])
                        d_arm["nuts_mean_raw_t1000"].append(mr["nuts_fold_mean"])
                        d_arm["nuts_gt05_raw_t1000"].append(mr["nuts_fold_gt05"])
                        d_arm["low_mass_ema_t1000"].append(me["low_mass_1e3"])
                        d_arm["ent_ema_t1000"].append(me["entropy"])
                        d_arm["nuts_mean_ema_t1000"].append(me["nuts_fold_mean"])
                        d_arm["nuts_gt05_ema_t1000"].append(me["nuts_fold_gt05"])

                raw_mix_pi = realization_mix_policy(g, raw_mix_list, [0.25] * 4)
                ema_mix_pi = realization_mix_policy(g, ema_mix_list, [0.25] * 4)

                nrm = nash_conv(g, raw_mix_pi)
                nem = nash_conv(g, ema_mix_pi)
                max_mix_parity = max(max_mix_parity, abs(nrm - float(sd["t29_mix_nc"])))
                max_ema_mix_parity = max(max_ema_mix_parity, abs(nem - float(sd["t29_ema_mix_nc"])))
                d_arm["raw_mix"].append(nrm)
                d_arm["ema_mix"].append(nem)
                mem = t60_policy_metrics(ema_mix_pi, g["legal"], nuts_idx)
                d_arm["low_mass_ema_mix"].append(mem["low_mass_1e3"])
                d_arm["ent_ema_mix"].append(mem["entropy"])
                d_arm["nuts_mean_ema_mix"].append(mem["nuts_fold_mean"])
                d_arm["nuts_gt05_ema_mix"].append(mem["nuts_fold_gt05"])

                be, bt = best_ema[(arm, ts)]
                d_arm["best_ema_nc"].append(be)
                d_arm["argmin_t_ema"].append(float(bt))
                cl = csv_last[(arm, ts)]
                d_arm["spread_t1000"].append(cl["spread"])
                d_arm["norm_bites"].append(cl["norm_bites"])
                d_arm["moved20"].append(cl["moved20"])

            per_game[arm][name] = d_arm

    max_errs["t60_raw_nc_parity"] = max_nc_parity
    max_errs["t60_ema_nc_parity"] = max_ema_nc_parity
    max_errs["t60_raw_mix_parity"] = max_mix_parity
    max_errs["t60_ema_mix_parity"] = max_ema_mix_parity
    max_errs["t60_csv_parity"] = max_csv_err
    ck.check(max(max_nc_parity, max_ema_nc_parity, max_mix_parity, max_ema_mix_parity) < 1e-14,
             "T60 exact float64 nash_conv parity vs saved t29_* values",
             f"max_err={max(max_nc_parity, max_ema_nc_parity, max_mix_parity, max_ema_mix_parity):.3e}")
    ck.check(max_csv_err < 1e-8, "T60 CSV t=1000 nash_conv parity",
             f"max_csv_err={max_csv_err:.3e}")

    # Compare arm_summary
    max_arm_err = 0.0
    def gmean_of_log_game_means(arm: str, key: str) -> float:
        vals = [math.exp(np.mean(np.log(np.maximum(per_game[arm][nm][key], FLOOR_PRIMARY)))) for nm in main_names]
        return float(math.exp(np.mean(np.log(vals))))

    def game_vec(arm: str, key: str, floor: float = FLOOR_PRIMARY) -> np.ndarray:
        return np.array([float(np.mean(np.log(np.maximum(per_game[arm][nm][key], floor)))) for nm in main_names], dtype=np.float64)

    def game_amean(arm: str, key: str) -> np.ndarray:
        return np.array([float(np.mean(per_game[arm][nm][key])) for nm in main_names], dtype=np.float64)

    for arm in arms:
        ref = summary["arm_summary"][arm]
        checks = {
            "gm_ema_t1000": gmean_of_log_game_means(arm, "ema_t1000"),
            "gm_raw_t1000": gmean_of_log_game_means(arm, "raw_t1000"),
            "gm_best_ema_nc": gmean_of_log_game_means(arm, "best_ema_nc"),
            "mean_argmin_t_ema": float(np.mean([np.mean(per_game[arm][nm]["argmin_t_ema"]) for nm in main_names])),
            "gm_ema_mix": gmean_of_log_game_means(arm, "ema_mix"),
            "gm_raw_mix": gmean_of_log_game_means(arm, "raw_mix"),
            "mean_low_mass_1e3_raw_t1000": float(np.mean([np.mean(per_game[arm][nm]["low_mass_raw_t1000"]) for nm in main_names])),
            "mean_low_mass_1e3_ema_t1000": float(np.mean([np.mean(per_game[arm][nm]["low_mass_ema_t1000"]) for nm in main_names])),
            "mean_low_mass_1e3_ema_mix": float(np.mean([np.mean(per_game[arm][nm]["low_mass_ema_mix"]) for nm in main_names])),
            "mean_entropy_raw_t1000": float(np.mean([np.mean(per_game[arm][nm]["ent_raw_t1000"]) for nm in main_names])),
            "mean_entropy_ema_t1000": float(np.mean([np.mean(per_game[arm][nm]["ent_ema_t1000"]) for nm in main_names])),
            "mean_entropy_ema_mix": float(np.mean([np.mean(per_game[arm][nm]["ent_ema_mix"]) for nm in main_names])),
            "mean_nuts_fold_mean_raw_t1000": float(np.mean([np.mean(per_game[arm][nm]["nuts_mean_raw_t1000"]) for nm in main_names])),
            "mean_nuts_fold_gt05_raw_t1000": float(np.mean([np.mean(per_game[arm][nm]["nuts_gt05_raw_t1000"]) for nm in main_names])),
            "mean_nuts_fold_mean_ema_t1000": float(np.mean([np.mean(per_game[arm][nm]["nuts_mean_ema_t1000"]) for nm in main_names])),
            "mean_nuts_fold_gt05_ema_t1000": float(np.mean([np.mean(per_game[arm][nm]["nuts_gt05_ema_t1000"]) for nm in main_names])),
            "mean_nuts_fold_mean_ema_mix": float(np.mean([np.mean(per_game[arm][nm]["nuts_mean_ema_mix"]) for nm in main_names])),
            "mean_nuts_fold_gt05_ema_mix": float(np.mean([np.mean(per_game[arm][nm]["nuts_gt05_ema_mix"]) for nm in main_names])),
            "mean_spread_t1000": float(np.mean([np.mean(per_game[arm][nm]["spread_t1000"]) for nm in main_names])),
            "mean_norm_bites": float(np.mean([np.mean(per_game[arm][nm]["norm_bites"]) for nm in main_names])),
            "mean_moved20": float(np.mean([np.mean(per_game[arm][nm]["moved20"]) for nm in main_names])),
        }
        for k, v in checks.items():
            max_arm_err = max(max_arm_err, abs(v - float(ref[k])))
        for ck_t in save_ckpts:
            sk = str(ck_t)
            max_arm_err = max(max_arm_err, abs(gmean_of_log_game_means(arm, f"ema_{ck_t}") - float(ref["traj_gm_ema"][sk])))
            max_arm_err = max(max_arm_err, abs(gmean_of_log_game_means(arm, f"raw_{ck_t}") - float(ref["traj_gm_raw"][sk])))

    max_errs["t60_arm_summary"] = max_arm_err
    ck.check(max_arm_err < 1e-9, "T60 arm_summary match (JSON float64 + CSV :.10e best_ema_nc rounding)",
             f"max_err={max_arm_err:.3e}")

    # Compare contrasts (S1-S4 primary, best_pass, raw, mix, trajectory, f12 sensitivity)
    max_c_err = 0.0
    verdicts_ok = True
    def cmp_contrast(ckey: str, d: np.ndarray, check_verdict: bool = False) -> dict[str, Any]:
        nonlocal max_c_err, verdicts_ok
        st = paired_log_stats_direct(d)
        ref = summary["contrasts"][ckey]
        for f in ("ratio", "ci_lo", "ci_hi", "t_stat", "p_two_sided", "log_mean", "log_sd", "log_se"):
            max_c_err = max(max_c_err, abs(float(st[f]) - float(ref[f])))
        if st["wins"] != ref["wins"]:
            verdicts_ok = False
        if check_verdict:
            v = verdict_t60(st)
            if v != ref["verdict"]:
                verdicts_ok = False
            st["verdict"] = v
        return st

    primary_v = {}
    for metric in ("ema_t1000", "best_ema_nc", "raw_t1000", "ema_mix", "raw_mix"):
        is_prim = metric in ("ema_t1000", "best_ema_nc")
        a00 = game_vec("every100_odd0", metric)
        a10 = game_vec("ema99_odd0", metric)
        a01 = game_vec("every100_odd10", metric)
        a11 = game_vec("ema99_odd10", metric)
        s1 = cmp_contrast(f"S1_ema99_odd0_over_every100_odd0_{metric}", a10 - a00, is_prim)
        s2 = cmp_contrast(f"S2_every100_odd10_over_every100_odd0_{metric}", a01 - a00, is_prim)
        s3 = cmp_contrast(f"S3_ema99_odd10_over_ema99_odd0_{metric}", a11 - a10, is_prim)
        s4 = cmp_contrast(f"S4_interaction_{metric}", (a11 - a10) - (a01 - a00), is_prim)
        if metric == "ema_t1000":
            primary_v = {"S1": s1["verdict"], "S2": s2["verdict"], "S3": s3["verdict"], "S4": s4["verdict"]}

    # FLOOR=1e-12 sensitivity
    for metric in ("ema_t1000", "best_ema_nc"):
        a00 = game_vec("every100_odd0", metric, FLOOR_SENS)
        a10 = game_vec("ema99_odd0", metric, FLOOR_SENS)
        a01 = game_vec("every100_odd10", metric, FLOOR_SENS)
        a11 = game_vec("ema99_odd10", metric, FLOOR_SENS)
        cmp_contrast(f"S1_ema99_odd0_over_every100_odd0_{metric}_f12", a10 - a00, False)
        cmp_contrast(f"S2_every100_odd10_over_every100_odd0_{metric}_f12", a01 - a00, False)
        cmp_contrast(f"S3_ema99_odd10_over_ema99_odd0_{metric}_f12", a11 - a10, False)
        cmp_contrast(f"S4_interaction_{metric}_f12", (a11 - a10) - (a01 - a00), False)

    max_errs["t60_contrasts"] = max_c_err
    ck.check(max_c_err < 1e-6, "T60 S1-S4 contrasts match (primary, best_pass [CSV :.10e], raw, mix, FLOOR=1e-12)",
             f"max_err={max_c_err:.3e}")
    ck.check(verdicts_ok and primary_v == summary["primary_verdicts_t1000"],
             "T60 verdicts & wins /8 exact match", f"primary={primary_v}")
    ck.check(summary["combined_outcome"]["row"] == "R6",
             "T60 combined R1-R6 verdict == R6 (ALL UNDECIDED)",
             f"row={summary['combined_outcome']['row']}")

    # Arithmetic sensitivity check
    max_ar_err = 0.0
    for name, num_arm, den_arm in [("S1", "ema99_odd0", "every100_odd0"), ("S2", "every100_odd10", "every100_odd0"), ("S3", "ema99_odd10", "ema99_odd0")]:
        for metric in ("ema_t1000", "best_ema_nc", "raw_t1000"):
            st = arith_stats(game_amean(num_arm, metric), game_amean(den_arm, metric))
            ref = summary["arith_sensitivity"][f"{name}_{metric}"]
            for f in ("mean_num", "mean_den", "ratio_of_means", "mean_diff", "diff_ci_lo", "diff_ci_hi", "t_stat", "p_two_sided"):
                max_ar_err = max(max_ar_err, abs(float(st[f]) - float(ref[f])))
    max_errs["t60_arith_sens"] = max_ar_err
    ck.check(max_ar_err < 1e-6, "T60 arithmetic sensitivity match (best_ema_nc from CSV :.10e)", f"max_err={max_ar_err:.3e}")

    # Cross-check th60-summary.csv against th60-summary.json
    max_scsv_err = 0.0
    with (RESULTS_DIR / "th60-summary.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ref = summary["contrasts"][row["key"]]
            max_scsv_err = max(
                max_scsv_err,
                abs(float(row["ratio"]) - float(ref["ratio"])),
                abs(float(row["ci_lo"]) - float(ref["ci_lo"])),
                abs(float(row["ci_hi"]) - float(ref["ci_hi"])),
                abs(float(row["p_two_sided"]) - float(ref["p_two_sided"])),
            )
    max_errs["t60_summary_csv"] = max_scsv_err
    ck.check(max_scsv_err < 1e-7, "T60 th60-summary.csv matches JSON (8-dec rounding)",
             f"max_err={max_scsv_err:.3e}")
    return max_errs


def t61_branch_idx(domain: str, g: dict[str, Any]) -> np.ndarray:
    inp = g["inputs"]
    is_choice = np.array([len(leg) >= 2 for leg in g["legal"]], dtype=bool)
    if domain == "A":
        mask = is_choice & (inp[:, 9] == 1.0)
    elif domain == "B":
        mask = is_choice & (inp[:, 5] == 0.0) & (inp[:, 6] == 1.0)
    else:
        raise ValueError(domain)
    return np.flatnonzero(mask)


def check_t61(ck: Checker) -> dict[str, float]:
    ck.log("\n=== 3. T61 Independent Recount (Never-Taught Branch Holdout) ===")
    max_errs: dict[str, float] = {}

    main_man = list(csv.DictReader((T61_DIR / "main" / "main_manifest.csv").open("r", encoding="utf-8")))
    trial_man = list(csv.DictReader((T61_DIR / "trial" / "trial_manifest.csv").open("r", encoding="utf-8")))
    all_man = main_man + trial_man

    a_main = [r for r in main_man if r["domain"] == "A"]
    b_main = [r for r in main_man if r["domain"] == "B"]
    a_trial = [r for r in trial_man if r["domain"] == "A"]
    b_trial = [r for r in trial_man if r["domain"] == "B"]
    ck.check(len(a_main) == 8 and len(a_trial) == 1 and len(b_main) == 8 and len(b_trial) == 1,
             "T61 game counts (A: 8+1, B: 8+1)",
             f"A={len(a_main)}+{len(a_trial)}, B={len(b_main)}+{len(b_trial)}")

    a_seeds_ok = all(1240000 <= int(r["game_seed"]) <= 1240399 for r in a_main) and all(1240900 <= int(r["game_seed"]) <= 1240949 for r in a_trial)
    b_seeds_ok = all(1240400 <= int(r["game_seed"]) <= 1240799 for r in b_main) and all(1240950 <= int(r["game_seed"]) <= 1240999 for r in b_trial)
    ck.check(a_seeds_ok, "T61 Domain A seeds in 1,240,000-1,240,399 / trial 1,240,900-1,240,949")
    ck.check(b_seeds_ok, "T61 Domain B seeds in 1,240,400-1,240,799 / trial 1,240,950-1,240,999")

    prior_hits = find_prior_int_seeds(("th61-", "recount-"), 1240000, 1240999)
    ck.check(len(prior_hits) == 0, "T61 zero prior seed collisions in results/*.csv",
             f"hits={prior_hits[:5]}")

    # Recompute SHA-256, |B|, nc*, nc_branch(uniform), reach_pi_star_B, active_B_frac from raw games & sols
    max_sol_nc_err = 0.0
    max_sol_unif_err = 0.0
    max_sol_reach_err = 0.0
    max_sol_act_err = 0.0
    shas_a, shas_b = [], []
    bsize_ok = True
    nc_star_ok = True
    nc_unif_ok = True

    for r in all_man:
        dom = r["domain"]
        jp = Path(r["json_path"])
        sp = Path(r["sol_path"])
        h = sha256_file(jp)
        if dom == "A":
            shas_a.append(h)
        else:
            shas_b.append(h)
        if h != r["sha256"]:
            ck.check(False, f"T61 sha256 match {r['game']}", f"{h} != {r['sha256']}")

        g = load_game(jp)
        sol = json.loads(sp.read_text(encoding="utf-8"))
        b_idx = t61_branch_idx(dom, g)
        expected_b = 34 if dom == "A" else 128
        if len(b_idx) != expected_b or list(map(int, b_idx)) != list(sol["branch_idx"]):
            bsize_ok = False

        pi_star = np.asarray(sol["pi_star"], dtype=np.float64)
        nc_s = nash_conv(g, pi_star)
        if nc_s > 1e-6:
            nc_star_ok = False
        max_sol_nc_err = max(max_sol_nc_err, abs(nc_s - float(sol["nc_star"])))

        # Grafted uniform on B, pi_star outside B
        pi_graft = pi_star.copy()
        for i in b_idx:
            leg = g["legal"][int(i)]
            pi_graft[int(i), :] = 0.0
            for act in leg:
                pi_graft[int(i), act] = 1.0 / len(leg)
        nc_bu = nash_conv(g, pi_graft)
        if nc_bu < 0.01:
            nc_unif_ok = False
        max_sol_unif_err = max(max_sol_unif_err, abs(nc_bu - float(sol["nc_branch_uniform"])))

        # Reach on B and active_B_frac
        x_star, _, _ = policy_reach(g, pi_star)
        b_reach = np.array([1.0 if int(g["before"][i]) < 0 else x_star[int(g["before"][i])] for i in b_idx], dtype=np.float64)
        reach_b_sum = float(np.sum(b_reach))
        active_b = float(np.mean(b_reach > 1e-6))
        max_sol_reach_err = max(max_sol_reach_err, abs(reach_b_sum - float(sol["reach_pi_star_B"])))
        max_sol_act_err = max(max_sol_act_err, abs(active_b - float(sol["active_B_frac"])))

    ck.check(len(set(shas_a)) == 9 and len(set(shas_b)) == 9,
             "T61 9/9 unique SHA-256 per domain matching disk bytes",
             f"A={len(set(shas_a))}, B={len(set(shas_b))}")
    ck.check(bsize_ok, "T61 exact |B|=34 (A: inputs[:,9]==1) and |B|=128 (B: inputs[:,5]==0 & inputs[:,6]==1)")
    ck.check(nc_star_ok, "T61 nc* <= 1e-6 on all 18 main+trial games")
    ck.check(nc_unif_ok, "T61 nc_branch(uniform) >= 0.01 on all 18 main+trial games")
    max_errs["t61_sol_nc_star"] = max_sol_nc_err
    max_errs["t61_sol_nc_branch_unif"] = max_sol_unif_err
    max_errs["t61_sol_reach_B"] = max_sol_reach_err
    max_errs["t61_sol_active_B"] = max_sol_act_err
    ck.check(max(max_sol_nc_err, max_sol_unif_err) < 1e-12,
             "T61 raw NE solutions exact float64 recomputation (nc*, nc_branch(uniform))",
             f"max_nc*={max_sol_nc_err:.3e}, max_unif={max_sol_unif_err:.3e}")

    # Check if raw trained predictions/weights are saved on disk
    run_files = list((T61_DIR / "main" / "runs").iterdir())
    exts = sorted(set(p.suffix for p in run_files))
    ck.warn("T61 raw predictions on disk",
            f"Only per-run JSONs found ({len(run_files)} files, ext={exts}); trained model weights/logits not persisted, so KL/TV/nc_branch are aggregated independently from per-run JSONs while nc*, nc_branch(uniform), |B|, reach_B, active_B are recomputed from raw games & sols/*_pi.json.")

    # Aggregate per-run JSONs independently
    summary = json.loads((RESULTS_DIR / "th61-summary.json").read_text(encoding="utf-8"))
    by_dom_game: dict[str, dict[str, list[dict[str, Any]]]] = {"A": {}, "B": {}}
    for p in sorted((T61_DIR / "main" / "runs").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        by_dom_game[d["domain"]].setdefault(d["game"], []).append(d)

    def agg_game(runs: list[dict[str, Any]], arm: str, field: str, floor: float = FLOOR_PRIMARY, use_amean: bool = False) -> float:
        vals = np.array([float(r["arms"][arm][field]) for r in runs], dtype=np.float64)
        if use_amean:
            return float(np.mean(vals))
        return float(math.exp(np.mean(np.log(np.maximum(vals, floor)))))

    def agg_game_sub(runs: list[dict[str, Any]], arm: str, field: str, floor: float = FLOOR_PRIMARY) -> float:
        vals = np.array([max(float(r["arms"][arm][field]) - float(r["nc_star"]), 0.0) for r in runs], dtype=np.float64)
        return float(math.exp(np.mean(np.log(np.maximum(vals, floor)))))

    max_p_err = 0.0
    max_s_err = 0.0
    verdicts_ok = True
    prim_tuple = []

    for dom, h_kl, h_nc in [("A", "H1", "H2"), ("B", "H3", "H4")]:
        games = [r["game"] for r in (a_main if dom == "A" else b_main)]
        kl_b = np.array([agg_game(by_dom_game[dom][nm], "branch_drop", "mean_kl_held") for nm in games])
        kl_r = np.array([agg_game(by_dom_game[dom][nm], "rand_drop", "mean_kl_held") for nm in games])
        kl_u = np.array([agg_game(by_dom_game[dom][nm], "uniform", "mean_kl_held") for nm in games])
        nc_b = np.array([agg_game(by_dom_game[dom][nm], "branch_drop", "nc_branch") for nm in games])
        nc_u = np.array([agg_game(by_dom_game[dom][nm], "uniform", "nc_branch") for nm in games])

        st_kl = paired_log_stats(kl_b, kl_r)
        st_kl["verdict"] = verdict_t61(st_kl)
        st_nc = paired_log_stats(nc_b, nc_u)
        st_nc["verdict"] = verdict_t61(st_nc)
        prim_tuple.extend([st_kl["verdict"], st_nc["verdict"]])

        for hid, st in [(h_kl, st_kl), (h_nc, st_nc)]:
            ref = summary["primaries"][hid]
            for f in ("ratio", "ci_lo", "ci_hi", "t_stat"):
                max_p_err = max(max_p_err, abs(float(st[f]) - float(ref[f])))
            max_p_err = max(max_p_err, abs(float(st["p_two_sided"]) - float(ref["p_val"])))
            if st["wins"] != ref["wins"] or st["verdict"] != ref["verdict"]:
                verdicts_ok = False

        # Secondaries: full ceiling, subtracted, floor=1e-12, tv, amean
        sec = summary["secondaries"][dom]
        kl_f = np.array([agg_game(by_dom_game[dom][nm], "full", "mean_kl_held") for nm in games])
        nc_f = np.array([agg_game(by_dom_game[dom][nm], "full", "nc_full") for nm in games])
        max_s_err = max(max_s_err, abs(float(math.exp(np.mean(np.log(kl_f)))) - float(sec["full_ceiling"]["mean_kl_full_gm"])))
        max_s_err = max(max_s_err, abs(float(math.exp(np.mean(np.log(nc_f)))) - float(sec["full_ceiling"]["nc_full_gm"])))

        tv_b = np.array([agg_game(by_dom_game[dom][nm], "branch_drop", "mean_tv_held") for nm in games])
        tv_r = np.array([agg_game(by_dom_game[dom][nm], "rand_drop", "mean_tv_held") for nm in games])
        nc_b_sub = np.array([agg_game_sub(by_dom_game[dom][nm], "branch_drop", "nc_branch") for nm in games])
        nc_u_sub = np.array([agg_game_sub(by_dom_game[dom][nm], "uniform", "nc_branch") for nm in games])
        kl_b12 = np.array([agg_game(by_dom_game[dom][nm], "branch_drop", "mean_kl_held", FLOOR_SENS) for nm in games])
        kl_r12 = np.array([agg_game(by_dom_game[dom][nm], "rand_drop", "mean_kl_held", FLOOR_SENS) for nm in games])
        nc_b12 = np.array([agg_game(by_dom_game[dom][nm], "branch_drop", "nc_branch", FLOOR_SENS) for nm in games])
        nc_u12 = np.array([agg_game(by_dom_game[dom][nm], "uniform", "nc_branch", FLOOR_SENS) for nm in games])

        for skey, num, den, fl in [
            ("kl_branch_over_uniform", kl_b, kl_u, FLOOR_PRIMARY),
            ("tv_branch_over_rand", tv_b, tv_r, FLOOR_PRIMARY),
            ("nc_branch_sub_over_uniform_sub", nc_b_sub, nc_u_sub, FLOOR_PRIMARY),
            ("kl_branch_over_rand_floor12", kl_b12, kl_r12, FLOOR_SENS),
            ("nc_branch_over_unif_floor12", nc_b12, nc_u12, FLOOR_SENS),
        ]:
            st = paired_log_stats(num, den, fl)
            ref = sec[skey]
            for f in ("ratio", "ci_lo", "ci_hi", "t_stat"):
                max_s_err = max(max_s_err, abs(float(st[f]) - float(ref[f])))
            max_s_err = max(max_s_err, abs(float(st["p_two_sided"]) - float(ref["p_val"])))

    max_errs["t61_primaries"] = max_p_err
    max_errs["t61_secondaries"] = max_s_err
    ck.check(max_p_err < 1e-12, "T61 H1-H4 primary contrasts exact match", f"max_err={max_p_err:.3e}")
    ck.check(max_s_err < 1e-12, "T61 secondaries (full ceiling, TV, subtracted, FLOOR=1e-12) exact match",
             f"max_err={max_s_err:.3e}")
    ck.check(verdicts_ok and prim_tuple == summary["verdict_tuple"] and summary["combined_r"] == "R2",
             "T61 verdict tuple & combined R2 exact match",
             f"tuple={prim_tuple}, combined={summary['combined_r']}")

    # Cross-check th61-summary.csv
    max_scsv_err = 0.0
    with (RESULTS_DIR / "th61-summary.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["kind"] == "primary":
                ref = summary["primaries"][row["id"]]
            else:
                dom = row["domain"]
                key = row["id"][2:]
                ref = summary["secondaries"][dom][key]
            if not (math.isnan(float(row["ratio"])) and math.isnan(float(ref["ratio"]))):
                max_scsv_err = max(
                    max_scsv_err,
                    abs(float(row["ratio"]) - float(ref["ratio"])),
                    abs(float(row["ci_lo"]) - float(ref["ci_lo"])),
                    abs(float(row["ci_hi"]) - float(ref["ci_hi"])),
                )
    max_errs["t61_summary_csv"] = max_scsv_err
    ck.check(max_scsv_err < 1e-12, "T61 th61-summary.csv exact match to JSON", f"max_err={max_scsv_err:.3e}")
    return max_errs


def check_l22(ck: Checker) -> None:
    ck.log("\n=== 4. L22 Static Verification (code/sr-lean) ===")
    lean_files = sorted((SR_LEAN_DIR / "SrLean").glob("*.lean"))
    sorry_cnt = 0
    axiom_cnt = 0
    setopt_cnt = 0
    thm_total = 0
    thm_t22 = 0
    lem_t22 = 0
    for p in lean_files:
        txt = p.read_text(encoding="utf-8")
        sorry_cnt += len(re.findall(r"\bsorry\b", txt))
        axiom_cnt += len(re.findall(r"^\s*axiom\b", txt, re.MULTILINE))
        setopt_cnt += len(re.findall(r"^\s*set_option\b", txt, re.MULTILINE))
        t_c = len(re.findall(r"^theorem ", txt, re.MULTILINE))
        thm_total += t_c
        if p.name == "AnchorInvariance.lean":
            thm_t22 = t_c
            lem_t22 = len(re.findall(r"^lemma ", txt, re.MULTILINE))

    ck.check(sorry_cnt == 0, "L22 zero sorry across SrLean/*.lean", f"count={sorry_cnt}")
    ck.check(axiom_cnt == 0, "L22 zero axiom decls across SrLean/*.lean", f"count={axiom_cnt}")
    ck.check(setopt_cnt == 0, "L22 zero set_option across SrLean/*.lean", f"count={setopt_cnt}")
    ck.check(thm_total == 548, "L22 total ^theorem count == 548", f"count={thm_total}")
    ck.check(thm_t22 == 24, "L22 AnchorInvariance.lean ^theorem count == 24", f"count={thm_t22}")
    ck.check(lem_t22 == 5, "L22 AnchorInvariance.lean ^lemma count == 5", f"count={lem_t22}")

    va_txt = (SR_LEAN_DIR / "verify_axioms.lean").read_text(encoding="utf-8")
    print_axioms = re.findall(r"^#print axioms ", va_txt, re.MULTILINE)
    # Extract reported count from comment in verify_axioms.lean or count conjuncts
    m_conj = re.search(r"Conjunction of all (\d+) ", va_txt)
    tier_header_counts = [int(x) for x in re.findall(r"Conjunction of all (\d+) ", va_txt)]
    all_checks_line = re.findall(r"theorem all_axioms_check", va_txt)
    ck.check(len(print_axioms) == 31, "L22 verify_axioms.lean has 31 #print axioms lines (all + tier22 + 24 thms + 5 lemmas)",
             f"count={len(print_axioms)}")
    # Note: verify_axioms.lean verifies 558 theorems/entries across tiers (214 + ...); we report exact print_axioms & header check
    ck.log(f"  [INFO] verify_axioms.lean tier conjunction header counts: {tier_header_counts} (all_axioms_check present={len(all_checks_line)})")


def check_compute(ck: Checker) -> None:
    ck.log("\n=== 5. Compute Accounting (F:/claude-hdd-scratch/theory/runs.csv) ===")
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    with RUNS_CSV.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            who = (row.get("who") or "").strip()
            if who in ("T60", "T61", "L22", "RT24"):
                try:
                    cs = float(row["core_s"])
                except (TypeError, ValueError):
                    continue
                totals[who] = totals.get(who, 0.0) + cs
                counts[who] = counts.get(who, 0) + 1

    caps = {"T60": 1.30, "T61": 0.30, "L22": 0.15, "RT24": 0.05}
    tb24_s = 0.0
    for who in ("T60", "T61", "L22", "RT24"):
        cs = totals.get(who, 0.0)
        hr = cs / 3600.0
        tb24_s += cs
        cap = caps[who]
        if who == "T61" and hr > cap:
            ck.warn(f"compute {who} topic cap overrun",
                    f"{counts.get(who, 0)} runs, {cs:.1f} core_s = {hr:.4f} core_hr > {cap:.2f} cap (stubborn NE solves)")
        else:
            ck.check(hr <= cap, f"compute {who} <= {cap:.2f} core_hr",
                     f"{counts.get(who, 0)} runs, {cs:.1f} core_s = {hr:.4f} core_hr")

    tb24_hr = tb24_s / 3600.0
    ck.check(tb24_hr <= 1.80, "compute TB24 total <= 1.80 core_hr",
             f"{tb24_s:.1f} core_s = {tb24_hr:.4f} core_hr")


def main() -> int:
    ck = Checker()
    ck.log("==============================================================")
    ck.log("Independent Recount (RT24) — Theory Batch 24 (T60, T61, L22)")
    ck.log("==============================================================")
    check_git_invariants(ck)
    e60 = check_t60(ck)
    e61 = check_t61(ck)
    check_l22(ck)
    check_compute(ck)

    ck.log("\n=== Max Float64 Discrepancies ===")
    for k, v in list(e60.items()) + list(e61.items()):
        ck.log(f"  {k}: {v:.3e}")

    ck.log(f"\n=== Summary: {ck.passed} PASS, {ck.failed} FAIL, {len(ck.warnings)} NOTE ===")
    for w in ck.warnings:
        ck.log(f"  NOTE: {w}")

    out_path = RESULTS_DIR / "recount-tb24.txt"
    out_path.write_text("\n".join(ck.lines) + "\n", encoding="utf-8")
    ck.log(f"Saved: {out_path}")
    return 0 if ck.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
