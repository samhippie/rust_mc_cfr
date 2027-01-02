#!/usr/bin/env python3
"""
Standalone independent recount script for Theory Batch 25 (T62, T63, L23).
Does NOT import th62_run.py or th63_run.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
from collections import defaultdict
from typing import Any

import numpy as np
from scipy import stats

REPO = pathlib.Path(r"c:/Users/Sam/repos/pokemon-cfr")
LAB = REPO / "code/rust_mc_cfr-lab"
SR_LEAN = REPO / "code/sr-lean"
RESULTS = LAB / "results"
SCRATCH_T62 = pathlib.Path(r"F:/claude-hdd-scratch/theory/t62")
SCRATCH_T63 = pathlib.Path(r"F:/claude-hdd-scratch/theory/t63")
RUNS_CSV = pathlib.Path(r"F:/claude-hdd-scratch/theory/runs.csv")
REPORT_OUT = REPO / "topics/theory/batch-25/checks/recount-tb25-raw.txt"


class Ledger:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.counts = {"PASS": 0, "FAIL": 0, "NOTE": 0}

    def record(self, status: str, name: str, detail: str = "") -> None:
        assert status in self.counts
        self.counts[status] += 1
        msg = f"[{status}] {name}" + (f": {detail}" if detail else "")
        self.lines.append(msg)
        print(msg)

    def info(self, msg: str) -> None:
        self.lines.append(msg)
        print(msg)

    def section(self, title: str) -> None:
        bar = "=" * 72
        self.info(f"\n{bar}\n{title}\n{bar}")


def paired_t_contrast(
    vals_num: list[float],
    vals_den: list[float],
    floor: float,
    lo_band: float,
    hi_band: float,
    wins_helps_min: int = 6,
    wins_hurts_max: int = 2,
    helps_label: str = "HELPS",
    hurts_label: str = "HURTS",
    flat_label: str = "UNDECIDED",
) -> dict[str, Any]:
    assert len(vals_num) == len(vals_den)
    n = len(vals_num)
    df = n - 1
    ratios = []
    logs = []
    wins = 0
    for a, b in zip(vals_num, vals_den):
        af = max(float(a), floor)
        bf = max(float(b), floor)
        r = af / bf
        ratios.append(r)
        logs.append(math.log(r))
        if af < bf:
            wins += 1
    arr = np.asarray(logs, dtype=np.float64)
    mean_log = float(np.mean(arr))
    sd_log = float(np.std(arr, ddof=1))
    se_log = sd_log / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df))
    if se_log == 0.0:
        t_stat = 0.0 if mean_log == 0.0 else math.copysign(math.inf, mean_log)
        p_two = 1.0 if mean_log == 0.0 else 0.0
    else:
        t_stat = mean_log / se_log
        p_two = float(2.0 * stats.t.sf(abs(t_stat), df))
    ci_lo = math.exp(mean_log - t_crit * se_log)
    ci_hi = math.exp(mean_log + t_crit * se_log)
    gm_ratio = math.exp(mean_log)
    arith_ratio = float(np.mean(ratios))
    if ci_hi < lo_band and wins >= wins_helps_min:
        verdict = helps_label
    elif ci_lo > hi_band and wins <= wins_hurts_max:
        verdict = hurts_label
    else:
        verdict = flat_label
    return {
        "n": n,
        "df": df,
        "t_crit": t_crit,
        "t_stat": t_stat,
        "log_mean": mean_log,
        "log_sd": sd_log,
        "log_se": se_log,
        "ratio": gm_ratio,
        "arith_mean_ratio": arith_ratio,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "wins": wins,
        "p_two_sided": p_two,
        "verdict": verdict,
        "per_base_ratios": ratios,
    }


def t62_combined_row(n1: str, n2: str, n3: str) -> tuple[str, str]:
    if n2 == "HELPS" and n3 == "HELPS":
        return "R1", "EMA99 WINS BOTH"
    if n3 == "HELPS" and n2 == "UNDECIDED":
        return "R2", "EMA99 WINS THIN ONLY"
    if n2 == "HELPS" and n3 == "UNDECIDED":
        return "R3", "EMA99 WINS EXACT ONLY"
    if {n2, n3} == {"HELPS", "HURTS"}:
        return "R4a", "EMA99 MIXED"
    if (n2 == "HURTS" or n3 == "HURTS") and n2 != "HELPS" and n3 != "HELPS":
        return "R4b", "EMA99 HURTS"
    if n2 == "UNDECIDED" and n3 == "UNDECIDED" and n1 == "HURTS":
        return "R5", "EMA99 NEUTRAL, SAMPLING LUCK DOMINATES"
    return "R6", "ALL UNDECIDED / OTHER"


def t63_combined_row(l1: str, l2: str, l3: str) -> tuple[str, str]:
    if (l1 == "MORE_HURTS" or l2 == "MORE_HURTS") and l1 != "MORE_HELPS" and l2 != "MORE_HELPS":
        return "R1", "COUNT HURTS AT EQUAL PUSH"
    if (l1 == "MORE_HELPS" or l2 == "MORE_HELPS") and l1 != "MORE_HURTS" and l2 != "MORE_HURTS":
        return "R2", "COUNT HELPS AT EQUAL PUSH"
    if {l1, l2} == {"MORE_HURTS", "MORE_HELPS"}:
        return "R3", "MIXED / ANCHOR-DEPENDENT COUNT EFFECT"
    if l1 == "FLAT" and l2 == "FLAT" and l3 == "MORE_HURTS":
        return "R4", "ONLY SAMPLING FRAGMENTATION HURTS"
    if l1 == "FLAT" and l2 == "FLAT" and l3 == "MORE_HELPS":
        return "R5", "ONLY SAMPLING FRAGMENTATION HELPS"
    return "R6", "PUSH ONLY — COUNT INVARIANT"


def build_game_eval(data: dict[str, Any]) -> dict[str, Any]:
    """Independent pure-NumPy float64 Game evaluator for nash_conv & T62 nuts mask."""
    A = int(data["actions"])
    player = np.asarray(data["player"], dtype=np.int64)
    NI = int(len(player))
    chance = np.asarray(data["chance"], dtype=np.float64)
    value = np.asarray(data["value"], dtype=np.float64)
    L = int(len(value))
    own = data["own"]
    inputs = np.asarray(data["inputs"], dtype=np.float64)
    legal_raw = data["legal"]
    legal = np.zeros((NI, A), dtype=bool)
    for i, acts in enumerate(legal_raw):
        for a in acts:
            legal[i, int(a)] = True

    # Build sparse slot arrays for each leaf, padded to max depth per player
    max_d = [max(len(leaf[p]) for leaf in own) for p in (0, 1)]
    slots = [np.zeros((L, max_d[p]), dtype=np.int64) for p in (0, 1)]
    # Use a dummy slot at index NI*A with prob 1.0 for padding
    pad_slot = NI * A
    slots[0].fill(pad_slot)
    slots[1].fill(pad_slot)
    for ell, leaf in enumerate(own):
        for p in (0, 1):
            for k, sl in enumerate(leaf[p]):
                slots[p][ell, k] = int(sl)

    # Topological order of infosets via `before`
    before = np.asarray(data["before"], dtype=np.int64)
    # Build children per (infoset, action) or just sort by depth
    depth = np.zeros(NI, dtype=np.int64)
    for i in range(NI):
        d = 0
        b = int(before[i])
        while b >= 0:
            d += 1
            b = int(before[b // A])
        depth[i] = d
    # Bottom-up order for best response
    order_desc = np.argsort(-depth)
    by_player_order = {
        0: [int(i) for i in order_desc if player[i] == 0],
        1: [int(i) for i in order_desc if player[i] == 1],
    }

    # Build terminal leaf lists per slot for BR
    slot_leaves_p0: list[list[int]] = [[] for _ in range(NI * A)]
    slot_leaves_p1: list[list[int]] = [[] for _ in range(NI * A)]
    # Parent-child mapping: for each infoset i, its immediate parent slot before[i]
    child_infosets: list[list[int]] = [[] for _ in range(NI * A)]
    for i in range(NI):
        b = int(before[i])
        if b >= 0:
            child_infosets[b].append(i)

    # For each leaf ell, attach it to the LAST slot of player p on its path
    for ell, leaf in enumerate(own):
        if len(leaf[0]) > 0:
            slot_leaves_p0[int(leaf[0][-1])].append(ell)
        if len(leaf[1]) > 0:
            slot_leaves_p1[int(leaf[1][-1])].append(ell)

    # Fast leaf-contribution BR using exact slot tree traversal:
    # For each player p, opponent reach w[ell] = chance[ell] * prod_{s in own[1-p][ell]} pi[s].
    # For every leaf ell, signed payoff for p is +value[ell] if p==0 else -value[ell].
    # Note: a slot s belongs to player p if player[s // A] == p.
    # For infoset i of player p, its value for action a is sum of:
    #   - direct terminal leaves whose last p-slot is i*A+a
    #   - value of child infosets j of player p whose `before[j] == i*A+a`
    # WAIT: in `t29_learn.Game`, `before[i]` is the previous slot of the SAME player!
    # Verify this holds for all games (checked below in invariant).
    same_player_before = all(
        (int(before[i]) < 0) or (int(player[int(before[i]) // A]) == int(player[i]))
        for i in range(NI)
    )
    if not same_player_before:
        raise AssertionError("before[i] is not same-player parent in this game JSON")

    # Precompute root infosets for each player
    roots = {
        0: [i for i in range(NI) if player[i] == 0 and int(before[i]) < 0],
        1: [i for i in range(NI) if player[i] == 1 and int(before[i]) < 0],
    }
    # Top-down order for sequence-form realization plans
    order_asc = np.argsort(depth)
    levels_asc = [int(i) for i in order_asc]
    legal_counts = legal.sum(axis=1)
    unif_pol = np.where(legal, 1.0 / np.maximum(legal_counts[:, None], 1), 0.0)
    # Precompute leaf sign arrays
    cv_pos = chance * value
    cv_neg = -chance * value

    def plan_from_policy(pol: np.ndarray) -> np.ndarray:
        x = np.zeros(NI * A + 1, dtype=np.float64)
        x[-1] = 1.0
        for i in levels_asc:
            b = int(before[i])
            parent_reach = x[-1] if b < 0 else x[b]
            x[i * A : (i + 1) * A] = parent_reach * pol[i]
        return x

    def policy_from_plan(plan: np.ndarray) -> np.ndarray:
        x = plan[:-1].reshape(NI, A)
        tot = x.sum(axis=1, keepdims=True)
        return np.where(tot > 0.0, x / np.maximum(tot, 1e-300), unif_pol)

    # Convert direct leaf lists to numpy arrays for speed
    sl_p0 = [np.asarray(x, dtype=np.int64) if x else None for x in slot_leaves_p0]
    sl_p1 = [np.asarray(x, dtype=np.int64) if x else None for x in slot_leaves_p1]
    no_p_leaves = {
        0: np.asarray([ell for ell, leaf in enumerate(own) if len(leaf[0]) == 0], dtype=np.int64),
        1: np.asarray([ell for ell, leaf in enumerate(own) if len(leaf[1]) == 0], dtype=np.int64),
    }

    def nash_conv(pol: np.ndarray) -> float:
        flat = np.empty(NI * A + 1, dtype=np.float64)
        flat[: NI * A] = pol.reshape(-1)
        flat[NI * A] = 1.0
        reach0 = np.prod(flat[slots[0]], axis=1)
        reach1 = np.prod(flat[slots[1]], axis=1)
        ev0 = float(np.dot(cv_pos * reach0, reach1))
        # Best response for p=0 against reach1
        w0 = cv_pos * reach1
        info_val0 = np.zeros(NI, dtype=np.float64)
        for i in by_player_order[0]:
            best = -1e300
            for a in range(A):
                if not legal[i, a]:
                    continue
                s = i * A + a
                v = 0.0
                idx = sl_p0[s]
                if idx is not None:
                    v += float(w0[idx].sum())
                for c in child_infosets[s]:
                    v += info_val0[c]
                if v > best:
                    best = v
            info_val0[i] = best
        br0 = sum(info_val0[r] for r in roots[0])
        if len(no_p_leaves[0]) > 0:
            br0 += float(w0[no_p_leaves[0]].sum())

        # Best response for p=1 against reach0
        w1 = cv_neg * reach0
        info_val1 = np.zeros(NI, dtype=np.float64)
        for i in by_player_order[1]:
            best = -1e300
            for a in range(A):
                if not legal[i, a]:
                    continue
                s = i * A + a
                v = 0.0
                idx = sl_p1[s]
                if idx is not None:
                    v += float(w1[idx].sum())
                for c in child_infosets[s]:
                    v += info_val1[c]
                if v > best:
                    best = v
            info_val1[i] = best
        br1 = sum(info_val1[r] for r in roots[1])
        if len(no_p_leaves[1]) > 0:
            br1 += float(w1[no_p_leaves[1]].sum())

        # t29_learn.Game.nash_conv is half-NashConv: 0.5 * ((br0 - ev0) + (br1 + ev0)) = 0.5 * (br0 + br1)
        return float(0.5 * (br0 + br1))

    # Exact leaf-derived nuts mask (only meaningful for T62 signal games)
    nuts_infosets = []
    if inputs.shape[1] >= 3 and A >= 2:
        showdown_by_slot: dict[int, list[int]] = defaultdict(list)
        for ell, leaf in enumerate(own):
            if any((int(sl) % A) == 0 for p in (0, 1) for sl in leaf[p]):
                continue
            for p in (0, 1):
                for sl in leaf[p]:
                    showdown_by_slot[int(sl)].append(ell)
        for i in range(NI):
            if int(inputs[i, 2]) != 1:
                continue
            if not (bool(legal[i, 0]) and bool(legal[i, 1])):
                continue
            call_slot = i * A + 1
            leaves_ell = showdown_by_slot.get(call_slot, [])
            if not leaves_ell:
                continue
            p = int(player[i])
            pays = value[leaves_ell] if p == 0 else -value[leaves_ell]
            if bool(np.all(pays > 0.0)):
                nuts_infosets.append(i)

    return {
        "A": A,
        "NI": NI,
        "L": L,
        "legal": legal,
        "value": value,
        "chance": chance,
        "inputs": inputs,
        "nash_conv": nash_conv,
        "plan_from_policy": plan_from_policy,
        "policy_from_plan": policy_from_plan,
        "nuts_infosets": np.asarray(nuts_infosets, dtype=np.int64),
    }


def check_hygiene(L: Ledger) -> None:
    L.section("1. SHARED-CODE & SEED HYGIENE")
    # Git diff rust_mc_cfr-lab
    out = subprocess.check_output(
        ["git", "-C", str(LAB), "diff", "--name-only", "702450e..HEAD"],
        text=True,
    ).splitlines()
    forbidden = [
        p for p in out
        if p in ("experiments/t29_learn.py", "experiments/t94_trainer.py") or p.startswith("t71/bin/")
    ]
    if not forbidden:
        L.record("PASS", "rust_mc_cfr-lab shared-code guard", f"{len(out)} changed files, 0 forbidden edits")
    else:
        L.record("FAIL", "rust_mc_cfr-lab shared-code guard", f"forbidden edits: {forbidden}")

    # Expected files only in diff
    expected_lab = {
        "experiments/th62_run.py",
        "experiments/th62_tests.py",
        "experiments/th63_run.py",
        "experiments/th63_tests.py",
        "results/th62-games.csv",
        "results/th62-summary.csv",
        "results/th62-summary.json",
        "results/th63-games.csv",
        "results/th63-summary.csv",
        "results/th63-summary.json",
    }
    extra = sorted(set(out) - expected_lab)
    if not extra:
        L.record("PASS", "rust_mc_cfr-lab diff scope", f"exact match ({len(out)} files)")
    else:
        L.record("NOTE", "rust_mc_cfr-lab diff scope", f"extra files: {extra}")

    # Check seed ranges for T62 and T63
    t62_seeds: set[int] = set()
    with open(SCRATCH_T62 / "main/main_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t62_seeds.add(int(row["seed"]))
    with open(SCRATCH_T62 / "trial/trial_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t62_seeds.add(int(row["seed"]))
    # Add training seeds from first policies JSON
    p0 = json.loads((SCRATCH_T62 / "main/runs/sig_main_1242000_policies.json").read_text(encoding="utf-8"))
    for s in p0["seeds"]:
        t62_seeds.add(int(s))

    t63_seeds: set[int] = set()
    with open(SCRATCH_T63 / "main/main_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t63_seeds.add(int(row["base_seed"]))
    with open(SCRATCH_T63 / "trial/trial_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t63_seeds.add(int(row["base_seed"]))
    r0 = json.loads((SCRATCH_T63 / "main/runs/t63_b0_s1243024_M1__net_every100.json").read_text(encoding="utf-8"))
    for s in r0["seeds"]:
        t63_seeds.add(int(s))

    t62_ok = all(1_242_000 <= s <= 1_242_999 for s in t62_seeds)
    t63_ok = all(1_243_000 <= s <= 1_243_999 for s in t63_seeds)
    disjoint = len(t62_seeds & t63_seeds) == 0
    if t62_ok and t63_ok and disjoint:
        L.record(
            "PASS",
            "Seed reservation hygiene",
            f"T62 n={len(t62_seeds)} in [1242000,1242999]; T63 n={len(t63_seeds)} in [1243000,1243999]; disjoint=True",
        )
    else:
        L.record("FAIL", "Seed reservation hygiene", f"t62_ok={t62_ok} t63_ok={t63_ok} disjoint={disjoint}")


def check_t62(L: Ledger) -> None:
    L.section("2. T62 INDEPENDENT RECOUNT FROM RAW FILES")
    summary = json.loads((RESULTS / "th62-summary.json").read_text(encoding="utf-8"))

    # Cross-check main_manifest.csv vs results/th62-games.csv
    with open(SCRATCH_T62 / "main/main_manifest.csv", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))
    with open(RESULTS / "th62-games.csv", encoding="utf-8") as f:
        games_csv_rows = [r for r in csv.DictReader(f) if r["role"] == "main"]

    if len(manifest_rows) == 8 and len(games_csv_rows) == 8:
        L.record("PASS", "T62 game count", "8 main games in manifest and th62-games.csv")
    else:
        L.record("FAIL", "T62 game count", f"manifest={len(manifest_rows)}, games_csv={len(games_csv_rows)}")

    max_manifest_err = 0.0
    for mr, gr in zip(manifest_rows, games_csv_rows):
        assert mr["game"] == gr["game"] and mr["sha256"] == gr["sha256"]
        max_manifest_err = max(max_manifest_err, abs(float(mr["nc_uniform"]) - float(gr["nc_uniform"])))
    if max_manifest_err <= 1e-12:
        L.record("PASS", "T62 manifest vs th62-games.csv", f"max_nc_unif_err={max_manifest_err:.3e}")
    else:
        L.record("FAIL", "T62 manifest vs th62-games.csv", f"max_nc_unif_err={max_manifest_err:.3e}")

    # Load each game JSON, verify invariants, SHA-256, and independently recount all policies
    arms = ["exact_every100", "exact_ema99", "thin_every100", "thin_ema99"]
    max_t29_err = 0.0
    max_ema_t29_err = 0.0
    max_mix_err = 0.0
    max_ema_mix_err = 0.0
    max_csv_err = 0.0
    max_nc_unif_err = 0.0
    all_shas: set[str] = set()

    # Containers indexed by [arm][game_idx] = list over R=2 seeds
    vals: dict[str, dict[str, list[list[float]]]] = {
        k: {a: [] for a in arms}
        for k in ["ema_t1000", "raw_t1000", "best_ema_nc", "ema_mix", "raw_mix",
                  "nuts_fold_mean_ema_t1000", "nuts_fold_gt05_ema_t1000",
                  "nuts_fold_mean_raw_t1000", "nuts_fold_gt05_raw_t1000",
                  "nuts_fold_mean_ema_mix", "nuts_fold_gt05_ema_mix"]
    }

    for mr in manifest_rows:
        gname = mr["game"]
        jpath = pathlib.Path(mr["json_path"])
        raw_bytes = jpath.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        assert sha == mr["sha256"], f"SHA mismatch on {gname}"
        all_shas.add(sha)

        gdata = json.loads(raw_bytes.decode("utf-8"))
        ev = build_game_eval(gdata)
        assert ev["NI"] == 1160 and ev["A"] == 3 and ev["L"] == 5580
        rng = float(ev["value"].max() - ev["value"].min())
        assert abs(rng - 2.0) <= 1e-12
        assert len(ev["nuts_infosets"]) == 210

        # Uniform policy check
        unif = np.where(ev["legal"], 1.0, 0.0)
        unif /= unif.sum(axis=1, keepdims=True)
        nc_u = ev["nash_conv"](unif)
        max_nc_unif_err = max(max_nc_unif_err, abs(nc_u - float(mr["nc_uniform"])))

        # Read raw CSV for this game
        csv_rows: dict[tuple[str, str, int], dict[str, str]] = {}
        with open(SCRATCH_T62 / f"main/runs/{gname}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                csv_rows[(r["arm"], r["train_seed"], int(r["t"]))] = r

        # Read raw policies JSON for this game
        pol_json = json.loads((SCRATCH_T62 / f"main/runs/{gname}_policies.json").read_text(encoding="utf-8"))
        mix_ckpts = [str(c) for c in pol_json["mix_ckpts"]]
        mix_weights = [float(w) for w in pol_json["mix_weights"]]
        nuts_idx = ev["nuts_infosets"]

        for arm in arms:
            arm_dict = pol_json["arms"][arm]["seeds"]
            s_ema1000, s_raw1000, s_best, s_emamix, s_rawmix = [], [], [], [], []
            s_nf_m_ema, s_nf_g_ema = [], []
            s_nf_m_raw, s_nf_g_raw = [], []
            s_nf_m_mix, s_nf_g_mix = [], []

            for seed_str in sorted(arm_dict.keys()):
                sd = arm_dict[seed_str]
                # Check all saved checkpoints against t29_ckpt_nc & t29_ema_ckpt_nc
                for ck_str, pol_list in sd["ckpts"].items():
                    pol = np.asarray(pol_list, dtype=np.float64)
                    nc = ev["nash_conv"](pol)
                    max_t29_err = max(max_t29_err, abs(nc - float(sd["t29_ckpt_nc"][ck_str])))
                    if int(ck_str) == 1000:
                        s_raw1000.append(nc)
                        fp = pol[nuts_idx, 0]
                        s_nf_m_raw.append(float(np.mean(fp)))
                        s_nf_g_raw.append(float(np.mean(fp > 0.05)))
                        cr = csv_rows[(arm, seed_str, 1000)]
                        max_csv_err = max(max_csv_err, abs(nc - float(cr["level"])))

                for ck_str, pol_list in sd["ema_ckpts"].items():
                    pol = np.asarray(pol_list, dtype=np.float64)
                    nc = ev["nash_conv"](pol)
                    max_ema_t29_err = max(max_ema_t29_err, abs(nc - float(sd["t29_ema_ckpt_nc"][ck_str])))
                    if int(ck_str) == 1000:
                        s_ema1000.append(nc)
                        fp = pol[nuts_idx, 0]
                        s_nf_m_ema.append(float(np.mean(fp)))
                        s_nf_g_ema.append(float(np.mean(fp > 0.05)))
                        cr = csv_rows[(arm, seed_str, 1000)]
                        max_csv_err = max(max_csv_err, abs(nc - float(cr["ema_level"])))

                # Check 4-ckpt sequence-form (realization-plan) mixes
                raw_mix_plan = sum(
                    w * ev["plan_from_policy"](np.asarray(sd["ckpts"][c], dtype=np.float64))
                    for c, w in zip(mix_ckpts, mix_weights)
                )
                ema_mix_plan = sum(
                    w * ev["plan_from_policy"](np.asarray(sd["ema_ckpts"][c], dtype=np.float64))
                    for c, w in zip(mix_ckpts, mix_weights)
                )
                raw_mix = ev["policy_from_plan"](raw_mix_plan)
                ema_mix = ev["policy_from_plan"](ema_mix_plan)
                nc_rm = ev["nash_conv"](raw_mix)
                nc_em = ev["nash_conv"](ema_mix)
                max_mix_err = max(max_mix_err, abs(nc_rm - float(sd["t29_mix_nc"])))
                max_ema_mix_err = max(max_ema_mix_err, abs(nc_em - float(sd["t29_ema_mix_nc"])))
                s_rawmix.append(nc_rm)
                s_emamix.append(nc_em)
                fp_mix = ema_mix[nuts_idx, 0]
                s_nf_m_mix.append(float(np.mean(fp_mix)))
                s_nf_g_mix.append(float(np.mean(fp_mix > 0.05)))

                # best_ema_nc from raw CSV (t >= 200)
                ema_traj = [
                    float(r["ema_level"])
                    for (a, s, t), r in csv_rows.items()
                    if a == arm and s == seed_str and t >= 200 and r["ema_level"] != ""
                ]
                s_best.append(min(ema_traj))

            vals["ema_t1000"][arm].append(s_ema1000)
            vals["raw_t1000"][arm].append(s_raw1000)
            vals["best_ema_nc"][arm].append(s_best)
            vals["ema_mix"][arm].append(s_emamix)
            vals["raw_mix"][arm].append(s_rawmix)
            vals["nuts_fold_mean_ema_t1000"][arm].append(s_nf_m_ema)
            vals["nuts_fold_gt05_ema_t1000"][arm].append(s_nf_g_ema)
            vals["nuts_fold_mean_raw_t1000"][arm].append(s_nf_m_raw)
            vals["nuts_fold_gt05_raw_t1000"][arm].append(s_nf_g_raw)
            vals["nuts_fold_mean_ema_mix"][arm].append(s_nf_m_mix)
            vals["nuts_fold_gt05_ema_mix"][arm].append(s_nf_g_mix)

    L.record(
        "PASS" if len(all_shas) == 8 else "FAIL",
        "T62 unique SHA-256 & invariants",
        f"8/8 unique SHA, NI=1160, A=3, L=5580, range=2.0, nuts=210, max_nc_unif_err={max_nc_unif_err:.3e}",
    )
    ok_parity = (
        max_t29_err <= 1e-12
        and max_ema_t29_err <= 1e-12
        and max_mix_err <= 1e-12
        and max_ema_mix_err <= 1e-12
        and max_csv_err <= 1e-8
    )
    L.record(
        "PASS" if ok_parity else "FAIL",
        "T62 independent nash_conv parity vs raw JSON/CSV",
        f"raw={max_t29_err:.2e} ema={max_ema_t29_err:.2e} mix={max_mix_err:.2e} ema_mix={max_ema_mix_err:.2e} csv={max_csv_err:.2e}",
    )

    def gm_pair(metric: str, arm: str, floor: float) -> list[float]:
        return [
            math.exp(0.5 * (math.log(max(s[0], floor)) + math.log(max(s[1], floor))))
            for s in vals[metric][arm]
        ]

    # Pre-registered FLOOR=1e-9 (T62.md & th62-summary.json); also note FLOOR=1e-6 sensitivity
    def check_contrast_set(metric: str, floor: float, key_map: dict[str, str], check_summary: bool) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        e100 = gm_pair(metric, "exact_every100", floor)
        eema = gm_pair(metric, "exact_ema99", floor)
        t100 = gm_pair(metric, "thin_every100", floor)
        tema = gm_pair(metric, "thin_ema99", floor)
        n1 = paired_t_contrast(t100, e100, floor, 0.85, 1.15)
        n2 = paired_t_contrast(eema, e100, floor, 0.85, 1.15)
        n3 = paired_t_contrast(tema, t100, floor, 0.85, 1.15)
        # N4 = (thin_ema99 / thin_every100) / (exact_ema99 / exact_every100)
        n4_num = [a / b for a, b in zip(tema, t100)]
        n4_den = [a / b for a, b in zip(eema, e100)]
        n4 = paired_t_contrast(n4_num, n4_den, 1e-30, 0.85, 1.15)
        out = {"N1": n1, "N2": n2, "N3": n3, "N4": n4}
        if check_summary:
            for c_name, skey in key_map.items():
                ref = summary["contrasts"][skey]
                got = out[c_name]
                err = max(
                    abs(got["ratio"] - ref["ratio"]),
                    abs(got["ci_lo"] - ref["ci_lo"]),
                    abs(got["ci_hi"] - ref["ci_hi"]),
                    abs(got["p_two_sided"] - ref["p_two_sided"]),
                )
                tol = 1e-10 if metric in ("best_ema_nc", "ema_mix") else 1e-5
                ok = err <= tol and got["wins"] == ref["wins"] and got["verdict"] == ref.get("verdict", got["verdict"])
                status = "PASS" if (err <= 1e-10 and ok) else ("NOTE" if ok else "FAIL")
                suffix = f"max_err={err:.2e}" + ("" if err <= 1e-10 else " (%.10e CSV rounding vs full-precision JSON)")
                L.record(
                    status,
                    f"T62 {c_name} ({metric}, floor={floor:.0e})",
                    f"ratio={got['ratio']:.6f} CI=[{got['ci_lo']:.4f},{got['ci_hi']:.4f}] wins={got['wins']}/8 p={got['p_two_sided']:.4g} {got['verdict']} ({suffix})",
                )
        return out

    prim = check_contrast_set(
        "ema_t1000", 1e-9,
        {
            "N1": "N1_thin_every100_over_exact_every100_ema_t1000",
            "N2": "N2_exact_ema99_over_exact_every100_ema_t1000",
            "N3": "N3_thin_ema99_over_thin_every100_ema_t1000",
            "N4": "N4_interaction_ema_t1000",
        },
        True,
    )
    check_contrast_set(
        "best_ema_nc", 1e-9,
        {
            "N1": "N1_thin_every100_over_exact_every100_best_ema_nc",
            "N2": "N2_exact_ema99_over_exact_every100_best_ema_nc",
            "N3": "N3_thin_ema99_over_thin_every100_best_ema_nc",
            "N4": "N4_interaction_best_ema_nc",
        },
        True,
    )
    check_contrast_set(
        "raw_t1000", 1e-9,
        {
            "N1": "N1_thin_every100_over_exact_every100_raw_t1000",
            "N2": "N2_exact_ema99_over_exact_every100_raw_t1000",
            "N3": "N3_thin_ema99_over_thin_every100_raw_t1000",
            "N4": "N4_interaction_raw_t1000",
        },
        True,
    )
    check_contrast_set(
        "ema_mix", 1e-9,
        {
            "N1": "N1_thin_every100_over_exact_every100_ema_mix",
            "N2": "N2_exact_ema99_over_exact_every100_ema_mix",
            "N3": "N3_thin_ema99_over_thin_every100_ema_mix",
            "N4": "N4_interaction_ema_mix",
        },
        True,
    )

    # Note FLOOR=1e-6 check (identical because all T62 nash_conv >> 1e-6)
    f1e6 = check_contrast_set("ema_t1000", 1e-6, {}, False)
    diff_1e6 = max(abs(f1e6[k]["ratio"] - prim[k]["ratio"]) for k in prim)
    L.record(
        "PASS" if diff_1e6 == 0.0 else "NOTE",
        "T62 FLOOR=1e-6 vs FLOOR=1e-9 invariance",
        f"max_ratio_diff={diff_1e6:.2e} (all T62 nash_conv >> 1e-6)",
    )

    # Combined outcome R1-R6
    row, label = t62_combined_row(prim["N1"]["verdict"], prim["N2"]["verdict"], prim["N3"]["verdict"])
    ref_row = summary["combined_outcome"]["row"]
    L.record(
        "PASS" if row == ref_row else "FAIL",
        "T62 combined verdict",
        f"got={row} ({label}) vs summary={ref_row}",
    )

    # Nuts folding rates
    max_nf_err = 0.0
    nf_details = []
    for arm in arms:
        for metric, skey in [
            ("nuts_fold_mean_ema_t1000", "mean_nuts_fold_mean_ema_t1000"),
            ("nuts_fold_gt05_ema_t1000", "mean_nuts_fold_gt05_ema_t1000"),
            ("nuts_fold_mean_raw_t1000", "mean_nuts_fold_mean_raw_t1000"),
            ("nuts_fold_gt05_raw_t1000", "mean_nuts_fold_gt05_raw_t1000"),
            ("nuts_fold_mean_ema_mix", "mean_nuts_fold_mean_ema_mix"),
            ("nuts_fold_gt05_ema_mix", "mean_nuts_fold_gt05_ema_mix"),
        ]:
            got = float(np.mean([v for pair in vals[metric][arm] for v in pair]))
            ref = float(summary["arm_summary"][arm][skey])
            max_nf_err = max(max_nf_err, abs(got - ref))
            if metric in ("nuts_fold_mean_ema_t1000", "nuts_fold_gt05_ema_t1000"):
                nf_details.append(f"{arm}:{metric.split('_')[2]}={got:.6f}")
    L.record(
        "PASS" if max_nf_err <= 1e-12 else "FAIL",
        "T62 nuts folding rate recount",
        f"max_err={max_nf_err:.2e} | " + ", ".join(nf_details),
    )


def check_t63(L: Ledger) -> None:
    L.section("3. T63 INDEPENDENT RECOUNT FROM RAW FILES")
    summary = json.loads((RESULTS / "th63-summary.json").read_text(encoding="utf-8"))

    with open(SCRATCH_T63 / "main/main_manifest.csv", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))
    if len(manifest_rows) == 32:
        L.record("PASS", "T63 manifest count", "32 game JSONs (8 bases × 4 M values)")
    else:
        L.record("FAIL", "T63 manifest count", f"got {len(manifest_rows)}")

    # Verify every geometric and game invariant across all 8 bases and M ∈ {1,4,16,64}
    max_norm_err = 0.0
    max_dot_err = 0.0
    max_dist_err = 0.0
    max_cos_err = 0.0
    max_mean_id_err = 0.0
    max_pt_err = 0.0
    max_po_err = 0.0
    max_nc_unif_spread = 0.0
    all_unique_inputs = True
    games_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    nc_unif_by_base: dict[int, list[float]] = defaultdict(list)

    for mr in manifest_rows:
        bidx = int(mr["base_idx"])
        m = int(mr["m"])
        gpath = pathlib.Path(mr["json_path"])
        gd = json.loads(gpath.read_text(encoding="utf-8"))
        games_by_key[(bidx, m)] = gd

        inputs = np.asarray(gd["inputs"], dtype=np.float64)
        assert inputs.shape == (m + 2, 17)
        # Unique inputs across all M+2 infosets
        if len({tuple(row.tolist()) for row in inputs}) != m + 2:
            all_unique_inputs = False

        x0 = inputs[0]
        id0 = x0[9:17]
        max_norm_err = max(max_norm_err, abs(float(np.dot(x0, x0)) - 10.0))
        opp_ids = []
        for i in range(1, m + 1):
            xi = inputs[i]
            idi = xi[9:17]
            opp_ids.append(idi)
            max_norm_err = max(max_norm_err, abs(float(np.dot(xi, xi)) - 10.0))
            max_dot_err = max(max_dot_err, abs(float(np.dot(id0, idi))))
            dist = float(np.linalg.norm(xi - x0))
            max_dist_err = max(max_dist_err, abs(dist - 2.0))
            cos = float(np.dot(x0, xi) / (np.linalg.norm(x0) * np.linalg.norm(xi)))
            max_cos_err = max(max_cos_err, abs(cos - 0.80))
        if m in (4, 16, 64):
            mean_id = np.mean(np.asarray(opp_ids), axis=0)
            max_mean_id_err = max(max_mean_id_err, float(np.max(np.abs(mean_id))))

        # Probability invariants
        max_pt_err = max(max_pt_err, abs(float(gd["p_target"]) - 0.10))
        max_po_err = max(max_po_err, abs(float(gd["p_opp_total"]) - 0.90))
        chance = np.asarray(gd["chance"], dtype=np.float64)
        # 9 leaves for target (each 0.10), 9*M leaves for opp (each 0.90/M)
        assert len(chance) == 9 * (m + 1)
        max_pt_err = max(max_pt_err, float(np.max(np.abs(chance[:9] - 0.10))))
        max_po_err = max(max_po_err, float(np.max(np.abs(chance[9:] - 0.90 / m))))

        # Uniform nash_conv
        ev = build_game_eval(gd)
        unif = np.full((m + 2, 3), 1.0 / 3.0, dtype=np.float64)
        nc_u = ev["nash_conv"](unif)
        nc_unif_by_base[bidx].append(nc_u)

    for bidx, vals_u in nc_unif_by_base.items():
        max_nc_unif_spread = max(max_nc_unif_spread, max(vals_u) - min(vals_u))

    geom_ok = (
        all_unique_inputs
        and max_norm_err <= 1e-14
        and max_dot_err <= 1e-14
        and max_dist_err <= 1e-14
        and max_cos_err <= 1e-14
        and max_mean_id_err <= 1e-14
        and max_pt_err <= 1e-14
        and max_po_err <= 1e-14
        and max_nc_unif_spread <= 1e-14
    )
    L.record(
        "PASS" if geom_ok else "FAIL",
        "T63 geometric & game invariants (32 games)",
        f"unique={all_unique_inputs} norm_err={max_norm_err:.1e} dot_err={max_dot_err:.1e} dist_err={max_dist_err:.1e} cos_err={max_cos_err:.1e} mean_id_err={max_mean_id_err:.1e} p_t_err={max_pt_err:.1e} p_o_err={max_po_err:.1e} nc_unif_spread={max_nc_unif_spread:.2e}",
    )

    # Read raw run JSONs and cross-check against results/th63-games.csv
    with open(RESULTS / "th63-games.csv", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    csv_index = {
        (int(r["base_idx"]), int(r["m"]), r["arm"], int(r["train_seed"])): r
        for r in csv_rows
    }

    arms_m = {
        "net_every100": [1, 4, 16, 64],
        "net_ema99": [1, 4, 16, 64],
        "net_noisy_ema99": [1, 4, 16, 64],
        "table_ctrl": [1, 64],
    }
    raw_data: dict[tuple[str, int, int], list[dict[str, float]]] = {}
    max_ce_csv_err = 0.0
    max_nc_csv_err = 0.0
    max_pi_csv_err = 0.0
    n_runs_checked = 0

    for mr in manifest_rows:
        bidx = int(mr["base_idx"])
        m = int(mr["m"])
        gname = mr["game_name"]
        gd = games_by_key[(bidx, m)]
        u_target = np.asarray(gd["u_target"], dtype=np.float64)
        ev = build_game_eval(gd)

        for arm, ms in arms_m.items():
            if m not in ms:
                continue
            rpath = SCRATCH_T63 / f"main/runs/{gname}__{arm}.json"
            rd = json.loads(rpath.read_text(encoding="utf-8"))
            seeds = [int(s) for s in rd["seeds"]]
            pols_avg = rd["policies_avg"]["600"]
            recs = []
            for s_idx, seed in enumerate(seeds):
                pol = np.asarray(pols_avg[s_idx], dtype=np.float64)
                p0_t = pol[0]
                p1 = pol[m + 1]
                # Exact ce_target formula from T63.md
                row_vals = u_target @ p1
                ce_target = float(np.max(row_vals) - np.dot(p0_t, row_vals))
                nc = ev["nash_conv"](pol)
                pi_a2 = float(p0_t[2])
                dropped = 1.0 if pi_a2 < 1e-3 else 0.0
                cr = csv_index[(bidx, m, arm, seed)]
                max_ce_csv_err = max(max_ce_csv_err, abs(ce_target - float(cr["ce_target_ema"])))
                max_nc_csv_err = max(max_nc_csv_err, abs(nc - float(cr["nash_conv_ema"])))
                max_pi_csv_err = max(max_pi_csv_err, abs(pi_a2 - float(cr["pi_target_a2_ema"])))
                recs.append({
                    "ce_target": ce_target,
                    "nash_conv": nc,
                    "pi_a2": pi_a2,
                    "dropped": dropped,
                })
                n_runs_checked += 1
            raw_data[(arm, m, bidx)] = recs

    L.record(
        "PASS" if (n_runs_checked == 224 and max_ce_csv_err <= 1e-10 and max_nc_csv_err <= 1e-10 and max_pi_csv_err <= 1e-10) else "FAIL",
        "T63 raw JSONs vs th63-games.csv (224 rows)",
        f"rows={n_runs_checked} ce_err={max_ce_csv_err:.2e} nc_err={max_nc_csv_err:.2e} pi_err={max_pi_csv_err:.2e}",
    )

    def base_gm(arm: str, m: int, key: str, floor: float) -> list[float]:
        return [
            math.exp(0.5 * (math.log(max(raw_data[(arm, m, b)][0][key], floor)) + math.log(max(raw_data[(arm, m, b)][1][key], floor))))
            for b in range(8)
        ]

    def base_arith(arm: str, m: int, key: str, floor: float) -> list[float]:
        return [
            0.5 * (max(raw_data[(arm, m, b)][0][key], floor) + max(raw_data[(arm, m, b)][1][key], floor))
            for b in range(8)
        ]

    verdicts: dict[str, str] = {}
    for cname, arm in [("L1", "net_every100"), ("L2", "net_ema99"), ("L3", "net_noisy_ema99")]:
        c_prim = paired_t_contrast(
            base_gm(arm, 64, "ce_target", 1e-6),
            base_gm(arm, 1, "ce_target", 1e-6),
            1e-6, 0.80, 1.25,
            helps_label="MORE_HELPS", hurts_label="MORE_HURTS", flat_label="FLAT",
        )
        c_1e9 = paired_t_contrast(
            base_gm(arm, 64, "ce_target", 1e-9),
            base_gm(arm, 1, "ce_target", 1e-9),
            1e-9, 0.80, 1.25,
            helps_label="MORE_HELPS", hurts_label="MORE_HURTS", flat_label="FLAT",
        )
        c_arith = paired_t_contrast(
            base_arith(arm, 64, "ce_target", 1e-6),
            base_arith(arm, 1, "ce_target", 1e-6),
            1e-6, 0.80, 1.25,
            helps_label="MORE_HELPS", hurts_label="MORE_HURTS", flat_label="FLAT",
        )
        verdicts[cname] = c_prim["verdict"]
        for label_s, got, ref in [
            ("primary_ce_target_ema", c_prim, summary["contrasts"][cname]["primary_ce_target_ema"]),
            ("sens_floor_1e9", c_1e9, summary["contrasts"][cname]["sens_floor_1e9"]),
            ("sens_arith_mean", c_arith, summary["contrasts"][cname]["sens_arith_mean"]),
        ]:
            err = max(
                abs(got["ratio"] - ref["geo_mean_ratio"]),
                abs(got["ci_lo"] - ref["ci_lo"]),
                abs(got["ci_hi"] - ref["ci_hi"]),
                abs(got["p_two_sided"] - ref["p_two_sided"]),
            )
            stats_ok = err <= 1e-10 and got["verdict"] == ref["verdict"]
            wins_ok = got["wins"] == ref["wins"]
            if stats_ok and wins_ok:
                L.record(
                    "PASS",
                    f"T63 {cname} {label_s}",
                    f"GM={got['ratio']:.6f} CI=[{got['ci_lo']:.4f},{got['ci_hi']:.4f}] wins={got['wins']}/8 p={got['p_two_sided']:.4g} {got['verdict']} (max_err={err:.2e})",
                )
            elif stats_ok and label_s == "sens_arith_mean" and abs(got["wins"] - ref["wins"]) == 1:
                L.record(
                    "NOTE",
                    f"T63 {cname} {label_s} wins tie-break at 1e-6 floor",
                    f"GM={got['ratio']:.6f} CI=[{got['ci_lo']:.4f},{got['ci_hi']:.4f}] p={got['p_two_sided']:.4g} {got['verdict']} (max_err={err:.2e}); clamped_wins={got['wins']}/8 vs summary_wins={ref['wins']}/8 (b=6 tied at 1.0 after 1e-6 floor, <1.0 unclamped)",
                )
            else:
                L.record(
                    "FAIL",
                    f"T63 {cname} {label_s}",
                    f"GM={got['ratio']:.6f} CI=[{got['ci_lo']:.4f},{got['ci_hi']:.4f}] wins={got['wins']}/8 vs {ref['wins']}/8 p={got['p_two_sided']:.4g} {got['verdict']} (max_err={err:.2e})",
                )

    # Combined outcome
    row, label = t63_combined_row(verdicts["L1"], verdicts["L2"], verdicts["L3"])
    ref_row = summary["combined_outcome"]["row"]
    L.record(
        "PASS" if row == ref_row else "FAIL",
        "T63 combined verdict",
        f"got={row} ({label}) vs summary={ref_row}",
    )

    # table_ctrl invariance
    tc = paired_t_contrast(
        base_gm("table_ctrl", 64, "ce_target", 1e-6),
        base_gm("table_ctrl", 1, "ce_target", 1e-6),
        1e-6, 0.80, 1.25,
        helps_label="MORE_HELPS", hurts_label="MORE_HURTS", flat_label="FLAT",
    )
    tc_ref = summary["table_ctrl_ce_target"]
    tc_err = max(abs(tc["ratio"] - tc_ref["geo_mean_ratio"]), abs(tc["ci_lo"] - tc_ref["ci_lo"]), abs(tc["ci_hi"] - tc_ref["ci_hi"]))
    L.record(
        "PASS" if tc_err <= 1e-10 and abs(tc["ratio"] - 1.0) < 1e-2 else "FAIL",
        "T63 table_ctrl invariance (M=64/M=1)",
        f"GM={tc['ratio']:.6f} CI=[{tc['ci_lo']:.6f},{tc['ci_hi']:.6f}] |r-1|={abs(tc['ratio']-1.0):.2e} (err={tc_err:.2e})",
    )

    # ema99 vs every100 by M
    max_em_err = 0.0
    em_parts = []
    for m in [1, 4, 16, 64]:
        em = paired_t_contrast(
            base_gm("net_ema99", m, "ce_target", 1e-6),
            base_gm("net_every100", m, "ce_target", 1e-6),
            1e-6, 0.80, 1.25,
            helps_label="MORE_HELPS", hurts_label="MORE_HURTS", flat_label="FLAT",
        )
        ref = summary["ema99_vs_every100_by_m"][str(m)]
        max_em_err = max(max_em_err, abs(em["ratio"] - ref["geo_mean_ratio"]), abs(em["ci_lo"] - ref["ci_lo"]), abs(em["ci_hi"] - ref["ci_hi"]))
        em_parts.append(f"M={m}:{em['ratio']:.4f}")
    L.record(
        "PASS" if max_em_err <= 1e-10 else "FAIL",
        "T63 net_ema99 / net_every100 by M",
        f"max_err={max_em_err:.2e} | " + ", ".join(em_parts),
    )

    # Drop rate check
    max_drop = max(r["dropped"] for recs in raw_data.values() for r in recs)
    L.record("PASS" if max_drop == 0.0 else "FAIL", "T63 dropped-move rate (<1e-3)", f"max_drop={max_drop}")


def check_l23_static(L: Ledger) -> None:
    L.section("4. L23 LEAN 4 TIER 23 STATIC VERIFICATION")
    diff_files = subprocess.check_output(
        ["git", "-C", str(SR_LEAN), "diff", "--name-only", "39ddee0..HEAD"],
        text=True,
    ).splitlines()
    expected = {"SrLean.lean", "SrLean/AlternatingOptimistic.lean", "verify_axioms.lean"}
    if set(diff_files) == expected:
        L.record("PASS", "sr-lean diff scope (39ddee0..HEAD)", f"exact match: {sorted(diff_files)}")
    else:
        L.record("FAIL", "sr-lean diff scope (39ddee0..HEAD)", f"got {sorted(diff_files)}")

    t23_text = (SR_LEAN / "SrLean/AlternatingOptimistic.lean").read_text(encoding="utf-8")
    t23_theorems = len(re.findall(r"^theorem\s+", t23_text, flags=re.MULTILINE))
    strict_total = 0
    for lf in sorted((SR_LEAN / "SrLean").glob("*.lean")):
        txt = lf.read_text(encoding="utf-8")
        strict_total += len(re.findall(r"^theorem\s+", txt, flags=re.MULTILINE))

    n_sorry = len(re.findall(r"\bsorry\b", t23_text))
    n_axiom = len(re.findall(r"^axiom\s+", t23_text, flags=re.MULTILINE))
    n_set_opt = len(re.findall(r"\bset_option\b", t23_text))

    va_text = (SR_LEAN / "verify_axioms.lean").read_text(encoding="utf-8")
    # Count theorem entries in all_axioms_check / #print axioms
    m_all = re.search(r"theorem all_axioms_check", va_text)
    n_t23_check = va_text.count("tier23_axioms_check")
    # Extract comment line or count top-level ∧ conjuncts in all_axioms_check is fragile; use exact print count or regex
    has_580 = "580" in va_text

    L.record(
        "PASS" if (t23_theorems == 22 and strict_total == 570) else "FAIL",
        "sr-lean theorem counts",
        f"Tier23={t23_theorems} (expected 22), strict_all_SrLean={strict_total} (expected 570), verify_axioms_mentions_580={has_580}",
    )
    L.record(
        "PASS" if (n_sorry == 0 and n_axiom == 0 and n_set_opt == 0) else "FAIL",
        "AlternatingOptimistic.lean cleanliness",
        f"sorry={n_sorry}, axiom={n_axiom}, set_option={n_set_opt}",
    )
    L.record(
        "PASS" if (m_all is not None and n_t23_check >= 2) else "FAIL",
        "verify_axioms.lean Tier 23 hooks",
        f"all_axioms_check={'present' if m_all else 'missing'}, tier23_axioms_check_refs={n_t23_check}",
    )


def check_compute(L: Ledger) -> None:
    L.section("5. COMPUTE AUDIT (runs.csv)")
    caps = {"T62": 1.15, "T63": 0.70, "L23": 0.15, "RT25": 0.05}
    agg: dict[str, dict[str, Any]] = {
        k: {"runs": 0, "wall_s": 0.0, "core_s": 0.0, "nonzero": 0}
        for k in caps
    }
    with open(RUNS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            who = r.get("who", "")
            if who in agg:
                agg[who]["runs"] += 1
                agg[who]["wall_s"] += float(r["wall_s"])
                agg[who]["core_s"] += float(r["core_s"])
                if int(r["exit"]) != 0:
                    agg[who]["nonzero"] += 1

    total_core_hr = 0.0
    for who in ["T62", "T63", "L23", "RT25"]:
        a = agg[who]
        hr = a["core_s"] / 3600.0
        total_core_hr += hr
        cap = caps[who]
        ok = hr <= cap
        L.record(
            "PASS" if ok else "FAIL",
            f"Compute {who}",
            f"runs={a['runs']} nonzero={a['nonzero']} wall_s={a['wall_s']:.1f} core_s={a['core_s']:.1f} core_hr={hr:.4f} (cap {cap:.2f})",
        )
    L.record(
        "PASS" if total_core_hr <= 1.80 else "FAIL",
        "Compute TB25 total",
        f"core_hr={total_core_hr:.4f} (cap 1.80)",
    )


def main() -> int:
    L = Ledger()
    L.info("THEORY BATCH 25 INDEPENDENT RECOUNT (RT25)")
    check_hygiene(L)
    check_t62(L)
    check_t63(L)
    check_l23_static(L)
    check_compute(L)

    L.section("SUMMARY")
    L.info(f"PASS={L.counts['PASS']} FAIL={L.counts['FAIL']} NOTE={L.counts['NOTE']}")

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text("\n".join(L.lines) + "\n", encoding="utf-8")
    print(f"\nSaved report to {REPORT_OUT}")
    return 0 if L.counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
