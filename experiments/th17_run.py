"""Topic T17 runner: Cross-rule R_0 = 0 vs S_0 = 1e-8*range discontinuity & intrinsic cross-rule divergence.

Implements all pre-registered specifications and critic adjustments from
topics/theory/batch-06/T17.md and topics/theory/batch-06/review/pre-run-review.md (§2):
  - 8 Main Arms on all 48 balanced games (12x4 cells, 15,000 passes = 384 runs):
      1. cfrplus_r0, cfrplus_1e8 : CFR+ = G.RULES["plus"] = Rule(floor=True, theta=0.0, gamma=1.0)
      2. half_r0,    half_1e8    : HalfPCFR+ = Rule(floor=True, theta=0.5, gamma=2.0) (built-in T15-B replication)
      3. dcfr_r0,    dcfr_1e8    : DCFR(1.5, 0, 2) = G.RULES["dcfr"]
      4. lcfr_r0,    lcfr_1e8    : Linear CFR+ (floored) = Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)
  - 3 Continuity Controls (S_0 = 1e-6 * range) on a fixed pre-registered 12-game (3x4 cell) subset
    (first 3 accepted games per (family, trait) cell = +36 runs -> 420 runs total):
      9.  cfrplus_1e6
      10. dcfr_1e6
      11. lcfr_1e6
  - Exact LP box denominator (box_diag, box_max, plus reached-only sensitivity), NO MCMC.
  - Separate non-convergence counts (conv_tol = 1e-3, also log strict_tol = 1e-4); never plugs d=1.0.
  - Pass-1 tie flags (zero_m1, top_tie, zero_m1_reached, top_tie_reached, etc.) logged on every arm
    and cross-checked for exact identity across all 4 r0 arms.
  - Saves compact .npz plans + manifests to F:/claude-hdd-scratch/theory/T17/ and summary CSVs/JSON
    to code/rust_mc_cfr-lab/results/th17-<tag>-*.{csv,json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import th_games as G
import th17_games as TG


@dataclass(frozen=True)
class ArmSpec:
    name: str
    rule_key: str   # "cfrplus", "half", "dcfr", "lcfr"
    rule: G.Rule
    init_mode: str  # "r0" or "sym"
    eps_mult: float  # s0 = s1 = eps_mult * range when init_mode == "sym"
    is_continuity: bool = False


CFR_PLUS = G.RULES["plus"]  # Rule(floor=True, theta=0.0, gamma=1.0)
HALF_PCFR_PLUS = G.Rule(floor=True, theta=0.5, gamma=2.0)
DCFR_15_0_2 = G.RULES["dcfr"]  # Rule(alpha=1.5, beta=0, gamma=2, floor=False, theta=0.0)
LINEAR_CFR_PLUS = G.Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)

RULE_KEYS: tuple[str, ...] = ("cfrplus", "half", "dcfr", "lcfr")
CONT_RULE_KEYS: tuple[str, ...] = ("cfrplus", "dcfr", "lcfr")

MAIN_ARMS: list[ArmSpec] = [
    ArmSpec("cfrplus_r0", "cfrplus", CFR_PLUS, "r0", 0.0, False),
    ArmSpec("cfrplus_1e8", "cfrplus", CFR_PLUS, "sym", 1e-8, False),
    ArmSpec("half_r0", "half", HALF_PCFR_PLUS, "r0", 0.0, False),
    ArmSpec("half_1e8", "half", HALF_PCFR_PLUS, "sym", 1e-8, False),
    ArmSpec("dcfr_r0", "dcfr", DCFR_15_0_2, "r0", 0.0, False),
    ArmSpec("dcfr_1e8", "dcfr", DCFR_15_0_2, "sym", 1e-8, False),
    ArmSpec("lcfr_r0", "lcfr", LINEAR_CFR_PLUS, "r0", 0.0, False),
    ArmSpec("lcfr_1e8", "lcfr", LINEAR_CFR_PLUS, "sym", 1e-8, False),
]

CONT_ARMS: list[ArmSpec] = [
    ArmSpec("cfrplus_1e6", "cfrplus", CFR_PLUS, "sym", 1e-6, True),
    ArmSpec("dcfr_1e6", "dcfr", DCFR_15_0_2, "sym", 1e-6, True),
    ArmSpec("lcfr_1e6", "lcfr", LINEAR_CFR_PLUS, "sym", 1e-6, True),
]

ARMS: list[ArmSpec] = MAIN_ARMS + CONT_ARMS
ARM_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

TIE_TOL_MULT = 1e-12
JUMP_THRESH = 0.05
CONV_TOL = 1e-3
STRICT_TOL = 1e-4

# Main pairwise contrasts evaluated on ALL games: (kind, arm_a, arm_b)
MAIN_PAIR_SPECS: list[tuple[str, str, str]] = [
    # J1 (T17-A): exact R_0 = 0 vs S_0 = 1e-8 * range per rule
    ("J1_cfrplus_r0_vs_1e8", "cfrplus_r0", "cfrplus_1e8"),
    ("J1_dcfr_r0_vs_1e8", "dcfr_r0", "dcfr_1e8"),
    ("J1_lcfr_r0_vs_1e8", "lcfr_r0", "lcfr_1e8"),
    ("J1_half_r0_vs_1e8", "half_r0", "half_1e8"),
    # J2 (T17-B): Primary cross-rule divergence at S_0 = 1e-8 * range
    ("J2_dcfr_vs_cfrplus_1e8", "dcfr_1e8", "cfrplus_1e8"),
    ("J2_lcfr_vs_cfrplus_1e8", "lcfr_1e8", "cfrplus_1e8"),
    # J2 (T17-B): Secondary cross-rule divergence at S_0 = 1e-8 * range
    ("sec_dcfr_vs_half_1e8", "dcfr_1e8", "half_1e8"),
    ("sec_lcfr_vs_half_1e8", "lcfr_1e8", "half_1e8"),
    ("sec_half_vs_cfrplus_1e8", "half_1e8", "cfrplus_1e8"),
    ("sec_dcfr_vs_lcfr_1e8", "dcfr_1e8", "lcfr_1e8"),
    # Paired R_0 = 0 baselines for delta_d_box = d_box(A_1e8, B_1e8) - d_box(A_r0, B_r0)
    ("base_dcfr_vs_cfrplus_r0", "dcfr_r0", "cfrplus_r0"),
    ("base_lcfr_vs_cfrplus_r0", "lcfr_r0", "cfrplus_r0"),
    ("base_dcfr_vs_half_r0", "dcfr_r0", "half_r0"),
    ("base_lcfr_vs_half_r0", "lcfr_r0", "half_r0"),
    ("base_half_vs_cfrplus_r0", "half_r0", "cfrplus_r0"),
    ("base_dcfr_vs_lcfr_r0", "dcfr_r0", "lcfr_r0"),
]

# Continuity control pairs evaluated on the pre-registered 12-game (3x4) subset
CONT_PAIR_SPECS: list[tuple[str, str, str]] = [
    ("cont_cfrplus_1e8_vs_1e6", "cfrplus_1e8", "cfrplus_1e6"),
    ("cont_dcfr_1e8_vs_1e6", "dcfr_1e8", "dcfr_1e6"),
    ("cont_lcfr_1e8_vs_1e6", "lcfr_1e8", "lcfr_1e6"),
    ("cont_cfrplus_r0_vs_1e6", "cfrplus_r0", "cfrplus_1e6"),
    ("cont_dcfr_r0_vs_1e6", "dcfr_r0", "dcfr_1e6"),
    ("cont_lcfr_r0_vs_1e6", "lcfr_r0", "lcfr_1e6"),
]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def flat_plan(x: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([x[0][1:], x[1][1:]]).astype(np.float64)


def compute_pass1_tie_flags(
    game: G.Game,
    m1: list[np.ndarray],
    tol_mult: float = TIE_TOL_MULT,
    reach_pass1: list[np.ndarray] | None = None,
) -> dict:
    """Compute pre-defined pass-1 tie flags on m_1 (matching T15 verbatim):
      - zero_m1: max|m_1| <= tol_mult * range at any decision infoset (count >= 2)
      - top_tie: >= 2 actions tied within tol_mult * range of max(m_1) at any decision infoset
      - pos_top_tie: top_tie at a non-zero-m_1 infoset
      - any_tie: zero_m1 or top_tie
      - *_reached: restricted to decision infosets with reach_pass1 > 1e-12
    """
    r_scale = game.range if game.range > 0 else 1.0
    tol = tol_mult * r_scale

    n_zero_p = [0, 0]
    n_top_p = [0, 0]
    n_pos_top_p = [0, 0]
    n_zero_reached_p = [0, 0]
    n_top_reached_p = [0, 0]
    n_pos_top_reached_p = [0, 0]
    n_single_action = 0
    min_max_abs = math.inf
    min_max_abs_reached = math.inf
    min_top_gap = math.inf

    for p, side in enumerate(game.side):
        for k in range(side.m):
            cnt = int(side.count[k])
            if cnt < 2:
                n_single_action += 1
                continue
            a = int(side.start[k])
            b = a + cnt
            vec = m1[p][a:b]
            max_abs = float(np.max(np.abs(vec)))
            max_val = float(np.max(vec))
            is_reached = True if reach_pass1 is None else bool(reach_pass1[p][k] > 1e-12)
            if max_abs < min_max_abs:
                min_max_abs = max_abs
            if is_reached and max_abs < min_max_abs_reached:
                min_max_abs_reached = max_abs
            sorted_v = np.sort(vec)
            gap = float(sorted_v[-1] - sorted_v[-2])
            if gap < min_top_gap:
                min_top_gap = gap

            is_zero = max_abs <= tol
            n_at_top = int(np.sum(vec >= max_val - tol))
            is_top_tie = n_at_top >= 2
            if is_zero:
                n_zero_p[p] += 1
                if is_reached:
                    n_zero_reached_p[p] += 1
            if is_top_tie:
                n_top_p[p] += 1
                if is_reached:
                    n_top_reached_p[p] += 1
                if not is_zero:
                    n_pos_top_p[p] += 1
                    if is_reached:
                        n_pos_top_reached_p[p] += 1

    n_zero_tot = n_zero_p[0] + n_zero_p[1]
    n_top_tot = n_top_p[0] + n_top_p[1]
    n_pos_top_tot = n_pos_top_p[0] + n_pos_top_p[1]
    n_zero_r_tot = n_zero_reached_p[0] + n_zero_reached_p[1]
    n_top_r_tot = n_top_reached_p[0] + n_top_reached_p[1]
    n_pos_top_r_tot = n_pos_top_reached_p[0] + n_pos_top_reached_p[1]
    zero_m1 = n_zero_tot > 0
    top_tie = n_top_tot > 0
    pos_top_tie = n_pos_top_tot > 0
    zero_m1_r = n_zero_r_tot > 0
    top_tie_r = n_top_r_tot > 0
    pos_top_tie_r = n_pos_top_r_tot > 0

    return {
        "zero_m1": int(zero_m1),
        "zero_m1_p0": int(n_zero_p[0] > 0),
        "zero_m1_p1": int(n_zero_p[1] > 0),
        "n_zero_m1_p0": n_zero_p[0],
        "n_zero_m1_p1": n_zero_p[1],
        "n_zero_m1_total": n_zero_tot,
        "top_tie": int(top_tie),
        "top_tie_p0": int(n_top_p[0] > 0),
        "top_tie_p1": int(n_top_p[1] > 0),
        "n_top_tie_p0": n_top_p[0],
        "n_top_tie_p1": n_top_p[1],
        "n_top_tie_total": n_top_tot,
        "pos_top_tie": int(pos_top_tie),
        "n_pos_top_tie_total": n_pos_top_tot,
        "any_tie": int(zero_m1 or top_tie),
        "zero_m1_reached": int(zero_m1_r),
        "zero_m1_reached_p0": int(n_zero_reached_p[0] > 0),
        "zero_m1_reached_p1": int(n_zero_reached_p[1] > 0),
        "n_zero_m1_reached_total": n_zero_r_tot,
        "top_tie_reached": int(top_tie_r),
        "n_top_tie_reached_total": n_top_r_tot,
        "pos_top_tie_reached": int(pos_top_tie_r),
        "any_tie_reached": int(zero_m1_r or top_tie_r),
        "n_single_action_infosets": n_single_action,
        "min_infoset_max_abs_m1_over_range": (min_max_abs / r_scale) if math.isfinite(min_max_abs) else math.nan,
        "min_reached_max_abs_m1_over_range": (min_max_abs_reached / r_scale) if math.isfinite(min_max_abs_reached) else math.nan,
        "min_infoset_top_gap_over_range": (min_top_gap / r_scale) if math.isfinite(min_top_gap) else math.nan,
    }


def compute_m1_diagnostics(
    game: G.Game,
    m1: list[np.ndarray],
    eps_mult: float,
) -> dict:
    """Compute S_0 / max|m_1| scale diagnostics after pass 1."""
    r_scale = game.range if game.range > 0 else 1.0
    max_p = [float(np.max(np.abs(m1[p][1:]), initial=0.0)) for p in (0, 1)]
    max_global = max(max_p[0], max_p[1])

    info_ratios: list[float] = []
    for p, side in enumerate(game.side):
        s0_val = eps_mult * r_scale
        for k in range(side.m):
            a = int(side.start[k])
            b = a + int(side.count[k])
            mk = float(np.max(np.abs(m1[p][a:b]), initial=0.0))
            if mk > 1e-12 * r_scale:
                info_ratios.append((s0_val / mk) if s0_val > 0.0 else 0.0)

    if eps_mult == 0.0:
        g_rat = 0.0
    else:
        g_rat = (eps_mult * r_scale / max_global) if max_global > 1e-15 else math.nan

    return {
        "max_abs_m1_global_over_range": max_global / r_scale,
        "S0_over_max_m1_global": g_rat,
        "S0_over_m1_info_med": float(np.median(info_ratios)) if info_ratios else math.nan,
        "S0_over_m1_info_max": float(np.max(info_ratios)) if info_ratios else math.nan,
    }


def make_initial_state(game: G.Game, arm: ArmSpec) -> G.State:
    """Create initial State for an arm (exact R_0 = 0 or symmetric tiny sums)."""
    r_scale = game.range if game.range > 0 else 1.0
    if arm.init_mode == "r0":
        return G.State(game, arm.rule)
    elif arm.init_mode == "sym":
        s_val = arm.eps_mult * r_scale
        return G.State(
            game,
            arm.rule,
            sigma=game.uniform(),
            sums=[s_val, s_val],
        )
    raise ValueError(f"unknown init_mode: {arm.init_mode}")


def run_one_arm(
    game: G.Game,
    arm: ArmSpec,
    passes: int,
) -> dict:
    """Run one (game, arm) trajectory for `passes` iterations and return endpoints & diagnostics."""
    r_scale = game.range if game.range > 0 else 1.0
    state = make_initial_state(game, arm)

    tie_flags = None
    m1_diag = None
    uni = game.uniform()
    t0 = time.perf_counter()
    for _ in range(passes):
        state.step()
        if state.t == 1:
            met0 = uni[0] if arm.rule.sim else state.play(0, state.R)
            reach_p1 = [
                game.come[0] @ game.side[1].plan(uni[1]),
                game.come[1] @ game.side[0].plan(met0),
            ]
            tie_flags = compute_pass1_tie_flags(game, state.m, reach_pass1=reach_p1)
            m1_diag = compute_m1_diagnostics(game, state.m, arm.eps_mult)
    elapsed = time.perf_counter() - t0

    if tie_flags is None:
        tie_flags = compute_pass1_tie_flags(game, state.m)
    if m1_diag is None:
        m1_diag = compute_m1_diagnostics(game, state.m, arm.eps_mult)

    x_end_avg = game.plans(state.average())
    x_end_last = game.plans(state.current())
    nc_avg = float(game.nash_conv(x_end_avg))
    nc_last = float(game.nash_conv(x_end_last))
    e_avg = nc_avg / r_scale
    e_last = nc_last / r_scale

    sums_end = state.sums()
    all_sums = np.concatenate([sums_end[0], sums_end[1]])
    pos_sums = all_sums[all_sums > 0]
    s_max = float(pos_sums.max()) if len(pos_sums) else 0.0
    s_med = float(np.median(pos_sums)) if len(pos_sums) else 0.0

    return {
        "arm": arm.name,
        "rule_key": arm.rule_key,
        "init_mode": arm.init_mode,
        "eps_mult": arm.eps_mult,
        "rule_lab": arm.rule.lab,
        "passes": passes,
        "elapsed_s": elapsed,
        "x_end_avg": x_end_avg,
        "x_end_last": x_end_last,
        "nc_avg": nc_avg,
        "nc_last": nc_last,
        "e_avg": e_avg,
        "e_last": e_last,
        "converged": bool(e_avg <= CONV_TOL),
        "converged_strict": bool(e_avg <= STRICT_TOL),
        "converged_last": bool(e_last <= CONV_TOL),
        "S_end_med": s_med / r_scale,
        "S_end_max": s_max / r_scale,
        "tie_flags": tie_flags,
        **m1_diag,
    }


def _tie_key_tuple(tf: dict) -> tuple[int, ...]:
    return (
        tf["zero_m1"],
        tf["zero_m1_reached"],
        tf["top_tie"],
        tf["top_tie_reached"],
        tf["pos_top_tie"],
        tf["pos_top_tie_reached"],
        tf["any_tie"],
        tf["any_tie_reached"],
    )


def run_experiment(
    tag: str,
    seed_range: range,
    n_per_cell: int,
    cont_per_cell: int,
    passes: int,
    save_results: bool = True,
) -> None:
    t_start = time.perf_counter()
    TG.HOME.mkdir(parents=True, exist_ok=True)
    dedup = TG.build_dedup_index(force=False)
    print(f"[T17:{tag}] Dedup index loaded: {dedup.meta}", flush=True)

    targets = {cell: n_per_cell for cell in TG.CELLS}
    manifest_path = TG.HOME / f"{tag}_manifest.json"
    if manifest_path.exists():
        print(f"[T17:{tag}] Loading existing manifest {manifest_path}", flush=True)
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = mdata["manifest"]
        draw_stats = mdata["draw_stats"]
    else:
        print(
            f"[T17:{tag}] Drawing games from {seed_range.start}..{seed_range.stop - 1}, targets={targets}",
            flush=True,
        )
        manifest, draw_stats = TG.draw_manifest(dedup, seed_range, targets, verbose=True)
        manifest_path.write_text(
            json.dumps({"draw_stats": draw_stats, "manifest": manifest}, indent=2),
            encoding="utf-8",
        )
        print(f"[T17:{tag}] Draw stats: {json.dumps(draw_stats)}", flush=True)

    cont_ids = TG.select_continuity_subset(manifest, k_per_cell=cont_per_cell)
    cont_set = set(cont_ids)
    print(
        f"[T17:{tag}] Pre-registered continuity subset ({len(cont_ids)} games, {cont_per_cell}/cell): {cont_ids}",
        flush=True,
    )

    game_rows: list[dict] = []
    run_rows: list[dict] = []
    pair_rows: list[dict] = []

    done_path = TG.HOME / f"{tag}_done.jsonl"
    done_ids: set[str] = set()
    if done_path.exists():
        for line in done_path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(line)
                gid = obj["id"]
                done_ids.add(gid)
                game_rows.append(obj["game"])
                run_rows.extend(obj["runs"])
                pair_rows.extend(obj["pairs"])
            except Exception:
                continue
    if done_ids:
        print(f"[T17:{tag}] Resuming: {len(done_ids)}/{len(manifest)} games already completed", flush=True)

    plans_dir = TG.HOME / f"{tag}_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    for gi, rec in enumerate(manifest):
        gid = rec["id"]
        if gid in done_ids:
            continue
        in_cont = gid in cont_set
        game = TG.rebuild_game_from_rec(rec)
        sol, status = TG.solve_checked(game)
        if sol is None:
            print(f"[T17:{tag}] WARN skip {gid}: {status}", flush=True)
            continue
        box = TG.exact_box_bounds(game, sol)
        x0 = game.plans(game.uniform())

        arms_to_run = MAIN_ARMS + (CONT_ARMS if in_cont else [])
        arms_res: dict[str, dict] = {}
        game_runs: list[dict] = []
        game_pairs: list[dict] = []
        game_npz: dict[str, np.ndarray] = {
            "x0": flat_plan(x0),
            "lp_inner": flat_plan(sol.x),
            "box_lo": np.concatenate([box["lo"][0][1:], box["lo"][1][1:]]),
            "box_hi": np.concatenate([box["hi"][0][1:], box["hi"][1][1:]]),
            "reached_mask": np.concatenate([box["reached_mask"][0][1:], box["reached_mask"][1][1:]]),
        }

        for arm in arms_to_run:
            res = run_one_arm(game, arm, passes=passes)
            arms_res[arm.name] = res

            game_npz[f"{arm.name}__end_avg"] = flat_plan(res["x_end_avg"])
            game_npz[f"{arm.name}__end_last"] = flat_plan(res["x_end_last"])

            d_lp_end = TG.plan_distances(sol.x, res["x_end_avg"], box)
            d_out_end = TG.box_outside_dist(res["x_end_avg"], box)
            tf = res["tie_flags"]

            game_runs.append({
                "id": gid,
                "family": rec["family"],
                "mode": rec["mode"],
                "seed": rec["seed"],
                "name": rec["name"],
                "trait": rec["trait"],
                "rotations": rec["rotations"],
                "nodes": rec["nodes"],
                "free_path": rec["free_path"],
                "has_active_2stage": rec["has_active_2stage"],
                "in_cont_subset": int(in_cont),
                "box_diag": box["box_diag"],
                "box_diag_reached": box["box_diag_reached"],
                "arm": arm.name,
                "rule_key": arm.rule_key,
                "init_mode": arm.init_mode,
                "eps_mult": arm.eps_mult,
                "is_continuity": int(arm.is_continuity),
                "rule_lab": arm.rule.lab,
                "passes": passes,
                "elapsed_s": round(res["elapsed_s"], 4),
                "nc_avg": res["nc_avg"],
                "nc_last": res["nc_last"],
                "e_avg": res["e_avg"],
                "e_last": res["e_last"],
                "converged": int(res["converged"]),
                "converged_strict": int(res["converged_strict"]),
                "converged_last": int(res["converged_last"]),
                "d_box_lp_end": d_lp_end["d_box"],
                "d_box_out_end": d_out_end,
                "S_end_med": res["S_end_med"],
                "S_end_max": res["S_end_max"],
                "max_abs_m1_global_over_range": res["max_abs_m1_global_over_range"],
                "S0_over_max_m1_global": res["S0_over_max_m1_global"],
                "S0_over_m1_info_med": res["S0_over_m1_info_med"],
                "S0_over_m1_info_max": res["S0_over_m1_info_max"],
                "zero_m1": tf["zero_m1"],
                "zero_m1_reached": tf["zero_m1_reached"],
                "top_tie": tf["top_tie"],
                "top_tie_reached": tf["top_tie_reached"],
                "pos_top_tie": tf["pos_top_tie"],
                "pos_top_tie_reached": tf["pos_top_tie_reached"],
                "any_tie": tf["any_tie"],
                "any_tie_reached": tf["any_tie_reached"],
                "n_zero_m1_total": tf["n_zero_m1_total"],
                "n_zero_m1_reached_total": tf["n_zero_m1_reached_total"],
                "n_top_tie_total": tf["n_top_tie_total"],
                "n_top_tie_reached_total": tf["n_top_tie_reached_total"],
            })

        # Cross-check pass-1 r0 tie flags across all 4 rules
        r0_keys = {
            rk: _tie_key_tuple(arms_res[f"{rk}_r0"]["tie_flags"])
            for rk in RULE_KEYS
        }
        r0_identical = len(set(r0_keys.values())) == 1
        tf_r0 = arms_res["half_r0"]["tie_flags"]

        game_rec = {
            "id": gid,
            "family": rec["family"],
            "mode": rec["mode"],
            "seed": rec["seed"],
            "name": rec["name"],
            "trait": rec["trait"],
            "rotations": rec["rotations"],
            "nodes": rec["nodes"],
            "free_path": rec["free_path"],
            "in_cont_subset": int(in_cont),
            "range": game.range if game.range > 0 else 1.0,
            "game_value": float(sol.value),
            "box_diag": box["box_diag"],
            "box_max": box["box_max"],
            "box_diag_reached": box["box_diag_reached"],
            "box_max_reached": box["box_max_reached"],
            "r0_tie_flags_identical": int(r0_identical),
            **{f"r0_{k}": v for k, v in tf_r0.items()},
            "cfrplus_1e8_zero_m1_reached": arms_res["cfrplus_1e8"]["tie_flags"]["zero_m1_reached"],
            "half_1e8_zero_m1_reached": arms_res["half_1e8"]["tie_flags"]["zero_m1_reached"],
            "dcfr_1e8_zero_m1_reached": arms_res["dcfr_1e8"]["tie_flags"]["zero_m1_reached"],
            "lcfr_1e8_zero_m1_reached": arms_res["lcfr_1e8"]["tie_flags"]["zero_m1_reached"],
        }

        pair_specs = MAIN_PAIR_SPECS + (CONT_PAIR_SPECS if in_cont else [])
        for kind, arm_a, arm_b in pair_specs:
            ra = arms_res[arm_a]
            rb = arms_res[arm_b]
            d_avg = TG.plan_distances(ra["x_end_avg"], rb["x_end_avg"], box)
            d_last = TG.plan_distances(ra["x_end_last"], rb["x_end_last"], box)
            # Use arm_a's r0 tie flags for J1 pairs, canonical half_r0 otherwise
            tf_ref = ra["tie_flags"] if ra["init_mode"] == "r0" else tf_r0

            game_pairs.append({
                "id": gid,
                "family": rec["family"],
                "trait": rec["trait"],
                "in_cont_subset": int(in_cont),
                "kind": kind,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "all_conv": int(ra["converged"] and rb["converged"]),
                "all_conv_strict": int(ra["converged_strict"] and rb["converged_strict"]),
                "all_conv_last": int(ra["converged_last"] and rb["converged_last"]),
                "max_e_avg": max(ra["e_avg"], rb["e_avg"]),
                "max_e_last": max(ra["e_last"], rb["e_last"]),
                "d_box": d_avg["d_box"],
                "d_linf": d_avg["d_linf"],
                "d_box_reached": d_avg["d_box_reached"],
                "d_box_last": d_last["d_box"],
                "jump_005": int(d_avg["d_box"] > JUMP_THRESH),
                "jump_005_reached": int(d_avg["d_box_reached"] > JUMP_THRESH),
                "jump_005_last": int(d_last["d_box"] > JUMP_THRESH),
                "r0_zero_m1": tf_ref["zero_m1"],
                "r0_zero_m1_p0": tf_ref["zero_m1_p0"],
                "r0_zero_m1_p1": tf_ref["zero_m1_p1"],
                "r0_top_tie": tf_ref["top_tie"],
                "r0_pos_top_tie": tf_ref["pos_top_tie"],
                "r0_any_tie": tf_ref["any_tie"],
                "r0_zero_m1_reached": tf_ref["zero_m1_reached"],
                "r0_zero_m1_reached_p0": tf_ref["zero_m1_reached_p0"],
                "r0_zero_m1_reached_p1": tf_ref["zero_m1_reached_p1"],
                "r0_top_tie_reached": tf_ref["top_tie_reached"],
                "r0_pos_top_tie_reached": tf_ref["pos_top_tie_reached"],
                "r0_any_tie_reached": tf_ref["any_tie_reached"],
            })

        np.savez_compressed(plans_dir / f"{gid}.npz", **game_npz)
        with open(done_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(
                json.dumps({"id": gid, "game": game_rec, "runs": game_runs, "pairs": game_pairs})
                + "\n"
            )
        game_rows.append(game_rec)
        run_rows.extend(game_runs)
        pair_rows.extend(game_pairs)

        dt_tot = time.perf_counter() - t_start
        if (gi + 1) % 4 == 0 or (gi + 1) == len(manifest):
            print(
                f"[T17:{tag}] {gi + 1}/{len(manifest)} done ({gid} {rec['family']}/{rec['trait']} "
                f"nodes={rec['nodes']} cont={int(in_cont)} "
                f"zero_m1_r={tf_r0['zero_m1_reached']} r0_eq={int(r0_identical)}) elapsed={dt_tot:.1f}s",
                flush=True,
            )

    if save_results:
        m_csv = [{k: v for k, v in r.items() if k != "num_key"} for r in manifest]
        write_csv(TG.RESULTS / f"th17-{tag}-manifest.csv", m_csv)
        write_csv(TG.RESULTS / f"th17-{tag}-games.csv", game_rows)
        write_csv(TG.RESULTS / f"th17-{tag}-runs.csv", run_rows)
        write_csv(TG.RESULTS / f"th17-{tag}-pairs.csv", pair_rows)
        meta_path = TG.RESULTS / f"th17-{tag}-meta.json"
        meta_path.write_text(
            json.dumps({
                "tag": tag,
                "seed_start": seed_range.start,
                "seed_end": seed_range.stop - 1,
                "n_per_cell": n_per_cell,
                "cont_per_cell": cont_per_cell,
                "cont_subset_ids": cont_ids,
                "passes": passes,
                "conv_tol": CONV_TOL,
                "strict_tol": STRICT_TOL,
                "tie_tol_mult": TIE_TOL_MULT,
                "jump_thresh": JUMP_THRESH,
                "arms": [
                    {
                        "name": a.name,
                        "rule_key": a.rule_key,
                        "init_mode": a.init_mode,
                        "eps_mult": a.eps_mult,
                        "is_continuity": a.is_continuity,
                        "rule_lab": a.rule.lab,
                    }
                    for a in ARMS
                ],
                "n_games": len(game_rows),
                "n_runs": len(run_rows),
                "n_pairs": len(pair_rows),
                "n_r0_tie_flags_identical": sum(int(g["r0_tie_flags_identical"]) for g in game_rows),
                "dedup_meta": dedup.meta,
                "draw_stats": draw_stats,
                "wall_s": round(time.perf_counter() - t_start, 2),
            }, indent=2),
            encoding="utf-8",
        )
    print(f"[T17:{tag}] FINISHED in {time.perf_counter() - t_start:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--mode", choices=["trial", "test"], default="trial")
    ap.add_argument("--n-per-cell", type=int, default=2)
    ap.add_argument("--cont-per-cell", type=int, default=1)
    ap.add_argument("--passes", type=int, default=5000)
    args = ap.parse_args()

    if args.mode == "trial":
        srange = range(TG.TRIAL_START, TG.TRIAL_END + 1)
    else:
        srange = range(TG.TEST_START, TG.TEST_END + 1)

    run_experiment(
        tag=args.tag,
        seed_range=srange,
        n_per_cell=args.n_per_cell,
        cont_per_cell=args.cont_per_cell,
        passes=args.passes,
        save_results=True,
    )


if __name__ == "__main__":
    main()
