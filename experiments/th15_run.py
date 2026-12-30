"""Topic T15 runner: R_0 = 0 Rule Selection vs. Weak-Opponent Welfare (T5) & Sharp Tie-Breaking Jump Prevalence.

Implements all pre-registered specifications and critic fixes from
topics/theory/batch-05/T15.md and review/pre-run-review.md:
  - 7 arms per game (48 balanced games = 12x4 cells = 336 runs, 15,000 passes):
      T15-A (R_0 = 0 rules):
        1. cfrplus_r0:     CFR+ from exact R_0 = 0
        2. half_r0:        HalfPCFR+ from exact R_0 = 0 (shared with T15-B)
        3. dcfr_r0:        DCFR(1.5, 0, 2) (G.RULES["dcfr"]) from exact R_0 = 0
        4. lcfr_r0:        Linear CFR+ = Rule(alpha=1.0, beta=None, gamma=1.0, floor=True) from exact R_0 = 0
      T15-B (HalfPCFR+ symmetric tiny starts s0 = s1 = eps * range):
        5. half_sym_1e-8:  HalfPCFR+ from s0 = s1 = 1e-8 * range
        6. half_sym_1e-6:  HalfPCFR+ from s0 = s1 = 1e-6 * range
        7. half_sym_1e-4:  HalfPCFR+ from s0 = s1 = 1e-4 * range
  - Critic Fix W1: T5's exact normalized surplus (u(arm, opp) - game_value) / (best_reply - game_value)
    averaged across all valid (2 seats x 3 weak opponents) cells where denom = best_reply - game_value > 1e-6 * range
    (skip & count near-optimal weak opponents; fixed weak opponents: uniform, plain CFR-10,
    arm-independent 0.2-trembled exact LP interior solution sol.x).
  - Critic Fix T15-B (W2): logs both pre-defined pass-1 tie flags on half_r0:
      * zero_m1: max|m_1| <= 1e-12 * range at any decision infoset (count >= 2)
      * top_tie: >= 2 actions tied within 1e-12 * range of max(m_1) at any decision infoset
  - Exact LP box denominator (box_diag, box_max, plus reached-only sensitivity), NO MCMC.
  - Separate non-convergence counts (e_avg = nash_conv_avg / range > 1e-3); never plugs d=1.0.
  - Saves compact .npz plans (all 7 arms + 3 fixed weak opponents + LP box) to
    F:/claude-hdd-scratch/theory/T15/<tag>_plans/ for RT15 independent recount.
  - Exports CSVs/JSON to code/rust_mc_cfr-lab/results/th15-<tag>-*.csv / .json.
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
import th15_games as TG


@dataclass(frozen=True)
class ArmSpec:
    name: str
    rule: G.Rule
    init_mode: str  # "r0" or "sym"
    eps_mult: float  # s0 = s1 = eps_mult * range when init_mode == "sym"


HALF_PCFR_PLUS = G.Rule(floor=True, theta=0.5, gamma=2.0)
CFR_PLUS = G.Rule(floor=True, theta=0.0, gamma=1.0)
DCFR_15_0_2 = G.RULES["dcfr"]  # Rule(alpha=1.5, beta=0, gamma=2, floor=False, theta=0.0)
LINEAR_CFR_PLUS = G.Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)

ARMS: list[ArmSpec] = [
    ArmSpec("cfrplus_r0", CFR_PLUS, "r0", 0.0),
    ArmSpec("half_r0", HALF_PCFR_PLUS, "r0", 0.0),
    ArmSpec("dcfr_r0", DCFR_15_0_2, "r0", 0.0),
    ArmSpec("lcfr_r0", LINEAR_CFR_PLUS, "r0", 0.0),
    ArmSpec("half_sym_1e-8", HALF_PCFR_PLUS, "sym", 1e-8),
    ArmSpec("half_sym_1e-6", HALF_PCFR_PLUS, "sym", 1e-6),
    ArmSpec("half_sym_1e-4", HALF_PCFR_PLUS, "sym", 1e-4),
]
ARM_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

WEAK_OPPS: tuple[str, ...] = ("uniform", "cfr10", "tremble_ne")
TREMBLE_EPS = 0.2
CFR10_PASSES = 10
DENOM_TOL_MULT = 1e-6       # Primary pre-registered Critic Fix W1 guard
DENOM_STRICT_MULT = 1e-2    # Sensitivity check (T5 AT_LEAST = 0.01)
TIE_TOL_MULT = 1e-12        # Pre-registered pass-1 tie threshold
JUMP_THRESH = 0.05          # Pre-registered W2 jump threshold

CONV_TOL = 1e-3
STRICT_TOL = 1e-4

# Pairwise contrasts: (kind, arm_a, arm_b)
PAIR_SPECS: list[tuple[str, str, str]] = [
    # Primary W1 contrasts (welfare_a - welfare_b)
    ("W1_dcfr_vs_cfrplus", "dcfr_r0", "cfrplus_r0"),
    ("W1_lcfr_vs_cfrplus", "lcfr_r0", "cfrplus_r0"),
    # Secondary T15-A contrasts
    ("sec_half_vs_cfrplus", "half_r0", "cfrplus_r0"),
    ("sec_dcfr_vs_half", "dcfr_r0", "half_r0"),
    ("sec_lcfr_vs_half", "lcfr_r0", "half_r0"),
    ("sec_dcfr_vs_lcfr", "dcfr_r0", "lcfr_r0"),
    # Primary W2 contrast (sharp tie-breaking jump at R_0 = 0 vs S_0 = 1e-8 * range)
    ("W2_r0_vs_sym_1e-8", "half_r0", "half_sym_1e-8"),
    # Secondary T15-B contrasts (scaling & continuity check)
    ("sec_r0_vs_sym_1e-6", "half_r0", "half_sym_1e-6"),
    ("sec_r0_vs_sym_1e-4", "half_r0", "half_sym_1e-4"),
    ("sec_sym_1e-8_vs_1e-6", "half_sym_1e-8", "half_sym_1e-6"),
    ("sec_sym_1e-8_vs_1e-4", "half_sym_1e-8", "half_sym_1e-4"),
    ("sec_sym_1e-6_vs_1e-4", "half_sym_1e-6", "half_sym_1e-4"),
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


# ----------------------------------------------------------------------------
# Weak-opponent welfare evaluator (T5 exact normalized surplus + Critic Fix W1)
# ----------------------------------------------------------------------------

def build_weak_opponents(game: G.Game, sol: G.Solution) -> dict[str, list[np.ndarray]]:
    """Build the 3 fixed, arm-independent weak opponents as sequence-form plans:
      1. uniform:    uniform random behavioral strategy at every infoset
      2. cfr10:      average strategy of plain CFR after exactly 10 passes from R_0 = 0
      3. tremble_ne: 0.2-trembled exact LP interior NE (0.8 * sol.sigma + 0.2 * uniform)
    """
    uni_sigma = game.uniform()
    y_uniform = game.plans(uni_sigma)

    st_cfr10 = G.State(game, G.RULES["cfr"])
    for _ in range(CFR10_PASSES):
        st_cfr10.step()
    y_cfr10 = game.plans(st_cfr10.average())

    tremble_sigma = [
        (1.0 - TREMBLE_EPS) * sol.sigma[p] + TREMBLE_EPS * uni_sigma[p]
        for p in (0, 1)
    ]
    y_tremble = game.plans(tremble_sigma)

    return {
        "uniform": y_uniform,
        "cfr10": y_cfr10,
        "tremble_ne": y_tremble,
    }


def build_welfare_context(game: G.Game, sol: G.Solution) -> dict:
    """Precompute gradients, best-reply values, denominators, and cell validity masks.

    Validity depends ONLY on (game, sol, fixed weak opponents) — strictly arm-independent.
    """
    r_scale = game.range if game.range > 0 else 1.0
    opps = build_weak_opponents(game, sol)
    val_seat = (float(sol.value), float(-sol.value))

    grads: dict[str, list[np.ndarray]] = {}
    br_vals: dict[str, list[float]] = {}
    denoms: dict[str, list[float]] = {}
    valid: dict[str, list[bool]] = {}
    valid_strict: dict[str, list[bool]] = {}
    denom_pooled: dict[str, float] = {}
    valid_pooled: dict[str, bool] = {}

    n_valid = 0
    n_valid_strict = 0
    skipped_by_opp: dict[str, int] = {}

    for opp in WEAK_OPPS:
        y = opps[opp]
        g_pair = [game.gradient(p, y[1 - p]) for p in (0, 1)]
        br_pair = [float(game.side[p].values(g_pair[p])[0][0]) for p in (0, 1)]
        d_pair = [br_pair[p] - val_seat[p] for p in (0, 1)]
        v_pair = [bool(d_pair[p] > DENOM_TOL_MULT * r_scale) for p in (0, 1)]
        vs_pair = [bool(d_pair[p] > DENOM_STRICT_MULT * r_scale) for p in (0, 1)]

        grads[opp] = g_pair
        br_vals[opp] = br_pair
        denoms[opp] = d_pair
        valid[opp] = v_pair
        valid_strict[opp] = vs_pair
        denom_pooled[opp] = d_pair[0] + d_pair[1]
        valid_pooled[opp] = bool(denom_pooled[opp] > DENOM_TOL_MULT * r_scale)

        n_valid += sum(v_pair)
        n_valid_strict += sum(vs_pair)
        skipped_by_opp[opp] = 2 - sum(v_pair)

    return {
        "range": r_scale,
        "opps": opps,
        "val_seat": val_seat,
        "grads": grads,
        "br_vals": br_vals,
        "denoms": denoms,
        "valid": valid,
        "valid_strict": valid_strict,
        "denom_pooled": denom_pooled,
        "valid_pooled": valid_pooled,
        "n_cells_total": 2 * len(WEAK_OPPS),
        "n_cells_valid": n_valid,
        "n_cells_skipped": 2 * len(WEAK_OPPS) - n_valid,
        "n_cells_valid_strict": n_valid_strict,
        "n_cells_skipped_strict": 2 * len(WEAK_OPPS) - n_valid_strict,
        "skipped_by_opp": skipped_by_opp,
    }


def eval_welfare(ctx: dict, x: list[np.ndarray]) -> dict:
    """Evaluate exact T5 normalized weak-opponent surplus for plan pair `x`."""
    val_seat = ctx["val_seat"]
    valid_shares: list[float] = []
    valid_shares_strict: list[float] = []
    pooled_shares: list[float] = []
    out: dict[str, float] = {}

    for opp in WEAK_OPPS:
        opp_shares: list[float] = []
        num_pooled = 0.0
        for p in (0, 1):
            u = float(ctx["grads"][opp][p] @ x[p])
            surplus = u - val_seat[p]
            num_pooled += surplus
            if ctx["valid"][opp][p]:
                sh = surplus / ctx["denoms"][opp][p]
                out[f"share_{opp}_p{p}"] = sh
                valid_shares.append(sh)
                opp_shares.append(sh)
                if ctx["valid_strict"][opp][p]:
                    valid_shares_strict.append(sh)
            else:
                out[f"share_{opp}_p{p}"] = math.nan
        out[f"welfare_{opp}"] = float(np.mean(opp_shares)) if opp_shares else math.nan
        if ctx["valid_pooled"][opp]:
            sh_p = num_pooled / ctx["denom_pooled"][opp]
            out[f"pooled_{opp}"] = sh_p
            pooled_shares.append(sh_p)
        else:
            out[f"pooled_{opp}"] = math.nan

    out["welfare_mean"] = float(np.mean(valid_shares)) if valid_shares else math.nan
    out["welfare_strict"] = float(np.mean(valid_shares_strict)) if valid_shares_strict else math.nan
    out["welfare_pooled"] = float(np.mean(pooled_shares)) if pooled_shares else math.nan
    return out


# ----------------------------------------------------------------------------
# Pass-1 tie flags (Critic Fix T15-B) and S_0 / max|m_1| diagnostics
# ----------------------------------------------------------------------------

def compute_pass1_tie_flags(
    game: G.Game,
    m1: list[np.ndarray],
    tol_mult: float = TIE_TOL_MULT,
    reach_pass1: list[np.ndarray] | None = None,
) -> dict:
    """Compute pre-defined pass-1 tie flags on m_1:
      - zero_m1: max|m_1| <= tol_mult * range at any decision infoset (count >= 2)
      - top_tie: >= 2 actions tied within tol_mult * range of max(m_1) at any decision infoset
      - pos_top_tie: top_tie at a non-zero-m_1 infoset (top_tie and not zero_m1 at that infoset)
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


def run_experiment(
    tag: str,
    seed_range: range,
    n_per_cell: int,
    passes: int,
    save_results: bool = True,
) -> None:
    t_start = time.perf_counter()
    TG.HOME.mkdir(parents=True, exist_ok=True)
    dedup = TG.build_dedup_index(force=False)
    print(f"[T15:{tag}] Dedup index loaded: {dedup.meta}", flush=True)

    targets = {
        ("two_stage", "norot"): n_per_cell,
        ("two_stage", "rot"): n_per_cell,
        ("natural", "norot"): n_per_cell,
        ("natural", "rot"): n_per_cell,
    }
    manifest_path = TG.HOME / f"{tag}_manifest.json"
    if manifest_path.exists():
        print(f"[T15:{tag}] Loading existing manifest {manifest_path}", flush=True)
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = mdata["manifest"]
        draw_stats = mdata["draw_stats"]
    else:
        print(
            f"[T15:{tag}] Drawing games from {seed_range.start}..{seed_range.stop - 1}, targets={targets}",
            flush=True,
        )
        manifest, draw_stats = TG.draw_manifest(dedup, seed_range, targets, verbose=True)
        manifest_path.write_text(
            json.dumps({"draw_stats": draw_stats, "manifest": manifest}, indent=2),
            encoding="utf-8",
        )
        print(f"[T15:{tag}] Draw stats: {json.dumps(draw_stats)}", flush=True)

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
        print(f"[T15:{tag}] Resuming: {len(done_ids)}/{len(manifest)} games already completed", flush=True)

    plans_dir = TG.HOME / f"{tag}_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    for gi, rec in enumerate(manifest):
        gid = rec["id"]
        if gid in done_ids:
            continue
        game = TG.rebuild_game_from_rec(rec)
        sol, status = TG.solve_checked(game)
        if sol is None:
            print(f"[T15:{tag}] WARN skip {gid}: {status}", flush=True)
            continue
        box = TG.exact_box_bounds(game, sol)
        wctx = build_welfare_context(game, sol)
        w_lp = eval_welfare(wctx, sol.x)
        x0 = game.plans(game.uniform())

        arms_res: dict[str, dict] = {}
        arms_welf: dict[str, dict] = {}
        game_runs: list[dict] = []
        game_pairs: list[dict] = []
        game_npz: dict[str, np.ndarray] = {
            "x0": flat_plan(x0),
            "lp_inner": flat_plan(sol.x),
            "opp_uniform": flat_plan(wctx["opps"]["uniform"]),
            "opp_cfr10": flat_plan(wctx["opps"]["cfr10"]),
            "opp_tremble_ne": flat_plan(wctx["opps"]["tremble_ne"]),
            "box_lo": np.concatenate([box["lo"][0][1:], box["lo"][1][1:]]),
            "box_hi": np.concatenate([box["hi"][0][1:], box["hi"][1][1:]]),
            "reached_mask": np.concatenate([box["reached_mask"][0][1:], box["reached_mask"][1][1:]]),
        }

        for arm in ARMS:
            res = run_one_arm(game, arm, passes=passes)
            welf = eval_welfare(wctx, res["x_end_avg"])
            arms_res[arm.name] = res
            arms_welf[arm.name] = welf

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
                "box_diag": box["box_diag"],
                "box_diag_reached": box["box_diag_reached"],
                "n_cells_valid": wctx["n_cells_valid"],
                "n_cells_skipped": wctx["n_cells_skipped"],
                "arm": arm.name,
                "init_mode": arm.init_mode,
                "eps_mult": arm.eps_mult,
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
                "top_tie": tf["top_tie"],
                "pos_top_tie": tf["pos_top_tie"],
                "any_tie": tf["any_tie"],
                "n_zero_m1_total": tf["n_zero_m1_total"],
                "n_top_tie_total": tf["n_top_tie_total"],
                "welfare_mean": welf["welfare_mean"],
                "welfare_strict": welf["welfare_strict"],
                "welfare_pooled": welf["welfare_pooled"],
                "welfare_uniform": welf["welfare_uniform"],
                "welfare_cfr10": welf["welfare_cfr10"],
                "welfare_tremble_ne": welf["welfare_tremble_ne"],
                "share_uniform_p0": welf["share_uniform_p0"],
                "share_uniform_p1": welf["share_uniform_p1"],
                "share_cfr10_p0": welf["share_cfr10_p0"],
                "share_cfr10_p1": welf["share_cfr10_p1"],
                "share_tremble_ne_p0": welf["share_tremble_ne_p0"],
                "share_tremble_ne_p1": welf["share_tremble_ne_p1"],
            })

        # Reference pass-1 tie flags from half_r0 (canonical exact R_0 = 0 pass-1 regrets)
        tf_r0 = arms_res["half_r0"]["tie_flags"]
        tf_sym8 = arms_res["half_sym_1e-8"]["tie_flags"]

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
            "range": wctx["range"],
            "game_value": float(sol.value),
            "box_diag": box["box_diag"],
            "box_diag_reached": box["box_diag_reached"],
            "n_cells_total": wctx["n_cells_total"],
            "n_cells_valid": wctx["n_cells_valid"],
            "n_cells_skipped": wctx["n_cells_skipped"],
            "n_cells_valid_strict": wctx["n_cells_valid_strict"],
            "n_cells_skipped_strict": wctx["n_cells_skipped_strict"],
            "skipped_uniform": wctx["skipped_by_opp"]["uniform"],
            "skipped_cfr10": wctx["skipped_by_opp"]["cfr10"],
            "skipped_tremble_ne": wctx["skipped_by_opp"]["tremble_ne"],
            "denom_uniform_p0_over_range": wctx["denoms"]["uniform"][0] / wctx["range"],
            "denom_uniform_p1_over_range": wctx["denoms"]["uniform"][1] / wctx["range"],
            "denom_cfr10_p0_over_range": wctx["denoms"]["cfr10"][0] / wctx["range"],
            "denom_cfr10_p1_over_range": wctx["denoms"]["cfr10"][1] / wctx["range"],
            "denom_tremble_ne_p0_over_range": wctx["denoms"]["tremble_ne"][0] / wctx["range"],
            "denom_tremble_ne_p1_over_range": wctx["denoms"]["tremble_ne"][1] / wctx["range"],
            "lp_inner_welfare_mean": w_lp["welfare_mean"],
            "lp_inner_welfare_uniform": w_lp["welfare_uniform"],
            "lp_inner_welfare_cfr10": w_lp["welfare_cfr10"],
            "lp_inner_welfare_tremble_ne": w_lp["welfare_tremble_ne"],
            # Pass-1 tie flags from half_r0
            **{f"r0_{k}": v for k, v in tf_r0.items()},
            "sym1e8_zero_m1": tf_sym8["zero_m1"],
            "sym1e8_top_tie": tf_sym8["top_tie"],
        }

        for kind, arm_a, arm_b in PAIR_SPECS:
            ra = arms_res[arm_a]
            rb = arms_res[arm_b]
            wa = arms_welf[arm_a]
            wb = arms_welf[arm_b]
            d_avg = TG.plan_distances(ra["x_end_avg"], rb["x_end_avg"], box)
            d_last = TG.plan_distances(ra["x_end_last"], rb["x_end_last"], box)

            def _diff(k: str) -> float:
                va, vb = wa[k], wb[k]
                if math.isnan(va) or math.isnan(vb):
                    return math.nan
                return va - vb

            game_pairs.append({
                "id": gid,
                "family": rec["family"],
                "trait": rec["trait"],
                "kind": kind,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "all_conv": int(ra["converged"] and rb["converged"]),
                "all_conv_strict": int(ra["converged_strict"] and rb["converged_strict"]),
                "all_conv_last": int(ra["converged_last"] and rb["converged_last"]),
                "has_valid_welfare": int(wctx["n_cells_valid"] >= 1),
                "n_cells_valid": wctx["n_cells_valid"],
                "max_e_avg": max(ra["e_avg"], rb["e_avg"]),
                "max_e_last": max(ra["e_last"], rb["e_last"]),
                "d_box": d_avg["d_box"],
                "d_linf": d_avg["d_linf"],
                "d_box_reached": d_avg["d_box_reached"],
                "d_box_last": d_last["d_box"],
                "jump_005": int(d_avg["d_box"] > JUMP_THRESH),
                "jump_005_reached": int(d_avg["d_box_reached"] > JUMP_THRESH),
                "jump_005_last": int(d_last["d_box"] > JUMP_THRESH),
                "welfare_diff": _diff("welfare_mean"),
                "welfare_diff_strict": _diff("welfare_strict"),
                "welfare_diff_pooled": _diff("welfare_pooled"),
                "welfare_diff_uniform": _diff("welfare_uniform"),
                "welfare_diff_cfr10": _diff("welfare_cfr10"),
                "welfare_diff_tremble_ne": _diff("welfare_tremble_ne"),
                # Attach half_r0 pass-1 tie flags for direct contingency tabulation
                "r0_zero_m1": tf_r0["zero_m1"],
                "r0_zero_m1_p0": tf_r0["zero_m1_p0"],
                "r0_zero_m1_p1": tf_r0["zero_m1_p1"],
                "r0_top_tie": tf_r0["top_tie"],
                "r0_pos_top_tie": tf_r0["pos_top_tie"],
                "r0_any_tie": tf_r0["any_tie"],
                "r0_zero_m1_reached": tf_r0["zero_m1_reached"],
                "r0_top_tie_reached": tf_r0["top_tie_reached"],
                "r0_pos_top_tie_reached": tf_r0["pos_top_tie_reached"],
                "r0_any_tie_reached": tf_r0["any_tie_reached"],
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
                f"[T15:{tag}] {gi + 1}/{len(manifest)} done ({gid} {rec['family']}/{rec['trait']} "
                f"nodes={rec['nodes']} valid_cells={wctx['n_cells_valid']}/6 "
                f"zero_m1={tf_r0['zero_m1']} top_tie={tf_r0['top_tie']}) elapsed={dt_tot:.1f}s",
                flush=True,
            )

    if save_results:
        m_csv = [{k: v for k, v in r.items() if k != "num_key"} for r in manifest]
        write_csv(TG.RESULTS / f"th15-{tag}-manifest.csv", m_csv)
        write_csv(TG.RESULTS / f"th15-{tag}-games.csv", game_rows)
        write_csv(TG.RESULTS / f"th15-{tag}-runs.csv", run_rows)
        write_csv(TG.RESULTS / f"th15-{tag}-pairs.csv", pair_rows)
        meta_path = TG.RESULTS / f"th15-{tag}-meta.json"
        meta_path.write_text(
            json.dumps({
                "tag": tag,
                "seed_start": seed_range.start,
                "seed_end": seed_range.stop - 1,
                "n_per_cell": n_per_cell,
                "passes": passes,
                "conv_tol": CONV_TOL,
                "strict_tol": STRICT_TOL,
                "denom_tol_mult": DENOM_TOL_MULT,
                "denom_strict_mult": DENOM_STRICT_MULT,
                "tie_tol_mult": TIE_TOL_MULT,
                "jump_thresh": JUMP_THRESH,
                "weak_opps": list(WEAK_OPPS),
                "tremble_eps": TREMBLE_EPS,
                "cfr10_passes": CFR10_PASSES,
                "arms": [
                    {
                        "name": a.name,
                        "init_mode": a.init_mode,
                        "eps_mult": a.eps_mult,
                        "rule_lab": a.rule.lab,
                    }
                    for a in ARMS
                ],
                "n_games": len(game_rows),
                "n_runs": len(run_rows),
                "n_pairs": len(pair_rows),
                "dedup_meta": dedup.meta,
                "draw_stats": draw_stats,
                "wall_s": round(time.perf_counter() - t_start, 2),
            }, indent=2),
            encoding="utf-8",
        )
    print(f"[T15:{tag}] FINISHED in {time.perf_counter() - t_start:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--mode", choices=["trial", "test"], default="trial")
    ap.add_argument("--n-per-cell", type=int, default=2)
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
        passes=args.passes,
        save_results=True,
    )


if __name__ == "__main__":
    main()
