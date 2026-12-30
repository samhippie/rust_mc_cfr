"""Topic T19 runner: Single-axis mechanistic ablation of DCFR(1.5, 0, 2) + CFR+ directional anchor.

Implements all pre-registered specifications and critic adjustments from
topics/theory/batch-07/T19.md and topics/theory/batch-07/review/pre-run-review.md (§2):
  - 9 Arms on all 48 balanced games (12x4 cells, 15,000 passes = 432 runs):
      1. dcfr_full_r0,    dcfr_full_1e8    : Rule(alpha=1.5, beta=0.0, gamma=2.0, floor=False) = G.RULES["dcfr"]
      2. dcfr_floored_r0, dcfr_floored_1e8 : Rule(alpha=1.5, beta=None, gamma=2.0, floor=True)  (isolates beta=0 vs hard floor)
      3. dcfr_nopos_r0,   dcfr_nopos_1e8   : Rule(alpha=None, beta=0.0, gamma=2.0, floor=False) (isolates alpha=1.5 vs no positive discount)
      4. dcfr_linavg_r0,  dcfr_linavg_1e8  : Rule(alpha=1.5, beta=0.0, gamma=1.0, floor=False) (isolates gamma=2 vs linear avg gamma=1)
      5. cfrplus_1e8                       : G.RULES["plus"] = Rule(floor=True, theta=0.0, gamma=1.0) at S_0 = 1e-8*range (directional anchor)
  - Exact LP box denominator (box_diag, box_max, plus reached-only sensitivity), NO MCMC.
  - Separate non-convergence counts (conv_tol = 1e-3, also log strict_tol = 1e-4); never plugs d=1.0.
  - Pass-1 tie flags (zero_m1, top_tie, zero_m1_reached, top_tie_reached, etc.) logged on every arm
    and cross-checked for exact identity across all 4 r0 arms.
  - Saves compact .npz plans + manifests to F:/claude-hdd-scratch/theory/T19/ and summary CSVs/JSON
    to code/rust_mc_cfr-lab/results/th19-<tag>-*.{csv,json}.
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
import th17_run as T17RUN
import th19_games as TG


@dataclass(frozen=True)
class ArmSpec:
    name: str
    rule_key: str   # "dcfr_full", "dcfr_floored", "dcfr_nopos", "dcfr_linavg", "cfrplus"
    rule: G.Rule
    init_mode: str  # "r0" or "sym"
    eps_mult: float  # s0 = s1 = eps_mult * range when init_mode == "sym"


DCFR_FULL = G.RULES["dcfr"]  # Rule(alpha=1.5, beta=0, gamma=2, floor=False, theta=0.0)
DCFR_FLOORED = G.Rule(alpha=1.5, beta=None, gamma=2.0, floor=True)
DCFR_NOPOS = G.Rule(alpha=None, beta=0.0, gamma=2.0, floor=False)
DCFR_LINAVG = G.Rule(alpha=1.5, beta=0.0, gamma=1.0, floor=False)
CFR_PLUS = G.RULES["plus"]  # Rule(floor=True, theta=0.0, gamma=1.0)

RULE_KEYS_R0: tuple[str, ...] = ("dcfr_full", "dcfr_floored", "dcfr_nopos", "dcfr_linavg")
ABLATION_KEYS: tuple[str, ...] = ("dcfr_floored", "dcfr_nopos", "dcfr_linavg")
ALL_1E8_KEYS: tuple[str, ...] = ("dcfr_full", "dcfr_floored", "dcfr_nopos", "dcfr_linavg", "cfrplus")

ARMS: list[ArmSpec] = [
    ArmSpec("dcfr_full_r0", "dcfr_full", DCFR_FULL, "r0", 0.0),
    ArmSpec("dcfr_full_1e8", "dcfr_full", DCFR_FULL, "sym", 1e-8),
    ArmSpec("dcfr_floored_r0", "dcfr_floored", DCFR_FLOORED, "r0", 0.0),
    ArmSpec("dcfr_floored_1e8", "dcfr_floored", DCFR_FLOORED, "sym", 1e-8),
    ArmSpec("dcfr_nopos_r0", "dcfr_nopos", DCFR_NOPOS, "r0", 0.0),
    ArmSpec("dcfr_nopos_1e8", "dcfr_nopos", DCFR_NOPOS, "sym", 1e-8),
    ArmSpec("dcfr_linavg_r0", "dcfr_linavg", DCFR_LINAVG, "r0", 0.0),
    ArmSpec("dcfr_linavg_1e8", "dcfr_linavg", DCFR_LINAVG, "sym", 1e-8),
    ArmSpec("cfrplus_1e8", "cfrplus", CFR_PLUS, "sym", 1e-8),
]
ARM_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

TIE_TOL_MULT = 1e-12
JUMP_THRESH_005 = 0.05
JUMP_THRESH_002 = 0.02
CONV_TOL = 1e-3
STRICT_TOL = 1e-4

# Pairwise contrasts evaluated on ALL games: (kind, arm_a, arm_b)
PAIR_SPECS: list[tuple[str, str, str]] = [
    # Part T19-A: exact R_0 = 0 vs S_0 = 1e-8 * range per DCFR ablation rule
    ("A_dcfr_full_r0_vs_1e8", "dcfr_full_r0", "dcfr_full_1e8"),
    ("K1_dcfr_floored_r0_vs_1e8", "dcfr_floored_r0", "dcfr_floored_1e8"),
    ("K2_dcfr_nopos_r0_vs_1e8", "dcfr_nopos_r0", "dcfr_nopos_1e8"),
    ("K3_dcfr_linavg_r0_vs_1e8", "dcfr_linavg_r0", "dcfr_linavg_1e8"),
    # Part T19-B: Primary perturbations around dcfr_full at S_0 = 1e-8 * range
    ("K4a_dcfr_floored_vs_full_1e8", "dcfr_floored_1e8", "dcfr_full_1e8"),
    ("K4b_dcfr_nopos_vs_full_1e8", "dcfr_nopos_1e8", "dcfr_full_1e8"),
    ("K4c_dcfr_linavg_vs_full_1e8", "dcfr_linavg_1e8", "dcfr_full_1e8"),
    # Part T19-B: Directional closure toward CFR+ at S_0 = 1e-8 * range
    ("dir_dcfr_full_vs_cfrplus_1e8", "dcfr_full_1e8", "cfrplus_1e8"),
    ("dir_dcfr_floored_vs_cfrplus_1e8", "dcfr_floored_1e8", "cfrplus_1e8"),
    ("dir_dcfr_nopos_vs_cfrplus_1e8", "dcfr_nopos_1e8", "cfrplus_1e8"),
    ("dir_dcfr_linavg_vs_cfrplus_1e8", "dcfr_linavg_1e8", "cfrplus_1e8"),
    # Remaining pairwise 1e8 pairs (completes all C(5,2) = 10 1e8 contrasts)
    ("pair_dcfr_floored_vs_nopos_1e8", "dcfr_floored_1e8", "dcfr_nopos_1e8"),
    ("pair_dcfr_floored_vs_linavg_1e8", "dcfr_floored_1e8", "dcfr_linavg_1e8"),
    ("pair_dcfr_nopos_vs_linavg_1e8", "dcfr_nopos_1e8", "dcfr_linavg_1e8"),
    # Paired R_0 = 0 baselines around dcfr_full_r0
    ("base_dcfr_floored_vs_full_r0", "dcfr_floored_r0", "dcfr_full_r0"),
    ("base_dcfr_nopos_vs_full_r0", "dcfr_nopos_r0", "dcfr_full_r0"),
    ("base_dcfr_linavg_vs_full_r0", "dcfr_linavg_r0", "dcfr_full_r0"),
]

# Reuse identical pure helpers from th17_run
write_csv = T17RUN.write_csv
flat_plan = T17RUN.flat_plan
compute_pass1_tie_flags = T17RUN.compute_pass1_tie_flags
compute_m1_diagnostics = T17RUN.compute_m1_diagnostics
_tie_key_tuple = T17RUN._tie_key_tuple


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
    print(f"[T19:{tag}] Dedup index loaded: {dedup.meta}", flush=True)

    targets = {cell: n_per_cell for cell in TG.CELLS}
    manifest_path = TG.HOME / f"{tag}_manifest.json"
    if manifest_path.exists():
        print(f"[T19:{tag}] Loading existing manifest {manifest_path}", flush=True)
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = mdata["manifest"]
        draw_stats = mdata["draw_stats"]
    else:
        print(
            f"[T19:{tag}] Drawing games from {seed_range.start}..{seed_range.stop - 1}, targets={targets}",
            flush=True,
        )
        manifest, draw_stats = TG.draw_manifest(dedup, seed_range, targets, verbose=True)
        manifest_path.write_text(
            json.dumps({"draw_stats": draw_stats, "manifest": manifest}, indent=2),
            encoding="utf-8",
        )
        print(f"[T19:{tag}] Draw stats: {json.dumps(draw_stats)}", flush=True)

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
        print(f"[T19:{tag}] Resuming: {len(done_ids)}/{len(manifest)} games already completed", flush=True)

    plans_dir = TG.HOME / f"{tag}_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    for gi, rec in enumerate(manifest):
        gid = rec["id"]
        if gid in done_ids:
            continue
        game = TG.rebuild_game_from_rec(rec)
        sol, status = TG.solve_checked(game)
        if sol is None:
            print(f"[T19:{tag}] WARN skip {gid}: {status}", flush=True)
            continue
        box = TG.exact_box_bounds(game, sol)
        x0 = game.plans(game.uniform())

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

        for arm in ARMS:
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
                "box_diag": box["box_diag"],
                "box_diag_reached": box["box_diag_reached"],
                "arm": arm.name,
                "rule_key": arm.rule_key,
                "init_mode": arm.init_mode,
                "eps_mult": arm.eps_mult,
                "rule_lab": arm.rule.lab,
                "passes": passes,
                "elapsed_s": res["elapsed_s"],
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

        # Cross-check pass-1 r0 tie flags across all 4 DCFR ablation rules
        r0_keys = {
            rk: _tie_key_tuple(arms_res[f"{rk}_r0"]["tie_flags"])
            for rk in RULE_KEYS_R0
        }
        r0_identical = len(set(r0_keys.values())) == 1
        tf_r0 = arms_res["dcfr_full_r0"]["tie_flags"]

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
            "range": game.range if game.range > 0 else 1.0,
            "game_value": float(sol.value),
            "box_diag": box["box_diag"],
            "box_max": box["box_max"],
            "box_diag_reached": box["box_diag_reached"],
            "box_max_reached": box["box_max_reached"],
            "r0_tie_flags_identical": int(r0_identical),
            **{f"r0_{k}": v for k, v in tf_r0.items()},
            "dcfr_full_1e8_zero_m1_reached": arms_res["dcfr_full_1e8"]["tie_flags"]["zero_m1_reached"],
            "dcfr_floored_1e8_zero_m1_reached": arms_res["dcfr_floored_1e8"]["tie_flags"]["zero_m1_reached"],
            "dcfr_nopos_1e8_zero_m1_reached": arms_res["dcfr_nopos_1e8"]["tie_flags"]["zero_m1_reached"],
            "dcfr_linavg_1e8_zero_m1_reached": arms_res["dcfr_linavg_1e8"]["tie_flags"]["zero_m1_reached"],
            "cfrplus_1e8_zero_m1_reached": arms_res["cfrplus_1e8"]["tie_flags"]["zero_m1_reached"],
        }

        for kind, arm_a, arm_b in PAIR_SPECS:
            ra = arms_res[arm_a]
            rb = arms_res[arm_b]
            d_avg = TG.plan_distances(ra["x_end_avg"], rb["x_end_avg"], box)
            d_last = TG.plan_distances(ra["x_end_last"], rb["x_end_last"], box)
            tf_ref = ra["tie_flags"] if ra["init_mode"] == "r0" else tf_r0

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
                "max_e_avg": max(ra["e_avg"], rb["e_avg"]),
                "max_e_last": max(ra["e_last"], rb["e_last"]),
                "d_box": d_avg["d_box"],
                "d_linf": d_avg["d_linf"],
                "d_box_reached": d_avg["d_box_reached"],
                "d_box_last": d_last["d_box"],
                "jump_005": int(d_avg["d_box"] > JUMP_THRESH_005),
                "jump_005_reached": int(d_avg["d_box_reached"] > JUMP_THRESH_005),
                "jump_005_last": int(d_last["d_box"] > JUMP_THRESH_005),
                "jump_002": int(d_avg["d_box"] > JUMP_THRESH_002),
                "jump_002_reached": int(d_avg["d_box_reached"] > JUMP_THRESH_002),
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
                f"[T19:{tag}] {gi + 1}/{len(manifest)} done ({gid} {rec['family']}/{rec['trait']} "
                f"nodes={rec['nodes']} zero_m1_r={tf_r0['zero_m1_reached']} r0_eq={int(r0_identical)} "
                f"nopos_e={arms_res['dcfr_nopos_1e8']['e_avg']:.2e}) elapsed={dt_tot:.1f}s",
                flush=True,
            )

    if save_results:
        m_csv = [{k: v for k, v in r.items() if k != "num_key"} for r in manifest]
        write_csv(TG.RESULTS / f"th19-{tag}-manifest.csv", m_csv)
        write_csv(TG.RESULTS / f"th19-{tag}-games.csv", game_rows)
        write_csv(TG.RESULTS / f"th19-{tag}-runs.csv", run_rows)
        write_csv(TG.RESULTS / f"th19-{tag}-pairs.csv", pair_rows)
        meta_path = TG.RESULTS / f"th19-{tag}-meta.json"
        meta_path.write_text(
            json.dumps({
                "tag": tag,
                "seed_start": seed_range.start,
                "seed_end": seed_range.stop - 1,
                "n_per_cell": n_per_cell,
                "passes": passes,
                "conv_tol": CONV_TOL,
                "strict_tol": STRICT_TOL,
                "tie_tol_mult": TIE_TOL_MULT,
                "jump_thresh_005": JUMP_THRESH_005,
                "jump_thresh_002": JUMP_THRESH_002,
                "arms": [
                    {
                        "name": a.name,
                        "rule_key": a.rule_key,
                        "init_mode": a.init_mode,
                        "eps_mult": a.eps_mult,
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
                "wall_s": time.perf_counter() - t_start,
            }, indent=2),
            encoding="utf-8",
        )
    print(f"[T19:{tag}] FINISHED in {time.perf_counter() - t_start:.1f}s", flush=True)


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
