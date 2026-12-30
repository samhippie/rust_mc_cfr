"""Topic T12 runner: Equilibrium Selection from R_0 = 0 / Tiny Starts and Growing-S / Discounted Rules.

Implements all pre-registered specifications and critic fixes from
topics/theory/batch-04/T12.md and review/pre-run-review.md:
  - 6 arms per game (48 balanced games = 12x4 cells = 288 runs, 15,000 passes):
      1. half_r0:       HalfPCFR+ from exact R_0 = 0
      2. cfrplus_r0:    CFR+ from exact R_0 = 0
      3. dcfr_r0:       DCFR(1.5, 0, 2) (G.RULES["dcfr"]) from exact R_0 = 0
      4. lcfr_r0:       Linear CFR+ = Rule(alpha=1.0, beta=None, gamma=1.0, floor=True) from exact R_0 = 0
      5. half_tiny_025: HalfPCFR+ from s0 = 1e-5 * range, s1 = 4e-5 * range (s0/s1 = 0.25)
      6. half_tiny_400: HalfPCFR+ from s0 = 4e-5 * range, s1 = 1e-5 * range (s0/s1 = 4.00)
  - Logs S_0 / max|m_1| per game (both global and per-infoset median/p90/max across
    nonzero-m_1 infosets and equilibrium-reached infosets) to verify low-reach infosets
    are genuinely in the tiny-start regime.
  - Exact LP box denominator (box_diag, box_max, plus reached-only sensitivity), NO MCMC.
  - Separate non-convergence counts (e_avg = nash_conv_avg / range > 1e-3); never plugs d=1.0.
  - Saves compact .npz plans to F:/claude-hdd-scratch/theory/T12/<tag>_plans/ for RT12 recount.
  - Exports CSVs/JSON to code/rust_mc_cfr-lab/results/th12-<tag>-*.csv / .json.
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
import th12_games as TG


@dataclass(frozen=True)
class ArmSpec:
    name: str
    rule: G.Rule
    init_mode: str  # "r0" or "tiny"
    s0_mult: float
    s1_mult: float


HALF_PCFR_PLUS = G.Rule(floor=True, theta=0.5, gamma=2.0)
CFR_PLUS = G.Rule(floor=True, theta=0.0, gamma=1.0)
DCFR_15_0_2 = G.RULES["dcfr"]  # Rule(alpha=1.5, beta=0, gamma=2, floor=False, theta=0.0)
# Critic fix #1: explicitly floored Linear CFR+ (NOT unfloored G.RULES["linear"]!)
LINEAR_CFR_PLUS = G.Rule(alpha=1.0, beta=None, gamma=1.0, floor=True)

ARMS: list[ArmSpec] = [
    ArmSpec("half_r0", HALF_PCFR_PLUS, "r0", 0.0, 0.0),
    ArmSpec("cfrplus_r0", CFR_PLUS, "r0", 0.0, 0.0),
    ArmSpec("dcfr_r0", DCFR_15_0_2, "r0", 0.0, 0.0),
    ArmSpec("lcfr_r0", LINEAR_CFR_PLUS, "r0", 0.0, 0.0),
    ArmSpec("half_tiny_025", HALF_PCFR_PLUS, "tiny", 1e-5, 4e-5),
    ArmSpec("half_tiny_400", HALF_PCFR_PLUS, "tiny", 4e-5, 1e-5),
]
ARM_BY_NAME: dict[str, ArmSpec] = {a.name: a for a in ARMS}

# Pairwise contrasts: (kind, arm_a, arm_b)
PAIR_SPECS: list[tuple[str, str, str]] = [
    # Primary pre-registered contrasts
    ("G1_tiny_asym", "half_tiny_025", "half_tiny_400"),
    ("G2_dcfr_vs_cfrplus", "dcfr_r0", "cfrplus_r0"),
    ("G3_dcfr_vs_half", "dcfr_r0", "half_r0"),
    # Secondary diagnostics requested in T12.md
    ("sec_half_vs_cfrplus", "half_r0", "cfrplus_r0"),
    ("sec_lcfr_vs_cfrplus", "lcfr_r0", "cfrplus_r0"),
    ("sec_dcfr_vs_lcfr", "dcfr_r0", "lcfr_r0"),
    ("sec_lcfr_vs_half", "lcfr_r0", "half_r0"),
    ("sec_tiny025_vs_half_r0", "half_tiny_025", "half_r0"),
    ("sec_tiny400_vs_half_r0", "half_tiny_400", "half_r0"),
]

CONV_TOL = 1e-3
STRICT_TOL = 1e-4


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


def compute_m1_diagnostics(
    game: G.Game,
    m1: list[np.ndarray],
    s0_mult: float,
    s1_mult: float,
    reach_eq: list[np.ndarray] | None = None,
) -> dict:
    """Compute global and per-infoset S_0 / max|m_1| diagnostics after pass 1."""
    r_scale = game.range if game.range > 0 else 1.0
    s_mults = (s0_mult, s1_mult)

    max_p = [float(np.max(np.abs(m1[p][1:]), initial=0.0)) for p in (0, 1)]
    max_global = max(max_p[0], max_p[1])

    info_ratios_all: list[float] = []
    info_ratios_reached: list[float] = []
    min_nonzero_m1 = math.inf
    n_nonzero_infosets = 0
    n_total_infosets = int(game.side[0].m + game.side[1].m)

    for p, side in enumerate(game.side):
        s0_val = s_mults[p] * r_scale
        for k in range(side.m):
            a = int(side.start[k])
            b = a + int(side.count[k])
            mk = float(np.max(np.abs(m1[p][a:b]), initial=0.0))
            if mk > 1e-15:
                n_nonzero_infosets += 1
                if mk < min_nonzero_m1:
                    min_nonzero_m1 = mk
                rat = (s0_val / mk) if s0_val > 0.0 else 0.0
                info_ratios_all.append(rat)
                if reach_eq is not None and reach_eq[p][k] > 1e-12:
                    info_ratios_reached.append(rat)

    if s0_mult == 0.0 and s1_mult == 0.0:
        g_rat = 0.0
        p0_rat = 0.0
        p1_rat = 0.0
    else:
        g_rat = (max(s0_mult, s1_mult) * r_scale / max_global) if max_global > 1e-15 else math.nan
        p0_rat = (s0_mult * r_scale / max_p[0]) if max_p[0] > 1e-15 else math.nan
        p1_rat = (s1_mult * r_scale / max_p[1]) if max_p[1] > 1e-15 else math.nan

    return {
        "max_abs_m1_global_over_range": max_global / r_scale,
        "max_abs_m1_p0_over_range": max_p[0] / r_scale,
        "max_abs_m1_p1_over_range": max_p[1] / r_scale,
        "min_nonzero_m1_over_range": (min_nonzero_m1 / r_scale) if math.isfinite(min_nonzero_m1) else math.nan,
        "n_m1_nonzero_infosets": n_nonzero_infosets,
        "n_total_infosets": n_total_infosets,
        "S0_over_max_m1_global": g_rat,
        "S0_over_max_m1_p0": p0_rat,
        "S0_over_max_m1_p1": p1_rat,
        "S0_over_m1_info_med": float(np.median(info_ratios_all)) if info_ratios_all else math.nan,
        "S0_over_m1_info_p90": float(np.quantile(info_ratios_all, 0.90)) if info_ratios_all else math.nan,
        "S0_over_m1_info_max": float(np.max(info_ratios_all)) if info_ratios_all else math.nan,
        "S0_over_m1_info_reached_max": float(np.max(info_ratios_reached)) if info_ratios_reached else math.nan,
    }


def make_initial_state(game: G.Game, arm: ArmSpec) -> G.State:
    """Create initial State for an arm (exact R_0 = 0 or tiny asymmetric sums)."""
    r_scale = game.range if game.range > 0 else 1.0
    if arm.init_mode == "r0":
        return G.State(game, arm.rule)
    elif arm.init_mode == "tiny":
        return G.State(
            game,
            arm.rule,
            sigma=game.uniform(),
            sums=[arm.s0_mult * r_scale, arm.s1_mult * r_scale],
        )
    raise ValueError(f"unknown init_mode: {arm.init_mode}")


def run_one_arm(
    game: G.Game,
    arm: ArmSpec,
    passes: int,
    reach_eq: list[np.ndarray] | None = None,
) -> dict:
    """Run one (game, arm) trajectory for `passes` iterations and return endpoints & diagnostics."""
    r_scale = game.range if game.range > 0 else 1.0
    state = make_initial_state(game, arm)

    m1_diag = None
    t0 = time.perf_counter()
    for _ in range(passes):
        state.step()
        if state.t == 1:
            m1_diag = compute_m1_diagnostics(game, state.m, arm.s0_mult, arm.s1_mult, reach_eq=reach_eq)
    elapsed = time.perf_counter() - t0

    if m1_diag is None:
        m1_diag = compute_m1_diagnostics(game, state.m, arm.s0_mult, arm.s1_mult, reach_eq=reach_eq)

    x_end_avg = game.plans(state.average())
    x_end_last = game.plans(state.current())
    nc_avg = float(game.nash_conv(x_end_avg))
    nc_last = float(game.nash_conv(x_end_last))
    e_avg = nc_avg / r_scale
    e_last = nc_last / r_scale

    sums_end = state.sums()
    all_sums = np.concatenate([sums_end[0], sums_end[1]])
    pos_sums = all_sums[all_sums > 0]
    s_min = float(pos_sums.min()) if len(pos_sums) else 0.0
    s_max = float(pos_sums.max()) if len(pos_sums) else 0.0
    s_med = float(np.median(pos_sums)) if len(pos_sums) else 0.0

    return {
        "arm": arm.name,
        "init_mode": arm.init_mode,
        "s0_mult": arm.s0_mult,
        "s1_mult": arm.s1_mult,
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
        "S_end_min": s_min / r_scale,
        "S_end_med": s_med / r_scale,
        "S_end_max": s_max / r_scale,
        "S_end_ratio": (s_max / s_min) if s_min > 1e-12 else math.nan,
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
    print(f"[T12:{tag}] Dedup index loaded: {dedup.meta}", flush=True)

    targets = {
        ("two_stage", "norot"): n_per_cell,
        ("two_stage", "rot"): n_per_cell,
        ("natural", "norot"): n_per_cell,
        ("natural", "rot"): n_per_cell,
    }
    manifest_path = TG.HOME / f"{tag}_manifest.json"
    if manifest_path.exists():
        print(f"[T12:{tag}] Loading existing manifest {manifest_path}", flush=True)
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = mdata["manifest"]
        draw_stats = mdata["draw_stats"]
    else:
        print(
            f"[T12:{tag}] Drawing games from {seed_range.start}..{seed_range.stop - 1}, targets={targets}",
            flush=True,
        )
        manifest, draw_stats = TG.draw_manifest(dedup, seed_range, targets, verbose=True)
        manifest_path.write_text(
            json.dumps({"draw_stats": draw_stats, "manifest": manifest}, indent=2),
            encoding="utf-8",
        )
        print(f"[T12:{tag}] Draw stats: {json.dumps(draw_stats)}", flush=True)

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
                run_rows.extend(obj["runs"])
                pair_rows.extend(obj["pairs"])
            except Exception:
                continue
    if done_ids:
        print(f"[T12:{tag}] Resuming: {len(done_ids)}/{len(manifest)} games already completed", flush=True)

    plans_dir = TG.HOME / f"{tag}_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    for gi, rec in enumerate(manifest):
        gid = rec["id"]
        if gid in done_ids:
            continue
        game = TG.rebuild_game_from_rec(rec)
        sol, status = TG.solve_checked(game)
        if sol is None:
            print(f"[T12:{tag}] WARN skip {gid}: {status}", flush=True)
            continue
        box = TG.exact_box_bounds(game, sol)
        reach_eq = [game.reach(p, sol.x) for p in (0, 1)]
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
            res = run_one_arm(game, arm, passes=passes, reach_eq=reach_eq)
            arms_res[arm.name] = res

            game_npz[f"{arm.name}__end_avg"] = flat_plan(res["x_end_avg"])
            game_npz[f"{arm.name}__end_last"] = flat_plan(res["x_end_last"])

            d_x0_end = TG.plan_distances(x0, res["x_end_avg"], box)
            d_lp_end = TG.plan_distances(sol.x, res["x_end_avg"], box)
            d_out_end = TG.box_outside_dist(res["x_end_avg"], box)
            d_out_last = TG.box_outside_dist(res["x_end_last"], box)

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
                "box_max": box["box_max"],
                "box_diag_reached": box["box_diag_reached"],
                "box_max_reached": box["box_max_reached"],
                "arm": arm.name,
                "init_mode": arm.init_mode,
                "rule_lab": arm.rule.lab,
                "s0_mult": arm.s0_mult,
                "s1_mult": arm.s1_mult,
                "passes": passes,
                "elapsed_s": round(res["elapsed_s"], 4),
                "nc_avg": res["nc_avg"],
                "nc_last": res["nc_last"],
                "e_avg": res["e_avg"],
                "e_last": res["e_last"],
                "converged": int(res["converged"]),
                "converged_strict": int(res["converged_strict"]),
                "converged_last": int(res["converged_last"]),
                "d_box_x0_end": d_x0_end["d_box"],
                "d_linf_x0_end": d_x0_end["d_linf"],
                "d_box_r_x0_end": d_x0_end["d_box_reached"],
                "d_box_lp_end": d_lp_end["d_box"],
                "d_linf_lp_end": d_lp_end["d_linf"],
                "d_box_r_lp_end": d_lp_end["d_box_reached"],
                "d_box_out_end": d_out_end,
                "d_box_out_last": d_out_last,
                "S_end_min": res["S_end_min"],
                "S_end_med": res["S_end_med"],
                "S_end_max": res["S_end_max"],
                "S_end_ratio": res["S_end_ratio"],
                "max_abs_m1_global_over_range": res["max_abs_m1_global_over_range"],
                "max_abs_m1_p0_over_range": res["max_abs_m1_p0_over_range"],
                "max_abs_m1_p1_over_range": res["max_abs_m1_p1_over_range"],
                "min_nonzero_m1_over_range": res["min_nonzero_m1_over_range"],
                "n_m1_nonzero_infosets": res["n_m1_nonzero_infosets"],
                "n_total_infosets": res["n_total_infosets"],
                "S0_over_max_m1_global": res["S0_over_max_m1_global"],
                "S0_over_max_m1_p0": res["S0_over_max_m1_p0"],
                "S0_over_max_m1_p1": res["S0_over_max_m1_p1"],
                "S0_over_m1_info_med": res["S0_over_m1_info_med"],
                "S0_over_m1_info_p90": res["S0_over_m1_info_p90"],
                "S0_over_m1_info_max": res["S0_over_m1_info_max"],
                "S0_over_m1_info_reached_max": res["S0_over_m1_info_reached_max"],
            })

        # Pairwise contrasts (raw distances only; reader gates strictly on convergence)
        for kind, arm_a, arm_b in PAIR_SPECS:
            ra = arms_res[arm_a]
            rb = arms_res[arm_b]
            d_avg = TG.plan_distances(ra["x_end_avg"], rb["x_end_avg"], box)
            d_last = TG.plan_distances(ra["x_end_last"], rb["x_end_last"], box)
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
                "d_linf_reached": d_avg["d_linf_reached"],
                "d_box_last": d_last["d_box"],
                "d_linf_last": d_last["d_linf"],
            })

        np.savez_compressed(plans_dir / f"{gid}.npz", **game_npz)
        with open(done_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"id": gid, "runs": game_runs, "pairs": game_pairs}) + "\n")
        run_rows.extend(game_runs)
        pair_rows.extend(game_pairs)

        dt_tot = time.perf_counter() - t_start
        if (gi + 1) % 4 == 0 or (gi + 1) == len(manifest):
            print(
                f"[T12:{tag}] {gi + 1}/{len(manifest)} done ({gid} {rec['family']}/{rec['trait']} "
                f"nodes={rec['nodes']} box={box['box_diag']:.3f}) elapsed={dt_tot:.1f}s",
                flush=True,
            )

    if save_results:
        m_csv = [{k: v for k, v in r.items() if k != "num_key"} for r in manifest]
        write_csv(TG.RESULTS / f"th12-{tag}-manifest.csv", m_csv)
        write_csv(TG.RESULTS / f"th12-{tag}-runs.csv", run_rows)
        write_csv(TG.RESULTS / f"th12-{tag}-pairs.csv", pair_rows)
        meta_path = TG.RESULTS / f"th12-{tag}-meta.json"
        meta_path.write_text(
            json.dumps({
                "tag": tag,
                "seed_start": seed_range.start,
                "seed_end": seed_range.stop - 1,
                "n_per_cell": n_per_cell,
                "passes": passes,
                "conv_tol": CONV_TOL,
                "strict_tol": STRICT_TOL,
                "arms": [
                    {
                        "name": a.name,
                        "init_mode": a.init_mode,
                        "s0_mult": a.s0_mult,
                        "s1_mult": a.s1_mult,
                        "rule_lab": a.rule.lab,
                    }
                    for a in ARMS
                ],
                "n_games": len(manifest),
                "n_runs": len(run_rows),
                "n_pairs": len(pair_rows),
                "dedup_meta": dedup.meta,
                "draw_stats": draw_stats,
                "wall_s": round(time.perf_counter() - t_start, 2),
            }, indent=2),
            encoding="utf-8",
        )
    print(f"[T12:{tag}] FINISHED in {time.perf_counter() - t_start:.1f}s", flush=True)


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
