"""Topic T10 runner: Trimmed Equilibrium Selection (HalfPCFR+ vs CFR+, asymmetric sums).

Executes all Batch 2 critic fixes:
  - Card-rename dedup index (via th10_games.build_dedup_index)
  - Exact LP box denominator (`box_diag`, `box_max`, plus reached-only sensitivity)
  - Separate non-convergence counts (`e_avg = nash_conv_avg / range > 1e-3`)
  - Frozen primary rule `HalfPCFR+` (`floor=True, theta=0.5, gamma=2.0`),
    secondary `CFR+` (`floor=True, theta=0.0, gamma=1.0`)
  - Asymmetric initial `sums = [s0 * range, s1 * range]` with `sigma = uniform`,
    `s0/s1 in {0.25, 1.0, 4.0}` (never scales m[p] from R=0; never duplicates RM+)
  - Honest early-stop predictor `x_early(T=100)` vs `x_0` (no `rotations()` at T=100)
  - Raw plans saved to F:/claude-hdd-scratch/theory/T10/<tag>_plans.npz for RT10 recount
  - Summary CSVs exported to code/rust_mc_cfr-lab/results/th10-*.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import th_games as G
import th10_games as TG

RULES: dict[str, G.Rule] = {
    "HalfPCFR+": G.Rule(floor=True, theta=0.5, gamma=2.0),
    "CFR+": G.Rule(floor=True, theta=0.0, gamma=1.0),
}
PRIMARY_RULE = "HalfPCFR+"

RATIOS: list[tuple[str, float, float]] = [
    ("r0.25", 0.25, 1.0),
    ("r1.0", 1.0, 1.0),
    ("r4.0", 4.0, 1.0),
]

EARLY_T = 100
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


def run_one_arm(
    game: G.Game,
    rule_name: str,
    ratio_name: str,
    s0_mult: float,
    s1_mult: float,
    passes: int,
    early_t: int = EARLY_T,
) -> dict:
    """Run one (game, rule, asymmetric initial sums) trajectory and return endpoints & diagnostics."""
    rule = RULES[rule_name]
    r_scale = game.range if game.range > 0 else 1.0
    sigma0 = game.uniform()
    state = G.State(game, rule, sigma=sigma0, sums=[s0_mult * r_scale, s1_mult * r_scale])

    x_early_avg = None
    x_early_last = None
    t0 = time.perf_counter()
    for _ in range(passes):
        state.step()
        if state.t == early_t:
            x_early_avg = game.plans(state.average())
            x_early_last = game.plans(state.current())
    elapsed = time.perf_counter() - t0

    if x_early_avg is None:
        x_early_avg = game.plans(state.average())
        x_early_last = game.plans(state.current())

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
        "rule": rule_name,
        "ratio": ratio_name,
        "s0_mult": s0_mult,
        "s1_mult": s1_mult,
        "passes": passes,
        "early_t": early_t,
        "elapsed_s": elapsed,
        "x_early_avg": x_early_avg,
        "x_early_last": x_early_last,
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
    }


def flat_plan(x: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([x[0][1:], x[1][1:]]).astype(np.float64)


def run_experiment(
    tag: str,
    seed_range: range,
    n_per_cell: int,
    passes: int,
    early_t: int = EARLY_T,
    save_results: bool = True,
) -> None:
    t_start = time.perf_counter()
    TG.HOME.mkdir(parents=True, exist_ok=True)
    dedup = TG.build_dedup_index(force=False)
    print(f"[T10:{tag}] Dedup index loaded: {dedup.meta}", flush=True)

    targets = {
        ("two_stage", "norot"): n_per_cell,
        ("two_stage", "rot"): n_per_cell,
        ("natural", "norot"): n_per_cell,
        ("natural", "rot"): n_per_cell,
    }
    manifest_path = TG.HOME / f"{tag}_manifest.json"
    if manifest_path.exists():
        print(f"[T10:{tag}] Loading existing manifest {manifest_path}", flush=True)
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = mdata["manifest"]
        draw_stats = mdata["draw_stats"]
    else:
        print(f"[T10:{tag}] Drawing games from {seed_range.start}..{seed_range.stop - 1}, targets={targets}", flush=True)
        manifest, draw_stats = TG.draw_manifest(dedup, seed_range, targets, verbose=True)
        manifest_path.write_text(
            json.dumps({"draw_stats": draw_stats, "manifest": manifest}, indent=2),
            encoding="utf-8",
        )
        print(f"[T10:{tag}] Draw stats: {json.dumps(draw_stats)}", flush=True)

    run_rows: list[dict] = []
    pair_rows: list[dict] = []
    saved_plans: dict[str, np.ndarray] = {}

    # Checkpointable JSONL for finished games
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
        print(f"[T10:{tag}] Resuming: {len(done_ids)}/{len(manifest)} games already completed", flush=True)

    plans_dir = TG.HOME / f"{tag}_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    for gi, rec in enumerate(manifest):
        gid = rec["id"]
        if gid in done_ids:
            continue
        game = TG.rebuild_game_from_rec(rec)
        sol, status = TG.solve_checked(game)
        if sol is None:
            print(f"[T10:{tag}] WARN skip {gid}: {status}", flush=True)
            continue
        box = TG.exact_box_bounds(game, sol)
        x0 = game.plans(game.uniform())

        arms: dict[tuple[str, str], dict] = {}
        game_runs: list[dict] = []
        game_pairs: list[dict] = []
        game_npz: dict[str, np.ndarray] = {
            "x0": flat_plan(x0),
            "lp_inner": flat_plan(sol.x),
            "box_lo": np.concatenate([box["lo"][0][1:], box["lo"][1][1:]]),
            "box_hi": np.concatenate([box["hi"][0][1:], box["hi"][1][1:]]),
            "reached_mask": np.concatenate([box["reached_mask"][0][1:], box["reached_mask"][1][1:]]),
        }

        for rname in RULES:
            for rat_name, s0m, s1m in RATIOS:
                res = run_one_arm(game, rname, rat_name, s0m, s1m, passes=passes, early_t=early_t)
                arms[(rname, rat_name)] = res

                # Save compact plans for RT10 recount
                pkey = f"{rname}__{rat_name}"
                game_npz[f"{pkey}__early_avg"] = flat_plan(res["x_early_avg"])
                game_npz[f"{pkey}__early_last"] = flat_plan(res["x_early_last"])
                game_npz[f"{pkey}__end_avg"] = flat_plan(res["x_end_avg"])
                game_npz[f"{pkey}__end_last"] = flat_plan(res["x_end_last"])

                # Distances to x_0, lp_inner, and early-stop predictor x_early(T=100)
                d_x0_end = TG.plan_distances(x0, res["x_end_avg"], box)
                d_early_end = TG.plan_distances(res["x_early_avg"], res["x_end_avg"], box)
                d_x0_end_last = TG.plan_distances(x0, res["x_end_last"], box)
                d_early_end_last = TG.plan_distances(res["x_early_last"], res["x_end_last"], box)
                d_lp_end = TG.plan_distances(sol.x, res["x_end_avg"], box)
                d_out_end = TG.box_outside_dist(res["x_end_avg"], box)
                d_out_last = TG.box_outside_dist(res["x_end_last"], box)

                # Early-stop ratio (only defined when d_box(x_0, x_end) > 1e-9)
                pred_ratio = (
                    d_early_end["d_box"] / d_x0_end["d_box"]
                    if (not math.isnan(d_x0_end["d_box"]) and d_x0_end["d_box"] > 1e-9)
                    else math.nan
                )
                pred_ratio_reached = (
                    d_early_end["d_box_reached"] / d_x0_end["d_box_reached"]
                    if (not math.isnan(d_x0_end["d_box_reached"]) and d_x0_end["d_box_reached"] > 1e-9)
                    else math.nan
                )
                pred_ratio_last = (
                    d_early_end_last["d_box"] / d_x0_end_last["d_box"]
                    if (not math.isnan(d_x0_end_last["d_box"]) and d_x0_end_last["d_box"] > 1e-9)
                    else math.nan
                )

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
                    "rule": rname,
                    "ratio": rat_name,
                    "s0_mult": s0m,
                    "s1_mult": s1m,
                    "passes": passes,
                    "early_t": early_t,
                    "elapsed_s": round(res["elapsed_s"], 4),
                    "nc_avg": res["nc_avg"],
                    "nc_last": res["nc_last"],
                    "e_avg": res["e_avg"],
                    "e_last": res["e_last"],
                    "converged": int(res["converged"]),
                    "converged_strict": int(res["converged_strict"]),
                    "converged_last": int(res["converged_last"]),
                    "d_box_x0_end": d_x0_end["d_box"],
                    "d_box_early_end": d_early_end["d_box"],
                    "d_linf_x0_end": d_x0_end["d_linf"],
                    "d_linf_early_end": d_early_end["d_linf"],
                    "d_box_r_x0_end": d_x0_end["d_box_reached"],
                    "d_box_r_early_end": d_early_end["d_box_reached"],
                    "d_box_lp_end": d_lp_end["d_box"],
                    "d_box_out_end": d_out_end,
                    "d_box_out_last": d_out_last,
                    "pred_ratio": pred_ratio,
                    "pred_ratio_reached": pred_ratio_reached,
                    "pred_ratio_last": pred_ratio_last,
                    "S_end_min": res["S_end_min"],
                    "S_end_med": res["S_end_med"],
                    "S_end_max": res["S_end_max"],
                    "S_end_ratio": res["S_end_ratio"],
                })

        # Pairwise selection metrics (ONLY stored as raw distances; reader gates on convergence!)
        # 1. Within-rule asymmetric initial sums spread (S1)
        for rname in RULES:
            a025 = arms[(rname, "r0.25")]
            a1 = arms[(rname, "r1.0")]
            a4 = arms[(rname, "r4.0")]
            d_025_1 = TG.plan_distances(a025["x_end_avg"], a1["x_end_avg"], box)
            d_1_4 = TG.plan_distances(a1["x_end_avg"], a4["x_end_avg"], box)
            d_025_4 = TG.plan_distances(a025["x_end_avg"], a4["x_end_avg"], box)
            l_025_1 = TG.plan_distances(a025["x_end_last"], a1["x_end_last"], box)
            l_1_4 = TG.plan_distances(a1["x_end_last"], a4["x_end_last"], box)
            l_025_4 = TG.plan_distances(a025["x_end_last"], a4["x_end_last"], box)

            all_conv = a025["converged"] and a1["converged"] and a4["converged"]
            all_conv_strict = a025["converged_strict"] and a1["converged_strict"] and a4["converged_strict"]
            all_conv_last = a025["converged_last"] and a1["converged_last"] and a4["converged_last"]
            game_pairs.append({
                "id": gid,
                "family": rec["family"],
                "trait": rec["trait"],
                "kind": "init_spread",
                "rule": rname,
                "ratio": "all",
                "all_conv": int(all_conv),
                "all_conv_strict": int(all_conv_strict),
                "all_conv_last": int(all_conv_last),
                "max_e_avg": max(a025["e_avg"], a1["e_avg"], a4["e_avg"]),
                "max_e_last": max(a025["e_last"], a1["e_last"], a4["e_last"]),
                "d_box": max(d_025_1["d_box"], d_1_4["d_box"], d_025_4["d_box"]),
                "d_linf": max(d_025_1["d_linf"], d_1_4["d_linf"], d_025_4["d_linf"]),
                "d_box_reached": max(d_025_1["d_box_reached"], d_1_4["d_box_reached"], d_025_4["d_box_reached"]),
                "d_linf_reached": max(d_025_1["d_linf_reached"], d_1_4["d_linf_reached"], d_025_4["d_linf_reached"]),
                "d_box_last": max(l_025_1["d_box"], l_1_4["d_box"], l_025_4["d_box"]),
                "d_box_025_4": d_025_4["d_box"],
                "d_box_025_1": d_025_1["d_box"],
                "d_box_1_4": d_1_4["d_box"],
            })

        # 2. Cross-rule HalfPCFR+ vs CFR+ agreement (S2)
        for rat_name, _, _ in RATIOS:
            ah = arms[("HalfPCFR+", rat_name)]
            ac = arms[("CFR+", rat_name)]
            d_hc = TG.plan_distances(ah["x_end_avg"], ac["x_end_avg"], box)
            l_hc = TG.plan_distances(ah["x_end_last"], ac["x_end_last"], box)
            game_pairs.append({
                "id": gid,
                "family": rec["family"],
                "trait": rec["trait"],
                "kind": "rule_agree",
                "rule": "HalfPCFR+_vs_CFR+",
                "ratio": rat_name,
                "all_conv": int(ah["converged"] and ac["converged"]),
                "all_conv_strict": int(ah["converged_strict"] and ac["converged_strict"]),
                "all_conv_last": int(ah["converged_last"] and ac["converged_last"]),
                "max_e_avg": max(ah["e_avg"], ac["e_avg"]),
                "max_e_last": max(ah["e_last"], ac["e_last"]),
                "d_box": d_hc["d_box"],
                "d_linf": d_hc["d_linf"],
                "d_box_reached": d_hc["d_box_reached"],
                "d_linf_reached": d_hc["d_linf_reached"],
                "d_box_last": l_hc["d_box"],
                "d_box_025_4": math.nan,
                "d_box_025_1": math.nan,
                "d_box_1_4": math.nan,
            })

        np.savez_compressed(plans_dir / f"{gid}.npz", **game_npz)
        with open(done_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"id": gid, "runs": game_runs, "pairs": game_pairs}) + "\n")
        run_rows.extend(game_runs)
        pair_rows.extend(game_pairs)

        dt_tot = time.perf_counter() - t_start
        if (gi + 1) % 5 == 0 or (gi + 1) == len(manifest):
            print(
                f"[T10:{tag}] {gi + 1}/{len(manifest)} done ({gid} {rec['family']}/{rec['trait']} "
                f"nodes={rec['nodes']} box={box['box_diag']:.3f}) elapsed={dt_tot:.1f}s",
                flush=True,
            )

    if save_results:
        # Clean manifest CSV (drop huge num_key string from CSV to keep it compact)
        m_csv = [{k: v for k, v in r.items() if k != "num_key"} for r in manifest]
        write_csv(TG.RESULTS / f"th10-{tag}-manifest.csv", m_csv)
        write_csv(TG.RESULTS / f"th10-{tag}-runs.csv", run_rows)
        write_csv(TG.RESULTS / f"th10-{tag}-pairs.csv", pair_rows)
        meta_path = TG.RESULTS / f"th10-{tag}-meta.json"
        meta_path.write_text(
            json.dumps({
                "tag": tag,
                "seed_start": seed_range.start,
                "seed_end": seed_range.stop - 1,
                "n_per_cell": n_per_cell,
                "passes": passes,
                "early_t": early_t,
                "conv_tol": CONV_TOL,
                "strict_tol": STRICT_TOL,
                "n_games": len(manifest),
                "n_runs": len(run_rows),
                "n_pairs": len(pair_rows),
                "dedup_meta": dedup.meta,
                "draw_stats": draw_stats,
                "wall_s": round(time.perf_counter() - t_start, 2),
            }, indent=2),
            encoding="utf-8",
        )
    print(f"[T10:{tag}] FINISHED in {time.perf_counter() - t_start:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="trial")
    ap.add_argument("--mode", choices=["trial", "test"], default="trial")
    ap.add_argument("--n-per-cell", type=int, default=3)
    ap.add_argument("--passes", type=int, default=5000)
    ap.add_argument("--early-t", type=int, default=EARLY_T)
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
        early_t=args.early_t,
        save_results=True,
    )


if __name__ == "__main__":
    main()
