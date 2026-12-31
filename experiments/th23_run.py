"""Topic T23: High-branching external vs outcome sampling — timing benchmark & solver runner.

Protocol (topics/theory/batch-09/T23.md):
  - Pinned Rust binary: F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe (commit cb01a5a).
  - Algorithm: --algos dcfr:2:0.5:1
  - Estimators:
      es: --est es+even:opp/predict
      os: --est os:0.6+even:all/predict
  - Primary matched node-touch discount clock: --batch nodes:5000
    (optional secondary diagnostic: --batch 1000/hold:10 on selected cells)
  - Warmup-run discard (wiki/how-to-run.md): every timing process discards its first sampled run
    to eliminate the one-time 0.04-0.10 s lazy discount-table initialization.
  - Timing: measure median ns/node per (cell, estimator) in alternating rounds (es, os, es, os),
    recording median, smallest, IQR, median/smallest (>1.15 flag per Topic 70 Amend. 4), and
    nodes/traversal.
  - Evaluation: 4 sampling seeds (995801-995804) per (tree, estimator) at exact locked targets
    for T3, T10 (primary), T30, w3, w10 (equal-work), w30 — zero interpolation, single pass
    per (tree, estimator) with --jobs 1 --nc precise.

CLI (run under th_slot.py with C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th23_run.py time --mode trial|main [--clock nodes:5000]
    python experiments/th23_run.py eval --mode trial|main [--clock nodes:5000] [--cells s2_a3,s2_a10,s3_a4]
    python experiments/th23_run.py all  --mode trial|main [--clock nodes:5000]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th23_games as G

RULE = "dcfr:2:0.5:1"
ESTIMATORS = {
    "es": "es+even:opp/predict",
    "os": "os:0.6+even:all/predict",
}
PRIMARY_CLOCK = "nodes:5000"
SECONDARY_CLOCK = "1000/hold:10"

# Sampling seeds from reserved range 995,800-995,899
WARMUP_SEED = 995800
EVAL_SEEDS = [995801, 995802, 995803, 995804]
TIME_SEEDS_TRIAL = [995811, 995812, 995813, 995814]  # 4 warm runs per (cell, est) after discarded 995800
TIME_SEEDS_MAIN = [995821, 995822]                   # 2 alternating rounds x 6 trees = 12 warm runs/cell/est

WORKS = (3, 10, 30)
TIMES = (3, 10, 30)
MIN_TIME_TOUCHES = 2_000_000  # >= ~60 ms per timing run (>> 0.1 ms lab clock resolution)

RAW_COLS = [
    "cell", "stages", "actions", "seed_tree", "game", "tree_hash", "nodes", "payoff_range",
    "clock", "est", "seed", "mark", "target_touches", "steps", "touches", "work",
    "seconds", "nash_conv", "nash_conv_last", "value", "nc_mode",
]


def clock_tag(clock: str) -> str:
    return clock.replace(":", "_").replace("/", "_")


def mode_paths(mode: str, clock: str = PRIMARY_CLOCK) -> dict[str, Path]:
    assert mode in ("trial", "main"), mode
    base = G.HOME / mode
    tag = clock_tag(clock)
    return dict(
        base=base,
        manifest=G.DEFAULT_TRIAL_MANIFEST if mode == "trial" else G.DEFAULT_MAIN_MANIFEST,
        timing=base / f"timing_{tag}.json",
        readings=base / f"readings_{tag}.csv",
    )


def timing_touches_for_cell(cell_games: list[dict]) -> int:
    med_nodes = int(round(statistics.median(g["nodes"] for g in cell_games)))
    return max(10 * med_nodes, MIN_TIME_TOUCHES)


def marks_of(nodes: int, est: str, ns_os: float, ns_es: float) -> dict[str, int]:
    """Exact integer touch targets for equal-work (w3, w10, w30) and equal-wall-time (T3, T10, T30).
    T_k = wall-time for os to reach work k (= k * nodes touches).
    """
    assert est in ("es", "os"), est
    assert nodes > 0 and ns_os > 0.0 and ns_es > 0.0
    out: dict[str, int] = {}
    for w in WORKS:
        out[f"w{w}"] = int(math.ceil(w * nodes))
    ratio = 1.0 if est == "os" else (ns_os / ns_es)
    for t in TIMES:
        out[f"T{t}"] = int(math.ceil(t * nodes * ratio))
    return out


def discard_warmup_row(rows: list[dict], expected_len: int) -> tuple[dict, list[dict]]:
    """Discard row 0 (cold lazy discount-table warmup) and return (warmup_row, kept_rows)."""
    if len(rows) != expected_len:
        raise RuntimeError(f"Expected {expected_len} rows (1 warmup + {expected_len - 1} timed), got {len(rows)}")
    return rows[0], rows[1:]


def run_timing_cell(
    cell: str,
    cell_games: list[dict],
    mode: str,
    clock: str,
    binary: Path = G.LAB_BIN,
) -> dict:
    """Measure warm ns/node for both estimators on a cell, discarding the 1st run of every process."""
    touches = timing_touches_for_cell(cell_games)
    est_records: dict[str, list[dict]] = {"es": [], "os": []}
    warmup_records: dict[str, list[dict]] = {"es": [], "os": []}

    if mode == "trial":
        # 1 tree per cell: 2 alternating rounds (es, os, es, os), each round 1 warmup + 2 timed seeds
        g0 = cell_games[0]["game"]
        seed_rounds = [TIME_SEEDS_TRIAL[:2], TIME_SEEDS_TRIAL[2:]]
        for r_idx, r_seeds in enumerate(seed_rounds):
            for est in ("es", "os"):
                seed_arg = ",".join(str(s) for s in [WARMUP_SEED, *r_seeds])
                out = G.lab_cmd(
                    "run",
                    "--games", g0,
                    "--algos", RULE,
                    "--est", ESTIMATORS[est],
                    "--batch", clock,
                    "--seeds", seed_arg,
                    "--touches", str(touches),
                    "--first", str(touches),
                    "--points", "1",
                    "--jobs", "1",
                    "--nc", "plain",
                    binary=binary,
                )
                rows = G.parse_csv_rows(out)
                warm, kept = discard_warmup_row(rows, expected_len=1 + len(r_seeds))
                assert int(warm["seed"]) == WARMUP_SEED
                warmup_records[est].append(
                    dict(
                        round=r_idx,
                        game=warm["game"],
                        seed=int(warm["seed"]),
                        steps=int(warm["steps"]),
                        touches=int(warm["touches"]),
                        seconds=float(warm["seconds"]),
                    )
                )
                for row in kept:
                    t_nodes = int(row["touches"])
                    steps = int(row["steps"])
                    sec = float(row["seconds"])
                    assert sec > 0.0 and t_nodes >= touches, (cell, est, row)
                    est_records[est].append(
                        dict(
                            round=r_idx,
                            game=row["game"],
                            seed=int(row["seed"]),
                            steps=steps,
                            touches=t_nodes,
                            seconds=sec,
                            ns_per_node=sec * 1e9 / t_nodes,
                            nodes_per_step=t_nodes / steps,
                        )
                    )
    else:
        # Main: 6 trees per cell. 2 alternating rounds (es, os, es, os).
        # Each process runs [G0, G0, G1, G2, G3, G4, G5] on 1 seed with --jobs 1:
        # row 0 (first G0) initializes lazy discount tables and is discarded; rows 1..6 are warm timed runs.
        g_list = [g["game"] for g in cell_games]
        games_arg = ",".join([g_list[0], *g_list])
        for r_idx, r_seed in enumerate(TIME_SEEDS_MAIN):
            for est in ("es", "os"):
                out = G.lab_cmd(
                    "run",
                    "--games", games_arg,
                    "--algos", RULE,
                    "--est", ESTIMATORS[est],
                    "--batch", clock,
                    "--seeds", str(r_seed),
                    "--touches", str(touches),
                    "--first", str(touches),
                    "--points", "1",
                    "--jobs", "1",
                    "--nc", "plain",
                    binary=binary,
                )
                rows = G.parse_csv_rows(out)
                warm, kept = discard_warmup_row(rows, expected_len=1 + len(g_list))
                assert warm["game"] == g_list[0]
                warmup_records[est].append(
                    dict(
                        round=r_idx,
                        game=warm["game"],
                        seed=int(warm["seed"]),
                        steps=int(warm["steps"]),
                        touches=int(warm["touches"]),
                        seconds=float(warm["seconds"]),
                    )
                )
                for expected_g, row in zip(g_list, kept):
                    assert row["game"] == expected_g, (row["game"], expected_g)
                    t_nodes = int(row["touches"])
                    steps = int(row["steps"])
                    sec = float(row["seconds"])
                    assert sec > 0.0 and t_nodes >= touches, (cell, est, row)
                    est_records[est].append(
                        dict(
                            round=r_idx,
                            game=row["game"],
                            seed=int(row["seed"]),
                            steps=steps,
                            touches=t_nodes,
                            seconds=sec,
                            ns_per_node=sec * 1e9 / t_nodes,
                            nodes_per_step=t_nodes / steps,
                        )
                    )

    summary = dict(cell=cell, timing_touches=touches, n_trees=len(cell_games), est={})
    for est in ("es", "os"):
        recs = est_records[est]
        ns_vals = sorted(r["ns_per_node"] for r in recs)
        med = statistics.median(ns_vals)
        lo = min(ns_vals)
        hi = max(ns_vals)
        q25 = statistics.quantiles(ns_vals, n=4)[0] if len(ns_vals) >= 4 else lo
        q75 = statistics.quantiles(ns_vals, n=4)[2] if len(ns_vals) >= 4 else hi
        nodes_per_step = sum(r["touches"] for r in recs) / sum(r["steps"] for r in recs)
        med_over_min = med / lo
        summary["est"][est] = dict(
            n_runs=len(recs),
            median_ns=med,
            smallest_ns=lo,
            largest_ns=hi,
            q25_ns=q25,
            q75_ns=q75,
            iqr_ns=q75 - q25,
            mean_ns=statistics.mean(ns_vals),
            median_over_smallest=med_over_min,
            flag_over_15pct=bool(med_over_min > 1.15),
            nodes_per_step=nodes_per_step,
            warmup_discarded=warmup_records[est],
            runs=recs,
        )
    summary["os_over_es_ns"] = summary["est"]["os"]["median_ns"] / summary["est"]["es"]["median_ns"]
    return summary


def run_timing(mode: str, clock: str = PRIMARY_CLOCK, cells_filter: list[str] | None = None, binary: Path = G.LAB_BIN) -> dict:
    paths = mode_paths(mode, clock)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    by_cell: dict[str, list[dict]] = {}
    for g in manifest["games"]:
        by_cell.setdefault(g["cell"], []).append(g)

    selected_cells = cells_filter or [c["cell"] for c in G.CELLS]
    t0 = time.time()
    result = dict(
        topic="T23",
        mode=mode,
        clock=clock,
        rule=RULE,
        estimators=ESTIMATORS,
        binary=str(binary),
        binary_commit=G.LAB_COMMIT,
        cells={},
    )
    # Preserve existing cell timings if running a subset
    if paths["timing"].exists() and cells_filter is not None:
        existing = json.loads(paths["timing"].read_text(encoding="utf-8"))
        result["cells"].update(existing.get("cells", {}))

    for cell in selected_cells:
        c_res = run_timing_cell(cell, by_cell[cell], mode=mode, clock=clock, binary=binary)
        result["cells"][cell] = c_res
        es = c_res["est"]["es"]
        os_ = c_res["est"]["os"]
        flag = " [>15%]" if (es["flag_over_15pct"] or os_["flag_over_15pct"]) else ""
        print(
            f"  [time:{mode}:{clock}] {cell:6s} "
            f"es={es['median_ns']:5.1f} ns/n (min {es['smallest_ns']:5.1f}, {es['nodes_per_step']:6.1f} n/step) | "
            f"os={os_['median_ns']:5.1f} ns/n (min {os_['smallest_ns']:5.1f}, {os_['nodes_per_step']:5.1f} n/step) | "
            f"os/es={c_res['os_over_es_ns']:.3f}{flag}",
            flush=True,
        )

    result["elapsed_s"] = round(time.time() - t0, 3)
    paths["base"].mkdir(parents=True, exist_ok=True)
    G.atomic_write_text(paths["timing"], json.dumps(result, indent=2) + "\n")
    print(f"[time:{mode}:{clock}] wrote {paths['timing']} in {result['elapsed_s']:.1f}s", flush=True)
    return result


def load_done_pairs(readings_path: Path) -> set[tuple[str, str]]:
    if not readings_path.exists():
        return set()
    done: set[tuple[str, str]] = set()
    counts: dict[tuple[str, str], set[tuple[int, str]]] = {}
    with open(readings_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["game"], row["est"])
            counts.setdefault(key, set()).add((int(row["seed"]), row["mark"]))
    expected = len(EVAL_SEEDS) * (len(WORKS) + len(TIMES))
    for key, seen in counts.items():
        if len(seen) >= expected:
            done.add(key)
    return done


def run_eval(
    mode: str,
    clock: str = PRIMARY_CLOCK,
    cells_filter: list[str] | None = None,
    nc_mode: str = "precise",
    binary: Path = G.LAB_BIN,
) -> Path:
    paths = mode_paths(mode, clock)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    timing = json.loads(paths["timing"].read_text(encoding="utf-8"))

    selected_cells = set(cells_filter) if cells_filter else {c["cell"] for c in G.CELLS}
    games = [g for g in manifest["games"] if g["cell"] in selected_cells]

    readings_path = paths["readings"]
    readings_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_pairs(readings_path)
    if not readings_path.exists():
        with open(readings_path, "w", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=RAW_COLS, lineterminator="\n").writeheader()

    t0 = time.time()
    n_run = 0
    n_skip = 0
    seed_arg = ",".join(str(s) for s in EVAL_SEEDS)

    for g in games:
        cell = g["cell"]
        gname = g["game"]
        nodes = int(g["nodes"])
        t_cell = timing["cells"][cell]
        ns_os = float(t_cell["est"]["os"]["median_ns"])
        ns_es = float(t_cell["est"]["es"]["median_ns"])

        for est in ("es", "os"):
            if (gname, est) in done:
                n_skip += 1
                continue

            marks = marks_of(nodes, est, ns_os, ns_es)
            uniq_targets = sorted(set(marks.values()))
            max_t = uniq_targets[-1]
            extra_t = uniq_targets[:-1]

            cmd = [
                "run",
                "--games", gname,
                "--algos", RULE,
                "--est", ESTIMATORS[est],
                "--batch", clock,
                "--seeds", seed_arg,
                "--touches", str(max_t),
                "--first", str(max_t),
                "--points", "1",
                "--jobs", "1",
                "--nc", nc_mode,
            ]
            if extra_t:
                cmd += ["--at", ",".join(str(x) for x in extra_t)]

            out = G.lab_cmd(*cmd, binary=binary)
            rows = G.parse_csv_rows(out)

            by_seed: dict[int, list[dict]] = {}
            for r in rows:
                by_seed.setdefault(int(r["seed"]), []).append(r)

            out_rows: list[dict] = []
            for s in EVAL_SEEDS:
                s_rows = sorted(by_seed[s], key=lambda x: int(x["touches"]))
                for m_name, m_target in marks.items():
                    hit = next((r for r in s_rows if int(r["touches"]) >= m_target), None)
                    if hit is None:
                        raise RuntimeError(f"Missing checkpoint {m_name} ({m_target}) for {gname} {est} seed={s}")
                    touches_hit = int(hit["touches"])
                    out_rows.append(
                        dict(
                            cell=cell,
                            stages=int(g["stages"]),
                            actions=int(g["actions"]),
                            seed_tree=int(g["seed"]),
                            game=gname,
                            tree_hash=g["tree_hash"],
                            nodes=nodes,
                            payoff_range=float(g["payoff_range"]),
                            clock=clock,
                            est=est,
                            seed=s,
                            mark=m_name,
                            target_touches=m_target,
                            steps=int(hit["steps"]),
                            touches=touches_hit,
                            work=touches_hit / nodes,
                            seconds=float(hit["seconds"]),
                            nash_conv=float(hit["nash_conv"]),
                            nash_conv_last=float(hit["nash_conv_last"]),
                            value=float(hit["value"]),
                            nc_mode=hit.get("nc_mode", nc_mode),
                        )
                    )

            with open(readings_path, "a", encoding="utf-8", newline="\n") as f:
                w = csv.DictWriter(f, fieldnames=RAW_COLS, lineterminator="\n")
                w.writerows(out_rows)
            n_run += 1

            # Compact progress line at T10
            t10_rows = [r for r in out_rows if r["mark"] == "T10"]
            t10_gm = math.exp(sum(math.log(max(r["nash_conv"] / r["payoff_range"], 1e-12)) for r in t10_rows) / len(t10_rows))
            t30_sec = sum(r["seconds"] for r in out_rows if r["mark"] == "T30")
            print(
                f"  [eval:{mode}:{clock}] {cell:6s} seed={g['seed']} {est} "
                f"T10_nc/rng={t10_gm:.4e} T10_work={t10_rows[0]['work']:.2f} "
                f"sum_T30_s={t30_sec:.2f}s ({n_run} done)",
                flush=True,
            )

    elapsed = time.time() - t0
    print(
        f"[eval:{mode}:{clock}] finished {n_run} (tree,est) pairs (skipped {n_skip}) "
        f"in {elapsed:.1f}s -> {readings_path}",
        flush=True,
    )
    return readings_path


def main() -> None:
    p = argparse.ArgumentParser(description="T23 timing benchmark and solver runner")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("time", "eval", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--mode", choices=("trial", "main"), required=True)
        sp.add_argument("--clock", default=PRIMARY_CLOCK)
        sp.add_argument("--cells", default=None, help="Comma-separated cell subset")
        sp.add_argument("--nc", default="precise", choices=("precise", "plain"))

    args = p.parse_args()
    cells = [c.strip() for c in args.cells.split(",") if c.strip()] if args.cells else None
    if args.cmd in ("time", "all"):
        run_timing(args.mode, clock=args.clock, cells_filter=cells)
    if args.cmd in ("eval", "all"):
        run_eval(args.mode, clock=args.clock, cells_filter=cells, nc_mode=args.nc)


if __name__ == "__main__":
    main()
