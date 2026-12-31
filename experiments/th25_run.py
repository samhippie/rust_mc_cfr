"""Topic T25: Deep & ultra-wide external vs outcome sampling — timing benchmark,
plain-vs-precise verification, and solver runner using cached .tree files.

Protocol (topics/theory/batch-10/T25.md & pre-run-review.md):
  - Pinned Rust binary: F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe (commit cb01a5a).
  - Algorithm: --algos dcfr:2:0.5:1
  - Estimators:
      es: --est es+even:opp/predict
      os: --est os:0.6+even:all/predict
  - Matched node-touch discount clock: --batch nodes:5000
  - Cached .tree loading: passes `file:<path>` (`GameTree::load`) everywhere.
  - Timing calibration: discard 1 process-first warmup run; cap `timing_touches = 4_000_000`
    with `1` warm round over all `6` cell `.tree` files per `(cell, estimator)`.
  - Main eval: `3` sampling seeds (`998801-998803`) per `(tree, estimator)`, `--nc plain`
    (cross-checked against `--nc precise` to `<= 1e-12` on the 4-tree trial gate),
    marks `{T1, T3, T10, w10}` (primary `T10`).

CLI (run under th_slot.py --who T25 --gb 4 with C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th25_run.py time      --mode trial|main
    python experiments/th25_run.py eval      --mode trial|main [--nc plain|precise]
    python experiments/th25_run.py verify-nc --mode trial [--seeds 998801,998802,998803]
    python experiments/th25_run.py all       --mode trial|main [--nc plain]
"""

from __future__ import annotations

import argparse
import csv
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

import th25_games as G

RULE = "dcfr:2:0.5:1"
ESTIMATORS = {
    "es": "es+even:opp/predict",
    "os": "os:0.6+even:all/predict",
}
PRIMARY_CLOCK = "nodes:5000"

# Sampling & timing seeds from reserved range 998,800-998,899
WARMUP_SEED = 998800
EVAL_SEEDS = [998801, 998802, 998803]
TIME_SEEDS_TRIAL = [998811, 998812]  # 2 warm seeds on the 1 trial tree after discarded WARMUP_SEED
TIME_SEED_MAIN = 998821              # 1 warm round across all 6 cell .tree files after discarded G0 warmup

WORKS = (10,)
TIMES = (1, 3, 10)
TIMING_TOUCHES = 4_000_000  # Pre-run critic cap (~150-250 ms/run, >1,000x lab 0.1 ms clock resolution)

RAW_COLS = [
    "cell", "stages", "actions", "seed_tree", "game", "tree_hash", "nodes", "payoff_range",
    "clock", "est", "seed", "mark", "target_touches", "steps", "touches", "work",
    "seconds", "nash_conv", "nash_conv_last", "value", "nc_mode",
]


def clock_tag(clock: str) -> str:
    return clock.replace(":", "_").replace("/", "_")


def mode_paths(mode: str, clock: str = PRIMARY_CLOCK, nc_suffix: str = "") -> dict[str, Path]:
    assert mode in ("trial", "main"), mode
    base = G.HOME / mode
    tag = clock_tag(clock) + (f"_{nc_suffix}" if nc_suffix else "")
    return dict(
        base=base,
        manifest=G.DEFAULT_TRIAL_MANIFEST if mode == "trial" else G.DEFAULT_MAIN_MANIFEST,
        timing=base / f"timing_{clock_tag(clock)}.json",
        readings=base / f"readings_{tag}.csv",
        nc_verify=base / f"nc_verify_{clock_tag(clock)}.json",
    )


def timing_touches_for_cell(_cell_games: list[dict]) -> int:
    return TIMING_TOUCHES


def marks_of(nodes: int, est: str, ns_os: float, ns_es: float) -> dict[str, int]:
    """Exact integer touch targets for equal-work (w10) and equal-wall-time (T1, T3, T10).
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
    """Measure warm ns/node for both estimators on a cell using cached .tree files,
    discarding the 1st run of every process (cold lazy discount-table init).
    """
    touches = timing_touches_for_cell(cell_games)
    est_records: dict[str, list[dict]] = {"es": [], "os": []}
    warmup_records: dict[str, list[dict]] = {"es": [], "os": []}

    if mode == "trial":
        # 1 tree per cell: 1 process per estimator with [WARMUP_SEED, *TIME_SEEDS_TRIAL]
        g0 = cell_games[0]
        spec0 = g0["tree_spec"]
        seed_arg = ",".join(str(s) for s in [WARMUP_SEED, *TIME_SEEDS_TRIAL])
        for est in ("es", "os"):
            out = G.lab_cmd(
                "run",
                "--games", spec0,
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
            warm, kept = discard_warmup_row(rows, expected_len=1 + len(TIME_SEEDS_TRIAL))
            assert int(warm["seed"]) == WARMUP_SEED
            warmup_records[est].append(
                dict(
                    round=0,
                    game=g0["game"],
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
                        round=0,
                        game=g0["game"],
                        seed=int(row["seed"]),
                        steps=steps,
                        touches=t_nodes,
                        seconds=sec,
                        ns_per_node=sec * 1e9 / t_nodes,
                        nodes_per_step=t_nodes / steps,
                    )
                )
    else:
        # Main: 6 cached .tree files per cell, 1 warm round (pre-run critic budget cap).
        # Each process runs [G0, G0, G1, G2, G3, G4, G5] on TIME_SEED_MAIN with --jobs 1:
        # row 0 (first G0) warms up lazy discount tables and is discarded; rows 1..6 are warm timed runs.
        spec_list = [g["tree_spec"] for g in cell_games]
        name_list = [g["game"] for g in cell_games]
        games_arg = ",".join([spec_list[0], *spec_list])
        for est in ("es", "os"):
            out = G.lab_cmd(
                "run",
                "--games", games_arg,
                "--algos", RULE,
                "--est", ESTIMATORS[est],
                "--batch", clock,
                "--seeds", str(TIME_SEED_MAIN),
                "--touches", str(touches),
                "--first", str(touches),
                "--points", "1",
                "--jobs", "1",
                "--nc", "plain",
                binary=binary,
            )
            rows = G.parse_csv_rows(out)
            warm, kept = discard_warmup_row(rows, expected_len=1 + len(spec_list))
            assert warm["game"] == spec_list[0], (warm["game"], spec_list[0])
            warmup_records[est].append(
                dict(
                    round=0,
                    game=name_list[0],
                    seed=int(warm["seed"]),
                    steps=int(warm["steps"]),
                    touches=int(warm["touches"]),
                    seconds=float(warm["seconds"]),
                )
            )
            for expected_spec, expected_name, row in zip(spec_list, name_list, kept):
                assert row["game"] == expected_spec, (row["game"], expected_spec)
                t_nodes = int(row["touches"])
                steps = int(row["steps"])
                sec = float(row["seconds"])
                assert sec > 0.0 and t_nodes >= touches, (cell, est, row)
                est_records[est].append(
                    dict(
                        round=0,
                        game=expected_name,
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
        topic="T25",
        mode=mode,
        clock=clock,
        rule=RULE,
        estimators=ESTIMATORS,
        timing_touches_cap=TIMING_TOUCHES,
        binary=str(binary),
        binary_commit=G.LAB_COMMIT,
        cells={},
    )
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


def load_done_pairs(readings_path: Path, seeds: list[int]) -> set[tuple[str, str]]:
    if not readings_path.exists():
        return set()
    done: set[tuple[str, str]] = set()
    counts: dict[tuple[str, str], set[tuple[int, str]]] = {}
    with open(readings_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["game"], row["est"])
            counts.setdefault(key, set()).add((int(row["seed"]), row["mark"]))
    expected = len(seeds) * (len(WORKS) + len(TIMES))
    for key, seen in counts.items():
        if len(seen) >= expected:
            done.add(key)
    return done


def run_eval(
    mode: str,
    clock: str = PRIMARY_CLOCK,
    cells_filter: list[str] | None = None,
    nc_mode: str = "plain",
    seeds: list[int] | None = None,
    nc_suffix: str = "",
    binary: Path = G.LAB_BIN,
) -> Path:
    eval_seeds = list(seeds) if seeds is not None else list(EVAL_SEEDS)
    paths = mode_paths(mode, clock, nc_suffix=nc_suffix)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    timing = json.loads(paths["timing"].read_text(encoding="utf-8"))

    selected_cells = set(cells_filter) if cells_filter else {c["cell"] for c in G.CELLS}
    games = [g for g in manifest["games"] if g["cell"] in selected_cells]

    readings_path = paths["readings"]
    readings_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_pairs(readings_path, eval_seeds)
    if not readings_path.exists():
        with open(readings_path, "w", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=RAW_COLS, lineterminator="\n").writeheader()

    t0 = time.time()
    n_run = 0
    n_skip = 0
    seed_arg = ",".join(str(s) for s in eval_seeds)

    for g in games:
        cell = g["cell"]
        gname = g["game"]
        tree_spec = g["tree_spec"]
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
                "--games", tree_spec,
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

            t_pair = time.time()
            out = G.lab_cmd(*cmd, binary=binary)
            pair_sec = time.time() - t_pair
            rows = G.parse_csv_rows(out)

            by_seed: dict[int, list[dict]] = {}
            for r in rows:
                by_seed.setdefault(int(r["seed"]), []).append(r)

            out_rows: list[dict] = []
            for s in eval_seeds:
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

            t10_rows = [r for r in out_rows if r["mark"] == "T10"]
            t10_gm = math.exp(sum(math.log(max(r["nash_conv"] / r["payoff_range"], 1e-12)) for r in t10_rows) / len(t10_rows))
            print(
                f"  [eval:{mode}:{clock}:{nc_mode}] {cell:6s} seed={g['seed']} {est} "
                f"T10_nc/rng={t10_gm:.4e} T10_work={t10_rows[0]['work']:.2f} "
                f"wall={pair_sec:.2f}s ({n_run} done)",
                flush=True,
            )

    elapsed = time.time() - t0
    print(
        f"[eval:{mode}:{clock}:{nc_mode}] finished {n_run} (tree,est) pairs (skipped {n_skip}) "
        f"in {elapsed:.1f}s -> {readings_path}",
        flush=True,
    )
    return readings_path


def run_verify_nc(
    mode: str = "trial",
    clock: str = PRIMARY_CLOCK,
    seeds: list[int] | None = None,
    binary: Path = G.LAB_BIN,
) -> dict:
    """Cross-check --nc plain vs --nc precise on the trial trees; enforce max |plain - precise| <= 1e-12."""
    check_seeds = list(seeds) if seeds is not None else list(EVAL_SEEDS)
    paths_plain = mode_paths(mode, clock)
    if not paths_plain["readings"].exists():
        raise FileNotFoundError(f"Run plain eval first: {paths_plain['readings']}")

    t0 = time.time()
    prec_path = run_eval(mode, clock=clock, nc_mode="precise", seeds=check_seeds, nc_suffix="precise", binary=binary)
    prec_elapsed = time.time() - t0

    def load_map(p: Path) -> dict[tuple[str, str, int, str], dict]:
        m: dict[tuple[str, str, int, str], dict] = {}
        with open(p, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["game"], r["est"], int(r["seed"]), r["mark"])
                m[key] = r
        return m

    m_plain = load_map(paths_plain["readings"])
    m_prec = load_map(prec_path)

    max_nc_abs = 0.0
    max_nc_norm_abs = 0.0
    max_last_abs = 0.0
    max_last_norm_abs = 0.0
    n_checked = 0
    worst_rec: dict | None = None

    for key, rp in m_prec.items():
        if key not in m_plain:
            raise RuntimeError(f"Missing plain reading for {key}")
        r0 = m_plain[key]
        assert int(r0["steps"]) == int(rp["steps"]), (key, r0["steps"], rp["steps"])
        assert int(r0["touches"]) == int(rp["touches"]), (key, r0["touches"], rp["touches"])
        rng = float(rp["payoff_range"])
        d_nc = abs(float(r0["nash_conv"]) - float(rp["nash_conv"]))
        d_nc_norm = d_nc / rng
        d_last = abs(float(r0["nash_conv_last"]) - float(rp["nash_conv_last"]))
        d_last_norm = d_last / rng
        if d_nc > max_nc_abs:
            max_nc_abs = d_nc
            worst_rec = dict(key=list(key), plain=float(r0["nash_conv"]), precise=float(rp["nash_conv"]), diff=d_nc)
        if d_nc_norm > max_nc_norm_abs:
            max_nc_norm_abs = d_nc_norm
        if d_last > max_last_abs:
            max_last_abs = d_last
        if d_last_norm > max_last_norm_abs:
            max_last_norm_abs = d_last_norm
        n_checked += 1

    overall_max = max(max_nc_abs, max_nc_norm_abs, max_last_abs, max_last_norm_abs)
    passed = overall_max <= 1e-12
    report = dict(
        mode=mode,
        clock=clock,
        seeds=check_seeds,
        n_checkpoints=n_checked,
        precise_elapsed_s=round(prec_elapsed, 3),
        max_nc_abs=max_nc_abs,
        max_nc_norm_abs=max_nc_norm_abs,
        max_last_abs=max_last_abs,
        max_last_norm_abs=max_last_norm_abs,
        overall_max_diff=overall_max,
        threshold=1e-12,
        passed=bool(passed),
        worst_nc_rec=worst_rec,
    )
    G.atomic_write_text(paths_plain["nc_verify"], json.dumps(report, indent=2) + "\n")
    print(
        f"[verify-nc:{mode}] checked={n_checked} checkpoints | "
        f"max|nc|={max_nc_abs:.3e} max|nc/rng|={max_nc_norm_abs:.3e} "
        f"max|last|={max_last_abs:.3e} max|last/rng|={max_last_norm_abs:.3e} | "
        f"PASS={passed} (precise_s={prec_elapsed:.1f}s)",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"plain vs precise verification FAILED: overall_max={overall_max:.3e} > 1e-12")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="T25 timing benchmark, nc verification, and solver runner")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("time", "eval", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--mode", choices=("trial", "main"), required=True)
        sp.add_argument("--clock", default=PRIMARY_CLOCK)
        sp.add_argument("--cells", default=None, help="Comma-separated cell subset")
        sp.add_argument("--nc", default="plain", choices=("plain", "precise"))

    sv = sub.add_parser("verify-nc", help="Cross-check --nc plain vs --nc precise on trial trees")
    sv.add_argument("--mode", choices=("trial",), default="trial")
    sv.add_argument("--clock", default=PRIMARY_CLOCK)
    sv.add_argument("--seeds", default=None, help="Comma-separated seed subset (default: EVAL_SEEDS)")

    args = p.parse_args()
    if args.cmd == "verify-nc":
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else None
        run_verify_nc(args.mode, clock=args.clock, seeds=seeds)
        return

    cells = [c.strip() for c in args.cells.split(",") if c.strip()] if args.cells else None
    if args.cmd in ("time", "all"):
        run_timing(args.mode, clock=args.clock, cells_filter=cells)
    if args.cmd in ("eval", "all"):
        run_eval(args.mode, clock=args.clock, cells_filter=cells, nc_mode=args.nc)


if __name__ == "__main__":
    main()
