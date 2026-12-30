"""Topic T13 resumable runner (invoke inside `th_slot.py --who T13 --most <=600 --gb 6 --`).

Refuses to touch reserved test seeds (966,000-966,599) unless `--confirm-test` is passed.

Subcommands:
  python th13_run.py --confirm-test t13a    # Draw n=16 settled_kappa_pos Oshi-Zumo (966,000-966,489),
                                            # run dcfr:2:0.5:1 vs dcfr:2:0.5:1+ at 10M nodes (3 seeds 966,490-966,492)
  python th13_run.py --confirm-test t13b    # Draw n=12 non-degenerate D_neither_two_stage (966,500-966,599),
                                            # run th09_exact.exe PDCFR+ at eps={1e-1, 1e-1.5, 1e-2}, 5M cap, --stop-below 1e-7
  python th13_run.py --confirm-test read    # Run th13_read.export_all() and print summary
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import th09_games as M9  # noqa: E402
import th13_games as G13  # noqa: E402
import th13_read as R13  # noqa: E402

HOME = G13.HOME
LAB_EXE = Path("F:/claude-hdd-scratch/theory/bin/lab-edf5768.exe")
TH09_EXE = Path("F:/claude-hdd-scratch/theory/T09/th09_exact.exe")
IDLE = 0x40


def _check_stop() -> None:
    if (HOME.parent / "STOP").exists() or (HOME.parent / "STOP-NOW").exists():
        raise SystemExit("STOP file present; aborting.")


def _append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False, lineterminator="\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_lab_sampled_t13a(
    tree_path: Path,
    algo: str,
    seeds: list[int],
    touches: int = G13.T13A_TOUCHES,
    first: int = G13.T13A_FIRST,
    points: int = 1,
    timeout: float = 180.0,
) -> tuple[pd.DataFrame | None, float, bool]:
    """Exact th07_run.py:459-463 unconfounded sampled call at 10M nodes."""
    cmd = [
        str(LAB_EXE), "run",
        "--games", f"file:{tree_path}",
        "--algos", algo,
        "--est", "es+even:opp/predict",
        "--batch", "1000/hold:10",
        "--touches", str(touches),
        "--first", str(first),
        "--points", str(points),
        "--seeds", ",".join(map(str, seeds)),
        "--jobs", "1",
    ]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=IDLE, timeout=timeout)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"lab-edf5768 failed ({algo}): {r.stderr[:400]}")
        df = pd.read_csv(io.StringIO(r.stdout), comment="#")
        return df, wall, False
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, True


def run_t13a() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    G13.TREE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = HOME / "t13a_draw_log.jsonl"
    raw_path = HOME / "t13a_raw.csv"

    # Step 1: Deterministic LP pre-checked draw (or reuse persisted audit log if resuming)
    if log_path.exists():
        audit_log = _load_jsonl(log_path)
        accepted_meta = [r for r in audit_log if r.get("accepted")]
        print(f"T13-A: loaded existing draw audit log ({len(accepted_meta)} accepted / {len(audit_log)} scanned)", flush=True)
    else:
        t0 = time.perf_counter()
        accepted, audit_log = G13.draw_t13a_suite(
            target_n=G13.T13A_TARGET_N,
            start_seed=G13.T13A_GAME_SEED_START,
            end_seed=G13.T13A_GAME_SEED_END,
            tree_dir=G13.TREE_DIR,
        )
        _write_jsonl(log_path, audit_log)
        accepted_meta = [rec for _, rec in accepted]
        dt = time.perf_counter() - t0
        print(f"T13-A: drew {len(accepted_meta)} settled_kappa_pos Oshi-Zumo games from {len(audit_log)} candidates in {dt:.2f}s", flush=True)

    done_trees: set[str] = set()
    if raw_path.exists():
        done_trees = set(pd.read_csv(raw_path, usecols=["tree"])["tree"].astype(str))

    # Step 2: Run unconfounded paired sampled comparison dcfr:2:0.5:1 vs dcfr:2:0.5:1+
    for idx, meta in enumerate(accepted_meta, 1):
        _check_stop()
        tree = meta["tree"]
        if tree in done_trees:
            continue
        tpath = Path(meta["tree_path"])
        assert tpath.exists(), f"Missing tree file {tpath}"
        rows = []
        # Alternate arm execution order by game index to prevent any systematic thermal/cache drift
        arms = [("fading", "dcfr:2:0.5:1"), ("floored", "dcfr:2:0.5:1+")]
        if idx % 2 == 0:
            arms = list(reversed(arms))
        for arm, algo in arms:
            df, wall, cens = run_lab_sampled_t13a(tpath, algo, G13.T13A_SAMPLE_SEEDS)
            if cens or df is None or df.empty:
                rows.append({
                    "tree": tree, "game_seed": meta["seed"], "family": "oshi_zumo",
                    "nodes_tree": meta["nodes"], "rot": meta["rot"], "kappa": meta["kappa"],
                    "arm": arm, "algo": algo, "seed": -1, "nodes": G13.T13A_TOUCHES,
                    "actual_touches": -1, "steps": -1, "seconds": float("nan"),
                    "error": float("nan"), "error_last": float("nan"),
                    "wall_s": wall, "censored": True,
                })
                continue
            for _, r in df.iterrows():
                b_snap = int(min((1_000_000, 10_000_000), key=lambda x: abs(np.log(max(float(r["touches"]), 1.0) / x))))
                rows.append({
                    "tree": tree, "game_seed": meta["seed"], "family": "oshi_zumo",
                    "nodes_tree": meta["nodes"], "rot": meta["rot"], "kappa": meta["kappa"],
                    "arm": arm, "algo": algo, "seed": int(r["seed"]), "nodes": b_snap,
                    "actual_touches": int(r["touches"]), "steps": int(r["steps"]),
                    "seconds": float(r["seconds"]),
                    "error": float(r["nash_conv"]), "error_last": float(r["nash_conv_last"]),
                    "wall_s": wall, "censored": False,
                })
        _append_csv(raw_path, rows)
        # Quick progress log
        rdf = pd.DataFrame(rows)
        ok10 = rdf[(rdf["nodes"] == 10_000_000) & (~rdf["censored"])]
        ef = float(np.exp(np.log(ok10[ok10["arm"] == "fading"]["error"].clip(1e-30)).mean())) if len(ok10) else float("nan")
        er = float(np.exp(np.log(ok10[ok10["arm"] == "floored"]["error"].clip(1e-30)).mean())) if len(ok10) else float("nan")
        print(f"  [{idx:2d}/{len(accepted_meta)}] {tree} nodes={meta['nodes']} kappa={meta['kappa']:.3e} fade10M={ef:.3e} flr10M={er:.3e} ratio={er / max(ef, 1e-30):.3f}", flush=True)


def run_t13b() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    tdir = HOME / "trees_t13b"
    tdir.mkdir(parents=True, exist_ok=True)
    log_path = HOME / "t13b_draw_log.jsonl"
    raw_path = HOME / "t13b_raw.jsonl"

    # Step 1: Deterministic non-degenerate draw scan (966,500-966,599)
    if log_path.exists():
        audit_log = _load_jsonl(log_path)
        accepted = [d for d in audit_log if d.get("ok")]
        print(f"T13-B: loaded existing draw audit log ({len(accepted)} accepted / {len(audit_log)} scanned)", flush=True)
    else:
        accepted, audit_log = G13.draw_t13b_seeds(
            target_n=G13.T13B_TARGET_N,
            start_seed=G13.T13B_SEED_START,
            end_seed=G13.T13B_SEED_END,
        )
        _write_jsonl(log_path, audit_log)
        skipped = [d for d in audit_log if not d.get("ok")]
        print(f"T13-B: drew {len(accepted)} non-degenerate seeds from {len(audit_log)} candidates ({len(skipped)} skipped)", flush=True)
        for sk in skipped:
            print(f"  skipped seed={sk['seed']}: {sk['reason']}", flush=True)

    done_keys = {
        (int(r["seed"]), round(float(r["eps"]), 12), int(r["horizon"]))
        for r in _load_jsonl(raw_path)
    }

    todo = []
    for d in accepted:
        seed = int(d["seed"])
        for eps in G13.T13B_EPS:
            k = (seed, round(float(eps), 12), G13.T13B_HORIZON)
            if k not in done_keys:
                todo.append((seed, float(eps)))

    if not todo:
        print(f"T13-B: already complete ({len(done_keys)} rows)", flush=True)
        return

    with open(raw_path, "a", encoding="utf-8", newline="\n") as out_f:
        for idx, (seed, eps) in enumerate(todo, 1):
            _check_stop()
            g, _alone, _ev_alone, meta = G13.build_d_neither_nondeg(seed, eps, require_nondeg=True)
            tb = tdir / f"d_nondeg_{seed}_{eps:.6g}.th09"
            M9.write_th09_tree(str(tb), g, eps)
            cmd = [
                str(TH09_EXE), "pdcfr+", str(tb), str(G13.T13B_HORIZON),
                "--deltas", "0.1,0.01,1e-3,1e-4",
                "--print-nc",
                "--stop-below", str(G13.T13B_STOP_BELOW),
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, creationflags=IDLE, check=True)
            rec = json.loads(p.stdout.strip())
            rec.update(
                seed=seed, eps=eps, nodes=len(g.nodes), infosets=len(g.owner),
                range=float(g.range), ev_range=meta["ev_range"], ev_raw_span=meta["ev_raw_span"],
                rot_ev=meta["rot"], min_s1_share=meta["min_s1_share"],
                stop_below=G13.T13B_STOP_BELOW,
            )
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            print(
                f"  [{idx:2d}/{len(todo)}] seed={seed} eps={eps:.4g} steps={rec['steps']} "
                f"w01={rec['wait_last'][1]} cens={rec['cens_last'][1]} "
                f"burst={rec['max_burst_last']:.3e}@{rec['max_burst_step']} ms={rec['elapsed_ms']:.0f}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-test", action="store_true", help="Required to touch reserved test seeds 966,000-966,599")
    ap.add_argument("part", choices=["t13a", "t13b", "read", "all"])
    args = ap.parse_args()
    if args.part != "read" and not args.confirm_test:
        sys.exit("Refusing to touch reserved test seeds 966,000-966,599 without --confirm-test.")
    if args.part in ("t13a", "all"):
        run_t13a()
    if args.part in ("t13b", "all"):
        run_t13b()
    if args.part in ("read", "all"):
        out = R13.export_all(HOME, R13.RES)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
