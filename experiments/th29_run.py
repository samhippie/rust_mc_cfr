"""Topic T29: Matched exact & sampled (es + os) solver runner for P2-rare & two-sided families.

Runs on the exact manifest of paired rare-threat games (trial: 2 bases x 5 q = 10 games;
main: 16 bases [8 per family] x 5 q = 80 games):

  1. exact   (cfr-lab Python):  lab-cb01a5a.exe --algos plus,pdcfr+/guess:cur:1:0.5 --est full
                                --steps 500000 --first 1 --points 50 --nc plain --jobs 1
                                (NO --stop, so both avg and last-strategy crossings are captured!)
  2. sampled (cfr-lab Python):  lab-cb01a5a.exe --algos dcfr:2:0.5:1 --batch nodes:200
                                --seeds 1204801,1204802,1204803,1204804
                                --touches 290000 --first 290000 --points 1 --at 29000 --nc plain --jobs 1
                                running BOTH:
                                  - es: --est es+even:opp/predict
                                  - os: --est os:0.6+even:all/predict

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe via th_slot.py):
    python experiments/th29_run.py exact   --mode trial|main
    python experiments/th29_run.py sampled --mode trial|main
    python experiments/th29_run.py all     --mode trial|main
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

LAB_BIN = Path("F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe")
HOME = Path("F:/claude-hdd-scratch/theory/T29")

# Exact suite constants (B4: locked up front at 500,000 passes, NO --stop)
EXACT_ALGOS = ("plus", "pdcfr+/guess:cur:1:0.5")
EXACT_STEPS = 500_000
EXACT_POINTS = 50

# Sampled suite constants (seeds from reserved 1,204,801-1,204,804)
SAMPLED_ALGO = "dcfr:2:0.5:1"
SAMPLED_ESTS = (
    ("es", "es+even:opp/predict"),
    ("os", "os:0.6+even:all/predict"),
)
SAMPLED_BATCH = "nodes:200"
SAMPLED_SEEDS = (1204801, 1204802, 1204803, 1204804)
SAMPLED_MARKS = (
    ("w1000", 1_000, 29_000),
    ("w10000", 10_000, 290_000),
)

EXACT_COLS = [
    "family", "base_idx", "base_seed", "q", "q_tag", "game", "tree_hash", "payoff_range",
    "algo", "steps", "nash_conv", "nash_conv_norm", "nash_conv_last", "nash_conv_last_norm",
    "value", "seconds", "nc_mode",
]

SAMPLED_COLS = [
    "family", "base_idx", "base_seed", "q", "q_tag", "game", "tree_hash", "nodes", "payoff_range",
    "algo", "est_tag", "est", "batch", "seed", "mark", "target_work", "target_touches",
    "steps", "touches", "work", "seconds", "nash_conv", "nash_conv_norm",
    "nash_conv_last", "nash_conv_last_norm", "value", "nc_mode",
]


def mode_paths(mode: str, home: Path = HOME) -> dict[str, Path]:
    assert mode in ("trial", "main"), mode
    base = home / mode
    return dict(
        base=base,
        manifest=home / f"{mode}_manifest.json",
        exact_raw=base / "exact_raw.csv",
        exact_timing=base / "exact_timing.json",
        sampled_raw=base / "sampled_raw.csv",
        sampled_timing=base / "sampled_timing.json",
    )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def lab_cmd(*args: str, binary: Path = LAB_BIN) -> str:
    if not binary.exists():
        raise FileNotFoundError(f"Pinned lab binary missing: {binary}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    proc = subprocess.run(
        [str(binary), *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"lab {' '.join(map(str, args))} failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}")
    return proc.stdout


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return [{k.strip(): v.strip() for k, v in row.items() if k is not None} for row in reader]


def run_exact(
    mode: str,
    home: Path = HOME,
    steps: int = EXACT_STEPS,
    points: int = EXACT_POINTS,
    algos: tuple[str, ...] = EXACT_ALGOS,
    binary: Path = LAB_BIN,
    force: bool = False,
) -> Path:
    paths = mode_paths(mode, home=home)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    games = manifest["games"]
    out_csv = paths["exact_raw"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    done_games: set[str] = set()
    if out_csv.exists() and not force:
        counts: dict[str, set[str]] = {}
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                counts.setdefault(r["game"], set()).add(r["algo"])
        for gname, seen_a in counts.items():
            if len(seen_a) >= len(algos):
                done_games.add(gname)
    else:
        with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=EXACT_COLS, lineterminator="\n").writeheader()

    by_group: dict[tuple[str, int], list[dict]] = {}
    for g in games:
        by_group.setdefault((g["family"], int(g["base_idx"])), []).append(g)

    t0 = time.time()
    n_run = 0
    n_skip = 0
    algo_arg = ",".join(algos)

    for (family, b_idx) in sorted(by_group):
        todo = [g for g in by_group[(family, b_idx)] if g["game"] not in done_games]
        n_skip += len(by_group[(family, b_idx)]) - len(todo)
        if not todo:
            continue

        spec_to_meta = {g["tree_spec"]: g for g in todo}
        games_arg = ",".join(g["tree_spec"] for g in todo)
        t_b = time.time()
        out = lab_cmd(
            "run",
            "--games", games_arg,
            "--algos", algo_arg,
            "--est", "full",
            "--steps", str(steps),
            "--first", "1",
            "--points", str(points),
            "--nc", "plain",
            "--jobs", "1",
            binary=binary,
        )
        rows = parse_csv_rows(out)
        if not rows:
            raise RuntimeError(f"Empty exact output for {family} base {b_idx}")

        out_rows = []
        hit_avg: dict[tuple[str, str], int | None] = {}
        hit_last: dict[tuple[str, str], int | None] = {}
        for r in rows:
            meta = spec_to_meta[r["game"]]
            rng = float(meta["payoff_range"])
            nc = float(r["nash_conv"])
            nc_last = float(r["nash_conv_last"])
            st = int(r["steps"])
            al = r["rule"]
            nc_norm = nc / rng
            nc_last_norm = nc_last / rng
            key = (meta["game"], al)
            hit_avg.setdefault(key, None)
            hit_last.setdefault(key, None)
            if hit_avg[key] is None and nc_norm <= 1e-4:
                hit_avg[key] = st
            if hit_last[key] is None and nc_last_norm <= 1e-4:
                hit_last[key] = st
            out_rows.append(
                dict(
                    family=meta["family"],
                    base_idx=int(meta["base_idx"]),
                    base_seed=int(meta["base_seed"]),
                    q=float(meta["q"]),
                    q_tag=meta["q_tag"],
                    game=meta["game"],
                    tree_hash=meta["tree_hash"],
                    payoff_range=rng,
                    algo=al,
                    steps=st,
                    nash_conv=nc,
                    nash_conv_norm=nc_norm,
                    nash_conv_last=nc_last,
                    nash_conv_last_norm=nc_last_norm,
                    value=float(r["value"]),
                    seconds=float(r["seconds"]),
                    nc_mode=r.get("nc_mode", "plain"),
                )
            )

        with open(out_csv, "a", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=EXACT_COLS, lineterminator="\n").writerows(out_rows)
        n_run += len(todo)
        wall_b = time.time() - t_b

        parts = []
        for g in todo:
            p_plus = hit_avg.get((g["game"], "plus"))
            p_pd = hit_avg.get((g["game"], "pdcfr+/guess:cur:1:0.5"))
            p_pdl = hit_last.get((g["game"], "pdcfr+/guess:cur:1:0.5"))
            parts.append(f"{g['q_tag']}:+={p_plus}/pd={p_pd}(L={p_pdl})")
        print(
            f"  [exact:{mode}:{family:9s}] base {b_idx} (seed={todo[0]['base_seed']}) wall={wall_b:.2f}s "
            f"rows={len(out_rows)} | 1e-4: " + " ".join(parts),
            flush=True,
        )

    elapsed = time.time() - t0
    timing = dict(
        topic="T29",
        suite="exact",
        mode=mode,
        n_run=n_run,
        n_skip=n_skip,
        steps=steps,
        points=points,
        algos=list(algos),
        wall_s=round(elapsed, 3),
    )
    atomic_write_text(paths["exact_timing"], json.dumps(timing, indent=2) + "\n")
    print(f"[exact:{mode}] finished {n_run} games (skipped {n_skip}) in {elapsed:.2f}s -> {out_csv}", flush=True)
    return out_csv


def run_sampled(
    mode: str,
    home: Path = HOME,
    seeds: tuple[int, ...] = SAMPLED_SEEDS,
    ests: tuple[tuple[str, str], ...] = SAMPLED_ESTS,
    binary: Path = LAB_BIN,
    force: bool = False,
) -> Path:
    paths = mode_paths(mode, home=home)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    games = manifest["games"]
    out_csv = paths["sampled_raw"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    done_pairs: set[tuple[str, str]] = set()
    if out_csv.exists() and not force:
        counts: dict[tuple[str, str], set[tuple[int, str]]] = {}
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                counts.setdefault((r["game"], r["est_tag"]), set()).add((int(r["seed"]), r["mark"]))
        expected = len(seeds) * len(SAMPLED_MARKS)
        for pair, seen in counts.items():
            if len(seen) >= expected:
                done_pairs.add(pair)
    else:
        with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=SAMPLED_COLS, lineterminator="\n").writeheader()

    by_group: dict[tuple[str, int], list[dict]] = {}
    for g in games:
        by_group.setdefault((g["family"], int(g["base_idx"])), []).append(g)

    t0 = time.time()
    n_run = 0
    n_skip = 0
    seed_arg = ",".join(str(s) for s in seeds)
    max_touches = max(t for _, _, t in SAMPLED_MARKS)
    extra_touches = sorted({t for _, _, t in SAMPLED_MARKS if t < max_touches})

    for (family, b_idx) in sorted(by_group):
        group_games = by_group[(family, b_idx)]
        for est_tag, est_spec in ests:
            todo = [g for g in group_games if (g["game"], est_tag) not in done_pairs]
            n_skip += len(group_games) - len(todo)
            if not todo:
                continue

            games_arg = ",".join(g["tree_spec"] for g in todo)
            cmd = [
                "run",
                "--games", games_arg,
                "--algos", SAMPLED_ALGO,
                "--est", est_spec,
                "--batch", SAMPLED_BATCH,
                "--seeds", seed_arg,
                "--touches", str(max_touches),
                "--first", str(max_touches),
                "--points", "1",
                "--nc", "plain",
                "--jobs", "1",
            ]
            if extra_touches:
                cmd += ["--at", ",".join(str(x) for x in extra_touches)]

            t_b = time.time()
            out = lab_cmd(*cmd, binary=binary)
            rows = parse_csv_rows(out)

            by_gs: dict[tuple[str, int], list[dict]] = {}
            for r in rows:
                by_gs.setdefault((r["game"], int(r["seed"])), []).append(r)

            out_rows = []
            gm_w1000: dict[str, float] = {}
            for g in todo:
                spec = g["tree_spec"]
                nodes = int(g["nodes"])
                rng = float(g["payoff_range"])
                w1k_vals = []
                for s in seeds:
                    s_rows = sorted(by_gs[(spec, s)], key=lambda x: int(x["touches"]))
                    for m_name, m_work, m_touches in SAMPLED_MARKS:
                        hit = next((r for r in s_rows if int(r["touches"]) >= m_touches), None)
                        if hit is None:
                            raise RuntimeError(
                                f"Missing sampled mark {m_name} ({m_touches}) for {g['game']} est={est_tag} seed={s}"
                            )
                        t_hit = int(hit["touches"])
                        nc = float(hit["nash_conv"])
                        nc_last = float(hit["nash_conv_last"])
                        nc_norm = nc / rng
                        if m_name == "w1000":
                            w1k_vals.append(nc_norm)
                        out_rows.append(
                            dict(
                                family=g["family"],
                                base_idx=int(g["base_idx"]),
                                base_seed=int(g["base_seed"]),
                                q=float(g["q"]),
                                q_tag=g["q_tag"],
                                game=g["game"],
                                tree_hash=g["tree_hash"],
                                nodes=nodes,
                                payoff_range=rng,
                                algo=SAMPLED_ALGO,
                                est_tag=est_tag,
                                est=est_spec,
                                batch=SAMPLED_BATCH,
                                seed=s,
                                mark=m_name,
                                target_work=m_work,
                                target_touches=m_touches,
                                steps=int(hit["steps"]),
                                touches=t_hit,
                                work=t_hit / nodes,
                                seconds=float(hit["seconds"]),
                                nash_conv=nc,
                                nash_conv_norm=nc_norm,
                                nash_conv_last=nc_last,
                                nash_conv_last_norm=nc_last / rng,
                                value=float(hit["value"]),
                                nc_mode=hit.get("nc_mode", "plain"),
                            )
                        )
                gm_w1000[g["q_tag"]] = math.exp(sum(math.log(max(v, 1e-17)) for v in w1k_vals) / len(w1k_vals))

            with open(out_csv, "a", encoding="utf-8", newline="\n") as f:
                csv.DictWriter(f, fieldnames=SAMPLED_COLS, lineterminator="\n").writerows(out_rows)
            n_run += len(todo)
            wall_b = time.time() - t_b
            q_str = " ".join(f"{g['q_tag']}={gm_w1000[g['q_tag']]:.3e}" for g in todo)
            print(
                f"  [sampled:{mode}:{family:9s}:{est_tag}] base {b_idx} (seed={todo[0]['base_seed']}) "
                f"wall={wall_b:.2f}s | w1000 nc/rng: {q_str}",
                flush=True,
            )

    elapsed = time.time() - t0
    timing = dict(
        topic="T29",
        suite="sampled",
        mode=mode,
        n_run_game_ests=n_run,
        n_skip_game_ests=n_skip,
        algo=SAMPLED_ALGO,
        ests=[dict(tag=t, spec=s) for t, s in ests],
        batch=SAMPLED_BATCH,
        seeds=list(seeds),
        wall_s=round(elapsed, 3),
    )
    atomic_write_text(paths["sampled_timing"], json.dumps(timing, indent=2) + "\n")
    print(f"[sampled:{mode}] finished {n_run} game-ests (skipped {n_skip}) in {elapsed:.2f}s -> {out_csv}", flush=True)
    return out_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=("exact", "sampled", "all"))
    ap.add_argument("--mode", choices=("trial", "main"), required=True)
    ap.add_argument("--home", type=Path, default=HOME)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.suite in ("exact", "all"):
        run_exact(args.mode, home=args.home, force=args.force)
    if args.suite in ("sampled", "all"):
        run_sampled(args.mode, home=args.home, force=args.force)


if __name__ == "__main__":
    main()
