"""Topic T14: Small-network PPO-with-a-pull runner across game lengths (stages in {2, 4, 8}).

Runs strictly on CPU under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Wraps t94_trainer.learn + t29_learn, patching t29_learn.LAMBDA cleanly per arm (following t89_part2_learn.py).

CLI:
    python th14_run.py --manifest PATH --out DIR --passes 400 --seeds 972001,972002 [--games-filter g1,g2] [--force]
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import torch  # noqa: E402
import t29_learn as L  # noqa: E402
import t94_trainer as T  # noqa: E402

torch.set_num_threads(1)

ARMS = (
    dict(name="weak_short", alpha=0.045, share=0.05, every=100, lam=0.0),
    dict(name="strong_short", alpha=0.10, share=0.05, every=100, lam=0.0),
    dict(name="weak_long", alpha=0.045, share=0.05, every=100, lam=0.95),
    dict(name="strong_long", alpha=0.10, share=0.05, every=100, lam=0.95),
)

DEFAULT_GAMES_PER_PASS = 2000
DEFAULT_PASSES = 300
DEFAULT_TEST_SEEDS = (972001, 972002)

CSV_COLUMNS = [
    "game",
    "stages",
    "game_seed",
    "arm",
    "alpha",
    "share",
    "every",
    "lam",
    "passes",
    "games_per_pass",
    "train_seed",
    "t",
    "level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_arm",
]


def make_options(arm, games_per_pass=DEFAULT_GAMES_PER_PASS):
    spec = (
        f"{arm['name']}=kind:net,noise:1,touch:0,games:{games_per_pass},"
        f"alpha:{arm['alpha']},share:{arm['share']},every:{arm['every']}"
    )
    _, opts = T.options(spec)
    return opts


def run_arm_with_lambda(game, seeds, passes, opts, lam, exact_policies, mixed):
    """Run t94_trainer.learn with t29_learn.LAMBDA cleanly patched and restored."""
    old_lam = L.LAMBDA
    L.LAMBDA = float(lam)
    try:
        t0 = time.process_time()
        rows, policies = T.learn(game, seeds, passes, opts, exact_policies, mixed)
        cpu_s = time.process_time() - t0
        return rows, policies, cpu_s
    finally:
        L.LAMBDA = old_lam


def last_fifth_geomean(rows, passes, seeds):
    """Matches t94_trainer.py lines 476-478: last-20% geometric mean of t % 7 == 0 checkpoints."""
    fifth = [r for r in rows if r[1] > passes * 0.8 and r[1] % 7 == 0]
    if not fifth:
        return [math.nan for _ in seeds], math.nan
    each = []
    for s in seeds:
        vals = [r[2] for r in fifth if r[0] == s]
        each.append(math.exp(sum(math.log(max(v, 1e-17)) for v in vals) / len(vals)))
    gmean = math.exp(sum(math.log(v) for v in each) / len(each))
    return each, gmean


def run_one_game(meta, out_dir, passes, seeds, games_per_pass=DEFAULT_GAMES_PER_PASS, force=False):
    name = meta["game"]
    stages = int(meta["stages"])
    game_seed = int(meta["seed"])
    json_path = meta["json_path"]
    out_csv = Path(out_dir) / f"{name}.csv"
    if out_csv.exists() and not force:
        print(f"[SKIP] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_game_start = time.process_time()
    base = L.Game(json_path)
    # Sanity check normalized range == 2.0 on loaded tensor
    val_range = float((base.value.max() - base.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    exact_cache = {}
    all_rows = []
    for arm in ARMS:
        opts = make_options(arm, games_per_pass=games_per_pass)
        key = (opts["alpha"], opts["every"])
        if key not in exact_cache:
            _, _, _, exact_cache[key] = T.run(
                base, alpha=opts["alpha"], every=opts["every"], passes=passes, keep=set(marks)
            )
        mixed = T.mixed_infosets(base, exact_cache[key][marks[-1]])
        game = L.Game(json_path)
        rows, _, cpu_s = run_arm_with_lambda(
            game, seeds, passes, opts, arm["lam"], exact_cache[key], mixed
        )
        each, gmean = last_fifth_geomean(rows, passes, seeds)
        final_vals = [r[2] for r in rows if r[1] == passes]
        final_gm = (
            math.exp(sum(math.log(max(v, 1e-17)) for v in final_vals) / len(final_vals))
            if final_vals
            else math.nan
        )
        print(
            f"  {name} | {arm['name']:12s} | cpu={cpu_s:5.2f}s | last20_gm={gmean:.4e} "
            f"(seeds {', '.join(f'{x:.3e}' for x in each)}) | final_gm={final_gm:.4e}",
            flush=True,
        )
        for r in rows:
            # r = (seed, t, level, exact_at_mixed, exact_at_others, off_mixed, off_others, norm_bites, moved20, spread, step_mixed)
            all_rows.append(
                dict(
                    game=name,
                    stages=stages,
                    game_seed=game_seed,
                    arm=arm["name"],
                    alpha=arm["alpha"],
                    share=arm["share"],
                    every=arm["every"],
                    lam=arm["lam"],
                    passes=passes,
                    games_per_pass=games_per_pass,
                    train_seed=r[0],
                    t=r[1],
                    level=f"{r[2]:.10e}",
                    spread=f"{r[9]:.6g}",
                    norm_bites=f"{r[7]:.6g}",
                    moved20=f"{r[8]:.6g}",
                    cpu_s_arm=f"{cpu_s:.3f}",
                )
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(all_rows)
    os.replace(tmp_csv, out_csv)
    total_cpu = time.process_time() - t_game_start
    print(f"[DONE] {name}: total_cpu={total_cpu:.2f}s -> {out_csv}", flush=True)
    return total_cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    ap.add_argument("--games-per-pass", type=int, default=DEFAULT_GAMES_PER_PASS)
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_TEST_SEEDS)))
    ap.add_argument("--stages-filter", default=None, help="comma-separated stages, e.g. 2,4,8")
    ap.add_argument("--games-filter", default=None, help="comma-separated game names")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    with open(args.manifest, encoding="utf-8") as f:
        games = list(csv.DictReader(f))

    if args.stages_filter:
        want_s = {int(x) for x in args.stages_filter.split(",")}
        games = [g for g in games if int(g["stages"]) in want_s]
    if args.games_filter:
        want_g = set(args.games_filter.split(","))
        games = [g for g in games if g["game"] in want_g]

    print(
        f"th14_run: {len(games)} games, passes={args.passes}, games_per_pass={args.games_per_pass}, "
        f"seeds={seeds}, arms={[a['name'] for a in ARMS]}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(
            meta,
            args.out,
            passes=args.passes,
            seeds=seeds,
            games_per_pass=args.games_per_pass,
            force=args.force,
        )
    print(f"th14_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
