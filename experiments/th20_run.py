"""Topic T20: Small-network PPO-with-a-pull 2x3 runner under thin rare-type practice
(alpha in {0.045, 0.10} x share in {0.00, 0.01, 0.05}, stages=8 skewed ladders P_TYPE=[0.55,0.25,0.14,0.06],
lambda=0.95 locked, every=100, noise:1, touch:0, games=128 locked [8 games/minibatch], passes=600,
seeds=[986001, 986002]).

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Wraps t94_trainer.learn + t29_learn (zero edits to t94_trainer.py), patching t29_learn.LAMBDA = 0.95 cleanly.
Saves both per-checkpoint CSV ({game}.csv) and exact final float64 policies ({game}_policies.json)
for every (game, arm, seed) so th20_read.py and independent recounters can compute exact dropped_1e3,
dropped_1e2, and per-type cond_expl(t) directly from raw policies.

CLI:
    python th20_run.py --manifest PATH --out DIR [--passes 600] [--games-per-pass 128]
                       [--seeds 986001,986002] [--games-filter g1,g2] [--force]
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

LOCKED_LAMBDA = 0.95
DEFAULT_GAMES_PER_PASS = 128
DEFAULT_PASSES = 600
DEFAULT_TEST_SEEDS = (986001, 986002)

ARMS = (
    dict(name="strong_s00", alpha=0.10, share=0.00, every=100, lam=LOCKED_LAMBDA),
    dict(name="strong_s01", alpha=0.10, share=0.01, every=100, lam=LOCKED_LAMBDA),
    dict(name="strong_s05", alpha=0.10, share=0.05, every=100, lam=LOCKED_LAMBDA),
    dict(name="weak_s00", alpha=0.045, share=0.00, every=100, lam=LOCKED_LAMBDA),
    dict(name="weak_s01", alpha=0.045, share=0.01, every=100, lam=LOCKED_LAMBDA),
    dict(name="weak_s05", alpha=0.045, share=0.05, every=100, lam=LOCKED_LAMBDA),
)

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
        assert abs(L.LAMBDA - float(lam)) <= 1e-12, f"L.LAMBDA patch failed: {L.LAMBDA}"
        t0 = time.process_time()
        rows, policies = T.learn(game, seeds, passes, opts, exact_policies, mixed)
        cpu_s = time.process_time() - t0
        if not torch.isfinite(policies).all().item():
            raise FloatingPointError("Non-finite policy detected after T.learn")
        for r in rows:
            for col_name, val in (("level", r[2]), ("norm_bites", r[7]), ("moved20", r[8]), ("spread", r[9])):
                if val is None or not math.isfinite(float(val)):
                    raise FloatingPointError(f"Non-finite {col_name}={val} at seed={r[0]}, t={r[1]}")
        return rows, policies, cpu_s
    finally:
        L.LAMBDA = old_lam


def window_geomean(rows, t_lo_exclusive, t_hi_inclusive, seeds):
    """Geometric mean of t % 7 == 0 checkpoints in (t_lo_exclusive, t_hi_inclusive], averaged across seeds."""
    sub = [r for r in rows if t_lo_exclusive < r[1] <= t_hi_inclusive and r[1] % 7 == 0]
    if not sub:
        return [math.nan for _ in seeds], math.nan, 0
    each = []
    counts = []
    for s in seeds:
        vals = [r[2] for r in sub if r[0] == s]
        counts.append(len(vals))
        each.append(math.exp(sum(math.log(max(v, 1e-17)) for v in vals) / len(vals)))
    gmean = math.exp(sum(math.log(v) for v in each) / len(each))
    return each, gmean, counts[0]


def run_one_game(meta, out_dir, passes, seeds, games_per_pass=DEFAULT_GAMES_PER_PASS, force=False):
    name = meta["game"]
    stages = int(meta["stages"])
    game_seed = int(meta["seed"])
    json_path = meta["json_path"]
    out_csv = Path(out_dir) / f"{name}.csv"
    out_pol = Path(out_dir) / f"{name}_policies.json"
    if out_csv.exists() and out_pol.exists() and not force:
        print(f"[SKIP] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_game_start = time.process_time()
    base = L.Game(json_path)
    val_range = float((base.value.max() - base.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    exact_cache = {}
    all_rows = []
    saved_policies = dict(
        game=name,
        stages=stages,
        game_seed=game_seed,
        passes=passes,
        games_per_pass=games_per_pass,
        lam=LOCKED_LAMBDA,
        seeds=list(seeds),
        arms={},
    )
    for arm in ARMS:
        opts = make_options(arm, games_per_pass=games_per_pass)
        key = (opts["alpha"], opts["every"])
        if key not in exact_cache:
            _, _, _, exact_cache[key] = T.run(
                base, alpha=opts["alpha"], every=opts["every"], passes=passes, keep=set(marks)
            )
        mixed = T.mixed_infosets(base, exact_cache[key][marks[-1]])
        game = L.Game(json_path)
        rows, policies, cpu_s = run_arm_with_lambda(
            game, seeds, passes, opts, arm["lam"], exact_cache[key], mixed
        )
        pol_list = policies.detach().cpu().double().tolist()
        saved_policies["arms"][arm["name"]] = {str(s): pol_list[i] for i, s in enumerate(seeds)}

        each_600, gm_600, n_600 = window_geomean(rows, passes * 0.8, passes, seeds)
        _, gm_300, n_300 = window_geomean(rows, 240, 300, seeds)
        print(
            f"  {name} | {arm['name']:10s} | cpu={cpu_s:5.2f}s | "
            f"w300({n_300})={gm_300:.4e} | w600({n_600})={gm_600:.4e} "
            f"(seeds {', '.join(f'{x:.3e}' for x in each_600)})",
            flush=True,
        )
        for r in rows:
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

    tmp_pol = out_pol.with_suffix(".json.tmp")
    tmp_pol.write_text(json.dumps(saved_policies), encoding="utf-8")
    os.replace(tmp_pol, out_pol)

    total_cpu = time.process_time() - t_game_start
    print(f"[DONE] {name}: total_cpu={total_cpu:.2f}s -> {out_csv} + {out_pol.name}", flush=True)
    return total_cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    ap.add_argument("--games-per-pass", type=int, default=DEFAULT_GAMES_PER_PASS)
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_TEST_SEEDS)))
    ap.add_argument("--games-filter", default=None, help="comma-separated game names")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    with open(args.manifest, encoding="utf-8") as f:
        games = list(csv.DictReader(f))

    if args.games_filter:
        want_g = set(args.games_filter.split(","))
        games = [g for g in games if g["game"] in want_g]

    print(
        f"th20_run: {len(games)} games, passes={args.passes}, games_per_pass={args.games_per_pass}, "
        f"lam={LOCKED_LAMBDA}, seeds={seeds}, arms={[a['name'] for a in ARMS]}",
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
    print(f"th20_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
