"""Topic T26: Entropy regularization (static uniform KL pull, every=10_000, share=0.0) +
matched-sample historical opponent pool vs moving-anchor magnetic pull runner on genuine full
multi-branching 2-stage 5-action 2-type games (NI=104, L=2,500).

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, th22_run.py, or th24_*: imports and reuses
th22_run.learn_with_pool (via th22_run.run_arm / learn_with_pool) directly.

Four pre-registered arms (passes=600, lam=0.95, noise:1, touch:0):
  1. ent045_ctrl:    alpha=0.045, every=10_000, share=0.0,  pool_frac=0.0,  games=128
  2. ent045_pool_eq: alpha=0.045, every=10_000, share=0.0,  pool_frac=0.25, games=144
  3. ent015_pool_eq: alpha=0.015, every=10_000, share=0.0,  pool_frac=0.25, games=144
  4. mag045_ctrl:    alpha=0.045, every=100,    share=0.05, pool_frac=0.0,  games=128

Saves:
  - Per-checkpoint CSV ({game}.csv) covering all t % 7 == 0 and t % 100 == 0 checkpoints
  - Exact float64-normalized behavioral policies at t in {450, 500, 550, 600} ({game}_policies.json)
    plus exact t29_learn.Game.nash_conv at each checkpoint and for the exact uniform Kuhn mixture
    (*_mix, weights 1/4 each) so th26_read.py can cross-verify every single checkpoint and mixture
    against th_games.Game.nash_conv / range to <= 1e-12.

CLI:
    python th26_run.py --manifest PATH --out DIR [--passes 600]
                       [--seeds 1200801,1200802] [--games-filter g1,g2] [--force]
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
import th22_run as R22  # noqa: E402

torch.set_num_threads(1)

LOCKED_LAMBDA = 0.95
DEFAULT_PASSES = 600
DEFAULT_TEST_SEEDS = (1200801, 1200802)
MIX_CKPTS = (450, 500, 550, 600)
UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

STATIC_EVERY = 10_000
POOL_FROM = 50
POOL_EVERY = 25
POOL_SIZE = 16

ARMS = (
    dict(
        name="ent045_ctrl",
        alpha=0.045,
        share=0.0,
        every=STATIC_EVERY,
        lam=LOCKED_LAMBDA,
        games=128,
        pool_frac=0.0,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
    dict(
        name="ent045_pool_eq",
        alpha=0.045,
        share=0.0,
        every=STATIC_EVERY,
        lam=LOCKED_LAMBDA,
        games=144,
        pool_frac=0.25,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
    dict(
        name="ent015_pool_eq",
        alpha=0.015,
        share=0.0,
        every=STATIC_EVERY,
        lam=LOCKED_LAMBDA,
        games=144,
        pool_frac=0.25,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
    dict(
        name="mag045_ctrl",
        alpha=0.045,
        share=0.05,
        every=100,
        lam=LOCKED_LAMBDA,
        games=128,
        pool_frac=0.0,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
)

CSV_COLUMNS = R22.CSV_COLUMNS
make_options = R22.make_options
learn_with_pool = R22.learn_with_pool
run_arm = R22.run_arm
window_geomean = R22.window_geomean


def weighted_plan_mix(plans_list, weights):
    """Exact weighted sum of sequence-form realization plans in float64 PyTorch."""
    assert len(plans_list) == len(weights) and len(plans_list) > 0
    assert abs(sum(weights) - 1.0) <= 1e-12
    out = torch.zeros_like(plans_list[0], dtype=torch.float64)
    for w, pl in zip(weights, plans_list):
        out = out + float(w) * pl.double()
    return out


def run_one_game(meta, out_dir, passes, seeds, force=False):
    name = meta["game"]
    stages = int(meta["stages"])
    actions = int(meta["actions"])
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
        actions=actions,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        mix_ckpts=list(MIX_CKPTS),
        uniform_weights=list(UNIFORM_WEIGHTS),
        seeds=list(seeds),
        arms={},
    )

    for arm in ARMS:
        key = (arm["alpha"], arm["every"])
        if key not in exact_cache:
            _, _, _, exact_cache[key] = T.run(
                base, alpha=arm["alpha"], every=arm["every"], passes=passes, keep=set(marks)
            )
        mixed = T.mixed_infosets(base, exact_cache[key][marks[-1]])
        game = L.Game(json_path)
        rows, _policies, kept, pool_log, cpu_s = run_arm(
            game, seeds, passes, arm, exact_cache[key], mixed, keep_at=MIX_CKPTS
        )

        # Save exact float64-normalized simplex behavioral policies at t in {450, 500, 550, 600}
        # and exact t29_learn uniform Kuhn mixture NashConv
        arm_entry = {}
        mix_ncs = []
        t600_ncs = []
        for idx_s, s in enumerate(seeds):
            ckpts_pol = {}
            t29_ckpt_nc = {}
            plans_for_mix = []
            for ck in MIX_CKPTS:
                pol_raw = kept[ck][idx_s].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                t29_ckpt_nc[str(ck)] = float(game.nash_conv(pol_t))
                plans_for_mix.append(game.plan(pol_t))

            plan_mix = weighted_plan_mix(plans_for_mix, UNIFORM_WEIGHTS)
            pol_mix = game.policy(plan_mix)
            t29_mix_nc = float(game.nash_conv(pol_mix))

            mix_ncs.append(t29_mix_nc)
            t600_ncs.append(t29_ckpt_nc[str(MIX_CKPTS[-1])])
            arm_entry[str(s)] = dict(
                ckpts=ckpts_pol,
                t29_ckpt_nc=t29_ckpt_nc,
                t29_mix_nc=t29_mix_nc,
            )

        saved_policies["arms"][arm["name"]] = dict(
            alpha=arm["alpha"],
            share=arm["share"],
            every=arm["every"],
            games_per_pass=arm["games"],
            pool_frac=arm["pool_frac"],
            pool_from=arm["pool_from"],
            pool_every=arm["pool_every"],
            pool_size=arm["pool_size"],
            pool_snapshots=len(pool_log),
            pool_final_len=pool_log[-1][1] if pool_log else 0,
            seeds=arm_entry,
        )

        _, gm_300, n_300 = window_geomean(rows, 240, 300, seeds)
        _, gm_600, n_600 = window_geomean(rows, passes * 0.8, passes, seeds)
        gm_mix = math.exp(sum(math.log(max(v, 1e-17)) for v in mix_ncs) / len(mix_ncs))
        gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
        print(
            f"  {name} | {arm['name']:14s} (a={arm['alpha']:.3f}, ev={arm['every']:5d}, sh={arm['share']:.2f}, "
            f"g={arm['games']:3d}, pf={arm['pool_frac']:.2f}) | cpu={cpu_s:5.2f}s | "
            f"w300({n_300})={gm_300:.4e} | w600({n_600})={gm_600:.4e} | "
            f"t600={gm_t600:.4e} | mix={gm_mix:.4e} (mix/t600={gm_mix/gm_t600:.3f})",
            flush=True,
        )

        for r in rows:
            all_rows.append(
                dict(
                    game=name,
                    stages=stages,
                    actions=actions,
                    game_seed=game_seed,
                    arm=arm["name"],
                    alpha=arm["alpha"],
                    share=arm["share"],
                    every=arm["every"],
                    lam=arm["lam"],
                    passes=passes,
                    games_per_pass=arm["games"],
                    pool_frac=arm["pool_frac"],
                    pool_from=arm["pool_from"],
                    pool_every=arm["pool_every"],
                    pool_size=arm["pool_size"],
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
        f"th26_run: {len(games)} games, passes={args.passes}, lam={LOCKED_LAMBDA}, "
        f"seeds={seeds}, arms={[a['name'] for a in ARMS]}, mix_ckpts={MIX_CKPTS}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(meta, args.out, passes=args.passes, seeds=seeds, force=args.force)
    print(f"th26_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
