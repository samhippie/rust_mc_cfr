"""Topic T33: Decomposing Neural Sharing on Skewed Rare-Type stages=8 Ladders —
Value-Trunk Decoupling & Input-Sharing 2 x 2 Factorial + Tabular PPO Reference.

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, or any prior experiment files.

Executes ALL 5 native arms through UNMODIFIED t94_trainer.learn (alpha=0.10, every=100,
share=0.01, games=128, passes=600, noise:1, noisy:all, touch:0, continuous linear LR
1 -> 0.1 * lr_0, seeds=1210801,1210802; BOTH L.LAMBDA = 0.95 and L.CLIP wrapped in
try ... finally restoration):
  1. net_shared: kind:net,   value:shared, width:64, rate:0.001    (T20/T31 mag100_s01 baseline)
  2. net_vtable: kind:net,   value:table,  width:64, rate:0.001    (decoupled value table lr=0.003333)
  3. own_shared: kind:own,   value:shared, width:64, rate:0.001    (one-hot inputs eye(64), shared value)
  4. own_vtable: kind:own,   value:table,  width:64, rate:0.001    (both decoupled)
  5. table_ref:  kind:table, value:shared,           rate:0.003333 (pure tabular PPO-with-pull anchor)

Pre-Run Critic B3 runner contract enforced strictly in run_arm_native():
  (a) Loads a FRESH game = L.Game(json_path) per arm so mutating game.inputs never
      contaminates subsequent arms.
  (b) Explicitly sets `if opts["kind"] == "own": game.inputs = torch.eye(game.NI, dtype=torch.float32)`
      before calling T.learn (verifying shape (64, 64) for kind:own and (64, 13) for kind:net).
  (c) Passes a dummy uniform exact_policies dict ({t: uniform for t in marks}) and
      mixed = torch.zeros(game.NI, dtype=torch.bool) (bit-for-bit identical to T.run-fed
      T.learn on ref:own, noisy:all; verified in th33_tests.py).
  (d) Saves per-checkpoint CSV ({game}.csv) AND float64-normalized t = 600 policies
      alongside exact t29_t600_nc = float(game.nash_conv(pol_t)) in {game}_policies.json.

CLI:
    python th33_run.py --manifest PATH --out DIR [--passes 600]
                       [--seeds 1210801,1210802] [--games-filter g1,g2] [--force]
"""

from __future__ import annotations

import argparse
import csv
import io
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
LOCKED_ALPHA = 0.10
LOCKED_EVERY = 100
LOCKED_SHARE = 0.01
DEFAULT_PASSES = 600
GAMES_PER_PASS = 128
DEFAULT_TEST_SEEDS = (1210801, 1210802)

ARMS = (
    dict(
        name="net_shared",
        kind="net",
        value="shared",
        width=64,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="net_vtable",
        kind="net",
        value="table",
        width=64,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="own_shared",
        kind="own",
        value="shared",
        width=64,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="own_vtable",
        kind="own",
        value="table",
        width=64,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="table_ref",
        kind="table",
        value="shared",
        width=64,
        rate=0.003333,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
)

CSV_COLUMNS = [
    "game",
    "stages",
    "game_seed",
    "arm",
    "kind",
    "value_mode",
    "width",
    "rate",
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
    "cpu_s_game",
]


def make_arm_options(arm: dict, games: int | None = None) -> dict:
    """Build exact unmodified t94_trainer options dict for one T33 arm."""
    gpp = int(arm["games"] if games is None else games)
    parts = [
        f"kind:{arm['kind']}",
        f"value:{arm['value']}",
        f"rate:{arm['rate']}",
        "noise:1",
        "noisy:all",
        f"games:{gpp}",
        f"alpha:{arm['alpha']}",
        f"every:{arm['every']}",
        f"share:{arm['share']}",
        "touch:0",
    ]
    if arm["kind"] != "table":
        parts.append(f"width:{arm['width']}")
    spec = f"{arm['name']}=" + ",".join(parts)
    label, opts = T.options(spec)
    assert label == arm["name"]
    assert opts["ref"] == "own" and opts["noisy"] == "all" and opts["touch"] == 0
    return opts


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def run_arm_native(
    json_path: str | Path,
    arm: dict,
    seeds: list[int],
    passes: int,
    games: int | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
):
    """Execute one T33 arm through unmodified t94_trainer.learn obeying B3 runner contract.

    Contract:
      (a) Fresh L.Game(json_path) per arm (zero cross-arm game.inputs mutation leakage).
      (b) Explicit `if opts["kind"] == "own": game.inputs = torch.eye(game.NI, dtype=torch.float32)`.
      (c) Dummy uniform exact_policies dict ({t: uniform for t in marks}) + all-False mixed tensor.
      (d) try ... finally restoration of BOTH L.LAMBDA and L.CLIP (plus L.WIDTH).
    """
    torch.set_num_threads(1)
    opts = make_arm_options(arm, games=games)

    t0 = time.process_time()
    game = L.Game(str(json_path))
    val_range = float((game.value.max() - game.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{json_path}: expected range == 2.0, got {val_range}")

    if opts["kind"] == "own":
        game.inputs = torch.eye(game.NI, dtype=torch.float32)
        assert tuple(game.inputs.shape) == (game.NI, game.NI), (
            f"kind:own expected inputs shape ({game.NI}, {game.NI}), got {tuple(game.inputs.shape)}"
        )
    elif opts["kind"] == "net":
        assert tuple(game.inputs.shape) == (game.NI, 13), (
            f"kind:net expected uncontaminated factored inputs shape ({game.NI}, 13), "
            f"got {tuple(game.inputs.shape)}"
        )

    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
    exact_policies = {t: uniform for t in marks}
    mixed = torch.zeros(game.NI, dtype=torch.bool)

    orig_lambda = L.LAMBDA
    orig_clip = L.CLIP
    orig_width = L.WIDTH
    try:
        L.LAMBDA = LOCKED_LAMBDA
        rows, final_pol = T.learn(
            game,
            list(seeds),
            int(passes),
            opts,
            exact_policies,
            mixed,
            keep=keep,
            keep_at=keep_at,
        )
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width

    cpu_s_arm = time.process_time() - t0
    return game, opts, rows, final_pol, cpu_s_arm


def window_geomean_native(rows, t_lo_excl: float, t_hi_incl: float, seeds: list[int]):
    """Exact log-averaged geometric mean of t % 7 == 0 checkpoints in (t_lo_excl, t_hi_incl]
    from t94_trainer.learn rows (tuple layout: (seed, t, level, ...))."""
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[2] for r in rows if r[0] == s and r[1] % 7 == 0 and t_lo_excl < r[1] <= t_hi_incl]
        counts.add(len(vals))
        per_seed[s] = sum(math.log(max(v, 1e-17)) for v in vals) / len(vals)
    assert len(counts) == 1, f"Inconsistent checkpoint counts across seeds: {counts}"
    gm = math.exp(sum(per_seed.values()) / len(per_seed))
    return per_seed, gm, next(iter(counts))


def run_one_game(meta: dict, out_dir: str | Path, passes: int, seeds: list[int], force: bool = False) -> float:
    name = meta["game"]
    stages = int(meta["stages"])
    game_seed = int(meta["seed"])
    json_path = meta["json_path"]
    out_dir_p = Path(out_dir)
    out_csv = out_dir_p / f"{name}.csv"
    out_pol = out_dir_p / f"{name}_policies.json"
    if out_csv.exists() and out_pol.exists() and not force:
        print(f"[SKIP] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_game_start = time.process_time()
    per_arm_results = []
    saved_arms = {}

    for arm in ARMS:
        arm_name = arm["name"]
        game, opts, rows, final_pol, cpu_s_arm = run_arm_native(
            json_path,
            arm,
            seeds=seeds,
            passes=passes,
            games=arm["games"],
            keep_at=(),
            keep=None,
        )

        if not torch.isfinite(final_pol).all().item():
            raise ValueError(f"Non-finite final policy on {name}/{arm_name}")

        arm_entry = {}
        t600_ncs = []
        for idx_s, s in enumerate(seeds):
            pol_raw = final_pol[idx_s].detach().cpu().double()
            pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
            t29_t600_nc = float(game.nash_conv(pol_t))
            t600_ncs.append(t29_t600_nc)
            arm_entry[str(s)] = dict(
                policy=pol_t.tolist(),
                t29_t600_nc=t29_t600_nc,
            )

        saved_arms[arm_name] = dict(
            kind=arm["kind"],
            value=arm["value"],
            width=arm["width"],
            rate=arm["rate"],
            alpha=arm["alpha"],
            every=arm["every"],
            share=arm["share"],
            games_per_pass=arm["games"],
            input_shape=list(game.inputs.shape),
            cpu_s_arm=round(cpu_s_arm, 4),
            seeds=arm_entry,
        )

        _, gm_300, n_300 = window_geomean_native(rows, 240, 300, seeds)
        _, gm_600, n_600 = window_geomean_native(rows, 480, 600, seeds)
        gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
        print(
            f"  {name} | {arm_name:10s} ({arm['kind']:5s},{arm['value']:6s},lr={arm['rate']:.6g}) | "
            f"w300({n_300})={gm_300:.4e} | w600({n_600})={gm_600:.4e} ({gm_600/gm_300:.3f}x) | "
            f"t600={gm_t600:.4e} | {cpu_s_arm:.2f}s",
            flush=True,
        )
        per_arm_results.append((arm, rows, cpu_s_arm))

    cpu_s_game = time.process_time() - t_game_start

    all_csv_rows = []
    for arm, rows, cpu_s_arm in per_arm_results:
        for row in rows:
            # t94_trainer.learn row layout:
            # 0:seed, 1:t, 2:level, 3:exact_at_mixed, 4:exact_at_others,
            # 5:off_mixed, 6:off_others, 7:norm_bites, 8:moved20, 9:spread, 10:step_mixed
            all_csv_rows.append(
                dict(
                    game=name,
                    stages=stages,
                    game_seed=game_seed,
                    arm=arm["name"],
                    kind=arm["kind"],
                    value_mode=arm["value"],
                    width=arm["width"],
                    rate=arm["rate"],
                    alpha=arm["alpha"],
                    share=arm["share"],
                    every=arm["every"],
                    lam=arm["lam"],
                    passes=passes,
                    games_per_pass=arm["games"],
                    train_seed=row[0],
                    t=row[1],
                    level=f"{row[2]:.10e}",
                    spread=f"{row[9]:.6g}",
                    norm_bites=f"{row[7]:.6g}",
                    moved20=f"{row[8]:.6g}",
                    cpu_s_arm=f"{cpu_s_arm:.3f}",
                    cpu_s_game=f"{cpu_s_game:.3f}",
                )
            )

    saved_policies = dict(
        game=name,
        stages=stages,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        games_per_pass=GAMES_PER_PASS,
        seeds=list(seeds),
        cpu_s_game=round(cpu_s_game, 4),
        arms=saved_arms,
    )

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(all_csv_rows)
    atomic_write_text(out_csv, buf.getvalue())
    atomic_write_text(out_pol, json.dumps(saved_policies))

    total_cpu = time.process_time() - t_game_start
    print(
        f"[DONE] {name}: 5 native arms x {len(seeds)} seeds, total_cpu={total_cpu:.2f}s -> "
        f"{out_csv} + {out_pol.name}",
        flush=True,
    )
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
        f"th33_run: {len(games)} games, passes={args.passes}, lam={LOCKED_LAMBDA}, "
        f"alpha={LOCKED_ALPHA}, every={LOCKED_EVERY}, share={LOCKED_SHARE}, "
        f"games_per_pass={GAMES_PER_PASS}, seeds={seeds}, arms={[a['name'] for a in ARMS]}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(meta, args.out, passes=args.passes, seeds=seeds, force=args.force)
    print(f"th33_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
