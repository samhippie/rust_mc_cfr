"""Topic T28: Long-horizon (passes=1,200) & annealed entropy (0.045 -> 0.005) vs static entropy
(0.045) and moving-anchor magnetic pull (alpha in {0.045, 0.10}, every=100, share=0.05) on genuine
full multi-branching 2-stage 5-action 2-type games (NI=104, L=2,500).

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, th22_*, th24_*, th26_*, or th27_*.

Batches all 4 arms x 2 training seeds = R = 8 independent pure-self-play runs (pool_frac = 0.0,
games = 128, lam = 0.95, continuous linear LR 1 -> 0.1 * lr_0 over 1..1,200) side-by-side in one
Network(game, seeds) call per game with exact bit-for-bit parity guards:
  - Per-run reference refresh: if t % every_r[r] == 0: reference[r] = old[r].clone()
  - Bypass T.with_share whenever share_r[r] == 0.0 (avoiding 1-ULP exp().log() float32 drift)
  - Skip T.run(...) exact solver tracking (exact_policies=None, mixed=None)

Four pre-registered arms (passes=1,200, games=128, lam=0.95, noise:1, touch:0):
  1. ent045_static: c_ent = 0.045 constant (every=10_000, share=0.0)
  2. ent045_anneal: every=10_000, share=0.0, c_ent(t) = 0.045 (t<=600),
                    0.045 + (0.005 - 0.045) * (t - 600) / 400 (601<=t<=1000), 0.005 (t>=1001)
  3. mag045:        alpha = 0.045, every=100, share=0.05
  4. mag100:        alpha = 0.10,  every=100, share=0.05

Saves:
  - Per-checkpoint CSV ({game}.csv) covering all t % 7 == 0 and t % 100 == 0 checkpoints
  - Exact float64-normalized behavioral policies at t in {600, 900, 1000, 1100, 1200}
    ({game}_policies.json) plus exact t29_learn.Game.nash_conv at every checkpoint and for the
    exact uniform Kuhn mixture over {900, 1000, 1100, 1200} (weights 1/4 each), so th28_read.py
    can cross-verify every single checkpoint and mixture against th_games.Game.nash_conv / range
    to <= 1e-12.

CLI:
    python th28_run.py --manifest PATH --out DIR [--passes 1200]
                       [--seeds 1203801,1203802] [--games-filter g1,g2] [--force]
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
DEFAULT_PASSES = 1200
GAMES_PER_PASS = 128
DEFAULT_TEST_SEEDS = (1203801, 1203802)
SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
MIX_CKPTS = (900, 1000, 1100, 1200)
UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

STATIC_EVERY = 10_000
ANNEAL_START = 0.045
ANNEAL_END = 0.005
ANNEAL_T_START = 600
ANNEAL_T_END = 1000

ARMS = (
    dict(
        name="ent045_static",
        alpha_start=0.045,
        alpha_end=0.045,
        every=STATIC_EVERY,
        share=0.0,
        anneal=False,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
        pool_frac=0.0,
    ),
    dict(
        name="ent045_anneal",
        alpha_start=ANNEAL_START,
        alpha_end=ANNEAL_END,
        every=STATIC_EVERY,
        share=0.0,
        anneal=True,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
        pool_frac=0.0,
    ),
    dict(
        name="mag045",
        alpha_start=0.045,
        alpha_end=0.045,
        every=100,
        share=0.05,
        anneal=False,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
        pool_frac=0.0,
    ),
    dict(
        name="mag100",
        alpha_start=0.10,
        alpha_end=0.10,
        every=100,
        share=0.05,
        anneal=False,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
        pool_frac=0.0,
    ),
)

CSV_COLUMNS = [
    "game",
    "stages",
    "actions",
    "game_seed",
    "arm",
    "alpha_start",
    "alpha_end",
    "share",
    "every",
    "lam",
    "passes",
    "games_per_pass",
    "pool_frac",
    "train_seed",
    "t",
    "level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_game",
]


def anneal_ent_alpha(
    t: int,
    c_start: float = ANNEAL_START,
    c_end: float = ANNEAL_END,
    t_start: int = ANNEAL_T_START,
    t_end: int = ANNEAL_T_END,
) -> float:
    """Pre-registered linear entropy annealing schedule:
      - t <= 600:        0.045
      - 601 <= t <= 1000: 0.045 + (0.005 - 0.045) * (t - 600) / 400
      - t >= 1001:       0.005
    """
    if t <= t_start:
        return float(c_start)
    if t >= t_end:
        return float(c_end)
    return float(c_start + (c_end - c_start) * (t - t_start) / float(t_end - t_start))


def arm_alpha_fn(arm: dict):
    """Return callable t -> float alpha(t) for an arm spec."""
    if arm.get("anneal", False):
        a0 = float(arm["alpha_start"])
        a1 = float(arm["alpha_end"])
        return lambda t, _a0=a0, _a1=a1: anneal_ent_alpha(t, c_start=_a0, c_end=_a1)
    a0 = float(arm["alpha_start"])
    return lambda t, _a0=a0: _a0


def make_base_options(games: int = GAMES_PER_PASS) -> dict:
    """Build exact t94_trainer options dictionary for shared base hyperparameters."""
    spec = (
        f"t28=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:0.045,share:0.0,every:100,touch:0"
    )
    _, o = T.options(spec)
    return o


def weighted_plan_mix(plans_list, weights):
    """Exact weighted sum of sequence-form realization plans in float64 PyTorch."""
    assert len(plans_list) == len(weights) and len(plans_list) > 0
    assert abs(sum(weights) - 1.0) <= 1e-12
    out = torch.zeros_like(plans_list[0], dtype=torch.float64)
    for w, pl in zip(weights, plans_list):
        out = out + float(w) * pl.double()
    return out


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def learn_t28(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    alpha_fn_r: list,
    every_r: list[int],
    share_r: list[float],
    keep_at: tuple[int, ...] | set[int] | None = SAVE_CKPTS,
    keep: dict | None = None,
):
    """Batched multi-arm pure-self-play learner mirroring t94_trainer.learn bit-for-bit,
    with per-run alpha_fn_r[r](t), every_r[r], and share_r[r].

    Parity guards (Pre-Run Critic B3):
      1. Refreshes reference[r] = old[r].clone() per run when t % every_r[r] == 0.
      2. Bypasses T.with_share whenever share_r[r] == 0.0 (avoiding 1-ULP exp().log() float32 drift).
      3. Skips T.run(...) exact solver tracking (exact_policies=None, mixed=None).
    """
    torch.set_num_threads(1)
    assert abs(L.LAMBDA - LOCKED_LAMBDA) <= 1e-12, f"Unexpected L.LAMBDA={L.LAMBDA}"
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "own"
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["avg"] == 0.0 and o["rounds"] == 2 and o["last_copy"] == 0
    assert o["scale"] == "each"

    R = len(seeds)
    assert len(alpha_fn_r) == R and len(every_r) == R and len(share_r) == R
    every_r = [int(ev) for ev in every_r]
    share_r = [float(sh) for sh in share_r]
    assert all(ev > 0 for ev in every_r), f"every_r must be > 0, got {every_r}"
    assert all(0.0 <= sh < 1.0 for sh in share_r), f"share_r must be in [0, 1), got {share_r}"

    real = torch.float32
    usual, L.WIDTH = L.WIDTH, o["width"]
    try:
        model = L.Network(game, seeds)
    finally:
        L.WIDTH = usual
    game.final = game.final.float()
    model.x = model.x.to(real)

    def forward():
        return model()

    class Both:
        def __call__(self):
            return forward()

    both = Both()
    params = list(model.parameters())
    groups = [dict(params=params, lr=o["rate"], start=o["rate"])]
    everything = [p for g in groups for p in g["params"]]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
    L.CLIP = o["clip"] if o["clip"] else 1e9

    draws = [torch.Generator().manual_seed(1000 + s) for s in seeds]
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
    batch = o["games"]
    M = L.MINIBATCHES
    part = torch.arange(batch) * M // batch
    keep_set = set(range(100, passes + 1, 100) if keep_at is None else keep_at)
    has_any_share = any(sh != 0.0 for sh in share_r)

    def now():
        with torch.no_grad():
            logits, v = forward()
            return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()

    old, values = now()
    plans = [game.plan(x) for x in old.double().exp()]
    if 0 in keep_set and keep is not None:
        keep[0] = old.double().exp()

    rows = []
    steps = 0
    bites = torch.zeros(R)
    moved = torch.zeros(R)

    for t in range(1, passes + 1):
        for g in groups:
            g["lr"] = g["start"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))

        alpha = torch.tensor([float(alpha_fn_r[r](t)) for r in range(R)], dtype=real)
        if has_any_share:
            toward = reference.clone()
            for r, sh in enumerate(share_r):
                if sh != 0.0:
                    toward[r] = T.with_share(game, reference[r : r + 1], sh)[0]
        else:
            toward = reference

        played = []
        for r in range(R):
            chances = game.reach(plans[r])
            adv, ret = L.advantages(game, values[r])
            ends = chances.cumsum(0)
            leaves = torch.searchsorted(
                ends,
                torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1],
                right=True,
            ).clamp_max(game.L - 1)
            n = torch.bincount(leaves, minlength=game.L).to(real)
            nd = n[game.d_leaf]
            mean = (nd * adv).sum() / nd.sum()
            played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, n))

        spread = torch.stack([x[3] for x in played])
        for _ in range(o["rounds"]):
            parts = []
            for r, (leaves, adv, ret, _, _n) in enumerate(played):
                order = torch.randperm(batch, generator=draws[r])
                weight = torch.bincount(part + M * leaves[order], minlength=M * game.L).view(game.L, M).to(real)
                parts.append(T.sums(game, adv, ret, weight, real))
            parts = [torch.stack(x, 1) for x in zip(*parts)]
            for minibatch in zip(*parts):
                loss = T.loss_of(game, both, old, toward, spread, alpha, minibatch, None, None)
                grads = torch.autograd.grad(loss.sum(), everything)
                norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
                shrink = (o["norm"] / (norm + 1e-6)).clamp_max(1.0) if o["norm"] else torch.ones(R, dtype=real)
                bites += shrink < 1
                steps += 1
                with torch.no_grad():
                    k = 0
                    for g in groups:
                        for p in g["params"]:
                            m, v = moments[k]
                            d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1))
                            k += 1
                            m.mul_(0.9).add_(d, alpha=0.1)
                            v.mul_(0.999).addcmul_(d, d, value=0.001)
                            step = g["lr"] * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8)
                            p.sub_(step)

        before = old
        old, values = now()
        moved += ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values > 0.2
        for r, ev in enumerate(every_r):
            if t % ev == 0:
                reference[r] = old[r].clone()

        policies = old.double().exp()
        plans = [game.plan(x) for x in policies]
        if keep is not None and t in keep_set:
            keep[t] = policies.clone()

        if t % 7 == 0 or t % 100 == 0:
            for r in range(R):
                rows.append(
                    (
                        r,
                        seeds[r],
                        t,
                        game.nash_conv(policies[r]),
                        (bites[r] / steps).item(),
                        (moved[r] / t).item(),
                        spread[r].item(),
                    )
                )

    return rows, policies


def window_geomean(rows, t_lo_excl: float, t_hi_incl: float, seeds: list[int]):
    """Exact log-averaged geometric mean of t % 7 == 0 checkpoints in (t_lo_excl, t_hi_incl]."""
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[3] for r in rows if r[1] == s and r[2] % 7 == 0 and t_lo_excl < r[2] <= t_hi_incl]
        counts.add(len(vals))
        per_seed[s] = sum(math.log(max(v, 1e-17)) for v in vals) / len(vals)
    assert len(counts) == 1, f"Inconsistent checkpoint counts across seeds: {counts}"
    gm = math.exp(sum(per_seed.values()) / len(per_seed))
    return per_seed, gm, next(iter(counts))


def run_one_game(meta: dict, out_dir: str | Path, passes: int, seeds: list[int], force: bool = False) -> float:
    name = meta["game"]
    stages = int(meta["stages"])
    actions = int(meta["actions"])
    game_seed = int(meta["seed"])
    json_path = meta["json_path"]
    out_dir_p = Path(out_dir)
    out_csv = out_dir_p / f"{name}.csv"
    out_pol = out_dir_p / f"{name}_policies.json"
    if out_csv.exists() and out_pol.exists() and not force:
        print(f"[SKIP] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_start = time.process_time()
    game = L.Game(json_path)
    val_range = float((game.value.max() - game.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    o_base = make_base_options(games=GAMES_PER_PASS)
    seeds_flat = []
    alpha_fn_r = []
    every_r = []
    share_r = []
    run_meta = []
    for arm in ARMS:
        fn = arm_alpha_fn(arm)
        for idx_s, s in enumerate(seeds):
            seeds_flat.append(int(s))
            alpha_fn_r.append(fn)
            every_r.append(int(arm["every"]))
            share_r.append(float(arm["share"]))
            run_meta.append((arm, idx_s, int(s)))

    keep: dict[int, torch.Tensor] = {}
    rows_all, _final_pol = learn_t28(
        game,
        seeds_flat,
        passes,
        o_base,
        alpha_fn_r=alpha_fn_r,
        every_r=every_r,
        share_r=share_r,
        keep_at=SAVE_CKPTS,
        keep=keep,
    )
    cpu_s_game = time.process_time() - t_start

    # Hard parity guard: ent045_anneal MUST equal ent045_static bit-for-bit at t = 600
    n_seeds = len(seeds)
    if 600 in keep:
        pol_stat_600 = keep[600][0:n_seeds]
        pol_ann_600 = keep[600][n_seeds : 2 * n_seeds]
        if not torch.equal(pol_stat_600, pol_ann_600):
            diff = float((pol_stat_600 - pol_ann_600).abs().max().item())
            raise AssertionError(
                f"{name}: ent045_anneal drifted from ent045_static at t=600 (max diff={diff:.3e})!"
            )

    rows_by_arm: dict[str, list[tuple]] = {arm["name"]: [] for arm in ARMS}
    for row in rows_all:
        r_idx = row[0]
        arm = run_meta[r_idx][0]
        rows_by_arm[arm["name"]].append(row)

    all_csv_rows = []
    saved_policies = dict(
        game=name,
        stages=stages,
        actions=actions,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        games_per_pass=GAMES_PER_PASS,
        save_ckpts=list(SAVE_CKPTS),
        mix_ckpts=list(MIX_CKPTS),
        uniform_weights=list(UNIFORM_WEIGHTS),
        seeds=list(seeds),
        batched_R=len(seeds_flat),
        cpu_s_game=round(cpu_s_game, 4),
        arms={},
    )

    for arm_idx, arm in enumerate(ARMS):
        arm_name = arm["name"]
        arm_rows = rows_by_arm[arm_name]
        r_offset = arm_idx * n_seeds

        arm_entry = {}
        t600_ncs = []
        t1200_ncs = []
        mix_ncs = []
        for idx_s, s in enumerate(seeds):
            r_idx = r_offset + idx_s
            ckpts_pol = {}
            t29_ckpt_nc = {}
            plans_for_mix = []
            for ck in SAVE_CKPTS:
                pol_raw = keep[ck][r_idx].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                nc_ck = float(game.nash_conv(pol_t))
                t29_ckpt_nc[str(ck)] = nc_ck
                if ck in MIX_CKPTS:
                    plans_for_mix.append(game.plan(pol_t))

            plan_mix = weighted_plan_mix(plans_for_mix, UNIFORM_WEIGHTS)
            pol_mix = game.policy(plan_mix)
            t29_mix_nc = float(game.nash_conv(pol_mix))

            t600_ncs.append(t29_ckpt_nc["600"])
            t1200_ncs.append(t29_ckpt_nc["1200"])
            mix_ncs.append(t29_mix_nc)
            arm_entry[str(s)] = dict(
                ckpts=ckpts_pol,
                t29_ckpt_nc=t29_ckpt_nc,
                t29_mix_nc=t29_mix_nc,
            )

        saved_policies["arms"][arm_name] = dict(
            alpha_start=arm["alpha_start"],
            alpha_end=arm["alpha_end"],
            every=arm["every"],
            share=arm["share"],
            anneal=arm["anneal"],
            games_per_pass=arm["games"],
            pool_frac=arm["pool_frac"],
            seeds=arm_entry,
        )

        _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds)
        _, gm_1200, n_1200 = window_geomean(arm_rows, 960, 1200, seeds)
        gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
        gm_t1200 = math.exp(sum(math.log(max(v, 1e-17)) for v in t1200_ncs) / len(t1200_ncs))
        gm_mix = math.exp(sum(math.log(max(v, 1e-17)) for v in mix_ncs) / len(mix_ncs))
        print(
            f"  {name} | {arm_name:13s} (a={arm['alpha_start']:.3f}->{arm['alpha_end']:.3f}, "
            f"ev={arm['every']:5d}, sh={arm['share']:.2f}) | "
            f"w600({n_600})={gm_600:.4e} | w1200({n_1200})={gm_1200:.4e} ({gm_1200/gm_600:.3f}x) | "
            f"t600={gm_t600:.4e} | t1200={gm_t1200:.4e} | mix={gm_mix:.4e}",
            flush=True,
        )

        for row in arm_rows:
            all_csv_rows.append(
                dict(
                    game=name,
                    stages=stages,
                    actions=actions,
                    game_seed=game_seed,
                    arm=arm_name,
                    alpha_start=arm["alpha_start"],
                    alpha_end=arm["alpha_end"],
                    share=arm["share"],
                    every=arm["every"],
                    lam=arm["lam"],
                    passes=passes,
                    games_per_pass=arm["games"],
                    pool_frac=arm["pool_frac"],
                    train_seed=row[1],
                    t=row[2],
                    level=f"{row[3]:.10e}",
                    spread=f"{row[6]:.6g}",
                    norm_bites=f"{row[4]:.6g}",
                    moved20=f"{row[5]:.6g}",
                    cpu_s_game=f"{cpu_s_game:.3f}",
                )
            )

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(all_csv_rows)
    atomic_write_text(out_csv, buf.getvalue())
    atomic_write_text(out_pol, json.dumps(saved_policies))

    total_cpu = time.process_time() - t_start
    print(f"[DONE] {name}: batched_R={len(seeds_flat)}, total_cpu={total_cpu:.2f}s -> {out_csv} + {out_pol.name}", flush=True)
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
        f"th28_run: {len(games)} games, passes={args.passes}, lam={LOCKED_LAMBDA}, "
        f"games_per_pass={GAMES_PER_PASS}, seeds={seeds}, batched_R={len(ARMS) * len(seeds)}, "
        f"arms={[a['name'] for a in ARMS]}, save_ckpts={SAVE_CKPTS}, mix_ckpts={MIX_CKPTS}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(meta, args.out, passes=args.passes, seeds=seeds, force=args.force)
    print(f"th28_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
