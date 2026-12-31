"""Topic T22: Small-network PPO-with-a-pull runner with rolling historical opponent pool
(ctrl vs pool25 [matched passes, 12.5% deficit] vs pool25_eq [matched learner samples])
on genuine full multi-branching 2-stage 5-action 2-type games (NI=104, L=2,500).

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py or t29_learn.py: implements learn_with_pool() reusing t94_trainer.py's
seen/by_row structure with exact Kuhn marginal leaf sampling against the rolling FIFO deque(maxlen=16)
realization-plan average x_pool = (1/|pool|) sum_{s in pool} x(sigma_s).

Saves:
  - Per-checkpoint CSV ({game}.csv) covering all t % 7 == 0 and t % 100 == 0 checkpoints
  - Exact float64 behavioral policies at t in {450, 500, 550, 600} ({game}_policies.json)
    plus exact t29_learn.Game.nash_conv at each checkpoint and for the exact Kuhn mixture
    plan_mix = (1/4) sum_{t in {450,500,550,600}} game.plan(sigma_t) so th22_read.py can
    cross-verify every single mixture against th_games.Game.nash_conv(x_mix)/range to <= 1e-12.

CLI:
    python th22_run.py --manifest PATH --out DIR [--passes 600]
                       [--seeds 994001,994002] [--games-filter g1,g2] [--force]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import types
from collections import deque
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
DEFAULT_PASSES = 600
DEFAULT_TEST_SEEDS = (994001, 994002)
MIX_CKPTS = (450, 500, 550, 600)

POOL_FROM = 50
POOL_EVERY = 25
POOL_SIZE = 16

ARMS = (
    dict(
        name="ctrl",
        alpha=0.10,
        share=0.05,
        every=100,
        lam=LOCKED_LAMBDA,
        games=128,
        pool_frac=0.0,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
    dict(
        name="pool25",
        alpha=0.10,
        share=0.05,
        every=100,
        lam=LOCKED_LAMBDA,
        games=128,
        pool_frac=0.25,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
    dict(
        name="pool25_eq",
        alpha=0.10,
        share=0.05,
        every=100,
        lam=LOCKED_LAMBDA,
        games=144,
        pool_frac=0.25,
        pool_from=POOL_FROM,
        pool_every=POOL_EVERY,
        pool_size=POOL_SIZE,
    ),
)

CSV_COLUMNS = [
    "game",
    "stages",
    "actions",
    "game_seed",
    "arm",
    "alpha",
    "share",
    "every",
    "lam",
    "passes",
    "games_per_pass",
    "pool_frac",
    "pool_from",
    "pool_every",
    "pool_size",
    "train_seed",
    "t",
    "level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_arm",
]


def make_options(arm: dict) -> dict:
    spec = (
        f"{arm['name']}=kind:net,noise:1,touch:0,games:{arm['games']},"
        f"alpha:{arm['alpha']},share:{arm['share']},every:{arm['every']}"
    )
    _, opts = T.options(spec)
    return opts


def learn_with_pool(
    game,
    seeds,
    passes,
    o,
    exact_policies,
    mixed,
    keep=None,
    keep_at=None,
    pool_frac=0.0,
    pool_from=POOL_FROM,
    pool_every=POOL_EVERY,
    pool_size=POOL_SIZE,
    pool_log=None,
):
    """Unified PPO-with-a-pull learner supporting rolling historical opponent pool via exact Kuhn marginal
    leaf sampling (x_pool = mean of realization plans in FIFO deque(maxlen=pool_size)).

    When pool_frac == 0.0, executes the exact t94_trainer.learn operations and matches t94_trainer.learn
    bit-for-bit (verified by th22_tests.py).
    """
    if o["noise"] != 1 or o["touch"] != 0 or o["noisy"] != "all" or o["odd"] != 0.0:
        raise ValueError("learn_with_pool requires noise:1, touch:0, noisy:all, odd:0")
    if o["layers"] != "shared" or o["value"] != "shared" or o["ref"] != "own" or o["avg"] != 0.0:
        raise ValueError("learn_with_pool requires standard shared network with ref:own and avg:0")
    if not (0.0 <= pool_frac <= 1.0):
        raise ValueError(f"pool_frac must be in [0, 1], got {pool_frac}")

    R, table = len(seeds), o["kind"] == "table"
    some, rest = bool(mixed.any()), bool((~mixed).any())
    real = torch.float64 if o["double"] else torch.float32
    M = L.MINIBATCHES

    usual, L.WIDTH = L.WIDTH, o["width"]
    try:
        model = (L.Table if table else L.Network)(game, seeds)
    finally:
        L.WIDTH = usual

    if o["double"]:
        model.double()
        game.final = game.final.double()
    else:
        game.final = game.final.float()
    if not table:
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
    alpha = torch.full((R,), o["alpha"], dtype=real)
    turned, brake = (torch.full((R,), o[k], dtype=real) if o[k] else None for k in ("turned", "brake"))
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)

    batch = int(o["games"])
    part_self = torch.arange(batch) * M // batch

    pool_games = min(batch // 2, int(pool_frac * batch / 2 + 0.5)) if pool_frac > 0.0 else 0
    seen_pool = None
    kinds = None
    part_pool = None
    by_row = None
    pools = None
    if pool_games > 0:
        seen_pool = types.SimpleNamespace(
            NI=game.NI, A=game.A, d_leaf=game.d_row, d_slot=game.d_slot, d_infoset=game.d_infoset
        )
        kinds = [batch - 2 * pool_games, pool_games, pool_games]
        part_pool = torch.cat([torch.arange(c) * M // max(1, c) for c in kinds])
        by_row = lambda n: torch.cat([n[0] + n[2], n[0] + n[1]])
        pools = [deque(maxlen=int(pool_size)) for _ in range(R)]

    keep_at = set(range(100, passes + 1, 100) if keep_at is None else keep_at)

    def now():
        with torch.no_grad():
            logits, v = forward()
            return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()

    old, values = now()
    plans = [game.plan(x) for x in old.double().exp()]
    if 0 in keep_at and keep is not None:
        keep[0] = old.double().exp()

    rows, steps, bites, moved, far = [], 0, torch.zeros(R), torch.zeros(R), torch.zeros(R)

    for t in range(1, passes + 1):
        for g in groups:
            g["lr"] = g["start"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))
        pull, share = T.eased(o, t)
        if o["fall"]:
            alpha = torch.full((R,), pull, dtype=real)
        toward = T.with_share(game, reference, share) if share else reference

        use_pool = bool(pool_games > 0 and len(pools[0]) > 0)
        played = []
        for r in range(R):
            adv, ret = L.advantages(game, values[r])
            if use_pool:
                own = plans[r]
                x_pool = torch.stack(list(pools[r])).mean(0)
                a, b = game.last
                ends = [
                    (game.chance * x[a] * y[b]).cumsum(0)
                    for x, y in ((own, own), (x_pool, own), (own, x_pool))
                ]
                u = torch.rand(batch, dtype=torch.float64, generator=draws[r]).split(kinds)
                leaves = torch.cat(
                    [
                        k * game.L + torch.searchsorted(e, x * e[-1], right=True).clamp_max(game.L - 1)
                        for k, (e, x) in enumerate(zip(ends, u))
                    ]
                )
                n = by_row(torch.bincount(leaves, minlength=3 * game.L).view(3, game.L).to(real))
                nd = n[seen_pool.d_leaf]
            else:
                chances = game.reach(plans[r])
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
        for _number in range(o["rounds"]):
            parts = []
            for r, (leaves, adv, ret, _, _n) in enumerate(played):
                if use_pool:
                    order = torch.cat(
                        [
                            k + torch.randperm(c, generator=draws[r])
                            for k, c in zip((0, kinds[0], kinds[0] + pool_games), kinds)
                        ]
                    )
                    weight = by_row(
                        torch.bincount(part_pool + M * leaves[order], minlength=3 * M * game.L)
                        .view(3, game.L, M)
                        .to(real)
                    )
                    parts.append(T.sums(seen_pool, adv, ret, weight, real))
                else:
                    order = torch.randperm(batch, generator=draws[r])
                    weight = (
                        torch.bincount(part_self + M * leaves[order], minlength=M * game.L)
                        .view(game.L, M)
                        .to(real)
                    )
                    parts.append(T.sums(game, adv, ret, weight, real))
            parts = [torch.stack(x, 1) for x in zip(*parts)]
            for minibatch in zip(*parts):
                loss = T.loss_of(game, both, old, toward, spread, alpha, minibatch, turned, brake)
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
                            w = v
                            if o["scale"] == "common" and p.dim() == 3:
                                w = (v.sum((1, 2)) / game.legal.sum()).view(-1, 1, 1)
                            step = (
                                g["lr"]
                                * (m / (1 - 0.9 ** steps))
                                / ((w / (1 - 0.999 ** steps)).sqrt() + 1e-8)
                            )
                            p.sub_(step)

        before = old
        old, values = now()
        moved += ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values > 0.2
        if some:
            far += (old.exp() - before.exp()).abs().amax(2)[:, mixed].mean(1)
        if t % o["every"] == 0 and not 0 < o["last_copy"] < t:
            reference = old.clone()

        policies = old.double().exp()
        plans = [game.plan(x) for x in policies]

        if pool_games > 0 and t >= pool_from and (t - pool_from) % pool_every == 0:
            for r in range(R):
                pools[r].append(plans[r].clone())
            if pool_log is not None:
                pool_log.append((t, len(pools[0]), use_pool))

        if keep is not None and t in keep_at:
            keep[t] = policies.clone()

        if t % 7 == 0 or t % 100 == 0:
            e = exact_policies[t]
            for r in range(R):
                x = policies[r]
                a, b = (torch.where(k[:, None], e, x) for k in (mixed, ~mixed))
                gap = (x - e).abs().amax(1)
                rows.append(
                    (
                        seeds[r],
                        t,
                        game.nash_conv(x),
                        game.nash_conv(a) if some else None,
                        game.nash_conv(b),
                        gap[mixed].max().item() if some else None,
                        gap[~mixed].max().item() if rest else None,
                        (bites[r] / steps).item(),
                        (moved[r] / t).item(),
                        spread[r].item(),
                        (far[r] / t).item() if some else None,
                    )
                )

    return rows, policies


def run_arm(game, seeds, passes, arm, exact_policies, mixed, keep_at=MIX_CKPTS):
    """Run one T22 arm with L.LAMBDA cleanly patched and restored, verifying finiteness."""
    opts = make_options(arm)
    old_lam = L.LAMBDA
    L.LAMBDA = float(arm["lam"])
    kept = {}
    pool_log = []
    try:
        assert abs(L.LAMBDA - float(arm["lam"])) <= 1e-12
        t0 = time.process_time()
        rows, policies = learn_with_pool(
            game,
            seeds,
            passes,
            opts,
            exact_policies,
            mixed,
            keep=kept,
            keep_at=set(keep_at),
            pool_frac=arm["pool_frac"],
            pool_from=arm["pool_from"],
            pool_every=arm["pool_every"],
            pool_size=arm["pool_size"],
            pool_log=pool_log,
        )
        cpu_s = time.process_time() - t0

        if not torch.isfinite(policies).all().item():
            raise FloatingPointError(f"Non-finite final policy in arm {arm['name']}")
        for ck in keep_at:
            if ck not in kept:
                raise RuntimeError(f"Missing saved checkpoint t={ck} in arm {arm['name']}")
            if not torch.isfinite(kept[ck]).all().item():
                raise FloatingPointError(f"Non-finite policy at t={ck} in arm {arm['name']}")
        for r in rows:
            for col_name, val in (("level", r[2]), ("norm_bites", r[7]), ("moved20", r[8]), ("spread", r[9])):
                if val is None or not math.isfinite(float(val)):
                    raise FloatingPointError(f"Non-finite {col_name}={val} at seed={r[0]}, t={r[1]}")
        return rows, policies, kept, pool_log, cpu_s
    finally:
        L.LAMBDA = old_lam


def window_geomean(rows, t_lo_exclusive, t_hi_inclusive, seeds):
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

        # Save exact float64 simplex behavioral policies at t in {450, 500, 550, 600}
        # (renormalizing O(1e-7) float32 log_softmax row-sum drift to exact float64 sum == 1.0)
        # and exact t29_learn Kuhn mixture NashConv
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
            plan_mix = torch.stack(plans_for_mix, dim=0).mean(dim=0)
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
            games_per_pass=arm["games"],
            pool_frac=arm["pool_frac"],
            pool_from=arm["pool_from"],
            pool_every=arm["pool_every"],
            pool_size=arm["pool_size"],
            pool_snapshots=len(pool_log),
            pool_final_len=pool_log[-1][1] if pool_log else 0,
            seeds=arm_entry,
        )

        each_600, gm_600, n_600 = window_geomean(rows, passes * 0.8, passes, seeds)
        gm_mix = math.exp(sum(math.log(max(v, 1e-17)) for v in mix_ncs) / len(mix_ncs))
        gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
        print(
            f"  {name} | {arm['name']:10s} (g={arm['games']:3d}, pf={arm['pool_frac']:.2f}) | "
            f"cpu={cpu_s:5.2f}s | w600({n_600})={gm_600:.4e} | t600={gm_t600:.4e} | "
            f"mix={gm_mix:.4e} (mix/t600={gm_mix/gm_t600:.3f})",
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
        f"th22_run: {len(games)} games, passes={args.passes}, lam={LOCKED_LAMBDA}, "
        f"seeds={seeds}, arms={[a['name'] for a in ARMS]}, mix_ckpts={MIX_CKPTS}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(meta, args.out, passes=args.passes, seeds=seeds, force=args.force)
    print(f"th22_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
