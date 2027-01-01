"""Topic T39: Magnet Refresh Cadence (every in {50, 100, 200}) and Continuous EMA Magnet
(ref_ema99) Across Cyclic A = 5 and Skewed stages = 8.

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, th37_*, th38_*, or any prior experiment files.

Four pure single-axis anchor-renewal arms (alpha = 0.10, lam = 0.95, clip = 0.2, vf = 0.5,
norm = 1.0, games = 128, rounds = 2, noise:1, noisy:all, touch:0, continuous linear LR
0.001 -> 0.0001, passive EMA avg = 0.99, avg_from = T // 3):
  1. every_100: ref=own, every=100 (BASELINE; batched R = 6)
  2. every_50:  ref=own, every=50  (batched R = 6)
  3. every_200: ref=own, every=200 (batched R = 6)
  4. ref_ema99: ref=ema, decay=0.99, every=1 (PRIMARY; native unmodified t94_trainer.learn, R = 2)

Two domains:
  - Domain A (cyclic A=5): share = 0.05, passes = 1,200, avg_from = 400, seeds = 1219801,1219802,
    saves float64 raw AND EMA policies + t29 nash_conv at t in {600, 900, 1000, 1100, 1200} +
    uniform Kuhn mixture over {900, 1000, 1100, 1200} for raw and EMA.
  - Domain B (skewed S=8 ladders): share = 0.01, passes = 600, avg_from = 200, seeds = 1219803,1219804,
    saves float64 raw AND EMA policies + t29 nash_conv at t in {300, 600}.

CLI:
    python th39_run.py --domain a --manifest PATH --out DIR [--passes 1200] [--seeds 1219801,1219802] [--force]
    python th39_run.py --domain b --manifest PATH --out DIR [--passes 600]  [--seeds 1219803,1219804] [--force]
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

LOCKED_ALPHA = 0.10
LOCKED_LAMBDA = 0.95
LOCKED_DECAY = 0.99
GAMES_PER_PASS = 128
LOCKED_LR0 = 0.001
LOCKED_END = 0.1
LOCKED_AVG = 0.99

PART_A_SHARE = 0.05
PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_AVG_FROM = 400
PART_A_DEFAULT_SEEDS = (1219801, 1219802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_A_UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

PART_B_SHARE = 0.01
PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_AVG_FROM = 200
PART_B_DEFAULT_SEEDS = (1219803, 1219804)
PART_B_SAVE_CKPTS = (300, 600)

ARMS = (
    dict(name="every_100", ref="own", every=100, decay=None),
    dict(name="every_50", ref="own", every=50, decay=None),
    dict(name="every_200", ref="own", every=200, decay=None),
    dict(name="ref_ema99", ref="ema", every=1, decay=LOCKED_DECAY),
)
BATCH_ARMS = (ARMS[0], ARMS[1], ARMS[2])
EMA_ARM = ARMS[3]
ARM_BY_NAME = {a["name"]: a for a in ARMS}

CSV_COLUMNS_A = [
    "game",
    "stages",
    "actions",
    "game_seed",
    "arm",
    "ref",
    "every",
    "decay",
    "alpha",
    "lam",
    "share",
    "passes",
    "avg",
    "avg_from",
    "games_per_pass",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_batch",
    "cpu_s_ema",
    "cpu_s_game",
]

CSV_COLUMNS_B = [
    "game",
    "stages",
    "game_seed",
    "arm",
    "ref",
    "every",
    "decay",
    "alpha",
    "lam",
    "share",
    "passes",
    "avg",
    "avg_from",
    "games_per_pass",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_batch",
    "cpu_s_ema",
    "cpu_s_game",
]


def make_arm_options(
    arm: dict,
    share: float,
    games: int = GAMES_PER_PASS,
    avg: float = LOCKED_AVG,
    avg_from: int = 0,
    end: float = LOCKED_END,
) -> dict:
    """Build exact unmodified t94_trainer options dict for one T39 arm."""
    extra = f",decay:{float(arm['decay'])}" if arm["ref"] == "ema" else ""
    spec = (
        f"{arm['name']}=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:{LOCKED_ALPHA},turned:0.0,brake:0.0,"
        f"share:{float(share)},odd:0.0,ref:{arm['ref']},every:{int(arm['every'])}{extra},"
        f"touch:0,avg:{float(avg)},avg_from:{int(avg_from)},end:{float(end)}"
    )
    label, o = T.options(spec)
    assert label == arm["name"]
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


def make_dummy_exact_policies(game, passes: int) -> tuple[dict, torch.Tensor]:
    """Build dummy uniform exact_policies for all t % 7 == 0 or t % 100 == 0 and all-False mixed."""
    uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
    exact_pols = {t: uniform for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0}
    mixed = torch.zeros(game.NI, dtype=torch.bool)
    return exact_pols, mixed


def learn_t39_batched(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    every_r: list[int],
    avg: float = LOCKED_AVG,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    kept_avg: dict | None = None,
):
    """Pure-self-play batched learner supporting per-run discrete anchor refresh cadence (every_r).

    Mirrors t94_trainer.learn bit-for-bit:
      - Per-run `if t % every_r[r] == 0: reference[r] = old[r].clone()` (ref='own').
      - Passive EMA (avg, avg_from) via exact `a.mul_(avg).add_(p, alpha=1 - avg)`.
      - Wraps L.LAMBDA, L.CLIP, and L.WIDTH in try ... finally restoration.
    """
    torch.set_num_threads(1)
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "own"
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["last_copy"] == 0 and o["scale"] == "each"
    assert int(o["rounds"]) == 2

    R = len(seeds)
    assert len(every_r) == R and all(int(e) >= 1 for e in every_r)
    every_list = [int(e) for e in every_r]

    avg_val = float(avg)
    af = (passes // 3) if avg_from is None else int(avg_from)

    real = torch.float32
    orig_lambda = L.LAMBDA
    orig_clip = L.CLIP
    orig_width = L.WIDTH
    try:
        L.LAMBDA = LOCKED_LAMBDA
        L.CLIP = o["clip"] if o["clip"] else 1e9
        L.WIDTH = o["width"]
        try:
            model = L.Network(game, seeds)
        finally:
            L.WIDTH = orig_width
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

        draws = [torch.Generator().manual_seed(1000 + s) for s in seeds]
        alpha = torch.full((R,), float(o["alpha"]), dtype=real)
        share_val = float(o["share"])
        end_val = float(o["end"])
        reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
        batch = int(o["games"])
        M = L.MINIBATCHES
        part = torch.arange(batch) * M // batch
        keep_set = set((passes,) if keep_at is None else keep_at)

        def now():
            with torch.no_grad():
                logits, v = forward()
                return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()

        def policy_with(weights):
            with torch.no_grad():
                kept = [p.clone() for p in everything]
                for p, w in zip(everything, weights):
                    p.copy_(w)
                x = now()[0]
                for p, w in zip(everything, kept):
                    p.copy_(w)
            return x

        old, values = now()
        plans = [game.plan(x) for x in old.double().exp()]
        beside = [p.detach().clone() for p in everything] if avg_val and af == 0 else None
        if 0 in keep_set:
            if keep is not None:
                keep[0] = old.double().exp()
            if kept_avg is not None and beside is not None:
                kept_avg[0] = policy_with(beside).double().exp()

        rows = []
        steps = 0
        bites = torch.zeros(R)
        moved = torch.zeros(R)
        policies = old.double().exp()

        for t in range(1, passes + 1):
            for g in groups:
                g["lr"] = g["start"] * (1 - (1 - end_val) * (t - 1) / max(1, passes - 1))
            toward = T.with_share(game, reference, share_val) if share_val else reference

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
            for _number in range(2):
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
                                step = (
                                    g["lr"]
                                    * (m / (1 - 0.9 ** steps))
                                    / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8)
                                )
                                p.sub_(step)

            before = old
            old, values = now()
            moved += ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values > 0.2

            # Passive EMA update (exact t94_trainer.py:297-300; never feeds back into training)
            if avg_val and t >= max(1, af):
                with torch.no_grad():
                    if beside is None:
                        beside = [p.detach().clone() for p in everything]
                    else:
                        for a, p in zip(beside, everything):
                            a.mul_(avg_val).add_(p, alpha=1 - avg_val)

            # Per-run discrete magnet refresh (exact t94_trainer.py:302)
            for r in range(R):
                if t % every_list[r] == 0:
                    reference[r] = old[r].clone()

            policies = old.double().exp()
            plans = [game.plan(x) for x in policies]

            need_ema = (beside is not None) and (
                (kept_avg is not None and t in keep_set) or (t % 7 == 0 or t % 100 == 0)
            )
            ema_policies = policy_with(beside).double().exp() if need_ema else None

            if keep is not None and t in keep_set:
                keep[t] = policies.clone()
            if kept_avg is not None and t in keep_set and ema_policies is not None:
                kept_avg[t] = ema_policies.clone()

            if t % 7 == 0 or t % 100 == 0:
                lr_t = float(groups[0]["lr"])
                for r in range(R):
                    ema_nc = game.nash_conv(ema_policies[r]) if ema_policies is not None else None
                    rows.append(
                        (
                            r,
                            seeds[r],
                            t,
                            game.nash_conv(policies[r]),
                            ema_nc,
                            (bites[r] / steps).item(),
                            (moved[r] / t).item(),
                            spread[r].item(),
                            lr_t,
                        )
                    )

        return rows, policies, (policy_with(beside).double().exp() if beside is not None else None)
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width


def run_native_ref_ema(
    json_path: str | Path,
    seeds: list[int],
    passes: int,
    share: float,
    avg: float = LOCKED_AVG,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] = (),
    games: int = GAMES_PER_PASS,
    end: float = LOCKED_END,
) -> tuple[list[tuple], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Run ref_ema99 directly through unmodified native t94_trainer.learn with L.LAMBDA/CLIP/WIDTH restored."""
    af = (passes // 3) if avg_from is None else int(avg_from)
    o = make_arm_options(EMA_ARM, share=share, games=games, avg=avg, avg_from=af, end=end)
    game = L.Game(str(json_path))
    exact_pols, mixed = make_dummy_exact_policies(game, passes)
    keep_ema: dict[int, torch.Tensor] = {}
    kavg_ema: dict[int, torch.Tensor] = {}

    orig_lambda = L.LAMBDA
    orig_clip = L.CLIP
    orig_width = L.WIDTH
    try:
        L.LAMBDA = LOCKED_LAMBDA
        raw_rows, _pols = T.learn(
            game,
            list(seeds),
            passes,
            o,
            exact_pols,
            mixed,
            keep=keep_ema,
            kept_avg=kavg_ema,
            keep_at=tuple(keep_at),
        )
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width

    # Normalize T.learn rows (len 12 with avg>0) to unified tuple format:
    # (r, seed, t, level, ema_level, norm_bites, moved20, spread, lr)
    seed_to_r = {int(s): idx for idx, s in enumerate(seeds)}
    norm_rows = []
    for row in raw_rows:
        s = int(row[0])
        t = int(row[1])
        lr_t = float(o["rate"] * (1 - (1 - end) * (t - 1) / max(1, passes - 1)))
        norm_rows.append(
            (
                seed_to_r[s],
                s,
                t,
                float(row[2]),
                None if row[11] is None else float(row[11]),
                float(row[7]),
                float(row[8]),
                float(row[9]),
                lr_t,
            )
        )
    return norm_rows, keep_ema, kavg_ema


def window_geomean(rows, t_lo_excl: float, t_hi_incl: float, seeds: list[int], col_idx: int = 3):
    """Exact log-averaged geometric mean of t % 7 == 0 checkpoints in (t_lo_excl, t_hi_incl]."""
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[col_idx] for r in rows if r[1] == s and r[2] % 7 == 0 and t_lo_excl < r[2] <= t_hi_incl]
        counts.add(len(vals))
        per_seed[s] = sum(math.log(max(v, 1e-17)) for v in vals) / len(vals)
    assert len(counts) == 1, f"Inconsistent checkpoint counts across seeds: {counts}"
    gm = math.exp(sum(per_seed.values()) / len(per_seed))
    return per_seed, gm, next(iter(counts))


def run_one_game(
    domain: str,
    meta: dict,
    out_dir: str | Path,
    passes: int,
    seeds: list[int],
    force: bool = False,
) -> float:
    assert domain in ("a", "b")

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

    t_start = time.process_time()
    avg_from = passes // 3
    share = PART_A_SHARE if domain == "a" else PART_B_SHARE
    save_ckpts = PART_A_SAVE_CKPTS if domain == "a" else PART_B_SAVE_CKPTS

    game_check = L.Game(json_path)
    val_range = float((game_check.value.max() - game_check.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    # 1. Batched R=6 runner for [every_100, every_50, every_200]
    o_bat = make_arm_options(BATCH_ARMS[0], share=share, games=GAMES_PER_PASS, avg=LOCKED_AVG, avg_from=avg_from, end=LOCKED_END)
    seeds_flat = []
    every_r = []
    run_meta = []
    for arm in BATCH_ARMS:
        for idx_s, s in enumerate(seeds):
            seeds_flat.append(int(s))
            every_r.append(int(arm["every"]))
            run_meta.append((arm, idx_s, int(s)))

    keep_bat: dict[int, torch.Tensor] = {}
    kavg_bat: dict[int, torch.Tensor] = {}
    t0 = time.process_time()
    rows_bat, _pb, _eb = learn_t39_batched(
        L.Game(json_path),
        seeds_flat,
        passes,
        o_bat,
        every_r=every_r,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        keep_at=save_ckpts,
        keep=keep_bat,
        kept_avg=kavg_bat,
    )
    cpu_s_batch = time.process_time() - t0

    # 2. Native unmodified t94_trainer.learn (R=2) for ref_ema99
    t0 = time.process_time()
    rows_ema, keep_ema, kavg_ema = run_native_ref_ema(
        json_path,
        list(seeds),
        passes,
        share=share,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        keep_at=save_ckpts,
        games=GAMES_PER_PASS,
        end=LOCKED_END,
    )
    cpu_s_ema = time.process_time() - t0
    cpu_s_game = time.process_time() - t_start

    n_seeds = len(seeds)
    rows_by_arm: dict[str, list[tuple]] = {arm["name"]: [] for arm in ARMS}
    for row in rows_bat:
        arm = run_meta[row[0]][0]
        rows_by_arm[arm["name"]].append(row)
    rows_by_arm["ref_ema99"] = rows_ema

    def _get_ckpt(arm_name: str, ck: int, idx_s: int, is_ema: bool):
        if arm_name == "ref_ema99":
            src = kavg_ema if is_ema else keep_ema
            return src[ck][idx_s].detach().cpu().double()
        arm_idx = next(i for i, a in enumerate(BATCH_ARMS) if a["name"] == arm_name)
        src = kavg_bat if is_ema else keep_bat
        return src[ck][arm_idx * n_seeds + idx_s].detach().cpu().double()

    game_eval = L.Game(json_path)
    all_csv_rows = []
    if domain == "a":
        actions = int(meta["actions"])
        saved_policies = dict(
            domain="a",
            game=name,
            stages=stages,
            actions=actions,
            game_seed=game_seed,
            passes=passes,
            alpha=LOCKED_ALPHA,
            lam=LOCKED_LAMBDA,
            share=share,
            avg=LOCKED_AVG,
            avg_from=avg_from,
            games_per_pass=GAMES_PER_PASS,
            save_ckpts=list(PART_A_SAVE_CKPTS),
            mix_ckpts=list(PART_A_MIX_CKPTS),
            uniform_weights=list(PART_A_UNIFORM_WEIGHTS),
            seeds=list(seeds),
            cpu_s_batch=round(cpu_s_batch, 4),
            cpu_s_ema=round(cpu_s_ema, 4),
            cpu_s_game=round(cpu_s_game, 4),
            arms={},
        )
        for arm in ARMS:
            arm_name = arm["name"]
            arm_rows = rows_by_arm[arm_name]
            arm_entry = {}
            t1200_ncs, ema_t1200_ncs, mix_ncs = [], [], []
            for idx_s, s in enumerate(seeds):
                ckpts_pol, ema_ckpts_pol = {}, {}
                t29_ckpt_nc, t29_ema_ckpt_nc = {}, {}
                plans_for_mix, ema_plans_for_mix = [], []
                for ck in PART_A_SAVE_CKPTS:
                    pol_raw = _get_ckpt(arm_name, ck, idx_s, is_ema=False)
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))

                    epol_raw = _get_ckpt(arm_name, ck, idx_s, is_ema=True)
                    epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                    ema_ckpts_pol[str(ck)] = epol_t.tolist()
                    t29_ema_ckpt_nc[str(ck)] = float(game_eval.nash_conv(epol_t))

                    if ck in PART_A_MIX_CKPTS:
                        plans_for_mix.append(game_eval.plan(pol_t))
                        ema_plans_for_mix.append(game_eval.plan(epol_t))

                t29_mix_nc = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(plans_for_mix, PART_A_UNIFORM_WEIGHTS))))
                t29_ema_mix_nc = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(ema_plans_for_mix, PART_A_UNIFORM_WEIGHTS))))

                t1200_ncs.append(t29_ckpt_nc["1200"])
                ema_t1200_ncs.append(t29_ema_ckpt_nc["1200"])
                mix_ncs.append(t29_mix_nc)

                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol,
                    ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc,
                    t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                    t29_mix_nc=t29_mix_nc,
                    t29_ema_mix_nc=t29_ema_mix_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                ref=arm["ref"],
                every=arm["every"],
                decay=arm["decay"],
                seeds=arm_entry,
            )
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds, col_idx=3)
            _, gm_1200, n_1200 = window_geomean(arm_rows, 960, 1200, seeds, col_idx=3)
            _, ema_gm_1200, _ = window_geomean(arm_rows, 960, 1200, seeds, col_idx=4)
            gm_t1200 = math.exp(sum(math.log(max(v, 1e-17)) for v in t1200_ncs) / len(t1200_ncs))
            gm_ema_t1200 = math.exp(sum(math.log(max(v, 1e-17)) for v in ema_t1200_ncs) / len(ema_t1200_ncs))
            gm_mix = math.exp(sum(math.log(max(v, 1e-17)) for v in mix_ncs) / len(mix_ncs))
            print(
                f"  [A] {name} | {arm_name:10s} | w600({n_600})={gm_600:.4e} | "
                f"w1200({n_1200})={gm_1200:.4e} (ema={ema_gm_1200:.4e}) | "
                f"t1200={gm_t1200:.4e} (ema={gm_ema_t1200:.4e}) | mix={gm_mix:.4e}",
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
                        ref=arm["ref"],
                        every=arm["every"],
                        decay="" if arm["decay"] is None else arm["decay"],
                        alpha=LOCKED_ALPHA,
                        lam=LOCKED_LAMBDA,
                        share=share,
                        passes=passes,
                        avg=LOCKED_AVG,
                        avg_from=avg_from,
                        games_per_pass=GAMES_PER_PASS,
                        train_seed=row[1],
                        t=row[2],
                        lr=f"{row[8]:.8g}",
                        level=f"{row[3]:.10e}",
                        ema_level="" if row[4] is None else f"{row[4]:.10e}",
                        spread=f"{row[7]:.6g}",
                        norm_bites=f"{row[5]:.6g}",
                        moved20=f"{row[6]:.6g}",
                        cpu_s_batch=f"{cpu_s_batch:.3f}",
                        cpu_s_ema=f"{cpu_s_ema:.3f}",
                        cpu_s_game=f"{cpu_s_game:.3f}",
                    )
                )
        cols = CSV_COLUMNS_A
    else:
        saved_policies = dict(
            domain="b",
            game=name,
            stages=stages,
            game_seed=game_seed,
            passes=passes,
            alpha=LOCKED_ALPHA,
            lam=LOCKED_LAMBDA,
            share=share,
            avg=LOCKED_AVG,
            avg_from=avg_from,
            games_per_pass=GAMES_PER_PASS,
            save_ckpts=list(PART_B_SAVE_CKPTS),
            seeds=list(seeds),
            cpu_s_batch=round(cpu_s_batch, 4),
            cpu_s_ema=round(cpu_s_ema, 4),
            cpu_s_game=round(cpu_s_game, 4),
            arms={},
        )
        for arm in ARMS:
            arm_name = arm["name"]
            arm_rows = rows_by_arm[arm_name]
            arm_entry = {}
            t300_ncs, t600_ncs, ema_t600_ncs = [], [], []
            for idx_s, s in enumerate(seeds):
                ckpts_pol, ema_ckpts_pol = {}, {}
                t29_ckpt_nc, t29_ema_ckpt_nc = {}, {}
                for ck in PART_B_SAVE_CKPTS:
                    pol_raw = _get_ckpt(arm_name, ck, idx_s, is_ema=False)
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))

                    epol_raw = _get_ckpt(arm_name, ck, idx_s, is_ema=True)
                    epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                    ema_ckpts_pol[str(ck)] = epol_t.tolist()
                    t29_ema_ckpt_nc[str(ck)] = float(game_eval.nash_conv(epol_t))

                t300_ncs.append(t29_ckpt_nc["300"])
                t600_ncs.append(t29_ckpt_nc["600"])
                ema_t600_ncs.append(t29_ema_ckpt_nc["600"])
                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol,
                    ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc,
                    t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                ref=arm["ref"],
                every=arm["every"],
                decay=arm["decay"],
                seeds=arm_entry,
            )
            _, gm_300, n_300 = window_geomean(arm_rows, 240, 300, seeds, col_idx=3)
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds, col_idx=3)
            _, ema_gm_600, _ = window_geomean(arm_rows, 480, 600, seeds, col_idx=4)
            gm_t300 = math.exp(sum(math.log(max(v, 1e-17)) for v in t300_ncs) / len(t300_ncs))
            gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
            gm_ema_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in ema_t600_ncs) / len(ema_t600_ncs))
            print(
                f"  [B] {name} | {arm_name:10s} | w300({n_300})={gm_300:.4e} (t300={gm_t300:.4e}) | "
                f"w600({n_600})={gm_600:.4e} (ema={ema_gm_600:.4e}) | "
                f"t600={gm_t600:.4e} (ema={gm_ema_t600:.4e})",
                flush=True,
            )
            for row in arm_rows:
                all_csv_rows.append(
                    dict(
                        game=name,
                        stages=stages,
                        game_seed=game_seed,
                        arm=arm_name,
                        ref=arm["ref"],
                        every=arm["every"],
                        decay="" if arm["decay"] is None else arm["decay"],
                        alpha=LOCKED_ALPHA,
                        lam=LOCKED_LAMBDA,
                        share=share,
                        passes=passes,
                        avg=LOCKED_AVG,
                        avg_from=avg_from,
                        games_per_pass=GAMES_PER_PASS,
                        train_seed=row[1],
                        t=row[2],
                        lr=f"{row[8]:.8g}",
                        level=f"{row[3]:.10e}",
                        ema_level="" if row[4] is None else f"{row[4]:.10e}",
                        spread=f"{row[7]:.6g}",
                        norm_bites=f"{row[5]:.6g}",
                        moved20=f"{row[6]:.6g}",
                        cpu_s_batch=f"{cpu_s_batch:.3f}",
                        cpu_s_ema=f"{cpu_s_ema:.3f}",
                        cpu_s_game=f"{cpu_s_game:.3f}",
                    )
                )
        cols = CSV_COLUMNS_B

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(all_csv_rows)
    atomic_write_text(out_csv, buf.getvalue())
    atomic_write_text(out_pol, json.dumps(saved_policies))

    total_cpu = time.process_time() - t_start
    print(
        f"[DONE] [{domain.upper()}] {name}: batch={cpu_s_batch:.2f}s + ema={cpu_s_ema:.2f}s, "
        f"total_cpu={total_cpu:.2f}s -> {out_csv} + {out_pol.name}",
        flush=True,
    )
    return total_cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True, choices=("a", "b"))
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.domain == "a":
        passes = int(args.passes) if args.passes is not None else PART_A_DEFAULT_PASSES
        default_seeds = PART_A_DEFAULT_SEEDS
    else:
        passes = int(args.passes) if args.passes is not None else PART_B_DEFAULT_PASSES
        default_seeds = PART_B_DEFAULT_SEEDS

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else list(default_seeds)

    with open(args.manifest, encoding="utf-8") as f:
        games = list(csv.DictReader(f))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"th39_run [domain={args.domain.upper()}]: {len(games)} games, passes={passes}, "
        f"alpha={LOCKED_ALPHA}, lam={LOCKED_LAMBDA}, decay={LOCKED_DECAY}, avg={LOCKED_AVG}, "
        f"avg_from={passes // 3}, games_per_pass={GAMES_PER_PASS}, seeds={seeds}, "
        f"arms={[a['name'] for a in ARMS]}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(args.domain, meta, out_dir, passes=passes, seeds=seeds, force=args.force)
    print(f"[ALL DONE] domain={args.domain} n={len(games)} total_cpu={time.process_time() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
