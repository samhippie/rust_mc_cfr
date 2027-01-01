"""Topic T36: Does Learning-Rate Annealing Help by Itself — and How Does It Interact with
EMA Weight Averaging (avg = 0.99) Across Cyclic A = 5 and Skewed stages = 8?

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, th32_*, th35_*, or any prior experiment files.

Batches all 4 arms x 2 training seeds = R = 8 independent pure-self-play runs side-by-side
(alpha = 0.10, every = 100, games = 128, lam = 0.95, noise:1, noisy:all, touch:0) in one
Network(game, seeds) call per game with exact M3 guards:
  - Constructs lr_vec = torch.tensor(lr_r_t, dtype=real) (torch.float32, NOT float64!),
    reshapes via lr_vec.view(-1, *[1] * (p.dim() - 1)), and preserves exact t94_trainer.py:283
    parenthesization:
      lr_vec.view(...) * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8)
  - Passive EMA (avg = 0.99, avg_from = T // 3 = 400 on Domain A, 200 on Domain B):
    initializes beside = [p.detach().clone() for p in everything] at t == avg_from, updates once
    per pass for t > avg_from via exact t94_trainer.py:300: a.mul_(avg).add_(p, alpha=1 - avg),
    never feeding back into training.
  - Gate assert passes % 2 == 0 strictly on "lr_late" in arm_r so Unit Test #1 (passes = 105
    on [lr_const, lr_lin10]) runs cleanly.
  - Wraps L.LAMBDA, L.CLIP, and L.WIDTH in try ... finally restoration.

Four pure single-axis LR schedules (lr_0 = 0.001):
  1. lr_const:  lr(t) = 0.001 for all 1 <= t <= T (end = 1.0)
  2. lr_lin10:  lr(t) = 0.001 * (1 - 0.9 * (t - 1) / (T - 1)) (end = 0.1, BASELINE)
  3. lr_late:   lr(t) = 0.001 for t <= T/2, then 0.001 * (1 - 0.9 * (t - T/2) / (T/2)) for t > T/2
  4. lr_lin50:  lr(t) = 0.001 * (1 - 0.98 * (t - 1) / (T - 1)) (end = 0.02)

Two domains:
  - Domain A (cyclic A=5): share = 0.05, passes = 1,200, avg_from = 400, seeds = 1215801,1215802,
    saves float64 raw AND EMA policies + t29 nash_conv at t in {600, 900, 1000, 1100, 1200} +
    uniform Kuhn mixture over {900, 1000, 1100, 1200} for raw and EMA.
  - Domain B (skewed S=8 ladders): share = 0.01, passes = 600, avg_from = 200, seeds = 1215803,1215804,
    saves float64 raw AND EMA policies + t29 nash_conv at t in {300, 600}.

CLI:
    python th36_run.py --domain a --manifest PATH --out DIR [--passes 1200] [--seeds 1215801,1215802] [--force]
    python th36_run.py --domain b --manifest PATH --out DIR [--passes 600]  [--seeds 1215803,1215804] [--force]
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
GAMES_PER_PASS = 128
LOCKED_LR0 = 0.001
LOCKED_AVG = 0.99

PART_A_SHARE = 0.05
PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_AVG_FROM = 400
PART_A_DEFAULT_SEEDS = (1215801, 1215802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_A_UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

PART_B_SHARE = 0.01
PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_AVG_FROM = 200
PART_B_DEFAULT_SEEDS = (1215803, 1215804)
PART_B_SAVE_CKPTS = (300, 600)

ARMS = (
    dict(name="lr_const", end=1.0, schedule="const"),
    dict(name="lr_lin10", end=0.1, schedule="lin"),
    dict(name="lr_late", end=0.1, schedule="late"),
    dict(name="lr_lin50", end=0.02, schedule="lin"),
)

ARM_BY_NAME = {a["name"]: a for a in ARMS}

CSV_COLUMNS_A = [
    "game",
    "stages",
    "actions",
    "game_seed",
    "arm",
    "alpha",
    "every",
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
    "cpu_s_game",
]

CSV_COLUMNS_B = [
    "game",
    "stages",
    "game_seed",
    "arm",
    "alpha",
    "every",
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
    "cpu_s_game",
]


def lr_for_arm(arm_name: str, t: int, passes: int, lr_0: float = LOCKED_LR0) -> float:
    """Exact pre-registered LR schedule lr_r(t) for pass 1 <= t <= passes."""
    if arm_name not in ARM_BY_NAME:
        raise ValueError(f"Unknown T36 arm name: {arm_name!r}")
    if not (1 <= t <= passes):
        raise ValueError(f"Pass t={t} out of range [1, {passes}]")
    cfg = ARM_BY_NAME[arm_name]
    sched = cfg["schedule"]
    end = float(cfg["end"])
    if sched == "const":
        return float(lr_0)
    if sched == "lin":
        return float(lr_0) * (1.0 - (1.0 - end) * (t - 1) / max(1, passes - 1))
    if sched == "late":
        if passes % 2 != 0:
            raise ValueError(f"lr_late requires even passes, got {passes}")
        half = passes // 2
        if t <= half:
            return float(lr_0)
        return float(lr_0) * (1.0 - (1.0 - end) * (t - half) / half)
    raise ValueError(f"Unknown schedule kind: {sched!r}")


def make_base_options(
    share: float,
    games: int = GAMES_PER_PASS,
    avg: float = LOCKED_AVG,
    avg_from: int = 0,
    end: float = 0.1,
) -> dict:
    """Build exact t94_trainer options dictionary for shared base hyperparameters."""
    spec = (
        f"t36=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:{LOCKED_ALPHA},share:{float(share)},every:{LOCKED_EVERY},touch:0,"
        f"avg:{float(avg)},avg_from:{int(avg_from)},end:{float(end)}"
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


def learn_t36(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    arm_r: list[str],
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    kept_avg: dict | None = None,
):
    """Batched multi-arm pure-self-play learner with per-run LR schedule and passive EMA (avg=0.99).

    Mirrors t94_trainer.learn bit-for-bit on lr_const (end=1.0) and lr_lin10 (end=0.1) for BOTH
    raw weights and EMA kept_avg policies (Pre-Run Critic M3):
      - lr_vec = torch.tensor(lr_r_t, dtype=real) (torch.float32, NOT float64!)
      - Exact t94_trainer.py:283 parenthesization:
          lr_vec.view(-1, *[1] * (p.dim() - 1)) * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8)
      - Exact t94_trainer.py:300 EMA update:
          a.mul_(avg).add_(p, alpha=1 - avg)
      - Gate assert passes % 2 == 0 strictly on "lr_late" in arm_r.
      - Wraps L.LAMBDA, L.CLIP, and L.WIDTH in try ... finally restoration.
    """
    torch.set_num_threads(1)
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "own"
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["rounds"] == 2 and o["last_copy"] == 0
    assert o["scale"] == "each"

    R = len(seeds)
    assert len(arm_r) == R
    for a in arm_r:
        if a not in ARM_BY_NAME:
            raise ValueError(f"Unknown T36 arm name: {a!r}")
    if "lr_late" in arm_r:
        assert passes % 2 == 0, f"lr_late requires even passes, got {passes}"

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
        every_val = int(o["every"])
        avg_val = float(o["avg"])
        avg_from = int(o["avg_from"])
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
            """Exact t94_trainer.py:210-216 log-policy evaluation with swapped weights."""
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
        beside = [p.detach().clone() for p in everything] if avg_val and avg_from == 0 else None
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
        ema_policies = None

        for t in range(1, passes + 1):
            lr_r_t = [lr_for_arm(a, t, passes, lr_0=float(o["rate"])) for a in arm_r]
            lr_vec = torch.tensor(lr_r_t, dtype=real)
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
                                # Exact M3 float32 broadcast & t94_trainer.py:283 parenthesization
                                step = (
                                    lr_vec.view(-1, *[1] * (p.dim() - 1))
                                    * (m / (1 - 0.9 ** steps))
                                    / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8)
                                )
                                p.sub_(step)

            before = old
            old, values = now()
            moved += ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values > 0.2

            # Passive EMA update (exact t94_trainer.py:297-300; never feeds back into training)
            if avg_val and t >= max(1, avg_from):
                with torch.no_grad():
                    if beside is None:
                        beside = [p.detach().clone() for p in everything]
                    else:
                        for a, p in zip(beside, everything):
                            a.mul_(avg_val).add_(p, alpha=1 - avg_val)

            if t % every_val == 0:
                reference = old.clone()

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
                            float(lr_vec[r].item()),
                        )
                    )

        return rows, policies, (policy_with(beside).double().exp() if beside is not None else None)
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width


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
    game = L.Game(json_path)
    val_range = float((game.value.max() - game.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    share = PART_A_SHARE if domain == "a" else PART_B_SHARE
    avg_from = passes // 3
    o_base = make_base_options(share=share, games=GAMES_PER_PASS, avg=LOCKED_AVG, avg_from=avg_from, end=0.1)

    seeds_flat = []
    arm_r = []
    run_meta = []
    for arm in ARMS:
        for idx_s, s in enumerate(seeds):
            seeds_flat.append(int(s))
            arm_r.append(arm["name"])
            run_meta.append((arm, idx_s, int(s)))

    save_ckpts = PART_A_SAVE_CKPTS if domain == "a" else PART_B_SAVE_CKPTS
    keep: dict[int, torch.Tensor] = {}
    kept_avg: dict[int, torch.Tensor] = {}
    rows_all, _final_pol, _final_ema = learn_t36(
        game,
        seeds_flat,
        passes,
        o_base,
        arm_r=arm_r,
        keep_at=save_ckpts,
        keep=keep,
        kept_avg=kept_avg,
    )
    cpu_s_game = time.process_time() - t_start

    n_seeds = len(seeds)
    rows_by_arm: dict[str, list[tuple]] = {arm["name"]: [] for arm in ARMS}
    for row in rows_all:
        r_idx = row[0]
        arm = run_meta[r_idx][0]
        rows_by_arm[arm["name"]].append(row)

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
            lam=LOCKED_LAMBDA,
            share=share,
            avg=LOCKED_AVG,
            avg_from=avg_from,
            games_per_pass=GAMES_PER_PASS,
            save_ckpts=list(PART_A_SAVE_CKPTS),
            mix_ckpts=list(PART_A_MIX_CKPTS),
            uniform_weights=list(PART_A_UNIFORM_WEIGHTS),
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
            t1200_ncs = []
            ema_t1200_ncs = []
            mix_ncs = []
            ema_mix_ncs = []
            for idx_s, s in enumerate(seeds):
                r_idx = r_offset + idx_s
                ckpts_pol = {}
                ema_ckpts_pol = {}
                t29_ckpt_nc = {}
                t29_ema_ckpt_nc = {}
                plans_for_mix = []
                ema_plans_for_mix = []
                for ck in PART_A_SAVE_CKPTS:
                    pol_raw = keep[ck][r_idx].detach().cpu().double()
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    nc_ck = float(game.nash_conv(pol_t))
                    t29_ckpt_nc[str(ck)] = nc_ck

                    epol_raw = kept_avg[ck][r_idx].detach().cpu().double()
                    epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                    ema_ckpts_pol[str(ck)] = epol_t.tolist()
                    enc_ck = float(game.nash_conv(epol_t))
                    t29_ema_ckpt_nc[str(ck)] = enc_ck

                    if ck in PART_A_MIX_CKPTS:
                        plans_for_mix.append(game.plan(pol_t))
                        ema_plans_for_mix.append(game.plan(epol_t))

                plan_mix = weighted_plan_mix(plans_for_mix, PART_A_UNIFORM_WEIGHTS)
                pol_mix = game.policy(plan_mix)
                t29_mix_nc = float(game.nash_conv(pol_mix))

                eplan_mix = weighted_plan_mix(ema_plans_for_mix, PART_A_UNIFORM_WEIGHTS)
                epol_mix = game.policy(eplan_mix)
                t29_ema_mix_nc = float(game.nash_conv(epol_mix))

                t1200_ncs.append(t29_ckpt_nc["1200"])
                ema_t1200_ncs.append(t29_ema_ckpt_nc["1200"])
                mix_ncs.append(t29_mix_nc)
                ema_mix_ncs.append(t29_ema_mix_nc)

                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol,
                    ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc,
                    t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                    t29_mix_nc=t29_mix_nc,
                    t29_ema_mix_nc=t29_ema_mix_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                schedule=arm["schedule"],
                end=arm["end"],
                seeds=arm_entry,
            )
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds, col_idx=3)
            _, gm_1200, n_1200 = window_geomean(arm_rows, 960, 1200, seeds, col_idx=3)
            _, ema_gm_1200, _ = window_geomean(arm_rows, 960, 1200, seeds, col_idx=4)
            gm_t1200 = math.exp(sum(math.log(max(v, 1e-17)) for v in t1200_ncs) / len(t1200_ncs))
            gm_ema_t1200 = math.exp(sum(math.log(max(v, 1e-17)) for v in ema_t1200_ncs) / len(ema_t1200_ncs))
            gm_mix = math.exp(sum(math.log(max(v, 1e-17)) for v in mix_ncs) / len(mix_ncs))
            print(
                f"  [A] {name} | {arm_name:9s} | w600({n_600})={gm_600:.4e} | "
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
                        alpha=LOCKED_ALPHA,
                        every=LOCKED_EVERY,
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
            lam=LOCKED_LAMBDA,
            share=share,
            avg=LOCKED_AVG,
            avg_from=avg_from,
            games_per_pass=GAMES_PER_PASS,
            save_ckpts=list(PART_B_SAVE_CKPTS),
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
            ema_t600_ncs = []
            for idx_s, s in enumerate(seeds):
                r_idx = r_offset + idx_s
                ckpts_pol = {}
                ema_ckpts_pol = {}
                t29_ckpt_nc = {}
                t29_ema_ckpt_nc = {}
                for ck in PART_B_SAVE_CKPTS:
                    pol_raw = keep[ck][r_idx].detach().cpu().double()
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    t29_ckpt_nc[str(ck)] = float(game.nash_conv(pol_t))

                    epol_raw = kept_avg[ck][r_idx].detach().cpu().double()
                    epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                    ema_ckpts_pol[str(ck)] = epol_t.tolist()
                    t29_ema_ckpt_nc[str(ck)] = float(game.nash_conv(epol_t))

                t600_ncs.append(t29_ckpt_nc["600"])
                ema_t600_ncs.append(t29_ema_ckpt_nc["600"])
                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol,
                    ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc,
                    t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                schedule=arm["schedule"],
                end=arm["end"],
                seeds=arm_entry,
            )
            _, gm_300, n_300 = window_geomean(arm_rows, 240, 300, seeds, col_idx=3)
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds, col_idx=3)
            _, ema_gm_600, _ = window_geomean(arm_rows, 480, 600, seeds, col_idx=4)
            gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
            gm_ema_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in ema_t600_ncs) / len(ema_t600_ncs))
            print(
                f"  [B] {name} | {arm_name:9s} | w300({n_300})={gm_300:.4e} | "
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
                        alpha=LOCKED_ALPHA,
                        every=LOCKED_EVERY,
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
        f"[DONE] [{domain.upper()}] {name}: batched_R={len(seeds_flat)}, total_cpu={total_cpu:.2f}s "
        f"-> {out_csv} + {out_pol.name}",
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
    ap.add_argument("--games-filter", default=None, help="comma-separated game names")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    passes = (
        args.passes
        if args.passes is not None
        else (PART_A_DEFAULT_PASSES if args.domain == "a" else PART_B_DEFAULT_PASSES)
    )
    seeds = (
        [int(s) for s in args.seeds.split(",")]
        if args.seeds is not None
        else list(PART_A_DEFAULT_SEEDS if args.domain == "a" else PART_B_DEFAULT_SEEDS)
    )
    with open(args.manifest, encoding="utf-8") as f:
        games = list(csv.DictReader(f))

    if args.games_filter:
        want_g = set(args.games_filter.split(","))
        games = [g for g in games if g["game"] in want_g]

    print(
        f"th36_run [domain={args.domain.upper()}]: {len(games)} games, passes={passes}, "
        f"share={PART_A_SHARE if args.domain == 'a' else PART_B_SHARE}, lam={LOCKED_LAMBDA}, "
        f"alpha={LOCKED_ALPHA}, every={LOCKED_EVERY}, avg={LOCKED_AVG}, avg_from={passes // 3}, "
        f"games_per_pass={GAMES_PER_PASS}, seeds={seeds}, batched_R={len(ARMS) * len(seeds)}, "
        f"arms={[a['name'] for a in ARMS]}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(args.domain, meta, args.out, passes=passes, seeds=seeds, force=args.force)
    print(
        f"th36_run [domain={args.domain.upper()}] finished all {len(games)} games "
        f"in {time.process_time() - t_all:.2f} cpu-s",
        flush=True,
    )


if __name__ == "__main__":
    main()
