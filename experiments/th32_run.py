"""Topic T32: Can Scheduled Uniform Share (0.05 -> 0.01) Break the T30-T31 Two-Domain Trade-Off?

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, th30_*, or th31_*.

Batches all 4 arms x 2 training seeds = R = 8 independent pure-self-play runs side-by-side
(alpha = 0.10, every = 100, games = 128, lam = 0.95, noise:1, touch:0, continuous linear LR
1 -> 0.1 * lr_0 over 1..T) in one Network(game, seeds) call per game with exact parity guards:
  - Wrap BOTH L.LAMBDA = 0.95 and L.CLIP (plus L.WIDTH) in try ... finally restoration
  - Refresh reference[r] = old[r].clone() per run when t % every_r[r] == 0
  - Apply per-run share_r(t) via T.with_share (with explicit if s == 0.0 bypass guard)
  - Float division + assert passes % 6 == 0 on scheduled runs (Pre-Run Critic M2)

Four pure single-axis share(t) arms:
  1. s05_const:    share(t) = 0.05 for all 1 <= t <= T
  2. s01_const:    share(t) = 0.01 for all 1 <= t <= T
  3. s05_to_s01:   0.05 for t <= T/2;
                   0.05 + (0.01 - 0.05) * (t - T/2) / (T/3) for T/2 < t <= 5T/6;
                   0.01 for t > 5T/6
  4. s05_step_s01: 0.05 for t <= T/2; 0.01 for t > T/2

Two domains:
  - Domain A (cyclic A=5): passes = 1,200, seeds = 1209801,1209802, saves float64 policies +
    t29 nash_conv at t in {600, 900, 1000, 1100, 1200} plus exact uniform Kuhn mixture over
    {900, 1000, 1100, 1200}.
  - Domain B (skewed S=8 ladders): passes = 600, seeds = 1209803,1209804, saves float64 policy +
    t29_t600_nc at t = 600.

CLI:
    python th32_run.py --domain a --manifest PATH --out DIR [--passes 1200] [--seeds 1209801,1209802] [--force]
    python th32_run.py --domain b --manifest PATH --out DIR [--passes 600]  [--seeds 1209803,1209804] [--force]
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

PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_SEEDS = (1209801, 1209802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_A_UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_SEEDS = (1209803, 1209804)

SCHEDULED_ARMS = ("s05_to_s01", "s05_step_s01")

ARMS = (
    dict(
        name="s05_const",
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share_kind="const_005",
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="s01_const",
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share_kind="const_001",
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="s05_to_s01",
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share_kind="linear_005_to_001",
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="s05_step_s01",
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share_kind="step_005_to_001",
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
)

CSV_COLUMNS_A = [
    "game",
    "stages",
    "actions",
    "game_seed",
    "arm",
    "alpha",
    "every",
    "lam",
    "passes",
    "games_per_pass",
    "train_seed",
    "t",
    "share_t",
    "level",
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
    "passes",
    "games_per_pass",
    "train_seed",
    "t",
    "share_t",
    "level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_game",
]


def share_of_t(arm: str, t: int, passes: int, *, check_div6: bool = True) -> float:
    """Exact single-axis share(t) schedule using float division (Pre-Run Critic M2).

    On scheduled arms (s05_to_s01, s05_step_s01), enforces `assert passes % 6 == 0`
    whenever `check_div6=True` (the default for all production/scheduled runs).
    """
    if t < 1 or t > passes:
        raise ValueError(f"Expected 1 <= t <= passes, got t={t}, passes={passes}")
    if arm == "s05_const":
        return 0.05
    if arm == "s01_const":
        return 0.01
    if arm == "s05_to_s01":
        if check_div6:
            assert passes % 6 == 0, f"Scheduled arm {arm} requires passes % 6 == 0, got {passes}"
        t_half = passes / 2.0
        t_five_sixths = (5.0 * passes) / 6.0
        if t <= t_half:
            return 0.05
        if t <= t_five_sixths:
            return 0.05 + (0.01 - 0.05) * (t - t_half) / (passes / 3.0)
        return 0.01
    if arm == "s05_step_s01":
        if check_div6:
            assert passes % 6 == 0, f"Scheduled arm {arm} requires passes % 6 == 0, got {passes}"
        return 0.05 if t <= passes / 2.0 else 0.01
    raise ValueError(f"Unknown T32 arm name: {arm!r}")


def make_base_options(games: int = GAMES_PER_PASS) -> dict:
    """Build exact t94_trainer options dictionary for shared base hyperparameters."""
    spec = (
        f"t32=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:{LOCKED_ALPHA},share:0.05,every:{LOCKED_EVERY},touch:0"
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


def learn_t32(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    arm_r: list[str],
    alpha_r: list[float] | None = None,
    every_r: list[int] | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    check_div6: bool = True,
):
    """Batched multi-arm pure-self-play learner mirroring t94_trainer.learn bit-for-bit,
    with per-run time-varying share_r(t) = share_of_t(arm_r[r], t, passes).

    Parity & hygiene guards:
      1. Wraps BOTH L.LAMBDA = 0.95 and L.CLIP (plus L.WIDTH) in try ... finally restoration.
      2. Refreshes reference[r] = old[r].clone() per run when t % every_r[r] == 0.
      3. Applies T.with_share(game, reference[r:r+1], s)[0] when s != 0.0 (explicit s == 0.0 bypass).
      4. Enforces `assert passes % 6 == 0` on scheduled runs when check_div6=True (M2).
    """
    torch.set_num_threads(1)
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "own"
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["avg"] == 0.0 and o["rounds"] == 2 and o["last_copy"] == 0
    assert o["scale"] == "each"

    R = len(seeds)
    assert len(arm_r) == R
    alpha_r = [LOCKED_ALPHA] * R if alpha_r is None else [float(a) for a in alpha_r]
    every_r = [LOCKED_EVERY] * R if every_r is None else [int(ev) for ev in every_r]
    assert len(alpha_r) == R and len(every_r) == R
    assert all(a >= 0.0 for a in alpha_r), f"alpha_r must be >= 0, got {alpha_r}"
    assert all(ev > 0 for ev in every_r), f"every_r must be > 0, got {every_r}"
    if check_div6 and any(a in SCHEDULED_ARMS for a in arm_r):
        assert passes % 6 == 0, f"Scheduled runs require passes % 6 == 0, got passes={passes}"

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
        alpha = torch.tensor(alpha_r, dtype=real)
        reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
        batch = o["games"]
        M = L.MINIBATCHES
        part = torch.arange(batch) * M // batch
        keep_set = set((passes,) if keep_at is None else keep_at)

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
        policies = old.double().exp()

        for t in range(1, passes + 1):
            for g in groups:
                g["lr"] = g["start"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))

            shares_t = [share_of_t(arm_r[r], t, passes, check_div6=check_div6) for r in range(R)]
            if any(sh != 0.0 for sh in shares_t):
                toward = reference.clone()
                for r, sh in enumerate(shares_t):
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
                            shares_t[r],
                        )
                    )

        return rows, policies
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width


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


def run_one_game(
    domain: str,
    meta: dict,
    out_dir: str | Path,
    passes: int,
    seeds: list[int],
    force: bool = False,
) -> float:
    assert domain in ("a", "b")
    assert passes % 6 == 0, f"T32 production runs require passes % 6 == 0, got {passes}"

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

    o_base = make_base_options(games=GAMES_PER_PASS)
    seeds_flat = []
    arm_r = []
    alpha_r = []
    every_r = []
    run_meta = []
    for arm in ARMS:
        for idx_s, s in enumerate(seeds):
            seeds_flat.append(int(s))
            arm_r.append(arm["name"])
            alpha_r.append(float(arm["alpha"]))
            every_r.append(int(arm["every"]))
            run_meta.append((arm, idx_s, int(s)))

    save_ckpts = PART_A_SAVE_CKPTS if domain == "a" else (passes,)
    keep: dict[int, torch.Tensor] = {}
    rows_all, final_pol = learn_t32(
        game,
        seeds_flat,
        passes,
        o_base,
        arm_r=arm_r,
        alpha_r=alpha_r,
        every_r=every_r,
        keep_at=save_ckpts,
        keep=keep,
        check_div6=True,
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
            t600_ncs = []
            t1200_ncs = []
            mix_ncs = []
            for idx_s, s in enumerate(seeds):
                r_idx = r_offset + idx_s
                ckpts_pol = {}
                t29_ckpt_nc = {}
                plans_for_mix = []
                for ck in PART_A_SAVE_CKPTS:
                    pol_raw = keep[ck][r_idx].detach().cpu().double()
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    nc_ck = float(game.nash_conv(pol_t))
                    t29_ckpt_nc[str(ck)] = nc_ck
                    if ck in PART_A_MIX_CKPTS:
                        plans_for_mix.append(game.plan(pol_t))
                plan_mix = weighted_plan_mix(plans_for_mix, PART_A_UNIFORM_WEIGHTS)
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
                alpha=arm["alpha"],
                every=arm["every"],
                share_kind=arm["share_kind"],
                games_per_pass=arm["games"],
                seeds=arm_entry,
            )
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds)
            _, gm_1200, n_1200 = window_geomean(arm_rows, 960, 1200, seeds)
            gm_t1200 = math.exp(sum(math.log(max(v, 1e-17)) for v in t1200_ncs) / len(t1200_ncs))
            gm_mix = math.exp(sum(math.log(max(v, 1e-17)) for v in mix_ncs) / len(mix_ncs))
            print(
                f"  [A] {name} | {arm_name:13s} | w600({n_600})={gm_600:.4e} | "
                f"w1200({n_1200})={gm_1200:.4e} ({gm_1200/gm_600:.3f}x) | "
                f"t1200={gm_t1200:.4e} | mix={gm_mix:.4e}",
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
                        alpha=arm["alpha"],
                        every=arm["every"],
                        lam=arm["lam"],
                        passes=passes,
                        games_per_pass=arm["games"],
                        train_seed=row[1],
                        t=row[2],
                        share_t=f"{row[7]:.8g}",
                        level=f"{row[3]:.10e}",
                        spread=f"{row[6]:.6g}",
                        norm_bites=f"{row[4]:.6g}",
                        moved20=f"{row[5]:.6g}",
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
            games_per_pass=GAMES_PER_PASS,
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
            for idx_s, s in enumerate(seeds):
                r_idx = r_offset + idx_s
                pol_raw = final_pol[r_idx].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                t29_t600_nc = float(game.nash_conv(pol_t))
                t600_ncs.append(t29_t600_nc)
                arm_entry[str(s)] = dict(
                    policy=pol_t.tolist(),
                    t29_t600_nc=t29_t600_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                alpha=arm["alpha"],
                every=arm["every"],
                share_kind=arm["share_kind"],
                games_per_pass=arm["games"],
                seeds=arm_entry,
            )
            _, gm_300, n_300 = window_geomean(arm_rows, 240, 300, seeds)
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds)
            gm_t600 = math.exp(sum(math.log(max(v, 1e-17)) for v in t600_ncs) / len(t600_ncs))
            print(
                f"  [B] {name} | {arm_name:13s} | w300({n_300})={gm_300:.4e} | "
                f"w600({n_600})={gm_600:.4e} ({gm_600/gm_300:.3f}x) | t600={gm_t600:.4e}",
                flush=True,
            )
            for row in arm_rows:
                all_csv_rows.append(
                    dict(
                        game=name,
                        stages=stages,
                        game_seed=game_seed,
                        arm=arm_name,
                        alpha=arm["alpha"],
                        every=arm["every"],
                        lam=arm["lam"],
                        passes=passes,
                        games_per_pass=arm["games"],
                        train_seed=row[1],
                        t=row[2],
                        share_t=f"{row[7]:.8g}",
                        level=f"{row[3]:.10e}",
                        spread=f"{row[6]:.6g}",
                        norm_bites=f"{row[4]:.6g}",
                        moved20=f"{row[5]:.6g}",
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
        f"th32_run [domain={args.domain.upper()}]: {len(games)} games, passes={passes}, "
        f"lam={LOCKED_LAMBDA}, alpha={LOCKED_ALPHA}, every={LOCKED_EVERY}, "
        f"games_per_pass={GAMES_PER_PASS}, seeds={seeds}, batched_R={len(ARMS) * len(seeds)}, "
        f"arms={[a['name'] for a in ARMS]}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(args.domain, meta, args.out, passes=passes, seeds=seeds, force=args.force)
    print(
        f"th32_run [domain={args.domain.upper()}] finished all {len(games)} games "
        f"in {time.process_time() - t_all:.2f} cpu-s",
        flush=True,
    )


if __name__ == "__main__":
    main()
