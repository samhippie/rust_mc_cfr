"""Topic T34: Can Trunk Width Scaling (64 -> 128 -> 256) or a Matched-LR Separate Value MLP
Break the T33 Common-vs-Rare Sharing Trade-Off on Skewed stages=8 Ladders?

Runs strictly on 1 CPU core under C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe (PyTorch only; no numpy).
Zero edits to t94_trainer.py, t29_learn.py, or any prior experiment files.

Executes 5 arms (alpha=0.10, every=100, share=0.01, lam=0.95, clip=0.2, vf=0.5, norm=1.0,
games=128, passes=600, noise:1, noisy:all, touch:0, continuous linear LR 0.001 -> 0.0001,
seeds=1212801,1212802; L.LAMBDA, L.CLIP, and L.WIDTH restored in try ... finally):
  1. w64_shared:   Native t94_trainer.learn (kind:net, value:shared, width:64,  rate:0.001)  [ 5,251 params/run]
  2. w128_shared:  Native t94_trainer.learn (kind:net, value:shared, width:128, rate:0.001)  [18,691 params/run]
  3. w256_shared:  Native t94_trainer.learn (kind:net, value:shared, width:256, rate:0.001)  [70,147 params/run]
  4. w64_vmlp:     learn_vmlp with SeparateValueMLP (policy 13->64->64->A, value 13->64->64->1,
                   GELU hidden layers, 0.01x policy output init, Kaiming value init, matched Adam
                   0.001->0.0001, combined global norm=1.0 clip)                             [10,307 params/run]
  5. own64_shared: Native t94_trainer.learn (kind:own, value:shared, width:64,  rate:0.001)  [ 8,515 params/run]

Native runner contract (T33 B3 / T34 M2) enforced strictly in run_arm():
  (a) Loads a FRESH game = L.Game(json_path) per arm so mutating game.inputs never
      contaminates subsequent arms.
  (b) Explicitly sets `if opts["kind"] == "own": game.inputs = torch.eye(game.NI, dtype=torch.float32)`
      before calling T.learn (verifying shape (64, 64) for own64_shared and (64, 13) for factored arms).
  (c) Passes a dummy uniform exact_policies dict ({t: uniform for t in marks}) and
      mixed = torch.zeros(game.NI, dtype=torch.bool).
  (d) Saves per-checkpoint CSV ({game}.csv) AND float64-normalized t = 600 policies
      alongside exact t29_t600_nc = float(game.nash_conv(pol_t)) in {game}_policies.json.

CLI:
    python th34_run.py --manifest PATH --out DIR [--passes 600]
                       [--seeds 1212801,1212802] [--games-filter g1,g2] [--force]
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
LOCKED_CLIP = 0.2
LOCKED_NORM = 1.0
DEFAULT_PASSES = 600
GAMES_PER_PASS = 128
DEFAULT_TEST_SEEDS = (1212801, 1212802)
VMLP_VALUE_SEED_OFFSET = 100_000

EXPECTED_PARAMS_PER_RUN = {
    "w64_shared": 5_251,
    "own64_shared": 8_515,
    "w64_vmlp": 10_307,
    "w128_shared": 18_691,
    "w256_shared": 70_147,
}

ARMS = (
    dict(
        name="w64_shared",
        runner="native",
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
        name="w128_shared",
        runner="native",
        kind="net",
        value="shared",
        width=128,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="w256_shared",
        runner="native",
        kind="net",
        value="shared",
        width=256,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="w64_vmlp",
        runner="vmlp",
        kind="net",
        value="vmlp",
        width=64,
        rate=0.001,
        alpha=LOCKED_ALPHA,
        every=LOCKED_EVERY,
        share=LOCKED_SHARE,
        lam=LOCKED_LAMBDA,
        games=GAMES_PER_PASS,
    ),
    dict(
        name="own64_shared",
        runner="native",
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
)

CSV_COLUMNS = [
    "game",
    "stages",
    "game_seed",
    "arm",
    "runner",
    "kind",
    "value_mode",
    "width",
    "params_per_run",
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


class SeparateValueMLP(torch.nn.Module):
    """Separate-trunk factored policy + value MLPs batched across runs R (M1):
      - policy_net: D -> W -> W -> A, GELU hidden layers, 0.01x output layer init (seeded by seed)
      - value_net:  D -> W -> W -> 1, GELU hidden layers, standard torch.nn.Linear Kaiming fan_in=W init
                    (seeded by seed + 100_000), squeezing last dim [..., 0] to (R, NI) for T.loss_of.
    """

    def __init__(
        self,
        game,
        seeds: list[int],
        width: int = 64,
        value_seed_offset: int = VMLP_VALUE_SEED_OFFSET,
    ):
        super().__init__()
        self.x = game.inputs
        d_in = int(self.x.shape[1])
        p_sizes = [d_in, width, width, game.A]
        v_sizes = [d_in, width, width, 1]
        p_layers, v_layers = [], []
        for seed in seeds:
            torch.manual_seed(int(seed))
            pl = [torch.nn.Linear(a, b) for a, b in zip(p_sizes, p_sizes[1:])]
            with torch.no_grad():
                pl[-1].weight *= 0.01
                pl[-1].bias *= 0.01
            p_layers.append(pl)

            torch.manual_seed(int(seed) + int(value_seed_offset))
            vl = [torch.nn.Linear(a, b) for a, b in zip(v_sizes, v_sizes[1:])]
            v_layers.append(vl)

        with torch.no_grad():
            self.policy_weights = torch.nn.ParameterList(
                torch.stack([x[k].weight.T for x in p_layers]) for k in range(3)
            )
            self.policy_biases = torch.nn.ParameterList(
                torch.stack([x[k].bias[None] for x in p_layers]) for k in range(3)
            )
            self.value_weights = torch.nn.ParameterList(
                torch.stack([x[k].weight.T for x in v_layers]) for k in range(3)
            )
            self.value_biases = torch.nn.ParameterList(
                torch.stack([x[k].bias[None] for x in v_layers]) for k in range(3)
            )

    def policy_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.policy_weights) + list(self.policy_biases)

    def value_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.value_weights) + list(self.value_biases)

    def forward(self):
        hp = self.x
        for k in range(3):
            hp = torch.matmul(hp, self.policy_weights[k]) + self.policy_biases[k]
            if k < 2:
                hp = torch.nn.functional.gelu(hp)
        hv = self.x
        for k in range(3):
            hv = torch.matmul(hv, self.value_weights[k]) + self.value_biases[k]
            if k < 2:
                hv = torch.nn.functional.gelu(hv)
        return hp, hv[..., 0]


def count_params_per_run(model: torch.nn.Module, n_runs: int) -> int:
    total = sum(p.numel() for p in model.parameters())
    assert total % n_runs == 0, f"Total params {total} not divisible by R={n_runs}"
    return total // n_runs


def make_arm_options(arm: dict, games: int | None = None) -> dict:
    """Build exact t94_trainer options dict for one T34 arm (using value:shared in T.options for vmlp)."""
    gpp = int(arm["games"] if games is None else games)
    opt_value = "shared" if arm["value"] == "vmlp" else arm["value"]
    parts = [
        f"kind:{arm['kind']}",
        f"value:{opt_value}",
        f"width:{arm['width']}",
        f"rate:{arm['rate']}",
        "noise:1",
        "noisy:all",
        f"games:{gpp}",
        f"alpha:{arm['alpha']}",
        f"every:{arm['every']}",
        f"share:{arm['share']}",
        "touch:0",
    ]
    spec = f"{arm['name']}=" + ",".join(parts)
    label, opts = T.options(spec)
    assert label == arm["name"]
    assert opts["ref"] == "own" and opts["noisy"] == "all" and opts["touch"] == 0
    assert opts["noise"] == 1 and opts["odd"] == 0.0 and opts["double"] == 0
    assert opts["layers"] == "shared" and opts["scale"] == "each"
    assert abs(opts["norm"] - LOCKED_NORM) <= 1e-12 and abs(opts["clip"] - LOCKED_CLIP) <= 1e-12
    return opts


def learn_vmlp(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    exact_policies: dict,
    mixed: torch.Tensor,
    keep: dict | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    model_factory=None,
    value_seed_offset: int = VMLP_VALUE_SEED_OFFSET,
):
    """Exact mirror of t94_trainer.learn for T34's locked settings, supporting SeparateValueMLP
    (default) or a shared L.Network (when model_factory is passed for bit-for-bit parity tests).

    Uses identical Adam (lr = o['rate'] -> o['end'] * o['rate']), identical T.loss_of (vf=0.5),
    identical global norm=1.0 clipping over combined parameters, identical draws RNG (1000+s),
    identical T.with_share, and identical L.LAMBDA / L.CLIP handling.
    """
    assert o["noise"] == 1 and o["noisy"] == "all" and o["touch"] == 0
    assert o["odd"] == 0.0 and o["fall"] == 0 and o["avg"] == 0.0
    assert o["ref"] == "own" and o["layers"] == "shared" and o["scale"] == "each"
    assert o["rounds"] == 2 and o["turned"] == 0.0 and o["brake"] == 0.0

    R = len(seeds)
    M = L.MINIBATCHES
    some, rest = bool(mixed.any()), bool((~mixed).any())
    real = torch.float64 if o["double"] else torch.float32

    usual_width, usual_clip = L.WIDTH, L.CLIP
    try:
        L.WIDTH = o["width"]
        if model_factory is not None:
            model = model_factory(game, seeds)
        else:
            model = SeparateValueMLP(game, seeds, width=o["width"], value_seed_offset=value_seed_offset)
        L.WIDTH = usual_width

        if o["double"]:
            model.double()
            game.final = game.final.double()
        else:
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
        alpha = torch.full((R,), o["alpha"], dtype=real)
        turned, brake = (
            torch.full((R,), o[k], dtype=real) if o[k] else None for k in ("turned", "brake")
        )
        reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
        batch = o["games"]
        part = torch.arange(batch) * M // batch
        keep_at_set = set(range(100, passes + 1, 100) if keep_at is None else keep_at)

        def now():
            with torch.no_grad():
                logits, v = forward()
                return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()

        old, values = now()
        plans = [game.plan(x) for x in old.double().exp()]
        if 0 in keep_at_set and keep is not None:
            keep[0] = old.double().exp()

        rows, steps, bites, moved, far = [], 0, torch.zeros(R), torch.zeros(R), torch.zeros(R)
        for t in range(1, passes + 1):
            for g in groups:
                g["lr"] = g["start"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))
            _, share = T.eased(o, t)
            toward = T.with_share(game, reference, share) if share else reference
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
                    weight = torch.bincount(
                        part + M * leaves[order], minlength=M * game.L
                    ).view(game.L, M).to(real)
                    parts.append(T.sums(game, adv, ret, weight, real))
                parts = [torch.stack(x, 1) for x in zip(*parts)]
                minibatches = list(zip(*parts))
                for minibatch in minibatches:
                    loss = T.loss_of(game, both, old, toward, spread, alpha, minibatch, turned, brake)
                    grads = torch.autograd.grad(loss.sum(), everything)
                    norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
                    shrink = (
                        (o["norm"] / (norm + 1e-6)).clamp_max(1.0)
                        if o["norm"]
                        else torch.ones(R, dtype=real)
                    )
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
                                step = g["lr"] * (m / (1 - 0.9 ** steps)) / (
                                    (v / (1 - 0.999 ** steps)).sqrt() + 1e-8
                                )
                                p.sub_(step)

            before = old
            old, values = now()
            moved += (
                ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values > 0.2
            )
            if some:
                far += (old.exp() - before.exp()).abs().amax(2)[:, mixed].mean(1)
            if t % o["every"] == 0 and not 0 < o["last_copy"] < t:
                reference = old.clone()
            policies = old.double().exp()
            plans = [game.plan(x) for x in policies]
            if keep is not None and t in keep_at_set:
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
    finally:
        L.WIDTH = usual_width
        L.CLIP = usual_clip


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def run_arm(
    json_path: str | Path,
    arm: dict,
    seeds: list[int],
    passes: int,
    games: int | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
):
    """Execute one T34 arm obeying B3/M2 runner contract.

    Contract:
      (a) Fresh L.Game(json_path) per arm (zero cross-arm game.inputs mutation leakage).
      (b) Explicit `if opts["kind"] == "own": game.inputs = torch.eye(game.NI, dtype=torch.float32)`.
      (c) Dummy uniform exact_policies dict ({t: uniform for t in marks}) + all-False mixed tensor.
      (d) try ... finally restoration of L.LAMBDA, L.CLIP, and L.WIDTH.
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
        if arm["runner"] == "native":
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
        elif arm["runner"] == "vmlp":
            rows, final_pol = learn_vmlp(
                game,
                list(seeds),
                int(passes),
                opts,
                exact_policies,
                mixed,
                keep=keep,
                keep_at=keep_at,
            )
        else:
            raise ValueError(f"Unknown runner: {arm['runner']}")
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width

    cpu_s_arm = time.process_time() - t0
    return game, opts, rows, final_pol, cpu_s_arm


def window_geomean_native(rows, t_lo_excl: float, t_hi_incl: float, seeds: list[int]):
    """Exact log-averaged geometric mean of t % 7 == 0 checkpoints in (t_lo_excl, t_hi_incl]
    from t94_trainer.learn / learn_vmlp rows."""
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
        game, opts, rows, final_pol, cpu_s_arm = run_arm(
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

        params_per_run = EXPECTED_PARAMS_PER_RUN[arm_name]
        saved_arms[arm_name] = dict(
            runner=arm["runner"],
            kind=arm["kind"],
            value=arm["value"],
            width=arm["width"],
            params_per_run=params_per_run,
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
        w600_nb = [r[7] for r in rows if r[1] % 7 == 0 and 480 < r[1] <= 600]
        nb_mean = sum(w600_nb) / len(w600_nb)
        print(
            f"  {name} | {arm_name:12s} ({arm['runner']:6s},w={arm['width']:3d},p={params_per_run:5d}) | "
            f"w300({n_300})={gm_300:.4e} | w600({n_600})={gm_600:.4e} ({gm_600/gm_300:.3f}x) | "
            f"t600={gm_t600:.4e} | nb={nb_mean:.3f} | {cpu_s_arm:.2f}s",
            flush=True,
        )
        per_arm_results.append((arm, rows, cpu_s_arm))

    cpu_s_game = time.process_time() - t_game_start

    all_csv_rows = []
    for arm, rows, cpu_s_arm in per_arm_results:
        params_per_run = EXPECTED_PARAMS_PER_RUN[arm["name"]]
        for row in rows:
            all_csv_rows.append(
                dict(
                    game=name,
                    stages=stages,
                    game_seed=game_seed,
                    arm=arm["name"],
                    runner=arm["runner"],
                    kind=arm["kind"],
                    value_mode=arm["value"],
                    width=arm["width"],
                    params_per_run=params_per_run,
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
        f"[DONE] {name}: 5 arms x {len(seeds)} seeds, total_cpu={total_cpu:.2f}s -> "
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
        f"th34_run: {len(games)} games, passes={args.passes}, lam={LOCKED_LAMBDA}, "
        f"alpha={LOCKED_ALPHA}, every={LOCKED_EVERY}, share={LOCKED_SHARE}, "
        f"games_per_pass={GAMES_PER_PASS}, seeds={seeds}, arms={[a['name'] for a in ARMS]}",
        flush=True,
    )
    t_all = time.process_time()
    for meta in games:
        run_one_game(meta, args.out, passes=args.passes, seeds=seeds, force=args.force)
    print(f"th34_run finished all {len(games)} games in {time.process_time() - t_all:.2f} cpu-s", flush=True)


if __name__ == "__main__":
    main()
