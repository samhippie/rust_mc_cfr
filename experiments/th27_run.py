"""Topic T27: Matched three-suite solver runner (exact, sampled, small-network learner).

Runs on the exact same manifest of paired rare-threat games (trial: 1 base x 5 q = 5 games;
main: 8 bases x 5 q = 40 games):
  1. exact   (cfr-lab Python):  lab-cb01a5a.exe --algos plus,pdcfr+/guess:cur:1:0.5 --est full
                                --steps 200000 --first 1 --points 50 --nc plain --jobs 1
                                (no --stop, so nash_conv_last can never stop before avg nc/range <= 1e-4)
  2. sampled (cfr-lab Python):  lab-cb01a5a.exe --algos dcfr:2:0.5:1 --est es+even:opp/predict
                                --batch nodes:200 --seeds 1201801,1201802,1201803,1201804
                                --touches 290000 --first 290000 --points 1 --at 29000 --nc plain --jobs 1
  3. learner (t29-torch Python): zero edits to t94_trainer.py / t29_learn.py; passes=600,
                                games=128, lam=0.95, share=0.01, every=100, seeds=1201811,1201812,
                                continuous Adam/LR across 1..600:
                                  - const: alpha = 0.10 throughout t = 1..600
                                  - ease:  alpha = 0.10 for t = 1..300, linearly eased 0.10 -> 0.01
                                           over t = 301..500, held at 0.01 for t = 501..600.

CLI:
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe   experiments/th27_run.py exact   --mode trial|main
    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe   experiments/th27_run.py sampled --mode trial|main
    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe experiments/th27_run.py learner --mode trial|main
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

LAB_BIN = Path("F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe")
HOME = Path("F:/claude-hdd-scratch/theory/T27")

# Exact suite constants
EXACT_ALGOS = ("plus", "pdcfr+/guess:cur:1:0.5")
EXACT_STEPS = 200_000
EXACT_POINTS = 50

# Sampled suite constants (seeds from reserved 1,201,800-1,201,899)
SAMPLED_ALGO = "dcfr:2:0.5:1"
SAMPLED_EST = "es+even:opp/predict"
SAMPLED_BATCH = "nodes:200"
SAMPLED_SEEDS = (1201801, 1201802, 1201803, 1201804)
SAMPLED_MARKS = (
    ("w1000", 1_000, 29_000),
    ("w10000", 10_000, 290_000),
)

# Learner suite constants (seeds from reserved 1,201,800-1,201,899)
LEARNER_PASSES = 600
LEARNER_GAMES = 128
LEARNER_LAMBDA = 0.95
LEARNER_SHARE = 0.01
LEARNER_EVERY = 100
LEARNER_ALPHA_START = 0.10
LEARNER_ALPHA_END = 0.01
LEARNER_EASE_T_START = 300
LEARNER_EASE_T_END = 500
LEARNER_SEEDS = (1201811, 1201812)
LEARNER_ARMS = ("const", "ease")
LEARNER_KEEP_AT = (300, 600)

EXACT_COLS = [
    "base_idx", "base_seed", "q", "q_tag", "game", "tree_hash", "payoff_range",
    "algo", "steps", "nash_conv", "nash_conv_norm", "nash_conv_last", "nash_conv_last_norm",
    "value", "seconds", "nc_mode",
]

SAMPLED_COLS = [
    "base_idx", "base_seed", "q", "q_tag", "game", "tree_hash", "nodes", "payoff_range",
    "algo", "est", "batch", "seed", "mark", "target_work", "target_touches",
    "steps", "touches", "work", "seconds", "nash_conv", "nash_conv_norm",
    "nash_conv_last", "nash_conv_last_norm", "value", "nc_mode",
]

LEARNER_COLS = [
    "base_idx", "base_seed", "q", "q_tag", "game", "arm", "alpha_start", "alpha_end",
    "share", "every", "lam", "passes", "games_per_pass", "train_seed", "t",
    "level", "spread", "norm_bites", "moved20", "cpu_s_game",
]


def delayed_ease_alpha(
    t: int,
    alpha_start: float = LEARNER_ALPHA_START,
    alpha_end: float = LEARNER_ALPHA_END,
    t_start: int = LEARNER_EASE_T_START,
    t_end: int = LEARNER_EASE_T_END,
) -> float:
    """Delayed linear easing schedule:
      - t <= 300: alpha = 0.10
      - 301 <= t <= 500: linear from (300, 0.10) to (500, 0.01)
      - t >= 501: alpha = 0.01
    """
    if t <= t_start:
        return float(alpha_start)
    if t >= t_end:
        return float(alpha_end)
    frac = (t - t_start) / float(t_end - t_start)
    return float(alpha_start + (alpha_end - alpha_start) * frac)


def mode_paths(mode: str, home: Path = HOME) -> dict[str, Path]:
    assert mode in ("trial", "main"), mode
    base = home / mode
    return dict(
        base=base,
        manifest=home / f"{mode}_manifest.json",
        exact_raw=base / "exact_raw.csv",
        exact_timing=base / "exact_timing.json",
        sampled_raw=base / "sampled_raw.csv",
        sampled_timing=base / "sampled_timing.json",
        learner_dir=base / "learner",
        learner_timing=base / "learner_timing.json",
    )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def lab_cmd(*args: str, binary: Path = LAB_BIN) -> str:
    if not binary.exists():
        raise FileNotFoundError(f"Pinned lab binary missing: {binary}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    proc = subprocess.run(
        [str(binary), *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"lab {' '.join(map(str, args))} failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}")
    return proc.stdout


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return [{k.strip(): v.strip() for k, v in row.items() if k is not None} for row in reader]


# ---------------------------------------------------------------------------- 1. Exact solver suite


def run_exact(
    mode: str,
    home: Path = HOME,
    steps: int = EXACT_STEPS,
    points: int = EXACT_POINTS,
    algos: tuple[str, ...] = EXACT_ALGOS,
    binary: Path = LAB_BIN,
    force: bool = False,
) -> Path:
    paths = mode_paths(mode, home=home)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    games = manifest["games"]
    out_csv = paths["exact_raw"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    done_games: set[str] = set()
    if out_csv.exists() and not force:
        counts: dict[str, set[str]] = {}
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                counts.setdefault(r["game"], set()).add(r["algo"])
        for gname, seen_a in counts.items():
            if len(seen_a) >= len(algos):
                done_games.add(gname)
    else:
        with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=EXACT_COLS, lineterminator="\n").writeheader()

    # Group by base_idx for clean batched execution & progress
    by_base: dict[int, list[dict]] = {}
    for g in games:
        by_base.setdefault(int(g["base_idx"]), []).append(g)

    t0 = time.time()
    n_run = 0
    n_skip = 0
    algo_arg = ",".join(algos)

    for b_idx in sorted(by_base):
        todo = [g for g in by_base[b_idx] if g["game"] not in done_games]
        n_skip += len(by_base[b_idx]) - len(todo)
        if not todo:
            continue

        spec_to_meta = {g["tree_spec"]: g for g in todo}
        games_arg = ",".join(g["tree_spec"] for g in todo)
        t_b = time.time()
        out = lab_cmd(
            "run",
            "--games", games_arg,
            "--algos", algo_arg,
            "--est", "full",
            "--steps", str(steps),
            "--first", "1",
            "--points", str(points),
            "--nc", "plain",
            "--jobs", "1",
            binary=binary,
        )
        rows = parse_csv_rows(out)
        if not rows:
            raise RuntimeError(f"Empty exact output for base {b_idx}")

        out_rows = []
        hit_summary: dict[tuple[str, str], int | None] = {}
        for r in rows:
            meta = spec_to_meta[r["game"]]
            rng = float(meta["payoff_range"])
            nc = float(r["nash_conv"])
            nc_last = float(r["nash_conv_last"])
            st = int(r["steps"])
            al = r["rule"]
            nc_norm = nc / rng
            key = (meta["game"], al)
            if key not in hit_summary:
                hit_summary[key] = None
            if hit_summary[key] is None and nc_norm <= 1e-4:
                hit_summary[key] = st
            out_rows.append(
                dict(
                    base_idx=int(meta["base_idx"]),
                    base_seed=int(meta["base_seed"]),
                    q=float(meta["q"]),
                    q_tag=meta["q_tag"],
                    game=meta["game"],
                    tree_hash=meta["tree_hash"],
                    payoff_range=rng,
                    algo=al,
                    steps=st,
                    nash_conv=nc,
                    nash_conv_norm=nc_norm,
                    nash_conv_last=nc_last,
                    nash_conv_last_norm=nc_last / rng,
                    value=float(r["value"]),
                    seconds=float(r["seconds"]),
                    nc_mode=r.get("nc_mode", "plain"),
                )
            )

        with open(out_csv, "a", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=EXACT_COLS, lineterminator="\n").writerows(out_rows)
        n_run += len(todo)
        wall_b = time.time() - t_b

        # Print compact per-base crossing summary at avg nc/range <= 1e-4
        parts = []
        for g in todo:
            p_plus = hit_summary.get((g["game"], "plus"))
            p_pd = hit_summary.get((g["game"], "pdcfr+/guess:cur:1:0.5"))
            parts.append(f"{g['q_tag']}:+={p_plus}/pd={p_pd}")
        print(
            f"  [exact:{mode}] base {b_idx} (seed={todo[0]['base_seed']}) wall={wall_b:.2f}s "
            f"rows={len(out_rows)} | 1e-4 hits: " + " ".join(parts),
            flush=True,
        )

    elapsed = time.time() - t0
    timing = dict(
        topic="T27",
        suite="exact",
        mode=mode,
        n_run=n_run,
        n_skip=n_skip,
        steps=steps,
        points=points,
        algos=list(algos),
        wall_s=round(elapsed, 3),
    )
    atomic_write_text(paths["exact_timing"], json.dumps(timing, indent=2) + "\n")
    print(f"[exact:{mode}] finished {n_run} games (skipped {n_skip}) in {elapsed:.2f}s -> {out_csv}", flush=True)
    return out_csv


# ---------------------------------------------------------------------------- 2. Sampled solver suite


def run_sampled(
    mode: str,
    home: Path = HOME,
    seeds: tuple[int, ...] = SAMPLED_SEEDS,
    binary: Path = LAB_BIN,
    force: bool = False,
) -> Path:
    paths = mode_paths(mode, home=home)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    games = manifest["games"]
    out_csv = paths["sampled_raw"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    done_games: set[str] = set()
    if out_csv.exists() and not force:
        counts: dict[str, set[tuple[int, str]]] = {}
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                counts.setdefault(r["game"], set()).add((int(r["seed"]), r["mark"]))
        expected = len(seeds) * len(SAMPLED_MARKS)
        for gname, seen in counts.items():
            if len(seen) >= expected:
                done_games.add(gname)
    else:
        with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=SAMPLED_COLS, lineterminator="\n").writeheader()

    by_base: dict[int, list[dict]] = {}
    for g in games:
        by_base.setdefault(int(g["base_idx"]), []).append(g)

    t0 = time.time()
    n_run = 0
    n_skip = 0
    seed_arg = ",".join(str(s) for s in seeds)
    max_touches = max(t for _, _, t in SAMPLED_MARKS)
    extra_touches = sorted({t for _, _, t in SAMPLED_MARKS if t < max_touches})

    for b_idx in sorted(by_base):
        todo = [g for g in by_base[b_idx] if g["game"] not in done_games]
        n_skip += len(by_base[b_idx]) - len(todo)
        if not todo:
            continue

        spec_to_meta = {g["tree_spec"]: g for g in todo}
        games_arg = ",".join(g["tree_spec"] for g in todo)
        cmd = [
            "run",
            "--games", games_arg,
            "--algos", SAMPLED_ALGO,
            "--est", SAMPLED_EST,
            "--batch", SAMPLED_BATCH,
            "--seeds", seed_arg,
            "--touches", str(max_touches),
            "--first", str(max_touches),
            "--points", "1",
            "--nc", "plain",
            "--jobs", "1",
        ]
        if extra_touches:
            cmd += ["--at", ",".join(str(x) for x in extra_touches)]

        t_b = time.time()
        out = lab_cmd(*cmd, binary=binary)
        rows = parse_csv_rows(out)

        by_gs: dict[tuple[str, int], list[dict]] = {}
        for r in rows:
            by_gs.setdefault((r["game"], int(r["seed"])), []).append(r)

        out_rows = []
        gm_w1000: dict[str, float] = {}
        for g in todo:
            spec = g["tree_spec"]
            nodes = int(g["nodes"])
            rng = float(g["payoff_range"])
            w1k_vals = []
            for s in seeds:
                s_rows = sorted(by_gs[(spec, s)], key=lambda x: int(x["touches"]))
                for m_name, m_work, m_touches in SAMPLED_MARKS:
                    hit = next((r for r in s_rows if int(r["touches"]) >= m_touches), None)
                    if hit is None:
                        raise RuntimeError(f"Missing sampled mark {m_name} ({m_touches}) for {g['game']} seed={s}")
                    t_hit = int(hit["touches"])
                    nc = float(hit["nash_conv"])
                    nc_last = float(hit["nash_conv_last"])
                    nc_norm = nc / rng
                    if m_name == "w1000":
                        w1k_vals.append(nc_norm)
                    out_rows.append(
                        dict(
                            base_idx=int(g["base_idx"]),
                            base_seed=int(g["base_seed"]),
                            q=float(g["q"]),
                            q_tag=g["q_tag"],
                            game=g["game"],
                            tree_hash=g["tree_hash"],
                            nodes=nodes,
                            payoff_range=rng,
                            algo=SAMPLED_ALGO,
                            est=SAMPLED_EST,
                            batch=SAMPLED_BATCH,
                            seed=s,
                            mark=m_name,
                            target_work=m_work,
                            target_touches=m_touches,
                            steps=int(hit["steps"]),
                            touches=t_hit,
                            work=t_hit / nodes,
                            seconds=float(hit["seconds"]),
                            nash_conv=nc,
                            nash_conv_norm=nc_norm,
                            nash_conv_last=nc_last,
                            nash_conv_last_norm=nc_last / rng,
                            value=float(hit["value"]),
                            nc_mode=hit.get("nc_mode", "plain"),
                        )
                    )
            gm_w1000[g["q_tag"]] = math.exp(sum(math.log(max(v, 1e-17)) for v in w1k_vals) / len(w1k_vals))

        with open(out_csv, "a", encoding="utf-8", newline="\n") as f:
            csv.DictWriter(f, fieldnames=SAMPLED_COLS, lineterminator="\n").writerows(out_rows)
        n_run += len(todo)
        wall_b = time.time() - t_b
        q_str = " ".join(f"{g['q_tag']}={gm_w1000[g['q_tag']]:.3e}" for g in todo)
        print(
            f"  [sampled:{mode}] base {b_idx} (seed={todo[0]['base_seed']}) wall={wall_b:.2f}s | w1000 nc/rng: {q_str}",
            flush=True,
        )

    elapsed = time.time() - t0
    timing = dict(
        topic="T27",
        suite="sampled",
        mode=mode,
        n_run=n_run,
        n_skip=n_skip,
        algo=SAMPLED_ALGO,
        est=SAMPLED_EST,
        batch=SAMPLED_BATCH,
        seeds=list(seeds),
        wall_s=round(elapsed, 3),
    )
    atomic_write_text(paths["sampled_timing"], json.dumps(timing, indent=2) + "\n")
    print(f"[sampled:{mode}] finished {n_run} games (skipped {n_skip}) in {elapsed:.2f}s -> {out_csv}", flush=True)
    return out_csv


# ---------------------------------------------------------------------------- 3. Small-network learner suite


def make_learner_options(
    alpha: float = LEARNER_ALPHA_START,
    share: float = LEARNER_SHARE,
    every: int = LEARNER_EVERY,
    games: int = LEARNER_GAMES,
) -> dict:
    """Build exact t94_trainer options dictionary (zero edits to t94_trainer.py)."""
    import t94_trainer as T

    spec = (
        f"t27=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:{alpha},share:{share},every:{int(every)},touch:0"
    )
    _, o = T.options(spec)
    return o


def learn_t27(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    exact_policies: dict | None = None,
    mixed=None,
    alpha_fn=None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
):
    """Small-network magnetic-pull learner mirroring t94_trainer.learn line-for-line,
    supporting custom per-pass (scalar or per-run length-R) alpha_fn(t) with continuous Adam/LR.

    `game` may be a single t29_learn.Game or a length-R list of topology-identical t29_learn.Game
    instances (same NI, A, L, legal, inputs, chance, own; differing only in leaf payoffs `value`),
    enabling exact bit-for-bit batching of all 5 q-levels x 2 arms x 2 seeds (R=20) per base.
    When alpha_fn is None (or returns constant o['alpha']), matches t94_trainer.learn bit-for-bit.
    """
    import torch
    import t29_learn as L
    import t94_trainer as T

    torch.set_num_threads(1)
    assert abs(L.LAMBDA - LEARNER_LAMBDA) <= 1e-12, f"Unexpected L.LAMBDA={L.LAMBDA}"
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "own"
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["avg"] == 0.0 and o["rounds"] == 2 and o["last_copy"] == 0

    R = len(seeds)
    if isinstance(game, (list, tuple)):
        assert len(game) == R
        games_r = list(game)
        g0 = games_r[0]
        for gr in games_r[1:]:
            assert gr.NI == g0.NI and gr.A == g0.A and gr.L == g0.L
            assert torch.equal(gr.legal, g0.legal) and torch.equal(gr.inputs, g0.inputs)
    else:
        g0 = game
        games_r = [game] * R

    some = bool(mixed.any()) if mixed is not None else False
    rest = bool((~mixed).any()) if mixed is not None else False
    real = torch.float32
    usual, L.WIDTH = L.WIDTH, o["width"]
    try:
        model = L.Network(g0, seeds)
    finally:
        L.WIDTH = usual
    for gr in games_r:
        gr.final = gr.final.float()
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
    reference = torch.log_softmax(torch.where(g0.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
    batch = o["games"]
    M = L.MINIBATCHES
    part = torch.arange(batch) * M // batch
    keep_set = set(range(100, passes + 1, 100) if keep_at is None else keep_at)

    def now():
        with torch.no_grad():
            logits, v = forward()
            return torch.log_softmax(torch.where(g0.legal, logits, L.MASKED), 2), v.clone()

    old, values = now()
    plans = [games_r[r].plan(x) for r, x in enumerate(old.double().exp())]
    if 0 in keep_set and keep is not None:
        keep[0] = old.double().exp()

    rows = []
    steps = 0
    bites = torch.zeros(R)
    moved = torch.zeros(R)
    far = torch.zeros(R)

    for t in range(1, passes + 1):
        for g in groups:
            g["lr"] = g["start"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))

        if alpha_fn is not None:
            pull = alpha_fn(t)
            if isinstance(pull, (list, tuple)):
                assert len(pull) == R
                alpha = torch.tensor(pull, dtype=real)
            else:
                alpha = torch.full((R,), float(pull), dtype=real)
            share = o["share"]
        else:
            pull, share = T.eased(o, t)
            if o["fall"]:
                alpha = torch.full((R,), pull, dtype=real)

        toward = T.with_share(g0, reference, share) if share else reference

        played = []
        for r in range(R):
            gr = games_r[r]
            chances = gr.reach(plans[r])
            adv, ret = L.advantages(gr, values[r])
            ends = chances.cumsum(0)
            leaves = torch.searchsorted(
                ends,
                torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1],
                right=True,
            ).clamp_max(gr.L - 1)
            n = torch.bincount(leaves, minlength=gr.L).to(real)
            nd = n[gr.d_leaf]
            mean = (nd * adv).sum() / nd.sum()
            played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, n))

        spread = torch.stack([x[3] for x in played])
        for _ in range(o["rounds"]):
            parts = []
            for r, (leaves, adv, ret, _, _n) in enumerate(played):
                gr = games_r[r]
                order = torch.randperm(batch, generator=draws[r])
                weight = torch.bincount(part + M * leaves[order], minlength=M * gr.L).view(gr.L, M).to(real)
                parts.append(T.sums(gr, adv, ret, weight, real))
            parts = [torch.stack(x, 1) for x in zip(*parts)]
            for minibatch in zip(*parts):
                loss = L.loss_of(g0, both, old, toward, spread, alpha, *minibatch)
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
        moved += ((old - before).exp() - 1).abs().masked_fill(~g0.legal, 0).flatten(1).max(1).values > 0.2
        if some:
            far += (old.exp() - before.exp()).abs().amax(2)[:, mixed].mean(1)
        if t % o["every"] == 0:
            reference = old.clone()

        policies = old.double().exp()
        plans = [games_r[r].plan(x) for r, x in enumerate(policies)]
        if keep is not None and t in keep_set:
            keep[t] = policies.clone()

        if t % 7 == 0 or t % 100 == 0:
            e = exact_policies[t] if exact_policies is not None else None
            for r in range(R):
                gr = games_r[r]
                x = policies[r]
                if e is not None and mixed is not None:
                    a, b = (torch.where(k[:, None], e, x) for k in (mixed, ~mixed))
                    gap = (x - e).abs().amax(1)
                    ex_m = gr.nash_conv(a) if some else None
                    ex_o = gr.nash_conv(b)
                    off_m = gap[mixed].max().item() if some else None
                    off_o = gap[~mixed].max().item() if rest else None
                    st_m = (far[r] / t).item() if some else None
                else:
                    ex_m = ex_o = off_m = off_o = st_m = None
                rows.append((
                    r,
                    seeds[r],
                    t,
                    gr.nash_conv(x),
                    ex_m,
                    ex_o,
                    off_m,
                    off_o,
                    (bites[r] / steps).item(),
                    (moved[r] / t).item(),
                    spread[r].item(),
                    st_m,
                ))

    return rows, policies


def _write_learner_game_outputs(
    meta: dict,
    base_game,
    out_dir: Path,
    passes: int,
    seeds: tuple[int, ...],
    arm_rows: dict[str, list[tuple]],
    arm_kept: dict[str, dict[int, object]],
    cpu_s_per_game: float,
    batched_mode: str,
) -> None:
    gname = meta["game"]
    out_csv = out_dir / f"{gname}.csv"
    out_pol = out_dir / f"{gname}_policies.json"

    csv_rows = []
    pol_payload = dict(
        game=gname,
        base_idx=int(meta["base_idx"]),
        base_seed=int(meta["base_seed"]),
        q=float(meta["q"]),
        q_tag=meta["q_tag"],
        passes=passes,
        games_per_pass=LEARNER_GAMES,
        lam=LEARNER_LAMBDA,
        share=LEARNER_SHARE,
        every=LEARNER_EVERY,
        seeds=list(seeds),
        keep_at=list(LEARNER_KEEP_AT),
        batched_mode=batched_mode,
        arms={},
    )

    summary_str = []
    for arm in LEARNER_ARMS:
        a_end = LEARNER_ALPHA_START if arm == "const" else LEARNER_ALPHA_END
        for r in arm_rows[arm]:
            csv_rows.append(
                dict(
                    base_idx=int(meta["base_idx"]),
                    base_seed=int(meta["base_seed"]),
                    q=float(meta["q"]),
                    q_tag=meta["q_tag"],
                    game=gname,
                    arm=arm,
                    alpha_start=LEARNER_ALPHA_START,
                    alpha_end=a_end,
                    share=LEARNER_SHARE,
                    every=LEARNER_EVERY,
                    lam=LEARNER_LAMBDA,
                    passes=passes,
                    games_per_pass=LEARNER_GAMES,
                    train_seed=int(r[0]),
                    t=int(r[1]),
                    level=f"{r[2]:.10e}",
                    spread=f"{r[9]:.6g}",
                    norm_bites=f"{r[7]:.6g}",
                    moved20=f"{r[8]:.6g}",
                    cpu_s_game=f"{cpu_s_per_game:.3f}",
                )
            )

        seeds_block = {}
        for idx_s, s in enumerate(seeds):
            ckpts_pol = {}
            t29_nc = {}
            for ck in LEARNER_KEEP_AT:
                pol_raw = arm_kept[arm][ck][idx_s].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                t29_nc[str(ck)] = float(base_game.nash_conv(pol_t))
            seeds_block[str(s)] = dict(ckpts=ckpts_pol, t29_nc=t29_nc)
        pol_payload["arms"][arm] = dict(
            alpha_start=LEARNER_ALPHA_START,
            alpha_end=a_end,
            seeds=seeds_block,
        )

        w600_logs = [math.log(max(r[2], 1e-17)) for r in arm_rows[arm] if r[1] > passes * 0.8 and r[1] % 7 == 0]
        w300_logs = [math.log(max(r[2], 1e-17)) for r in arm_rows[arm] if 240 < r[1] <= 300 and r[1] % 7 == 0]
        gm600 = math.exp(sum(w600_logs) / len(w600_logs)) if w600_logs else math.nan
        gm300 = math.exp(sum(w300_logs) / len(w300_logs)) if w300_logs else math.nan
        summary_str.append(f"{arm}:w300={gm300:.3e}/w600={gm600:.3e}")

    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LEARNER_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(csv_rows)
    atomic_write_text(out_csv, buf.getvalue())
    atomic_write_text(out_pol, json.dumps(pol_payload))

    print(
        f"  [learner] {gname:18s} cpu={cpu_s_per_game:5.2f}s | " + " | ".join(summary_str),
        flush=True,
    )


def run_learner_base(
    base_games: list[dict],
    out_dir: Path,
    passes: int = LEARNER_PASSES,
    seeds: tuple[int, ...] = LEARNER_SEEDS,
    force: bool = False,
) -> float:
    """Run all 5 q-levels x 2 arms x 2 seeds (R=20) of one base side-by-side in a single batched
    PyTorch tensor (exact bit-for-bit parity with t94_trainer.learn, verified in th27_tests.py)."""
    import torch
    import t29_learn as L

    torch.set_num_threads(1)
    todo = [
        g for g in base_games
        if force or not ((out_dir / f"{g['game']}.csv").exists() and (out_dir / f"{g['game']}_policies.json").exists())
    ]
    if not todo:
        print(f"  [learner:SKIP] base {base_games[0]['base_idx']} (all {len(base_games)} games exist)", flush=True)
        return 0.0

    t0 = time.process_time()
    n_s = len(seeds)
    o = make_learner_options()

    games_loaded = []
    games_r = []
    seeds_r = []
    run_map = []  # (game_idx_in_todo, arm_name, seed_idx)
    for gi, meta in enumerate(todo):
        g_obj = L.Game(meta["json_path"])
        val_range = float((g_obj.value.max() - g_obj.value.min()).item())
        if abs(val_range - 2.0) > 1e-12:
            raise ValueError(f"{meta['game']}: expected range == 2.0, got {val_range}")
        games_loaded.append(g_obj)
        for arm in LEARNER_ARMS:
            for si, s in enumerate(seeds):
                games_r.append(g_obj)
                seeds_r.append(s)
                run_map.append((gi, arm, si))

    def alpha_all(t: int):
        a_c = LEARNER_ALPHA_START
        a_e = delayed_ease_alpha(t)
        return [a_c if arm == "const" else a_e for _, arm, _ in run_map]

    kept_all: dict[int, torch.Tensor] = {}
    raw_rows, _ = learn_t27(
        games_r, seeds_r, passes, o,
        exact_policies=None, mixed=None,
        alpha_fn=alpha_all, keep_at=LEARNER_KEEP_AT, keep=kept_all,
    )
    cpu_base = time.process_time() - t0
    cpu_per_game = cpu_base / len(todo)

    per_game_rows: list[dict[str, list[tuple]]] = [{a: [] for a in LEARNER_ARMS} for _ in todo]
    for row in raw_rows:
        r_idx = row[0]
        gi, arm, _si = run_map[r_idx]
        per_game_rows[gi][arm].append(row[1:])

    for gi, meta in enumerate(todo):
        arm_kept: dict[str, dict[int, torch.Tensor]] = {a: {} for a in LEARNER_ARMS}
        for arm in LEARNER_ARMS:
            idxs = [r_i for r_i, (g_i, a_n, _si) in enumerate(run_map) if g_i == gi and a_n == arm]
            for ck in LEARNER_KEEP_AT:
                arm_kept[arm][ck] = kept_all[ck][idxs].clone()
        _write_learner_game_outputs(
            meta, games_loaded[gi], out_dir, passes, seeds,
            per_game_rows[gi], arm_kept, cpu_per_game, batched_mode=f"base_R{len(seeds_r)}",
        )
    return cpu_base


def run_learner(
    mode: str,
    home: Path = HOME,
    passes: int = LEARNER_PASSES,
    seeds: tuple[int, ...] = LEARNER_SEEDS,
    batched_arms: bool = True,
    force: bool = False,
) -> Path:
    paths = mode_paths(mode, home=home)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    games = manifest["games"]
    out_dir = paths["learner_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    by_base: dict[int, list[dict]] = {}
    for g in games:
        by_base.setdefault(int(g["base_idx"]), []).append(g)

    t0 = time.time()
    total_cpu = 0.0
    n_bases_run = 0
    for b_idx in sorted(by_base):
        if batched_arms:
            c = run_learner_base(by_base[b_idx], out_dir, passes=passes, seeds=seeds, force=force)
        else:
            c = sum(
                run_learner_base([g], out_dir, passes=passes, seeds=seeds, force=force)
                for g in by_base[b_idx]
            )
        if c > 0.0:
            n_bases_run += 1
            total_cpu += c
    wall = time.time() - t0
    timing = dict(
        topic="T27",
        suite="learner",
        mode=mode,
        n_bases=len(by_base),
        n_games=len(games),
        n_bases_run=n_bases_run,
        passes=passes,
        seeds=list(seeds),
        batched_base=bool(batched_arms),
        cpu_s=round(total_cpu, 3),
        wall_s=round(wall, 3),
    )
    atomic_write_text(paths["learner_timing"], json.dumps(timing, indent=2) + "\n")
    print(
        f"[learner:{mode}] finished {n_bases_run}/{len(by_base)} bases ({len(games)} games) "
        f"in cpu={total_cpu:.2f}s wall={wall:.2f}s -> {out_dir}",
        flush=True,
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("exact", help="Run exact CFR+ & half-PDCFR+ via lab-cb01a5a.exe")
    pe.add_argument("--mode", choices=("trial", "main"), required=True)
    pe.add_argument("--home", type=Path, default=HOME)
    pe.add_argument("--steps", type=int, default=EXACT_STEPS)
    pe.add_argument("--points", type=int, default=EXACT_POINTS)
    pe.add_argument("--force", action="store_true")

    ps = sub.add_parser("sampled", help="Run sampled DCFR(2,0.5,1) via lab-cb01a5a.exe")
    ps.add_argument("--mode", choices=("trial", "main"), required=True)
    ps.add_argument("--home", type=Path, default=HOME)
    ps.add_argument("--force", action="store_true")

    pl = sub.add_parser("learner", help="Run small-network learner (const vs ease) under t29-torch")
    pl.add_argument("--mode", choices=("trial", "main"), required=True)
    pl.add_argument("--home", type=Path, default=HOME)
    pl.add_argument("--passes", type=int, default=LEARNER_PASSES)
    pl.add_argument("--no-batch-arms", action="store_true")
    pl.add_argument("--force", action="store_true")

    args = ap.parse_args()
    if args.cmd == "exact":
        run_exact(args.mode, home=args.home, steps=args.steps, points=args.points, force=args.force)
    elif args.cmd == "sampled":
        run_sampled(args.mode, home=args.home, force=args.force)
    elif args.cmd == "learner":
        run_learner(args.mode, home=args.home, passes=args.passes, batched_arms=not args.no_batch_arms, force=args.force)


if __name__ == "__main__":
    main()
