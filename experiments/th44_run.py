"""Topic T44: PPO Trust-Region Clipping (clip in {0.10, 0.20, 0.30}) Under Continuous EMA Magnet
(ref_ema99) Across Cyclic A = 5 and Skewed stages = 8.

Zero edits to shared trainers (t29_learn.py, t94_trainer.py) or prior experiment files.
Contains all three subcommands cleanly in one file:
  - select: game selection & strict dedup (120 -> 121) using cfr-lab venv (numpy/th_games).
  - train:  native every100_c20 (R=2 via unmodified t94_trainer.learn) + exact-parity batched EMA
            (R=6: ema99_c10, ema99_c20, ema99_c30 x 2 seeds) using t29-torch venv (PyTorch only).
            Uses local loss_of_t44(...) with 2D (R, 1) lo/hi clip tensors matching t29_learn.py:154-156.
            Logs realized advantage-weighted active PPO clip fraction + moved_clip + native moved20.
            Supports --workers 4 via ProcessPoolExecutor for 4-core mode (self-contained per game).
  - read:   exact float64 parity guards, df=7 paired 95% t-CIs, pre-registered (PP1,PP2,PP3,PP4)
            verdicts on PASSIVE EMA weights (raw secondary), R1-R6 outcome row, structured
            secondaries (two-budget, ema/raw, ece_t3/ce_t3, d1e3/ema_d1e3, active clip fractions),
            and CSV/JSON exports using cfr-lab venv.

CLI:
    python th44_run.py select --mode {trial_a,main_a,trial_b,main_b}
    python th44_run.py train  --domain {a,b} --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th44_run.py read   --a-dir DIR --b-dir DIR --a-manifest PATH --b-manifest PATH --out-prefix PATH
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

RESULTS_DIR = SCRIPT_DIR.parent / "results"
HOME = Path("F:/claude-hdd-scratch/theory/t44")

# --- Shared hyperparameters ---
LOCKED_ALPHA = 0.10
LOCKED_LAMBDA = 0.95
LOCKED_EMA_DECAY = 0.99
GAMES_PER_PASS = 128
LOCKED_LR0 = 0.001
LOCKED_END = 0.1
LOCKED_AVG = 0.99

# --- Domain A (Cyclic A=5) constants & pre-registered seeds (1,227,000-1,227,999) ---
PART_A_SHARE = 0.05
PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_AVG_FROM = 400
PART_A_DEFAULT_SEEDS = (1227801, 1227802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_A_UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

A_TEST_SEED_START = 1227000
A_TEST_SEED_MAX = 1227399
A_TRIAL_SEED_START = 1227900
A_TRIAL_SEED_MAX = 1227949

DEFAULT_TRIAL_A_DIR = HOME / "trial" / "games_a"
DEFAULT_MAIN_A_DIR = HOME / "main" / "games_a"
DEFAULT_TRIAL_A_MANIFEST = HOME / "trial" / "trial_a_manifest.json"
DEFAULT_MAIN_A_MANIFEST = HOME / "main" / "main_a_manifest.json"

DEFAULT_PART_A_PRIOR_CSVS = (
    RESULTS_DIR / "th22-games.csv",
    RESULTS_DIR / "th24-games.csv",
    RESULTS_DIR / "th26-games.csv",
    RESULTS_DIR / "th28-games.csv",
    RESULTS_DIR / "th30-games.csv",
    RESULTS_DIR / "th32-a-games.csv",
    RESULTS_DIR / "th35-a-games.csv",
    RESULTS_DIR / "th36-a-games.csv",
    RESULTS_DIR / "th37-a-games.csv",
    RESULTS_DIR / "th38-a-games.csv",
    RESULTS_DIR / "th39-a-games.csv",
    RESULTS_DIR / "th40-a-games.csv",
    RESULTS_DIR / "th41-a-games.csv",
    RESULTS_DIR / "th42-a-games.csv",
    RESULTS_DIR / "th43-a-games.csv",
)

# --- Domain B (Skewed S=8 ladders) constants & pre-registered seeds ---
PART_B_SHARE = 0.01
PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_AVG_FROM = 200
PART_B_DEFAULT_SEEDS = (1227803, 1227804)
PART_B_SAVE_CKPTS = (300, 600)

B_STAGES = 8
B_P_TYPE = (0.55, 0.25, 0.14, 0.06)
B_TEST_SEED_START = 1227400
B_TEST_SEED_MAX = 1227799
B_TRIAL_SEED_START = 1227950
B_TRIAL_SEED_MAX = 1227999

DEFAULT_TRIAL_B_DIR = HOME / "trial" / "games_b"
DEFAULT_MAIN_B_DIR = HOME / "main" / "games_b"
DEFAULT_TRIAL_B_MANIFEST = HOME / "trial" / "trial_b_manifest.json"
DEFAULT_MAIN_B_MANIFEST = HOME / "main" / "main_b_manifest.json"

DEFAULT_PART_B_PRIOR_CSVS = (
    RESULTS_DIR / "th18-games.csv",
    RESULTS_DIR / "th20-games.csv",
    RESULTS_DIR / "th31-games.csv",
    RESULTS_DIR / "th32-b-games.csv",
    RESULTS_DIR / "th33-games.csv",
    RESULTS_DIR / "th34-games.csv",
    RESULTS_DIR / "th35-b-games.csv",
    RESULTS_DIR / "th36-b-games.csv",
    RESULTS_DIR / "th37-b-games.csv",
    RESULTS_DIR / "th38-b-games.csv",
    RESULTS_DIR / "th39-b-games.csv",
    RESULTS_DIR / "th40-b-games.csv",
    RESULTS_DIR / "th41-b-games.csv",
    RESULTS_DIR / "th42-b-games.csv",
    RESULTS_DIR / "th43-b-games.csv",
)

# --- Arms ---
ARMS = (
    dict(name="every100_c20", ref="own", every=100, decay=None, alpha=LOCKED_ALPHA, clip=0.20),
    dict(name="ema99_c10", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=0.10),
    dict(name="ema99_c20", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=0.20),
    dict(name="ema99_c30", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=0.30),
)
NATIVE_ARM = ARMS[0]
EMA_ARMS = (ARMS[1], ARMS[2], ARMS[3])
ARM_NAMES = tuple(a["name"] for a in ARMS)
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
    "clip",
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
    "moved_clip",
    "active_clip",
    "cpu_s_batch",
    "cpu_s_native",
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
    "clip",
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
    "moved_clip",
    "active_clip",
    "cpu_s_batch",
    "cpu_s_native",
    "cpu_s_game",
]

FLOOR = 1e-17
FLOOR_SENS = 1e-12

W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

ALL_ARM_PAIRS = (
    ("ema99_c10", "ema99_c20"),
    ("ema99_c30", "ema99_c20"),
    ("ema99_c30", "ema99_c10"),
    ("ema99_c20", "every100_c20"),
    ("ema99_c10", "every100_c20"),
    ("ema99_c30", "every100_c20"),
)

PP1_VALUES = ("TIGHT CLIP HELPS A5", "TIGHT CLIP HURTS A5", "UNDECIDED")
PP2_VALUES = ("TIGHT CLIP HELPS S8", "TIGHT CLIP HURTS S8", "UNDECIDED")
PP3_VALUES = ("LOOSE CLIP HELPS A5", "LOOSE CLIP HURTS A5", "UNDECIDED")
PP4_VALUES = ("LOOSE CLIP HELPS S8", "LOOSE CLIP HURTS S8", "UNDECIDED")


def require_files(paths: list[Path], label: str) -> None:
    """Unconditionally raise FileNotFoundError if any required dedup file is missing."""
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise FileNotFoundError(f"T44 {label} dedup discipline requires {pp}, not found!")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


# ==============================================================================
# PART 1: Pre-registered verdicts & R1-R6 partition (pure Python, no numpy/torch)
# ==============================================================================

def verdict_pp1(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "TIGHT CLIP HELPS A5"
    if res["ci_lo"] > 1.15:
        return "TIGHT CLIP HURTS A5"
    return "UNDECIDED"


def verdict_pp2(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "TIGHT CLIP HELPS S8"
    if res["ci_lo"] > 1.15:
        return "TIGHT CLIP HURTS S8"
    return "UNDECIDED"


def verdict_pp3(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "LOOSE CLIP HELPS A5"
    if res["ci_lo"] > 1.15:
        return "LOOSE CLIP HURTS A5"
    return "UNDECIDED"


def verdict_pp4(res: dict) -> str:
    if res["ci_hi"] < 0.85:
        return "LOOSE CLIP HELPS S8"
    if res["ci_lo"] > 1.15:
        return "LOOSE CLIP HURTS S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (PP1, PP2, PP3, PP4) with exact counts (12, 12, 9, 6, 41, 1)."""
    if v1 not in PP1_VALUES:
        raise ValueError(f"Invalid PP1: {v1!r}")
    if v2 not in PP2_VALUES:
        raise ValueError(f"Invalid PP2: {v2!r}")
    if v3 not in PP3_VALUES:
        raise ValueError(f"Invalid PP3: {v3!r}")
    if v4 not in PP4_VALUES:
        raise ValueError(f"Invalid PP4: {v4!r}")

    t_help = (v1 == "TIGHT CLIP HELPS A5") or (v2 == "TIGHT CLIP HELPS S8")
    t_hurt = (v1 == "TIGHT CLIP HURTS A5") or (v2 == "TIGHT CLIP HURTS S8")
    if t_help and not t_hurt:
        t_state = "T_HELP"
    elif t_hurt and not t_help:
        t_state = "T_HURT"
    elif t_help and t_hurt:
        t_state = "T_SPLIT"
    else:
        t_state = "T_UND"

    l_help = (v3 == "LOOSE CLIP HELPS A5") or (v4 == "LOOSE CLIP HELPS S8")
    l_hurt = (v3 == "LOOSE CLIP HURTS A5") or (v4 == "LOOSE CLIP HURTS S8")
    if l_help and not l_hurt:
        l_state = "L_HELP"
    elif l_hurt and not l_help:
        l_state = "L_HURT"
    elif l_help and l_hurt:
        l_state = "L_SPLIT"
    else:
        l_state = "L_UND"

    if t_state == "T_HELP" and l_state in ("L_HURT", "L_UND"):
        row, label = (
            "R1",
            "TIGHT CLIP 0.10 PREFERRED UNDER ref_ema99: beats 0.20 with zero overall regressions "
            "(verify BOTH Domain B ece_t3 rare-type guard AND Domain A d1e3/ema_d1e3 non-regression before promoting!)",
        )
    elif l_state == "L_HELP" and t_state in ("T_HURT", "T_UND"):
        row, label = (
            "R2",
            "LOOSE CLIP 0.30 PREFERRED UNDER ref_ema99: beats 0.20 with zero overall regressions "
            "(verify BOTH Domain B ece_t3 rare-type guard AND Domain A d1e3/ema_d1e3 non-regression before promoting!)",
        )
    elif t_state == "T_HURT" and l_state == "L_HURT":
        row, label = (
            "R3",
            "INTERIOR SWEET SPOT AT clip = 0.20: both 0.10 and 0.30 hurt relative to 0.20 "
            "(keep standard --clip 0.2)",
        )
    elif (t_state == "T_HURT" and l_state == "L_UND") or (t_state == "T_UND" and l_state == "L_HURT"):
        row, label = (
            "R4",
            "ONE-SIDED BOUNDARY (clip = 0.20 SAFE): keep standard --clip 0.2",
        )
    elif t_state == "T_UND" and l_state == "L_UND":
        row, label = (
            "R6",
            "CLIP INSENSITIVE ACROSS [0.10, 0.30]: inspect c30 / c10, raw weights, & ece_t3 secondaries",
        )
    else:
        row, label = (
            "R5",
            "DOMAIN-SPLIT OR NON-MONOTONE CLIP TRADE-OFF: report (PP1..PP4) alongside ece_t3, "
            "d1e3/ema_d1e3, & ema99_c30 / ema99_c10",
        )

    return dict(
        tuple=[v1, v2, v3, v4],
        t_state=t_state,
        l_state=l_state,
        row=row,
        label=label,
        summary=f"{row}: {label}",
    )


# ==============================================================================
# PART 2: Game selection & strict deduplication (cfr-lab venv)
# ==============================================================================

def a_load_dedup_filter(manifest_paths=None, csv_paths=None):
    import th24_games as G24

    mp = [Path(x) for x in (manifest_paths or [])]
    cp = [Path(x) for x in (csv_paths or [])]
    require_files(mp + cp, "Part A")
    return G24.load_dedup_filter(mp, cp)


def b_load_dedup_filter(manifest_paths=None, csv_paths=None, p_type=B_P_TYPE):
    import th31_games as G31

    mp = [Path(x) for x in (manifest_paths or [])]
    cp = [Path(x) for x in (csv_paths or [])]
    require_files(mp + cp, "Part B")
    return G31.load_dedup_filter(mp, cp, p_type=p_type)


def a_select_and_export(out_dir, seed_start, seed_max, count, manifest_json_path, dedup_manifests=None, dedup_csvs=None):
    import th24_games as G24

    mp = [Path(x) for x in (dedup_manifests or [])]
    cp = [Path(x) for x in (dedup_csvs or [])]
    require_files(mp + cp, "Part A")
    return G24.select_and_export(
        out_dir,
        seed_start,
        seed_max,
        count=count,
        manifest_json_path=manifest_json_path,
        dedup_manifests=mp,
        dedup_csvs=cp,
    )


def b_select_and_export(out_dir, seed_start, seed_max, count, manifest_json_path, dedup_manifests=None, dedup_csvs=None, p_type=B_P_TYPE):
    import th31_games as G31

    mp = [Path(x) for x in (dedup_manifests or [])]
    cp = [Path(x) for x in (dedup_csvs or [])]
    require_files(mp + cp, "Part B")
    return G31.select_and_export(
        out_dir,
        seed_start,
        seed_max,
        count=count,
        manifest_json_path=manifest_json_path,
        dedup_manifests=mp,
        dedup_csvs=cp,
        p_type=p_type,
    )


def cmd_select(args):
    prior_a = list(DEFAULT_PART_A_PRIOR_CSVS)
    prior_b = list(DEFAULT_PART_B_PRIOR_CSVS)
    if args.mode == "trial_a":
        require_files(prior_a, "Part A")
        rows, stats = a_select_and_export(
            args.out or str(DEFAULT_TRIAL_A_DIR),
            A_TRIAL_SEED_START,
            A_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=args.manifest_json or str(DEFAULT_TRIAL_A_MANIFEST),
            dedup_manifests=[],
            dedup_csvs=prior_a,
        )
    elif args.mode == "main_a":
        tm = Path(args.trial_a_manifest)
        require_files(prior_a + [tm], "Part A")
        rows, stats = a_select_and_export(
            args.out or str(DEFAULT_MAIN_A_DIR),
            A_TEST_SEED_START,
            A_TEST_SEED_MAX,
            count=8,
            manifest_json_path=args.manifest_json or str(DEFAULT_MAIN_A_MANIFEST),
            dedup_manifests=[tm],
            dedup_csvs=prior_a,
        )
    elif args.mode == "trial_b":
        require_files(prior_b, "Part B")
        rows, stats = b_select_and_export(
            args.out or str(DEFAULT_TRIAL_B_DIR),
            B_TRIAL_SEED_START,
            B_TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=args.manifest_json or str(DEFAULT_TRIAL_B_MANIFEST),
            dedup_manifests=[],
            dedup_csvs=prior_b,
            p_type=B_P_TYPE,
        )
    elif args.mode == "main_b":
        tm = Path(args.trial_b_manifest)
        require_files(prior_b + [tm], "Part B")
        rows, stats = b_select_and_export(
            args.out or str(DEFAULT_MAIN_B_DIR),
            B_TEST_SEED_START,
            B_TEST_SEED_MAX,
            count=8,
            manifest_json_path=args.manifest_json or str(DEFAULT_MAIN_B_MANIFEST),
            dedup_manifests=[tm],
            dedup_csvs=prior_b,
            p_type=B_P_TYPE,
        )
    else:
        raise ValueError(args.mode)
    print(f"[SELECT {args.mode}] n={len(rows)} stats={json.dumps(stats)}", flush=True)


# ==============================================================================
# PART 3: Training runner (t29-torch venv; PyTorch only, no numpy)
# ==============================================================================

def make_arm_options(arm: dict, share: float, games: int = GAMES_PER_PASS, avg: float = LOCKED_AVG, avg_from: int = 0, end: float = LOCKED_END) -> dict:
    import t94_trainer as T

    extra = f",decay:{float(arm['decay'])}" if arm["ref"] == "ema" else ""
    spec = (
        f"{arm['name']}=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:{float(arm['alpha'])},clip:{float(arm['clip'])},turned:0.0,brake:0.0,"
        f"share:{float(share)},odd:0.0,ref:{arm['ref']},every:{int(arm['every'])}{extra},"
        f"touch:0,avg:{float(avg)},avg_from:{int(avg_from)},end:{float(end)}"
    )
    label, o = T.options(spec)
    assert label == arm["name"]
    return o


def weighted_plan_mix(plans_list, weights):
    import torch

    assert len(plans_list) == len(weights) and len(plans_list) > 0
    assert abs(sum(weights) - 1.0) <= 1e-12
    out = torch.zeros_like(plans_list[0], dtype=torch.float64)
    for w, pl in zip(weights, plans_list):
        out = out + float(w) * pl.double()
    return out


def make_dummy_exact_policies(game, passes: int):
    import torch

    uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
    exact_pols = {t: uniform for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0}
    mixed = torch.zeros(game.NI, dtype=torch.bool)
    return exact_pols, mixed


def loss_of_t44(game, model, old, reference, spread, alpha, lo, hi, up, down, visits, returns):
    """Exact t29_learn.py:154-156 loss with per-run 2D (R, 1) PPO clip bounds (lo, hi).

    Also returns realized advantage-weighted active PPO clip fraction per run under no_grad:
        ((ratio > hi).float() * up + (ratio < lo).float() * (-down)).sum(1) / (up - down).sum(1).clamp_min(1e-12)
    """
    import torch
    import t29_learn as L

    logits, values = model()
    logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
    ratio = (logp - old).exp().flatten(1)
    R = lo.shape[0]
    assert lo.shape == (R, 1) and hi.shape == (R, 1)
    assert ratio.shape == (R, game.NI * game.A), f"Expected ratio shape {(R, game.NI * game.A)}, got {tuple(ratio.shape)}"
    n = visits.sum(1)
    gain = (ratio.clamp_max(hi) * up + ratio.clamp_min(lo) * down).sum(1) / n
    pull = (visits * (logp.exp() * (logp - reference)).sum(2)).sum(1) / n
    error = (visits * values * values - 2 * returns * values).sum(1) / n
    loss = (alpha * pull - gain) / spread + L.VALUE * error
    with torch.no_grad():
        active_num = ((ratio > hi).float() * up + (ratio < lo).float() * (-down)).sum(1)
        active_den = (up - down).sum(1).clamp_min(1e-12)
        active_clip = active_num / active_den
    return loss, active_clip


def learn_t44_ema_batched(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    clip_r: list[float],
    decay: float = LOCKED_EMA_DECAY,
    avg: float = LOCKED_AVG,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    kept_avg: dict | None = None,
):
    """Exact-parity batched continuous-EMA anchor learner (ref='ema', every=1, decay=0.99)
    with per-run PPO trust-region clip clip_r.

    Parity guarantees:
      - Uses local loss_of_t44 with 2D (R, 1) lo/hi tensors matching t29_learn.py:154-156.
      - Pass t=1 warmup: initializes reference to exact uniform and averaged to initial weights.
      - Slice-wise EMA update: for r in range(R): a[r].mul_(decay_val).add_(p[r], alpha=1.0 - decay_val).
      - Wraps L.LAMBDA, L.CLIP, and L.WIDTH in try ... finally restoration.
      - Logs cumulative realized advantage-weighted active PPO clip fraction, moved_clip (at each
        arm's own clip_r), and native moved20 (> 0.2).
    """
    import torch
    import t29_learn as L
    import t94_trainer as T

    torch.set_num_threads(1)
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "ema" and int(o["every"]) == 1
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["last_copy"] == 0 and o["scale"] == "each"
    assert int(o["rounds"]) == 2

    R = len(seeds)
    assert len(clip_r) == R and all(float(c) > 0.0 for c in clip_r)
    clip_list = [float(c) for c in clip_r]
    decay_val = float(decay)
    assert 0.0 < decay_val < 1.0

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
        assert alpha.shape == (R,)
        lo = torch.tensor([1.0 - c for c in clip_list], dtype=real).view(R, 1)
        hi = torch.tensor([1.0 + c for c in clip_list], dtype=real).view(R, 1)
        clip_vec = torch.tensor(clip_list, dtype=real)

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

        averaged = [p.detach().clone() for p in everything]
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
        moved20 = torch.zeros(R)
        moved_clip = torch.zeros(R)
        active_clip_sum = torch.zeros(R, dtype=torch.float64)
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
                    loss, active_clip = loss_of_t44(game, both, old, toward, spread, alpha, lo, hi, *minibatch)
                    active_clip_sum += active_clip.double()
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
            max_rel = ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values
            moved20 += max_rel > 0.2
            moved_clip += max_rel > clip_vec

            with torch.no_grad():
                for a, p in zip(averaged, everything):
                    for r in range(R):
                        a[r].mul_(decay_val).add_(p[r], alpha=1.0 - decay_val)

            if avg_val and t >= max(1, af):
                with torch.no_grad():
                    if beside is None:
                        beside = [p.detach().clone() for p in everything]
                    else:
                        for a, p in zip(beside, everything):
                            a.mul_(avg_val).add_(p, alpha=1 - avg_val)

            reference = policy_with(averaged)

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
                            (moved20[r] / t).item(),
                            (moved_clip[r] / t).item(),
                            (active_clip_sum[r] / steps).item(),
                            spread[r].item(),
                            lr_t,
                        )
                    )

        return rows, policies, (policy_with(beside).double().exp() if beside is not None else None)
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width


def run_native_every100(
    json_path: str | Path,
    seeds: list[int],
    passes: int,
    share: float,
    avg: float = LOCKED_AVG,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] = (),
    games: int = GAMES_PER_PASS,
    end: float = LOCKED_END,
):
    """Run every100_c20 directly through unmodified native t94_trainer.learn with L.LAMBDA/CLIP/WIDTH restored."""
    import t29_learn as L
    import t94_trainer as T

    af = (passes // 3) if avg_from is None else int(avg_from)
    o = make_arm_options(NATIVE_ARM, share=share, games=games, avg=avg, avg_from=af, end=end)
    game = L.Game(str(json_path))
    exact_pols, mixed = make_dummy_exact_policies(game, passes)
    keep_nat = {}
    kavg_nat = {}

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
            keep=keep_nat,
            kept_avg=kavg_nat,
            keep_at=tuple(keep_at),
        )
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width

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
                float(row[8]),  # moved_clip == moved20 since clip == 0.20
                None,           # active_clip not exposed by unmodified native t94_trainer.learn
                float(row[9]),
                lr_t,
            )
        )
    return norm_rows, keep_nat, kavg_nat


def window_geomean(rows, t_lo_excl: float, t_hi_incl: float, seeds: list[int], col_idx: int = 3):
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[col_idx] for r in rows if r[1] == s and r[2] % 7 == 0 and t_lo_excl < r[2] <= t_hi_incl]
        counts.add(len(vals))
        per_seed[s] = sum(math.log(max(v, FLOOR)) for v in vals) / len(vals)
    assert len(counts) == 1, f"Inconsistent checkpoint counts across seeds: {counts}"
    gm = math.exp(sum(per_seed.values()) / len(per_seed))
    return per_seed, gm, next(iter(counts))


def run_one_game(domain: str, meta: dict, out_dir: str | Path, passes: int, seeds: list[int], force: bool = False) -> float:
    import torch
    import t29_learn as L

    assert domain in ("a", "b")
    torch.set_num_threads(1)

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

    # 1. Batched R=6 runner for [ema99_c10, ema99_c20, ema99_c30]
    o_bat = make_arm_options(EMA_ARMS[1], share=share, games=GAMES_PER_PASS, avg=LOCKED_AVG, avg_from=avg_from, end=LOCKED_END)
    seeds_flat = []
    clip_r = []
    run_meta = []
    for arm in EMA_ARMS:
        for idx_s, s in enumerate(seeds):
            seeds_flat.append(int(s))
            clip_r.append(float(arm["clip"]))
            run_meta.append((arm, idx_s, int(s)))

    keep_bat = {}
    kavg_bat = {}
    t0 = time.process_time()
    rows_bat, _pb, _eb = learn_t44_ema_batched(
        L.Game(json_path),
        seeds_flat,
        passes,
        o_bat,
        clip_r=clip_r,
        decay=LOCKED_EMA_DECAY,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        keep_at=save_ckpts,
        keep=keep_bat,
        kept_avg=kavg_bat,
    )
    cpu_s_batch = time.process_time() - t0

    # 2. Native unmodified t94_trainer.learn (R=2) for every100_c20
    t0 = time.process_time()
    rows_nat, keep_nat, kavg_nat = run_native_every100(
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
    cpu_s_native = time.process_time() - t0
    cpu_s_game = time.process_time() - t_start

    n_seeds = len(seeds)
    rows_by_arm = {arm["name"]: [] for arm in ARMS}
    for row in rows_bat:
        arm = run_meta[row[0]][0]
        rows_by_arm[arm["name"]].append(row)
    rows_by_arm["every100_c20"] = rows_nat

    def _get_ckpt(arm_name: str, ck: int, idx_s: int, is_ema: bool):
        if arm_name == "every100_c20":
            src = kavg_nat if is_ema else keep_nat
            return src[ck][idx_s].detach().cpu().double()
        arm_idx = next(i for i, a in enumerate(EMA_ARMS) if a["name"] == arm_name)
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
            cpu_s_native=round(cpu_s_native, 4),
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
                ref=arm["ref"], every=arm["every"], decay=arm["decay"], alpha=arm["alpha"], clip=arm["clip"], seeds=arm_entry,
            )
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds, col_idx=3)
            _, gm_1200, n_1200 = window_geomean(arm_rows, 960, 1200, seeds, col_idx=3)
            _, ema_gm_1200, _ = window_geomean(arm_rows, 960, 1200, seeds, col_idx=4)
            end_rows = [r for r in arm_rows if r[2] == passes]
            ac_str = "n/a" if end_rows[0][8] is None else f"{sum(r[8] for r in end_rows) / len(end_rows):.4f}"
            print(
                f"  [A] {name} | {arm_name:12s} | w600({n_600})={gm_600:.4e} | "
                f"w1200({n_1200})={gm_1200:.4e} (ema={ema_gm_1200:.4e}) | active_clip={ac_str}",
                flush=True,
            )
            for row in arm_rows:
                all_csv_rows.append(
                    dict(
                        game=name, stages=stages, actions=actions, game_seed=game_seed,
                        arm=arm_name, ref=arm["ref"], every=arm["every"],
                        decay="" if arm["decay"] is None else arm["decay"],
                        alpha=arm["alpha"], clip=arm["clip"], lam=LOCKED_LAMBDA, share=share, passes=passes,
                        avg=LOCKED_AVG, avg_from=avg_from, games_per_pass=GAMES_PER_PASS,
                        train_seed=row[1], t=row[2], lr=f"{row[10]:.8g}",
                        level=f"{row[3]:.10e}",
                        ema_level="" if row[4] is None else f"{row[4]:.10e}",
                        spread=f"{row[9]:.6g}", norm_bites=f"{row[5]:.6g}",
                        moved20=f"{row[6]:.6g}", moved_clip=f"{row[7]:.6g}",
                        active_clip="" if row[8] is None else f"{row[8]:.6g}",
                        cpu_s_batch=f"{cpu_s_batch:.3f}", cpu_s_native=f"{cpu_s_native:.3f}", cpu_s_game=f"{cpu_s_game:.3f}",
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
            cpu_s_batch=round(cpu_s_batch, 4),
            cpu_s_native=round(cpu_s_native, 4),
            cpu_s_game=round(cpu_s_game, 4),
            arms={},
        )
        for arm in ARMS:
            arm_name = arm["name"]
            arm_rows = rows_by_arm[arm_name]
            arm_entry = {}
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

                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol, ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc, t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                ref=arm["ref"], every=arm["every"], decay=arm["decay"], alpha=arm["alpha"], clip=arm["clip"], seeds=arm_entry,
            )
            _, gm_300, n_300 = window_geomean(arm_rows, 240, 300, seeds, col_idx=3)
            _, gm_600, n_600 = window_geomean(arm_rows, 480, 600, seeds, col_idx=3)
            _, ema_gm_600, _ = window_geomean(arm_rows, 480, 600, seeds, col_idx=4)
            end_rows = [r for r in arm_rows if r[2] == passes]
            ac_str = "n/a" if end_rows[0][8] is None else f"{sum(r[8] for r in end_rows) / len(end_rows):.4f}"
            print(
                f"  [B] {name} | {arm_name:12s} | w300({n_300})={gm_300:.4e} | "
                f"w600({n_600})={gm_600:.4e} (ema={ema_gm_600:.4e}) | active_clip={ac_str}",
                flush=True,
            )
            for row in arm_rows:
                all_csv_rows.append(
                    dict(
                        game=name, stages=stages, game_seed=game_seed,
                        arm=arm_name, ref=arm["ref"], every=arm["every"],
                        decay="" if arm["decay"] is None else arm["decay"],
                        alpha=arm["alpha"], clip=arm["clip"], lam=LOCKED_LAMBDA, share=share, passes=passes,
                        avg=LOCKED_AVG, avg_from=avg_from, games_per_pass=GAMES_PER_PASS,
                        train_seed=row[1], t=row[2], lr=f"{row[10]:.8g}",
                        level=f"{row[3]:.10e}",
                        ema_level="" if row[4] is None else f"{row[4]:.10e}",
                        spread=f"{row[9]:.6g}", norm_bites=f"{row[5]:.6g}",
                        moved20=f"{row[6]:.6g}", moved_clip=f"{row[7]:.6g}",
                        active_clip="" if row[8] is None else f"{row[8]:.6g}",
                        cpu_s_batch=f"{cpu_s_batch:.3f}", cpu_s_native=f"{cpu_s_native:.3f}", cpu_s_game=f"{cpu_s_game:.3f}",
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
        f"[DONE] [{domain.upper()}] {name}: batch={cpu_s_batch:.2f}s + native={cpu_s_native:.2f}s, "
        f"total_cpu={total_cpu:.2f}s -> {out_csv} + {out_pol.name}",
        flush=True,
    )
    return total_cpu


def _worker_run_one_game(args_tuple):
    domain, meta, out_dir_str, passes, seeds, force = args_tuple
    return run_one_game(domain, meta, out_dir_str, passes=passes, seeds=seeds, force=force)


def cmd_train(args):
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
    workers = max(1, int(args.workers))

    print(
        f"th44_run train [domain={args.domain.upper()}]: {len(games)} games, workers={workers}, "
        f"passes={passes}, alpha={LOCKED_ALPHA}, lam={LOCKED_LAMBDA}, decay={LOCKED_EMA_DECAY}, "
        f"avg={LOCKED_AVG}, avg_from={passes // 3}, games_per_pass={GAMES_PER_PASS}, "
        f"seeds={seeds}, arms={list(ARM_NAMES)}",
        flush=True,
    )
    t_wall0 = time.perf_counter()
    if workers > 1 and len(games) > 1:
        tasks = [(args.domain, meta, str(out_dir), passes, seeds, args.force) for meta in games]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            cpu_list = list(ex.map(_worker_run_one_game, tasks))
        total_cpu = sum(cpu_list)
    else:
        total_cpu = 0.0
        for meta in games:
            total_cpu += run_one_game(args.domain, meta, out_dir, passes=passes, seeds=seeds, force=args.force)
    wall_s = time.perf_counter() - t_wall0
    print(
        f"[ALL DONE] domain={args.domain} n={len(games)} workers={workers} "
        f"sum_core_s={total_cpu:.2f}s wall_s={wall_s:.2f}s",
        flush=True,
    )


# ==============================================================================
# PART 4: Statistical reader & exporter (cfr-lab venv)
# ==============================================================================

def paired_log_ratio_ci(log_num, log_den) -> dict:
    import numpy as np
    from scipy import stats

    d = np.asarray(log_num, dtype=float) - np.asarray(log_den, dtype=float)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    lo = math.exp(mean_d - t_crit * se_d)
    hi = math.exp(mean_d + t_crit * se_d)
    if se_d > 0.0:
        t_stat = mean_d / se_d
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    else:
        t_stat = math.copysign(math.inf, mean_d) if mean_d != 0.0 else 0.0
        p_val = 0.0 if mean_d != 0.0 else 1.0
    return dict(
        n=n, df=df, t_crit=t_crit, t_stat=t_stat,
        log_mean=mean_d, log_sd=sd_d, log_se=se_d,
        ratio=math.exp(mean_d), ci_lo=lo, ci_hi=hi,
        wins=int(np.sum(d < 0.0)), p_two_sided=p_val,
    )


def paired_arith_diff_ci(num_vals, den_vals) -> dict:
    import numpy as np
    from scipy import stats

    a = np.asarray(num_vals, dtype=float)
    b = np.asarray(den_vals, dtype=float)
    d = a - b
    n = len(d)
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    if se_d > 0.0:
        t_stat = mean_d / se_d
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    else:
        t_stat = math.copysign(math.inf, mean_d) if mean_d != 0.0 else 0.0
        p_val = 0.0 if mean_d != 0.0 else 1.0
    return dict(
        n=n, df=df, mean_num=mean_a, mean_den=mean_b,
        ratio_of_means=float(mean_a / max(mean_b, FLOOR)),
        mean_diff=mean_d, diff_ci_lo=mean_d - t_crit * se_d, diff_ci_hi=mean_d + t_crit * se_d,
        t_stat=t_stat, p_two_sided=p_val, wins=int(np.sum(d < 0.0)),
    )


def _aggregate_window(raw, group_cols, t_set, col_prefix, val_col="log_level"):
    sub = raw[raw["t"].isin(t_set)]
    per_seed = sub.groupby(group_cols, as_index=False).agg(**{col_prefix: (val_col, "mean"), f"n_{col_prefix}": ("t", "count")})
    assert (per_seed[f"n_{col_prefix}"] == len(t_set)).all()
    return per_seed.drop(columns=[f"n_{col_prefix}"])


def read_domain_a(manifest_path: Path, runs_dir: Path):
    import numpy as np
    import pandas as pd
    import th_games as G
    import th24_games as G24

    manifest = pd.read_csv(manifest_path)
    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [1200]
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    raw["log_level_s12"] = np.log(np.maximum(raw["level"].astype(float), FLOOR_SENS))
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_ema_level"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_level_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))
    raw["spread_num"] = pd.to_numeric(raw["spread"], errors="coerce")
    raw["active_clip_num"] = pd.to_numeric(raw["active_clip"], errors="coerce")

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600", "log_level")
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_w1200 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_w1200", "log_level")
    ps_w1200_s12 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_w1200_s12", "log_level_s12")
    ps_ema_w1200 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200", "log_ema_level")
    ps_ema_w1200_s12 = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200_s12", "log_ema_level_s12")
    ps_arith = raw[raw["t"].isin(set(W1200_CKPTS))].groupby(keys, as_index=False).agg(
        arith_w1200=("level", "mean"), arith_ema_w1200=("ema_num", "mean"),
    )
    ps_end = raw[raw["t"] == 1200].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"), moved_clip=("moved_clip", "first"),
        active_clip=("active_clip_num", "first"),
        norm_bites=("norm_bites", "first"), spread_t1200=("spread_num", "first"),
        cpu_s_batch=("cpu_s_batch", "first"), cpu_s_native=("cpu_s_native", "first"), cpu_s_game=("cpu_s_game", "first"),
    )

    csv_lookup = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): (float(r.level), float(r.ema_level))
        for r in raw.itertuples() if int(r.t) in PART_A_SAVE_CKPTS
    }
    pol_rows = []
    max_t29_err = max_ema_t29_err = max_mix_err = max_ema_mix_err = max_csv_err = 0.0
    for mr in manifest.itertuples():
        g_name, g_seed = str(mr.game), int(mr.seed)
        g_th = G24.build_th_game(g_seed)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12
        rng = float(g_th.range)
        assert abs(rng - 2.0) <= 1e-12
        payload = json.loads((runs_dir / f"{g_name}_policies.json").read_text(encoding="utf-8"))
        for arm in ARM_NAMES:
            for s_str, entry in payload["arms"][arm]["seeds"].items():
                t_seed = int(s_str)
                ck_sig, eck_sig, ck_nc, eck_nc, ck_d1e3, eck_d1e3 = {}, {}, {}, {}, {}, {}
                for ck in PART_A_SAVE_CKPTS:
                    sig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ckpts"][str(ck)], dtype=np.float64))
                    esig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][str(ck)], dtype=np.float64))
                    nc = float(g_th.nash_conv(g_th.plans(sig)) / rng)
                    enc = float(g_th.nash_conv(g_th.plans(esig)) / rng)
                    e1 = abs(nc - float(entry["t29_ckpt_nc"][str(ck)]))
                    e2 = abs(enc - float(entry["t29_ema_ckpt_nc"][str(ck)]))
                    max_t29_err, max_ema_t29_err = max(max_t29_err, e1), max(max_ema_t29_err, e2)
                    assert e1 <= 1e-12 and e2 <= 1e-12
                    cl, ecl = csv_lookup[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(nc - cl), abs(enc - ecl))
                    assert abs(nc - cl) <= 1e-6 and abs(enc - ecl) <= 1e-6
                    ck_sig[ck], eck_sig[ck], ck_nc[ck], eck_nc[ck] = sig, esig, nc, enc
                    ck_d1e3[ck] = G24.dropped_metrics(g_th, sol, sig)["dropped_1e3"]
                    eck_d1e3[ck] = G24.dropped_metrics(g_th, sol, esig)["dropped_1e3"]

                xm, msig = G24.kuhn_weighted_mix_plans(g_th, [ck_sig[c] for c in PART_A_MIX_CKPTS], G24.UNIFORM_MIX_WEIGHTS)
                exm, emsig = G24.kuhn_weighted_mix_plans(g_th, [eck_sig[c] for c in PART_A_MIX_CKPTS], G24.UNIFORM_MIX_WEIGHTS)
                mnc, emnc = float(g_th.nash_conv(xm) / rng), float(g_th.nash_conv(exm) / rng)
                max_mix_err = max(max_mix_err, abs(mnc - float(entry["t29_mix_nc"])))
                max_ema_mix_err = max(max_ema_mix_err, abs(emnc - float(entry["t29_ema_mix_nc"])))
                assert max_mix_err <= 1e-12 and max_ema_mix_err <= 1e-12
                dm_m = G24.dropped_metrics(g_th, sol, msig)
                pol_rows.append(dict(
                    game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                    log_t600=math.log(max(ck_nc[600], FLOOR)),
                    log_t1200=math.log(max(ck_nc[1200], FLOOR)),
                    log_ema_t1200=math.log(max(eck_nc[1200], FLOOR)),
                    log_mix=math.log(max(mnc, FLOOR)),
                    log_ema_mix=math.log(max(emnc, FLOOR)),
                    dropped_1e3_t1200=ck_d1e3[1200],
                    dropped_1e3_ema_t1200=eck_d1e3[1200],
                    dropped_1e3_mix=dm_m["dropped_1e3"],
                ))
    pol_df = pd.DataFrame(pol_rows)
    per_seed = (
        ps_w600.merge(ps_ema_w600, on=keys)
        .merge(ps_w1200, on=keys).merge(ps_w1200_s12, on=keys)
        .merge(ps_ema_w1200, on=keys).merge(ps_ema_w1200_s12, on=keys)
        .merge(ps_arith, on=keys).merge(ps_end, on=keys).merge(pol_df, on=keys)
    )
    per_seed["log_w1200_over_w600"] = per_seed["log_w1200"] - per_seed["log_w600"]
    agg_cols = [
        "log_w600", "log_ema_w600", "log_w1200", "log_w1200_s12", "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix", "log_w1200_over_w600",
        "arith_w1200", "arith_ema_w1200", "moved20", "moved_clip", "active_clip", "norm_bites", "spread_t1200",
        "dropped_1e3_t1200", "dropped_1e3_ema_t1200", "dropped_1e3_mix",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_batch", "cpu_s_native", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]

    order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w600", "log_ema_w600", "log_w1200", "log_w1200_s12", "log_ema_w1200", "log_ema_w1200_s12",
        "log_t600", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix", "log_w1200_over_w600",
    )
    piv = {m: per_game.pivot(index="game", columns="arm", values=m).loc[order] for m in metrics}
    piv_ar = per_game.pivot(index="game", columns="arm", values="arith_w1200").loc[order]
    piv_ar_ema = per_game.pivot(index="game", columns="arm", values="arith_ema_w1200").loc[order]

    contrasts, c_rows = {}, []
    def add_c(key, kind, metric, na, da, ln, ld):
        res = paired_log_ratio_ci(ln, ld)
        contrasts[key] = res
        c_rows.append(dict(key=key, kind=kind, metric=metric, num=na, den=da, **res))
        return res

    # Primary hypotheses on PASSIVE EMA weights
    pp1 = add_c("PP1_ema99_c10_over_ema99_c20_ema_w1200", "primary", "ema_w1200", "ema99_c10", "ema99_c20", piv["log_ema_w1200"]["ema99_c10"].values, piv["log_ema_w1200"]["ema99_c20"].values)
    pp3 = add_c("PP3_ema99_c30_over_ema99_c20_ema_w1200", "primary", "ema_w1200", "ema99_c30", "ema99_c20", piv["log_ema_w1200"]["ema99_c30"].values, piv["log_ema_w1200"]["ema99_c20"].values)

    for m, lbl in (
        ("log_w600", "w600"), ("log_ema_w600", "ema_w600"),
        ("log_w1200", "w1200"), ("log_w1200_s12", "w1200_f12"),
        ("log_ema_w1200", "ema_w1200"), ("log_ema_w1200_s12", "ema_w1200_f12"),
        ("log_t600", "t600"), ("log_t1200", "t1200"), ("log_ema_t1200", "ema_t1200"),
        ("log_mix", "mix"), ("log_ema_mix", "ema_mix"), ("log_w1200_over_w600", "w1200_over_w600"),
    ):
        for na, da in ALL_ARM_PAIRS:
            add_c(f"{na}_over_{da}_{lbl}", "secondary", lbl, na, da, piv[m][na].values, piv[m][da].values)
    for arm in ARM_NAMES:
        add_c(f"{arm}_ema_over_raw_w600", "ema_vs_raw", "w600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w600"][arm].values, piv["log_w600"][arm].values)
        add_c(f"{arm}_ema_over_raw_w1200", "ema_vs_raw", "w1200", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w1200"][arm].values, piv["log_w1200"][arm].values)
        add_c(f"{arm}_ema_over_raw_t1200", "ema_vs_raw", "t1200", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t1200"][arm].values, piv["log_t1200"][arm].values)
        add_c(f"{arm}_ema_over_raw_mix", "ema_vs_raw", "mix", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_mix"][arm].values, piv["log_mix"][arm].values)

    arm_levels = {
        m.replace("log_", ""): {a: float(math.exp(piv[m][a].mean())) for a in ARM_NAMES}
        for m in ("log_w600", "log_ema_w600", "log_w1200", "log_ema_w1200", "log_t600", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix", "log_w1200_over_w600")
    }

    diag = {}
    for a in ARM_NAMES:
        sub_a = per_game[per_game["arm"] == a]
        ac_vals = sub_a["active_clip"].dropna()
        diag[a] = dict(
            clip=float(ARM_BY_NAME[a]["clip"]),
            dropped_1e3_t1200_mean=float(sub_a["dropped_1e3_t1200"].mean()),
            dropped_1e3_ema_t1200_mean=float(sub_a["dropped_1e3_ema_t1200"].mean()),
            dropped_1e3_mix_mean=float(sub_a["dropped_1e3_mix"].mean()),
            moved20_mean=float(sub_a["moved20"].mean()),
            moved_clip_mean=float(sub_a["moved_clip"].mean()),
            active_clip_mean=None if ac_vals.empty else float(ac_vals.mean()),
            norm_bites_mean=float(sub_a["norm_bites"].mean()),
            spread_t1200_mean=float(sub_a["spread_t1200"].mean()),
        )

    ratios_df = pd.DataFrame([
        dict(
            game=g,
            **{f"{na}_over_{da}_ema_w1200": float(math.exp(piv["log_ema_w1200"].loc[g, na] - piv["log_ema_w1200"].loc[g, da])) for na, da in ALL_ARM_PAIRS},
            **{f"{na}_over_{da}_w1200": float(math.exp(piv["log_w1200"].loc[g, na] - piv["log_w1200"].loc[g, da])) for na, da in ALL_ARM_PAIRS},
        )
        for g in order
    ])
    summary = dict(
        domain="a", n_games=len(manifest), passes=1200, share=0.05, avg=0.99, avg_from=400,
        cpu_s_batch=float(per_game.groupby("game")["cpu_s_batch"].first().sum()),
        cpu_s_native=float(per_game.groupby("game")["cpu_s_native"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_mix_err=max_mix_err, max_ema_mix_err=max_ema_mix_err, max_csv_err=max_csv_err),
        arm_levels=arm_levels, contrasts=contrasts,
        arith_sensitivity={f"{na}_over_{da}_w1200": paired_arith_diff_ci(piv_ar[na].values, piv_ar[da].values) for na, da in ALL_ARM_PAIRS},
        arith_ema_sensitivity={f"{na}_over_{da}_ema_w1200": paired_arith_diff_ci(piv_ar_ema[na].values, piv_ar_ema[da].values) for na, da in ALL_ARM_PAIRS},
        diagnostics=diag,
    )
    return manifest, per_game, pd.DataFrame(c_rows), ratios_df, summary, pp1, pp3


def read_domain_b(manifest_path: Path, runs_dir: Path):
    import numpy as np
    import pandas as pd
    import th_games as G
    import th31_games as G31

    manifest = pd.read_csv(manifest_path)
    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [600]
    raw["log_level"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    raw["log_level_s12"] = np.log(np.maximum(raw["level"].astype(float), FLOOR_SENS))
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_ema_level"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_level_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))
    raw["spread_num"] = pd.to_numeric(raw["spread"], errors="coerce")
    raw["active_clip_num"] = pd.to_numeric(raw["active_clip"], errors="coerce")

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps_w300 = _aggregate_window(raw, keys, set(W300_CKPTS), "log_w300", "log_level")
    ps_ema_w300 = _aggregate_window(raw, keys, set(W300_CKPTS), "log_ema_w300", "log_ema_level")
    ps_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600", "log_level")
    ps_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_w600_s12", "log_level_s12")
    ps_ema_w600 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema_level")
    ps_ema_w600_s12 = _aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600_s12", "log_ema_level_s12")
    ps_arith = raw[raw["t"].isin(set(W600_CKPTS))].groupby(keys, as_index=False).agg(
        arith_w600=("level", "mean"), arith_ema_w600=("ema_num", "mean"),
    )
    ps_end = raw[raw["t"] == 600].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"), moved_clip=("moved_clip", "first"),
        active_clip=("active_clip_num", "first"),
        norm_bites=("norm_bites", "first"), spread_t600=("spread_num", "first"),
        cpu_s_batch=("cpu_s_batch", "first"), cpu_s_native=("cpu_s_native", "first"), cpu_s_game=("cpu_s_game", "first"),
    )

    csv_lookup = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): (float(r.level), float(r.ema_level))
        for r in raw.itertuples() if int(r.t) in PART_B_SAVE_CKPTS
    }
    pol_rows = []
    max_t29_err = max_ema_t29_err = max_decomp_err = max_csv_err = 0.0
    for mr in manifest.itertuples():
        g_name, g_seed = str(mr.game), int(mr.seed)
        g_th = G31.build_th_game(B_STAGES, g_seed, p_type=B_P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12
        payload = json.loads((runs_dir / f"{g_name}_policies.json").read_text(encoding="utf-8"))
        for arm in ARM_NAMES:
            for s_str, entry in payload["arms"][arm]["seeds"].items():
                t_seed = int(s_str)
                ce_by_ck, ece_by_ck = {}, {}
                for ck in PART_B_SAVE_CKPTS:
                    sig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ckpts"][str(ck)], dtype=np.float64))
                    esig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][str(ck)], dtype=np.float64))
                    ce = G31.cond_expl_by_type(g_th, sig, p_type=B_P_TYPE)
                    ece = G31.cond_expl_by_type(g_th, esig, p_type=B_P_TYPE)
                    max_decomp_err = max(max_decomp_err, ce["decomp_err"], ece["decomp_err"])
                    assert ce["decomp_err"] <= 1e-12 and ece["decomp_err"] <= 1e-12
                    e1 = abs(ce["nash_conv"] - float(entry["t29_ckpt_nc"][str(ck)]))
                    e2 = abs(ece["nash_conv"] - float(entry["t29_ema_ckpt_nc"][str(ck)]))
                    max_t29_err, max_ema_t29_err = max(max_t29_err, e1), max(max_ema_t29_err, e2)
                    assert e1 <= 1e-12 and e2 <= 1e-12
                    cl, ecl = csv_lookup[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(ce["nash_conv"] - cl), abs(ece["nash_conv"] - ecl))
                    assert abs(ce["nash_conv"] - cl) <= 1e-6 and abs(ece["nash_conv"] - ecl) <= 1e-6
                    ce_by_ck[ck], ece_by_ck[ck] = ce, ece

                ce3, ece3, ce6, ece6 = ce_by_ck[300], ece_by_ck[300], ce_by_ck[600], ece_by_ck[600]
                c01_3 = (0.55 * ce3["cond_expl"][0] + 0.25 * ce3["cond_expl"][1]) / 0.80
                ec01_3 = (0.55 * ece3["cond_expl"][0] + 0.25 * ece3["cond_expl"][1]) / 0.80
                c01_6 = (0.55 * ce6["cond_expl"][0] + 0.25 * ce6["cond_expl"][1]) / 0.80
                ec01_6 = (0.55 * ece6["cond_expl"][0] + 0.25 * ece6["cond_expl"][1]) / 0.80
                pol_rows.append(dict(
                    game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                    log_t300=math.log(max(ce3["nash_conv"], FLOOR)),
                    log_ema_t300=math.log(max(ece3["nash_conv"], FLOOR)),
                    log_t600=math.log(max(ce6["nash_conv"], FLOOR)),
                    log_ema_t600=math.log(max(ece6["nash_conv"], FLOOR)),
                    log_ce_t3_t300=math.log(max(ce3["cond_expl"][3], FLOOR)),
                    log_ece_t3_t300=math.log(max(ece3["cond_expl"][3], FLOOR)),
                    log_ce_t3_t600=math.log(max(ce6["cond_expl"][3], FLOOR)),
                    log_ece_t3_t600=math.log(max(ece6["cond_expl"][3], FLOOR)),
                    log_common01_t300=math.log(max(c01_3, FLOOR)),
                    log_ecommon01_t300=math.log(max(ec01_3, FLOOR)),
                    log_common01_t600=math.log(max(c01_6, FLOOR)),
                    log_ecommon01_t600=math.log(max(ec01_6, FLOOR)),
                ))
    pol_df = pd.DataFrame(pol_rows)
    per_seed = (
        ps_w300.merge(ps_ema_w300, on=keys)
        .merge(ps_w600, on=keys).merge(ps_w600_s12, on=keys)
        .merge(ps_ema_w600, on=keys).merge(ps_ema_w600_s12, on=keys)
        .merge(ps_arith, on=keys).merge(ps_end, on=keys).merge(pol_df, on=keys)
    )
    agg_cols = [
        "log_w300", "log_ema_w300", "log_w600", "log_w600_s12", "log_ema_w600", "log_ema_w600_s12",
        "log_t300", "log_ema_t300", "log_t600", "log_ema_t600",
        "log_ce_t3_t300", "log_ece_t3_t300", "log_ce_t3_t600", "log_ece_t3_t600",
        "log_common01_t300", "log_ecommon01_t300", "log_common01_t600", "log_ecommon01_t600",
        "arith_w600", "arith_ema_w600", "moved20", "moved_clip", "active_clip", "norm_bites", "spread_t600",
    ]
    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    for c in ("cpu_s_batch", "cpu_s_native", "cpu_s_game"):
        per_game[c] = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[c].first()[c]

    order = manifest.sort_values("seed")["game"].tolist()
    metrics = (
        "log_w300", "log_ema_w300", "log_w600", "log_w600_s12", "log_ema_w600", "log_ema_w600_s12",
        "log_t300", "log_ema_t300", "log_t600", "log_ema_t600",
        "log_ce_t3_t300", "log_ece_t3_t300", "log_ce_t3_t600", "log_ece_t3_t600",
        "log_common01_t300", "log_ecommon01_t300", "log_common01_t600", "log_ecommon01_t600",
    )
    piv = {m: per_game.pivot(index="game", columns="arm", values=m).loc[order] for m in metrics}
    piv_ar = per_game.pivot(index="game", columns="arm", values="arith_w600").loc[order]
    piv_ar_ema = per_game.pivot(index="game", columns="arm", values="arith_ema_w600").loc[order]

    contrasts, c_rows = {}, []
    def add_c(key, kind, metric, na, da, ln, ld):
        res = paired_log_ratio_ci(ln, ld)
        contrasts[key] = res
        c_rows.append(dict(key=key, kind=kind, metric=metric, num=na, den=da, **res))
        return res

    # Primary hypotheses on PASSIVE EMA weights
    pp2 = add_c("PP2_ema99_c10_over_ema99_c20_ema_w600", "primary", "ema_w600", "ema99_c10", "ema99_c20", piv["log_ema_w600"]["ema99_c10"].values, piv["log_ema_w600"]["ema99_c20"].values)
    pp4 = add_c("PP4_ema99_c30_over_ema99_c20_ema_w600", "primary", "ema_w600", "ema99_c30", "ema99_c20", piv["log_ema_w600"]["ema99_c30"].values, piv["log_ema_w600"]["ema99_c20"].values)

    for m, lbl in (
        ("log_w300", "w300"), ("log_ema_w300", "ema_w300"),
        ("log_w600", "w600"), ("log_w600_s12", "w600_f12"),
        ("log_ema_w600", "ema_w600"), ("log_ema_w600_s12", "ema_w600_f12"),
        ("log_t300", "t300"), ("log_ema_t300", "ema_t300"), ("log_t600", "t600"), ("log_ema_t600", "ema_t600"),
        ("log_ce_t3_t300", "ce_t3_t300"), ("log_ece_t3_t300", "ece_t3_t300"),
        ("log_ce_t3_t600", "ce_t3_t600"), ("log_ece_t3_t600", "ece_t3_t600"),
        ("log_common01_t300", "common01_t300"), ("log_ecommon01_t300", "ecommon01_t300"),
        ("log_common01_t600", "common01_t600"), ("log_ecommon01_t600", "ecommon01_t600"),
    ):
        for na, da in ALL_ARM_PAIRS:
            add_c(f"{na}_over_{da}_{lbl}", "secondary", lbl, na, da, piv[m][na].values, piv[m][da].values)
    for arm in ARM_NAMES:
        add_c(f"{arm}_ema_over_raw_w300", "ema_vs_raw", "w300", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w300"][arm].values, piv["log_w300"][arm].values)
        add_c(f"{arm}_ema_over_raw_w600", "ema_vs_raw", "w600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_w600"][arm].values, piv["log_w600"][arm].values)
        add_c(f"{arm}_ema_over_raw_t300", "ema_vs_raw", "t300", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t300"][arm].values, piv["log_t300"][arm].values)
        add_c(f"{arm}_ema_over_raw_t600", "ema_vs_raw", "t600", f"{arm}(ema)", f"{arm}(raw)", piv["log_ema_t600"][arm].values, piv["log_t600"][arm].values)

    arm_levels = {m.replace("log_", ""): {a: float(math.exp(piv[m][a].mean())) for a in ARM_NAMES} for m in metrics}

    diag = {}
    for a in ARM_NAMES:
        sub_a = per_game[per_game["arm"] == a]
        ac_vals = sub_a["active_clip"].dropna()
        diag[a] = dict(
            clip=float(ARM_BY_NAME[a]["clip"]),
            moved20_mean=float(sub_a["moved20"].mean()),
            moved_clip_mean=float(sub_a["moved_clip"].mean()),
            active_clip_mean=None if ac_vals.empty else float(ac_vals.mean()),
            norm_bites_mean=float(sub_a["norm_bites"].mean()),
            spread_t600_mean=float(sub_a["spread_t600"].mean()),
        )

    ratios_df = pd.DataFrame([
        dict(
            game=g,
            **{f"{na}_over_{da}_ema_w600": float(math.exp(piv["log_ema_w600"].loc[g, na] - piv["log_ema_w600"].loc[g, da])) for na, da in ALL_ARM_PAIRS},
            **{f"{na}_over_{da}_w600": float(math.exp(piv["log_w600"].loc[g, na] - piv["log_w600"].loc[g, da])) for na, da in ALL_ARM_PAIRS},
        )
        for g in order
    ])
    summary = dict(
        domain="b", n_games=len(manifest), passes=600, share=0.01, avg=0.99, avg_from=200,
        cpu_s_batch=float(per_game.groupby("game")["cpu_s_batch"].first().sum()),
        cpu_s_native=float(per_game.groupby("game")["cpu_s_native"].first().sum()),
        cpu_s_total=float(per_game.groupby("game")["cpu_s_game"].first().sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_decomp_err=max_decomp_err, max_csv_err=max_csv_err),
        arm_levels=arm_levels, contrasts=contrasts,
        arith_sensitivity={f"{na}_over_{da}_w600": paired_arith_diff_ci(piv_ar[na].values, piv_ar[da].values) for na, da in ALL_ARM_PAIRS},
        arith_ema_sensitivity={f"{na}_over_{da}_ema_w600": paired_arith_diff_ci(piv_ar_ema[na].values, piv_ar_ema[da].values) for na, da in ALL_ARM_PAIRS},
        diagnostics=diag,
    )
    return manifest, per_game, pd.DataFrame(c_rows), ratios_df, summary, pp2, pp4


def cmd_read(args):
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ma, pga, ca, ra, sa, pp1_res, pp3_res = read_domain_a(Path(args.a_manifest), Path(args.a_dir))
    mb, pgb, cb, rb, sb, pp2_res, pp4_res = read_domain_b(Path(args.b_manifest), Path(args.b_dir))

    v1, v2, v3, v4 = verdict_pp1(pp1_res), verdict_pp2(pp2_res), verdict_pp3(pp3_res), verdict_pp4(pp4_res)
    outcome = map_combined_outcome(v1, v2, v3, v4)

    # Secondary verdicts on raw weights
    r1_res = sa["contrasts"]["ema99_c10_over_ema99_c20_w1200"]
    r2_res = sb["contrasts"]["ema99_c10_over_ema99_c20_w600"]
    r3_res = sa["contrasts"]["ema99_c30_over_ema99_c20_w1200"]
    r4_res = sb["contrasts"]["ema99_c30_over_ema99_c20_w600"]
    rv1, rv2, rv3, rv4 = verdict_pp1(r1_res), verdict_pp2(r2_res), verdict_pp3(r3_res), verdict_pp4(r4_res)
    raw_outcome = map_combined_outcome(rv1, rv2, rv3, rv4)

    ma.to_csv(f"{out_prefix}-a-games.csv", index=False)
    pga.to_csv(f"{out_prefix}-a-per-game.csv", index=False)
    ca.to_csv(f"{out_prefix}-a-contrasts.csv", index=False)
    ra.to_csv(f"{out_prefix}-a-ratios.csv", index=False)
    mb.to_csv(f"{out_prefix}-b-games.csv", index=False)
    pgb.to_csv(f"{out_prefix}-b-per-game.csv", index=False)
    cb.to_csv(f"{out_prefix}-b-contrasts.csv", index=False)
    rb.to_csv(f"{out_prefix}-b-ratios.csv", index=False)

    full = dict(
        topic="T44",
        verdicts=dict(PP1=v1, PP2=v2, PP3=v3, PP4=v4),
        outcome=outcome,
        raw_secondary_verdicts=dict(PP1=rv1, PP2=rv2, PP3=rv3, PP4=rv4),
        raw_secondary_outcome=raw_outcome,
        cpu_s_total=sa["cpu_s_total"] + sb["cpu_s_total"],
        domain_a=sa,
        domain_b=sb,
    )
    atomic_write_text(Path(f"{out_prefix}-summary.json"), json.dumps(full, indent=2))
    print(f"[T44 PRIMARY (EMA) VERDICTS] PP1={v1} | PP2={v2} | PP3={v3} | PP4={v4}", flush=True)
    print(f"[T44 PRIMARY (EMA) OUTCOME]  {outcome['summary']}", flush=True)
    print(
        f"  PP1 (A ema99_c10/ema99_c20 ema_w1200): {pp1_res['ratio']:.4f} [{pp1_res['ci_lo']:.4f}, {pp1_res['ci_hi']:.4f}] wins={pp1_res['wins']}/8 p={pp1_res['p_two_sided']:.4g}\n"
        f"  PP2 (B ema99_c10/ema99_c20 ema_w600):  {pp2_res['ratio']:.4f} [{pp2_res['ci_lo']:.4f}, {pp2_res['ci_hi']:.4f}] wins={pp2_res['wins']}/8 p={pp2_res['p_two_sided']:.4g}\n"
        f"  PP3 (A ema99_c30/ema99_c20 ema_w1200): {pp3_res['ratio']:.4f} [{pp3_res['ci_lo']:.4f}, {pp3_res['ci_hi']:.4f}] wins={pp3_res['wins']}/8 p={pp3_res['p_two_sided']:.4g}\n"
        f"  PP4 (B ema99_c30/ema99_c20 ema_w600):  {pp4_res['ratio']:.4f} [{pp4_res['ci_lo']:.4f}, {pp4_res['ci_hi']:.4f}] wins={pp4_res['wins']}/8 p={pp4_res['p_two_sided']:.4g}",
        flush=True,
    )
    print(f"[T44 SECONDARY (RAW) OUTCOME] {raw_outcome['row']} (PP1={rv1}, PP2={rv2}, PP3={rv3}, PP4={rv4})", flush=True)
    for label, d, key in (
        ("A ema99_c10/ema99_c20 w1200 raw", sa, "ema99_c10_over_ema99_c20_w1200"),
        ("B ema99_c10/ema99_c20 w600  raw", sb, "ema99_c10_over_ema99_c20_w600"),
        ("A ema99_c30/ema99_c20 w1200 raw", sa, "ema99_c30_over_ema99_c20_w1200"),
        ("B ema99_c30/ema99_c20 w600  raw", sb, "ema99_c30_over_ema99_c20_w600"),
        ("A ema99_c30/ema99_c10 w1200 ema", sa, "ema99_c30_over_ema99_c10_ema_w1200"),
        ("B ema99_c30/ema99_c10 w600  ema", sb, "ema99_c30_over_ema99_c10_ema_w600"),
        ("A ema99_c20/every100  w1200 ema", sa, "ema99_c20_over_every100_c20_ema_w1200"),
        ("B ema99_c20/every100  w600  ema", sb, "ema99_c20_over_every100_c20_ema_w600"),
        ("A ema99_c20/every100  w1200 raw", sa, "ema99_c20_over_every100_c20_w1200"),
        ("B ema99_c20/every100  w600  raw", sb, "ema99_c20_over_every100_c20_w600"),
    ):
        r = d["contrasts"][key]
        print(f"  {label}: {r['ratio']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] wins={r['wins']}/8 p={r['p_two_sided']:.4g}", flush=True)
    print("[T44 ACTIVE PPO CLIP FRACTION, moved_clip & moved20]", flush=True)
    for a in ARM_NAMES:
        da = sa["diagnostics"][a]
        db = sb["diagnostics"][a]
        aca = "n/a" if da["active_clip_mean"] is None else f"{da['active_clip_mean']:.4f}"
        acb = "n/a" if db["active_clip_mean"] is None else f"{db['active_clip_mean']:.4f}"
        print(
            f"  {a:12s} | A active={aca} moved_c={da['moved_clip_mean']:.4f} moved20={da['moved20_mean']:.4f} | "
            f"B active={acb} moved_c={db['moved_clip_mean']:.4f} moved20={db['moved20_mean']:.4f}",
            flush=True,
        )
    print(f"[T44 CPU] domain_a={sa['cpu_s_total']:.2f}s domain_b={sb['cpu_s_total']:.2f}s total={full['cpu_s_total']:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select")
    p_sel.add_argument("--mode", required=True, choices=("trial_a", "main_a", "trial_b", "main_b"))
    p_sel.add_argument("--out", default=None)
    p_sel.add_argument("--manifest-json", default=None)
    p_sel.add_argument("--trial-a-manifest", default=str(DEFAULT_TRIAL_A_MANIFEST))
    p_sel.add_argument("--trial-b-manifest", default=str(DEFAULT_TRIAL_B_MANIFEST))

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--domain", required=True, choices=("a", "b"))
    p_tr.add_argument("--manifest", required=True)
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--passes", type=int, default=None)
    p_tr.add_argument("--seeds", default=None)
    p_tr.add_argument("--workers", type=int, default=1)
    p_tr.add_argument("--force", action="store_true")

    p_rd = sub.add_parser("read")
    p_rd.add_argument("--a-dir", required=True)
    p_rd.add_argument("--b-dir", required=True)
    p_rd.add_argument("--a-manifest", required=True)
    p_rd.add_argument("--b-manifest", required=True)
    p_rd.add_argument("--out-prefix", default=str(RESULTS_DIR / "th44"))

    args = ap.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
