"""Topic T48: Passive Weight-Averaging Schedule (--ema in {0.95, 0.99, 0.997} & Late
--ema-from = 2T/3 vs Raw Weights) Under Continuous EMA Magnet (ref_ema99) Across Cyclic
A = 5 and Skewed stages = 8.

Zero edits to shared trainers (t29_learn.py, t94_trainer.py) or prior experiment files.
Contains all three subcommands cleanly in one file:
  - select: game selection & strict dedup (152 -> 153) using cfr-lab venv (numpy/th_games).
  - train:  ONE R=2 ref_ema99 trajectory tracking 5 evaluation checkpoints simultaneously
            (raw, ema_95, ema_99, ema_997, ema_99_late) + native every100_ema99 (R=2 via
            unmodified t94_trainer.learn, 10th ref_ema99 replication!) using t29-torch venv.
            Matches t94_trainer.py:222, 314-318 passive EMA init & update bit-for-bit.
            Supports --workers 4 via ProcessPoolExecutor for 4-core mode (self-contained per game).
  - read:   exact float64 parity guards, df=7 paired 95% t-CIs, pre-registered (EE1..EE4)
            verdicts with +/-10% PRIMARY bands (< 0.90 / > 1.10) AND +/-15% sensitivity,
            R1-R6 outcome row, structured secondaries (ema_99_late/ema_99, all 4 EMA vs raw,
            ema_997/ema_95, ref_ema99/every100 raw & ema_99, Domain B ce_t3 & common01,
            Domain A d1e3 & mix, FLOOR=1e-12 & arithmetic sensitivity), and CSV/JSON exports.

CLI:
    python th48_run.py select --mode {trial_a,main_a,trial_b,main_b}
    python th48_run.py train  --domain {a,b} --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th48_run.py read   --a-dir DIR --b-dir DIR --a-manifest PATH --b-manifest PATH --out-prefix PATH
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
HOME = Path("F:/claude-hdd-scratch/theory/t48")

# --- Shared hyperparameters ---
LOCKED_ALPHA = 0.10
LOCKED_LAMBDA = 0.95
LOCKED_CLIP = 0.20
LOCKED_EMA_DECAY = 0.99
GAMES_PER_PASS = 128
LOCKED_LR0 = 0.001
LOCKED_END = 0.1

# --- Passive EMA trackers (exact match to t94_trainer.py:222, 314-318) ---
EMA_TRACKER_NAMES = ("ema_95", "ema_99", "ema_997", "ema_99_late")
ALL_CKPT_NAMES = ("raw", "ema_95", "ema_99", "ema_997", "ema_99_late")

# --- Domain A (Cyclic A=5) constants & pre-registered seeds (1,233,000-1,233,999) ---
PART_A_SHARE = 0.05
PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_AVG_FROM = 400
PART_A_DEFAULT_LATE_FROM = 800
PART_A_DEFAULT_SEEDS = (1233801, 1233802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_A_UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

A_TEST_SEED_START = 1233000
A_TEST_SEED_MAX = 1233399
A_TRIAL_SEED_START = 1233900
A_TRIAL_SEED_MAX = 1233949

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
    RESULTS_DIR / "th44-a-games.csv",
    RESULTS_DIR / "th45-a-games.csv",
    RESULTS_DIR / "th46-a-games.csv",
    RESULTS_DIR / "th47-a-games.csv",
)

# --- Domain B (Skewed S=8 ladders) constants & pre-registered seeds ---
PART_B_SHARE = 0.01
PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_AVG_FROM = 200
PART_B_DEFAULT_LATE_FROM = 400
PART_B_DEFAULT_SEEDS = (1233803, 1233804)
PART_B_SAVE_CKPTS = (300, 600)

B_STAGES = 8
B_P_TYPE = (0.55, 0.25, 0.14, 0.06)
B_TEST_SEED_START = 1233400
B_TEST_SEED_MAX = 1233799
B_TRIAL_SEED_START = 1233950
B_TRIAL_SEED_MAX = 1233999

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
    RESULTS_DIR / "th44-b-games.csv",
    RESULTS_DIR / "th45-b-games.csv",
    RESULTS_DIR / "th46-b-games.csv",
    RESULTS_DIR / "th47-b-games.csv",
)

# --- Arms ---
ARMS = (
    dict(name="every100_ema99", ref="own", every=100, decay=None, alpha=LOCKED_ALPHA, clip=LOCKED_CLIP),
    dict(name="ref_ema99", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=LOCKED_CLIP),
)
NATIVE_ARM = ARMS[0]
EMA_ARM = ARMS[1]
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
    "avg_from",
    "late_from",
    "games_per_pass",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_95_level",
    "ema_99_level",
    "ema_997_level",
    "ema_99_late_level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_ema",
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
    "avg_from",
    "late_from",
    "games_per_pass",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_95_level",
    "ema_99_level",
    "ema_997_level",
    "ema_99_late_level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_ema",
    "cpu_s_native",
    "cpu_s_game",
]

FLOOR = 1e-17
FLOOR_SENS = 1e-12

PRIMARY_LO = 0.90
PRIMARY_HI = 1.10
SENS_LO = 0.85
SENS_HI = 1.15

W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

EE1_VALUES = ("FAST EMA HELPS A5", "FAST EMA HURTS A5", "UNDECIDED")
EE2_VALUES = ("FAST EMA HELPS S8", "FAST EMA HURTS S8", "UNDECIDED")
EE3_VALUES = ("SLOW EMA HELPS A5", "SLOW EMA HURTS A5", "UNDECIDED")
EE4_VALUES = ("SLOW EMA HELPS S8", "SLOW EMA HURTS S8", "UNDECIDED")


def default_trackers(passes: int, avg_from: int | None = None, late_from: int | None = None) -> tuple[tuple[str, float, int], ...]:
    """Return the 4 passive EMA tracker specs: (name, decay, avg_from)."""
    af = (passes // 3) if avg_from is None else int(avg_from)
    lf = (2 * passes // 3) if late_from is None else int(late_from)
    return (
        ("ema_95", 0.95, af),
        ("ema_99", 0.99, af),
        ("ema_997", 0.997, af),
        ("ema_99_late", 0.99, lf),
    )


def require_files(paths: list[Path], label: str) -> None:
    """Unconditionally raise FileNotFoundError if any required dedup file is missing."""
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise FileNotFoundError(f"T48 {label} dedup discipline requires {pp}, not found!")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


# ==============================================================================
# PART 1: Pre-registered verdicts & R1-R6 partition (pure Python, no numpy/torch)
# ==============================================================================

def verdict_ee1(res: dict, lo: float = PRIMARY_LO, hi: float = PRIMARY_HI) -> str:
    if res["ci_hi"] < lo:
        return "FAST EMA HELPS A5"
    if res["ci_lo"] > hi:
        return "FAST EMA HURTS A5"
    return "UNDECIDED"


def verdict_ee2(res: dict, lo: float = PRIMARY_LO, hi: float = PRIMARY_HI) -> str:
    if res["ci_hi"] < lo:
        return "FAST EMA HELPS S8"
    if res["ci_lo"] > hi:
        return "FAST EMA HURTS S8"
    return "UNDECIDED"


def verdict_ee3(res: dict, lo: float = PRIMARY_LO, hi: float = PRIMARY_HI) -> str:
    if res["ci_hi"] < lo:
        return "SLOW EMA HELPS A5"
    if res["ci_lo"] > hi:
        return "SLOW EMA HURTS A5"
    return "UNDECIDED"


def verdict_ee4(res: dict, lo: float = PRIMARY_LO, hi: float = PRIMARY_HI) -> str:
    if res["ci_hi"] < lo:
        return "SLOW EMA HELPS S8"
    if res["ci_lo"] > hi:
        return "SLOW EMA HURTS S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (EE1, EE2, EE3, EE4) with exact counts (12, 12, 9, 6, 41, 1)."""
    if v1 not in EE1_VALUES:
        raise ValueError(f"Invalid EE1: {v1!r}")
    if v2 not in EE2_VALUES:
        raise ValueError(f"Invalid EE2: {v2!r}")
    if v3 not in EE3_VALUES:
        raise ValueError(f"Invalid EE3: {v3!r}")
    if v4 not in EE4_VALUES:
        raise ValueError(f"Invalid EE4: {v4!r}")

    f_help = (v1 == "FAST EMA HELPS A5") or (v2 == "FAST EMA HELPS S8")
    f_hurt = (v1 == "FAST EMA HURTS A5") or (v2 == "FAST EMA HURTS S8")
    if f_help and not f_hurt:
        f_state = "F_HELP"
    elif f_hurt and not f_help:
        f_state = "F_HURT"
    elif f_help and f_hurt:
        f_state = "F_SPLIT"
    else:
        f_state = "F_UND"

    s_help = (v3 == "SLOW EMA HELPS A5") or (v4 == "SLOW EMA HELPS S8")
    s_hurt = (v3 == "SLOW EMA HURTS A5") or (v4 == "SLOW EMA HURTS S8")
    if s_help and not s_hurt:
        s_state = "S_HELP"
    elif s_hurt and not s_help:
        s_state = "S_HURT"
    elif s_help and s_hurt:
        s_state = "S_SPLIT"
    else:
        s_state = "S_UND"

    if f_state == "F_HELP" and s_state in ("S_HURT", "S_UND"):
        row, label = (
            "R1",
            "FASTER --ema 0.95 PREFERRED: helps on at least one domain with no regression on the other "
            "(check d1e3 & ece_t3!)",
        )
    elif s_state == "S_HELP" and f_state in ("F_HURT", "F_UND"):
        row, label = (
            "R2",
            "SLOWER --ema 0.997 PREFERRED: helps on at least one domain with no regression on the other "
            "(check ece_t3 & d1e3!)",
        )
    elif f_state == "F_HURT" and s_state == "S_HURT":
        row, label = (
            "R3",
            "INTERIOR SWEET SPOT AT --ema 0.99: both 0.95 and 0.997 hurt relative to 0.99",
        )
    elif (f_state == "F_HURT" and s_state == "S_UND") or (f_state == "F_UND" and s_state == "S_HURT"):
        row, label = (
            "R4",
            "ONE-SIDED BOUNDARY (--ema 0.99 SAFE): keep standard --ema 0.99",
        )
    elif f_state == "F_UND" and s_state == "S_UND":
        row, label = (
            "R6",
            "EMA DECAY INSENSITIVE ACROSS [0.95, 0.997]: inspect ema_997 / ema_95, ema_99_late, & ece_t3",
        )
    else:
        row, label = (
            "R5",
            "DOMAIN-SPLIT EMA TRADE-OFF: inspect (EE1..EE4), ema_99_late / ema_99, ece_t3, & d1e3",
        )

    return dict(
        tuple=[v1, v2, v3, v4],
        f_state=f_state,
        s_state=s_state,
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

def make_arm_options(
    arm: dict,
    share: float,
    games: int = GAMES_PER_PASS,
    avg: float = 0.99,
    avg_from: int = 0,
    end: float = LOCKED_END,
) -> dict:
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


def learn_t48_ema_multi(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    trackers: tuple[tuple[str, float, int], ...] | None = None,
    decay: float = LOCKED_EMA_DECAY,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    kept_trackers: dict[str, dict] | None = None,
):
    """Exact-parity continuous-EMA anchor learner (ref='ema', every=1, decay=0.99) tracking
    multiple passive weight-average schedules simultaneously on the exact same trajectory.

    Matches t94_trainer.py:222, 314-318 bit-for-bit:
      - Before t == avg_from, tracker is None.
      - At t == max(1, avg_from), w_avg = [p.detach().clone() for p in everything].
      - For t > avg_from, w_avg[i].mul_(decay).add_(p.detach(), alpha=1.0 - decay) in float32.
    Wraps L.LAMBDA, L.CLIP, and L.WIDTH in try ... finally restoration.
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

    if trackers is None:
        trackers = default_trackers(passes)
    for cname, dec, af in trackers:
        assert 0.0 < float(dec) < 1.0, f"Invalid tracker decay for {cname}: {dec}"
        assert int(af) >= 0, f"Invalid tracker avg_from for {cname}: {af}"

    R = len(seeds)
    decay_val = float(decay)
    assert 0.0 < decay_val < 1.0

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

        averaged = [p.detach().clone() for p in everything]
        old, values = now()
        plans = [game.plan(x) for x in old.double().exp()]

        beside_map = {
            cname: ([p.detach().clone() for p in everything] if float(dec) and int(af) == 0 else None)
            for cname, dec, af in trackers
        }
        if kept_trackers is not None:
            for cname, _, _ in trackers:
                kept_trackers.setdefault(cname, {})

        if 0 in keep_set:
            if keep is not None:
                keep[0] = old.double().exp()
            if kept_trackers is not None:
                for cname, _, _ in trackers:
                    if beside_map[cname] is not None:
                        kept_trackers[cname][0] = policy_with(beside_map[cname]).double().exp()

        rows = []
        steps = 0
        bites = torch.zeros(R)
        moved20 = torch.zeros(R)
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
                    loss = T.loss_of(game, both, old, toward, spread, alpha, minibatch, 0.0, 0.0)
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

            with torch.no_grad():
                for a, p in zip(averaged, everything):
                    a.mul_(decay_val).add_(p, alpha=1.0 - decay_val)

            # Exact t94_trainer.py:314-318 passive EMA update for each tracker
            for cname, dec, af in trackers:
                dec_f = float(dec)
                if dec_f and t >= max(1, int(af)):
                    with torch.no_grad():
                        if beside_map[cname] is None:
                            beside_map[cname] = [p.detach().clone() for p in everything]
                        else:
                            for a, p in zip(beside_map[cname], everything):
                                a.mul_(dec_f).add_(p.detach(), alpha=1.0 - dec_f)

            reference = policy_with(averaged)

            policies = old.double().exp()
            plans = [game.plan(x) for x in policies]

            is_log = (t % 7 == 0) or (t % 100 == 0)
            is_keep = t in keep_set

            if keep is not None and is_keep:
                keep[t] = policies.clone()

            ema_pols_now = {}
            if is_log or is_keep:
                for cname, _, _ in trackers:
                    if beside_map[cname] is not None:
                        ep = policy_with(beside_map[cname]).double().exp()
                        ema_pols_now[cname] = ep
                        if kept_trackers is not None and is_keep:
                            kept_trackers[cname][t] = ep.clone()

            if is_log:
                lr_t = float(groups[0]["lr"])
                for r in range(R):
                    ema_ncs = {
                        cname: (game.nash_conv(ema_pols_now[cname][r]) if cname in ema_pols_now else None)
                        for cname, _, _ in trackers
                    }
                    rows.append(
                        (
                            r,
                            seeds[r],
                            t,
                            game.nash_conv(policies[r]),
                            ema_ncs,
                            (bites[r] / steps).item(),
                            (moved20[r] / t).item(),
                            spread[r].item(),
                            lr_t,
                        )
                    )

        final_trackers = {
            cname: (policy_with(w).double().exp() if w is not None else None)
            for cname, w in beside_map.items()
        }
        return rows, policies, final_trackers
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width


def run_native_every100(
    json_path: str | Path,
    seeds: list[int],
    passes: int,
    share: float,
    avg: float = 0.99,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] = (),
    games: int = GAMES_PER_PASS,
    end: float = LOCKED_END,
):
    """Run every100_ema99 directly through unmodified native t94_trainer.learn with L.LAMBDA/CLIP/WIDTH restored."""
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
        ema99_val = None if row[11] is None else float(row[11])
        norm_rows.append(
            (
                seed_to_r[s],
                s,
                t,
                float(row[2]),
                dict(ema_95=None, ema_99=ema99_val, ema_997=None, ema_99_late=None),
                float(row[7]),
                float(row[8]),
                float(row[9]),
                lr_t,
            )
        )
    return norm_rows, keep_nat, kavg_nat


def window_geomean_raw(rows, t_lo_excl: float, t_hi_incl: float, seeds: list[int]):
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[3] for r in rows if r[1] == s and r[2] % 7 == 0 and t_lo_excl < r[2] <= t_hi_incl]
        counts.add(len(vals))
        per_seed[s] = sum(math.log(max(v, FLOOR)) for v in vals) / len(vals)
    assert len(counts) == 1, f"Inconsistent checkpoint counts across seeds: {counts}"
    gm = math.exp(sum(per_seed.values()) / len(per_seed))
    return per_seed, gm, next(iter(counts))


def window_geomean_tracker(rows, cname: str, t_lo_excl: float, t_hi_incl: float, seeds: list[int]):
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[4][cname] for r in rows if r[1] == s and r[2] % 7 == 0 and t_lo_excl < r[2] <= t_hi_incl]
        if any(v is None for v in vals):
            return None, None, 0
        counts.add(len(vals))
        per_seed[s] = sum(math.log(max(v, FLOOR)) for v in vals) / len(vals)
    assert len(counts) == 1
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
    late_from = 2 * passes // 3
    share = PART_A_SHARE if domain == "a" else PART_B_SHARE
    save_ckpts = PART_A_SAVE_CKPTS if domain == "a" else PART_B_SAVE_CKPTS
    trackers = default_trackers(passes, avg_from=avg_from, late_from=late_from)

    game_check = L.Game(json_path)
    val_range = float((game_check.value.max() - game_check.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    # 1. Single R=2 ref_ema99 trajectory tracking all 5 checkpoints simultaneously
    o_ema = make_arm_options(EMA_ARM, share=share, games=GAMES_PER_PASS, avg=0.99, avg_from=avg_from, end=LOCKED_END)
    keep_ema = {}
    kept_trackers_ema = {}
    t0 = time.process_time()
    rows_ema, _p_fin, _tr_fin = learn_t48_ema_multi(
        L.Game(json_path),
        list(seeds),
        passes,
        o_ema,
        trackers=trackers,
        decay=LOCKED_EMA_DECAY,
        keep_at=save_ckpts,
        keep=keep_ema,
        kept_trackers=kept_trackers_ema,
    )
    cpu_s_ema = time.process_time() - t0

    # 2. Native unmodified t94_trainer.learn (R=2) for every100_ema99 (10th ref_ema99 replication)
    t0 = time.process_time()
    rows_nat, keep_nat, kavg_nat = run_native_every100(
        json_path,
        list(seeds),
        passes,
        share=share,
        avg=0.99,
        avg_from=avg_from,
        keep_at=save_ckpts,
        games=GAMES_PER_PASS,
        end=LOCKED_END,
    )
    cpu_s_native = time.process_time() - t0
    cpu_s_game = time.process_time() - t_start

    rows_by_arm = {"every100_ema99": rows_nat, "ref_ema99": rows_ema}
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
            avg_from=avg_from,
            late_from=late_from,
            games_per_pass=GAMES_PER_PASS,
            save_ckpts=list(PART_A_SAVE_CKPTS),
            mix_ckpts=list(PART_A_MIX_CKPTS),
            uniform_weights=list(PART_A_UNIFORM_WEIGHTS),
            seeds=list(seeds),
            cpu_s_ema=round(cpu_s_ema, 4),
            cpu_s_native=round(cpu_s_native, 4),
            cpu_s_game=round(cpu_s_game, 4),
            arms={},
        )
        for arm in ARMS:
            arm_name = arm["name"]
            arm_rows = rows_by_arm[arm_name]
            arm_trackers = ("ema_99",) if arm_name == "every100_ema99" else EMA_TRACKER_NAMES
            arm_entry = {}
            for idx_s, s in enumerate(seeds):
                ckpts_pol = {}
                t29_ckpt_nc = {}
                plans_for_mix = []
                for ck in PART_A_SAVE_CKPTS:
                    src = keep_nat if arm_name == "every100_ema99" else keep_ema
                    pol_raw = src[ck][idx_s].detach().cpu().double()
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))
                    if ck in PART_A_MIX_CKPTS:
                        plans_for_mix.append(game_eval.plan(pol_t))
                t29_mix_nc = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(plans_for_mix, PART_A_UNIFORM_WEIGHTS))))

                ema_ckpts_pol = {}
                t29_ema_ckpt_nc = {}
                t29_ema_mix_nc = {}
                for cname in arm_trackers:
                    c_pol, c_nc, c_plans = {}, {}, []
                    for ck in PART_A_SAVE_CKPTS:
                        if arm_name == "every100_ema99":
                            if ck not in kavg_nat:
                                continue
                            epol_raw = kavg_nat[ck][idx_s].detach().cpu().double()
                        else:
                            if ck not in kept_trackers_ema[cname]:
                                continue
                            epol_raw = kept_trackers_ema[cname][ck][idx_s].detach().cpu().double()
                        epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                        c_pol[str(ck)] = epol_t.tolist()
                        c_nc[str(ck)] = float(game_eval.nash_conv(epol_t))
                        if ck in PART_A_MIX_CKPTS:
                            c_plans.append(game_eval.plan(epol_t))
                    ema_ckpts_pol[cname] = c_pol
                    t29_ema_ckpt_nc[cname] = c_nc
                    if len(c_plans) == len(PART_A_MIX_CKPTS):
                        t29_ema_mix_nc[cname] = float(
                            game_eval.nash_conv(game_eval.policy(weighted_plan_mix(c_plans, PART_A_UNIFORM_WEIGHTS)))
                        )

                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol,
                    ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc,
                    t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                    t29_mix_nc=t29_mix_nc,
                    t29_ema_mix_nc=t29_ema_mix_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                ref=arm["ref"], every=arm["every"], decay=arm["decay"],
                alpha=arm["alpha"], clip=arm["clip"], seeds=arm_entry,
            )
            _, gm_1200, n_1200 = window_geomean_raw(arm_rows, 960, 1200, seeds)
            msg_parts = [f"raw={gm_1200:.4e}"]
            for cname in arm_trackers:
                _, gmc, _ = window_geomean_tracker(arm_rows, cname, 960, 1200, seeds)
                if gmc is not None:
                    msg_parts.append(f"{cname}={gmc:.4e}")
            print(f"  [A] {name} | {arm_name:14s} | w1200({n_1200}): " + " | ".join(msg_parts), flush=True)

            for row in arm_rows:
                ed = row[4]
                all_csv_rows.append(
                    dict(
                        game=name, stages=stages, actions=actions, game_seed=game_seed,
                        arm=arm_name, ref=arm["ref"], every=arm["every"],
                        decay="" if arm["decay"] is None else arm["decay"],
                        alpha=arm["alpha"], clip=arm["clip"], lam=LOCKED_LAMBDA, share=share,
                        passes=passes, avg_from=avg_from, late_from=late_from,
                        games_per_pass=GAMES_PER_PASS, train_seed=row[1], t=row[2],
                        lr=f"{row[8]:.8g}", level=f"{row[3]:.10e}",
                        ema_95_level="" if ed["ema_95"] is None else f"{ed['ema_95']:.10e}",
                        ema_99_level="" if ed["ema_99"] is None else f"{ed['ema_99']:.10e}",
                        ema_997_level="" if ed["ema_997"] is None else f"{ed['ema_997']:.10e}",
                        ema_99_late_level="" if ed["ema_99_late"] is None else f"{ed['ema_99_late']:.10e}",
                        spread=f"{row[7]:.6g}", norm_bites=f"{row[5]:.6g}", moved20=f"{row[6]:.6g}",
                        cpu_s_ema=f"{cpu_s_ema:.3f}", cpu_s_native=f"{cpu_s_native:.3f}", cpu_s_game=f"{cpu_s_game:.3f}",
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
            avg_from=avg_from,
            late_from=late_from,
            games_per_pass=GAMES_PER_PASS,
            save_ckpts=list(PART_B_SAVE_CKPTS),
            seeds=list(seeds),
            cpu_s_ema=round(cpu_s_ema, 4),
            cpu_s_native=round(cpu_s_native, 4),
            cpu_s_game=round(cpu_s_game, 4),
            arms={},
        )
        for arm in ARMS:
            arm_name = arm["name"]
            arm_rows = rows_by_arm[arm_name]
            arm_trackers = ("ema_99",) if arm_name == "every100_ema99" else EMA_TRACKER_NAMES
            arm_entry = {}
            for idx_s, s in enumerate(seeds):
                ckpts_pol, t29_ckpt_nc = {}, {}
                for ck in PART_B_SAVE_CKPTS:
                    src = keep_nat if arm_name == "every100_ema99" else keep_ema
                    pol_raw = src[ck][idx_s].detach().cpu().double()
                    pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                    ckpts_pol[str(ck)] = pol_t.tolist()
                    t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))

                ema_ckpts_pol, t29_ema_ckpt_nc = {}, {}
                for cname in arm_trackers:
                    c_pol, c_nc = {}, {}
                    for ck in PART_B_SAVE_CKPTS:
                        if arm_name == "every100_ema99":
                            if ck not in kavg_nat:
                                continue
                            epol_raw = kavg_nat[ck][idx_s].detach().cpu().double()
                        else:
                            if ck not in kept_trackers_ema[cname]:
                                continue
                            epol_raw = kept_trackers_ema[cname][ck][idx_s].detach().cpu().double()
                        epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                        c_pol[str(ck)] = epol_t.tolist()
                        c_nc[str(ck)] = float(game_eval.nash_conv(epol_t))
                    ema_ckpts_pol[cname] = c_pol
                    t29_ema_ckpt_nc[cname] = c_nc

                arm_entry[str(s)] = dict(
                    ckpts=ckpts_pol, ema_ckpts=ema_ckpts_pol,
                    t29_ckpt_nc=t29_ckpt_nc, t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                )
            saved_policies["arms"][arm_name] = dict(
                ref=arm["ref"], every=arm["every"], decay=arm["decay"],
                alpha=arm["alpha"], clip=arm["clip"], seeds=arm_entry,
            )
            _, gm_600, n_600 = window_geomean_raw(arm_rows, 480, 600, seeds)
            msg_parts = [f"raw={gm_600:.4e}"]
            for cname in arm_trackers:
                _, gmc, _ = window_geomean_tracker(arm_rows, cname, 480, 600, seeds)
                if gmc is not None:
                    msg_parts.append(f"{cname}={gmc:.4e}")
            print(f"  [B] {name} | {arm_name:14s} | w600({n_600}): " + " | ".join(msg_parts), flush=True)

            for row in arm_rows:
                ed = row[4]
                all_csv_rows.append(
                    dict(
                        game=name, stages=stages, game_seed=game_seed,
                        arm=arm_name, ref=arm["ref"], every=arm["every"],
                        decay="" if arm["decay"] is None else arm["decay"],
                        alpha=arm["alpha"], clip=arm["clip"], lam=LOCKED_LAMBDA, share=share,
                        passes=passes, avg_from=avg_from, late_from=late_from,
                        games_per_pass=GAMES_PER_PASS, train_seed=row[1], t=row[2],
                        lr=f"{row[8]:.8g}", level=f"{row[3]:.10e}",
                        ema_95_level="" if ed["ema_95"] is None else f"{ed['ema_95']:.10e}",
                        ema_99_level="" if ed["ema_99"] is None else f"{ed['ema_99']:.10e}",
                        ema_997_level="" if ed["ema_997"] is None else f"{ed['ema_997']:.10e}",
                        ema_99_late_level="" if ed["ema_99_late"] is None else f"{ed['ema_99_late']:.10e}",
                        spread=f"{row[7]:.6g}", norm_bites=f"{row[5]:.6g}", moved20=f"{row[6]:.6g}",
                        cpu_s_ema=f"{cpu_s_ema:.3f}", cpu_s_native=f"{cpu_s_native:.3f}", cpu_s_game=f"{cpu_s_game:.3f}",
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
        f"[DONE] [{domain.upper()}] {name}: ref_ema99={cpu_s_ema:.2f}s + native={cpu_s_native:.2f}s, "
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
        f"th48_run train [domain={args.domain.upper()}]: {len(games)} games, workers={workers}, "
        f"passes={passes}, alpha={LOCKED_ALPHA}, lam={LOCKED_LAMBDA}, clip={LOCKED_CLIP}, "
        f"decay={LOCKED_EMA_DECAY}, avg_from={passes // 3}, late_from={2 * passes // 3}, "
        f"games_per_pass={GAMES_PER_PASS}, seeds={seeds}, arms={list(ARM_NAMES)}",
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


def _aggregate_window(raw, group_cols, t_set, col_prefix, val_col):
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

    raw["log_raw"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    raw["log_raw_s12"] = np.log(np.maximum(raw["level"].astype(float), FLOOR_SENS))
    for cname in EMA_TRACKER_NAMES:
        col = f"{cname}_level"
        num = pd.to_numeric(raw[col], errors="coerce")
        raw[f"{cname}_num"] = num
        raw[f"log_{cname}"] = np.log(np.maximum(num, FLOOR))
        raw[f"log_{cname}_s12"] = np.log(np.maximum(num, FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ema_raw = raw[raw["arm"] == "ref_ema99"].copy()
    nat_raw = raw[raw["arm"] == "every100_ema99"].copy()

    # Build per-seed window means for all 5 checkpoints on ref_ema99
    ema_ps = _aggregate_window(ema_raw, keys, set(W1200_CKPTS), "log_raw_w1200", "log_raw")
    ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W1200_CKPTS), "log_raw_w1200_s12", "log_raw_s12"), on=keys)
    ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W600_CKPTS), "log_raw_w600", "log_raw"), on=keys)
    for cname in EMA_TRACKER_NAMES:
        ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W1200_CKPTS), f"log_{cname}_w1200", f"log_{cname}"), on=keys)
        ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W1200_CKPTS), f"log_{cname}_w1200_s12", f"log_{cname}_s12"), on=keys)
        if cname != "ema_99_late":
            ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W600_CKPTS), f"log_{cname}_w600", f"log_{cname}"), on=keys)

    ema_arith = ema_raw[ema_raw["t"].isin(set(W1200_CKPTS))].groupby(keys, as_index=False).agg(
        arith_raw_w1200=("level", "mean"),
        arith_ema_95_w1200=("ema_95_num", "mean"),
        arith_ema_99_w1200=("ema_99_num", "mean"),
        arith_ema_997_w1200=("ema_997_num", "mean"),
        arith_ema_99_late_w1200=("ema_99_late_num", "mean"),
    )
    ema_end = ema_raw[ema_raw["t"] == 1200].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"), norm_bites=("norm_bites", "first"),
        cpu_s_ema=("cpu_s_ema", "first"), cpu_s_native=("cpu_s_native", "first"), cpu_s_game=("cpu_s_game", "first"),
    )

    # Native anchor per-seed window means (raw & ema_99)
    nat_ps = _aggregate_window(nat_raw, keys, set(W1200_CKPTS), "log_raw_w1200", "log_raw")
    nat_ps = nat_ps.merge(_aggregate_window(nat_raw, keys, set(W1200_CKPTS), "log_ema_99_w1200", "log_ema_99"), on=keys)
    nat_ps = nat_ps.merge(_aggregate_window(nat_raw, keys, set(W600_CKPTS), "log_raw_w600", "log_raw"), on=keys)
    nat_ps = nat_ps.merge(_aggregate_window(nat_raw, keys, set(W600_CKPTS), "log_ema_99_w600", "log_ema_99"), on=keys)
    nat_end = nat_raw[nat_raw["t"] == 1200].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"), norm_bites=("norm_bites", "first"),
    )

    # Exact float64 policy verification & d1e3/mix computation
    csv_lookup_raw = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): float(r.level)
        for r in raw.itertuples() if int(r.t) in PART_A_SAVE_CKPTS
    }
    csv_lookup_ema = {}
    for r in raw.itertuples():
        if int(r.t) in PART_A_SAVE_CKPTS:
            for cname in EMA_TRACKER_NAMES:
                v = getattr(r, f"{cname}_num")
                if not (isinstance(v, float) and math.isnan(v)):
                    csv_lookup_ema[(r.game, r.arm, int(r.train_seed), int(r.t), cname)] = float(v)

    ema_pol_rows, nat_pol_rows = [], []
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
            arm_trackers = ("ema_99",) if arm == "every100_ema99" else EMA_TRACKER_NAMES
            for s_str, entry in payload["arms"][arm]["seeds"].items():
                t_seed = int(s_str)
                ck_sig, ck_nc, ck_d1e3 = {}, {}, {}
                for ck in PART_A_SAVE_CKPTS:
                    sig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ckpts"][str(ck)], dtype=np.float64))
                    nc = float(g_th.nash_conv(g_th.plans(sig)) / rng)
                    e1 = abs(nc - float(entry["t29_ckpt_nc"][str(ck)]))
                    max_t29_err = max(max_t29_err, e1)
                    assert e1 <= 1e-12
                    cl = csv_lookup_raw[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(nc - cl))
                    assert abs(nc - cl) <= 1e-6
                    ck_sig[ck], ck_nc[ck] = sig, nc
                    ck_d1e3[ck] = G24.dropped_metrics(g_th, sol, sig)["dropped_1e3"]

                xm, msig = G24.kuhn_weighted_mix_plans(g_th, [ck_sig[c] for c in PART_A_MIX_CKPTS], G24.UNIFORM_MIX_WEIGHTS)
                mnc = float(g_th.nash_conv(xm) / rng)
                max_mix_err = max(max_mix_err, abs(mnc - float(entry["t29_mix_nc"])))
                assert max_mix_err <= 1e-12
                raw_dm_m = G24.dropped_metrics(g_th, sol, msig)

                row_d = dict(
                    game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                    log_raw_t600=math.log(max(ck_nc[600], FLOOR)),
                    log_raw_t1200=math.log(max(ck_nc[1200], FLOOR)),
                    log_raw_mix=math.log(max(mnc, FLOOR)),
                    d1e3_raw_t1200=ck_d1e3[1200],
                    d1e3_raw_mix=raw_dm_m["dropped_1e3"],
                )

                for cname in arm_trackers:
                    eck_sig, eck_nc, eck_d1e3 = {}, {}, {}
                    for ck in PART_A_SAVE_CKPTS:
                        ck_s = str(ck)
                        if ck_s not in entry["ema_ckpts"][cname]:
                            continue
                        esig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][cname][ck_s], dtype=np.float64))
                        enc = float(g_th.nash_conv(g_th.plans(esig)) / rng)
                        e2 = abs(enc - float(entry["t29_ema_ckpt_nc"][cname][ck_s]))
                        max_ema_t29_err = max(max_ema_t29_err, e2)
                        assert e2 <= 1e-12
                        ecl = csv_lookup_ema[(g_name, arm, t_seed, ck, cname)]
                        max_csv_err = max(max_csv_err, abs(enc - ecl))
                        assert abs(enc - ecl) <= 1e-6
                        eck_sig[ck], eck_nc[ck] = esig, enc
                        eck_d1e3[ck] = G24.dropped_metrics(g_th, sol, esig)["dropped_1e3"]

                    row_d[f"log_{cname}_t1200"] = math.log(max(eck_nc[1200], FLOOR))
                    row_d[f"d1e3_{cname}_t1200"] = eck_d1e3[1200]
                    if 600 in eck_nc:
                        row_d[f"log_{cname}_t600"] = math.log(max(eck_nc[600], FLOOR))
                    exm, emsig = G24.kuhn_weighted_mix_plans(g_th, [eck_sig[c] for c in PART_A_MIX_CKPTS], G24.UNIFORM_MIX_WEIGHTS)
                    emnc = float(g_th.nash_conv(exm) / rng)
                    max_ema_mix_err = max(max_ema_mix_err, abs(emnc - float(entry["t29_ema_mix_nc"][cname])))
                    assert max_ema_mix_err <= 1e-12
                    row_d[f"log_{cname}_mix"] = math.log(max(emnc, FLOOR))
                    row_d[f"d1e3_{cname}_mix"] = G24.dropped_metrics(g_th, sol, emsig)["dropped_1e3"]

                if arm == "ref_ema99":
                    ema_pol_rows.append(row_d)
                else:
                    nat_pol_rows.append(row_d)

    ema_full = ema_ps.merge(ema_arith, on=keys).merge(ema_end, on=keys).merge(pd.DataFrame(ema_pol_rows), on=keys)
    nat_full = nat_ps.merge(nat_end, on=keys).merge(pd.DataFrame(nat_pol_rows), on=keys)

    order = manifest.sort_values("seed")["game"].tolist()
    ema_pg = ema_full.groupby(["game", "game_seed"], as_index=False).mean(numeric_only=True).set_index("game").loc[order].reset_index()
    nat_pg = nat_full.groupby(["game", "game_seed"], as_index=False).mean(numeric_only=True).set_index("game").loc[order].reset_index()

    contrasts, c_rows = {}, []

    def add_c(key, kind, metric, na, da, ln, ld):
        res = paired_log_ratio_ci(ln, ld)
        contrasts[key] = res
        c_rows.append(dict(key=key, kind=kind, metric=metric, num=na, den=da, **res))
        return res

    # Primary hypotheses (EE1, EE3) on exact coupled ref_ema99 trajectory at w1200
    ee1 = add_c("EE1_ema_95_over_ema_99_w1200", "primary", "w1200", "ema_95", "ema_99", ema_pg["log_ema_95_w1200"].values, ema_pg["log_ema_99_w1200"].values)
    ee3 = add_c("EE3_ema_997_over_ema_99_w1200", "primary", "w1200", "ema_997", "ema_99", ema_pg["log_ema_997_w1200"].values, ema_pg["log_ema_99_w1200"].values)

    # Late-start EMA vs baseline ema_99
    add_c("ema_99_late_over_ema_99_w1200", "secondary", "w1200", "ema_99_late", "ema_99", ema_pg["log_ema_99_late_w1200"].values, ema_pg["log_ema_99_w1200"].values)
    add_c("ema_99_late_over_ema_99_t1200", "secondary", "t1200", "ema_99_late", "ema_99", ema_pg["log_ema_99_late_t1200"].values, ema_pg["log_ema_99_t1200"].values)
    add_c("ema_99_late_over_ema_99_mix", "secondary", "mix", "ema_99_late", "ema_99", ema_pg["log_ema_99_late_mix"].values, ema_pg["log_ema_99_mix"].values)

    # Slow vs Fast EMA
    add_c("ema_997_over_ema_95_w1200", "secondary", "w1200", "ema_997", "ema_95", ema_pg["log_ema_997_w1200"].values, ema_pg["log_ema_95_w1200"].values)
    add_c("ema_997_over_ema_95_w600", "secondary", "w600", "ema_997", "ema_95", ema_pg["log_ema_997_w600"].values, ema_pg["log_ema_95_w600"].values)
    add_c("ema_997_over_ema_95_t1200", "secondary", "t1200", "ema_997", "ema_95", ema_pg["log_ema_997_t1200"].values, ema_pg["log_ema_95_t1200"].values)
    add_c("ema_997_over_ema_95_mix", "secondary", "mix", "ema_997", "ema_95", ema_pg["log_ema_997_mix"].values, ema_pg["log_ema_95_mix"].values)

    # All 4 EMA checkpoints vs raw
    for cname in EMA_TRACKER_NAMES:
        add_c(f"{cname}_over_raw_w1200", "ema_vs_raw", "w1200", cname, "raw", ema_pg[f"log_{cname}_w1200"].values, ema_pg["log_raw_w1200"].values)
        add_c(f"{cname}_over_raw_t1200", "ema_vs_raw", "t1200", cname, "raw", ema_pg[f"log_{cname}_t1200"].values, ema_pg["log_raw_t1200"].values)
        add_c(f"{cname}_over_raw_mix", "ema_vs_raw", "mix", cname, "raw", ema_pg[f"log_{cname}_mix"].values, ema_pg["log_raw_mix"].values)
        if cname != "ema_99_late":
            add_c(f"{cname}_over_raw_w600", "ema_vs_raw", "w600", cname, "raw", ema_pg[f"log_{cname}_w600"].values, ema_pg["log_raw_w600"].values)

    # Mid-budget w600 & FLOOR=1e-12 sensitivity
    for na, da in (("ema_95", "ema_99"), ("ema_997", "ema_99")):
        add_c(f"{na}_over_{da}_w600", "secondary", "w600", na, da, ema_pg[f"log_{na}_w600"].values, ema_pg[f"log_{da}_w600"].values)
        add_c(f"{na}_over_{da}_w1200_f12", "floor_sens", "w1200_f12", na, da, ema_pg[f"log_{na}_w1200_s12"].values, ema_pg[f"log_{da}_w1200_s12"].values)
        add_c(f"{na}_over_{da}_t1200", "secondary", "t1200", na, da, ema_pg[f"log_{na}_t1200"].values, ema_pg[f"log_{da}_t1200"].values)
        add_c(f"{na}_over_{da}_mix", "secondary", "mix", na, da, ema_pg[f"log_{na}_mix"].values, ema_pg[f"log_{da}_mix"].values)

    # 10th consecutive ref_ema99 vs every100 replication
    add_c("ref_ema99_over_every100_raw_w1200", "replication", "w1200_raw", "ref_ema99(raw)", "every100(raw)", ema_pg["log_raw_w1200"].values, nat_pg["log_raw_w1200"].values)
    add_c("ref_ema99_over_every100_ema99_w1200", "replication", "w1200_ema99", "ref_ema99(ema99)", "every100(ema99)", ema_pg["log_ema_99_w1200"].values, nat_pg["log_ema_99_w1200"].values)
    add_c("every100_ema_99_over_raw_w1200", "ema_vs_raw", "w1200", "every100(ema99)", "every100(raw)", nat_pg["log_ema_99_w1200"].values, nat_pg["log_raw_w1200"].values)

    # Geometric mean levels & d1e3 across all 5 checkpoints on ref_ema99
    ckpt_levels = {
        "w1200": {cn: float(math.exp(ema_pg[f"log_{cn}_w1200"].mean())) for cn in ALL_CKPT_NAMES},
        "t1200": {cn: float(math.exp(ema_pg[f"log_{cn}_t1200"].mean())) for cn in ALL_CKPT_NAMES},
        "mix": {cn: float(math.exp(ema_pg[f"log_{cn}_mix"].mean())) for cn in ALL_CKPT_NAMES},
        "w600": {cn: float(math.exp(ema_pg[f"log_{cn}_w600"].mean())) for cn in ("raw", "ema_95", "ema_99", "ema_997")},
        "every100_w1200": {
            "raw": float(math.exp(nat_pg["log_raw_w1200"].mean())),
            "ema_99": float(math.exp(nat_pg["log_ema_99_w1200"].mean())),
        },
    }
    d1e3_means = {
        "t1200": {cn: float(ema_pg[f"d1e3_{cn}_t1200"].mean()) for cn in ALL_CKPT_NAMES},
        "mix": {cn: float(ema_pg[f"d1e3_{cn}_mix"].mean()) for cn in ALL_CKPT_NAMES},
        "every100_t1200": {
            "raw": float(nat_pg["d1e3_raw_t1200"].mean()),
            "ema_99": float(nat_pg["d1e3_ema_99_t1200"].mean()),
        },
    }

    arith_sens = {
        f"{na}_over_{da}_w1200": paired_arith_diff_ci(ema_pg[f"arith_{na}_w1200"].values, ema_pg[f"arith_{da}_w1200"].values)
        for na, da in (
            ("ema_95", "ema_99"), ("ema_997", "ema_99"), ("ema_99_late", "ema_99"),
            ("ema_997", "ema_95"), ("ema_99", "raw"), ("ema_95", "raw"), ("ema_997", "raw"), ("ema_99_late", "raw"),
        )
    }

    ratios_df = pd.DataFrame([
        dict(
            game=g,
            ema_95_over_ema_99_w1200=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_95_w1200"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w1200"].iloc[0])),
            ema_997_over_ema_99_w1200=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_997_w1200"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w1200"].iloc[0])),
            ema_99_late_over_ema_99_w1200=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_99_late_w1200"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w1200"].iloc[0])),
            ema_99_over_raw_w1200=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w1200"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_raw_w1200"].iloc[0])),
            ref_ema99_over_every100_raw_w1200=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_raw_w1200"].iloc[0] - nat_pg.loc[nat_pg["game"] == g, "log_raw_w1200"].iloc[0])),
            ref_ema99_over_every100_ema99_w1200=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w1200"].iloc[0] - nat_pg.loc[nat_pg["game"] == g, "log_ema_99_w1200"].iloc[0])),
        )
        for g in order
    ])

    summary = dict(
        domain="a", n_games=len(manifest), passes=1200, share=PART_A_SHARE,
        avg_from=PART_A_DEFAULT_AVG_FROM, late_from=PART_A_DEFAULT_LATE_FROM,
        cpu_s_ema=float(ema_pg["cpu_s_ema"].sum()),
        cpu_s_native=float(ema_pg["cpu_s_native"].sum()),
        cpu_s_total=float(ema_pg["cpu_s_game"].sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_mix_err=max_mix_err, max_ema_mix_err=max_ema_mix_err, max_csv_err=max_csv_err),
        ckpt_levels=ckpt_levels,
        d1e3_means=d1e3_means,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        diagnostics=dict(
            ref_ema99_moved20_mean=float(ema_pg["moved20"].mean()),
            ref_ema99_norm_bites_mean=float(ema_pg["norm_bites"].mean()),
            every100_moved20_mean=float(nat_pg["moved20"].mean()),
            every100_norm_bites_mean=float(nat_pg["norm_bites"].mean()),
        ),
    )
    per_game_out = pd.concat([ema_pg.assign(arm="ref_ema99"), nat_pg.assign(arm="every100_ema99")], ignore_index=True)
    return manifest, per_game_out, pd.DataFrame(c_rows), ratios_df, summary, ee1, ee3


def read_domain_b(manifest_path: Path, runs_dir: Path):
    import numpy as np
    import pandas as pd
    import th_games as G
    import th31_games as G31

    manifest = pd.read_csv(manifest_path)
    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [600]

    raw["log_raw"] = np.log(np.maximum(raw["level"].astype(float), FLOOR))
    raw["log_raw_s12"] = np.log(np.maximum(raw["level"].astype(float), FLOOR_SENS))
    for cname in EMA_TRACKER_NAMES:
        col = f"{cname}_level"
        num = pd.to_numeric(raw[col], errors="coerce")
        raw[f"{cname}_num"] = num
        raw[f"log_{cname}"] = np.log(np.maximum(num, FLOOR))
        raw[f"log_{cname}_s12"] = np.log(np.maximum(num, FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ema_raw = raw[raw["arm"] == "ref_ema99"].copy()
    nat_raw = raw[raw["arm"] == "every100_ema99"].copy()

    ema_ps = _aggregate_window(ema_raw, keys, set(W600_CKPTS), "log_raw_w600", "log_raw")
    ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W600_CKPTS), "log_raw_w600_s12", "log_raw_s12"), on=keys)
    ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W300_CKPTS), "log_raw_w300", "log_raw"), on=keys)
    for cname in EMA_TRACKER_NAMES:
        ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W600_CKPTS), f"log_{cname}_w600", f"log_{cname}"), on=keys)
        ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W600_CKPTS), f"log_{cname}_w600_s12", f"log_{cname}_s12"), on=keys)
        if cname != "ema_99_late":
            ema_ps = ema_ps.merge(_aggregate_window(ema_raw, keys, set(W300_CKPTS), f"log_{cname}_w300", f"log_{cname}"), on=keys)

    ema_arith = ema_raw[ema_raw["t"].isin(set(W600_CKPTS))].groupby(keys, as_index=False).agg(
        arith_raw_w600=("level", "mean"),
        arith_ema_95_w600=("ema_95_num", "mean"),
        arith_ema_99_w600=("ema_99_num", "mean"),
        arith_ema_997_w600=("ema_997_num", "mean"),
        arith_ema_99_late_w600=("ema_99_late_num", "mean"),
    )
    ema_end = ema_raw[ema_raw["t"] == 600].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"), norm_bites=("norm_bites", "first"),
        cpu_s_ema=("cpu_s_ema", "first"), cpu_s_native=("cpu_s_native", "first"), cpu_s_game=("cpu_s_game", "first"),
    )

    nat_ps = _aggregate_window(nat_raw, keys, set(W600_CKPTS), "log_raw_w600", "log_raw")
    nat_ps = nat_ps.merge(_aggregate_window(nat_raw, keys, set(W600_CKPTS), "log_ema_99_w600", "log_ema_99"), on=keys)
    nat_ps = nat_ps.merge(_aggregate_window(nat_raw, keys, set(W300_CKPTS), "log_raw_w300", "log_raw"), on=keys)
    nat_ps = nat_ps.merge(_aggregate_window(nat_raw, keys, set(W300_CKPTS), "log_ema_99_w300", "log_ema_99"), on=keys)
    nat_end = nat_raw[nat_raw["t"] == 600].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"), norm_bites=("norm_bites", "first"),
    )

    csv_lookup_raw = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): float(r.level)
        for r in raw.itertuples() if int(r.t) in PART_B_SAVE_CKPTS
    }
    csv_lookup_ema = {}
    for r in raw.itertuples():
        if int(r.t) in PART_B_SAVE_CKPTS:
            for cname in EMA_TRACKER_NAMES:
                v = getattr(r, f"{cname}_num")
                if not (isinstance(v, float) and math.isnan(v)):
                    csv_lookup_ema[(r.game, r.arm, int(r.train_seed), int(r.t), cname)] = float(v)

    ema_pol_rows, nat_pol_rows = [], []
    max_t29_err = max_ema_t29_err = max_decomp_err = max_csv_err = 0.0

    for mr in manifest.itertuples():
        g_name, g_seed = str(mr.game), int(mr.seed)
        g_th = G31.build_th_game(B_STAGES, g_seed, p_type=B_P_TYPE)
        sol = G.solve(g_th, inner=True)
        assert sol.nash_conv <= 1e-12
        payload = json.loads((runs_dir / f"{g_name}_policies.json").read_text(encoding="utf-8"))

        for arm in ARM_NAMES:
            arm_trackers = ("ema_99",) if arm == "every100_ema99" else EMA_TRACKER_NAMES
            for s_str, entry in payload["arms"][arm]["seeds"].items():
                t_seed = int(s_str)
                ce_raw = {}
                for ck in PART_B_SAVE_CKPTS:
                    sig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ckpts"][str(ck)], dtype=np.float64))
                    ce = G31.cond_expl_by_type(g_th, sig, p_type=B_P_TYPE)
                    max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                    assert ce["decomp_err"] <= 1e-12
                    e1 = abs(ce["nash_conv"] - float(entry["t29_ckpt_nc"][str(ck)]))
                    max_t29_err = max(max_t29_err, e1)
                    assert e1 <= 1e-12
                    cl = csv_lookup_raw[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(ce["nash_conv"] - cl))
                    assert abs(ce["nash_conv"] - cl) <= 1e-6
                    ce_raw[ck] = ce

                c01_3 = (0.55 * ce_raw[300]["cond_expl"][0] + 0.25 * ce_raw[300]["cond_expl"][1]) / 0.80
                c01_6 = (0.55 * ce_raw[600]["cond_expl"][0] + 0.25 * ce_raw[600]["cond_expl"][1]) / 0.80
                row_d = dict(
                    game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                    log_raw_t300=math.log(max(ce_raw[300]["nash_conv"], FLOOR)),
                    log_raw_t600=math.log(max(ce_raw[600]["nash_conv"], FLOOR)),
                    log_ce_t3_raw_t300=math.log(max(ce_raw[300]["cond_expl"][3], FLOOR)),
                    log_ce_t3_raw_t600=math.log(max(ce_raw[600]["cond_expl"][3], FLOOR)),
                    log_common01_raw_t300=math.log(max(c01_3, FLOOR)),
                    log_common01_raw_t600=math.log(max(c01_6, FLOOR)),
                )

                for cname in arm_trackers:
                    for ck in PART_B_SAVE_CKPTS:
                        ck_s = str(ck)
                        if ck_s not in entry["ema_ckpts"][cname]:
                            continue
                        esig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][cname][ck_s], dtype=np.float64))
                        ece = G31.cond_expl_by_type(g_th, esig, p_type=B_P_TYPE)
                        max_decomp_err = max(max_decomp_err, ece["decomp_err"])
                        assert ece["decomp_err"] <= 1e-12
                        e2 = abs(ece["nash_conv"] - float(entry["t29_ema_ckpt_nc"][cname][ck_s]))
                        max_ema_t29_err = max(max_ema_t29_err, e2)
                        assert e2 <= 1e-12
                        ecl = csv_lookup_ema[(g_name, arm, t_seed, ck, cname)]
                        max_csv_err = max(max_csv_err, abs(ece["nash_conv"] - ecl))
                        assert abs(ece["nash_conv"] - ecl) <= 1e-6
                        ec01 = (0.55 * ece["cond_expl"][0] + 0.25 * ece["cond_expl"][1]) / 0.80
                        row_d[f"log_{cname}_t{ck}"] = math.log(max(ece["nash_conv"], FLOOR))
                        row_d[f"log_ce_t3_{cname}_t{ck}"] = math.log(max(ece["cond_expl"][3], FLOOR))
                        row_d[f"log_common01_{cname}_t{ck}"] = math.log(max(ec01, FLOOR))

                if arm == "ref_ema99":
                    ema_pol_rows.append(row_d)
                else:
                    nat_pol_rows.append(row_d)

    ema_full = ema_ps.merge(ema_arith, on=keys).merge(ema_end, on=keys).merge(pd.DataFrame(ema_pol_rows), on=keys)
    nat_full = nat_ps.merge(nat_end, on=keys).merge(pd.DataFrame(nat_pol_rows), on=keys)

    order = manifest.sort_values("seed")["game"].tolist()
    ema_pg = ema_full.groupby(["game", "game_seed"], as_index=False).mean(numeric_only=True).set_index("game").loc[order].reset_index()
    nat_pg = nat_full.groupby(["game", "game_seed"], as_index=False).mean(numeric_only=True).set_index("game").loc[order].reset_index()

    contrasts, c_rows = {}, []

    def add_c(key, kind, metric, na, da, ln, ld):
        res = paired_log_ratio_ci(ln, ld)
        contrasts[key] = res
        c_rows.append(dict(key=key, kind=kind, metric=metric, num=na, den=da, **res))
        return res

    # Primary hypotheses (EE2, EE4) on exact coupled ref_ema99 trajectory at w600
    ee2 = add_c("EE2_ema_95_over_ema_99_w600", "primary", "w600", "ema_95", "ema_99", ema_pg["log_ema_95_w600"].values, ema_pg["log_ema_99_w600"].values)
    ee4 = add_c("EE4_ema_997_over_ema_99_w600", "primary", "w600", "ema_997", "ema_99", ema_pg["log_ema_997_w600"].values, ema_pg["log_ema_99_w600"].values)

    # Late-start EMA vs baseline ema_99
    add_c("ema_99_late_over_ema_99_w600", "secondary", "w600", "ema_99_late", "ema_99", ema_pg["log_ema_99_late_w600"].values, ema_pg["log_ema_99_w600"].values)
    add_c("ema_99_late_over_ema_99_t600", "secondary", "t600", "ema_99_late", "ema_99", ema_pg["log_ema_99_late_t600"].values, ema_pg["log_ema_99_t600"].values)
    add_c("ema_99_late_over_ema_99_ce_t3_t600", "secondary", "ce_t3_t600", "ema_99_late", "ema_99", ema_pg["log_ce_t3_ema_99_late_t600"].values, ema_pg["log_ce_t3_ema_99_t600"].values)
    add_c("ema_99_late_over_ema_99_common01_t600", "secondary", "common01_t600", "ema_99_late", "ema_99", ema_pg["log_common01_ema_99_late_t600"].values, ema_pg["log_common01_ema_99_t600"].values)

    # Slow vs Fast EMA
    add_c("ema_997_over_ema_95_w600", "secondary", "w600", "ema_997", "ema_95", ema_pg["log_ema_997_w600"].values, ema_pg["log_ema_95_w600"].values)
    add_c("ema_997_over_ema_95_w300", "secondary", "w300", "ema_997", "ema_95", ema_pg["log_ema_997_w300"].values, ema_pg["log_ema_95_w300"].values)
    add_c("ema_997_over_ema_95_t600", "secondary", "t600", "ema_997", "ema_95", ema_pg["log_ema_997_t600"].values, ema_pg["log_ema_95_t600"].values)
    add_c("ema_997_over_ema_95_ce_t3_t600", "secondary", "ce_t3_t600", "ema_997", "ema_95", ema_pg["log_ce_t3_ema_997_t600"].values, ema_pg["log_ce_t3_ema_95_t600"].values)
    add_c("ema_997_over_ema_95_common01_t600", "secondary", "common01_t600", "ema_997", "ema_95", ema_pg["log_common01_ema_997_t600"].values, ema_pg["log_common01_ema_95_t600"].values)

    # All 4 EMA checkpoints vs raw
    for cname in EMA_TRACKER_NAMES:
        add_c(f"{cname}_over_raw_w600", "ema_vs_raw", "w600", cname, "raw", ema_pg[f"log_{cname}_w600"].values, ema_pg["log_raw_w600"].values)
        add_c(f"{cname}_over_raw_t600", "ema_vs_raw", "t600", cname, "raw", ema_pg[f"log_{cname}_t600"].values, ema_pg["log_raw_t600"].values)
        add_c(f"{cname}_over_raw_ce_t3_t600", "ema_vs_raw", "ce_t3_t600", cname, "raw", ema_pg[f"log_ce_t3_{cname}_t600"].values, ema_pg["log_ce_t3_raw_t600"].values)
        add_c(f"{cname}_over_raw_common01_t600", "ema_vs_raw", "common01_t600", cname, "raw", ema_pg[f"log_common01_{cname}_t600"].values, ema_pg["log_common01_raw_t600"].values)
        if cname != "ema_99_late":
            add_c(f"{cname}_over_raw_w300", "ema_vs_raw", "w300", cname, "raw", ema_pg[f"log_{cname}_w300"].values, ema_pg["log_raw_w300"].values)

    # FLOOR=1e-12 & type-decomp secondaries
    for na, da in (("ema_95", "ema_99"), ("ema_997", "ema_99")):
        add_c(f"{na}_over_{da}_w300", "secondary", "w300", na, da, ema_pg[f"log_{na}_w300"].values, ema_pg[f"log_{da}_w300"].values)
        add_c(f"{na}_over_{da}_w600_f12", "floor_sens", "w600_f12", na, da, ema_pg[f"log_{na}_w600_s12"].values, ema_pg[f"log_{da}_w600_s12"].values)
        add_c(f"{na}_over_{da}_t600", "secondary", "t600", na, da, ema_pg[f"log_{na}_t600"].values, ema_pg[f"log_{da}_t600"].values)
        add_c(f"{na}_over_{da}_ce_t3_t600", "secondary", "ce_t3_t600", na, da, ema_pg[f"log_ce_t3_{na}_t600"].values, ema_pg[f"log_ce_t3_{da}_t600"].values)
        add_c(f"{na}_over_{da}_common01_t600", "secondary", "common01_t600", na, da, ema_pg[f"log_common01_{na}_t600"].values, ema_pg[f"log_common01_{da}_t600"].values)

    # 10th consecutive ref_ema99 vs every100 replication
    add_c("ref_ema99_over_every100_raw_w600", "replication", "w600_raw", "ref_ema99(raw)", "every100(raw)", ema_pg["log_raw_w600"].values, nat_pg["log_raw_w600"].values)
    add_c("ref_ema99_over_every100_ema99_w600", "replication", "w600_ema99", "ref_ema99(ema99)", "every100(ema99)", ema_pg["log_ema_99_w600"].values, nat_pg["log_ema_99_w600"].values)
    add_c("every100_ema_99_over_raw_w600", "ema_vs_raw", "w600", "every100(ema99)", "every100(raw)", nat_pg["log_ema_99_w600"].values, nat_pg["log_raw_w600"].values)

    ckpt_levels = {
        "w600": {cn: float(math.exp(ema_pg[f"log_{cn}_w600"].mean())) for cn in ALL_CKPT_NAMES},
        "t600": {cn: float(math.exp(ema_pg[f"log_{cn}_t600"].mean())) for cn in ALL_CKPT_NAMES},
        "ce_t3_t600": {cn: float(math.exp(ema_pg[f"log_ce_t3_{cn}_t600"].mean())) for cn in ALL_CKPT_NAMES},
        "common01_t600": {cn: float(math.exp(ema_pg[f"log_common01_{cn}_t600"].mean())) for cn in ALL_CKPT_NAMES},
        "w300": {cn: float(math.exp(ema_pg[f"log_{cn}_w300"].mean())) for cn in ("raw", "ema_95", "ema_99", "ema_997")},
        "t300": {cn: float(math.exp(ema_pg[f"log_{cn}_t300"].mean())) for cn in ("raw", "ema_95", "ema_99", "ema_997")},
        "ce_t3_t300": {cn: float(math.exp(ema_pg[f"log_ce_t3_{cn}_t300"].mean())) for cn in ("raw", "ema_95", "ema_99", "ema_997")},
        "common01_t300": {cn: float(math.exp(ema_pg[f"log_common01_{cn}_t300"].mean())) for cn in ("raw", "ema_95", "ema_99", "ema_997")},
        "every100_w600": {
            "raw": float(math.exp(nat_pg["log_raw_w600"].mean())),
            "ema_99": float(math.exp(nat_pg["log_ema_99_w600"].mean())),
        },
    }

    arith_sens = {
        f"{na}_over_{da}_w600": paired_arith_diff_ci(ema_pg[f"arith_{na}_w600"].values, ema_pg[f"arith_{da}_w600"].values)
        for na, da in (
            ("ema_95", "ema_99"), ("ema_997", "ema_99"), ("ema_99_late", "ema_99"),
            ("ema_997", "ema_95"), ("ema_99", "raw"), ("ema_95", "raw"), ("ema_997", "raw"), ("ema_99_late", "raw"),
        )
    }

    ratios_df = pd.DataFrame([
        dict(
            game=g,
            ema_95_over_ema_99_w600=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_95_w600"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w600"].iloc[0])),
            ema_997_over_ema_99_w600=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_997_w600"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w600"].iloc[0])),
            ema_99_late_over_ema_99_w600=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_99_late_w600"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w600"].iloc[0])),
            ema_99_over_raw_w600=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w600"].iloc[0] - ema_pg.loc[ema_pg["game"] == g, "log_raw_w600"].iloc[0])),
            ref_ema99_over_every100_raw_w600=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_raw_w600"].iloc[0] - nat_pg.loc[nat_pg["game"] == g, "log_raw_w600"].iloc[0])),
            ref_ema99_over_every100_ema99_w600=float(math.exp(ema_pg.loc[ema_pg["game"] == g, "log_ema_99_w600"].iloc[0] - nat_pg.loc[nat_pg["game"] == g, "log_ema_99_w600"].iloc[0])),
        )
        for g in order
    ])

    summary = dict(
        domain="b", n_games=len(manifest), passes=600, share=PART_B_SHARE,
        avg_from=PART_B_DEFAULT_AVG_FROM, late_from=PART_B_DEFAULT_LATE_FROM,
        cpu_s_ema=float(ema_pg["cpu_s_ema"].sum()),
        cpu_s_native=float(ema_pg["cpu_s_native"].sum()),
        cpu_s_total=float(ema_pg["cpu_s_game"].sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_decomp_err=max_decomp_err, max_csv_err=max_csv_err),
        ckpt_levels=ckpt_levels,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        diagnostics=dict(
            ref_ema99_moved20_mean=float(ema_pg["moved20"].mean()),
            ref_ema99_norm_bites_mean=float(ema_pg["norm_bites"].mean()),
            every100_moved20_mean=float(nat_pg["moved20"].mean()),
            every100_norm_bites_mean=float(nat_pg["norm_bites"].mean()),
        ),
    )
    per_game_out = pd.concat([ema_pg.assign(arm="ref_ema99"), nat_pg.assign(arm="every100_ema99")], ignore_index=True)
    return manifest, per_game_out, pd.DataFrame(c_rows), ratios_df, summary, ee2, ee4


def cmd_read(args):
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ma, pga, ca, ra, sa, ee1_res, ee3_res = read_domain_a(Path(args.a_manifest), Path(args.a_dir))
    mb, pgb, cb, rb, sb, ee2_res, ee4_res = read_domain_b(Path(args.b_manifest), Path(args.b_dir))

    # Primary +/-10% bands
    v1 = verdict_ee1(ee1_res, lo=PRIMARY_LO, hi=PRIMARY_HI)
    v2 = verdict_ee2(ee2_res, lo=PRIMARY_LO, hi=PRIMARY_HI)
    v3 = verdict_ee3(ee3_res, lo=PRIMARY_LO, hi=PRIMARY_HI)
    v4 = verdict_ee4(ee4_res, lo=PRIMARY_LO, hi=PRIMARY_HI)
    outcome = map_combined_outcome(v1, v2, v3, v4)

    # Sensitivity +/-15% bands
    sv1 = verdict_ee1(ee1_res, lo=SENS_LO, hi=SENS_HI)
    sv2 = verdict_ee2(ee2_res, lo=SENS_LO, hi=SENS_HI)
    sv3 = verdict_ee3(ee3_res, lo=SENS_LO, hi=SENS_HI)
    sv4 = verdict_ee4(ee4_res, lo=SENS_LO, hi=SENS_HI)
    sens_outcome = map_combined_outcome(sv1, sv2, sv3, sv4)

    ma.to_csv(f"{out_prefix}-a-games.csv", index=False)
    pga.to_csv(f"{out_prefix}-a-per-game.csv", index=False)
    ca.to_csv(f"{out_prefix}-a-contrasts.csv", index=False)
    ra.to_csv(f"{out_prefix}-a-ratios.csv", index=False)
    mb.to_csv(f"{out_prefix}-b-games.csv", index=False)
    pgb.to_csv(f"{out_prefix}-b-per-game.csv", index=False)
    cb.to_csv(f"{out_prefix}-b-contrasts.csv", index=False)
    rb.to_csv(f"{out_prefix}-b-ratios.csv", index=False)

    full = dict(
        topic="T48",
        primary_bands=[PRIMARY_LO, PRIMARY_HI],
        sens_bands=[SENS_LO, SENS_HI],
        verdicts=dict(EE1=v1, EE2=v2, EE3=v3, EE4=v4),
        outcome=outcome,
        sens_15pct_verdicts=dict(EE1=sv1, EE2=sv2, EE3=sv3, EE4=sv4),
        sens_15pct_outcome=sens_outcome,
        cpu_s_total=sa["cpu_s_total"] + sb["cpu_s_total"],
        domain_a=sa,
        domain_b=sb,
    )
    atomic_write_text(Path(f"{out_prefix}-summary.json"), json.dumps(full, indent=2))

    print(f"[T48 PRIMARY (+/-10%) VERDICTS] EE1={v1} | EE2={v2} | EE3={v3} | EE4={v4}", flush=True)
    print(f"[T48 PRIMARY (+/-10%) OUTCOME]  {outcome['summary']}", flush=True)
    print(
        f"  EE1 (A ema_95/ema_99  w1200): {ee1_res['ratio']:.4f} [{ee1_res['ci_lo']:.4f}, {ee1_res['ci_hi']:.4f}] wins={ee1_res['wins']}/8 p={ee1_res['p_two_sided']:.4g}\n"
        f"  EE2 (B ema_95/ema_99  w600):  {ee2_res['ratio']:.4f} [{ee2_res['ci_lo']:.4f}, {ee2_res['ci_hi']:.4f}] wins={ee2_res['wins']}/8 p={ee2_res['p_two_sided']:.4g}\n"
        f"  EE3 (A ema_997/ema_99 w1200): {ee3_res['ratio']:.4f} [{ee3_res['ci_lo']:.4f}, {ee3_res['ci_hi']:.4f}] wins={ee3_res['wins']}/8 p={ee3_res['p_two_sided']:.4g}\n"
        f"  EE4 (B ema_997/ema_99 w600):  {ee4_res['ratio']:.4f} [{ee4_res['ci_lo']:.4f}, {ee4_res['ci_hi']:.4f}] wins={ee4_res['wins']}/8 p={ee4_res['p_two_sided']:.4g}",
        flush=True,
    )
    print(f"[T48 SENSITIVITY (+/-15%)] {sens_outcome['row']} (EE1={sv1}, EE2={sv2}, EE3={sv3}, EE4={sv4})", flush=True)
    for label, d, key in (
        ("A ema_99_late / ema_99  w1200", sa, "ema_99_late_over_ema_99_w1200"),
        ("B ema_99_late / ema_99  w600 ", sb, "ema_99_late_over_ema_99_w600"),
        ("A ema_95      / raw     w1200", sa, "ema_95_over_raw_w1200"),
        ("A ema_99      / raw     w1200", sa, "ema_99_over_raw_w1200"),
        ("A ema_997     / raw     w1200", sa, "ema_997_over_raw_w1200"),
        ("A ema_99_late / raw     w1200", sa, "ema_99_late_over_raw_w1200"),
        ("B ema_95      / raw     w600 ", sb, "ema_95_over_raw_w600"),
        ("B ema_99      / raw     w600 ", sb, "ema_99_over_raw_w600"),
        ("B ema_997     / raw     w600 ", sb, "ema_997_over_raw_w600"),
        ("B ema_99_late / raw     w600 ", sb, "ema_99_late_over_raw_w600"),
        ("A ema_997     / ema_95  w1200", sa, "ema_997_over_ema_95_w1200"),
        ("B ema_997     / ema_95  w600 ", sb, "ema_997_over_ema_95_w600"),
        ("A ref_ema99   / ev100   raw  ", sa, "ref_ema99_over_every100_raw_w1200"),
        ("A ref_ema99   / ev100   ema99", sa, "ref_ema99_over_every100_ema99_w1200"),
        ("B ref_ema99   / ev100   raw  ", sb, "ref_ema99_over_every100_raw_w600"),
        ("B ref_ema99   / ev100   ema99", sb, "ref_ema99_over_every100_ema99_w600"),
    ):
        r = d["contrasts"][key]
        print(f"  {label}: {r['ratio']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] wins={r['wins']}/8 p={r['p_two_sided']:.4g}", flush=True)
    print(f"[T48 CPU] domain_a={sa['cpu_s_total']:.2f}s domain_b={sb['cpu_s_total']:.2f}s total={full['cpu_s_total']:.2f}s", flush=True)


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
    p_rd.add_argument("--out-prefix", default=str(RESULTS_DIR / "th48"))

    args = ap.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
