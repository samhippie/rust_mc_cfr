"""Topic T49: Advantage Centering (adv - adv.mean(), Exact rblearn/update.py:135) &
Value-Loss Weight (--vf = 2.0 vs 0.5) Under Continuous EMA Magnet (ref_ema99) Across
Cyclic A = 5 and Skewed stages = 8.

Zero edits to shared trainers (t29_learn.py, t94_trainer.py) or prior experiment files.
Contains all three subcommands cleanly in one file:
  - select: game selection & strict dedup (160 -> 161) using cfr-lab venv (numpy/th_games).
  - train:  batched R=6 learner (learn_t49_ema_batched) running ema99_base, ema99_ctr, and
            ema99_vf20 simultaneously with local loss_of_t49(..., vf_vec) + unmodified native
            t94_trainer.learn (R=2) for every100_base (11th ref_ema99 replication!) using
            t29-torch venv. Logs per-pass |adv_mean|/spread and true non-negative weighted
            critic MSE v_mse = (nd * (values[r][game.d_infoset] - ret)^2).sum() / nd.sum().
            Supports --workers 4 via ProcessPoolExecutor for 4-core mode.
  - read:   exact float64 parity guards, df=7 paired 95% t-CIs, pre-registered (VV1..VV4)
            verdicts (EMA primary & raw secondary, +/-15% bands < 0.85 / > 1.15), R1-R6
            combined outcome row, all 6/6 pairwise contrasts raw & EMA, per-arm ema/raw,
            Domain B w300/ce_t3/common01, Domain A w600/d1e3/mix, |adv_mean|/spread & v_mse
            per arm, FLOOR=1e-12 & arithmetic sensitivity, and CSV/JSON exports.

CLI:
    python th49_run.py select --mode {trial_a,main_a,trial_b,main_b}
    python th49_run.py train  --domain {a,b} --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th49_run.py read   --a-dir DIR --b-dir DIR --a-manifest PATH --b-manifest PATH --out-prefix PATH
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import itertools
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
HOME = Path("F:/claude-hdd-scratch/theory/t49")

# --- Shared hyperparameters ---
LOCKED_ALPHA = 0.10
LOCKED_LAMBDA = 0.95
LOCKED_CLIP = 0.20
LOCKED_EMA_DECAY = 0.99
GAMES_PER_PASS = 128
LOCKED_LR0 = 0.001
LOCKED_END = 0.1
LOCKED_AVG = 0.99
VF_BASE = 0.5
VF_HIGH = 2.0

# --- Domain A (Cyclic A=5) constants & pre-registered seeds (1,234,000-1,234,999) ---
PART_A_SHARE = 0.05
PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_AVG_FROM = 400
PART_A_DEFAULT_SEEDS = (1234801, 1234802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)
PART_A_MIX_CKPTS = (900, 1000, 1100, 1200)
PART_A_UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

A_TEST_SEED_START = 1234000
A_TEST_SEED_MAX = 1234399
A_TRIAL_SEED_START = 1234900
A_TRIAL_SEED_MAX = 1234949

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
    RESULTS_DIR / "th48-a-games.csv",
)

# --- Domain B (Skewed S=8 ladders) constants & pre-registered seeds ---
PART_B_SHARE = 0.01
PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_AVG_FROM = 200
PART_B_DEFAULT_SEEDS = (1234803, 1234804)
PART_B_SAVE_CKPTS = (300, 600)

B_STAGES = 8
B_P_TYPE = (0.55, 0.25, 0.14, 0.06)
B_TEST_SEED_START = 1234400
B_TEST_SEED_MAX = 1234799
B_TRIAL_SEED_START = 1234950
B_TRIAL_SEED_MAX = 1234999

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
    RESULTS_DIR / "th48-b-games.csv",
)

# --- Four single-axis arms ---
ARMS = (
    dict(name="every100_base", ref="own", every=100, decay=None, alpha=LOCKED_ALPHA, clip=LOCKED_CLIP, centered=False, vf=VF_BASE),
    dict(name="ema99_base", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=LOCKED_CLIP, centered=False, vf=VF_BASE),
    dict(name="ema99_ctr", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=LOCKED_CLIP, centered=True, vf=VF_BASE),
    dict(name="ema99_vf20", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=LOCKED_ALPHA, clip=LOCKED_CLIP, centered=False, vf=VF_HIGH),
)
NATIVE_ARM = ARMS[0]
EMA_ARMS = ARMS[1:]
ARM_NAMES = tuple(a["name"] for a in ARMS)
EMA_ARM_NAMES = tuple(a["name"] for a in EMA_ARMS)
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
    "centered",
    "vf",
    "share",
    "passes",
    "avg_from",
    "games_per_pass",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_level",
    "spread",
    "adv_mean_norm",
    "v_mse",
    "norm_bites",
    "moved20",
    "cpu_s_ema_batch",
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
    "centered",
    "vf",
    "share",
    "passes",
    "avg_from",
    "games_per_pass",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_level",
    "spread",
    "adv_mean_norm",
    "v_mse",
    "norm_bites",
    "moved20",
    "cpu_s_ema_batch",
    "cpu_s_native",
    "cpu_s_game",
]

FLOOR = 1e-17
FLOOR_SENS = 1e-12
BAND_LO = 0.85
BAND_HI = 1.15

W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)

VV1_VALUES = ("CENTERING HELPS A5", "CENTERING HURTS A5", "UNDECIDED")
VV2_VALUES = ("CENTERING HELPS S8", "CENTERING HURTS S8", "UNDECIDED")
VV3_VALUES = ("HIGH VF HELPS A5", "HIGH VF HURTS A5", "UNDECIDED")
VV4_VALUES = ("HIGH VF HELPS S8", "HIGH VF HURTS S8", "UNDECIDED")


def require_files(paths: list[Path], label: str) -> None:
    """Unconditionally raise FileNotFoundError if any required dedup file is missing."""
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise FileNotFoundError(f"T49 {label} dedup discipline requires {pp}, not found!")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


# ==============================================================================
# PART 1: Pre-registered verdicts & R1-R6 partition (pure Python)
# ==============================================================================

def verdict_vv1(res: dict, lo: float = BAND_LO, hi: float = BAND_HI) -> str:
    if res["ci_hi"] < lo:
        return "CENTERING HELPS A5"
    if res["ci_lo"] > hi:
        return "CENTERING HURTS A5"
    return "UNDECIDED"


def verdict_vv2(res: dict, lo: float = BAND_LO, hi: float = BAND_HI) -> str:
    if res["ci_hi"] < lo:
        return "CENTERING HELPS S8"
    if res["ci_lo"] > hi:
        return "CENTERING HURTS S8"
    return "UNDECIDED"


def verdict_vv3(res: dict, lo: float = BAND_LO, hi: float = BAND_HI) -> str:
    if res["ci_hi"] < lo:
        return "HIGH VF HELPS A5"
    if res["ci_lo"] > hi:
        return "HIGH VF HURTS A5"
    return "UNDECIDED"


def verdict_vv4(res: dict, lo: float = BAND_LO, hi: float = BAND_HI) -> str:
    if res["ci_hi"] < lo:
        return "HIGH VF HELPS S8"
    if res["ci_lo"] > hi:
        return "HIGH VF HURTS S8"
    return "UNDECIDED"


def map_combined_outcome(v1: str, v2: str, v3: str, v4: str) -> dict:
    """Mutually exclusive, exhaustive 6-row partition (R1-R6) of all 3^4 = 81 tuples
    of (VV1, VV2, VV3, VV4) with exact counts (12, 12, 9, 6, 41, 1)."""
    if v1 not in VV1_VALUES:
        raise ValueError(f"Invalid VV1: {v1!r}")
    if v2 not in VV2_VALUES:
        raise ValueError(f"Invalid VV2: {v2!r}")
    if v3 not in VV3_VALUES:
        raise ValueError(f"Invalid VV3: {v3!r}")
    if v4 not in VV4_VALUES:
        raise ValueError(f"Invalid VV4: {v4!r}")

    c_help = (v1 == "CENTERING HELPS A5") or (v2 == "CENTERING HELPS S8")
    c_hurt = (v1 == "CENTERING HURTS A5") or (v2 == "CENTERING HURTS S8")
    if c_help and not c_hurt:
        c_state = "C_HELP"
    elif c_hurt and not c_help:
        c_state = "C_HURT"
    elif c_help and c_hurt:
        c_state = "C_SPLIT"
    else:
        c_state = "C_UND"

    v_help = (v3 == "HIGH VF HELPS A5") or (v4 == "HIGH VF HELPS S8")
    v_hurt = (v3 == "HIGH VF HURTS A5") or (v4 == "HIGH VF HURTS S8")
    if v_help and not v_hurt:
        v_state = "V_HELP"
    elif v_hurt and not v_help:
        v_state = "V_HURT"
    elif v_help and v_hurt:
        v_state = "V_SPLIT"
    else:
        v_state = "V_UND"

    if c_state == "C_HELP" and v_state in ("V_HURT", "V_UND"):
        row, label = (
            "R1",
            "CENTERING HELPS (HARNESS DIFFERENCE): advantage centering beats uncentered t29_learn.py "
            "(check ece_t3 & d1e3!)",
        )
    elif v_state == "V_HELP" and c_state in ("C_HURT", "C_UND"):
        row, label = (
            "R2",
            "STRONGER CRITIC --vf 2.0 PREFERRED: beats --vf 0.5 with zero regressions "
            "(check ece_t3 & d1e3 before promoting!)",
        )
    elif c_state == "C_HURT" and v_state == "V_HURT":
        row, label = (
            "R3",
            "BASELINE UNCENTERED vf = 0.5 BEST: both centering and --vf 2.0 hurt",
        )
    elif (c_state == "C_HURT" and v_state == "V_UND") or (c_state == "C_UND" and v_state == "V_HURT"):
        row, label = (
            "R4",
            "ONE-SIDED BOUNDARY: keep standard --vf 0.5 (and inspect which axis hurt)",
        )
    elif c_state == "C_UND" and v_state == "V_UND":
        row, label = (
            "R6",
            "BOTH INSENSITIVE: t29_learn.py uncentered matches rblearn centering, and keep --vf 0.5 "
            "(inspect ece_t3, d1e3, |adv_mean|/spread, v_mse)",
        )
    else:
        row, label = (
            "R5",
            "DOMAIN-SPLIT OR BOTH HELP: report (VV1..VV4) alongside ece_t3, d1e3/ema_d1e3, & v_mse",
        )

    return dict(
        tuple=[v1, v2, v3, v4],
        c_state=c_state,
        v_state=v_state,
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
    avg: float = LOCKED_AVG,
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


def loss_of_t49(game, model, old, reference, spread, alpha, vf_vec, up, down, visits, returns):
    """Per-run loss matching t29_learn.loss_of exactly, with per-run 1D (R,) vf_vec."""
    import torch
    import t29_learn as L

    logits, values = model()
    logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
    ratio = (logp - old).exp().flatten(1)
    n = visits.sum(1)
    gain = (ratio.clamp_max(1 + L.CLIP) * up + ratio.clamp_min(1 - L.CLIP) * down).sum(1) / n
    pull = (visits * (logp.exp() * (logp - reference)).sum(2)).sum(1) / n
    error = (visits * values * values - 2 * returns * values).sum(1) / n
    return (alpha * pull - gain) / spread + vf_vec * error


def learn_t49_ema_batched(
    game,
    seeds: list[int],
    arm_names: list[str],
    centered_r: list[bool],
    vf_r: list[float],
    passes: int,
    o: dict,
    decay: float = LOCKED_EMA_DECAY,
    avg: float = LOCKED_AVG,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    kept_avg: dict | None = None,
    diag_out: list[dict] | None = None,
):
    """Batched continuous-EMA learner (ref='ema', every=1, decay=0.99) running multiple
    (centered, vf) single-axis arms side by side with exact native t94_trainer.learn parity.

    - For centered_r[r] == True: computes exact weighted pass mean
      mean = (nd * adv).sum() / nd.sum(), passes adv_c = adv - mean into L.sums(game, adv_c, ret, weight)
      while keeping ret (value targets) bit-for-bit untouched.
    - Uses 1D (R,) vf_vec = torch.tensor(vf_r, dtype=real) in loss_of_t49.
    - Logs per-pass |adv_mean|/spread and TRUE non-negative weighted critic MSE:
      v_mse = (nd * (values[r][game.d_infoset] - ret) ** 2).sum() / nd.sum().
    - Wraps L.LAMBDA, L.CLIP, L.WIDTH, and L.VALUE in try ... finally restoration.
    """
    import torch
    import t29_learn as L
    import t94_trainer as T

    torch.set_num_threads(1)
    R = len(seeds)
    assert len(arm_names) == R and len(centered_r) == R and len(vf_r) == R
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "ema" and int(o["every"]) == 1
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["last_copy"] == 0 and o["scale"] == "each"
    assert int(o["rounds"]) == 2

    decay_val = float(decay)
    avg_val = float(avg)
    af = (passes // 3) if avg_from is None else int(avg_from)
    assert 0.0 < decay_val < 1.0
    assert 0.0 < avg_val < 1.0
    assert af >= 0

    real = torch.float32
    orig_lambda = L.LAMBDA
    orig_clip = L.CLIP
    orig_width = L.WIDTH
    orig_value = L.VALUE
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
        vf_vec = torch.tensor([float(x) for x in vf_r], dtype=real)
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
        policies = old.double().exp()

        for t in range(1, passes + 1):
            for g in groups:
                g["lr"] = g["start"] * (1 - (1 - end_val) * (t - 1) / max(1, passes - 1))
            toward = T.with_share(game, reference, share_val) if share_val else reference

            played = []
            adv_mean_norm_t = []
            v_mse_t = []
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
                nd_sum = nd.sum()
                mean = (nd * adv).sum() / nd_sum
                spread_r = ((nd * (adv - mean) ** 2).sum() / nd_sum).sqrt() + 1e-8
                adv_used = (adv - mean) if centered_r[r] else adv
                # True non-negative weighted critic MSE (B3; matches rblearn/losses.py:34)
                v_pred = values[r][game.d_infoset]
                v_mse_r = float(((nd * (v_pred - ret) ** 2).sum() / nd_sum).item())
                adv_mean_norm_r = float((mean.abs() / spread_r).item())
                adv_mean_norm_t.append(adv_mean_norm_r)
                v_mse_t.append(v_mse_r)
                if diag_out is not None:
                    diag_out.append(
                        dict(
                            r=r,
                            arm=arm_names[r],
                            seed=seeds[r],
                            t=t,
                            centered=bool(centered_r[r]),
                            vf=float(vf_r[r]),
                            raw_adv_mean=float(mean.item()),
                            used_adv_mean=float(((nd * adv_used).sum() / nd_sum).item()),
                            spread=float(spread_r.item()),
                            adv_mean_norm=adv_mean_norm_r,
                            v_mse=v_mse_r,
                        )
                    )
                played.append((leaves, adv_used, ret, spread_r, n))

            spread = torch.stack([x[3] for x in played])
            for _number in range(2):
                parts = []
                for r, (leaves, adv_used, ret, _, _n) in enumerate(played):
                    order = torch.randperm(batch, generator=draws[r])
                    weight = torch.bincount(part + M * leaves[order], minlength=M * game.L).view(game.L, M).to(real)
                    parts.append(T.sums(game, adv_used, ret, weight, real))
                parts = [torch.stack(x, 1) for x in zip(*parts)]
                for minibatch in zip(*parts):
                    loss = loss_of_t49(game, both, old, toward, spread, alpha, vf_vec, *minibatch)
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

            if avg_val and t >= max(1, af):
                with torch.no_grad():
                    if beside is None:
                        beside = [p.detach().clone() for p in everything]
                    else:
                        for a, p in zip(beside, everything):
                            a.mul_(avg_val).add_(p.detach(), alpha=1.0 - avg_val)

            reference = policy_with(averaged)
            policies = old.double().exp()
            plans = [game.plan(x) for x in policies]

            is_log = (t % 7 == 0) or (t % 100 == 0)
            is_keep = t in keep_set

            if keep is not None and is_keep:
                keep[t] = policies.clone()

            smooth = None
            if beside is not None and (is_log or (kept_avg is not None and is_keep)):
                smooth = policy_with(beside).double().exp()
                if kept_avg is not None and is_keep:
                    kept_avg[t] = smooth.clone()

            if is_log:
                lr_t = float(groups[0]["lr"])
                for r in range(R):
                    rows.append(
                        (
                            r,
                            arm_names[r],
                            seeds[r],
                            t,
                            game.nash_conv(policies[r]),
                            None if smooth is None else game.nash_conv(smooth[r]),
                            (bites[r] / steps).item(),
                            (moved20[r] / t).item(),
                            spread[r].item(),
                            adv_mean_norm_t[r],
                            v_mse_t[r],
                            lr_t,
                        )
                    )

        final_avg = policy_with(beside).double().exp() if beside is not None else None
        return rows, policies, final_avg
    finally:
        L.LAMBDA = orig_lambda
        L.CLIP = orig_clip
        L.WIDTH = orig_width
        L.VALUE = orig_value


def run_native_arm(
    json_path: str | Path,
    arm: dict,
    seeds: list[int],
    passes: int,
    share: float,
    vf: float | None = None,
    avg: float = LOCKED_AVG,
    avg_from: int | None = None,
    keep_at: tuple[int, ...] | set[int] = (),
    games: int = GAMES_PER_PASS,
    end: float = LOCKED_END,
):
    """Run any arm directly through unmodified native t94_trainer.learn with L.LAMBDA/CLIP/WIDTH/VALUE restored."""
    import t29_learn as L
    import t94_trainer as T

    af = (passes // 3) if avg_from is None else int(avg_from)
    vf_val = float(arm["vf"] if vf is None else vf)
    o = make_arm_options(arm, share=share, games=games, avg=avg, avg_from=af, end=end)
    game = L.Game(str(json_path))
    exact_pols, mixed = make_dummy_exact_policies(game, passes)
    keep_nat = {}
    kavg_nat = {}

    orig_lambda = L.LAMBDA
    orig_clip = L.CLIP
    orig_width = L.WIDTH
    orig_value = L.VALUE
    try:
        L.LAMBDA = LOCKED_LAMBDA
        L.VALUE = vf_val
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
        L.VALUE = orig_value

    seed_to_r = {int(s): idx for idx, s in enumerate(seeds)}
    norm_rows = []
    for row in raw_rows:
        s = int(row[0])
        t = int(row[1])
        lr_t = float(o["rate"] * (1 - (1 - end) * (t - 1) / max(1, passes - 1)))
        ema_val = None if row[11] is None else float(row[11])
        norm_rows.append(
            (
                seed_to_r[s],
                arm["name"],
                s,
                t,
                float(row[2]),
                ema_val,
                float(row[7]),
                float(row[8]),
                float(row[9]),
                None,
                None,
                lr_t,
            )
        )
    return norm_rows, keep_nat, kavg_nat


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
    return run_native_arm(
        json_path,
        NATIVE_ARM,
        seeds=seeds,
        passes=passes,
        share=share,
        vf=VF_BASE,
        avg=avg,
        avg_from=avg_from,
        keep_at=keep_at,
        games=games,
        end=end,
    )


def window_geomean_arm(arm_rows, seeds: list[int], t_lo_excl: float, t_hi_incl: float, use_ema: bool = False):
    idx = 5 if use_ema else 4
    per_seed = {}
    counts = set()
    for s in seeds:
        vals = [r[idx] for r in arm_rows if r[2] == s and r[3] % 7 == 0 and t_lo_excl < r[3] <= t_hi_incl]
        if not vals or any(v is None for v in vals):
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
    share = PART_A_SHARE if domain == "a" else PART_B_SHARE
    save_ckpts = PART_A_SAVE_CKPTS if domain == "a" else PART_B_SAVE_CKPTS
    n_s = len(seeds)

    game_check = L.Game(json_path)
    val_range = float((game_check.value.max() - game_check.value.min()).item())
    if abs(val_range - 2.0) > 1e-12:
        raise ValueError(f"{name}: expected range == 2.0, got {val_range}")

    # 1. Batched R = 3 * n_s (= 6) runner for ema99_base, ema99_ctr, ema99_vf20
    batch_seeds = []
    batch_arm_names = []
    batch_centered = []
    batch_vf = []
    arm_slice = {}
    for arm in EMA_ARMS:
        aname = arm["name"]
        start_r = len(batch_seeds)
        for s in seeds:
            batch_seeds.append(int(s))
            batch_arm_names.append(aname)
            batch_centered.append(bool(arm["centered"]))
            batch_vf.append(float(arm["vf"]))
        arm_slice[aname] = (start_r, len(batch_seeds))

    o_ema = make_arm_options(EMA_ARMS[0], share=share, games=GAMES_PER_PASS, avg=LOCKED_AVG, avg_from=avg_from, end=LOCKED_END)
    keep_ema = {}
    kavg_ema = {}
    t0 = time.process_time()
    rows_ema_all, _p_fin, _avg_fin = learn_t49_ema_batched(
        L.Game(json_path),
        batch_seeds,
        batch_arm_names,
        batch_centered,
        batch_vf,
        passes,
        o_ema,
        decay=LOCKED_EMA_DECAY,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        keep_at=save_ckpts,
        keep=keep_ema,
        kept_avg=kavg_ema,
    )
    cpu_s_ema_batch = time.process_time() - t0

    # 2. Native unmodified t94_trainer.learn (R = n_s = 2) for every100_base (11th ref_ema99 replication!)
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

    rows_by_arm = {"every100_base": rows_nat}
    for aname in EMA_ARM_NAMES:
        rows_by_arm[aname] = [r for r in rows_ema_all if r[1] == aname]

    game_eval = L.Game(json_path)
    all_csv_rows = []
    win_lo, win_hi = (960, 1200) if domain == "a" else (480, 600)
    win_label = "w1200" if domain == "a" else "w600"

    saved_policies = dict(
        domain=domain,
        game=name,
        stages=stages,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        share=share,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        games_per_pass=GAMES_PER_PASS,
        save_ckpts=list(save_ckpts),
        seeds=list(seeds),
        cpu_s_ema_batch=round(cpu_s_ema_batch, 4),
        cpu_s_native=round(cpu_s_native, 4),
        cpu_s_game=round(cpu_s_game, 4),
        arms={},
    )
    if domain == "a":
        saved_policies["actions"] = int(meta["actions"])
        saved_policies["mix_ckpts"] = list(PART_A_MIX_CKPTS)
        saved_policies["uniform_weights"] = list(PART_A_UNIFORM_WEIGHTS)

    for arm in ARMS:
        aname = arm["name"]
        arows = rows_by_arm[aname]
        is_nat = aname == "every100_base"
        src_raw = keep_nat if is_nat else keep_ema
        src_ema = kavg_nat if is_nat else kavg_ema
        r_offset = 0 if is_nat else arm_slice[aname][0]

        arm_entry = {}
        for idx_s, s in enumerate(seeds):
            r_idx = r_offset + idx_s
            ckpts_pol, ema_ckpts_pol = {}, {}
            t29_ckpt_nc, t29_ema_ckpt_nc = {}, {}
            plans_mix, eplans_mix = [], []

            for ck in save_ckpts:
                pol_raw = src_raw[ck][r_idx].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))
                if domain == "a" and ck in PART_A_MIX_CKPTS:
                    plans_mix.append(game_eval.plan(pol_t))

                if ck in src_ema:
                    epol_raw = src_ema[ck][r_idx].detach().cpu().double()
                    epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                    ema_ckpts_pol[str(ck)] = epol_t.tolist()
                    t29_ema_ckpt_nc[str(ck)] = float(game_eval.nash_conv(epol_t))
                    if domain == "a" and ck in PART_A_MIX_CKPTS:
                        eplans_mix.append(game_eval.plan(epol_t))

            se = dict(
                ckpts=ckpts_pol,
                ema_ckpts=ema_ckpts_pol,
                t29_ckpt_nc=t29_ckpt_nc,
                t29_ema_ckpt_nc=t29_ema_ckpt_nc,
            )
            if domain == "a":
                se["t29_mix_nc"] = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(plans_mix, PART_A_UNIFORM_WEIGHTS))))
                se["t29_ema_mix_nc"] = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(eplans_mix, PART_A_UNIFORM_WEIGHTS))))
            arm_entry[str(s)] = se

        saved_policies["arms"][aname] = dict(
            ref=arm["ref"], every=arm["every"], decay=arm["decay"],
            alpha=arm["alpha"], clip=arm["clip"], centered=arm["centered"], vf=arm["vf"],
            seeds=arm_entry,
        )

        _, gm_raw, n_win = window_geomean_arm(arows, seeds, win_lo, win_hi, use_ema=False)
        _, gm_ema, _ = window_geomean_arm(arows, seeds, win_lo, win_hi, use_ema=True)
        extra_msg = ""
        if not is_nat:
            mean_amn = sum(r[9] for r in arows) / len(arows)
            mean_vmse = sum(r[10] for r in arows) / len(arows)
            extra_msg = f" | |adv_mean|/s={mean_amn:.4f} v_mse={mean_vmse:.4f}"
        print(
            f"  [{domain.upper()}] {name} | {aname:14s} | {win_label}({n_win}): "
            f"raw={gm_raw:.4e} ema={gm_ema:.4e}{extra_msg}",
            flush=True,
        )

        for row in arows:
            drow = dict(
                game=name, stages=stages, game_seed=game_seed,
                arm=aname, ref=arm["ref"], every=arm["every"],
                decay="" if arm["decay"] is None else arm["decay"],
                alpha=arm["alpha"], clip=arm["clip"], lam=LOCKED_LAMBDA,
                centered=int(arm["centered"]), vf=arm["vf"], share=share,
                passes=passes, avg_from=avg_from, games_per_pass=GAMES_PER_PASS,
                train_seed=row[2], t=row[3], lr=f"{row[11]:.8g}",
                level=f"{row[4]:.10e}",
                ema_level="" if row[5] is None else f"{row[5]:.10e}",
                spread=f"{row[8]:.6g}",
                adv_mean_norm="" if row[9] is None else f"{row[9]:.8e}",
                v_mse="" if row[10] is None else f"{row[10]:.8e}",
                norm_bites=f"{row[6]:.6g}", moved20=f"{row[7]:.6g}",
                cpu_s_ema_batch=f"{cpu_s_ema_batch:.3f}",
                cpu_s_native=f"{cpu_s_native:.3f}",
                cpu_s_game=f"{cpu_s_game:.3f}",
            )
            if domain == "a":
                drow["actions"] = int(meta["actions"])
            all_csv_rows.append(drow)

    cols = CSV_COLUMNS_A if domain == "a" else CSV_COLUMNS_B
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(all_csv_rows)
    atomic_write_text(out_csv, buf.getvalue())
    atomic_write_text(out_pol, json.dumps(saved_policies))

    total_cpu = time.process_time() - t_start
    print(
        f"[DONE] [{domain.upper()}] {name}: ema_batch={cpu_s_ema_batch:.2f}s + native={cpu_s_native:.2f}s, "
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
        f"th49_run train [domain={args.domain.upper()}]: {len(games)} games, workers={workers}, "
        f"passes={passes}, alpha={LOCKED_ALPHA}, lam={LOCKED_LAMBDA}, clip={LOCKED_CLIP}, "
        f"decay={LOCKED_EMA_DECAY}, avg={LOCKED_AVG}, avg_from={passes // 3}, "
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
    per_seed = sub.groupby(group_cols, as_index=False).agg(
        **{col_prefix: (val_col, "mean"), f"n_{col_prefix}": ("t", "count")}
    )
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

    raw["level_num"] = raw["level"].astype(float)
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["amn_num"] = pd.to_numeric(raw["adv_mean_norm"], errors="coerce")
    raw["vmse_num"] = pd.to_numeric(raw["v_mse"], errors="coerce")
    raw["log_raw"] = np.log(np.maximum(raw["level_num"], FLOOR))
    raw["log_raw_s12"] = np.log(np.maximum(raw["level_num"], FLOOR_SENS))
    raw["log_ema"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps = _aggregate_window(raw, keys, set(W1200_CKPTS), "log_raw_w1200", "log_raw")
    ps = ps.merge(_aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200", "log_ema"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W1200_CKPTS), "log_raw_w1200_s12", "log_raw_s12"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W1200_CKPTS), "log_ema_w1200_s12", "log_ema_s12"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W600_CKPTS), "log_raw_w600", "log_raw"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema"), on=keys)

    arith = raw[raw["t"].isin(set(W1200_CKPTS))].groupby(keys, as_index=False).agg(
        arith_raw_w1200=("level_num", "mean"),
        arith_ema_w1200=("ema_num", "mean"),
    )
    diag_all = raw.groupby(keys, as_index=False).agg(
        adv_mean_norm_all=("amn_num", "mean"),
        v_mse_all=("vmse_num", "mean"),
    )
    diag_w1200 = raw[raw["t"].isin(set(W1200_CKPTS))].groupby(keys, as_index=False).agg(
        adv_mean_norm_w1200=("amn_num", "mean"),
        v_mse_w1200=("vmse_num", "mean"),
    )
    end_df = raw[raw["t"] == 1200].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"),
        norm_bites=("norm_bites", "first"),
        cpu_s_ema_batch=("cpu_s_ema_batch", "first"),
        cpu_s_native=("cpu_s_native", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    csv_lookup_raw = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): float(r.level_num)
        for r in raw.itertuples() if int(r.t) in PART_A_SAVE_CKPTS
    }
    csv_lookup_ema = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): float(r.ema_num)
        for r in raw.itertuples() if int(r.t) in PART_A_SAVE_CKPTS and not math.isnan(r.ema_num)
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
                ck_sig, eck_sig = {}, {}
                ck_nc, eck_nc = {}, {}
                ck_d1e3, eck_d1e3 = {}, {}
                for ck in PART_A_SAVE_CKPTS:
                    ck_s = str(ck)
                    sig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ckpts"][ck_s], dtype=np.float64))
                    nc = float(g_th.nash_conv(g_th.plans(sig)) / rng)
                    e1 = abs(nc - float(entry["t29_ckpt_nc"][ck_s]))
                    max_t29_err = max(max_t29_err, e1)
                    assert e1 <= 1e-12
                    cl = csv_lookup_raw[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(nc - cl))
                    assert abs(nc - cl) <= 1e-6
                    ck_sig[ck], ck_nc[ck] = sig, nc
                    ck_d1e3[ck] = G24.dropped_metrics(g_th, sol, sig)["dropped_1e3"]

                    esig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][ck_s], dtype=np.float64))
                    enc = float(g_th.nash_conv(g_th.plans(esig)) / rng)
                    e2 = abs(enc - float(entry["t29_ema_ckpt_nc"][ck_s]))
                    max_ema_t29_err = max(max_ema_t29_err, e2)
                    assert e2 <= 1e-12
                    ecl = csv_lookup_ema[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(enc - ecl))
                    assert abs(enc - ecl) <= 1e-6
                    eck_sig[ck], eck_nc[ck] = esig, enc
                    eck_d1e3[ck] = G24.dropped_metrics(g_th, sol, esig)["dropped_1e3"]

                xm, msig = G24.kuhn_weighted_mix_plans(g_th, [ck_sig[c] for c in PART_A_MIX_CKPTS], G24.UNIFORM_MIX_WEIGHTS)
                mnc = float(g_th.nash_conv(xm) / rng)
                max_mix_err = max(max_mix_err, abs(mnc - float(entry["t29_mix_nc"])))
                assert max_mix_err <= 1e-12

                exm, emsig = G24.kuhn_weighted_mix_plans(g_th, [eck_sig[c] for c in PART_A_MIX_CKPTS], G24.UNIFORM_MIX_WEIGHTS)
                emnc = float(g_th.nash_conv(exm) / rng)
                max_ema_mix_err = max(max_ema_mix_err, abs(emnc - float(entry["t29_ema_mix_nc"])))
                assert max_ema_mix_err <= 1e-12

                pol_rows.append(
                    dict(
                        game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                        log_raw_t600=math.log(max(ck_nc[600], FLOOR)),
                        log_ema_t600=math.log(max(eck_nc[600], FLOOR)),
                        log_raw_t1200=math.log(max(ck_nc[1200], FLOOR)),
                        log_ema_t1200=math.log(max(eck_nc[1200], FLOOR)),
                        log_raw_mix=math.log(max(mnc, FLOOR)),
                        log_ema_mix=math.log(max(emnc, FLOOR)),
                        d1e3_raw_t1200=ck_d1e3[1200],
                        d1e3_ema_t1200=eck_d1e3[1200],
                        d1e3_raw_mix=G24.dropped_metrics(g_th, sol, msig)["dropped_1e3"],
                        d1e3_ema_mix=G24.dropped_metrics(g_th, sol, emsig)["dropped_1e3"],
                    )
                )

    full_ps = ps.merge(arith, on=keys).merge(diag_all, on=keys).merge(diag_w1200, on=keys).merge(end_df, on=keys).merge(pd.DataFrame(pol_rows), on=keys)
    order = manifest.sort_values("seed")["game"].tolist()
    pg_all = full_ps.groupby(["game", "game_seed", "arm"], as_index=False).mean(numeric_only=True)
    by_arm = {a: pg_all[pg_all["arm"] == a].set_index("game").loc[order].reset_index() for a in ARM_NAMES}

    contrasts, c_rows = {}, []

    def add_c(key, kind, metric, na, da, ln, ld):
        res = paired_log_ratio_ci(ln, ld)
        contrasts[key] = res
        c_rows.append(dict(key=key, kind=kind, metric=metric, num=na, den=da, **res))
        return res

    # Primary hypotheses (VV1, VV3) on passive EMA w1200
    vv1 = add_c("VV1_ema99_ctr_over_ema99_base_ema_w1200", "primary", "ema_w1200", "ema99_ctr", "ema99_base", by_arm["ema99_ctr"]["log_ema_w1200"].values, by_arm["ema99_base"]["log_ema_w1200"].values)
    vv3 = add_c("VV3_ema99_vf20_over_ema99_base_ema_w1200", "primary", "ema_w1200", "ema99_vf20", "ema99_base", by_arm["ema99_vf20"]["log_ema_w1200"].values, by_arm["ema99_base"]["log_ema_w1200"].values)

    # All 6/6 pairwise contrasts (EMA & raw) at w1200, w600, t1200, mix, and FLOOR=1e-12
    for na, da in itertools.combinations(ARM_NAMES, 2):
        # Put meaningful numerator/denominator order (ema99_base over every100_base, ema99_vf20 over ema99_ctr, etc.)
        if (na, da) == ("every100_base", "ema99_base"):
            na, da = da, na
        elif na == "every100_base":
            na, da = da, na
        elif (na, da) == ("ema99_base", "ema99_ctr"):
            na, da = da, na
        elif (na, da) == ("ema99_base", "ema99_vf20"):
            na, da = da, na
        elif (na, da) == ("ema99_ctr", "ema99_vf20"):
            na, da = da, na

        for mode in ("ema", "raw"):
            add_c(f"{na}_over_{da}_{mode}_w1200", "pairwise", f"{mode}_w1200", na, da, by_arm[na][f"log_{mode}_w1200"].values, by_arm[da][f"log_{mode}_w1200"].values)
            add_c(f"{na}_over_{da}_{mode}_w600", "secondary", f"{mode}_w600", na, da, by_arm[na][f"log_{mode}_w600"].values, by_arm[da][f"log_{mode}_w600"].values)
            add_c(f"{na}_over_{da}_{mode}_t1200", "secondary", f"{mode}_t1200", na, da, by_arm[na][f"log_{mode}_t1200"].values, by_arm[da][f"log_{mode}_t1200"].values)
            add_c(f"{na}_over_{da}_{mode}_mix", "secondary", f"{mode}_mix", na, da, by_arm[na][f"log_{mode}_mix"].values, by_arm[da][f"log_{mode}_mix"].values)
            add_c(f"{na}_over_{da}_{mode}_w1200_f12", "floor_sens", f"{mode}_w1200_f12", na, da, by_arm[na][f"log_{mode}_w1200_s12"].values, by_arm[da][f"log_{mode}_w1200_s12"].values)

    # Per-arm ema / raw ratios
    for a in ARM_NAMES:
        add_c(f"{a}_ema_over_raw_w1200", "ema_vs_raw", "w1200", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_w1200"].values, by_arm[a]["log_raw_w1200"].values)
        add_c(f"{a}_ema_over_raw_w600", "ema_vs_raw", "w600", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_w600"].values, by_arm[a]["log_raw_w600"].values)
        add_c(f"{a}_ema_over_raw_mix", "ema_vs_raw", "mix", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_mix"].values, by_arm[a]["log_raw_mix"].values)

    arm_levels = {
        metric: {a: float(math.exp(by_arm[a][f"log_{metric}"].mean())) for a in ARM_NAMES}
        for metric in ("ema_w1200", "raw_w1200", "ema_w600", "raw_w600", "ema_t1200", "raw_t1200", "ema_mix", "raw_mix")
    }
    d1e3_means = {
        metric: {a: float(by_arm[a][f"d1e3_{metric}"].mean()) for a in ARM_NAMES}
        for metric in ("ema_t1200", "raw_t1200", "ema_mix", "raw_mix")
    }
    critic_diag = {
        a: dict(
            adv_mean_norm_all=float(by_arm[a]["adv_mean_norm_all"].mean()),
            adv_mean_norm_w1200=float(by_arm[a]["adv_mean_norm_w1200"].mean()),
            v_mse_all=float(by_arm[a]["v_mse_all"].mean()),
            v_mse_w1200=float(by_arm[a]["v_mse_w1200"].mean()),
            moved20_mean=float(by_arm[a]["moved20"].mean()),
            norm_bites_mean=float(by_arm[a]["norm_bites"].mean()),
        )
        for a in ARM_NAMES
    }
    for a in EMA_ARM_NAMES:
        assert critic_diag[a]["v_mse_all"] >= 0.0 and math.isfinite(critic_diag[a]["v_mse_all"])
        assert critic_diag[a]["v_mse_w1200"] >= 0.0 and math.isfinite(critic_diag[a]["v_mse_w1200"])

    arith_sens = {
        f"{na}_over_{da}_{mode}_w1200": paired_arith_diff_ci(by_arm[na][f"arith_{mode}_w1200"].values, by_arm[da][f"arith_{mode}_w1200"].values)
        for mode in ("ema", "raw")
        for na, da in (
            ("ema99_ctr", "ema99_base"),
            ("ema99_vf20", "ema99_base"),
            ("ema99_vf20", "ema99_ctr"),
            ("ema99_base", "every100_base"),
        )
    }

    ratios_df = pd.DataFrame([
        dict(
            game=g,
            ctr_over_base_ema_w1200=float(math.exp(by_arm["ema99_ctr"].loc[by_arm["ema99_ctr"]["game"] == g, "log_ema_w1200"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_ema_w1200"].iloc[0])),
            vf20_over_base_ema_w1200=float(math.exp(by_arm["ema99_vf20"].loc[by_arm["ema99_vf20"]["game"] == g, "log_ema_w1200"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_ema_w1200"].iloc[0])),
            vf20_over_ctr_ema_w1200=float(math.exp(by_arm["ema99_vf20"].loc[by_arm["ema99_vf20"]["game"] == g, "log_ema_w1200"].iloc[0] - by_arm["ema99_ctr"].loc[by_arm["ema99_ctr"]["game"] == g, "log_ema_w1200"].iloc[0])),
            base_over_ev100_ema_w1200=float(math.exp(by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_ema_w1200"].iloc[0] - by_arm["every100_base"].loc[by_arm["every100_base"]["game"] == g, "log_ema_w1200"].iloc[0])),
            ctr_over_base_raw_w1200=float(math.exp(by_arm["ema99_ctr"].loc[by_arm["ema99_ctr"]["game"] == g, "log_raw_w1200"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_raw_w1200"].iloc[0])),
            vf20_over_base_raw_w1200=float(math.exp(by_arm["ema99_vf20"].loc[by_arm["ema99_vf20"]["game"] == g, "log_raw_w1200"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_raw_w1200"].iloc[0])),
        )
        for g in order
    ])

    summary = dict(
        domain="a", n_games=len(manifest), passes=1200, share=PART_A_SHARE,
        avg=LOCKED_AVG, avg_from=PART_A_DEFAULT_AVG_FROM,
        cpu_s_ema_batch=float(by_arm["ema99_base"]["cpu_s_ema_batch"].sum()),
        cpu_s_native=float(by_arm["every100_base"]["cpu_s_native"].sum()),
        cpu_s_total=float(by_arm["ema99_base"]["cpu_s_game"].sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_mix_err=max_mix_err, max_ema_mix_err=max_ema_mix_err, max_csv_err=max_csv_err),
        arm_levels=arm_levels,
        d1e3_means=d1e3_means,
        critic_diagnostics=critic_diag,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
    )
    return manifest, pg_all, pd.DataFrame(c_rows), ratios_df, summary, vv1, vv3


def read_domain_b(manifest_path: Path, runs_dir: Path):
    import numpy as np
    import pandas as pd
    import th_games as G
    import th31_games as G31

    manifest = pd.read_csv(manifest_path)
    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [600]

    raw["level_num"] = raw["level"].astype(float)
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["amn_num"] = pd.to_numeric(raw["adv_mean_norm"], errors="coerce")
    raw["vmse_num"] = pd.to_numeric(raw["v_mse"], errors="coerce")
    raw["log_raw"] = np.log(np.maximum(raw["level_num"], FLOOR))
    raw["log_raw_s12"] = np.log(np.maximum(raw["level_num"], FLOOR_SENS))
    raw["log_ema"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    ps = _aggregate_window(raw, keys, set(W600_CKPTS), "log_raw_w600", "log_raw")
    ps = ps.merge(_aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600", "log_ema"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W600_CKPTS), "log_raw_w600_s12", "log_raw_s12"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W600_CKPTS), "log_ema_w600_s12", "log_ema_s12"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W300_CKPTS), "log_raw_w300", "log_raw"), on=keys)
    ps = ps.merge(_aggregate_window(raw, keys, set(W300_CKPTS), "log_ema_w300", "log_ema"), on=keys)

    arith = raw[raw["t"].isin(set(W600_CKPTS))].groupby(keys, as_index=False).agg(
        arith_raw_w600=("level_num", "mean"),
        arith_ema_w600=("ema_num", "mean"),
    )
    diag_all = raw.groupby(keys, as_index=False).agg(
        adv_mean_norm_all=("amn_num", "mean"),
        v_mse_all=("vmse_num", "mean"),
    )
    diag_w600 = raw[raw["t"].isin(set(W600_CKPTS))].groupby(keys, as_index=False).agg(
        adv_mean_norm_w600=("amn_num", "mean"),
        v_mse_w600=("vmse_num", "mean"),
    )
    end_df = raw[raw["t"] == 600].groupby(keys, as_index=False).agg(
        moved20=("moved20", "first"),
        norm_bites=("norm_bites", "first"),
        cpu_s_ema_batch=("cpu_s_ema_batch", "first"),
        cpu_s_native=("cpu_s_native", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    csv_lookup_raw = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): float(r.level_num)
        for r in raw.itertuples() if int(r.t) in PART_B_SAVE_CKPTS
    }
    csv_lookup_ema = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): float(r.ema_num)
        for r in raw.itertuples() if int(r.t) in PART_B_SAVE_CKPTS and not math.isnan(r.ema_num)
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
                ce_raw, ce_ema = {}, {}
                for ck in PART_B_SAVE_CKPTS:
                    ck_s = str(ck)
                    sig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ckpts"][ck_s], dtype=np.float64))
                    ce = G31.cond_expl_by_type(g_th, sig, p_type=B_P_TYPE)
                    max_decomp_err = max(max_decomp_err, ce["decomp_err"])
                    assert ce["decomp_err"] <= 1e-12
                    e1 = abs(ce["nash_conv"] - float(entry["t29_ckpt_nc"][ck_s]))
                    max_t29_err = max(max_t29_err, e1)
                    assert e1 <= 1e-12
                    cl = csv_lookup_raw[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(ce["nash_conv"] - cl))
                    assert abs(ce["nash_conv"] - cl) <= 1e-6
                    ce_raw[ck] = ce

                    esig = G31.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][ck_s], dtype=np.float64))
                    ece = G31.cond_expl_by_type(g_th, esig, p_type=B_P_TYPE)
                    max_decomp_err = max(max_decomp_err, ece["decomp_err"])
                    assert ece["decomp_err"] <= 1e-12
                    e2 = abs(ece["nash_conv"] - float(entry["t29_ema_ckpt_nc"][ck_s]))
                    max_ema_t29_err = max(max_ema_t29_err, e2)
                    assert e2 <= 1e-12
                    ecl = csv_lookup_ema[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(ece["nash_conv"] - ecl))
                    assert abs(ece["nash_conv"] - ecl) <= 1e-6
                    ce_ema[ck] = ece

                c01_3 = (0.55 * ce_raw[300]["cond_expl"][0] + 0.25 * ce_raw[300]["cond_expl"][1]) / 0.80
                c01_6 = (0.55 * ce_raw[600]["cond_expl"][0] + 0.25 * ce_raw[600]["cond_expl"][1]) / 0.80
                ec01_3 = (0.55 * ce_ema[300]["cond_expl"][0] + 0.25 * ce_ema[300]["cond_expl"][1]) / 0.80
                ec01_6 = (0.55 * ce_ema[600]["cond_expl"][0] + 0.25 * ce_ema[600]["cond_expl"][1]) / 0.80

                pol_rows.append(
                    dict(
                        game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                        log_raw_t300=math.log(max(ce_raw[300]["nash_conv"], FLOOR)),
                        log_ema_t300=math.log(max(ce_ema[300]["nash_conv"], FLOOR)),
                        log_raw_t600=math.log(max(ce_raw[600]["nash_conv"], FLOOR)),
                        log_ema_t600=math.log(max(ce_ema[600]["nash_conv"], FLOOR)),
                        log_ce_t3_raw_t300=math.log(max(ce_raw[300]["cond_expl"][3], FLOOR)),
                        log_ce_t3_ema_t300=math.log(max(ce_ema[300]["cond_expl"][3], FLOOR)),
                        log_ce_t3_raw_t600=math.log(max(ce_raw[600]["cond_expl"][3], FLOOR)),
                        log_ce_t3_ema_t600=math.log(max(ce_ema[600]["cond_expl"][3], FLOOR)),
                        log_common01_raw_t300=math.log(max(c01_3, FLOOR)),
                        log_common01_ema_t300=math.log(max(ec01_3, FLOOR)),
                        log_common01_raw_t600=math.log(max(c01_6, FLOOR)),
                        log_common01_ema_t600=math.log(max(ec01_6, FLOOR)),
                    )
                )

    full_ps = ps.merge(arith, on=keys).merge(diag_all, on=keys).merge(diag_w600, on=keys).merge(end_df, on=keys).merge(pd.DataFrame(pol_rows), on=keys)
    order = manifest.sort_values("seed")["game"].tolist()
    pg_all = full_ps.groupby(["game", "game_seed", "arm"], as_index=False).mean(numeric_only=True)
    by_arm = {a: pg_all[pg_all["arm"] == a].set_index("game").loc[order].reset_index() for a in ARM_NAMES}

    contrasts, c_rows = {}, []

    def add_c(key, kind, metric, na, da, ln, ld):
        res = paired_log_ratio_ci(ln, ld)
        contrasts[key] = res
        c_rows.append(dict(key=key, kind=kind, metric=metric, num=na, den=da, **res))
        return res

    # Primary hypotheses (VV2, VV4) on passive EMA w600
    vv2 = add_c("VV2_ema99_ctr_over_ema99_base_ema_w600", "primary", "ema_w600", "ema99_ctr", "ema99_base", by_arm["ema99_ctr"]["log_ema_w600"].values, by_arm["ema99_base"]["log_ema_w600"].values)
    vv4 = add_c("VV4_ema99_vf20_over_ema99_base_ema_w600", "primary", "ema_w600", "ema99_vf20", "ema99_base", by_arm["ema99_vf20"]["log_ema_w600"].values, by_arm["ema99_base"]["log_ema_w600"].values)

    # All 6/6 pairwise contrasts (EMA & raw)
    for na, da in itertools.combinations(ARM_NAMES, 2):
        if na == "every100_base":
            na, da = da, na
        elif (na, da) == ("ema99_base", "ema99_ctr"):
            na, da = da, na
        elif (na, da) == ("ema99_base", "ema99_vf20"):
            na, da = da, na
        elif (na, da) == ("ema99_ctr", "ema99_vf20"):
            na, da = da, na

        for mode in ("ema", "raw"):
            add_c(f"{na}_over_{da}_{mode}_w600", "pairwise", f"{mode}_w600", na, da, by_arm[na][f"log_{mode}_w600"].values, by_arm[da][f"log_{mode}_w600"].values)
            add_c(f"{na}_over_{da}_{mode}_w300", "secondary", f"{mode}_w300", na, da, by_arm[na][f"log_{mode}_w300"].values, by_arm[da][f"log_{mode}_w300"].values)
            add_c(f"{na}_over_{da}_{mode}_t600", "secondary", f"{mode}_t600", na, da, by_arm[na][f"log_{mode}_t600"].values, by_arm[da][f"log_{mode}_t600"].values)
            add_c(f"{na}_over_{da}_ce_t3_{mode}_t600", "secondary", f"ce_t3_{mode}_t600", na, da, by_arm[na][f"log_ce_t3_{mode}_t600"].values, by_arm[da][f"log_ce_t3_{mode}_t600"].values)
            add_c(f"{na}_over_{da}_common01_{mode}_t600", "secondary", f"common01_{mode}_t600", na, da, by_arm[na][f"log_common01_{mode}_t600"].values, by_arm[da][f"log_common01_{mode}_t600"].values)
            add_c(f"{na}_over_{da}_ce_t3_{mode}_t300", "secondary", f"ce_t3_{mode}_t300", na, da, by_arm[na][f"log_ce_t3_{mode}_t300"].values, by_arm[da][f"log_ce_t3_{mode}_t300"].values)
            add_c(f"{na}_over_{da}_common01_{mode}_t300", "secondary", f"common01_{mode}_t300", na, da, by_arm[na][f"log_common01_{mode}_t300"].values, by_arm[da][f"log_common01_{mode}_t300"].values)
            add_c(f"{na}_over_{da}_{mode}_w600_f12", "floor_sens", f"{mode}_w600_f12", na, da, by_arm[na][f"log_{mode}_w600_s12"].values, by_arm[da][f"log_{mode}_w600_s12"].values)

    # Per-arm ema / raw ratios
    for a in ARM_NAMES:
        add_c(f"{a}_ema_over_raw_w600", "ema_vs_raw", "w600", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_w600"].values, by_arm[a]["log_raw_w600"].values)
        add_c(f"{a}_ema_over_raw_w300", "ema_vs_raw", "w300", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_w300"].values, by_arm[a]["log_raw_w300"].values)
        add_c(f"{a}_ema_over_raw_ce_t3_t600", "ema_vs_raw", "ce_t3_t600", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ce_t3_ema_t600"].values, by_arm[a]["log_ce_t3_raw_t600"].values)
        add_c(f"{a}_ema_over_raw_common01_t600", "ema_vs_raw", "common01_t600", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_common01_ema_t600"].values, by_arm[a]["log_common01_raw_t600"].values)

    arm_levels = {
        metric: {a: float(math.exp(by_arm[a][f"log_{metric}"].mean())) for a in ARM_NAMES}
        for metric in (
            "ema_w600", "raw_w600", "ema_w300", "raw_w300",
            "ema_t600", "raw_t600", "ema_t300", "raw_t300",
            "ce_t3_ema_t600", "ce_t3_raw_t600", "ce_t3_ema_t300", "ce_t3_raw_t300",
            "common01_ema_t600", "common01_raw_t600", "common01_ema_t300", "common01_raw_t300",
        )
    }
    critic_diag = {
        a: dict(
            adv_mean_norm_all=float(by_arm[a]["adv_mean_norm_all"].mean()),
            adv_mean_norm_w600=float(by_arm[a]["adv_mean_norm_w600"].mean()),
            v_mse_all=float(by_arm[a]["v_mse_all"].mean()),
            v_mse_w600=float(by_arm[a]["v_mse_w600"].mean()),
            moved20_mean=float(by_arm[a]["moved20"].mean()),
            norm_bites_mean=float(by_arm[a]["norm_bites"].mean()),
        )
        for a in ARM_NAMES
    }
    for a in EMA_ARM_NAMES:
        assert critic_diag[a]["v_mse_all"] >= 0.0 and math.isfinite(critic_diag[a]["v_mse_all"])
        assert critic_diag[a]["v_mse_w600"] >= 0.0 and math.isfinite(critic_diag[a]["v_mse_w600"])

    arith_sens = {
        f"{na}_over_{da}_{mode}_w600": paired_arith_diff_ci(by_arm[na][f"arith_{mode}_w600"].values, by_arm[da][f"arith_{mode}_w600"].values)
        for mode in ("ema", "raw")
        for na, da in (
            ("ema99_ctr", "ema99_base"),
            ("ema99_vf20", "ema99_base"),
            ("ema99_vf20", "ema99_ctr"),
            ("ema99_base", "every100_base"),
        )
    }

    ratios_df = pd.DataFrame([
        dict(
            game=g,
            ctr_over_base_ema_w600=float(math.exp(by_arm["ema99_ctr"].loc[by_arm["ema99_ctr"]["game"] == g, "log_ema_w600"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_ema_w600"].iloc[0])),
            vf20_over_base_ema_w600=float(math.exp(by_arm["ema99_vf20"].loc[by_arm["ema99_vf20"]["game"] == g, "log_ema_w600"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_ema_w600"].iloc[0])),
            vf20_over_ctr_ema_w600=float(math.exp(by_arm["ema99_vf20"].loc[by_arm["ema99_vf20"]["game"] == g, "log_ema_w600"].iloc[0] - by_arm["ema99_ctr"].loc[by_arm["ema99_ctr"]["game"] == g, "log_ema_w600"].iloc[0])),
            base_over_ev100_ema_w600=float(math.exp(by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_ema_w600"].iloc[0] - by_arm["every100_base"].loc[by_arm["every100_base"]["game"] == g, "log_ema_w600"].iloc[0])),
            ctr_over_base_raw_w600=float(math.exp(by_arm["ema99_ctr"].loc[by_arm["ema99_ctr"]["game"] == g, "log_raw_w600"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_raw_w600"].iloc[0])),
            vf20_over_base_raw_w600=float(math.exp(by_arm["ema99_vf20"].loc[by_arm["ema99_vf20"]["game"] == g, "log_raw_w600"].iloc[0] - by_arm["ema99_base"].loc[by_arm["ema99_base"]["game"] == g, "log_raw_w600"].iloc[0])),
        )
        for g in order
    ])

    summary = dict(
        domain="b", n_games=len(manifest), passes=600, share=PART_B_SHARE,
        avg=LOCKED_AVG, avg_from=PART_B_DEFAULT_AVG_FROM,
        cpu_s_ema_batch=float(by_arm["ema99_base"]["cpu_s_ema_batch"].sum()),
        cpu_s_native=float(by_arm["every100_base"]["cpu_s_native"].sum()),
        cpu_s_total=float(by_arm["ema99_base"]["cpu_s_game"].sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_decomp_err=max_decomp_err, max_csv_err=max_csv_err),
        arm_levels=arm_levels,
        critic_diagnostics=critic_diag,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
    )
    return manifest, pg_all, pd.DataFrame(c_rows), ratios_df, summary, vv2, vv4


def cmd_read(args):
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ma, pga, ca, ra, sa, vv1_res, vv3_res = read_domain_a(Path(args.a_manifest), Path(args.a_dir))
    mb, pgb, cb, rb, sb, vv2_res, vv4_res = read_domain_b(Path(args.b_manifest), Path(args.b_dir))

    v1 = verdict_vv1(vv1_res, lo=BAND_LO, hi=BAND_HI)
    v2 = verdict_vv2(vv2_res, lo=BAND_LO, hi=BAND_HI)
    v3 = verdict_vv3(vv3_res, lo=BAND_LO, hi=BAND_HI)
    v4 = verdict_vv4(vv4_res, lo=BAND_LO, hi=BAND_HI)
    outcome = map_combined_outcome(v1, v2, v3, v4)

    # Secondary raw verdicts
    rv1 = verdict_vv1(sa["contrasts"]["ema99_ctr_over_ema99_base_raw_w1200"], lo=BAND_LO, hi=BAND_HI)
    rv2 = verdict_vv2(sb["contrasts"]["ema99_ctr_over_ema99_base_raw_w600"], lo=BAND_LO, hi=BAND_HI)
    rv3 = verdict_vv3(sa["contrasts"]["ema99_vf20_over_ema99_base_raw_w1200"], lo=BAND_LO, hi=BAND_HI)
    rv4 = verdict_vv4(sb["contrasts"]["ema99_vf20_over_ema99_base_raw_w600"], lo=BAND_LO, hi=BAND_HI)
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
        topic="T49",
        bands=[BAND_LO, BAND_HI],
        verdicts_ema_primary=dict(VV1=v1, VV2=v2, VV3=v3, VV4=v4),
        outcome_ema_primary=outcome,
        verdicts_raw_secondary=dict(VV1=rv1, VV2=rv2, VV3=rv3, VV4=rv4),
        outcome_raw_secondary=raw_outcome,
        cpu_s_total=sa["cpu_s_total"] + sb["cpu_s_total"],
        domain_a=sa,
        domain_b=sb,
    )
    atomic_write_text(Path(f"{out_prefix}-summary.json"), json.dumps(full, indent=2))

    print(f"[T49 PRIMARY (EMA +/-15%) VERDICTS] VV1={v1} | VV2={v2} | VV3={v3} | VV4={v4}", flush=True)
    print(f"[T49 PRIMARY (EMA +/-15%) OUTCOME]  {outcome['summary']}", flush=True)
    print(
        f"  VV1 (A ema99_ctr /ema99_base ema_w1200): {vv1_res['ratio']:.4f} [{vv1_res['ci_lo']:.4f}, {vv1_res['ci_hi']:.4f}] wins={vv1_res['wins']}/8 p={vv1_res['p_two_sided']:.4g}\n"
        f"  VV2 (B ema99_ctr /ema99_base ema_w600):  {vv2_res['ratio']:.4f} [{vv2_res['ci_lo']:.4f}, {vv2_res['ci_hi']:.4f}] wins={vv2_res['wins']}/8 p={vv2_res['p_two_sided']:.4g}\n"
        f"  VV3 (A ema99_vf20/ema99_base ema_w1200): {vv3_res['ratio']:.4f} [{vv3_res['ci_lo']:.4f}, {vv3_res['ci_hi']:.4f}] wins={vv3_res['wins']}/8 p={vv3_res['p_two_sided']:.4g}\n"
        f"  VV4 (B ema99_vf20/ema99_base ema_w600):  {vv4_res['ratio']:.4f} [{vv4_res['ci_lo']:.4f}, {vv4_res['ci_hi']:.4f}] wins={vv4_res['wins']}/8 p={vv4_res['p_two_sided']:.4g}",
        flush=True,
    )
    print(f"[T49 SECONDARY (RAW +/-15%) OUTCOME] {raw_outcome['row']} (VV1={rv1}, VV2={rv2}, VV3={rv3}, VV4={rv4})", flush=True)
    for label, d, key in (
        ("A ema99_ctr  / ema99_base  raw_w1200", sa, "ema99_ctr_over_ema99_base_raw_w1200"),
        ("B ema99_ctr  / ema99_base  raw_w600 ", sb, "ema99_ctr_over_ema99_base_raw_w600"),
        ("A ema99_vf20 / ema99_base  raw_w1200", sa, "ema99_vf20_over_ema99_base_raw_w1200"),
        ("B ema99_vf20 / ema99_base  raw_w600 ", sb, "ema99_vf20_over_ema99_base_raw_w600"),
        ("A ema99_vf20 / ema99_ctr   ema_w1200", sa, "ema99_vf20_over_ema99_ctr_ema_w1200"),
        ("B ema99_vf20 / ema99_ctr   ema_w600 ", sb, "ema99_vf20_over_ema99_ctr_ema_w600"),
        ("A ema99_base / ev100_base  ema_w1200", sa, "ema99_base_over_every100_base_ema_w1200"),
        ("B ema99_base / ev100_base  ema_w600 ", sb, "ema99_base_over_every100_base_ema_w600"),
        ("A ema99_base / ev100_base  raw_w1200", sa, "ema99_base_over_every100_base_raw_w1200"),
        ("B ema99_base / ev100_base  raw_w600 ", sb, "ema99_base_over_every100_base_raw_w600"),
    ):
        r = d["contrasts"][key]
        print(f"  {label}: {r['ratio']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] wins={r['wins']}/8 p={r['p_two_sided']:.4g}", flush=True)
    print(f"[T49 CPU] domain_a={sa['cpu_s_total']:.2f}s domain_b={sb['cpu_s_total']:.2f}s total={full['cpu_s_total']:.2f}s", flush=True)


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
    p_rd.add_argument("--out-prefix", default=str(RESULTS_DIR / "th49"))

    args = ap.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
