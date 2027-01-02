"""Topic T70: Cross-Family Safety Screen of 3x Learning Rate x Pass-Start KL Brake
(clip=0, brake=4.0) Under ref_ema99 Across Cyclic A=5 and Skewed S=8.

Zero edits to shared trainers (t29_learn.py, t94_trainer.py) or prior experiment files.
Every arm runs directly via unmodified t94_trainer.learn.
Always restores module globals L.LAMBDA, L.CLIP, and L.WIDTH inside try ... finally.

Subcommands:
  - select: game selection & strict dedup through th49-a-games.csv / th49-b-games.csv (cfr-lab venv)
  - train:  run all 4 arms directly via unmodified t94_trainer.learn (t29-torch venv)
  - read:   exact float64 parity guards, df=7 paired 95% t-CIs, K1-K4 verdicts on
            A5_ema_t1200, S8_ema_t600, and S8_ce_t3 (co-primary), disjoint 81/81 R1-R6
            per endpoint, disjoint 27/27 Cross-Family Safety Verdict, diagnostics
            (A5_best_ema_nc, A5_d1e3, S8_best_ema_nc, S8_raw_ce_t3, S8_common01,
            norm_bites, moved20), FLOOR=1e-12 & arithmetic sensitivity, and CSV/JSON exports.

CLI:
    python th70_run.py select --mode {trial_a,main_a,trial_b,main_b}
    python th70_run.py train  --domain {a,b} --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th70_run.py read   --a-dir DIR --b-dir DIR --a-manifest PATH --b-manifest PATH --out-prefix PATH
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
HOME = Path("F:/claude-hdd-scratch/theory/T70")

# --- Shared locked ref_ema99 hyperparameters (T70.md + unmodified t94_trainer.py) ---
LOCKED_WIDTH = 64
LOCKED_GAMES = 128
LOCKED_ALPHA = 0.10
LOCKED_LAMBDA = 0.95
LOCKED_END = 0.1
LOCKED_NORM = 1.0
LOCKED_REF = "ema"
LOCKED_EVERY = 1
LOCKED_EMA_DECAY = 0.99
LOCKED_AVG = 0.99
LOCKED_NOISE = 1
LOCKED_TOUCH = 1

# --- Domain A (Cyclic A=5) constants & reserved seeds (1,254,000-1,254,999) ---
PART_A_SHARE = 0.05
PART_A_DEFAULT_PASSES = 1200
PART_A_DEFAULT_AVG_FROM = 400
PART_A_DEFAULT_SEEDS = (1254801, 1254802)
PART_A_SAVE_CKPTS = (600, 900, 1000, 1100, 1200)

A_TEST_SEED_START = 1254000
A_TEST_SEED_MAX = 1254399
A_TRIAL_SEED_START = 1254900
A_TRIAL_SEED_MAX = 1254949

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
    RESULTS_DIR / "th49-a-games.csv",
)

# --- Domain B (Skewed S=8 ladders) constants & reserved seeds ---
PART_B_SHARE = 0.01
PART_B_DEFAULT_PASSES = 600
PART_B_DEFAULT_AVG_FROM = 200
PART_B_DEFAULT_SEEDS = (1254803, 1254804)
PART_B_SAVE_CKPTS = (200, 300, 400, 500, 600)

B_STAGES = 8
B_P_TYPE = (0.55, 0.25, 0.14, 0.06)
B_TEST_SEED_START = 1254400
B_TEST_SEED_MAX = 1254799
B_TRIAL_SEED_START = 1254950
B_TRIAL_SEED_MAX = 1254999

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
    RESULTS_DIR / "th49-b-games.csv",
)

# --- 4 Arms per domain (exact T69 2x2 factorial) ---
ARMS = (
    dict(name="base_clip", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.001, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.2, brake=0.0, touch=LOCKED_TOUCH),
    dict(name="hi_lr_clip", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.003, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.2, brake=0.0, touch=LOCKED_TOUCH),
    dict(name="brake_std_lr", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.001, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.0, brake=4.0, touch=LOCKED_TOUCH),
    dict(name="hi_lr_brake", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.003, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.0, brake=4.0, touch=LOCKED_TOUCH),
)
ARM_NAMES = tuple(a["name"] for a in ARMS)
ARM_BY_NAME = {a["name"]: a for a in ARMS}

CSV_COLUMNS_BASE = [
    "domain",
    "game",
    "stages",
    "game_seed",
    "arm",
    "noise",
    "touch",
    "games",
    "rate",
    "ref",
    "every",
    "decay",
    "alpha",
    "clip",
    "brake",
    "lam",
    "share",
    "passes",
    "avg",
    "avg_from",
    "train_seed",
    "t",
    "lr",
    "level",
    "ema_level",
    "spread",
    "norm_bites",
    "moved20",
    "cpu_s_arm",
    "cpu_s_game",
]
CSV_COLUMNS_A = CSV_COLUMNS_BASE[:3] + ["actions"] + CSV_COLUMNS_BASE[3:]
CSV_COLUMNS_B = list(CSV_COLUMNS_BASE)

FLOOR = 1e-17
FLOOR_SENS = 1e-12

BAND_LO = 0.85
BAND_HI = 1.15
MIN_WINS_HELPS = 6
MAX_WINS_HURTS = 2

PRIMARY_CONTRASTS = (
    ("K1", "hi_lr_clip", "base_clip"),
    ("K2", "brake_std_lr", "base_clip"),
    ("K3", "hi_lr_brake", "base_clip"),
    ("K4", "hi_lr_brake", "hi_lr_clip"),
)
PRIMARY_IDS = ("K1", "K2", "K3", "K4")
SECONDARY_PAIRS = (
    ("hi_lr_brake", "brake_std_lr"),
    ("brake_std_lr", "hi_lr_clip"),
)


def require_files(paths: list[Path], label: str) -> None:
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise FileNotFoundError(f"T70 {label} dedup discipline requires {pp}, not found!")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(path, buf.getvalue())


# ==============================================================================
# PART 1: Pre-registered verdicts, 81/81 R1-R6, & 27/27 Cross-Family Safety
# ==============================================================================

def verdict_k(res: dict) -> str:
    if res["ci_hi"] < BAND_LO and res["wins"] >= MIN_WINS_HELPS:
        return "HELPS"
    if res["ci_lo"] > BAND_HI and res["wins"] <= MAX_WINS_HURTS:
        return "HURTS"
    return "UNDECIDED"


def map_combined_outcome(k1: str, k2: str, k3: str, k4: str) -> dict:
    """Exhaustive, mutually exclusive partition (R1-R6) of all 81 4-tuples
    of (K1, K2, K3, K4) in {HELPS, HURTS, UNDECIDED}^4 (identical to T69).
    Counts: R1=9, R2=18, R3=9, R4=21, R5=21, R6=3 (sum=81).
    """
    valid = ("HELPS", "HURTS", "UNDECIDED")
    for name, v in (("K1", k1), ("K2", k2), ("K3", k3), ("K4", k4)):
        if v not in valid:
            raise ValueError(f"Invalid verdict for {name}: {v!r}")

    H, X, U = "HELPS", "HURTS", "UNDECIDED"
    if k3 == H and k4 == H:
        row, label = "R1", "HI_LR + BRAKE SYNERGISTICALLY WIN"
    elif k3 == H and k4 != H:
        row, label = "R2", "HI_LR + BRAKE WIN"
    elif k3 != H and (k1 == H or k2 == H) and k1 != X and k2 != X and k3 != X:
        row, label = "R3", "SINGLE LEVER WINS"
    elif k3 != H and k1 != H and k2 != H and (k1 == X or k2 == X or k3 == X):
        row, label = "R4", "HI_LR / BRAKE HURTS"
    elif k3 != H and (k1 == H or k2 == H) and (k1 == X or k2 == X or k3 == X):
        row, label = "R5", "MIXED TRADE-OFF"
    elif k1 == U and k2 == U and k3 == U:
        row, label = "R6", "UNDECIDED / FLAT"
    else:
        raise AssertionError(f"Unhandled 4-tuple {(k1, k2, k3, k4)}")

    return dict(tuple=[k1, k2, k3, k4], row=row, label=label, summary=f"{row}: {label}")


def map_cross_family_safety(v_a5: str, v_s8: str, v_ce3: str) -> dict:
    """Exhaustive, pairwise-disjoint 27/27 Cross-Family Safety Verdict on
    (A5_ema_t1200, S8_ema_t600, S8_ce_t3) in {HELPS, HURTS, UNDECIDED}^3.
    Counts: SAFE_CROSS_FAMILY_WIN=6, SAFE_RARE_ONLY_WIN=1, SAFE_FLAT=1,
            CROSSOVER_OR_RARE_BLOWUP=19 (sum=27).
    """
    valid = ("HELPS", "HURTS", "UNDECIDED")
    for name, v in (("A5_ema_t1200", v_a5), ("S8_ema_t600", v_s8), ("S8_ce_t3", v_ce3)):
        if v not in valid:
            raise ValueError(f"Invalid verdict for {name}: {v!r}")

    H, X, U = "HELPS", "HURTS", "UNDECIDED"
    if v_a5 == X or v_s8 == X or v_ce3 == X:
        verdict = "CROSSOVER_OR_RARE_BLOWUP"
    elif (v_a5 == H or v_s8 == H):
        verdict = "SAFE_CROSS_FAMILY_WIN"
    elif v_a5 == U and v_s8 == U and v_ce3 == H:
        verdict = "SAFE_RARE_ONLY_WIN"
    elif v_a5 == U and v_s8 == U and v_ce3 == U:
        verdict = "SAFE_FLAT"
    else:
        raise AssertionError(f"Unhandled 3-tuple {(v_a5, v_s8, v_ce3)}")

    return dict(tuple=[v_a5, v_s8, v_ce3], verdict=verdict)


# ==============================================================================
# PART 2: Game selection & strict deduplication (cfr-lab venv)
# ==============================================================================

def cmd_select(args) -> None:
    import th24_games as G24
    import th31_games as G31

    prior_a = list(DEFAULT_PART_A_PRIOR_CSVS)
    prior_b = list(DEFAULT_PART_B_PRIOR_CSVS)
    if args.mode == "trial_a":
        require_files(prior_a, "Part A")
        rows, stats = G24.select_and_export(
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
        rows, stats = G24.select_and_export(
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
        rows, stats = G31.select_and_export(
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
        rows, stats = G31.select_and_export(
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
# PART 3: Training runner (t29-torch venv; unmodified t94_trainer.learn)
# ==============================================================================

def make_arm_options(
    arm: dict,
    share: float,
    avg: float = LOCKED_AVG,
    avg_from: int = PART_A_DEFAULT_AVG_FROM,
    end: float = LOCKED_END,
) -> dict:
    import t94_trainer as T

    spec = (
        f"{arm['name']}=kind:net,noise:{int(arm['noise'])},noisy:all,games:{int(arm['games'])},"
        f"alpha:{float(arm['alpha'])},clip:{float(arm['clip'])},turned:0.0,brake:{float(arm['brake'])},"
        f"share:{float(share)},odd:0.0,ref:{arm['ref']},every:{int(arm['every'])},decay:{float(arm['decay'])},"
        f"touch:{int(arm['touch'])},avg:{float(avg)},avg_from:{int(avg_from)},rate:{float(arm['rate'])},"
        f"end:{float(end)},norm:{LOCKED_NORM},width:{LOCKED_WIDTH}"
    )
    label, o = T.options(spec)
    assert label == arm["name"]
    return o


def make_dummy_exact_policies(game, passes: int):
    import torch

    uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
    exact_pols = {t: uniform for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0}
    mixed = torch.zeros(game.NI, dtype=torch.bool)
    return exact_pols, mixed


def run_arm_native(
    json_path: str | Path,
    arm: dict,
    seeds: list[int],
    passes: int,
    share: float,
    avg: float = LOCKED_AVG,
    avg_from: int = PART_A_DEFAULT_AVG_FROM,
    keep_at: tuple[int, ...] | set[int] = PART_A_SAVE_CKPTS,
    end: float = LOCKED_END,
):
    """Run one arm directly through unmodified t94_trainer.learn.
    Always restores L.LAMBDA, L.CLIP, and L.WIDTH in finally: because clip=0
    mutates module global L.CLIP = 1e9.
    """
    import t29_learn as L
    import t94_trainer as T

    o = make_arm_options(arm, share=share, avg=avg, avg_from=avg_from, end=end)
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

    norm_rows = []
    for row in raw_rows:
        s = int(row[0])
        t = int(row[1])
        lr_t = float(o["rate"] * (1 - (1 - end) * (t - 1) / max(1, passes - 1)))
        norm_rows.append(
            dict(
                train_seed=s,
                t=t,
                lr=lr_t,
                level=float(row[2]),
                ema_level=None if row[11] is None else float(row[11]),
                norm_bites=float(row[7]),
                moved20=float(row[8]),
                spread=float(row[9]),
            )
        )
    return norm_rows, keep_nat, kavg_nat


def run_one_game(domain: str, meta: dict, out_dir: str | Path, passes: int, seeds: list[int], force: bool = False) -> float:
    import torch
    import t29_learn as L

    torch.set_num_threads(1)

    if domain == "a":
        share = PART_A_SHARE
        avg_from = PART_A_DEFAULT_AVG_FROM
        save_ckpts = PART_A_SAVE_CKPTS
        cols = CSV_COLUMNS_A
    else:
        share = PART_B_SHARE
        avg_from = PART_B_DEFAULT_AVG_FROM
        save_ckpts = PART_B_SAVE_CKPTS
        cols = CSV_COLUMNS_B

    name = meta["game"]
    stages = int(meta["stages"])
    game_seed = int(meta["seed"])
    json_path = meta["json_path"]
    out_dir_p = Path(out_dir)
    out_csv = out_dir_p / f"{name}.csv"
    out_pol = out_dir_p / f"{name}_policies.json"
    if out_csv.exists() and out_pol.exists() and not force:
        print(f"[SKIP] [{domain.upper()}] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_start = time.process_time()
    game_eval = L.Game(json_path)

    saved_policies = dict(
        domain=domain,
        game=name,
        stages=stages,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        share=share,
        end=LOCKED_END,
        norm=LOCKED_NORM,
        ref=LOCKED_REF,
        every=LOCKED_EVERY,
        decay=LOCKED_EMA_DECAY,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        games=LOCKED_GAMES,
        touch=LOCKED_TOUCH,
        noise=LOCKED_NOISE,
        save_ckpts=list(save_ckpts),
        seeds=list(seeds),
        cpu_s_arms={},
        cpu_s_game=0.0,
        arms={},
    )
    if domain == "a":
        saved_policies["actions"] = int(meta["actions"])

    all_csv_rows = []
    arm_results = []
    for arm in ARMS:
        arm_name = arm["name"]
        t0 = time.process_time()
        norm_rows, keep_nat, kavg_nat = run_arm_native(
            json_path,
            arm,
            list(seeds),
            passes=passes,
            share=share,
            avg=LOCKED_AVG,
            avg_from=avg_from,
            keep_at=save_ckpts,
            end=LOCKED_END,
        )
        cpu_s_arm = time.process_time() - t0
        saved_policies["cpu_s_arms"][arm_name] = round(cpu_s_arm, 4)

        arm_entry = {}
        for idx_s, s in enumerate(seeds):
            ckpts_pol, ema_ckpts_pol = {}, {}
            t29_ckpt_nc, t29_ema_ckpt_nc = {}, {}
            for ck in save_ckpts:
                if ck > passes:
                    continue
                pol_raw = keep_nat[ck][idx_s].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))

                if ck in kavg_nat:
                    epol_raw = kavg_nat[ck][idx_s].detach().cpu().double()
                    epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                    ema_ckpts_pol[str(ck)] = epol_t.tolist()
                    t29_ema_ckpt_nc[str(ck)] = float(game_eval.nash_conv(epol_t))

            arm_entry[str(s)] = dict(
                ckpts=ckpts_pol,
                ema_ckpts=ema_ckpts_pol,
                t29_ckpt_nc=t29_ckpt_nc,
                t29_ema_ckpt_nc=t29_ema_ckpt_nc,
            )

        saved_policies["arms"][arm_name] = dict(
            noise=arm["noise"],
            touch=arm["touch"],
            games=arm["games"],
            rate=arm["rate"],
            alpha=arm["alpha"],
            ref=arm["ref"],
            every=arm["every"],
            decay=arm["decay"],
            clip=arm["clip"],
            brake=arm["brake"],
            seeds=arm_entry,
        )

        n_nonfinite = sum(
            1 for r in norm_rows
            if not math.isfinite(r["level"]) or (r["ema_level"] is not None and not math.isfinite(r["ema_level"]))
        )
        assert n_nonfinite == 0, f"[{domain.upper()}] {name} {arm_name}: found {n_nonfinite} non-finite levels!"

        end_rows = [r for r in norm_rows if r["t"] == passes]
        raw_end = math.exp(sum(math.log(max(r["level"], FLOOR)) for r in end_rows) / len(end_rows))
        ema_end = (
            math.exp(sum(math.log(max(r["ema_level"], FLOOR)) for r in end_rows) / len(end_rows))
            if all(r["ema_level"] is not None for r in end_rows)
            else math.nan
        )
        best_vals = []
        for s in seeds:
            sr = [r["ema_level"] for r in norm_rows if r["train_seed"] == s and r["t"] >= avg_from and r["ema_level"] is not None]
            if sr:
                best_vals.append(min(sr))
        best_ema = (
            math.exp(sum(math.log(max(v, FLOOR)) for v in best_vals) / len(best_vals))
            if len(best_vals) == len(seeds)
            else math.nan
        )
        print(
            f"  [T70-{domain.upper()}] {name} | {arm_name:12s} | lr={arm['rate']:.4f} c={arm['clip']:.1f} b={arm['brake']:.1f} | "
            f"t{passes} raw={raw_end:.4e} ema={ema_end:.4e} best_ema={best_ema:.4e} | cpu={cpu_s_arm:.2f}s",
            flush=True,
        )
        arm_results.append((arm, norm_rows, cpu_s_arm))

    cpu_s_game = time.process_time() - t_start
    saved_policies["cpu_s_game"] = round(cpu_s_game, 4)

    for arm, norm_rows, cpu_s_arm in arm_results:
        arm_name = arm["name"]
        for row in norm_rows:
            drow = dict(
                domain=domain,
                game=name,
                stages=stages,
                game_seed=game_seed,
                arm=arm_name,
                noise=arm["noise"],
                touch=arm["touch"],
                games=arm["games"],
                rate=arm["rate"],
                ref=arm["ref"],
                every=arm["every"],
                decay=arm["decay"],
                alpha=arm["alpha"],
                clip=arm["clip"],
                brake=arm["brake"],
                lam=LOCKED_LAMBDA,
                share=share,
                passes=passes,
                avg=LOCKED_AVG,
                avg_from=avg_from,
                train_seed=row["train_seed"],
                t=row["t"],
                lr=f"{row['lr']:.8g}",
                level=f"{row['level']:.10e}",
                ema_level="" if row["ema_level"] is None else f"{row['ema_level']:.10e}",
                spread=f"{row['spread']:.6g}",
                norm_bites=f"{row['norm_bites']:.6g}",
                moved20=f"{row['moved20']:.6g}",
                cpu_s_arm=f"{cpu_s_arm:.3f}",
                cpu_s_game=f"{cpu_s_game:.3f}",
            )
            if domain == "a":
                drow["actions"] = int(meta["actions"])
            all_csv_rows.append(drow)

    write_csv(out_csv, all_csv_rows, cols)
    atomic_write_text(out_pol, json.dumps(saved_policies))
    print(f"[DONE] [T70-{domain.upper()}] {name}: total_cpu={cpu_s_game:.2f}s -> {out_csv.name} + {out_pol.name}", flush=True)
    return cpu_s_game


def _worker_run_one_game(args_tuple):
    domain, meta, out_dir_str, passes, seeds, force = args_tuple
    return run_one_game(domain, meta, out_dir_str, passes=passes, seeds=seeds, force=force)


def cmd_train(args) -> None:
    if args.domain == "a":
        passes = int(args.passes) if args.passes is not None else PART_A_DEFAULT_PASSES
        default_seeds = PART_A_DEFAULT_SEEDS
        share = PART_A_SHARE
        avg_from = PART_A_DEFAULT_AVG_FROM
    else:
        passes = int(args.passes) if args.passes is not None else PART_B_DEFAULT_PASSES
        default_seeds = PART_B_DEFAULT_SEEDS
        share = PART_B_SHARE
        avg_from = PART_B_DEFAULT_AVG_FROM

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else list(default_seeds)
    with open(args.manifest, encoding="utf-8") as f:
        games = list(csv.DictReader(f))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(args.workers))

    print(
        f"th70_run train [domain={args.domain.upper()}]: {len(games)} games, workers={workers}, "
        f"passes={passes}, ref={LOCKED_REF}, decay={LOCKED_EMA_DECAY}, every={LOCKED_EVERY}, "
        f"games={LOCKED_GAMES}, alpha={LOCKED_ALPHA}, share={share}, end={LOCKED_END}, "
        f"touch={LOCKED_TOUCH}, norm={LOCKED_NORM}, avg={LOCKED_AVG}, avg_from={avg_from}, "
        f"lam={LOCKED_LAMBDA}, seeds={seeds}, arms={list(ARM_NAMES)}",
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
        f"sum_core_s={total_cpu:.2f}s wall_s={wall_s:.2f}s "
        f"proj_8_core_hr={total_cpu * 8.0 / max(1, len(games)) / 3600.0:.4f}",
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


def read_domain_a(manifest_path: Path, runs_dir: Path):
    import numpy as np
    import pandas as pd
    import th_games as G
    import th24_games as G24

    manifest = pd.read_csv(manifest_path)
    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [PART_A_DEFAULT_PASSES]
    assert sorted(raw["share"].unique().tolist()) == [PART_A_SHARE]
    assert sorted(raw["every"].unique().tolist()) == [LOCKED_EVERY]

    raw["level_num"] = raw["level"].astype(float)
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_raw"] = np.log(np.maximum(raw["level_num"], FLOOR))
    raw["log_raw_s12"] = np.log(np.maximum(raw["level_num"], FLOOR_SENS))
    raw["log_ema"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    sub_ge400 = raw[(raw["t"] >= PART_A_DEFAULT_AVG_FROM) & raw["ema_num"].notna()].copy()
    best_idx = sub_ge400.groupby(keys)["ema_num"].idxmin()
    ps_best = sub_ge400.loc[best_idx, keys + ["t", "ema_num", "log_ema", "log_ema_s12"]].rename(
        columns={
            "t": "argmin_t_ema",
            "ema_num": "best_ema_nc",
            "log_ema": "log_best_ema",
            "log_ema_s12": "log_best_ema_s12",
        }
    )

    ps_end = raw[raw["t"] == PART_A_DEFAULT_PASSES].groupby(keys, as_index=False).agg(
        raw_t1200=("level_num", "first"),
        ema_t1200=("ema_num", "first"),
        log_raw_t1200=("log_raw", "first"),
        log_raw_t1200_s12=("log_raw_s12", "first"),
        log_ema_t1200=("log_ema", "first"),
        log_ema_t1200_s12=("log_ema_s12", "first"),
        norm_bites=("norm_bites", "first"),
        moved20=("moved20", "first"),
        cpu_s_arm=("cpu_s_arm", "first"),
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
    max_t29_err = max_ema_t29_err = max_csv_err = 0.0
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
                ck_nc, eck_nc = {}, {}
                d1e3_raw_1200 = d1e3_ema_1200 = None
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
                    ck_nc[ck] = nc

                    esig = G24.map_t29_to_th_sigma(g_th, np.asarray(entry["ema_ckpts"][ck_s], dtype=np.float64))
                    enc = float(g_th.nash_conv(g_th.plans(esig)) / rng)
                    e2 = abs(enc - float(entry["t29_ema_ckpt_nc"][ck_s]))
                    max_ema_t29_err = max(max_ema_t29_err, e2)
                    assert e2 <= 1e-12
                    ecl = csv_lookup_ema[(g_name, arm, t_seed, ck)]
                    max_csv_err = max(max_csv_err, abs(enc - ecl))
                    assert abs(enc - ecl) <= 1e-6
                    eck_nc[ck] = enc

                    if ck == PART_A_DEFAULT_PASSES:
                        d1e3_raw_1200 = G24.dropped_metrics(g_th, sol, sig)["dropped_1e3"]
                        d1e3_ema_1200 = G24.dropped_metrics(g_th, sol, esig)["dropped_1e3"]

                row_p = dict(
                    game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                    d1e3_raw_t1200=d1e3_raw_1200,
                    d1e3_ema_t1200=d1e3_ema_1200,
                )
                for ck in PART_A_SAVE_CKPTS:
                    if ck == PART_A_DEFAULT_PASSES:
                        continue
                    row_p[f"log_raw_t{ck}"] = math.log(max(ck_nc[ck], FLOOR))
                    row_p[f"log_ema_t{ck}"] = math.log(max(eck_nc[ck], FLOOR))
                pol_rows.append(row_p)

    full_ps = ps_end.merge(ps_best, on=keys).merge(pd.DataFrame(pol_rows), on=keys)
    order = manifest.sort_values("seed")["game"].tolist()
    pg_all = full_ps.groupby(["game", "game_seed", "arm"], as_index=False).mean(numeric_only=True)
    by_arm = {a: pg_all[pg_all["arm"] == a].set_index("game").loc[order].reset_index() for a in ARM_NAMES}

    contrasts, c_rows = {}, []

    def add_c(key, kind, metric, na, da, ln, ld, add_verdict=False):
        res = paired_log_ratio_ci(ln, ld)
        if add_verdict:
            res["verdict"] = verdict_k(res)
        contrasts[key] = res
        c_rows.append(
            dict(
                key=key, kind=kind, metric=metric, num=na, den=da,
                n=res["n"], ratio=f"{res['ratio']:.8f}",
                ci_lo=f"{res['ci_lo']:.8f}", ci_hi=f"{res['ci_hi']:.8f}",
                wins=res["wins"], p_two_sided=f"{res['p_two_sided']:.8e}",
                verdict=res.get("verdict", ""),
            )
        )
        return res

    # Primary: A5_ema_t1200
    verdicts_a5_ema_t1200 = {}
    for k_id, na, da in PRIMARY_CONTRASTS:
        r = add_c(f"{k_id}_{na}_over_{da}_A5_ema_t1200", "primary", "A5_ema_t1200", na, da, by_arm[na]["log_ema_t1200"].values, by_arm[da]["log_ema_t1200"].values, add_verdict=True)
        verdicts_a5_ema_t1200[k_id] = r["verdict"]

    combined_a5_ema_t1200 = map_combined_outcome(
        verdicts_a5_ema_t1200["K1"], verdicts_a5_ema_t1200["K2"],
        verdicts_a5_ema_t1200["K3"], verdicts_a5_ema_t1200["K4"],
    )

    # Diagnostics: A5_best_ema_nc (t>=400), A5_raw_t1200, h2h, FLOOR=1e-12
    for k_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{k_id}_{na}_over_{da}_A5_best_ema_nc", "diagnostic", "A5_best_ema_nc", na, da, by_arm[na]["log_best_ema"].values, by_arm[da]["log_best_ema"].values, add_verdict=True)
        add_c(f"{k_id}_{na}_over_{da}_A5_raw_t1200", "diagnostic", "A5_raw_t1200", na, da, by_arm[na]["log_raw_t1200"].values, by_arm[da]["log_raw_t1200"].values)
        add_c(f"{k_id}_{na}_over_{da}_A5_ema_t1200_f12", "sensitivity_f12", "A5_ema_t1200_f12", na, da, by_arm[na]["log_ema_t1200_s12"].values, by_arm[da]["log_ema_t1200_s12"].values)
        add_c(f"{k_id}_{na}_over_{da}_A5_best_ema_nc_f12", "sensitivity_f12", "A5_best_ema_nc_f12", na, da, by_arm[na]["log_best_ema_s12"].values, by_arm[da]["log_best_ema_s12"].values)

    for na, da in SECONDARY_PAIRS:
        add_c(f"{na}_over_{da}_A5_ema_t1200", "h2h", "A5_ema_t1200", na, da, by_arm[na]["log_ema_t1200"].values, by_arm[da]["log_ema_t1200"].values)
        add_c(f"{na}_over_{da}_A5_best_ema_nc", "h2h", "A5_best_ema_nc", na, da, by_arm[na]["log_best_ema"].values, by_arm[da]["log_best_ema"].values)

    for a in ARM_NAMES:
        add_c(f"{a}_ema_over_raw_A5_t1200", "ema_vs_raw", "A5_t1200", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_t1200"].values, by_arm[a]["log_raw_t1200"].values)

    arith_sens = {
        f"{k_id}_A5_ema_t1200": paired_arith_diff_ci(by_arm[na]["ema_t1200"].values, by_arm[da]["ema_t1200"].values)
        for k_id, na, da in PRIMARY_CONTRASTS
    }

    arm_summary = {}
    for a in ARM_NAMES:
        sa = by_arm[a]
        arm_summary[a] = dict(
            rate=float(ARM_BY_NAME[a]["rate"]),
            clip=float(ARM_BY_NAME[a]["clip"]),
            brake=float(ARM_BY_NAME[a]["brake"]),
            gm_ema_t1200=float(math.exp(sa["log_ema_t1200"].mean())),
            gm_raw_t1200=float(math.exp(sa["log_raw_t1200"].mean())),
            gm_best_ema_nc=float(math.exp(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            mean_d1e3_ema_t1200=float(sa["d1e3_ema_t1200"].mean()),
            mean_d1e3_raw_t1200=float(sa["d1e3_raw_t1200"].mean()),
            mean_norm_bites=float(sa["norm_bites"].mean()),
            mean_moved20=float(sa["moved20"].mean()),
            traj_gm_ema={
                str(ck): float(math.exp(sa["log_ema_t1200" if ck == PART_A_DEFAULT_PASSES else f"log_ema_t{ck}"].mean()))
                for ck in PART_A_SAVE_CKPTS
            },
        )

    cpu_by_arm = raw.groupby(["game", "arm"])["cpu_s_arm"].first().groupby("arm").sum().to_dict()
    summary = dict(
        domain="a",
        n_games=len(manifest),
        passes=PART_A_DEFAULT_PASSES,
        share=PART_A_SHARE,
        games=LOCKED_GAMES,
        avg=LOCKED_AVG,
        avg_from=PART_A_DEFAULT_AVG_FROM,
        cpu_s_by_arm={k: float(v) for k, v in cpu_by_arm.items()},
        cpu_s_total=float(raw.groupby("game")["cpu_s_game"].first().sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_csv_err=max_csv_err),
        verdicts_A5_ema_t1200=verdicts_a5_ema_t1200,
        combined_A5_ema_t1200=combined_a5_ema_t1200,
        arm_summary=arm_summary,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
    )
    return manifest, pg_all, c_rows, summary


def read_domain_b(manifest_path: Path, runs_dir: Path):
    import numpy as np
    import pandas as pd
    import th_games as G
    import th31_games as G31

    manifest = pd.read_csv(manifest_path)
    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in manifest.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [PART_B_DEFAULT_PASSES]
    assert sorted(raw["share"].unique().tolist()) == [PART_B_SHARE]
    assert sorted(raw["every"].unique().tolist()) == [LOCKED_EVERY]

    raw["level_num"] = raw["level"].astype(float)
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_raw"] = np.log(np.maximum(raw["level_num"], FLOOR))
    raw["log_raw_s12"] = np.log(np.maximum(raw["level_num"], FLOOR_SENS))
    raw["log_ema"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_s12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]
    sub_ge200 = raw[(raw["t"] >= PART_B_DEFAULT_AVG_FROM) & raw["ema_num"].notna()].copy()
    best_idx = sub_ge200.groupby(keys)["ema_num"].idxmin()
    ps_best = sub_ge200.loc[best_idx, keys + ["t", "ema_num", "log_ema", "log_ema_s12"]].rename(
        columns={
            "t": "argmin_t_ema",
            "ema_num": "best_ema_nc",
            "log_ema": "log_best_ema",
            "log_ema_s12": "log_best_ema_s12",
        }
    )

    ps_end = raw[raw["t"] == PART_B_DEFAULT_PASSES].groupby(keys, as_index=False).agg(
        raw_t600=("level_num", "first"),
        ema_t600=("ema_num", "first"),
        log_raw_t600=("log_raw", "first"),
        log_raw_t600_s12=("log_raw_s12", "first"),
        log_ema_t600=("log_ema", "first"),
        log_ema_t600_s12=("log_ema_s12", "first"),
        norm_bites=("norm_bites", "first"),
        moved20=("moved20", "first"),
        cpu_s_arm=("cpu_s_arm", "first"),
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

                c01_6 = (0.55 * ce_raw[600]["cond_expl"][0] + 0.25 * ce_raw[600]["cond_expl"][1]) / 0.80
                ec01_6 = (0.55 * ce_ema[600]["cond_expl"][0] + 0.25 * ce_ema[600]["cond_expl"][1]) / 0.80

                row_p = dict(
                    game=g_name, game_seed=g_seed, arm=arm, train_seed=t_seed,
                    ce_t3_raw_t600=float(ce_raw[600]["cond_expl"][3]),
                    ce_t3_ema_t600=float(ce_ema[600]["cond_expl"][3]),
                    log_ce_t3_raw_t600=math.log(max(ce_raw[600]["cond_expl"][3], FLOOR)),
                    log_ce_t3_ema_t600=math.log(max(ce_ema[600]["cond_expl"][3], FLOOR)),
                    log_ce_t3_ema_t600_s12=math.log(max(ce_ema[600]["cond_expl"][3], FLOOR_SENS)),
                    log_ce_t3_raw_t600_s12=math.log(max(ce_raw[600]["cond_expl"][3], FLOOR_SENS)),
                    log_common01_raw_t600=math.log(max(c01_6, FLOOR)),
                    log_common01_ema_t600=math.log(max(ec01_6, FLOOR)),
                )
                for ck in PART_B_SAVE_CKPTS:
                    if ck == PART_B_DEFAULT_PASSES:
                        continue
                    row_p[f"log_raw_t{ck}"] = math.log(max(ce_raw[ck]["nash_conv"], FLOOR))
                    row_p[f"log_ema_t{ck}"] = math.log(max(ce_ema[ck]["nash_conv"], FLOOR))
                pol_rows.append(row_p)

    full_ps = ps_end.merge(ps_best, on=keys).merge(pd.DataFrame(pol_rows), on=keys)
    order = manifest.sort_values("seed")["game"].tolist()
    pg_all = full_ps.groupby(["game", "game_seed", "arm"], as_index=False).mean(numeric_only=True)
    by_arm = {a: pg_all[pg_all["arm"] == a].set_index("game").loc[order].reset_index() for a in ARM_NAMES}

    contrasts, c_rows = {}, []

    def add_c(key, kind, metric, na, da, ln, ld, add_verdict=False):
        res = paired_log_ratio_ci(ln, ld)
        if add_verdict:
            res["verdict"] = verdict_k(res)
        contrasts[key] = res
        c_rows.append(
            dict(
                key=key, kind=kind, metric=metric, num=na, den=da,
                n=res["n"], ratio=f"{res['ratio']:.8f}",
                ci_lo=f"{res['ci_lo']:.8f}", ci_hi=f"{res['ci_hi']:.8f}",
                wins=res["wins"], p_two_sided=f"{res['p_two_sided']:.8e}",
                verdict=res.get("verdict", ""),
            )
        )
        return res

    # Co-primary: S8_ema_t600 and S8_ce_t3 (passive EMA cond_expl[3] at t=600)
    verdicts_s8_ema_t600 = {}
    verdicts_s8_ce_t3 = {}
    for k_id, na, da in PRIMARY_CONTRASTS:
        r1 = add_c(f"{k_id}_{na}_over_{da}_S8_ema_t600", "primary", "S8_ema_t600", na, da, by_arm[na]["log_ema_t600"].values, by_arm[da]["log_ema_t600"].values, add_verdict=True)
        verdicts_s8_ema_t600[k_id] = r1["verdict"]
        r2 = add_c(f"{k_id}_{na}_over_{da}_S8_ce_t3", "co_primary", "S8_ce_t3", na, da, by_arm[na]["log_ce_t3_ema_t600"].values, by_arm[da]["log_ce_t3_ema_t600"].values, add_verdict=True)
        verdicts_s8_ce_t3[k_id] = r2["verdict"]

    combined_s8_ema_t600 = map_combined_outcome(
        verdicts_s8_ema_t600["K1"], verdicts_s8_ema_t600["K2"],
        verdicts_s8_ema_t600["K3"], verdicts_s8_ema_t600["K4"],
    )
    combined_s8_ce_t3 = map_combined_outcome(
        verdicts_s8_ce_t3["K1"], verdicts_s8_ce_t3["K2"],
        verdicts_s8_ce_t3["K3"], verdicts_s8_ce_t3["K4"],
    )

    # Diagnostics
    for k_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{k_id}_{na}_over_{da}_S8_best_ema_nc", "diagnostic", "S8_best_ema_nc", na, da, by_arm[na]["log_best_ema"].values, by_arm[da]["log_best_ema"].values, add_verdict=True)
        add_c(f"{k_id}_{na}_over_{da}_S8_raw_t600", "diagnostic", "S8_raw_t600", na, da, by_arm[na]["log_raw_t600"].values, by_arm[da]["log_raw_t600"].values)
        add_c(f"{k_id}_{na}_over_{da}_S8_raw_ce_t3", "diagnostic", "S8_raw_ce_t3", na, da, by_arm[na]["log_ce_t3_raw_t600"].values, by_arm[da]["log_ce_t3_raw_t600"].values)
        add_c(f"{k_id}_{na}_over_{da}_S8_common01_ema", "diagnostic", "S8_common01_ema", na, da, by_arm[na]["log_common01_ema_t600"].values, by_arm[da]["log_common01_ema_t600"].values)
        add_c(f"{k_id}_{na}_over_{da}_S8_common01_raw", "diagnostic", "S8_common01_raw", na, da, by_arm[na]["log_common01_raw_t600"].values, by_arm[da]["log_common01_raw_t600"].values)
        add_c(f"{k_id}_{na}_over_{da}_S8_ema_t600_f12", "sensitivity_f12", "S8_ema_t600_f12", na, da, by_arm[na]["log_ema_t600_s12"].values, by_arm[da]["log_ema_t600_s12"].values)
        add_c(f"{k_id}_{na}_over_{da}_S8_ce_t3_f12", "sensitivity_f12", "S8_ce_t3_f12", na, da, by_arm[na]["log_ce_t3_ema_t600_s12"].values, by_arm[da]["log_ce_t3_ema_t600_s12"].values)

    for na, da in SECONDARY_PAIRS:
        add_c(f"{na}_over_{da}_S8_ema_t600", "h2h", "S8_ema_t600", na, da, by_arm[na]["log_ema_t600"].values, by_arm[da]["log_ema_t600"].values)
        add_c(f"{na}_over_{da}_S8_ce_t3", "h2h", "S8_ce_t3", na, da, by_arm[na]["log_ce_t3_ema_t600"].values, by_arm[da]["log_ce_t3_ema_t600"].values)

    for a in ARM_NAMES:
        add_c(f"{a}_ema_over_raw_S8_t600", "ema_vs_raw", "S8_t600", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ema_t600"].values, by_arm[a]["log_raw_t600"].values)
        add_c(f"{a}_ema_over_raw_S8_ce_t3", "ema_vs_raw", "S8_ce_t3", f"{a}(ema)", f"{a}(raw)", by_arm[a]["log_ce_t3_ema_t600"].values, by_arm[a]["log_ce_t3_raw_t600"].values)

    arith_sens = {}
    for k_id, na, da in PRIMARY_CONTRASTS:
        arith_sens[f"{k_id}_S8_ema_t600"] = paired_arith_diff_ci(by_arm[na]["ema_t600"].values, by_arm[da]["ema_t600"].values)
        arith_sens[f"{k_id}_S8_ce_t3"] = paired_arith_diff_ci(by_arm[na]["ce_t3_ema_t600"].values, by_arm[da]["ce_t3_ema_t600"].values)

    arm_summary = {}
    for a in ARM_NAMES:
        sa = by_arm[a]
        arm_summary[a] = dict(
            rate=float(ARM_BY_NAME[a]["rate"]),
            clip=float(ARM_BY_NAME[a]["clip"]),
            brake=float(ARM_BY_NAME[a]["brake"]),
            gm_ema_t600=float(math.exp(sa["log_ema_t600"].mean())),
            gm_raw_t600=float(math.exp(sa["log_raw_t600"].mean())),
            gm_best_ema_nc=float(math.exp(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            gm_ce_t3_ema_t600=float(math.exp(sa["log_ce_t3_ema_t600"].mean())),
            gm_ce_t3_raw_t600=float(math.exp(sa["log_ce_t3_raw_t600"].mean())),
            gm_common01_ema_t600=float(math.exp(sa["log_common01_ema_t600"].mean())),
            gm_common01_raw_t600=float(math.exp(sa["log_common01_raw_t600"].mean())),
            mean_norm_bites=float(sa["norm_bites"].mean()),
            mean_moved20=float(sa["moved20"].mean()),
            traj_gm_ema={
                str(ck): float(math.exp(sa["log_ema_t600" if ck == PART_B_DEFAULT_PASSES else f"log_ema_t{ck}"].mean()))
                for ck in PART_B_SAVE_CKPTS
            },
        )

    cpu_by_arm = raw.groupby(["game", "arm"])["cpu_s_arm"].first().groupby("arm").sum().to_dict()
    summary = dict(
        domain="b",
        n_games=len(manifest),
        passes=PART_B_DEFAULT_PASSES,
        share=PART_B_SHARE,
        games=LOCKED_GAMES,
        avg=LOCKED_AVG,
        avg_from=PART_B_DEFAULT_AVG_FROM,
        cpu_s_by_arm={k: float(v) for k, v in cpu_by_arm.items()},
        cpu_s_total=float(raw.groupby("game")["cpu_s_game"].first().sum()),
        parity=dict(max_t29_err=max_t29_err, max_ema_t29_err=max_ema_t29_err, max_decomp_err=max_decomp_err, max_csv_err=max_csv_err),
        verdicts_S8_ema_t600=verdicts_s8_ema_t600,
        verdicts_S8_ce_t3=verdicts_s8_ce_t3,
        combined_S8_ema_t600=combined_s8_ema_t600,
        combined_S8_ce_t3=combined_s8_ce_t3,
        arm_summary=arm_summary,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
    )
    return manifest, pg_all, c_rows, summary


def cmd_read(args) -> None:
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ma, pga, ca_rows, sa = read_domain_a(Path(args.a_manifest), Path(args.a_dir))
    mb, pgb, cb_rows, sb = read_domain_b(Path(args.b_manifest), Path(args.b_dir))

    # Cross-Family Safety Verdict for hi_lr_brake (K3) on (A5_ema_t1200, S8_ema_t600, S8_ce_t3)
    safety_k3 = map_cross_family_safety(
        sa["verdicts_A5_ema_t1200"]["K3"],
        sb["verdicts_S8_ema_t600"]["K3"],
        sb["verdicts_S8_ce_t3"]["K3"],
    )
    # Also compute for K1 (hi_lr_clip) and K2 (brake_std_lr) for full context
    safety_k1 = map_cross_family_safety(
        sa["verdicts_A5_ema_t1200"]["K1"],
        sb["verdicts_S8_ema_t600"]["K1"],
        sb["verdicts_S8_ce_t3"]["K1"],
    )
    safety_k2 = map_cross_family_safety(
        sa["verdicts_A5_ema_t1200"]["K2"],
        sb["verdicts_S8_ema_t600"]["K2"],
        sb["verdicts_S8_ce_t3"]["K2"],
    )

    ma.to_csv(f"{out_prefix}-a-games.csv", index=False)
    mb.to_csv(f"{out_prefix}-b-games.csv", index=False)

    full = dict(
        topic="T70",
        bands=[BAND_LO, BAND_HI],
        min_wins_helps=MIN_WINS_HELPS,
        max_wins_hurts=MAX_WINS_HURTS,
        floor=FLOOR,
        floor_sens=FLOOR_SENS,
        cpu_s_total=sa["cpu_s_total"] + sb["cpu_s_total"],
        core_hr_total=(sa["cpu_s_total"] + sb["cpu_s_total"]) / 3600.0,
        cross_family_safety_hi_lr_brake=safety_k3,
        cross_family_safety_hi_lr_clip=safety_k1,
        cross_family_safety_brake_std_lr=safety_k2,
        domain_a=sa,
        domain_b=sb,
    )
    atomic_write_text(Path(f"{out_prefix}-summary.json"), json.dumps(full, indent=2))

    print(f"[READ T70] Cross-Family Safety (hi_lr_brake / K3): {safety_k3['verdict']} {tuple(safety_k3['tuple'])}", flush=True)
    print(f"[READ T70] A5_ema_t1200: {sa['combined_A5_ema_t1200']['summary']} | {sa['verdicts_A5_ema_t1200']}", flush=True)
    print(f"[READ T70] S8_ema_t600:  {sb['combined_S8_ema_t600']['summary']} | {sb['verdicts_S8_ema_t600']}", flush=True)
    print(f"[READ T70] S8_ce_t3:     {sb['combined_S8_ce_t3']['summary']} | {sb['verdicts_S8_ce_t3']}", flush=True)
    print(
        f"[READ T70] CPU: domain_a={sa['cpu_s_total']:.2f}s domain_b={sb['cpu_s_total']:.2f}s "
        f"total={full['cpu_s_total']:.2f}s ({full['core_hr_total']:.4f} core-hr)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    p_rd.add_argument("--out-prefix", default=str(RESULTS_DIR / "th70"))

    args = ap.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
