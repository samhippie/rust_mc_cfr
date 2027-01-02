"""Topic T69: 3x Learning Rate x Pass-Start KL Brake (clip=0, brake=4.0)
Under ref_ema99 in 2-Round signal Thin Poker
(signal:seed=<S>:ranks=5:cap=3:suits=1:rounds=2:independent=0).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file. Every arm runs directly via unmodified t94_trainer.learn.
Always restores module globals L.LAMBDA, L.CLIP, L.WIDTH inside try ... finally.

Subcommands:
  - select: compile & validate table: Some(...) signal JSONs via t71_views.prepare (cfr-lab venv)
  - train:  run all 4 arms directly via unmodified t94_trainer.learn (t29-torch venv)
  - read:   independent float64 parity guards, exact leaf-derived nuts fold rate,
            df=7 paired 95% t-CIs, co-primary K1-K4 verdicts on BOTH ema_t1000 and best_ema_nc,
            disjoint 81/81 R1-R6 partition on (K1, K2, K3, K4), structured secondaries,
            and CSV/JSON exports (cfr-lab venv)

CLI:
    python th69_run.py select --mode {trial,main}
    python th69_run.py train  --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th69_run.py read   --runs-dir DIR --main-manifest PATH --trial-manifest PATH --out-prefix PATH
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import os
import re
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

REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/theory/T69")

# Frozen binaries
FROZEN_LAB = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/lab-212e47f+turn.exe")
FROZEN_VIEWS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")

# Game family & shape constants
EXPECTED_NI = 1160
EXPECTED_CHOICE_INFOSETS = 1160
EXPECTED_A = 3
EXPECTED_L = 5580
EXPECTED_RANGE = 2.0
EXPECTED_NUTS_COUNT = 210

# Reserved seed ranges (T69.md)
MAIN_SEED_START = 1252000
MAIN_SEED_MAX = 1252399
MAIN_COUNT = 8
TRIAL_SEED_START = 1252900
TRIAL_SEED_MAX = 1252999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1252801, 1252802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"

# Shared locked ref_ema99 hyperparameters (T69.md + unmodified t94_trainer.py)
LOCKED_WIDTH = 64
LOCKED_PASSES = 1000
LOCKED_GAMES = 256
LOCKED_ALPHA = 0.10
LOCKED_SHARE = 0.05
LOCKED_END = 0.1
LOCKED_NORM = 1.0
LOCKED_REF = "ema"
LOCKED_EVERY = 1
LOCKED_EMA_DECAY = 0.99
LOCKED_AVG = 0.99
LOCKED_AVG_FROM = 200
LOCKED_NOISE = 1
LOCKED_TOUCH = 1
LOCKED_LAMBDA = 0.95

SAVE_CKPTS = (250, 500, 750, 1000)
MIX_CKPTS = (250, 500, 750, 1000)
MIX_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

ARMS = (
    dict(name="base_clip", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.001, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.2, brake=0.0, touch=LOCKED_TOUCH),
    dict(name="hi_lr_clip", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.003, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.2, brake=0.0, touch=LOCKED_TOUCH),
    dict(name="brake_std_lr", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.001, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.0, brake=4.0, touch=LOCKED_TOUCH),
    dict(name="hi_lr_brake", noise=LOCKED_NOISE, games=LOCKED_GAMES, rate=0.003, alpha=LOCKED_ALPHA, ref=LOCKED_REF, every=LOCKED_EVERY, decay=LOCKED_EMA_DECAY, clip=0.0, brake=4.0, touch=LOCKED_TOUCH),
)
ARM_NAMES = tuple(a["name"] for a in ARMS)
ARM_BY_NAME = {a["name"]: a for a in ARMS}

CSV_COLUMNS = [
    "game",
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

MANIFEST_COLUMNS = [
    "role",
    "game",
    "seed",
    "table_seed",
    "generator",
    "json_path",
    "sha256",
    "NI",
    "choice_infosets",
    "A",
    "L",
    "range",
    "value_min",
    "value_max",
    "nc_uniform",
    "nuts_count",
]

FLOOR = 1e-9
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


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def generator_for_seed(seed: int) -> str:
    return f"signal:seed={seed}:ranks=5:cap=3:suits=1:rounds=2:independent=0"


# ==============================================================================
# PART 1: Pre-registered verdicts & disjoint 81/81 R1-R6 partition (pure Python)
# ==============================================================================

def verdict_k(res: dict) -> str:
    if res["ci_hi"] < BAND_LO and res["wins"] >= MIN_WINS_HELPS:
        return "HELPS"
    if res["ci_lo"] > BAND_HI and res["wins"] <= MAX_WINS_HURTS:
        return "HURTS"
    return "UNDECIDED"


def separation_interpretation(v_t1000: str, v_best: str) -> str:
    if v_t1000 == "HELPS" and v_best == "HELPS":
        return "genuinely lowers thin-sampling floor & end error"
    if v_t1000 == "HELPS" and v_best != "HELPS":
        return "prevents late overfit without lowering best-pass floor"
    if v_t1000 != "HELPS" and v_best == "HELPS":
        return "lowers peak floor but still overfits late"
    if v_t1000 == "HURTS" or v_best == "HURTS":
        return "hurts thin-practice performance"
    return "undecided"


def map_combined_outcome(k1: str, k2: str, k3: str, k4: str) -> dict:
    """Exhaustive, mutually exclusive partition (R1-R6) of all 81 4-tuples
    of (K1, K2, K3, K4) in {HELPS, HURTS, UNDECIDED}^4 per T69.md.
    Counts: R1=9, R2=18, R3=9, R4=21, R5=21, R6=3 (sum=81).
    """
    valid = ("HELPS", "HURTS", "UNDECIDED")
    for name, v in (("K1", k1), ("K2", k2), ("K3", k3), ("K4", k4)):
        if v not in valid:
            raise ValueError(f"Invalid verdict for {name}: {v!r}")

    H, X, U = "HELPS", "HURTS", "UNDECIDED"
    if k3 == H and k4 == H:
        row = "R1"
        label = "HI_LR + BRAKE SYNERGISTICALLY WIN UNDER REF_EMA99"
    elif k3 == H and k4 != H:
        row = "R2"
        label = "HI_LR + BRAKE WIN (DRIVEN BY HI_LR OR ADDITIVE)"
    elif k3 != H and (k1 == H or k2 == H) and k1 != X and k2 != X and k3 != X:
        row = "R3"
        label = "SINGLE LEVER WINS"
    elif k3 != H and k1 != H and k2 != H and (k1 == X or k2 == X or k3 == X):
        row = "R4"
        label = "HI_LR / BRAKE HURTS UNDER REF_EMA99"
    elif k3 != H and (k1 == H or k2 == H) and (k1 == X or k2 == X or k3 == X):
        row = "R5"
        label = "MIXED TRADE-OFF"
    elif k1 == U and k2 == U and k3 == U:
        row = "R6"
        label = "UNDECIDED / FLAT UNDER REF_EMA99"
    else:
        raise AssertionError(f"Unhandled 4-tuple {(k1, k2, k3, k4)}")

    return dict(tuple=[k1, k2, k3, k4], row=row, label=label, summary=f"{row}: {label}")


# ==============================================================================
# PART 2: Pure NumPy float64 Game evaluator & exact nuts fold diagnostics
# ==============================================================================

def load_game_np(json_path: str | Path) -> dict:
    import numpy as np

    g = json.loads(Path(json_path).read_text(encoding="utf-8"))
    A = int(g["actions"])
    NI = len(g["player"])
    player = np.asarray(g["player"], dtype=np.int64)
    inputs = np.asarray(g["inputs"], dtype=np.float64)
    legal = np.zeros((NI, A), dtype=bool)
    for i, kinds in enumerate(g["legal"]):
        legal[i, kinds] = True
    chance = np.asarray(g["chance"], dtype=np.float64)
    value = np.asarray(g["value"], dtype=np.float64)
    own = g["own"]
    L = len(value)
    steps = max(len(o) for leaf in own for o in leaf)
    rows = [leaf[p] + [A * NI] * (steps - len(leaf[p])) for p in (0, 1) for leaf in own]
    slots = np.asarray(rows, dtype=np.int64)
    valid = slots < A * NI
    last = [
        np.asarray([leaf[p][-1] if leaf[p] else A * NI for leaf in own], dtype=np.int64)
        for p in (0, 1)
    ]
    before_raw = np.asarray(g["before"], dtype=np.int64)
    before = np.asarray([b if b >= 0 else A * NI for b in before_raw], dtype=np.int64)
    depth = [0] * NI
    for i in range(NI):
        b, d = int(before_raw[i]), 0
        while b >= 0:
            b, d = int(before_raw[b // A]), d + 1
        depth[i] = d
    levels = [np.asarray([i for i in range(NI) if depth[i] == d], dtype=np.int64) for d in range(max(depth) + 1)]
    legal_counts = legal.sum(axis=1)
    choice_mask = legal_counts > 1

    # Exact leaf-derived unbeatable-hand ("nuts") mask (identical to th67_run.py:285-311):
    # For each Round-1 facing-bet choice infoset I (inputs[I, 2] == 1, {0, 1} <= legal[I]),
    # I holds the true nuts iff every showdown leaf reachable via slot I*A + 1 (call, where
    # no subsequent fold occurred) has strictly positive payoff for player[I].
    showdown_by_slot: dict[int, list[int]] = {}
    for ell, leaf in enumerate(own):
        if any((int(sl) % A) == 0 for p in (0, 1) for sl in leaf[p]):
            continue
        for p in (0, 1):
            for sl in leaf[p]:
                showdown_by_slot.setdefault(int(sl), []).append(ell)

    nuts_infosets = []
    for i in range(NI):
        if int(inputs[i, 2]) != 1:
            continue
        if not (bool(legal[i, 0]) and bool(legal[i, 1])):
            continue
        call_slot = i * A + 1
        leaves_ell = showdown_by_slot.get(call_slot, [])
        if not leaves_ell:
            continue
        p = int(player[i])
        pays = value[leaves_ell] if p == 0 else -value[leaves_ell]
        if bool(np.all(pays > 0.0)):
            nuts_infosets.append(i)
    nuts_infosets_arr = np.asarray(nuts_infosets, dtype=np.int64)

    return dict(
        A=A,
        NI=NI,
        L=L,
        steps=steps,
        player=player,
        inputs=inputs,
        legal=legal,
        legal_counts=legal_counts,
        choice_mask=choice_mask,
        chance=chance,
        chance_sum=float(chance.sum()),
        value=value,
        slots=slots,
        valid=valid,
        last=last,
        before=before,
        before_raw=before_raw,
        levels=levels,
        nuts_infosets=nuts_infosets_arr,
        nuts_count=int(len(nuts_infosets_arr)),
    )


def np_plan(gd: dict, policy) -> "np.ndarray":
    import numpy as np

    NI, A = gd["NI"], gd["A"]
    x = np.zeros(NI * A + 1, dtype=np.float64)
    x[-1] = 1.0
    ar = np.arange(A, dtype=np.int64)
    for level in gd["levels"]:
        idx = level[:, None] * A + ar[None, :]
        x[idx] = x[gd["before"][level]][:, None] * policy[level]
    return x


def np_policy_from_plan(gd: dict, plan) -> "np.ndarray":
    import numpy as np

    NI, A = gd["NI"], gd["A"]
    x = plan[:-1].reshape(NI, A)
    total = x.sum(axis=1, keepdims=True)
    uniform = gd["legal"].astype(np.float64) / gd["legal_counts"][:, None]
    return np.where(total > 0.0, x / np.maximum(total, 1e-300), uniform)


def np_nash_conv(gd: dict, policy) -> float:
    """Independent float64 half-NashConv matching t29_learn.Game.nash_conv(policy)."""
    import numpy as np

    NI, A = gd["NI"], gd["A"]
    plan = np_plan(gd, policy)
    total = 0.0
    for p in (0, 1):
        g_arr = np.zeros(NI * A + 1, dtype=np.float64)
        pay = (gd["value"] if p == 0 else -gd["value"]) * gd["chance"] * plan[gd["last"][1 - p]]
        np.add.at(g_arr, gd["last"][p], pay)
        for level in reversed(gd["levels"]):
            mine = level[gd["player"][level] == p]
            if len(mine) == 0:
                continue
            vals = np.where(gd["legal"][mine], g_arr[:-1].reshape(NI, A)[mine], -math.inf).max(axis=1)
            np.add.at(g_arr, gd["before"][mine], vals)
        total += float(g_arr[-1])
    return total / 2.0


def policy_choice_diagnostics(gd: dict, policy) -> dict:
    """Model-free choice-infoset diagnostics + exact nuts fold rate."""
    import numpy as np

    cm = gd["choice_mask"]
    leg_c = gd["legal"][cm]
    pol_c = policy[cm]
    legal_vals = pol_c[leg_c]
    low_mass_1e3 = float(np.mean(legal_vals < 1e-3))

    p_safe = np.where(leg_c & (pol_c > 0.0), pol_c, 1.0)
    ent = -np.sum(np.where(leg_c & (pol_c > 0.0), pol_c * np.log(p_safe), 0.0), axis=1)
    entropy_choice = float(np.mean(ent))

    nuts_idx = gd["nuts_infosets"]
    assert len(nuts_idx) == EXPECTED_NUTS_COUNT, f"Expected nuts_count={EXPECTED_NUTS_COUNT}, got {len(nuts_idx)}"
    nuts_fold_probs = policy[nuts_idx, 0]
    nuts_fold_mean = float(np.mean(nuts_fold_probs))
    nuts_fold_gt05 = float(np.mean(nuts_fold_probs > 0.05))
    return dict(
        low_mass_1e3=low_mass_1e3,
        entropy_choice=entropy_choice,
        nuts_fold_mean=nuts_fold_mean,
        nuts_fold_gt05=nuts_fold_gt05,
    )


# ==============================================================================
# PART 3: Game selection & strict freshness verification (cfr-lab venv)
# ==============================================================================

def _scan_prior_seeds_for_range(lo: int, hi: int) -> set[int]:
    """Scan all prior results/*.csv for any integer seed in [lo, hi]."""
    found: set[int] = set()
    pat = re.compile(r"\b(1252\d{3})\b")
    for p in sorted(RESULTS_DIR.glob("*.csv")):
        if p.name.startswith("th69-"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in pat.findall(text):
            v = int(m)
            if lo <= v <= hi:
                found.add(v)
    return found


def _extract_table_seed(rules: str) -> str:
    m = re.search(r"table:\s*Some\(([^)]*)\)", rules)
    if not m:
        return ""
    inner = m.group(1).strip()
    m_seed = re.search(r"(\d+)", inner)
    return m_seed.group(1) if m_seed else inner


def cmd_select(args) -> None:
    import numpy as np
    import t71_core as C
    import t71_views

    assert Path(C.LAB) == FROZEN_LAB, f"Expected frozen LAB {FROZEN_LAB}, got {C.LAB}"
    assert Path(C.VIEWS) == FROZEN_VIEWS, f"Expected frozen VIEWS {FROZEN_VIEWS}, got {C.VIEWS}"
    assert FROZEN_LAB.exists(), f"Missing {FROZEN_LAB}"
    assert FROZEN_VIEWS.exists(), f"Missing {FROZEN_VIEWS}"

    if args.mode == "trial":
        out_dir = Path(args.out or DEFAULT_TRIAL_DIR)
        manifest_path = Path(args.manifest or DEFAULT_TRIAL_MANIFEST)
        seed_lo, seed_hi, count = TRIAL_SEED_START, TRIAL_SEED_MAX, TRIAL_COUNT
        existing_shas: set[str] = set()
        existing_seeds: set[int] = set()
    elif args.mode == "main":
        out_dir = Path(args.out or DEFAULT_MAIN_DIR)
        manifest_path = Path(args.manifest or DEFAULT_MAIN_MANIFEST)
        seed_lo, seed_hi, count = MAIN_SEED_START, MAIN_SEED_MAX, MAIN_COUNT
        trial_mf = Path(args.trial_manifest or DEFAULT_TRIAL_MANIFEST)
        if not trial_mf.exists():
            raise FileNotFoundError(f"Main selection requires trial manifest {trial_mf}")
        with open(trial_mf, encoding="utf-8") as f:
            t_rows = list(csv.DictReader(f))
        existing_shas = {r["sha256"] for r in t_rows}
        existing_seeds = {int(r["seed"]) for r in t_rows}
    else:
        raise ValueError(args.mode)

    prior_hits = _scan_prior_seeds_for_range(seed_lo, seed_hi)
    if prior_hits:
        print(f"[SELECT {args.mode}] note: skipping prior CSV hits in range: {sorted(prior_hits)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict] = []
    seen_shas = set(existing_shas)
    seen_seeds = set(existing_seeds) | prior_hits
    skipped_no_table = 0
    rejected = 0

    for seed in range(seed_lo, seed_hi + 1):
        if len(accepted) >= count:
            break
        if seed in seen_seeds:
            continue
        gen = generator_for_seed(seed)
        rules, _rows = t71_views.states(gen, exe=FROZEN_VIEWS)
        if "table: Some(" not in rules:
            skipped_no_table += 1
            continue
        table_seed = _extract_table_seed(rules)

        name = f"sig_{args.mode}_{seed}"
        json_path = out_dir / f"{name}.json"
        t71_views.prepare(gen, str(json_path), exe=FROZEN_VIEWS)

        gd = load_game_np(json_path)
        ni = gd["NI"]
        choice_ni = int(gd["choice_mask"].sum())
        a_cnt = gd["A"]
        l_cnt = gd["L"]
        v_min = float(gd["value"].min())
        v_max = float(gd["value"].max())
        v_range = v_max - v_min
        uniform = gd["legal"].astype(np.float64) / gd["legal_counts"][:, None]
        nc_unif = float(np_nash_conv(gd, uniform))
        nuts_count = gd["nuts_count"]
        sha = sha256_file(json_path)

        assert ni == EXPECTED_NI, f"{gen}: NI={ni} != {EXPECTED_NI}"
        assert choice_ni == EXPECTED_CHOICE_INFOSETS, f"{gen}: choice={choice_ni} != {EXPECTED_CHOICE_INFOSETS}"
        assert a_cnt == EXPECTED_A, f"{gen}: A={a_cnt} != {EXPECTED_A}"
        assert l_cnt == EXPECTED_L, f"{gen}: L={l_cnt} != {EXPECTED_L}"
        assert abs(v_range - EXPECTED_RANGE) < 1e-6, f"{gen}: range={v_range} != {EXPECTED_RANGE}"
        assert nuts_count == EXPECTED_NUTS_COUNT, f"{gen}: nuts_count={nuts_count} != {EXPECTED_NUTS_COUNT}"

        if nc_unif <= 0.05 or sha in seen_shas:
            rejected += 1
            json_path.unlink(missing_ok=True)
            continue

        seen_shas.add(sha)
        seen_seeds.add(seed)
        accepted.append(
            dict(
                role=args.mode,
                game=name,
                seed=seed,
                table_seed=table_seed,
                generator=gen,
                json_path=str(json_path).replace("\\", "/"),
                sha256=sha,
                NI=ni,
                choice_infosets=choice_ni,
                A=a_cnt,
                L=l_cnt,
                range=f"{v_range:.12f}",
                value_min=f"{v_min:.12f}",
                value_max=f"{v_max:.12f}",
                nc_uniform=f"{nc_unif:.12f}",
                nuts_count=nuts_count,
            )
        )
        print(
            f"  [ACCEPT {args.mode}] {name} | seed={seed} | table={table_seed} | "
            f"nc_unif={nc_unif:.6f} | nuts={nuts_count} | sha={sha[:12]}",
            flush=True,
        )

    assert len(accepted) == count, f"Only accepted {len(accepted)}/{count} games in [{seed_lo}, {seed_hi}] (skipped_no_table={skipped_no_table})"
    assert len({r["sha256"] for r in accepted}) == count, "Duplicate SHA-256 within accepted games!"
    write_csv(manifest_path, accepted, MANIFEST_COLUMNS)
    print(
        f"[SELECT {args.mode}] DONE n={len(accepted)} skipped_no_table={skipped_no_table} rejected={rejected} prior_hits={len(prior_hits)} -> {manifest_path}",
        flush=True,
    )


# ==============================================================================
# PART 4: Training runner (t29-torch venv; unmodified t94_trainer.learn)
# ==============================================================================

def make_arm_options(
    arm: dict,
    share: float = LOCKED_SHARE,
    avg: float = LOCKED_AVG,
    avg_from: int = LOCKED_AVG_FROM,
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


def run_arm_native(
    json_path: str | Path,
    arm: dict,
    seeds: list[int],
    passes: int = LOCKED_PASSES,
    share: float = LOCKED_SHARE,
    avg: float = LOCKED_AVG,
    avg_from: int = LOCKED_AVG_FROM,
    keep_at: tuple[int, ...] | set[int] = SAVE_CKPTS,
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


def run_one_game(meta: dict, out_dir: str | Path, passes: int, seeds: list[int], force: bool = False) -> float:
    import torch
    import t29_learn as L

    torch.set_num_threads(1)

    name = meta["game"]
    game_seed = int(meta["seed"])
    json_path = meta["json_path"]
    out_dir_p = Path(out_dir)
    out_csv = out_dir_p / f"{name}.csv"
    out_pol = out_dir_p / f"{name}_policies.json"
    if out_csv.exists() and out_pol.exists() and not force:
        print(f"[SKIP] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_start = time.process_time()
    avg_from = LOCKED_AVG_FROM

    game_eval = L.Game(json_path)
    assert game_eval.NI == EXPECTED_NI
    assert game_eval.A == EXPECTED_A
    assert game_eval.L == EXPECTED_L

    saved_policies = dict(
        game=name,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        share=LOCKED_SHARE,
        end=LOCKED_END,
        norm=LOCKED_NORM,
        ref=LOCKED_REF,
        every=LOCKED_EVERY,
        decay=LOCKED_EMA_DECAY,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        touch=LOCKED_TOUCH,
        save_ckpts=list(SAVE_CKPTS),
        mix_ckpts=list(MIX_CKPTS),
        mix_weights=list(MIX_WEIGHTS),
        seeds=list(seeds),
        cpu_s_arms={},
        cpu_s_game=0.0,
        arms={},
    )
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
            share=LOCKED_SHARE,
            avg=LOCKED_AVG,
            avg_from=avg_from,
            keep_at=SAVE_CKPTS,
            end=LOCKED_END,
        )
        cpu_s_arm = time.process_time() - t0
        saved_policies["cpu_s_arms"][arm_name] = round(cpu_s_arm, 4)

        arm_entry = {}
        for idx_s, s in enumerate(seeds):
            ckpts_pol, ema_ckpts_pol = {}, {}
            t29_ckpt_nc, t29_ema_ckpt_nc = {}, {}
            plans_for_mix, ema_plans_for_mix = [], []
            for ck in SAVE_CKPTS:
                if ck > passes:
                    continue
                pol_raw = keep_nat[ck][idx_s].detach().cpu().double()
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))

                epol_raw = kavg_nat[ck][idx_s].detach().cpu().double()
                epol_t = epol_raw / epol_raw.sum(1, keepdim=True)
                ema_ckpts_pol[str(ck)] = epol_t.tolist()
                t29_ema_ckpt_nc[str(ck)] = float(game_eval.nash_conv(epol_t))

                if ck in MIX_CKPTS:
                    plans_for_mix.append(game_eval.plan(pol_t))
                    ema_plans_for_mix.append(game_eval.plan(epol_t))

            t29_mix_nc = None
            t29_ema_mix_nc = None
            if len(plans_for_mix) == len(MIX_CKPTS):
                t29_mix_nc = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(plans_for_mix, MIX_WEIGHTS))))
                t29_ema_mix_nc = float(game_eval.nash_conv(game_eval.policy(weighted_plan_mix(ema_plans_for_mix, MIX_WEIGHTS))))

            arm_entry[str(s)] = dict(
                ckpts=ckpts_pol,
                ema_ckpts=ema_ckpts_pol,
                t29_ckpt_nc=t29_ckpt_nc,
                t29_ema_ckpt_nc=t29_ema_ckpt_nc,
                t29_mix_nc=t29_mix_nc,
                t29_ema_mix_nc=t29_ema_mix_nc,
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

        # Check all losses / levels are strictly finite
        n_nonfinite = sum(
            1 for r in norm_rows
            if not math.isfinite(r["level"]) or (r["ema_level"] is not None and not math.isfinite(r["ema_level"]))
        )
        assert n_nonfinite == 0, f"{name} {arm_name}: found {n_nonfinite} non-finite levels!"

        end_rows = [r for r in norm_rows if r["t"] == passes]
        raw_end = math.exp(sum(math.log(max(r["level"], FLOOR)) for r in end_rows) / len(end_rows))
        ema_end = (
            math.exp(sum(math.log(max(r["ema_level"], FLOOR)) for r in end_rows) / len(end_rows))
            if all(r["ema_level"] is not None for r in end_rows)
            else math.nan
        )
        best_vals = []
        for s in seeds:
            sr = [r["ema_level"] for r in norm_rows if r["train_seed"] == s and r["t"] >= 200 and r["ema_level"] is not None]
            if sr:
                best_vals.append(min(sr))
        best_ema = (
            math.exp(sum(math.log(max(v, FLOOR)) for v in best_vals) / len(best_vals))
            if len(best_vals) == len(seeds)
            else math.nan
        )
        print(
            f"  [T69] {name} | {arm_name:12s} | lr={arm['rate']:.4f} c={arm['clip']:.1f} b={arm['brake']:.1f} | "
            f"t{passes} raw={raw_end:.4e} ema={ema_end:.4e} best_ema={best_ema:.4e} | cpu={cpu_s_arm:.2f}s",
            flush=True,
        )
        arm_results.append((arm, norm_rows, cpu_s_arm))

    cpu_s_game = time.process_time() - t_start
    saved_policies["cpu_s_game"] = round(cpu_s_game, 4)

    for arm, norm_rows, cpu_s_arm in arm_results:
        arm_name = arm["name"]
        for row in norm_rows:
            all_csv_rows.append(
                dict(
                    game=name,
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
                    share=LOCKED_SHARE,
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
            )

    write_csv(out_csv, all_csv_rows, CSV_COLUMNS)
    atomic_write_text(out_pol, json.dumps(saved_policies))
    print(f"[DONE] {name}: total_cpu={cpu_s_game:.2f}s -> {out_csv.name} + {out_pol.name}", flush=True)
    return cpu_s_game


def _worker_run_one_game(args_tuple):
    meta, out_dir_str, passes, seeds, force = args_tuple
    return run_one_game(meta, out_dir_str, passes=passes, seeds=seeds, force=force)


def cmd_train(args) -> None:
    passes = int(args.passes)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else list(DEFAULT_TRAIN_SEEDS)
    with open(args.manifest, encoding="utf-8") as f:
        games = list(csv.DictReader(f))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(args.workers))

    print(
        f"th69_run train: {len(games)} games, workers={workers}, passes={passes}, "
        f"ref={LOCKED_REF}, decay={LOCKED_EMA_DECAY}, every={LOCKED_EVERY}, "
        f"games={LOCKED_GAMES}, alpha={LOCKED_ALPHA}, share={LOCKED_SHARE}, end={LOCKED_END}, "
        f"touch={LOCKED_TOUCH}, norm={LOCKED_NORM}, avg={LOCKED_AVG}, avg_from={LOCKED_AVG_FROM}, "
        f"lam={LOCKED_LAMBDA}, seeds={seeds}, arms={list(ARM_NAMES)}",
        flush=True,
    )
    t_wall0 = time.perf_counter()
    if workers > 1 and len(games) > 1:
        tasks = [(meta, str(out_dir), passes, seeds, args.force) for meta in games]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            cpu_list = list(ex.map(_worker_run_one_game, tasks))
        total_cpu = sum(cpu_list)
    else:
        total_cpu = 0.0
        for meta in games:
            total_cpu += run_one_game(meta, out_dir, passes=passes, seeds=seeds, force=args.force)
    wall_s = time.perf_counter() - t_wall0
    print(f"[ALL DONE] n={len(games)} workers={workers} sum_core_s={total_cpu:.2f}s wall_s={wall_s:.2f}s proj_8_core_hr={total_cpu * 8.0 / max(1, len(games)) / 3600.0:.4f}", flush=True)


# ==============================================================================
# PART 5: Statistical reader & exporter (cfr-lab venv)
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


def cmd_read(args) -> None:
    import numpy as np
    import pandas as pd

    runs_dir = Path(args.runs_dir)
    main_mf = pd.read_csv(args.main_manifest)
    trial_mf = pd.read_csv(args.trial_manifest)
    games_df = pd.concat([main_mf, trial_mf], ignore_index=True)

    assert len(main_mf) == MAIN_COUNT, f"Expected {MAIN_COUNT} main games, got {len(main_mf)}"
    assert len(trial_mf) == TRIAL_COUNT, f"Expected {TRIAL_COUNT} trial game, got {len(trial_mf)}"
    assert games_df["sha256"].nunique() == len(games_df), "Duplicate SHA-256 across main+trial!"

    raw = pd.concat([pd.read_csv(runs_dir / f"{r.game}.csv") for r in main_mf.itertuples()], ignore_index=True)
    assert sorted(raw["passes"].unique().tolist()) == [LOCKED_PASSES]
    raw["level_num"] = raw["level"].astype(float)
    raw["ema_num"] = pd.to_numeric(raw["ema_level"], errors="coerce")
    raw["log_level"] = np.log(np.maximum(raw["level_num"], FLOOR))
    raw["log_level_f12"] = np.log(np.maximum(raw["level_num"], FLOOR_SENS))
    raw["log_ema_level"] = np.log(np.maximum(raw["ema_num"], FLOOR))
    raw["log_ema_level_f12"] = np.log(np.maximum(raw["ema_num"], FLOOR_SENS))

    keys = ["game", "game_seed", "arm", "train_seed"]

    # Best-pass trajectory metric: min_{t >= 200} ema_nc(t) and argmin t
    sub_ge200 = raw[(raw["t"] >= 200) & raw["ema_num"].notna()].copy()
    best_idx = sub_ge200.groupby(keys)["ema_num"].idxmin()
    ps_best = sub_ge200.loc[best_idx, keys + ["t", "ema_num", "log_ema_level", "log_ema_level_f12"]].rename(
        columns={
            "t": "argmin_t_ema",
            "ema_num": "best_ema_nc",
            "log_ema_level": "log_best_ema",
            "log_ema_level_f12": "log_best_ema_f12",
        }
    )

    # Final-pass (t=1000) stats
    ps_end = raw[raw["t"] == LOCKED_PASSES].groupby(keys, as_index=False).agg(
        raw_t1000=("level_num", "first"),
        ema_t1000=("ema_num", "first"),
        log_raw_t1000=("log_level", "first"),
        log_raw_t1000_f12=("log_level_f12", "first"),
        log_ema_t1000=("log_ema_level", "first"),
        log_ema_t1000_f12=("log_ema_level_f12", "first"),
        spread_t1000=("spread", "first"),
        norm_bites=("norm_bites", "first"),
        moved20=("moved20", "first"),
        cpu_s_arm=("cpu_s_arm", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    csv_lookup = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): (float(r.level_num), float(r.ema_num))
        for r in raw.itertuples()
        if int(r.t) in SAVE_CKPTS
    }
    pol_rows = []
    max_t29_err = max_ema_t29_err = max_mix_err = max_ema_mix_err = max_csv_err = 0.0

    for mr in main_mf.itertuples():
        g_name = str(mr.game)
        g_seed = int(mr.seed)
        gd = load_game_np(str(mr.json_path))
        assert gd["nuts_count"] == EXPECTED_NUTS_COUNT
        payload = json.loads((runs_dir / f"{g_name}_policies.json").read_text(encoding="utf-8"))
        for arm in ARM_NAMES:
            for s_str, entry in payload["arms"][arm]["seeds"].items():
                t_seed = int(s_str)
                ck_pol, eck_pol, ck_nc, eck_nc = {}, {}, {}, {}
                plans_mix, eplans_mix = [], []
                for ck in SAVE_CKPTS:
                    pol = np.asarray(entry["ckpts"][str(ck)], dtype=np.float64)
                    epol = np.asarray(entry["ema_ckpts"][str(ck)], dtype=np.float64)
                    pol = pol / pol.sum(axis=1, keepdims=True)
                    epol = epol / epol.sum(axis=1, keepdims=True)
                    nc = float(np_nash_conv(gd, pol))
                    enc = float(np_nash_conv(gd, epol))
                    e1 = abs(nc - float(entry["t29_ckpt_nc"][str(ck)]))
                    e2 = abs(enc - float(entry["t29_ema_ckpt_nc"][str(ck)]))
                    max_t29_err = max(max_t29_err, e1)
                    max_ema_t29_err = max(max_ema_t29_err, e2)
                    assert e1 <= 1e-12 and e2 <= 1e-12, f"t29 parity err {g_name} {arm} s={t_seed} ck={ck}: {e1}, {e2}"
                    if (g_name, arm, t_seed, ck) in csv_lookup:
                        cl, ecl = csv_lookup[(g_name, arm, t_seed, ck)]
                        max_csv_err = max(max_csv_err, abs(nc - cl), abs(enc - ecl))
                        assert abs(nc - cl) <= 1e-6 and abs(enc - ecl) <= 1e-6
                    ck_pol[ck], eck_pol[ck], ck_nc[ck], eck_nc[ck] = pol, epol, nc, enc
                    if ck in MIX_CKPTS:
                        plans_mix.append(np_plan(gd, pol))
                        eplans_mix.append(np_plan(gd, epol))

                mix_plan = sum(w * p for w, p in zip(MIX_WEIGHTS, plans_mix))
                emix_plan = sum(w * p for w, p in zip(MIX_WEIGHTS, eplans_mix))
                mix_pol = np_policy_from_plan(gd, mix_plan)
                emix_pol = np_policy_from_plan(gd, emix_plan)
                mnc = float(np_nash_conv(gd, mix_pol))
                emnc = float(np_nash_conv(gd, emix_pol))
                max_mix_err = max(max_mix_err, abs(mnc - float(entry["t29_mix_nc"])))
                max_ema_mix_err = max(max_ema_mix_err, abs(emnc - float(entry["t29_ema_mix_nc"])))
                assert max_mix_err <= 1e-12 and max_ema_mix_err <= 1e-12

                d_raw_1000 = policy_choice_diagnostics(gd, ck_pol[1000])
                d_ema_1000 = policy_choice_diagnostics(gd, eck_pol[1000])
                d_ema_mix = policy_choice_diagnostics(gd, emix_pol)

                row_p = dict(
                    game=g_name,
                    game_seed=g_seed,
                    arm=arm,
                    train_seed=t_seed,
                    log_mix=math.log(max(mnc, FLOOR)),
                    log_ema_mix=math.log(max(emnc, FLOOR)),
                    low_mass_1e3_raw_t1000=d_raw_1000["low_mass_1e3"],
                    low_mass_1e3_ema_t1000=d_ema_1000["low_mass_1e3"],
                    low_mass_1e3_ema_mix=d_ema_mix["low_mass_1e3"],
                    entropy_raw_t1000=d_raw_1000["entropy_choice"],
                    entropy_ema_t1000=d_ema_1000["entropy_choice"],
                    entropy_ema_mix=d_ema_mix["entropy_choice"],
                    nuts_fold_mean_raw_t1000=d_raw_1000["nuts_fold_mean"],
                    nuts_fold_gt05_raw_t1000=d_raw_1000["nuts_fold_gt05"],
                    nuts_fold_mean_ema_t1000=d_ema_1000["nuts_fold_mean"],
                    nuts_fold_gt05_ema_t1000=d_ema_1000["nuts_fold_gt05"],
                    nuts_fold_mean_ema_mix=d_ema_mix["nuts_fold_mean"],
                    nuts_fold_gt05_ema_mix=d_ema_mix["nuts_fold_gt05"],
                )
                for ck in SAVE_CKPTS:
                    if ck == LOCKED_PASSES:
                        continue
                    row_p[f"log_raw_t{ck}"] = math.log(max(ck_nc[ck], FLOOR))
                    row_p[f"log_ema_t{ck}"] = math.log(max(eck_nc[ck], FLOOR))
                pol_rows.append(row_p)

    pol_df = pd.DataFrame(pol_rows)
    per_seed = ps_end.merge(ps_best, on=keys).merge(pol_df, on=keys)

    agg_cols = [
        "raw_t1000", "ema_t1000", "best_ema_nc", "argmin_t_ema",
        "log_raw_t1000", "log_raw_t1000_f12", "log_ema_t1000", "log_ema_t1000_f12",
        "log_best_ema", "log_best_ema_f12", "log_mix", "log_ema_mix",
        "low_mass_1e3_raw_t1000", "low_mass_1e3_ema_t1000", "low_mass_1e3_ema_mix",
        "entropy_raw_t1000", "entropy_ema_t1000", "entropy_ema_mix",
        "nuts_fold_mean_raw_t1000", "nuts_fold_gt05_raw_t1000",
        "nuts_fold_mean_ema_t1000", "nuts_fold_gt05_ema_t1000",
        "nuts_fold_mean_ema_mix", "nuts_fold_gt05_ema_mix",
        "spread_t1000", "norm_bites", "moved20",
    ] + [f"log_raw_t{ck}" for ck in SAVE_CKPTS if ck != LOCKED_PASSES] + [f"log_ema_t{ck}" for ck in SAVE_CKPTS if ck != LOCKED_PASSES]

    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    order = main_mf.sort_values("seed")["game"].tolist()

    def piv(col: str):
        return per_game.pivot(index="game", columns="arm", values=col).loc[order]

    summary_rows: list[dict] = []
    contrasts: dict[str, dict] = {}

    def add_c(key: str, kind: str, metric: str, na: str, da: str, ln, ld, add_verdict: bool = False) -> dict:
        res = paired_log_ratio_ci(ln, ld)
        if add_verdict:
            res["verdict"] = verdict_k(res)
        contrasts[key] = res
        summary_rows.append(
            dict(
                key=key,
                kind=kind,
                metric=metric,
                num=na,
                den=da,
                n=res["n"],
                ratio=f"{res['ratio']:.8f}",
                ci_lo=f"{res['ci_lo']:.8f}",
                ci_hi=f"{res['ci_hi']:.8f}",
                wins=res["wins"],
                p_two_sided=f"{res['p_two_sided']:.8e}",
                verdict=res.get("verdict", ""),
            )
        )
        return res

    # Co-primary K1-K4 on BOTH ema_t1000 and best_ema_nc
    verdicts_ema_t1000 = {}
    verdicts_best_ema_nc = {}
    p_ema = piv("log_ema_t1000")
    p_best = piv("log_best_ema")
    for k_id, na, da in PRIMARY_CONTRASTS:
        r1 = add_c(f"{k_id}_{na}_over_{da}_ema_t1000", "co_primary", "ema_t1000", na, da, p_ema[na].values, p_ema[da].values, add_verdict=True)
        verdicts_ema_t1000[k_id] = r1["verdict"]
        r2 = add_c(f"{k_id}_{na}_over_{da}_best_ema_nc", "co_primary", "best_ema_nc", na, da, p_best[na].values, p_best[da].values, add_verdict=True)
        verdicts_best_ema_nc[k_id] = r2["verdict"]

    combined_ema_t1000 = map_combined_outcome(
        verdicts_ema_t1000["K1"], verdicts_ema_t1000["K2"], verdicts_ema_t1000["K3"], verdicts_ema_t1000["K4"]
    )
    combined_best_ema_nc = map_combined_outcome(
        verdicts_best_ema_nc["K1"], verdicts_best_ema_nc["K2"], verdicts_best_ema_nc["K3"], verdicts_best_ema_nc["K4"]
    )
    separation = {
        k_id: separation_interpretation(verdicts_ema_t1000[k_id], verdicts_best_ema_nc[k_id])
        for k_id in PRIMARY_IDS
    }

    # Raw final-pass (t=1,000) K1-K4
    p_raw = piv("log_raw_t1000")
    for k_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{k_id}_{na}_over_{da}_raw_t1000", "secondary", "raw_t1000", na, da, p_raw[na].values, p_raw[da].values)

    # Head-to-head secondaries
    for na, da in SECONDARY_PAIRS:
        add_c(f"{na}_over_{da}_ema_t1000", "secondary_h2h", "ema_t1000", na, da, p_ema[na].values, p_ema[da].values)
        add_c(f"{na}_over_{da}_best_ema_nc", "secondary_h2h", "best_ema_nc", na, da, p_best[na].values, p_best[da].values)
        add_c(f"{na}_over_{da}_raw_t1000", "secondary_h2h", "raw_t1000", na, da, p_raw[na].values, p_raw[da].values)

    # ema / raw gain per arm
    for arm in ARM_NAMES:
        add_c(f"{arm}_ema_over_raw_t1000", "ema_vs_raw", "t1000", f"{arm}(ema)", f"{arm}(raw)", p_ema[arm].values, p_raw[arm].values)

    # 4-ckpt plan mix {250, 500, 750, 1000}
    p_mix = piv("log_mix")
    p_emix = piv("log_ema_mix")
    for k_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{k_id}_{na}_over_{da}_ema_mix", "plan_mix", "ema_mix", na, da, p_emix[na].values, p_emix[da].values)
        add_c(f"{k_id}_{na}_over_{da}_raw_mix", "plan_mix", "raw_mix", na, da, p_mix[na].values, p_mix[da].values)
    for na, da in SECONDARY_PAIRS:
        add_c(f"{na}_over_{da}_ema_mix", "plan_mix_h2h", "ema_mix", na, da, p_emix[na].values, p_emix[da].values)

    # Checkpoint trajectory K1-K4
    for ck in SAVE_CKPTS:
        if ck == LOCKED_PASSES:
            continue
        p_e_ck = piv(f"log_ema_t{ck}")
        for k_id, na, da in PRIMARY_CONTRASTS:
            add_c(f"{k_id}_{na}_over_{da}_ema_t{ck}", "trajectory", f"ema_t{ck}", na, da, p_e_ck[na].values, p_e_ck[da].values)

    # FLOOR=1e-12 sensitivity
    p_ema_f12 = piv("log_ema_t1000_f12")
    p_best_f12 = piv("log_best_ema_f12")
    for k_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{k_id}_{na}_over_{da}_ema_t1000_f12", "sensitivity_f12", "ema_t1000_f12", na, da, p_ema_f12[na].values, p_ema_f12[da].values)
        add_c(f"{k_id}_{na}_over_{da}_best_ema_nc_f12", "sensitivity_f12", "best_ema_nc_f12", na, da, p_best_f12[na].values, p_best_f12[da].values)

    # Arithmetic sensitivity
    p_ar_ema = piv("ema_t1000")
    p_ar_raw = piv("raw_t1000")
    p_ar_best = piv("best_ema_nc")
    arith_sens = {}
    for k_id, na, da in PRIMARY_CONTRASTS:
        arith_sens[f"{k_id}_ema_t1000"] = paired_arith_diff_ci(p_ar_ema[na].values, p_ar_ema[da].values)
        arith_sens[f"{k_id}_best_ema_nc"] = paired_arith_diff_ci(p_ar_best[na].values, p_ar_best[da].values)
        arith_sens[f"{k_id}_raw_t1000"] = paired_arith_diff_ci(p_ar_raw[na].values, p_ar_raw[da].values)

    # Arm-level summaries
    arm_summary = {}
    for a in ARM_NAMES:
        sa = per_game[per_game["arm"] == a]
        arm_summary[a] = dict(
            noise=int(ARM_BY_NAME[a]["noise"]),
            touch=int(ARM_BY_NAME[a]["touch"]),
            games=int(ARM_BY_NAME[a]["games"]),
            rate=float(ARM_BY_NAME[a]["rate"]),
            alpha=float(ARM_BY_NAME[a]["alpha"]),
            ref=ARM_BY_NAME[a]["ref"],
            every=int(ARM_BY_NAME[a]["every"]),
            decay=float(ARM_BY_NAME[a]["decay"]),
            clip=float(ARM_BY_NAME[a]["clip"]),
            brake=float(ARM_BY_NAME[a]["brake"]),
            gm_ema_t1000=float(math.exp(sa["log_ema_t1000"].mean())),
            gm_raw_t1000=float(math.exp(sa["log_raw_t1000"].mean())),
            gm_best_ema_nc=float(math.exp(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            gm_ema_mix=float(math.exp(sa["log_ema_mix"].mean())),
            gm_raw_mix=float(math.exp(sa["log_mix"].mean())),
            mean_low_mass_1e3_raw_t1000=float(sa["low_mass_1e3_raw_t1000"].mean()),
            mean_low_mass_1e3_ema_t1000=float(sa["low_mass_1e3_ema_t1000"].mean()),
            mean_low_mass_1e3_ema_mix=float(sa["low_mass_1e3_ema_mix"].mean()),
            mean_entropy_raw_t1000=float(sa["entropy_raw_t1000"].mean()),
            mean_entropy_ema_t1000=float(sa["entropy_ema_t1000"].mean()),
            mean_entropy_ema_mix=float(sa["entropy_ema_mix"].mean()),
            mean_nuts_fold_mean_raw_t1000=float(sa["nuts_fold_mean_raw_t1000"].mean()),
            mean_nuts_fold_gt05_raw_t1000=float(sa["nuts_fold_gt05_raw_t1000"].mean()),
            mean_nuts_fold_mean_ema_t1000=float(sa["nuts_fold_mean_ema_t1000"].mean()),
            mean_nuts_fold_gt05_ema_t1000=float(sa["nuts_fold_gt05_ema_t1000"].mean()),
            mean_nuts_fold_mean_ema_mix=float(sa["nuts_fold_mean_ema_mix"].mean()),
            mean_nuts_fold_gt05_ema_mix=float(sa["nuts_fold_gt05_ema_mix"].mean()),
            mean_spread_t1000=float(sa["spread_t1000"].mean()),
            mean_norm_bites=float(sa["norm_bites"].mean()),
            mean_moved20=float(sa["moved20"].mean()),
            traj_gm_ema={str(ck): float(math.exp(sa[f"log_ema_t{ck}"].mean())) for ck in SAVE_CKPTS},
            traj_gm_raw={str(ck): float(math.exp(sa[f"log_raw_t{ck}"].mean())) for ck in SAVE_CKPTS},
        )

    cpu_by_arm = raw.groupby(["game", "arm"])["cpu_s_arm"].first().groupby("arm").sum().to_dict()
    cpu_summary = dict(
        cpu_s_by_arm={k: float(v) for k, v in cpu_by_arm.items()},
        cpu_s_game=float(raw.groupby("game")["cpu_s_game"].first().sum()),
    )

    per_game_ratios = []
    for g in order:
        rec = dict(game=g)
        for k_id, na, da in PRIMARY_CONTRASTS:
            rec[f"{k_id}_ema_t1000"] = float(math.exp(p_ema.loc[g, na] - p_ema.loc[g, da]))
            rec[f"{k_id}_best_ema_nc"] = float(math.exp(p_best.loc[g, na] - p_best.loc[g, da]))
            rec[f"{k_id}_raw_t1000"] = float(math.exp(p_raw.loc[g, na] - p_raw.loc[g, da]))
        for na, da in SECONDARY_PAIRS:
            rec[f"{na}_over_{da}_ema_t1000"] = float(math.exp(p_ema.loc[g, na] - p_ema.loc[g, da]))
            rec[f"{na}_over_{da}_best_ema_nc"] = float(math.exp(p_best.loc[g, na] - p_best.loc[g, da]))
        per_game_ratios.append(rec)

    summary = dict(
        topic="T69",
        family="signal:seed=<S>:ranks=5:cap=3:suits=1:rounds=2:independent=0 (table: Some(...))",
        n_main_games=len(main_mf),
        passes=LOCKED_PASSES,
        games=LOCKED_GAMES,
        ref=LOCKED_REF,
        every=LOCKED_EVERY,
        decay=LOCKED_EMA_DECAY,
        alpha=LOCKED_ALPHA,
        share=LOCKED_SHARE,
        end=LOCKED_END,
        norm=LOCKED_NORM,
        touch=LOCKED_TOUCH,
        avg=LOCKED_AVG,
        avg_from=LOCKED_AVG_FROM,
        lam=LOCKED_LAMBDA,
        floor=FLOOR,
        floor_sens=FLOOR_SENS,
        mix_ckpts=list(MIX_CKPTS),
        cpu_summary=cpu_summary,
        parity=dict(
            max_t29_err=max_t29_err,
            max_ema_t29_err=max_ema_t29_err,
            max_mix_err=max_mix_err,
            max_ema_mix_err=max_ema_mix_err,
            max_csv_err=max_csv_err,
        ),
        co_primary_verdicts_ema_t1000=verdicts_ema_t1000,
        co_primary_verdicts_best_ema_nc=verdicts_best_ema_nc,
        separation_interpretation=separation,
        combined_outcome_ema_t1000=combined_ema_t1000,
        combined_outcome_best_ema_nc=combined_best_ema_nc,
        arm_summary=arm_summary,
        contrasts=contrasts,
        arith_sensitivity=arith_sens,
        per_game_ratios=per_game_ratios,
    )

    out_prefix = Path(args.out_prefix)
    games_out = out_prefix.with_name(out_prefix.name + "-games.csv")
    sum_csv_out = out_prefix.with_name(out_prefix.name + "-summary.csv")
    sum_json_out = out_prefix.with_name(out_prefix.name + "-summary.json")

    write_csv(games_out, games_df.to_dict(orient="records"), MANIFEST_COLUMNS)
    write_csv(
        sum_csv_out,
        summary_rows,
        ["key", "kind", "metric", "num", "den", "n", "ratio", "ci_lo", "ci_hi", "wins", "p_two_sided", "verdict"],
    )
    atomic_write_text(sum_json_out, json.dumps(summary, indent=2))

    print(f"[READ T69] Combined outcome (ema_t1000):   {combined_ema_t1000['summary']}", flush=True)
    print(f"[READ T69] Combined outcome (best_ema_nc): {combined_best_ema_nc['summary']}", flush=True)
    print(f"[READ T69] Tuple (K1, K2, K3, K4) ema_t1000={tuple(verdicts_ema_t1000[k] for k in PRIMARY_IDS)}", flush=True)
    print(f"[READ T69] Tuple (K1, K2, K3, K4) best_ema={tuple(verdicts_best_ema_nc[k] for k in PRIMARY_IDS)}", flush=True)
    for k_id, na, da in PRIMARY_CONTRASTS:
        c1 = contrasts[f"{k_id}_{na}_over_{da}_ema_t1000"]
        c2 = contrasts[f"{k_id}_{na}_over_{da}_best_ema_nc"]
        print(
            f"  {k_id} ({na}/{da}): ema_t1000={c1['ratio']:.4f} [{c1['ci_lo']:.4f}, {c1['ci_hi']:.4f}] "
            f"wins={c1['wins']}/8 p={c1['p_two_sided']:.4g} {c1['verdict']} | "
            f"best={c2['ratio']:.4f} [{c2['ci_lo']:.4f}, {c2['ci_hi']:.4f}] "
            f"wins={c2['wins']}/8 p={c2['p_two_sided']:.4g} {c2['verdict']} -> {separation[k_id]}",
            flush=True,
        )
    print(
        f"[READ T69] Parity: t29={max_t29_err:.3e} ema_t29={max_ema_t29_err:.3e} "
        f"mix={max_mix_err:.3e} csv={max_csv_err:.3e}",
        flush=True,
    )
    print(f"[READ T69] Wrote {games_out}, {sum_csv_out}, {sum_json_out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("select")
    ps.add_argument("--mode", choices=["trial", "main"], required=True)
    ps.add_argument("--out")
    ps.add_argument("--manifest")
    ps.add_argument("--trial-manifest", default=str(DEFAULT_TRIAL_MANIFEST))

    pt = sub.add_parser("train")
    pt.add_argument("--manifest", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--passes", type=int, default=LOCKED_PASSES)
    pt.add_argument("--seeds")
    pt.add_argument("--workers", type=int, default=1)
    pt.add_argument("--force", action="store_true")

    pr = sub.add_parser("read")
    pr.add_argument("--runs-dir", required=True)
    pr.add_argument("--main-manifest", default=str(DEFAULT_MAIN_MANIFEST))
    pr.add_argument("--trial-manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    pr.add_argument("--out-prefix", default=str(RESULTS_DIR / "th69"))

    args = p.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
