"""Topic T58: Out-of-Family Validation of ref_ema99 & Zero-Sum R-NaD
on Simultaneous Hidden-Action Goofspiel-4 (goofspiel:4:info=winners+noise:0.2:<seed>).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file.

Subcommands:
  - select: compile & validate Goofspiel-4 JSONs via t71_views.prepare (cfr-lab venv)
  - train:  native every100_kl (R=2 via unmodified t94_trainer.learn) + exact-parity
            batched EMA (R=6: ema99_kl, ema99_rnad_split, ema99_rnad_pure x 2 seeds)
            with exact simultaneous zero-sum R-NaD reward transform (t29-torch venv)
  - read:   independent float64 parity guards, df=7 paired 95% t-CIs, G1-G3 verdicts
            (both t=1,000 primary and best_ema_nc co-reported), R1-R6 partition,
            structured secondaries, and CSV/JSON exports (cfr-lab venv)

CLI:
    python th58_run.py select --mode {trial,main}
    python th58_run.py train  --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th58_run.py read   --runs-dir DIR --main-manifest PATH --trial-manifest PATH --out-prefix PATH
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
WORKSPACE_ROOT = REPO_ROOT.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/theory/t58")

# Frozen binaries
FROZEN_LAB = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/lab-212e47f+turn.exe")
FROZEN_VIEWS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")

# Game family & shape constants
GENERATOR_PREFIX = "goofspiel:4:info=winners+noise:0.2:"
EXPECTED_NI = 738
EXPECTED_CHOICE_INFOSETS = 162
EXPECTED_A = 4
EXPECTED_L = 576
EXPECTED_ROUNDS = 4
CHOICE_ROUNDS = 3  # k in {0, 1, 2}; k=3 is forced (1 legal card)

# Reserved seed ranges (topics/theory/used-games.md)
MAIN_SEED_START = 1236000
MAIN_SEED_MAX = 1236399
MAIN_COUNT = 8
TRIAL_SEED_START = 1236900
TRIAL_SEED_MAX = 1236999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1236801, 1236802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"

# Shared hyperparameters (matched to t72/t81/17E Goofspiel-4 + T46/6v6 alpha+eta=0.10)
LOCKED_WIDTH = 64
LOCKED_PASSES = 1000
LOCKED_GAMES_PER_PASS = 49880
LOCKED_SHARE = 0.05
LOCKED_LR0 = 0.001
LOCKED_END = 0.1
LOCKED_CLIP = 0.2
LOCKED_NORM = 1.0
LOCKED_AVG = 0.99
LOCKED_AVG_FROM = 200
LOCKED_EMA_DECAY = 0.99
LOCKED_LAMBDA = 0.95
LOCKED_TOTAL_REG = 0.10
RNAD_CLAMP = 10.0

SAVE_CKPTS = (300, 400, 500, 700, 800, 900, 1000)
MIX_CKPTS = (700, 800, 900, 1000)
MIX_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

ARMS = (
    dict(name="every100_kl", ref="own", every=100, decay=None, alpha=0.10, eta_rnad=0.0, clip=LOCKED_CLIP),
    dict(name="ema99_kl", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=0.10, eta_rnad=0.0, clip=LOCKED_CLIP),
    dict(name="ema99_rnad_split", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=0.05, eta_rnad=0.05, clip=LOCKED_CLIP),
    dict(name="ema99_rnad_pure", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=0.0, eta_rnad=0.10, clip=LOCKED_CLIP),
)
NATIVE_ARM = ARMS[0]
EMA_ARMS = (ARMS[1], ARMS[2], ARMS[3])
ARM_NAMES = tuple(a["name"] for a in ARMS)
ARM_BY_NAME = {a["name"]: a for a in ARMS}

CSV_COLUMNS = [
    "game",
    "game_seed",
    "arm",
    "ref",
    "every",
    "decay",
    "alpha",
    "eta_rnad",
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
    "mean_abs_step_r_all",
    "mean_abs_step_r_choice",
    "clamp_hit_frac_all",
    "clamp_hit_frac_choice",
    "cpu_s_batch",
    "cpu_s_native",
    "cpu_s_game",
]

MANIFEST_COLUMNS = [
    "role",
    "game",
    "game_seed",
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
    "valid_sym",
]

FLOOR = 1e-9
FLOOR_SENS = 1e-12

BAND_LO = 0.85
BAND_HI = 1.15
MIN_WINS_HELPS = 6
MAX_WINS_HURTS = 2

PRIMARY_CONTRASTS = (
    ("G1", "ema99_kl", "every100_kl"),
    ("G2", "ema99_rnad_pure", "ema99_kl"),
    ("G3", "ema99_rnad_split", "ema99_kl"),
)

ALL_ARM_PAIRS = (
    ("ema99_kl", "every100_kl"),
    ("ema99_rnad_pure", "ema99_kl"),
    ("ema99_rnad_split", "ema99_kl"),
    ("ema99_rnad_pure", "ema99_rnad_split"),
    ("ema99_rnad_split", "every100_kl"),
    ("ema99_rnad_pure", "every100_kl"),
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


# ==============================================================================
# PART 1: Pre-registered verdicts & R1-R6 partition (pure Python)
# ==============================================================================

def verdict_g(res: dict) -> str:
    if res["ci_hi"] < BAND_LO and res["wins"] >= MIN_WINS_HELPS:
        return "HELPS"
    if res["ci_lo"] > BAND_HI and res["wins"] <= MAX_WINS_HURTS:
        return "HURTS"
    return "UNDECIDED"


def map_combined_outcome(g1: str, g2: str, g3: str) -> dict:
    """Exhaustive, mutually exclusive partition (R1-R6, splitting R3 into R3a/R3b)
    of all 27 triples of (G1, G2, G3) in {HELPS, HURTS, UNDECIDED}^3."""
    valid = ("HELPS", "HURTS", "UNDECIDED")
    for name, v in (("G1", g1), ("G2", g2), ("G3", g3)):
        if v not in valid:
            raise ValueError(f"Invalid verdict for {name}: {v!r}")

    if g1 == "HURTS":
        row = "R4"
        label = "EMA99 HURTS ON GOOFSPIEL (major out-of-family warning for Batch 22)"
    elif g1 == "UNDECIDED":
        if g2 == "UNDECIDED" and g3 == "UNDECIDED":
            row = "R6"
            label = "ALL UNDECIDED"
        else:
            row = "R5"
            label = "EMA99 NEUTRAL, RNAD DECISIVE"
    else:  # g1 == "HELPS"
        if g2 == "UNDECIDED" and g3 == "UNDECIDED":
            row = "R2"
            label = "EMA99 WINS, RNAD NEUTRAL"
        elif (g2 == "HELPS" or g3 == "HELPS") and g2 != "HURTS" and g3 != "HURTS":
            row = "R1"
            label = "EMA99 + RNAD WIN"
        elif (g2 == "HELPS" and g3 == "HURTS") or (g2 == "HURTS" and g3 == "HELPS"):
            row = "R3a"
            label = "EMA99 WINS, RNAD MIXED"
        else:
            row = "R3b"
            label = "EMA99 WINS, RNAD HURTS"

    return dict(triple=[g1, g2, g3], row=row, label=label, summary=f"{row}: {label}")


# ==============================================================================
# PART 2: Pure NumPy float64 Game evaluator & metrics (cfr-lab venv)
# ==============================================================================

def load_game_np(json_path: str | Path) -> dict:
    import numpy as np

    g = json.loads(Path(json_path).read_text(encoding="utf-8"))
    A = int(g["actions"])
    NI = len(g["player"])
    player = np.asarray(g["player"], dtype=np.int64)
    legal = np.zeros((NI, A), dtype=bool)
    for i, kinds in enumerate(g["legal"]):
        legal[i, kinds] = True
    chance = np.asarray(g["chance"], dtype=np.float64)
    value = np.asarray(g["value"], dtype=np.float64)
    L = len(value)
    steps = max(len(o) for leaf in g["own"] for o in leaf)
    rows = [leaf[p] + [A * NI] * (steps - len(leaf[p])) for p in (0, 1) for leaf in g["own"]]
    slots = np.asarray(rows, dtype=np.int64)
    valid = slots < A * NI
    last = [
        np.asarray([leaf[p][-1] if leaf[p] else A * NI for leaf in g["own"]], dtype=np.int64)
        for p in (0, 1)
    ]
    before = np.asarray([b if b >= 0 else A * NI for b in g["before"]], dtype=np.int64)
    depth = [0] * NI
    for i in range(NI):
        b, d = int(g["before"][i]), 0
        while b >= 0:
            b, d = int(g["before"][b // A]), d + 1
        depth[i] = d
    levels = [np.asarray([i for i in range(NI) if depth[i] == d], dtype=np.int64) for d in range(max(depth) + 1)]
    legal_counts = legal.sum(axis=1)
    choice_mask = legal_counts > 1
    return dict(
        A=A,
        NI=NI,
        L=L,
        steps=steps,
        player=player,
        legal=legal,
        legal_counts=legal_counts,
        choice_mask=choice_mask,
        chance=chance,
        value=value,
        slots=slots,
        valid=valid,
        last=last,
        before=before,
        levels=levels,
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
    """Model-free choice-infoset diagnostics:
    - low_mass_1e3: fraction of legal actions at choice infosets with pi(I, a) < 1e-3
    - entropy_choice: mean policy entropy H(pi(I, .)) across the 162 choice infosets
    """
    import numpy as np

    cm = gd["choice_mask"]
    leg_c = gd["legal"][cm]
    pol_c = policy[cm]
    legal_vals = pol_c[leg_c]
    low_mass_1e3 = float(np.mean(legal_vals < 1e-3))

    p_safe = np.where(leg_c & (pol_c > 0.0), pol_c, 1.0)
    ent = -np.sum(np.where(leg_c & (pol_c > 0.0), pol_c * np.log(p_safe), 0.0), axis=1)
    entropy_choice = float(np.mean(ent))
    return dict(low_mass_1e3=low_mass_1e3, entropy_choice=entropy_choice)


# ==============================================================================
# PART 3: Game selection & strict freshness verification (cfr-lab venv)
# ==============================================================================

def _scan_prior_seeds_for_range(lo: int, hi: int) -> set[int]:
    """Scan all prior results/*.csv and topics/theory/used-games*.md for any integer seed in [lo, hi]."""
    found: set[int] = set()
    pat = re.compile(r"\b(1236\d{3})\b")
    for p in sorted(RESULTS_DIR.glob("*.csv")):
        if p.name.startswith("th58-"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in pat.findall(text):
            v = int(m)
            if lo <= v <= hi:
                found.add(v)
    return found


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
        existing_seeds = {int(r["game_seed"]) for r in t_rows}
    else:
        raise ValueError(args.mode)

    prior_hits = _scan_prior_seeds_for_range(seed_lo, seed_hi)
    if prior_hits:
        print(f"[SELECT {args.mode}] note: skipping prior CSV hits in range: {sorted(prior_hits)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict] = []
    seen_shas = set(existing_shas)
    seen_seeds = set(existing_seeds) | prior_hits
    rejected = 0

    for seed in range(seed_lo, seed_hi + 1):
        if len(accepted) >= count:
            break
        if seed in seen_seeds:
            continue
        gen = f"{GENERATOR_PREFIX}{seed}"
        name = f"goof4_{args.mode}_{seed}"
        json_path = out_dir / f"{name}.json"
        t71_views.prepare(gen, str(json_path), exe=FROZEN_VIEWS)

        gd = load_game_np(json_path)
        ni = gd["NI"]
        choice_ni = int(gd["choice_mask"].sum())
        a_cnt = gd["A"]
        l_cnt = gd["L"]
        valid_sym = bool(np.array_equal(gd["valid"][:l_cnt], gd["valid"][l_cnt:]))
        v_min = float(gd["value"].min())
        v_max = float(gd["value"].max())
        v_range = v_max - v_min
        uniform = gd["legal"].astype(np.float64) / gd["legal_counts"][:, None]
        nc_unif = float(np_nash_conv(gd, uniform))
        sha = sha256_file(json_path)

        assert ni == EXPECTED_NI, f"{gen}: NI={ni} != {EXPECTED_NI}"
        assert choice_ni == EXPECTED_CHOICE_INFOSETS, f"{gen}: choice={choice_ni} != {EXPECTED_CHOICE_INFOSETS}"
        assert a_cnt == EXPECTED_A, f"{gen}: A={a_cnt} != {EXPECTED_A}"
        assert l_cnt == EXPECTED_L, f"{gen}: L={l_cnt} != {EXPECTED_L}"
        assert gd["steps"] == EXPECTED_ROUNDS, f"{gen}: steps={gd['steps']} != {EXPECTED_ROUNDS}"
        assert valid_sym, f"{gen}: valid[:L] != valid[L:]"

        if nc_unif <= 0.05 or v_range <= 1.0 or sha in seen_shas:
            rejected += 1
            json_path.unlink(missing_ok=True)
            continue

        seen_shas.add(sha)
        seen_seeds.add(seed)
        accepted.append(
            dict(
                role=args.mode,
                game=name,
                game_seed=seed,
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
                valid_sym=str(valid_sym),
            )
        )
        print(
            f"  [ACCEPT {args.mode}] {name} | seed={seed} | range={v_range:.6f} | "
            f"nc_unif={nc_unif:.6f} | sha={sha[:12]}",
            flush=True,
        )

    assert len(accepted) == count, f"Only accepted {len(accepted)}/{count} games in [{seed_lo}, {seed_hi}]"
    assert len({r["sha256"] for r in accepted}) == count, "Duplicate SHA-256 within accepted games!"
    write_csv(manifest_path, accepted, MANIFEST_COLUMNS)
    print(f"[SELECT {args.mode}] DONE n={len(accepted)} rejected={rejected} -> {manifest_path}", flush=True)


# ==============================================================================
# PART 4: Training runner (t29-torch venv; PyTorch only)
# ==============================================================================

def make_arm_options(
    arm: dict,
    share: float = LOCKED_SHARE,
    games: int = LOCKED_GAMES_PER_PASS,
    avg: float = LOCKED_AVG,
    avg_from: int = LOCKED_AVG_FROM,
    end: float = LOCKED_END,
) -> dict:
    import t94_trainer as T

    extra = f",decay:{float(arm['decay'])}" if arm["ref"] == "ema" else ""
    spec = (
        f"{arm['name']}=kind:net,noise:1,noisy:all,games:{int(games)},"
        f"alpha:{float(arm['alpha'])},clip:{float(arm['clip'])},turned:0.0,brake:0.0,"
        f"share:{float(share)},odd:0.0,ref:{arm['ref']},every:{int(arm['every'])}{extra},"
        f"touch:0,avg:{float(avg)},avg_from:{int(avg_from)},end:{float(end)},width:{LOCKED_WIDTH}"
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


def compute_rnad_step_rewards(game, old_r, toward_r, eta_val: float, clamp_val: float = RNAD_CLAMP):
    """Exact zero-sum per-stage R-NaD reward transform on t29_learn.Game.

    Matches rblearn/collect.py:251-273 and th46_run.py:422-452:
      delta_slot = clamp(old_r - toward_r, -clamp_val, clamp_val) padded with 0.0 at slot A*NI
      d0 = where(valid[:L], delta_slot[slots[:L]], 0.0)
      d1 = where(valid[:L], delta_slot[slots[L:]], 0.0)
      step_r0 = -eta_val * d0 + eta_val * d1
      step_r  = cat([step_r0, -step_r0], dim=0)

    Also reports stats over choice turns k in {0, 1, 2} (excluding forced round k=3).
    """
    import torch

    L_leaves = game.L
    assert torch.equal(game.valid[:L_leaves], game.valid[L_leaves:]), "Game is not simultaneous-stage valid-symmetric!"
    valid0 = game.valid[:L_leaves]
    diff_r = old_r - toward_r
    delta_slot = torch.cat([diff_r.clamp(-clamp_val, clamp_val).flatten(), torch.zeros(1, dtype=old_r.dtype)])
    d0 = torch.where(valid0, delta_slot[game.slots[:L_leaves]], 0.0)
    d1 = torch.where(valid0, delta_slot[game.slots[L_leaves:]], 0.0)
    step_r0 = -float(eta_val) * d0 + float(eta_val) * d1
    step_r = torch.cat([step_r0, -step_r0], dim=0)

    with torch.no_grad():
        mean_abs_all = float(step_r0[valid0].abs().mean().item())
        abs_slot = torch.cat([diff_r.abs().flatten(), torch.zeros(1, dtype=old_r.dtype)])
        abs0 = abs_slot[game.slots[:L_leaves]]
        abs1 = abs_slot[game.slots[L_leaves:]]
        hit0_all = (abs0[valid0] >= clamp_val).float().mean().item()
        hit1_all = (abs1[valid0] >= clamp_val).float().mean().item()
        clamp_all = 0.5 * float(hit0_all + hit1_all)

        k_c = min(CHOICE_ROUNDS, valid0.shape[1])
        valid0_c = valid0[:, :k_c]
        mean_abs_choice = float(step_r0[:, :k_c][valid0_c].abs().mean().item())
        hit0_c = (abs0[:, :k_c][valid0_c] >= clamp_val).float().mean().item()
        hit1_c = (abs1[:, :k_c][valid0_c] >= clamp_val).float().mean().item()
        clamp_choice = 0.5 * float(hit0_c + hit1_c)
    return step_r, mean_abs_all, mean_abs_choice, clamp_all, clamp_choice


def advantages_rnad(game, values, step_r=None):
    """Per decision, for one run's values: GAE and return with optional zero-sum R-NaD stage reward.

    Fast-path: when step_r is None, calls L.advantages(game, values) directly for bit-for-bit parity.
    """
    import torch
    import t29_learn as L

    if step_r is None:
        return L.advantages(game, values)
    v = torch.cat([values, torch.zeros(1, dtype=values.dtype)])[game.infosets]
    adv, after, later = torch.zeros_like(v), torch.zeros(len(v), dtype=v.dtype), game.final.to(v.dtype)
    for k in reversed(range(v.shape[1])):
        ok = game.valid[:, k]
        a = step_r[:, k] + later - v[:, k] + L.LAMBDA * after
        adv[:, k] = torch.where(ok, a, 0.0)
        after, later = torch.where(ok, a, after), torch.where(ok, v[:, k], later)
    return adv[game.valid], (adv + v)[game.valid]


def learn_t58_ema_batched(
    game,
    seeds: list[int],
    passes: int,
    o: dict,
    alpha_r: list[float],
    eta_r: list[float],
    decay: float = LOCKED_EMA_DECAY,
    avg: float = LOCKED_AVG,
    avg_from: int = LOCKED_AVG_FROM,
    keep_at: tuple[int, ...] | set[int] | None = None,
    keep: dict | None = None,
    kept_avg: dict | None = None,
):
    """Exact-parity batched continuous-EMA anchor learner (ref='ema', every=1, decay=0.99)
    with per-run actor KL weight alpha_r and per-run zero-sum R-NaD reward weight eta_r."""
    import torch
    import t29_learn as L
    import t94_trainer as T

    torch.set_num_threads(1)
    assert o["kind"] == "net" and o["noise"] == 1 and o["noisy"] == "all"
    assert o["value"] == "shared" and o["layers"] == "shared" and o["ref"] == "ema" and int(o["every"]) == 1
    assert o["touch"] == 0 and o["odd"] == 0.0 and o["turned"] == 0.0 and o["brake"] == 0.0
    assert o["double"] == 0 and o["last_copy"] == 0 and o["scale"] == "each"
    assert int(o["rounds"]) == 2
    assert torch.equal(game.valid[:game.L], game.valid[game.L:]), "Game is not simultaneous-stage valid-symmetric!"

    R = len(seeds)
    assert len(alpha_r) == R and len(eta_r) == R
    alpha_list = [float(a) for a in alpha_r]
    eta_list = [float(e) for e in eta_r]
    assert all(a >= 0.0 for a in alpha_list) and all(e >= 0.0 for e in eta_list)

    decay_val = float(decay)
    assert 0.0 < decay_val < 1.0
    avg_val = float(avg)
    af = int(avg_from)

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
        alpha = torch.tensor(alpha_list, dtype=real)
        assert alpha.shape == (R,)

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
        sr_abs_all_sum = torch.zeros(R, dtype=torch.float64)
        sr_abs_choice_sum = torch.zeros(R, dtype=torch.float64)
        ch_all_sum = torch.zeros(R, dtype=torch.float64)
        ch_choice_sum = torch.zeros(R, dtype=torch.float64)
        policies = old.double().exp()

        for t in range(1, passes + 1):
            for g in groups:
                g["lr"] = g["start"] * (1 - (1 - end_val) * (t - 1) / max(1, passes - 1))
            toward = T.with_share(game, reference, share_val) if share_val else reference

            played = []
            for r in range(R):
                chances = game.reach(plans[r])
                if eta_list[r] > 0.0:
                    step_r, ma_all, ma_c, ch_all, ch_c = compute_rnad_step_rewards(game, old[r], toward[r], eta_list[r])
                    sr_abs_all_sum[r] += ma_all
                    sr_abs_choice_sum[r] += ma_c
                    ch_all_sum[r] += ch_all
                    ch_choice_sum[r] += ch_c
                    adv, ret = advantages_rnad(game, values[r], step_r=step_r)
                else:
                    adv, ret = advantages_rnad(game, values[r], step_r=None)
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
            max_rel = ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values
            moved20 += max_rel > 0.2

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
                            (sr_abs_all_sum[r] / t).item(),
                            (sr_abs_choice_sum[r] / t).item(),
                            (ch_all_sum[r] / t).item(),
                            (ch_choice_sum[r] / t).item(),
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
    passes: int = LOCKED_PASSES,
    share: float = LOCKED_SHARE,
    avg: float = LOCKED_AVG,
    avg_from: int = LOCKED_AVG_FROM,
    keep_at: tuple[int, ...] | set[int] = SAVE_CKPTS,
    games: int = LOCKED_GAMES_PER_PASS,
    end: float = LOCKED_END,
):
    """Run every100_kl directly through unmodified native t94_trainer.learn with L.LAMBDA/CLIP/WIDTH restored."""
    import t29_learn as L
    import t94_trainer as T

    o = make_arm_options(NATIVE_ARM, share=share, games=games, avg=avg, avg_from=avg_from, end=end)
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
                0.0,  # mean_abs_step_r_all
                0.0,  # mean_abs_step_r_choice
                0.0,  # clamp_hit_frac_all
                0.0,  # clamp_hit_frac_choice
                float(row[9]),
                lr_t,
            )
        )
    return norm_rows, keep_nat, kavg_nat


def run_one_game(meta: dict, out_dir: str | Path, passes: int, seeds: list[int], force: bool = False) -> float:
    import torch
    import t29_learn as L

    torch.set_num_threads(1)

    name = meta["game"]
    game_seed = int(meta["game_seed"])
    json_path = meta["json_path"]
    out_dir_p = Path(out_dir)
    out_csv = out_dir_p / f"{name}.csv"
    out_pol = out_dir_p / f"{name}_policies.json"
    if out_csv.exists() and out_pol.exists() and not force:
        print(f"[SKIP] {name}: already exists at {out_csv}", flush=True)
        return 0.0

    t_start = time.process_time()
    avg_from = LOCKED_AVG_FROM

    game_check = L.Game(json_path)
    assert game_check.NI == EXPECTED_NI
    assert game_check.A == EXPECTED_A
    assert game_check.L == EXPECTED_L
    assert torch.equal(game_check.valid[:game_check.L], game_check.valid[game_check.L:])

    # 1. Batched R=6 runner for [ema99_kl, ema99_rnad_split, ema99_rnad_pure]
    o_bat = make_arm_options(EMA_ARMS[0], share=LOCKED_SHARE, games=LOCKED_GAMES_PER_PASS, avg=LOCKED_AVG, avg_from=avg_from, end=LOCKED_END)
    seeds_flat = []
    alpha_r = []
    eta_r = []
    run_meta = []
    for arm in EMA_ARMS:
        for idx_s, s in enumerate(seeds):
            seeds_flat.append(int(s))
            alpha_r.append(float(arm["alpha"]))
            eta_r.append(float(arm["eta_rnad"]))
            run_meta.append((arm, idx_s, int(s)))

    keep_bat = {}
    kavg_bat = {}
    t0 = time.process_time()
    rows_bat, _pb, _eb = learn_t58_ema_batched(
        L.Game(json_path),
        seeds_flat,
        passes,
        o_bat,
        alpha_r=alpha_r,
        eta_r=eta_r,
        decay=LOCKED_EMA_DECAY,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        keep_at=SAVE_CKPTS,
        keep=keep_bat,
        kept_avg=kavg_bat,
    )
    cpu_s_batch = time.process_time() - t0

    # 2. Native unmodified t94_trainer.learn (R=2) for every100_kl
    t0 = time.process_time()
    rows_nat, keep_nat, kavg_nat = run_native_every100(
        json_path,
        list(seeds),
        passes=passes,
        share=LOCKED_SHARE,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        keep_at=SAVE_CKPTS,
        games=LOCKED_GAMES_PER_PASS,
        end=LOCKED_END,
    )
    cpu_s_native = time.process_time() - t0
    cpu_s_game = time.process_time() - t_start

    n_seeds = len(seeds)
    rows_by_arm = {arm["name"]: [] for arm in ARMS}
    for row in rows_bat:
        arm = run_meta[row[0]][0]
        rows_by_arm[arm["name"]].append(row)
    rows_by_arm["every100_kl"] = rows_nat

    def _get_ckpt(arm_name: str, ck: int, idx_s: int, is_ema: bool):
        if arm_name == "every100_kl":
            src = kavg_nat if is_ema else keep_nat
            return src[ck][idx_s].detach().cpu().double()
        arm_idx = next(i for i, a in enumerate(EMA_ARMS) if a["name"] == arm_name)
        src = kavg_bat if is_ema else keep_bat
        return src[ck][arm_idx * n_seeds + idx_s].detach().cpu().double()

    game_eval = L.Game(json_path)
    saved_policies = dict(
        game=name,
        game_seed=game_seed,
        passes=passes,
        lam=LOCKED_LAMBDA,
        share=LOCKED_SHARE,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        games_per_pass=LOCKED_GAMES_PER_PASS,
        save_ckpts=list(SAVE_CKPTS),
        mix_ckpts=list(MIX_CKPTS),
        mix_weights=list(MIX_WEIGHTS),
        seeds=list(seeds),
        cpu_s_batch=round(cpu_s_batch, 4),
        cpu_s_native=round(cpu_s_native, 4),
        cpu_s_game=round(cpu_s_game, 4),
        arms={},
    )
    all_csv_rows = []
    for arm in ARMS:
        arm_name = arm["name"]
        arm_rows = rows_by_arm[arm_name]
        arm_entry = {}
        for idx_s, s in enumerate(seeds):
            ckpts_pol, ema_ckpts_pol = {}, {}
            t29_ckpt_nc, t29_ema_ckpt_nc = {}, {}
            plans_for_mix, ema_plans_for_mix = [], []
            for ck in SAVE_CKPTS:
                if ck > passes:
                    continue
                pol_raw = _get_ckpt(arm_name, ck, idx_s, is_ema=False)
                pol_t = pol_raw / pol_raw.sum(1, keepdim=True)
                ckpts_pol[str(ck)] = pol_t.tolist()
                t29_ckpt_nc[str(ck)] = float(game_eval.nash_conv(pol_t))

                epol_raw = _get_ckpt(arm_name, ck, idx_s, is_ema=True)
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
            ref=arm["ref"], every=arm["every"], decay=arm["decay"],
            alpha=arm["alpha"], eta_rnad=arm["eta_rnad"], clip=arm["clip"], seeds=arm_entry,
        )
        end_rows = [r for r in arm_rows if r[2] == passes]
        raw_end = math.exp(sum(math.log(max(r[3], FLOOR)) for r in end_rows) / len(end_rows))
        ema_end = math.exp(sum(math.log(max(r[4], FLOOR)) for r in end_rows) / len(end_rows)) if all(r[4] is not None for r in end_rows) else math.nan
        sr_all = sum(r[7] for r in end_rows) / len(end_rows)
        sr_ch = sum(r[8] for r in end_rows) / len(end_rows)
        cl_all = sum(r[9] for r in end_rows) / len(end_rows)
        cl_ch = sum(r[10] for r in end_rows) / len(end_rows)
        print(
            f"  [T58] {name} | {arm_name:16s} | t{passes} raw={raw_end:.4e} ema={ema_end:.4e} | "
            f"|sr| all={sr_all:.4f} ch={sr_ch:.4f} | clamp all={cl_all:.4f} ch={cl_ch:.4f}",
            flush=True,
        )
        for row in arm_rows:
            all_csv_rows.append(
                dict(
                    game=name, game_seed=game_seed,
                    arm=arm_name, ref=arm["ref"], every=arm["every"],
                    decay="" if arm["decay"] is None else arm["decay"],
                    alpha=arm["alpha"], eta_rnad=arm["eta_rnad"], clip=arm["clip"],
                    lam=LOCKED_LAMBDA, share=LOCKED_SHARE, passes=passes,
                    avg=LOCKED_AVG, avg_from=avg_from, games_per_pass=LOCKED_GAMES_PER_PASS,
                    train_seed=row[1], t=row[2], lr=f"{row[12]:.8g}",
                    level=f"{row[3]:.10e}",
                    ema_level="" if row[4] is None else f"{row[4]:.10e}",
                    spread=f"{row[11]:.6g}", norm_bites=f"{row[5]:.6g}",
                    moved20=f"{row[6]:.6g}",
                    mean_abs_step_r_all=f"{row[7]:.6g}",
                    mean_abs_step_r_choice=f"{row[8]:.6g}",
                    clamp_hit_frac_all=f"{row[9]:.6g}",
                    clamp_hit_frac_choice=f"{row[10]:.6g}",
                    cpu_s_batch=f"{cpu_s_batch:.3f}",
                    cpu_s_native=f"{cpu_s_native:.3f}",
                    cpu_s_game=f"{cpu_s_game:.3f}",
                )
            )

    write_csv(out_csv, all_csv_rows, CSV_COLUMNS)
    atomic_write_text(out_pol, json.dumps(saved_policies))
    total_cpu = time.process_time() - t_start
    print(
        f"[DONE] {name}: batch={cpu_s_batch:.2f}s + native={cpu_s_native:.2f}s, "
        f"total_cpu={total_cpu:.2f}s -> {out_csv.name} + {out_pol.name}",
        flush=True,
    )
    return total_cpu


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
        f"th58_run train: {len(games)} games, workers={workers}, passes={passes}, "
        f"games_per_pass={LOCKED_GAMES_PER_PASS}, share={LOCKED_SHARE}, lr0={LOCKED_LR0}, "
        f"end={LOCKED_END}, clip={LOCKED_CLIP}, norm={LOCKED_NORM}, avg={LOCKED_AVG}, "
        f"avg_from={LOCKED_AVG_FROM}, lam={LOCKED_LAMBDA}, seeds={seeds}, arms={list(ARM_NAMES)}",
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
    print(f"[ALL DONE] n={len(games)} workers={workers} sum_core_s={total_cpu:.2f}s wall_s={wall_s:.2f}s", flush=True)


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

    # Assert unique SHA-256 across all 8 main + 1 trial JSONs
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
        mean_abs_step_r_all=("mean_abs_step_r_all", "first"),
        mean_abs_step_r_choice=("mean_abs_step_r_choice", "first"),
        clamp_hit_frac_all=("clamp_hit_frac_all", "first"),
        clamp_hit_frac_choice=("clamp_hit_frac_choice", "first"),
        cpu_s_batch=("cpu_s_batch", "first"),
        cpu_s_native=("cpu_s_native", "first"),
        cpu_s_game=("cpu_s_game", "first"),
    )

    # Independent float64 parity checks & saved-checkpoint diagnostics
    csv_lookup = {
        (r.game, r.arm, int(r.train_seed), int(r.t)): (float(r.level_num), float(r.ema_num))
        for r in raw.itertuples()
        if int(r.t) in SAVE_CKPTS
    }
    pol_rows = []
    max_t29_err = max_ema_t29_err = max_mix_err = max_ema_mix_err = max_csv_err = 0.0
    range_map = {str(r.game): float(r.range) for r in main_mf.itertuples()}

    for mr in main_mf.itertuples():
        g_name = str(mr.game)
        g_seed = int(mr.game_seed)
        g_range = range_map[g_name]
        gd = load_game_np(str(mr.json_path))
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
                    nc_range_norm_ema_t1000=2.0 * eck_nc[1000] / g_range,
                    nc_range_norm_raw_t1000=2.0 * ck_nc[1000] / g_range,
                    low_mass_1e3_raw_t1000=d_raw_1000["low_mass_1e3"],
                    low_mass_1e3_ema_t1000=d_ema_1000["low_mass_1e3"],
                    low_mass_1e3_ema_mix=d_ema_mix["low_mass_1e3"],
                    entropy_raw_t1000=d_raw_1000["entropy_choice"],
                    entropy_ema_t1000=d_ema_1000["entropy_choice"],
                    entropy_ema_mix=d_ema_mix["entropy_choice"],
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
        "nc_range_norm_ema_t1000", "nc_range_norm_raw_t1000",
        "low_mass_1e3_raw_t1000", "low_mass_1e3_ema_t1000", "low_mass_1e3_ema_mix",
        "entropy_raw_t1000", "entropy_ema_t1000", "entropy_ema_mix",
        "spread_t1000", "norm_bites", "moved20",
        "mean_abs_step_r_all", "mean_abs_step_r_choice",
        "clamp_hit_frac_all", "clamp_hit_frac_choice",
    ] + [f"log_raw_t{ck}" for ck in SAVE_CKPTS if ck != LOCKED_PASSES] + [f"log_ema_t{ck}" for ck in SAVE_CKPTS if ck != LOCKED_PASSES]

    per_game = per_seed.groupby(["game", "game_seed", "arm"], as_index=False)[agg_cols].mean()
    order = main_mf.sort_values("game_seed")["game"].tolist()

    def piv(col: str):
        return per_game.pivot(index="game", columns="arm", values=col).loc[order]

    summary_rows: list[dict] = []
    contrasts: dict[str, dict] = {}

    def add_c(key: str, kind: str, metric: str, na: str, da: str, ln, ld, add_verdict: bool = False) -> dict:
        res = paired_log_ratio_ci(ln, ld)
        if add_verdict:
            res["verdict"] = verdict_g(res)
        contrasts[key] = res
        row = dict(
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
        summary_rows.append(row)
        return res

    # Primary G1-G3 at t=1,000 passive EMA
    g_verdicts = {}
    p_ema = piv("log_ema_t1000")
    for g_id, na, da in PRIMARY_CONTRASTS:
        res = add_c(f"{g_id}_{na}_over_{da}_ema_t1000", "primary", "ema_t1000", na, da, p_ema[na].values, p_ema[da].values, add_verdict=True)
        g_verdicts[g_id] = res["verdict"]

    combined = map_combined_outcome(g_verdicts["G1"], g_verdicts["G2"], g_verdicts["G3"])

    # Co-reported best-pass yardstick: min_{t >= 200} ema_nc(t)
    p_best = piv("log_best_ema")
    best_verdicts = {}
    for g_id, na, da in PRIMARY_CONTRASTS:
        res = add_c(f"{g_id}_{na}_over_{da}_best_ema_nc", "best_pass", "best_ema_nc", na, da, p_best[na].values, p_best[da].values, add_verdict=True)
        best_verdicts[g_id] = res["verdict"]

    # Raw t=1,000 and other arm pairs
    p_raw = piv("log_raw_t1000")
    for na, da in ALL_ARM_PAIRS:
        if (na, da) not in [(x[1], x[2]) for x in PRIMARY_CONTRASTS]:
            add_c(f"{na}_over_{da}_ema_t1000", "secondary", "ema_t1000", na, da, p_ema[na].values, p_ema[da].values)
            add_c(f"{na}_over_{da}_best_ema_nc", "secondary", "best_ema_nc", na, da, p_best[na].values, p_best[da].values)
        add_c(f"{na}_over_{da}_raw_t1000", "secondary", "raw_t1000", na, da, p_raw[na].values, p_raw[da].values)

    # ema / raw gain per arm
    for arm in ARM_NAMES:
        add_c(f"{arm}_ema_over_raw_t1000", "ema_vs_raw", "t1000", f"{arm}(ema)", f"{arm}(raw)", p_ema[arm].values, p_raw[arm].values)

    # 4-ckpt plan mix {700, 800, 900, 1000}
    p_mix = piv("log_mix")
    p_emix = piv("log_ema_mix")
    for g_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{g_id}_{na}_over_{da}_ema_mix", "plan_mix", "ema_mix", na, da, p_emix[na].values, p_emix[da].values)
        add_c(f"{g_id}_{na}_over_{da}_raw_mix", "plan_mix", "raw_mix", na, da, p_mix[na].values, p_mix[da].values)

    # Checkpoint trajectory G1-G3
    for ck in SAVE_CKPTS:
        if ck == LOCKED_PASSES:
            continue
        p_e_ck = piv(f"log_ema_t{ck}")
        for g_id, na, da in PRIMARY_CONTRASTS:
            add_c(f"{g_id}_{na}_over_{da}_ema_t{ck}", "trajectory", f"ema_t{ck}", na, da, p_e_ck[na].values, p_e_ck[da].values)

    # FLOOR=1e-12 sensitivity
    p_ema_f12 = piv("log_ema_t1000_f12")
    p_best_f12 = piv("log_best_ema_f12")
    for g_id, na, da in PRIMARY_CONTRASTS:
        add_c(f"{g_id}_{na}_over_{da}_ema_t1000_f12", "sensitivity_f12", "ema_t1000_f12", na, da, p_ema_f12[na].values, p_ema_f12[da].values)
        add_c(f"{g_id}_{na}_over_{da}_best_ema_nc_f12", "sensitivity_f12", "best_ema_nc_f12", na, da, p_best_f12[na].values, p_best_f12[da].values)

    # Arithmetic sensitivity
    p_ar_ema = piv("ema_t1000")
    p_ar_raw = piv("raw_t1000")
    p_ar_best = piv("best_ema_nc")
    arith_sens = {}
    for g_id, na, da in PRIMARY_CONTRASTS:
        arith_sens[f"{g_id}_ema_t1000"] = paired_arith_diff_ci(p_ar_ema[na].values, p_ar_ema[da].values)
        arith_sens[f"{g_id}_best_ema_nc"] = paired_arith_diff_ci(p_ar_best[na].values, p_ar_best[da].values)
        arith_sens[f"{g_id}_raw_t1000"] = paired_arith_diff_ci(p_ar_raw[na].values, p_ar_raw[da].values)

    # Arm-level summaries
    arm_summary = {}
    for a in ARM_NAMES:
        sa = per_game[per_game["arm"] == a]
        arm_summary[a] = dict(
            alpha=float(ARM_BY_NAME[a]["alpha"]),
            eta_rnad=float(ARM_BY_NAME[a]["eta_rnad"]),
            gm_ema_t1000=float(math.exp(sa["log_ema_t1000"].mean())),
            gm_raw_t1000=float(math.exp(sa["log_raw_t1000"].mean())),
            gm_best_ema_nc=float(math.exp(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            gm_ema_mix=float(math.exp(sa["log_ema_mix"].mean())),
            gm_raw_mix=float(math.exp(sa["log_mix"].mean())),
            mean_nc_range_norm_ema_t1000=float(sa["nc_range_norm_ema_t1000"].mean()),
            mean_nc_range_norm_raw_t1000=float(sa["nc_range_norm_raw_t1000"].mean()),
            mean_low_mass_1e3_raw_t1000=float(sa["low_mass_1e3_raw_t1000"].mean()),
            mean_low_mass_1e3_ema_t1000=float(sa["low_mass_1e3_ema_t1000"].mean()),
            mean_low_mass_1e3_ema_mix=float(sa["low_mass_1e3_ema_mix"].mean()),
            mean_entropy_raw_t1000=float(sa["entropy_raw_t1000"].mean()),
            mean_entropy_ema_t1000=float(sa["entropy_ema_t1000"].mean()),
            mean_entropy_ema_mix=float(sa["entropy_ema_mix"].mean()),
            mean_spread_t1000=float(sa["spread_t1000"].mean()),
            mean_norm_bites=float(sa["norm_bites"].mean()),
            mean_moved20=float(sa["moved20"].mean()),
            mean_abs_step_r_all=float(sa["mean_abs_step_r_all"].mean()),
            mean_abs_step_r_choice=float(sa["mean_abs_step_r_choice"].mean()),
            mean_clamp_hit_frac_all=float(sa["clamp_hit_frac_all"].mean()),
            mean_clamp_hit_frac_choice=float(sa["clamp_hit_frac_choice"].mean()),
            traj_gm_ema={str(ck): float(math.exp(sa[f"log_ema_t{ck}"].mean())) for ck in SAVE_CKPTS},
            traj_gm_raw={str(ck): float(math.exp(sa[f"log_raw_t{ck}"].mean())) for ck in SAVE_CKPTS},
        )

    # Timing summary from game CSVs
    cpu_first = raw.groupby("game").first()
    cpu_summary = dict(
        cpu_s_batch=float(cpu_first["cpu_s_batch"].sum()),
        cpu_s_native=float(cpu_first["cpu_s_native"].sum()),
        cpu_s_game=float(cpu_first["cpu_s_game"].sum()),
    )

    # Per-game ratios
    per_game_ratios = []
    for g in order:
        rec = dict(game=g)
        for g_id, na, da in PRIMARY_CONTRASTS:
            rec[f"{g_id}_ema_t1000"] = float(math.exp(p_ema.loc[g, na] - p_ema.loc[g, da]))
            rec[f"{g_id}_best_ema_nc"] = float(math.exp(p_best.loc[g, na] - p_best.loc[g, da]))
            rec[f"{g_id}_raw_t1000"] = float(math.exp(p_raw.loc[g, na] - p_raw.loc[g, da]))
        per_game_ratios.append(rec)

    divergence_flags = {
        g_id: (g_verdicts[g_id] != best_verdicts[g_id]) for g_id, _, _ in PRIMARY_CONTRASTS
    }

    summary = dict(
        topic="T58",
        family=GENERATOR_PREFIX,
        n_main_games=len(main_mf),
        passes=LOCKED_PASSES,
        games_per_pass=LOCKED_GAMES_PER_PASS,
        share=LOCKED_SHARE,
        lr0=LOCKED_LR0,
        end=LOCKED_END,
        clip=LOCKED_CLIP,
        norm=LOCKED_NORM,
        avg=LOCKED_AVG,
        avg_from=LOCKED_AVG_FROM,
        lam=LOCKED_LAMBDA,
        floor=FLOOR,
        floor_sens=FLOOR_SENS,
        cpu_summary=cpu_summary,
        parity=dict(
            max_t29_err=max_t29_err,
            max_ema_t29_err=max_ema_t29_err,
            max_mix_err=max_mix_err,
            max_ema_mix_err=max_ema_mix_err,
            max_csv_err=max_csv_err,
        ),
        primary_verdicts_t1000=g_verdicts,
        best_pass_verdicts=best_verdicts,
        t1000_vs_best_pass_divergence=divergence_flags,
        combined_outcome=combined,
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

    print(f"[READ T58] Combined outcome (t=1,000 primary): {combined['summary']}", flush=True)
    for g_id, na, da in PRIMARY_CONTRASTS:
        c1 = contrasts[f"{g_id}_{na}_over_{da}_ema_t1000"]
        c2 = contrasts[f"{g_id}_{na}_over_{da}_best_ema_nc"]
        print(
            f"  {g_id} ({na}/{da}): t1000={c1['ratio']:.4f} [{c1['ci_lo']:.4f}, {c1['ci_hi']:.4f}] "
            f"wins={c1['wins']}/8 p={c1['p_two_sided']:.4g} {c1['verdict']} | "
            f"best={c2['ratio']:.4f} [{c2['ci_lo']:.4f}, {c2['ci_hi']:.4f}] "
            f"wins={c2['wins']}/8 p={c2['p_two_sided']:.4g} {c2['verdict']}",
            flush=True,
        )
    print(f"[READ T58] Parity: t29={max_t29_err:.3e} ema_t29={max_ema_t29_err:.3e} mix={max_mix_err:.3e} csv={max_csv_err:.3e}", flush=True)
    print(f"[READ T58] Wrote {games_out}, {sum_csv_out}, {sum_json_out}", flush=True)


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
    pr.add_argument("--out-prefix", default=str(RESULTS_DIR / "th58"))

    args = p.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
