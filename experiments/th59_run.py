"""Topic T59: Out-of-Family Validation of ref_ema99 x Pull Strength (alpha in {0.10, 0.25})
on Deep Sequential Skewed Liar's Dice-4 (liars-dice:4+skew:0.5:<seed>+noise:0.02:<seed>).

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file. Every arm runs directly via unmodified t94_trainer.learn.

Subcommands:
  - select: compile & validate Liar's Dice-4 JSONs via t71_views.prepare (cfr-lab venv)
  - train:  run all 4 arms directly via unmodified t94_trainer.learn (t29-torch venv)
  - read:   independent float64 parity guards, exact seat-specific die-face regret
            decomposition (Critique B2), df=7 paired 95% t-CIs, D1-D4 verdicts
            (both t=1,000 primary and best_ema_nc co-reported), R1-R6 partition,
            structured secondaries, and CSV/JSON exports (cfr-lab venv)

CLI:
    python th59_run.py select --mode {trial,main}
    python th59_run.py train  --manifest PATH --out DIR [--passes N] [--seeds S1,S2] [--workers K] [--force]
    python th59_run.py read   --runs-dir DIR --main-manifest PATH --trial-manifest PATH --out-prefix PATH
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
HOME = Path("F:/claude-hdd-scratch/theory/t59")

# Frozen binaries
FROZEN_LAB = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/lab-212e47f+turn.exe")
FROZEN_VIEWS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")

# Game family & shape constants
SIDES = 4
EXPECTED_NI = 1024
EXPECTED_CHOICE_INFOSETS = 512
EXPECTED_A = 9
EXPECTED_L = 4080
EXPECTED_CHANCE_SUM = 255.0
EXPECTED_RANGE = 2.0

# Reserved seed ranges (topics/theory/used-games.md)
MAIN_SEED_START = 1237000
MAIN_SEED_MAX = 1237399
MAIN_COUNT = 8
TRIAL_SEED_START = 1237900
TRIAL_SEED_MAX = 1237999
TRIAL_COUNT = 1
DEFAULT_TRAIN_SEEDS = (1237801, 1237802)

# Default paths
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.csv"

# Shared hyperparameters (matched to t72/t79/t81 Liar's Dice-4)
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

SAVE_CKPTS = (300, 400, 500, 700, 800, 900, 1000)
MIX_CKPTS = (700, 800, 900, 1000)
MIX_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

ARMS = (
    dict(name="every100_a10", ref="own", every=100, decay=None, alpha=0.10, clip=LOCKED_CLIP),
    dict(name="ema99_a10", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=0.10, clip=LOCKED_CLIP),
    dict(name="every100_a25", ref="own", every=100, decay=None, alpha=0.25, clip=LOCKED_CLIP),
    dict(name="ema99_a25", ref="ema", every=1, decay=LOCKED_EMA_DECAY, alpha=0.25, clip=LOCKED_CLIP),
)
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
    "cpu_s_arm",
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
    "chance_sum",
    "range",
    "value_min",
    "value_max",
    "nc_uniform",
    "p0_min",
    "p0_max",
    "p1_min",
    "p1_max",
    "d_rare_p0",
    "d_comm_p0",
    "d_rare_p1",
    "d_comm_p1",
]

FLOOR = 1e-9
FLOOR_SENS = 1e-12

BAND_LO = 0.85
BAND_HI = 1.15
MIN_WINS_HELPS = 6
MAX_WINS_HURTS = 2

PRIMARY_SIMPLE_CONTRASTS = (
    ("D1", "ema99_a10", "every100_a10"),
    ("D2", "ema99_a25", "every100_a25"),
    ("D3", "ema99_a25", "ema99_a10"),
)
PRIMARY_IDS = ("D1", "D2", "D3", "D4")

SECONDARY_PAIRS = (
    ("every100_a25", "every100_a10"),
    ("ema99_a25", "every100_a10"),
    ("ema99_a10", "every100_a25"),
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
    return f"liars-dice:{SIDES}+skew:0.5:{seed}+noise:0.02:{seed}"


# ==============================================================================
# PART 1: Pre-registered verdicts & R1-R6 partition (pure Python)
# ==============================================================================

def verdict_d(res: dict) -> str:
    if res["ci_hi"] < BAND_LO and res["wins"] >= MIN_WINS_HELPS:
        return "HELPS"
    if res["ci_lo"] > BAND_HI and res["wins"] <= MAX_WINS_HURTS:
        return "HURTS"
    return "UNDECIDED"


def map_combined_outcome(d1: str, d2: str, d3: str) -> dict:
    """Exhaustive, mutually exclusive partition (R1-R6, splitting R3 into R3a/R3b)
    of all 27 triples of (D1, D2, D3) in {HELPS, HURTS, UNDECIDED}^3."""
    valid = ("HELPS", "HURTS", "UNDECIDED")
    for name, v in (("D1", d1), ("D2", d2), ("D3", d3)):
        if v not in valid:
            raise ValueError(f"Invalid verdict for {name}: {v!r}")

    if d1 == "HELPS" and d2 == "HELPS":
        row = "R1"
        label = "EMA99 WINS BOTH"
    elif (d1 == "HELPS" and d2 == "UNDECIDED") or (d2 == "HELPS" and d1 == "UNDECIDED"):
        row = "R2"
        label = "EMA99 WINS AT ONE ALPHA"
    elif (d1 == "HELPS" and d2 == "HURTS") or (d1 == "HURTS" and d2 == "HELPS"):
        row = "R3a"
        label = "EMA99 CROSSOVER"
    elif d1 != "HELPS" and d2 != "HELPS" and (d1 == "HURTS" or d2 == "HURTS"):
        row = "R3b"
        label = "EMA99 HURTS"
    elif d1 == "UNDECIDED" and d2 == "UNDECIDED" and d3 == "HELPS":
        row = "R4"
        label = "EMA99 NEUTRAL, ALPHA=0.25 WINS"
    elif d1 == "UNDECIDED" and d2 == "UNDECIDED" and d3 == "HURTS":
        row = "R5"
        label = "EMA99 NEUTRAL, ALPHA=0.25 HURTS"
    else:
        row = "R6"
        label = "ALL UNDECIDED"

    return dict(triple=[d1, d2, d3], row=row, label=label, summary=f"{row}: {label}")


# ==============================================================================
# PART 2: Pure NumPy float64 Game evaluator & B2 die-face regret decomposition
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

    # Critique B2: exact seat-specific leaf dice and marginal priors
    die_bits = inputs[:, 1 : 1 + SIDES]
    assert np.all(np.isin(die_bits, (0.0, 1.0))), "Die bits must be binary 0/1!"
    assert np.all(np.abs(die_bits.sum(axis=1) - 1.0) == 0.0), "Die bits must be one-hot!"
    assert np.all(inputs[:, 0] == player), "inputs[:, 0] must match player!"
    inf_die = die_bits.argmax(axis=1).astype(np.int64)

    leaf_dice = np.empty((2, L), dtype=np.int64)
    for ell, leaf in enumerate(own):
        for p in (0, 1):
            assert len(leaf[p]) >= 1, f"Leaf {ell} missing own infoset for seat {p}!"
            first_inf = int(leaf[p][0]) // A
            assert player[first_inf] == p, f"Leaf {ell} first own infoset {first_inf} has wrong player!"
            leaf_dice[p, ell] = inf_die[first_inf]

    chance_sum = float(chance.sum())
    priors = np.zeros((2, SIDES), dtype=np.float64)
    for p in (0, 1):
        for d in range(SIDES):
            priors[p, d] = float(chance[leaf_dice[p] == d].sum()) / chance_sum
        assert abs(priors[p].sum() - 1.0) <= 1e-12, f"Prior sum for seat {p} != 1.0: {priors[p].sum()}"
        assert np.all(priors[p] > 0.0), f"Zero prior for seat {p}: {priors[p]}"

    d_rare = [int(np.argmin(priors[p])) for p in (0, 1)]
    d_comm = [int(np.argmax(priors[p])) for p in (0, 1)]

    root_by_pd = {}
    for p in (0, 1):
        for d in range(SIDES):
            roots = np.asarray(
                [i for i in range(NI) if before_raw[i] < 0 and player[i] == p and inf_die[i] == d],
                dtype=np.int64,
            )
            assert len(roots) >= 1, f"No root infosets for seat {p}, die {d}!"
            root_by_pd[(p, d)] = roots

    return dict(
        A=A,
        NI=NI,
        L=L,
        steps=steps,
        player=player,
        inputs=inputs,
        inf_die=inf_die,
        legal=legal,
        legal_counts=legal_counts,
        choice_mask=choice_mask,
        chance=chance,
        chance_sum=chance_sum,
        value=value,
        slots=slots,
        valid=valid,
        last=last,
        before=before,
        before_raw=before_raw,
        levels=levels,
        leaf_dice=leaf_dice,
        priors=priors,
        d_rare=d_rare,
        d_comm=d_comm,
        root_by_pd=root_by_pd,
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


def die_face_regret_decomposition(gd: dict, policy) -> dict:
    """Exact Critique B2 seat-specific own-hand regret decomposition.

    For each player p in {0, 1} and die face d in {0, 1, 2, 3}:
      reg_p(d; pi) = BR_p(pi_{1-p} | d_p = d) - u_p(pi | d_p = d)
    computed by restricting the bottom-up BR and eval root sums to player p's
    root infosets with die d. Asserts exact additive parity with np_nash_conv.
    """
    import numpy as np

    NI, A = gd["NI"], gd["A"]
    plan = np_plan(gd, policy)
    reg = np.zeros((2, SIDES), dtype=np.float64)

    for p in (0, 1):
        pay = (gd["value"] if p == 0 else -gd["value"]) * gd["chance"] * plan[gd["last"][1 - p]]
        g_br = np.zeros(NI * A + 1, dtype=np.float64)
        g_ev = np.zeros(NI * A + 1, dtype=np.float64)
        np.add.at(g_br, gd["last"][p], pay)
        np.add.at(g_ev, gd["last"][p], pay)
        for level in reversed(gd["levels"]):
            mine = level[gd["player"][level] == p]
            if len(mine) == 0:
                continue
            br_vals = np.where(gd["legal"][mine], g_br[:-1].reshape(NI, A)[mine], -math.inf).max(axis=1)
            ev_vals = np.sum(
                np.where(gd["legal"][mine], g_ev[:-1].reshape(NI, A)[mine] * policy[mine], 0.0),
                axis=1,
            )
            if len(level) > 0 and np.all(gd["before_raw"][mine] < 0):
                for d in range(SIDES):
                    mask_d = gd["inf_die"][mine] == d
                    if np.any(mask_d):
                        reg[p, d] += float(np.sum(br_vals[mask_d] - ev_vals[mask_d]))
            else:
                # Handle mixed root/non-root levels robustly
                is_root = gd["before_raw"][mine] < 0
                non_root = mine[~is_root]
                if len(non_root) > 0:
                    np.add.at(g_br, gd["before"][non_root], br_vals[~is_root])
                    np.add.at(g_ev, gd["before"][non_root], ev_vals[~is_root])
                if np.any(is_root):
                    roots = mine[is_root]
                    r_br = br_vals[is_root]
                    r_ev = ev_vals[is_root]
                    for d in range(SIDES):
                        mask_d = gd["inf_die"][roots] == d
                        if np.any(mask_d):
                            reg[p, d] += float(np.sum(r_br[mask_d] - r_ev[mask_d]))

    nc_ref = np_nash_conv(gd, policy)
    nc_sum = 0.5 * float(reg.sum())
    parity_err = abs(nc_sum - nc_ref)
    assert parity_err <= 1e-14, f"B2 die-face regret parity err={parity_err:.3e} > 1e-14!"
    assert np.all(reg >= -1e-13), f"Negative own-hand regret encountered: {reg}"

    priors = gd["priors"]
    d_rare = gd["d_rare"]
    d_comm = gd["d_comm"]
    ece_rare = 0.5 * float(reg[0, d_rare[0]] + reg[1, d_rare[1]])
    ce_rare = 0.5 * float(reg[0, d_rare[0]] / priors[0, d_rare[0]] + reg[1, d_rare[1]] / priors[1, d_rare[1]])
    ece_comm = 0.5 * float(reg[0, d_comm[0]] + reg[1, d_comm[1]])
    ce_comm = 0.5 * float(reg[0, d_comm[0]] / priors[0, d_comm[0]] + reg[1, d_comm[1]] / priors[1, d_comm[1]])
    return dict(
        parity_err=parity_err,
        nc_ref=nc_ref,
        reg=reg,
        ece_rare=ece_rare,
        ce_rare=ce_rare,
        ece_common=ece_comm,
        ce_common=ce_comm,
    )


def policy_choice_diagnostics(gd: dict, policy) -> dict:
    """Model-free choice-infoset diagnostics over the 512 choice infosets."""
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
    """Scan all prior results/*.csv for any integer seed in [lo, hi]."""
    found: set[int] = set()
    pat = re.compile(r"\b(1237\d{3})\b")
    for p in sorted(RESULTS_DIR.glob("*.csv")):
        if p.name.startswith("th59-"):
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
        gen = generator_for_seed(seed)
        name = f"ld4_{args.mode}_{seed}"
        json_path = out_dir / f"{name}.json"
        t71_views.prepare(gen, str(json_path), exe=FROZEN_VIEWS)

        gd = load_game_np(json_path)
        ni = gd["NI"]
        choice_ni = int(gd["choice_mask"].sum())
        a_cnt = gd["A"]
        l_cnt = gd["L"]
        chance_sum = gd["chance_sum"]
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
        assert abs(chance_sum - EXPECTED_CHANCE_SUM) < 1e-6, f"{gen}: sum(chance)={chance_sum} != {EXPECTED_CHANCE_SUM}"
        assert abs(v_range - EXPECTED_RANGE) < 1e-6, f"{gen}: range={v_range} != {EXPECTED_RANGE}"

        # Quick B2 parity check on uniform policy during selection
        decomp = die_face_regret_decomposition(gd, uniform)
        assert decomp["parity_err"] <= 1e-14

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
                game_seed=seed,
                generator=gen,
                json_path=str(json_path).replace("\\", "/"),
                sha256=sha,
                NI=ni,
                choice_infosets=choice_ni,
                A=a_cnt,
                L=l_cnt,
                chance_sum=f"{chance_sum:.12f}",
                range=f"{v_range:.12f}",
                value_min=f"{v_min:.12f}",
                value_max=f"{v_max:.12f}",
                nc_uniform=f"{nc_unif:.12f}",
                p0_min=f"{float(gd['priors'][0].min()):.8f}",
                p0_max=f"{float(gd['priors'][0].max()):.8f}",
                p1_min=f"{float(gd['priors'][1].min()):.8f}",
                p1_max=f"{float(gd['priors'][1].max()):.8f}",
                d_rare_p0=gd["d_rare"][0],
                d_comm_p0=gd["d_comm"][0],
                d_rare_p1=gd["d_rare"][1],
                d_comm_p1=gd["d_comm"][1],
            )
        )
        print(
            f"  [ACCEPT {args.mode}] {name} | seed={seed} | nc_unif={nc_unif:.6f} | "
            f"p0=[{gd['priors'][0].min():.4f},{gd['priors'][0].max():.4f}] "
            f"p1=[{gd['priors'][1].min():.4f},{gd['priors'][1].max():.4f}] | sha={sha[:12]}",
            flush=True,
        )

    assert len(accepted) == count, f"Only accepted {len(accepted)}/{count} games in [{seed_lo}, {seed_hi}]"
    assert len({r["sha256"] for r in accepted}) == count, "Duplicate SHA-256 within accepted games!"
    write_csv(manifest_path, accepted, MANIFEST_COLUMNS)
    print(f"[SELECT {args.mode}] DONE n={len(accepted)} rejected={rejected} -> {manifest_path}", flush=True)


# ==============================================================================
# PART 4: Training runner (t29-torch venv; unmodified t94_trainer.learn)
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
        f"touch:0,avg:{float(avg)},avg_from:{int(avg_from)},rate:{LOCKED_LR0},"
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
    games: int = LOCKED_GAMES_PER_PASS,
    end: float = LOCKED_END,
):
    """Run one arm directly through unmodified t94_trainer.learn."""
    import t29_learn as L
    import t94_trainer as T

    o = make_arm_options(arm, share=share, games=games, avg=avg, avg_from=avg_from, end=end)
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
        lr0=LOCKED_LR0,
        end=LOCKED_END,
        clip=LOCKED_CLIP,
        norm=LOCKED_NORM,
        avg=LOCKED_AVG,
        avg_from=avg_from,
        games_per_pass=LOCKED_GAMES_PER_PASS,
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
            games=LOCKED_GAMES_PER_PASS,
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
            ref=arm["ref"],
            every=arm["every"],
            decay=arm["decay"],
            alpha=arm["alpha"],
            clip=arm["clip"],
            seeds=arm_entry,
        )

        end_rows = [r for r in norm_rows if r["t"] == passes]
        raw_end = math.exp(sum(math.log(max(r["level"], FLOOR)) for r in end_rows) / len(end_rows))
        ema_end = (
            math.exp(sum(math.log(max(r["ema_level"], FLOOR)) for r in end_rows) / len(end_rows))
            if all(r["ema_level"] is not None for r in end_rows)
            else math.nan
        )
        print(
            f"  [T59] {name} | {arm_name:13s} | t{passes} raw={raw_end:.4e} ema={ema_end:.4e} | cpu={cpu_s_arm:.2f}s",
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
                    ref=arm["ref"],
                    every=arm["every"],
                    decay="" if arm["decay"] is None else arm["decay"],
                    alpha=arm["alpha"],
                    clip=arm["clip"],
                    lam=LOCKED_LAMBDA,
                    share=LOCKED_SHARE,
                    passes=passes,
                    avg=LOCKED_AVG,
                    avg_from=avg_from,
                    games_per_pass=LOCKED_GAMES_PER_PASS,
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
        f"th59_run train: {len(games)} games, workers={workers}, passes={passes}, "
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
    max_t29_err = max_ema_t29_err = max_mix_err = max_ema_mix_err = max_csv_err = max_b2_err = 0.0

    for mr in main_mf.itertuples():
        g_name = str(mr.game)
        g_seed = int(mr.game_seed)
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

                # Critique B2 exact seat-specific die-face regret decomposition
                b2_ema = die_face_regret_decomposition(gd, eck_pol[1000])
                b2_raw = die_face_regret_decomposition(gd, ck_pol[1000])
                max_b2_err = max(max_b2_err, b2_ema["parity_err"], b2_raw["parity_err"])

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
                    ece_rare_ema=b2_ema["ece_rare"],
                    ce_rare_ema=b2_ema["ce_rare"],
                    ece_common_ema=b2_ema["ece_common"],
                    ce_common_ema=b2_ema["ce_common"],
                    log_ece_rare_ema=math.log(max(b2_ema["ece_rare"], FLOOR)),
                    log_ce_rare_ema=math.log(max(b2_ema["ce_rare"], FLOOR)),
                    log_ece_common_ema=math.log(max(b2_ema["ece_common"], FLOOR)),
                    log_ce_common_ema=math.log(max(b2_ema["ce_common"], FLOOR)),
                    ece_rare_raw=b2_raw["ece_rare"],
                    ce_rare_raw=b2_raw["ce_rare"],
                    ece_common_raw=b2_raw["ece_common"],
                    ce_common_raw=b2_raw["ce_common"],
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
        "ece_rare_ema", "ce_rare_ema", "ece_common_ema", "ce_common_ema",
        "log_ece_rare_ema", "log_ce_rare_ema", "log_ece_common_ema", "log_ce_common_ema",
        "ece_rare_raw", "ce_rare_raw", "ece_common_raw", "ce_common_raw",
        "low_mass_1e3_raw_t1000", "low_mass_1e3_ema_t1000", "low_mass_1e3_ema_mix",
        "entropy_raw_t1000", "entropy_ema_t1000", "entropy_ema_mix",
        "spread_t1000", "norm_bites", "moved20",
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
            res["verdict"] = verdict_d(res)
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

    def d4_log_pair(p_mat):
        # D4 = (ema99_a25 / every100_a25) / (ema99_a10 / every100_a10)
        ln = p_mat["ema99_a25"].values - p_mat["every100_a25"].values
        ld = p_mat["ema99_a10"].values - p_mat["every100_a10"].values
        return ln, ld

    # Primary D1-D4 at t=1,000 passive EMA
    d_verdicts = {}
    p_ema = piv("log_ema_t1000")
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        res = add_c(f"{d_id}_{na}_over_{da}_ema_t1000", "primary", "ema_t1000", na, da, p_ema[na].values, p_ema[da].values, add_verdict=True)
        d_verdicts[d_id] = res["verdict"]
    d4_ln, d4_ld = d4_log_pair(p_ema)
    res_d4 = add_c("D4_interaction_ema_t1000", "primary", "ema_t1000", "ema99_a25/every100_a25", "ema99_a10/every100_a10", d4_ln, d4_ld, add_verdict=True)
    d_verdicts["D4"] = res_d4["verdict"]

    combined = map_combined_outcome(d_verdicts["D1"], d_verdicts["D2"], d_verdicts["D3"])

    # Co-reported best-pass yardstick: min_{t >= 200} ema_nc(t)
    p_best = piv("log_best_ema")
    best_verdicts = {}
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        res = add_c(f"{d_id}_{na}_over_{da}_best_ema_nc", "best_pass", "best_ema_nc", na, da, p_best[na].values, p_best[da].values, add_verdict=True)
        best_verdicts[d_id] = res["verdict"]
    d4_ln_b, d4_ld_b = d4_log_pair(p_best)
    res_d4_b = add_c("D4_interaction_best_ema_nc", "best_pass", "best_ema_nc", "ema99_a25/every100_a25", "ema99_a10/every100_a10", d4_ln_b, d4_ld_b, add_verdict=True)
    best_verdicts["D4"] = res_d4_b["verdict"]

    # Raw final-pass (t=1,000) D1-D4 & secondary arm pairs
    p_raw = piv("log_raw_t1000")
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        add_c(f"{d_id}_{na}_over_{da}_raw_t1000", "secondary", "raw_t1000", na, da, p_raw[na].values, p_raw[da].values)
    d4_ln_r, d4_ld_r = d4_log_pair(p_raw)
    add_c("D4_interaction_raw_t1000", "secondary", "raw_t1000", "ema99_a25/every100_a25", "ema99_a10/every100_a10", d4_ln_r, d4_ld_r)

    for na, da in SECONDARY_PAIRS:
        add_c(f"{na}_over_{da}_ema_t1000", "secondary", "ema_t1000", na, da, p_ema[na].values, p_ema[da].values)
        add_c(f"{na}_over_{da}_best_ema_nc", "secondary", "best_ema_nc", na, da, p_best[na].values, p_best[da].values)
        add_c(f"{na}_over_{da}_raw_t1000", "secondary", "raw_t1000", na, da, p_raw[na].values, p_raw[da].values)

    # ema / raw gain per arm
    for arm in ARM_NAMES:
        add_c(f"{arm}_ema_over_raw_t1000", "ema_vs_raw", "t1000", f"{arm}(ema)", f"{arm}(raw)", p_ema[arm].values, p_raw[arm].values)

    # 4-ckpt plan mix {700, 800, 900, 1000}
    p_mix = piv("log_mix")
    p_emix = piv("log_ema_mix")
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        add_c(f"{d_id}_{na}_over_{da}_ema_mix", "plan_mix", "ema_mix", na, da, p_emix[na].values, p_emix[da].values)
        add_c(f"{d_id}_{na}_over_{da}_raw_mix", "plan_mix", "raw_mix", na, da, p_mix[na].values, p_mix[da].values)
    add_c("D4_interaction_ema_mix", "plan_mix", "ema_mix", "ema99_a25/every100_a25", "ema99_a10/every100_a10", *d4_log_pair(p_emix))
    add_c("D4_interaction_raw_mix", "plan_mix", "raw_mix", "ema99_a25/every100_a25", "ema99_a10/every100_a10", *d4_log_pair(p_mix))

    # B2 die-face regret decomposition ratios (D1-D3 + every100_a25/every100_a10)
    for col in ("log_ece_rare_ema", "log_ce_rare_ema", "log_ece_common_ema", "log_ce_common_ema"):
        p_b2 = piv(col)
        metric_name = col.replace("log_", "")
        for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
            add_c(f"{d_id}_{na}_over_{da}_{metric_name}", "die_regret", metric_name, na, da, p_b2[na].values, p_b2[da].values)
        add_c(f"every100_a25_over_every100_a10_{metric_name}", "die_regret", metric_name, "every100_a25", "every100_a10", p_b2["every100_a25"].values, p_b2["every100_a10"].values)

    # Checkpoint trajectory D1-D4
    for ck in SAVE_CKPTS:
        if ck == LOCKED_PASSES:
            continue
        p_e_ck = piv(f"log_ema_t{ck}")
        for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
            add_c(f"{d_id}_{na}_over_{da}_ema_t{ck}", "trajectory", f"ema_t{ck}", na, da, p_e_ck[na].values, p_e_ck[da].values)
        add_c(f"D4_interaction_ema_t{ck}", "trajectory", f"ema_t{ck}", "ema99_a25/every100_a25", "ema99_a10/every100_a10", *d4_log_pair(p_e_ck))

    # FLOOR=1e-12 sensitivity
    p_ema_f12 = piv("log_ema_t1000_f12")
    p_best_f12 = piv("log_best_ema_f12")
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        add_c(f"{d_id}_{na}_over_{da}_ema_t1000_f12", "sensitivity_f12", "ema_t1000_f12", na, da, p_ema_f12[na].values, p_ema_f12[da].values)
        add_c(f"{d_id}_{na}_over_{da}_best_ema_nc_f12", "sensitivity_f12", "best_ema_nc_f12", na, da, p_best_f12[na].values, p_best_f12[da].values)
    add_c("D4_interaction_ema_t1000_f12", "sensitivity_f12", "ema_t1000_f12", "ema99_a25/every100_a25", "ema99_a10/every100_a10", *d4_log_pair(p_ema_f12))
    add_c("D4_interaction_best_ema_nc_f12", "sensitivity_f12", "best_ema_nc_f12", "ema99_a25/every100_a25", "ema99_a10/every100_a10", *d4_log_pair(p_best_f12))

    # Arithmetic sensitivity
    p_ar_ema = piv("ema_t1000")
    p_ar_raw = piv("raw_t1000")
    p_ar_best = piv("best_ema_nc")
    arith_sens = {}
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        arith_sens[f"{d_id}_ema_t1000"] = paired_arith_diff_ci(p_ar_ema[na].values, p_ar_ema[da].values)
        arith_sens[f"{d_id}_best_ema_nc"] = paired_arith_diff_ci(p_ar_best[na].values, p_ar_best[da].values)
        arith_sens[f"{d_id}_raw_t1000"] = paired_arith_diff_ci(p_ar_raw[na].values, p_ar_raw[da].values)

    # Arm-level summaries
    arm_summary = {}
    for a in ARM_NAMES:
        sa = per_game[per_game["arm"] == a]
        arm_summary[a] = dict(
            ref=ARM_BY_NAME[a]["ref"],
            every=ARM_BY_NAME[a]["every"],
            decay=ARM_BY_NAME[a]["decay"],
            alpha=float(ARM_BY_NAME[a]["alpha"]),
            gm_ema_t1000=float(math.exp(sa["log_ema_t1000"].mean())),
            gm_raw_t1000=float(math.exp(sa["log_raw_t1000"].mean())),
            gm_best_ema_nc=float(math.exp(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            gm_ema_mix=float(math.exp(sa["log_ema_mix"].mean())),
            gm_raw_mix=float(math.exp(sa["log_mix"].mean())),
            gm_ece_rare_ema=float(math.exp(sa["log_ece_rare_ema"].mean())),
            gm_ce_rare_ema=float(math.exp(sa["log_ce_rare_ema"].mean())),
            gm_ece_common_ema=float(math.exp(sa["log_ece_common_ema"].mean())),
            gm_ce_common_ema=float(math.exp(sa["log_ce_common_ema"].mean())),
            mean_low_mass_1e3_raw_t1000=float(sa["low_mass_1e3_raw_t1000"].mean()),
            mean_low_mass_1e3_ema_t1000=float(sa["low_mass_1e3_ema_t1000"].mean()),
            mean_low_mass_1e3_ema_mix=float(sa["low_mass_1e3_ema_mix"].mean()),
            mean_entropy_raw_t1000=float(sa["entropy_raw_t1000"].mean()),
            mean_entropy_ema_t1000=float(sa["entropy_ema_t1000"].mean()),
            mean_entropy_ema_mix=float(sa["entropy_ema_mix"].mean()),
            mean_spread_t1000=float(sa["spread_t1000"].mean()),
            mean_norm_bites=float(sa["norm_bites"].mean()),
            mean_moved20=float(sa["moved20"].mean()),
            traj_gm_ema={str(ck): float(math.exp(sa[f"log_ema_t{ck}"].mean())) for ck in SAVE_CKPTS},
            traj_gm_raw={str(ck): float(math.exp(sa[f"log_raw_t{ck}"].mean())) for ck in SAVE_CKPTS},
        )

    # Timing summary from game CSVs
    cpu_by_arm = raw.groupby(["game", "arm"])["cpu_s_arm"].first().groupby("arm").sum().to_dict()
    cpu_summary = dict(
        cpu_s_by_arm={k: float(v) for k, v in cpu_by_arm.items()},
        cpu_s_game=float(raw.groupby("game")["cpu_s_game"].first().sum()),
    )

    per_game_ratios = []
    for g in order:
        rec = dict(game=g)
        for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
            rec[f"{d_id}_ema_t1000"] = float(math.exp(p_ema.loc[g, na] - p_ema.loc[g, da]))
            rec[f"{d_id}_best_ema_nc"] = float(math.exp(p_best.loc[g, na] - p_best.loc[g, da]))
            rec[f"{d_id}_raw_t1000"] = float(math.exp(p_raw.loc[g, na] - p_raw.loc[g, da]))
        rec["D4_ema_t1000"] = float(math.exp((p_ema.loc[g, "ema99_a25"] - p_ema.loc[g, "every100_a25"]) - (p_ema.loc[g, "ema99_a10"] - p_ema.loc[g, "every100_a10"])))
        rec["D4_best_ema_nc"] = float(math.exp((p_best.loc[g, "ema99_a25"] - p_best.loc[g, "every100_a25"]) - (p_best.loc[g, "ema99_a10"] - p_best.loc[g, "every100_a10"])))
        per_game_ratios.append(rec)

    divergence_flags = {d_id: (d_verdicts[d_id] != best_verdicts[d_id]) for d_id in PRIMARY_IDS}

    summary = dict(
        topic="T59",
        family="liars-dice:4+skew:0.5:<seed>+noise:0.02:<seed>",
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
            max_b2_err=max_b2_err,
        ),
        primary_verdicts_t1000=d_verdicts,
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

    print(f"[READ T59] Combined outcome (t=1,000 primary): {combined['summary']}", flush=True)
    print(f"[READ T59] Full tuple (D1, D2, D3, D4) at t=1,000: {tuple(d_verdicts[k] for k in PRIMARY_IDS)}", flush=True)
    for d_id, na, da in PRIMARY_SIMPLE_CONTRASTS:
        c1 = contrasts[f"{d_id}_{na}_over_{da}_ema_t1000"]
        c2 = contrasts[f"{d_id}_{na}_over_{da}_best_ema_nc"]
        print(
            f"  {d_id} ({na}/{da}): t1000={c1['ratio']:.4f} [{c1['ci_lo']:.4f}, {c1['ci_hi']:.4f}] "
            f"wins={c1['wins']}/8 p={c1['p_two_sided']:.4g} {c1['verdict']} | "
            f"best={c2['ratio']:.4f} [{c2['ci_lo']:.4f}, {c2['ci_hi']:.4f}] "
            f"wins={c2['wins']}/8 p={c2['p_two_sided']:.4g} {c2['verdict']}",
            flush=True,
        )
    c4 = contrasts["D4_interaction_ema_t1000"]
    c4b = contrasts["D4_interaction_best_ema_nc"]
    print(
        f"  D4 (interaction): t1000={c4['ratio']:.4f} [{c4['ci_lo']:.4f}, {c4['ci_hi']:.4f}] "
        f"wins={c4['wins']}/8 p={c4['p_two_sided']:.4g} {c4['verdict']} | "
        f"best={c4b['ratio']:.4f} [{c4b['ci_lo']:.4f}, {c4b['ci_hi']:.4f}] "
        f"wins={c4b['wins']}/8 p={c4b['p_two_sided']:.4g} {c4b['verdict']}",
        flush=True,
    )
    print(
        f"[READ T59] Parity: t29={max_t29_err:.3e} ema_t29={max_ema_t29_err:.3e} "
        f"mix={max_mix_err:.3e} csv={max_csv_err:.3e} b2={max_b2_err:.3e}",
        flush=True,
    )
    print(f"[READ T59] Wrote {games_out}, {sum_csv_out}, {sum_json_out}", flush=True)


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
    pr.add_argument("--out-prefix", default=str(RESULTS_DIR / "th59"))

    args = p.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
