"""Topic T61: Never-Taught Branch Generalization — Whole-Branch vs Random-Infoset Holdout in Small Networks.

Zero edits to shared trainers (t29_learn.py, t94_trainer.py), frozen t71/bin executables,
or any prior experiment file.

Subcommands:
  - select: compile game JSONs via t71_views.prepare, solve exact float64 NE pi* (<= 1e-6)
            in pure NumPy PCFR+/HalfPCFR+/LCFR, assert branch sizes & nc_branch(uniform) >= 0.01 (cfr-lab venv)
  - train:  train t29_learn.Network (width=64, GELU) via full-batch Adam (linear LR 3e-3 -> 3e-4,
            1500 steps) on arms {full, rand_drop, branch_drop} + uniform baseline, evaluate
            float64 overflow-free KL, TV, reach-weighted KL, and grafted nash_conv (t29-torch venv)
  - read:   aggregate R=2 seeds per game (geomean, FLOOR=1e-9), df=7 paired 95% t-CIs,
            H1-H4 verdicts (±20% bands), R1-R6 exhaustive 81/81 partition, secondaries,
            and export CSV/JSON (cfr-lab venv)

CLI:
    python th61_run.py select --mode {trial,main} [--out-dir DIR]
    python th61_run.py train  --manifest PATH --out DIR [--steps N] [--workers K] [--force]
    python th61_run.py read   --runs-dir DIR --main-manifest PATH --trial-manifest PATH --out-prefix PATH
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/theory/t61")

FROZEN_VIEWS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")

# Reserved seed ranges (topics/theory/used-games.md)
DOMAINS = {
    "A": dict(
        name="goofspiel4",
        prefix="goofspiel:4:info=winners+noise:0.2:",
        suffix="",
        ni=738,
        choice=162,
        a=4,
        l=576,
        branch_size=34,
        main_start=1240000,
        main_max=1240399,
        main_count=8,
        trial_start=1240900,
        trial_max=1240949,
        trial_count=1,
        train_seeds=(1240801, 1240802),
    ),
    "B": dict(
        name="liarsdice4",
        prefix="liars-dice:4+skew:0.5:",
        suffix="+noise:0.02:",
        ni=1024,
        choice=512,
        a=9,
        l=4080,
        branch_size=128,
        main_start=1240400,
        main_max=1240799,
        main_count=8,
        trial_start=1240950,
        trial_max=1240999,
        trial_count=1,
        train_seeds=(1240803, 1240804),
    ),
}

NE_TOL = 1e-6
MIN_NC_BRANCH_UNIFORM = 0.01
ACTIVE_REACH_EPS = 1e-6
LOCKED_STEPS = 1500
LOCKED_LR0 = 3e-3
LOCKED_LR1 = 3e-4
LOCKED_BETAS = (0.9, 0.999)
FLOOR = 1e-9
FLOOR_SENS = 1e-12
RATIO_BETTER = 0.80
RATIO_WORSE = 1.25
WINS_BETTER = 6
WINS_WORSE = 2
T_CRIT_DF7 = 2.3646242510102993  # scipy.stats.t.ppf(0.975, df=7)

DEFAULT_TRIAL_DIR = HOME / "trial"
DEFAULT_MAIN_DIR = HOME / "main"
DEFAULT_TRIAL_MANIFEST = DEFAULT_TRIAL_DIR / "trial_manifest.csv"
DEFAULT_MAIN_MANIFEST = DEFAULT_MAIN_DIR / "main_manifest.csv"

MANIFEST_COLUMNS = [
    "domain",
    "domain_name",
    "mode",
    "game_idx",
    "game",
    "game_seed",
    "sha256",
    "ni",
    "choice",
    "a",
    "l",
    "branch_size",
    "nc_star",
    "nc_branch_uniform",
    "reach_pi_star_B",
    "active_B_frac",
    "solver_name",
    "solver_iters",
    "solve_s",
    "json_path",
    "sol_path",
]


def game_string(domain: str, seed: int) -> str:
    d = DOMAINS[domain]
    if domain == "A":
        return f"{d['prefix']}{seed}"
    return f"{d['prefix']}{seed}{d['suffix']}{seed}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_prior_integer_seeds(results_dir: Path, lo: int, hi: int) -> set[int]:
    """Scan results/*.csv for integer seed-like tokens in [lo, hi]."""
    hits = set()
    if not results_dir.exists():
        return hits
    pat = re.compile(r"\b(\d{7})\b")
    for p in results_dir.glob("*.csv"):
        if p.name.startswith("th61-"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in pat.findall(txt):
            v = int(m)
            if lo <= v <= hi:
                hits.add(v)
    return hits


def branch_indices_from_json(domain: str, g: dict) -> list[int]:
    """Exact contiguous held-out branch B indices on choice infosets."""
    legal = g["legal"]
    inputs = g["inputs"]
    ni = len(g["player"])
    if domain == "A":
        # Goofspiel-4: own Round-0 bid = card 1 -> inputs[i, 9] == 1 (rounds r in {1, 2})
        b = [i for i in range(ni) if len(legal[i]) > 1 and inputs[i][9] == 1]
    elif domain == "B":
        # Liar's Dice-4: P1's opening bid = 1x2 -> inputs[i, 5] == 0 and inputs[i, 6] == 1
        b = [i for i in range(ni) if len(legal[i]) > 1 and inputs[i][5] == 0 and inputs[i][6] == 1]
    else:
        raise ValueError(f"Unknown domain: {domain}")
    return b


def choice_indices_from_json(g: dict) -> list[int]:
    return [i for i, leg in enumerate(g["legal"]) if len(leg) > 1]


def random_holdout_indices(choice_idx: list[int], k: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return sorted(rng.sample(choice_idx, k))


# ---------------------------------------------------------------------------
# Pure-NumPy exact game representation & alternating PCFR+/LCFR solver
# ---------------------------------------------------------------------------

def load_game_np(path: Path | str) -> dict:
    import numpy as np

    g = json.loads(Path(path).read_text(encoding="utf-8"))
    a = int(g["actions"])
    ni = len(g["player"])
    player = np.asarray(g["player"], dtype=np.int64)
    legal = np.zeros((ni, a), dtype=bool)
    for i, kinds in enumerate(g["legal"]):
        legal[i, kinds] = True
    legal_count = legal.sum(axis=1)
    choice_idx = np.nonzero(legal_count > 1)[0]
    chance = np.asarray(g["chance"], dtype=np.float64)
    value = np.asarray(g["value"], dtype=np.float64)
    l_cnt = len(value)
    pad = ni * a
    before = np.asarray([b if b >= 0 else pad for b in g["before"]], dtype=np.int64)
    last0 = np.asarray([leaf[0][-1] if leaf[0] else pad for leaf in g["own"]], dtype=np.int64)
    last1 = np.asarray([leaf[1][-1] if leaf[1] else pad for leaf in g["own"]], dtype=np.int64)

    depth = np.zeros(ni, dtype=np.int64)
    for i in range(ni):
        b, d = g["before"][i], 0
        while b >= 0:
            b, d = g["before"][b // a], d + 1
        depth[i] = d
    max_d = int(depth.max()) if ni else 0
    levels = [np.nonzero(depth == d)[0] for d in range(max_d + 1)]
    levels_p = [
        [lvl[player[lvl] == 0] for lvl in levels],
        [lvl[player[lvl] == 1] for lvl in levels],
    ]
    a_arange = np.arange(a, dtype=np.int64)
    level_slots = [lvl[:, None] * a + a_arange[None, :] for lvl in levels]
    level_before = [before[lvl] for lvl in levels]

    # Collect (leaf, infoset) pairs for exact infoset reach computation under any policy
    d_leaves = []
    d_infosets = []
    for lf, leaf in enumerate(g["own"]):
        for p in (0, 1):
            for slot in leaf[p]:
                d_leaves.append(lf)
                d_infosets.append(slot // a)
    d_leaf = np.asarray(d_leaves, dtype=np.int64)
    d_infoset = np.asarray(d_infosets, dtype=np.int64)

    return dict(
        raw=g,
        A=a,
        NI=ni,
        L=l_cnt,
        pad=pad,
        player=player,
        legal=legal,
        legal_f=legal.astype(np.float64),
        legal_count=legal_count,
        choice_idx=choice_idx,
        inputs=np.asarray(g["inputs"], dtype=np.float32),
        chance=chance,
        value=value,
        before=before,
        last=(last0, last1),
        levels=levels,
        levels_p=levels_p,
        level_slots=level_slots,
        level_before=level_before,
        d_leaf=d_leaf,
        d_infoset=d_infoset,
        uniform=legal.astype(np.float64) / legal_count[:, None],
    )


def plan_np(gnp: dict, policy) -> "np.ndarray":
    import numpy as np

    x = np.zeros(gnp["pad"] + 1, dtype=np.float64)
    x[-1] = 1.0
    for lvl, slots, bef in zip(gnp["levels"], gnp["level_slots"], gnp["level_before"]):
        x[slots] = x[bef][:, None] * policy[lvl]
    return x


def policy_from_plan_np(gnp: dict, plan) -> "np.ndarray":
    import numpy as np

    x = plan[:-1].reshape(gnp["NI"], gnp["A"])
    total = x.sum(axis=1, keepdims=True)
    return np.where(total > 0.0, x / np.maximum(total, 1e-300), gnp["uniform"])


def nash_conv_np(gnp: dict, policy) -> float:
    import numpy as np

    plan = plan_np(gnp, policy)
    ni, a, pad = gnp["NI"], gnp["A"], gnp["pad"]
    legal = gnp["legal"]
    chance, val = gnp["chance"], gnp["value"]
    last = gnp["last"]
    before = gnp["before"]
    total = 0.0
    for p in (0, 1):
        u_leaf = (val if p == 0 else -val) * chance * plan[last[1 - p]]
        g = np.bincount(last[p], weights=u_leaf, minlength=pad + 1).astype(np.float64, copy=False)
        g_mat = g[:-1].reshape(ni, a)
        for mine in reversed(gnp["levels_p"][p]):
            if mine.size == 0:
                continue
            q = g_mat[mine]
            best = np.where(legal[mine], q, -np.inf).max(axis=1)
            np.add.at(g, before[mine], best)
        total += float(g[-1])
    return total / 2.0


def infoset_reach_np(gnp: dict, policy) -> "np.ndarray":
    import numpy as np

    plan = plan_np(gnp, policy)
    leaf_reach = gnp["chance"] * plan[gnp["last"][0]] * plan[gnp["last"][1]]
    return np.bincount(gnp["d_infoset"], weights=leaf_reach[gnp["d_leaf"]], minlength=gnp["NI"]).astype(np.float64)


def _regret_match_np(reg, legal_f, uniform):
    import numpy as np

    pos = np.maximum(reg, 0.0) * legal_f
    s = pos.sum(axis=1, keepdims=True)
    return np.where(s > 0.0, pos / np.maximum(s, 1e-300), uniform)


def _cfv_player_np(gnp: dict, p: int, pi, plan_opp, out_r, out_plan_p):
    """Compute exact counterfactual immediate regret for player p given current policy pi and opp plan."""
    import numpy as np

    ni, a, pad = gnp["NI"], gnp["A"], gnp["pad"]
    legal_f = gnp["legal_f"]
    before = gnp["before"]
    u_leaf = (gnp["value"] if p == 0 else -gnp["value"]) * gnp["chance"] * plan_opp[gnp["last"][1 - p]]
    g = np.bincount(gnp["last"][p], weights=u_leaf, minlength=pad + 1).astype(np.float64, copy=False)
    g_mat = g[:-1].reshape(ni, a)
    for mine in reversed(gnp["levels_p"][p]):
        if mine.size == 0:
            continue
        q = g_mat[mine]
        v = (q * pi[mine]).sum(axis=1)
        out_r[mine] = (q - v[:, None]) * legal_f[mine]
        np.add.at(g, before[mine], v)
    if out_plan_p is not None:
        out_plan_p[:] = plan_np(gnp, pi)


def solve_ne_np(gnp: dict, tol: float = NE_TOL, max_iters: int = 100000, check_every: int = 50) -> tuple:
    """Solve exact float64 NE pi* via alternating Predictive CFR+ (PCFR+), with DCFR+ fallback.

    Returns (pi_star, nc_star, solver_name, iters).
    """
    import numpy as np

    ni, a = gnp["NI"], gnp["A"]
    legal_f = gnp["legal_f"]
    uniform = gnp["uniform"]
    player = gnp["player"]
    p_mask = [player == 0, player == 1]

    # Try alternating PCFR+ first (linear strategy weight t, RM+ with prediction)
    r_cum = np.zeros((ni, a), dtype=np.float64)
    r_last = np.zeros((ni, a), dtype=np.float64)
    plan_avg = np.zeros(gnp["pad"] + 1, dtype=np.float64)
    pi = uniform.copy()
    plan_cur = plan_np(gnp, pi)
    r_tmp = np.zeros((ni, a), dtype=np.float64)

    best_nc = float("inf")
    best_pi = None
    best_iter = 0

    for t in range(1, max_iters + 1):
        w = float(t)
        for p in (0, 1):
            # Predictive strategy for player p
            idx = p_mask[p]
            pi[idx] = _regret_match_np(r_cum[idx] + r_last[idx], legal_f[idx], uniform[idx])
            plan_p = plan_np(gnp, pi)
            # Update opponent's strategy? No, alternating: update p's regret against opp's plan
            _cfv_player_np(gnp, p, pi, plan_p, r_tmp, None)
            r_last[idx] = r_tmp[idx]
            r_cum[idx] = np.maximum(0.0, r_cum[idx] + r_tmp[idx])
            # Accumulate average plan for player p
            if p == 0:
                plan_cur = plan_p
            else:
                plan_avg += w * plan_p
        if t % check_every == 0 or t in (10, 25):
            pi_avg = policy_from_plan_np(gnp, plan_avg)
            nc = nash_conv_np(gnp, pi_avg)
            if nc < best_nc:
                best_nc = nc
                best_pi = pi_avg
                best_iter = t
            if nc <= tol:
                return pi_avg, nc, "PCFR+", t

    # Fallback: alternating CFR+ with quadratic averaging (t^2) for stubborn games
    r_cum = np.zeros((ni, a), dtype=np.float64)
    plan_avg = np.zeros(gnp["pad"] + 1, dtype=np.float64)
    pi = uniform.copy()
    for t in range(1, max_iters + 1):
        for p in (0, 1):
            idx = p_mask[p]
            pi[idx] = _regret_match_np(r_cum[idx], legal_f[idx], uniform[idx])
            plan_p = plan_np(gnp, pi)
            _cfv_player_np(gnp, p, pi, plan_p, r_tmp, None)
            r_cum[idx] = np.maximum(0.0, r_cum[idx] + r_tmp[idx])
            if p == 1:
                plan_avg += (float(t) ** 2) * plan_p
        if t % check_every == 0:
            pi_avg = policy_from_plan_np(gnp, plan_avg)
            nc = nash_conv_np(gnp, pi_avg)
            if nc < best_nc:
                best_nc = nc
                best_pi = pi_avg
                best_iter = t
            if nc <= tol:
                return pi_avg, nc, "CFR+q", t

    # Second fallback: exact DCFR (alpha=1.5, beta=0, gamma=2.0)
    r_cum = np.zeros((ni, a), dtype=np.float64)
    plan_avg = np.zeros(gnp["pad"] + 1, dtype=np.float64)
    pi = uniform.copy()
    for t in range(1, max_iters + 1):
        ta = float(t) ** 1.5
        pos_d = ta / (ta + 1.0)
        for p in (0, 1):
            idx = p_mask[p]
            pi[idx] = _regret_match_np(r_cum[idx], legal_f[idx], uniform[idx])
            plan_p = plan_np(gnp, pi)
            _cfv_player_np(gnp, p, pi, plan_p, r_tmp, None)
            rp = r_cum[idx]
            r_cum[idx] = np.where(rp > 0.0, rp * pos_d, 0.0) + r_tmp[idx]
            if p == 1:
                plan_avg += (float(t) ** 2) * plan_p
        if t % check_every == 0:
            pi_avg = policy_from_plan_np(gnp, plan_avg)
            nc = nash_conv_np(gnp, pi_avg)
            if nc < best_nc:
                best_nc = nc
                best_pi = pi_avg
                best_iter = t
            if nc <= tol:
                return pi_avg, nc, "DCFR", t

    return best_pi, best_nc, "BEST_FALLBACK", best_iter


def _run_cfr_variant_np(gnp: dict, *, simultaneous: bool, predict: bool, gamma: float, restart_avg: bool, dcfr_alpha: float, tol: float, max_iters: int, check_every: int, name: str):
    """Run vectorized float64 CFR+/PCFR+/PDCFR with per-player reach-weighted strategy average."""
    import numpy as np

    ni, a, pad = gnp["NI"], gnp["A"], gnp["pad"]
    legal_f = gnp["legal_f"]
    uniform = gnp["uniform"]
    player = gnp["player"]
    p_mask = [player == 0, player == 1]

    r_cum = np.zeros((ni, a), dtype=np.float64)
    r_last = np.zeros((ni, a), dtype=np.float64)
    strat_sum = np.zeros((ni, a), dtype=np.float64)
    pi = uniform.copy()
    r_tmp = np.zeros((ni, a), dtype=np.float64)
    slots_all = np.arange(pad, dtype=np.int64).reshape(ni, a)

    best_nc = float("inf")
    best_pi = None
    best_iter = 0
    restart_ref = float("inf")
    last_restart = 0

    for t in range(1, max_iters + 1):
        w = float(t - last_restart) ** gamma
        if dcfr_alpha > 0.0:
            ta = float(t) ** dcfr_alpha
            pos_d = ta / (ta + 1.0)
        if simultaneous:
            for p in (0, 1):
                idx = p_mask[p]
                reg = np.maximum(0.0, r_cum[idx] + r_last[idx]) if predict else np.maximum(0.0, r_cum[idx])
                pi[idx] = _regret_match_np(reg, legal_f[idx], uniform[idx])
            plan = plan_np(gnp, pi)
            for p in (0, 1):
                idx = p_mask[p]
                _cfv_player_np(gnp, p, pi, plan, r_tmp, None)
                if predict:
                    r_last[idx] = r_tmp[idx]
                if dcfr_alpha > 0.0:
                    rc = r_cum[idx]
                    r_cum[idx] = np.where(rc > 0.0, rc * pos_d, 0.0) + r_tmp[idx]
                else:
                    r_cum[idx] = np.maximum(0.0, r_cum[idx] + r_tmp[idx])
                strat_sum[idx] += w * plan[slots_all[idx]]
        else:
            for p in (0, 1):
                idx = p_mask[p]
                reg = np.maximum(0.0, r_cum[idx] + r_last[idx]) if predict else np.maximum(0.0, r_cum[idx])
                pi[idx] = _regret_match_np(reg, legal_f[idx], uniform[idx])
                plan = plan_np(gnp, pi)
                _cfv_player_np(gnp, p, pi, plan, r_tmp, None)
                if predict:
                    r_last[idx] = r_tmp[idx]
                if dcfr_alpha > 0.0:
                    rc = r_cum[idx]
                    r_cum[idx] = np.where(rc > 0.0, rc * pos_d, 0.0) + r_tmp[idx]
                else:
                    r_cum[idx] = np.maximum(0.0, r_cum[idx] + r_tmp[idx])
                strat_sum[idx] += w * plan[slots_all[idx]]

        if t % check_every == 0 or t in (100, 250):
            tot = strat_sum.sum(axis=1, keepdims=True)
            pi_avg = np.where(tot > 0.0, strat_sum / np.maximum(tot, 1e-300), uniform)
            nc = nash_conv_np(gnp, pi_avg)
            if nc < best_nc:
                best_nc = nc
                best_pi = pi_avg
                best_iter = t
            if nc <= tol:
                return pi_avg, nc, name, t
            if restart_avg and nc < restart_ref * 0.5:
                restart_ref = nc
                strat_sum.fill(0.0)
                last_restart = t
    return best_pi, best_nc, f"{name}_best", best_iter


def solve_ne_fast_np(gnp: dict, tol: float = NE_TOL, max_iters: int = 60000, check_every: int = 500) -> tuple:
    """Solve exact float64 NE pi* via simultaneous predictive DCFR (restart-avg, t^2), with fallbacks."""
    best = (None, float("inf"), "none", 0)
    for cfg in (
        dict(simultaneous=True, predict=True, gamma=2.0, restart_avg=True, dcfr_alpha=1.5, name="sim_pDCFR_t2_ra"),
        dict(simultaneous=True, predict=True, gamma=2.0, restart_avg=True, dcfr_alpha=0.0, name="sim_PCFR+_t2_ra"),
        dict(simultaneous=True, predict=True, gamma=2.0, restart_avg=False, dcfr_alpha=1.5, name="sim_pDCFR_t2"),
    ):
        pi, nc, nm, it = _run_cfr_variant_np(
            gnp,
            simultaneous=cfg["simultaneous"],
            predict=cfg["predict"],
            gamma=cfg["gamma"],
            restart_avg=cfg["restart_avg"],
            dcfr_alpha=cfg["dcfr_alpha"],
            tol=tol,
            max_iters=max_iters,
            check_every=check_every,
            name=cfg["name"],
        )
        if nc <= tol:
            return pi, nc, nm, it
        if nc < best[1]:
            best = (pi, nc, nm, it)
    return best


# ---------------------------------------------------------------------------
# Subcommand: select (cfr-lab venv)
# ---------------------------------------------------------------------------

def cmd_select(args):
    import numpy as np
    import t71_views

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_TRIAL_DIR if args.mode == "trial" else DEFAULT_MAIN_DIR)
    games_dir = out_dir / "games"
    sols_dir = out_dir / "sols"
    games_dir.mkdir(parents=True, exist_ok=True)
    sols_dir.mkdir(parents=True, exist_ok=True)

    prior_hits = find_prior_integer_seeds(RESULTS_DIR, 1240000, 1240999)
    print(f"[select:{args.mode}] prior integer tokens in results/*.csv within 1240000-1240999: {sorted(prior_hits)}")

    domains = [args.domain] if args.domain else ["A", "B"]
    rows = []
    for dom in domains:
        d = DOMAINS[dom]
        start = d["trial_start"] if args.mode == "trial" else d["main_start"]
        smax = d["trial_max"] if args.mode == "trial" else d["main_max"]
        target_n = d["trial_count"] if args.mode == "trial" else d["main_count"]
        seen_hashes = set()
        picked = 0

        for seed in range(start, smax + 1):
            if picked >= target_n:
                break
            if seed in prior_hits:
                print(f"  [skip] domain={dom} seed={seed} collides with results/*.csv token")
                continue
            gstr = game_string(dom, seed)
            jpath = games_dir / f"{d['name']}_{seed}.json"
            spath = sols_dir / f"{d['name']}_{seed}_pi.json"

            if not jpath.exists() or args.force:
                t71_views.prepare(gstr, jpath, exe=FROZEN_VIEWS)
            h = sha256_file(jpath)
            if h in seen_hashes:
                print(f"  [skip] domain={dom} seed={seed} duplicate SHA-256")
                continue

            gnp = load_game_np(jpath)
            assert gnp["NI"] == d["ni"], f"{gstr}: NI={gnp['NI']} != {d['ni']}"
            assert len(gnp["choice_idx"]) == d["choice"], f"{gstr}: choice={len(gnp['choice_idx'])} != {d['choice']}"
            assert gnp["A"] == d["a"], f"{gstr}: A={gnp['A']} != {d['a']}"
            assert gnp["L"] == d["l"], f"{gstr}: L={gnp['L']} != {d['l']}"

            b_idx = branch_indices_from_json(dom, gnp["raw"])
            assert len(b_idx) == d["branch_size"], f"{gstr}: |B|={len(b_idx)} != {d['branch_size']}"

            t0 = time.perf_counter()
            if spath.exists() and not args.force:
                sol = json.loads(spath.read_text(encoding="utf-8"))
                pi_star = np.asarray(sol["pi_star"], dtype=np.float64)
                nc_star = float(sol["nc_star"])
                solver_name = sol["solver_name"]
                solver_iters = int(sol["solver_iters"])
                solve_s = float(sol["solve_s"])
            else:
                pi_star, nc_star, solver_name, solver_iters = solve_ne_fast_np(gnp, tol=NE_TOL, max_iters=args.max_iters, check_every=args.check_every)
                solve_s = time.perf_counter() - t0
                # Independent re-verification of nash_conv
                nc_star = nash_conv_np(gnp, pi_star)

            if nc_star > NE_TOL:
                print(f"  [skip] domain={dom} seed={seed} nc_star={nc_star:.3e} > {NE_TOL:.1e} ({solver_name}@{solver_iters}, {solve_s:.1f}s)")
                continue

            # Non-degeneracy guard: nc_branch(uniform) >= 0.01
            pi_unif_b = pi_star.copy()
            pi_unif_b[b_idx] = gnp["uniform"][b_idx]
            nc_b_unif = nash_conv_np(gnp, pi_unif_b)
            reach_star = infoset_reach_np(gnp, pi_star)
            reach_b = float(reach_star[b_idx].sum())
            active_b_frac = float((reach_star[b_idx] > ACTIVE_REACH_EPS).mean())

            if nc_b_unif < MIN_NC_BRANCH_UNIFORM:
                print(f"  [skip] domain={dom} seed={seed} nc_branch(uniform)={nc_b_unif:.6f} < {MIN_NC_BRANCH_UNIFORM}")
                continue

            if not spath.exists() or args.force:
                sol_obj = dict(
                    game=gstr,
                    domain=dom,
                    game_seed=seed,
                    sha256=h,
                    nc_star=nc_star,
                    nc_branch_uniform=nc_b_unif,
                    reach_pi_star_B=reach_b,
                    active_B_frac=active_b_frac,
                    branch_idx=b_idx,
                    solver_name=solver_name,
                    solver_iters=solver_iters,
                    solve_s=solve_s,
                    pi_star=pi_star.tolist(),
                )
                spath.write_text(json.dumps(sol_obj), encoding="utf-8")

            seen_hashes.add(h)
            rows.append(dict(
                domain=dom,
                domain_name=d["name"],
                mode=args.mode,
                game_idx=picked,
                game=gstr,
                game_seed=seed,
                sha256=h,
                ni=gnp["NI"],
                choice=len(gnp["choice_idx"]),
                a=gnp["A"],
                l=gnp["L"],
                branch_size=len(b_idx),
                nc_star=f"{nc_star:.12e}",
                nc_branch_uniform=f"{nc_b_unif:.12e}",
                reach_pi_star_B=f"{reach_b:.12e}",
                active_B_frac=f"{active_b_frac:.6f}",
                solver_name=solver_name,
                solver_iters=solver_iters,
                solve_s=f"{solve_s:.3f}",
                json_path=str(jpath),
                sol_path=str(spath),
            ))
            print(
                f"  [ok] dom={dom} #{picked} seed={seed} |B|={len(b_idx)} "
                f"nc*={nc_star:.2e} nc_B(unif)={nc_b_unif:.4f} reach(B)={reach_b:.4f} "
                f"active={active_b_frac:.3f} {solver_name}@{solver_iters} ({solve_s:.2f}s)"
            )
            picked += 1

        assert picked == target_n, f"Domain {dom}: only found {picked}/{target_n} valid games in [{start}, {smax}]"

    mpath = Path(args.manifest) if args.manifest else (DEFAULT_TRIAL_MANIFEST if args.mode == "trial" else DEFAULT_MAIN_MANIFEST)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"[select:{args.mode}] wrote {len(rows)} rows to {mpath}")


# ---------------------------------------------------------------------------
# Subcommand: train (t29-torch venv — NO numpy!)
# ---------------------------------------------------------------------------

def _kl_and_tv_f64(logits, legal, pi_star, idx_t):
    """Exact overflow-free float64 KL(pi* || pi_theta) and TV = 0.5 * L1 per infoset on idx_t."""
    import torch

    log_pi = torch.log_softmax(torch.where(legal, logits.double(), -math.inf), dim=-1)
    pi_theta = torch.exp(log_pi)
    l_s = legal[idx_t]
    p_s = pi_star[idx_t]
    lp_s = log_pi[idx_t]
    pt_s = pi_theta[idx_t]

    mask_pos = l_s & (p_s > 0.0)
    log_p_s = torch.log(p_s.clamp_min(1e-300))
    kl_terms = torch.where(mask_pos, p_s * (log_p_s - lp_s), torch.zeros_like(p_s))
    kl_vec = kl_terms.sum(dim=-1)
    tv_vec = 0.5 * torch.where(l_s, (p_s - pt_s).abs(), torch.zeros_like(p_s)).sum(dim=-1)
    return pi_theta, kl_vec, tv_vec


def _infoset_reach_torch(game, policy_f64):
    """Exact total infoset reach sum_{h in i} P^{pi}(h) using leaf reaches in float64."""
    import torch

    plan = game.plan(policy_f64)
    leaf_reach = game.chance * plan[game.last[0]] * plan[game.last[1]]
    out = torch.zeros(game.NI, dtype=torch.float64)
    out.index_add_(0, game.d_infoset, leaf_reach[game.d_leaf])
    return out


def _train_single_arm(game, pi_star_f64, train_idx_t, seed: int, steps: int = LOCKED_STEPS, lr0: float = LOCKED_LR0, lr1: float = LOCKED_LR1):
    """Train exact t29_learn.Network (width=64, GELU) via full-batch Adam with linear LR decay."""
    import torch
    import t29_learn

    model = t29_learn.Network(game, [seed])
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr0, betas=LOCKED_BETAS)

    legal_tr = game.legal[train_idx_t]
    pi_tr = pi_star_f64[train_idx_t].float()
    pi_pos_tr = legal_tr & (pi_tr > 0.0)
    n_tr = float(train_idx_t.shape[0])

    # Verify exact architecture parity: 2 hidden GELU layers of width 64
    assert model.weights[0].shape[2] == 64 and model.weights[1].shape[2] == 64

    t0 = time.perf_counter()
    final_loss = math.nan
    for step in range(steps):
        lr = lr0 + (lr1 - lr0) * (step / max(1, steps - 1))
        for grp in opt.param_groups:
            grp["lr"] = lr
        opt.zero_grad(set_to_none=True)
        logits, _ = model()
        logits_tr = logits[0, train_idx_t]
        logp_tr = torch.log_softmax(torch.where(legal_tr, logits_tr, -math.inf), dim=-1)
        # Mask strictly over {a : legal and pi* > 0} to avoid 0 * (-inf) = NaN
        ce = -torch.where(pi_pos_tr, pi_tr * logp_tr, torch.zeros_like(pi_tr)).sum() / n_tr
        ce.backward()
        opt.step()
        if step == steps - 1:
            final_loss = float(ce.item())
    train_s = time.perf_counter() - t0

    with torch.no_grad():
        logits, _ = model()
        logits_0 = logits[0]
    assert torch.isfinite(logits_0).all(), f"Non-finite logits for seed={seed}"
    return logits_0, final_loss, train_s


def _run_one_game_seed(task: dict) -> dict:
    import torch
    import t29_learn

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    out_path = Path(task["out_path"])
    if out_path.exists() and not task["force"]:
        return json.loads(out_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    dom = task["domain"]
    gstr = task["game"]
    gseed = int(task["game_seed"])
    tseed = int(task["train_seed"])
    steps = int(task["steps"])

    game = t29_learn.Game(task["json_path"])
    sol = json.loads(Path(task["sol_path"]).read_text(encoding="utf-8"))
    pi_star = torch.tensor(sol["pi_star"], dtype=torch.float64)
    b_idx = [int(i) for i in sol["branch_idx"]]
    choice_idx = [int(i) for i in range(game.NI) if int(game.legal[i].sum().item()) > 1]
    r_idx = random_holdout_indices(choice_idx, len(b_idx), tseed)
    assert len(set(r_idx)) == len(b_idx) and set(r_idx).issubset(set(choice_idx))

    b_set = set(b_idx)
    r_set = set(r_idx)
    s_full = choice_idx
    s_rand = [i for i in choice_idx if i not in r_set]
    s_branch = [i for i in choice_idx if i not in b_set]
    assert len(s_rand) == len(s_branch) == len(choice_idx) - len(b_idx)

    b_t = torch.tensor(b_idx, dtype=torch.long)
    r_t = torch.tensor(r_idx, dtype=torch.long)
    c_t = torch.tensor(choice_idx, dtype=torch.long)
    s_full_t = torch.tensor(s_full, dtype=torch.long)
    s_rand_t = torch.tensor(s_rand, dtype=torch.long)
    s_branch_t = torch.tensor(s_branch, dtype=torch.long)

    # Exact baseline verification
    nc_star = game.nash_conv(pi_star)
    reach_star = _infoset_reach_torch(game, pi_star)
    reach_b = float(reach_star[b_t].sum().item())
    reach_r = float(reach_star[r_t].sum().item())
    active_b_frac = float((reach_star[b_t] > ACTIVE_REACH_EPS).double().mean().item())
    active_r_frac = float((reach_star[r_t] > ACTIVE_REACH_EPS).double().mean().item())

    # Uniform baseline on B (pi* elsewhere)
    unif_pol = game.legal.double() / game.legal.double().sum(dim=1, keepdim=True)
    # Use log_softmax(0 over legal) so KL matches the exact float64 formula
    unif_logits = torch.zeros((game.NI, game.A), dtype=torch.float64)
    _, kl_unif_b, tv_unif_b = _kl_and_tv_f64(unif_logits, game.legal, pi_star, b_t)
    pi_graft_unif_b = pi_star.clone()
    pi_graft_unif_b[b_t] = unif_pol[b_t]
    nc_branch_unif = game.nash_conv(pi_graft_unif_b)

    w_b = reach_star[b_t]
    w_r = reach_star[r_t]
    rw_kl_unif_b = float((w_b * kl_unif_b).sum().item() / reach_b) if reach_b > 0 else math.nan

    arm_specs = [
        ("full", s_full_t, c_t, reach_star[c_t]),
        ("rand_drop", s_rand_t, r_t, w_r),
        ("branch_drop", s_branch_t, b_t, w_b),
    ]
    arms_out = {
        "uniform": dict(
            mean_kl_held=float(kl_unif_b.mean().item()),
            rw_kl_held=rw_kl_unif_b,
            mean_tv_held=float(tv_unif_b.mean().item()),
            nc_branch=float(nc_branch_unif),
            nc_held=float(nc_branch_unif),
            nc_full=float("nan"),
            mean_kl_all_choice=float("nan"),
            final_ce=float("nan"),
            train_s=0.0,
        )
    }

    for aname, tr_t, eval_t, eval_w in arm_specs:
        logits_0, final_ce, tr_s = _train_single_arm(game, pi_star, tr_t, tseed, steps=steps)
        pi_theta, kl_eval, tv_eval = _kl_and_tv_f64(logits_0, game.legal, pi_star, eval_t)
        _, kl_all_c, _ = _kl_and_tv_f64(logits_0, game.legal, pi_star, c_t)

        # Grafted full-game nash_conv on the arm's held-out set (or full for 'full')
        if aname == "full":
            nc_full = game.nash_conv(pi_theta)
            nc_held = nc_full
            nc_branch = math.nan
        elif aname == "branch_drop":
            pi_graft = pi_star.clone()
            pi_graft[b_t] = pi_theta[b_t]
            nc_branch = game.nash_conv(pi_graft)
            nc_held = nc_branch
            nc_full = game.nash_conv(pi_theta)
        else:  # rand_drop
            pi_graft = pi_star.clone()
            pi_graft[r_t] = pi_theta[r_t]
            nc_held = game.nash_conv(pi_graft)
            nc_branch = math.nan
            nc_full = game.nash_conv(pi_theta)

        w_sum = float(eval_w.sum().item())
        rw_kl = float((eval_w * kl_eval).sum().item() / w_sum) if w_sum > 0 else math.nan

        arms_out[aname] = dict(
            mean_kl_held=float(kl_eval.mean().item()),
            rw_kl_held=rw_kl,
            mean_tv_held=float(tv_eval.mean().item()),
            nc_branch=float(nc_branch),
            nc_held=float(nc_held),
            nc_full=float(nc_full),
            mean_kl_all_choice=float(kl_all_c.mean().item()),
            final_ce=float(final_ce),
            train_s=float(tr_s),
        )

    rec = dict(
        domain=dom,
        domain_name=task["domain_name"],
        game=gstr,
        game_seed=gseed,
        train_seed=tseed,
        sha256=task["sha256"],
        steps=steps,
        branch_size=len(b_idx),
        nc_star=float(nc_star),
        nc_star_sol=float(sol["nc_star"]),
        nc_branch_uniform=float(nc_branch_unif),
        reach_pi_star_B=reach_b,
        reach_pi_star_R=reach_r,
        active_B_frac=active_b_frac,
        active_R_frac=active_r_frac,
        wall_s=float(time.perf_counter() - t_start),
        arms=arms_out,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def cmd_train(args):
    manifest = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for row in manifest:
        dom = row["domain"]
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(DOMAINS[dom]["train_seeds"])
        for tseed in seeds:
            out_path = out_dir / f"{row['domain_name']}_{row['game_seed']}_s{tseed}.json"
            tasks.append(dict(
                domain=dom,
                domain_name=row["domain_name"],
                game=row["game"],
                game_seed=int(row["game_seed"]),
                train_seed=tseed,
                sha256=row["sha256"],
                json_path=row["json_path"],
                sol_path=row["sol_path"],
                steps=args.steps,
                out_path=str(out_path),
                force=args.force,
            ))

    t0 = time.perf_counter()
    print(f"[train] {len(tasks)} (game, seed) jobs, steps={args.steps}, workers={args.workers}")
    done = 0
    if args.workers <= 1:
        for task in tasks:
            rec = _run_one_game_seed(task)
            done += 1
            a = rec["arms"]
            print(
                f"  [{done}/{len(tasks)}] {rec['domain']} seed={rec['game_seed']} s={rec['train_seed']} "
                f"kl_B={a['branch_drop']['mean_kl_held']:.4f} kl_R={a['rand_drop']['mean_kl_held']:.4f} "
                f"kl_U={a['uniform']['mean_kl_held']:.4f} nc_B={a['branch_drop']['nc_branch']:.4f} "
                f"nc_U={a['uniform']['nc_branch']:.4f} kl_full={a['full']['mean_kl_held']:.5f} "
                f"({rec['wall_s']:.2f}s)",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one_game_seed, task) for task in tasks]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                done += 1
                a = rec["arms"]
                print(
                    f"  [{done}/{len(tasks)}] {rec['domain']} seed={rec['game_seed']} s={rec['train_seed']} "
                    f"kl_B={a['branch_drop']['mean_kl_held']:.4f} kl_R={a['rand_drop']['mean_kl_held']:.4f} "
                    f"kl_U={a['uniform']['mean_kl_held']:.4f} nc_B={a['branch_drop']['nc_branch']:.4f} "
                    f"nc_U={a['uniform']['nc_branch']:.4f} kl_full={a['full']['mean_kl_held']:.5f} "
                    f"({rec['wall_s']:.2f}s)",
                    flush=True,
                )
    print(f"[train] finished {done} jobs in {time.perf_counter() - t0:.2f}s wall")


# ---------------------------------------------------------------------------
# Statistics & pre-registered verdicts (cfr-lab venv)
# ---------------------------------------------------------------------------

def geomean(vals, floor: float = FLOOR) -> float:
    return math.exp(sum(math.log(max(float(v), floor)) for v in vals) / len(vals))


def verdict_from_stats(ci_lo: float, ci_hi: float, wins: int, n: int) -> str:
    if n == 8:
        if ci_hi < RATIO_BETTER and wins >= WINS_BETTER:
            return "BETTER"
        if ci_lo > RATIO_WORSE and wins <= WINS_WORSE:
            return "WORSE"
        return "UNDECIDED"
    raise ValueError(f"Expected n=8, got {n}")


def combined_r_verdict(h1: str, h2: str, h3: str, h4: str) -> str:
    """Exhaustive 81/81 partition of (H1, H2, H3, H4) in {BETTER, WORSE, UNDECIDED}^4."""
    if h2 == "BETTER" and h4 == "BETTER":
        return "R1"
    if (h2 == "BETTER" and h4 == "UNDECIDED") or (h2 == "UNDECIDED" and h4 == "BETTER"):
        return "R2"
    if (h2 == "BETTER" and h4 == "WORSE") or (h2 == "WORSE" and h4 == "BETTER"):
        return "R3"
    if (h2 == "WORSE" or h4 == "WORSE") and (h2 != "BETTER" and h4 != "BETTER"):
        return "R4"
    if h2 == "UNDECIDED" and h4 == "UNDECIDED" and (h1 == "WORSE" or h3 == "WORSE"):
        return "R5"
    return "R6"


def paired_log_ratio_stats(nums: list[float], dens: list[float], floor: float = FLOOR) -> dict:
    from scipy import stats
    import numpy as np

    assert len(nums) == len(dens)
    n = len(nums)
    arr_n = np.maximum(np.asarray(nums, dtype=np.float64), floor)
    arr_d = np.maximum(np.asarray(dens, dtype=np.float64), floor)
    diffs = np.log(arr_n) - np.log(arr_d)
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
    ci_lo = math.exp(mean_d - t_crit * se_d) if n > 1 else math.exp(mean_d)
    ci_hi = math.exp(mean_d + t_crit * se_d) if n > 1 else math.exp(mean_d)
    ratio = math.exp(mean_d)
    wins = int((arr_n < arr_d).sum())
    if n > 1 and sd_d > 0.0:
        t_stat = mean_d / se_d
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    else:
        t_stat = 0.0 if mean_d == 0.0 else math.copysign(math.inf, mean_d)
        p_val = 1.0 if mean_d == 0.0 else 0.0
    verdict = verdict_from_stats(ci_lo, ci_hi, wins, n) if n == 8 else "NA"
    return dict(
        n=n,
        ratio=ratio,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        wins=wins,
        t_stat=t_stat,
        p_val=p_val,
        verdict=verdict,
        num_gmean=float(np.exp(np.log(arr_n).mean())),
        den_gmean=float(np.exp(np.log(arr_d).mean())),
        num_amean=float(np.asarray(nums, dtype=np.float64).mean()),
        den_amean=float(np.asarray(dens, dtype=np.float64).mean()),
        amean_ratio=float(np.asarray(nums, dtype=np.float64).mean() / max(np.asarray(dens, dtype=np.float64).mean(), floor)),
    )


def cmd_read(args):
    main_manifest = list(csv.DictReader(open(args.main_manifest, encoding="utf-8")))
    trial_manifest = list(csv.DictReader(open(args.trial_manifest, encoding="utf-8"))) if args.trial_manifest else []
    runs_dir = Path(args.runs_dir)

    # Check 9/9 unique SHA-256 per domain across main + trial
    for dom in ("A", "B"):
        m_shas = [r["sha256"] for r in main_manifest if r["domain"] == dom]
        t_shas = [r["sha256"] for r in trial_manifest if r["domain"] == dom]
        assert len(m_shas) == 8, f"Domain {dom}: expected 8 main games, got {len(m_shas)}"
        assert len(set(m_shas)) == 8, f"Domain {dom}: duplicate main SHA-256"
        if trial_manifest:
            assert len(t_shas) == 1, f"Domain {dom}: expected 1 trial game, got {len(t_shas)}"
            assert len(set(m_shas + t_shas)) == 9, f"Domain {dom}: expected 9/9 unique SHA-256"

    # Load all main (game, seed) run JSONs
    per_game = []
    for row in main_manifest:
        dom = row["domain"]
        gseed = int(row["game_seed"])
        tseeds = list(DOMAINS[dom]["train_seeds"])
        recs = []
        for ts in tseeds:
            p = runs_dir / f"{row['domain_name']}_{gseed}_s{ts}.json"
            assert p.exists(), f"Missing run output: {p}"
            r = json.loads(p.read_text(encoding="utf-8"))
            assert r["nc_star"] <= NE_TOL, f"{r['game']} s={ts}: nc_star={r['nc_star']:.3e} > {NE_TOL:.1e}"
            assert abs(r["nc_star"] - r["nc_star_sol"]) <= 1e-12, f"{r['game']} s={ts}: float64 nash_conv parity mismatch"
            assert r["nc_branch_uniform"] >= MIN_NC_BRANCH_UNIFORM, f"{r['game']} s={ts}: nc_branch(uniform) < 0.01"
            recs.append(r)

        def gm(arm, key, floor=FLOOR):
            return geomean([r["arms"][arm][key] for r in recs], floor=floor)

        def am(arm, key):
            return sum(r["arms"][arm][key] for r in recs) / len(recs)

        def gm_sub(arm, key, floor=FLOOR):
            return geomean([max(r["arms"][arm][key] - r["nc_star"], floor) for r in recs], floor=floor)

        def gm_norm_reach(arm, key, rkey, floor=FLOOR):
            return geomean([r["arms"][arm][key] / max(r[rkey], floor) for r in recs], floor=floor)

        nc_star = recs[0]["nc_star"]
        reach_b = recs[0]["reach_pi_star_B"]
        reach_r_gm = geomean([r["reach_pi_star_R"] for r in recs], floor=FLOOR)
        active_b = recs[0]["active_B_frac"]

        per_game.append(dict(
            domain=dom,
            domain_name=row["domain_name"],
            game=row["game"],
            game_seed=gseed,
            sha256=row["sha256"],
            branch_size=recs[0]["branch_size"],
            nc_star=nc_star,
            nc_branch_uniform=recs[0]["nc_branch_uniform"],
            reach_pi_star_B=reach_b,
            reach_pi_star_R_gm=reach_r_gm,
            active_B_frac=active_b,
            kl_branch_gm=gm("branch_drop", "mean_kl_held"),
            kl_rand_gm=gm("rand_drop", "mean_kl_held"),
            kl_unif_gm=gm("uniform", "mean_kl_held"),
            kl_full_gm=gm("full", "mean_kl_held"),
            kl_branch_gm12=gm("branch_drop", "mean_kl_held", floor=FLOOR_SENS),
            kl_rand_gm12=gm("rand_drop", "mean_kl_held", floor=FLOOR_SENS),
            kl_branch_am=am("branch_drop", "mean_kl_held"),
            kl_rand_am=am("rand_drop", "mean_kl_held"),
            nc_branch_gm=gm("branch_drop", "nc_branch"),
            nc_unif_gm=gm("uniform", "nc_branch"),
            nc_branch_sub_gm=gm_sub("branch_drop", "nc_branch"),
            nc_unif_sub_gm=gm_sub("uniform", "nc_branch"),
            nc_branch_gm12=gm("branch_drop", "nc_branch", floor=FLOOR_SENS),
            nc_unif_gm12=gm("uniform", "nc_branch", floor=FLOOR_SENS),
            nc_branch_am=am("branch_drop", "nc_branch"),
            nc_unif_am=am("uniform", "nc_branch"),
            nc_full_gm=gm("full", "nc_full"),
            rw_kl_branch_gm=gm("branch_drop", "rw_kl_held"),
            rw_kl_rand_gm=gm("rand_drop", "rw_kl_held"),
            rw_kl_unif_gm=gm("uniform", "rw_kl_held"),
            tv_branch_gm=gm("branch_drop", "mean_tv_held"),
            tv_rand_gm=gm("rand_drop", "mean_tv_held"),
            tv_unif_gm=gm("uniform", "mean_tv_held"),
            nc_norm_branch_gm=gm_norm_reach("branch_drop", "nc_held", "reach_pi_star_B"),
            nc_norm_rand_gm=gm_norm_reach("rand_drop", "nc_held", "reach_pi_star_R"),
            ce_full_gm=gm("full", "final_ce"),
            ce_rand_gm=gm("rand_drop", "final_ce"),
            ce_branch_gm=gm("branch_drop", "final_ce"),
        ))

    # Write games CSV
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    games_csv = Path(f"{out_prefix}-games.csv")
    with open(games_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_game[0].keys()))
        w.writeheader()
        w.writerows(per_game)

    by_dom = {dom: [g for g in per_game if g["domain"] == dom] for dom in ("A", "B")}
    contrasts = {
        "H1": ("A", "mean_kl(branch_drop)/mean_kl(rand_drop)", paired_log_ratio_stats([g["kl_branch_gm"] for g in by_dom["A"]], [g["kl_rand_gm"] for g in by_dom["A"]])),
        "H2": ("A", "nc_branch(branch_drop)/nc_branch(uniform)", paired_log_ratio_stats([g["nc_branch_gm"] for g in by_dom["A"]], [g["nc_unif_gm"] for g in by_dom["A"]])),
        "H3": ("B", "mean_kl(branch_drop)/mean_kl(rand_drop)", paired_log_ratio_stats([g["kl_branch_gm"] for g in by_dom["B"]], [g["kl_rand_gm"] for g in by_dom["B"]])),
        "H4": ("B", "nc_branch(branch_drop)/nc_branch(uniform)", paired_log_ratio_stats([g["nc_branch_gm"] for g in by_dom["B"]], [g["nc_unif_gm"] for g in by_dom["B"]])),
    }
    verdict_tuple = tuple(contrasts[k][2]["verdict"] for k in ("H1", "H2", "H3", "H4"))
    r_verdict = combined_r_verdict(*verdict_tuple)

    secondaries = {}
    for dom in ("A", "B"):
        gd = by_dom[dom]
        secondaries[dom] = {
            "kl_branch_over_uniform": paired_log_ratio_stats([g["kl_branch_gm"] for g in gd], [g["kl_unif_gm"] for g in gd]),
            "rw_kl_branch_over_rand": paired_log_ratio_stats([g["rw_kl_branch_gm"] for g in gd], [g["rw_kl_rand_gm"] for g in gd]),
            "rw_kl_branch_over_uniform": paired_log_ratio_stats([g["rw_kl_branch_gm"] for g in gd], [g["rw_kl_unif_gm"] for g in gd]),
            "tv_branch_over_rand": paired_log_ratio_stats([g["tv_branch_gm"] for g in gd], [g["tv_rand_gm"] for g in gd]),
            "tv_branch_over_uniform": paired_log_ratio_stats([g["tv_branch_gm"] for g in gd], [g["tv_unif_gm"] for g in gd]),
            "nc_branch_sub_over_uniform_sub": paired_log_ratio_stats([g["nc_branch_sub_gm"] for g in gd], [g["nc_unif_sub_gm"] for g in gd]),
            "nc_norm_branch_over_rand": paired_log_ratio_stats([g["nc_norm_branch_gm"] for g in gd], [g["nc_norm_rand_gm"] for g in gd]),
            "kl_branch_over_rand_floor12": paired_log_ratio_stats([g["kl_branch_gm12"] for g in gd], [g["kl_rand_gm12"] for g in gd], floor=FLOOR_SENS),
            "nc_branch_over_unif_floor12": paired_log_ratio_stats([g["nc_branch_gm12"] for g in gd], [g["nc_unif_gm12"] for g in gd], floor=FLOOR_SENS),
            "kl_branch_over_rand_amean": paired_log_ratio_stats([g["kl_branch_am"] for g in gd], [g["kl_rand_am"] for g in gd]),
            "nc_branch_over_unif_amean": paired_log_ratio_stats([g["nc_branch_am"] for g in gd], [g["nc_unif_am"] for g in gd]),
            "full_ceiling": dict(
                mean_kl_full_gm=geomean([g["kl_full_gm"] for g in gd]),
                nc_full_gm=geomean([g["nc_full_gm"] for g in gd]),
                nc_star_gm=geomean([g["nc_star"] for g in gd]),
                reach_pi_star_B_gm=geomean([g["reach_pi_star_B"] for g in gd]),
                active_B_frac_mean=sum(g["active_B_frac"] for g in gd) / len(gd),
                nc_branch_uniform_gm=geomean([g["nc_branch_uniform"] for g in gd]),
            ),
        }

    # Summary CSV (primaries + key secondaries)
    sum_rows = []
    for k in ("H1", "H2", "H3", "H4"):
        dom, desc, st = contrasts[k]
        sum_rows.append(dict(kind="primary", id=k, domain=dom, desc=desc, **st))
    for dom in ("A", "B"):
        for sk, st in secondaries[dom].items():
            if sk == "full_ceiling":
                continue
            sum_rows.append(dict(kind="secondary", id=f"{dom}_{sk}", domain=dom, desc=sk, **st))
    sum_csv = Path(f"{out_prefix}-summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    summary = dict(
        topic="T61",
        verdict_tuple=list(verdict_tuple),
        combined_r=r_verdict,
        primaries={k: dict(domain=dom, desc=desc, **st) for k, (dom, desc, st) in contrasts.items()},
        secondaries=secondaries,
    )
    sum_json = Path(f"{out_prefix}-summary.json")
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[read] Combined verdict: {r_verdict} | tuple (H1,H2,H3,H4) = {verdict_tuple}")
    for k in ("H1", "H2", "H3", "H4"):
        dom, desc, st = contrasts[k]
        print(
            f"  {k} ({dom}) {desc}: ratio={st['ratio']:.4f} "
            f"[{st['ci_lo']:.4f}, {st['ci_hi']:.4f}] wins={st['wins']}/8 "
            f"p={st['p_val']:.3e} -> {st['verdict']}"
        )
    print(f"[read] wrote {games_csv}, {sum_csv}, {sum_json}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("select")
    ps.add_argument("--mode", choices=["trial", "main"], required=True)
    ps.add_argument("--domain", choices=["A", "B"], default=None)
    ps.add_argument("--out-dir", default=None)
    ps.add_argument("--manifest", default=None)
    ps.add_argument("--max-iters", type=int, default=60000)
    ps.add_argument("--check-every", type=int, default=500)
    ps.add_argument("--force", action="store_true")

    pt = sub.add_parser("train")
    pt.add_argument("--manifest", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--seeds", default=None)
    pt.add_argument("--steps", type=int, default=LOCKED_STEPS)
    pt.add_argument("--workers", type=int, default=1)
    pt.add_argument("--force", action="store_true")

    pr = sub.add_parser("read")
    pr.add_argument("--runs-dir", required=True)
    pr.add_argument("--main-manifest", required=True)
    pr.add_argument("--trial-manifest", default=None)
    pr.add_argument("--out-prefix", required=True)

    args = p.parse_args()
    if args.cmd == "select":
        cmd_select(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "read":
        cmd_read(args)


if __name__ == "__main__":
    main()
