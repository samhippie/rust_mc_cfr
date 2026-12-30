"""Topic T13 game builders:
  - T13-A: Targeted Oshi-Zumo (part_b) games strictly classified as settled_kappa_pos
           via exact LP pre-check (rot == 0 AND floor_price > 0), deduped against T7 940k
           and within-T13. Seed block: 966,000-966,499 (games: 966,000-966,489;
           sampling seeds: 966,490-966,492).
  - T13-B: Non-degenerate b17f_theory D_neither_two_stage with strictly mixing stage-2
           subgame value offsets V = 0.6 * _mat2x2(rng), range-normalized event payoffs,
           and runtime assertion that solve(event_alone, inner=True) has free == [0, 0]
           and strictly mixed stage-1 actions. Seed block: 966,500-966,599.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import th_games as G  # noqa: E402
import th02_games as W  # noqa: E402
import th04_games as T4  # noqa: E402
import th07_games as G7  # noqa: E402
import th09_games as M9  # noqa: E402
import th11_games as M11  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/theory/T13")
TREE_DIR = HOME / "trees"
T07_TREE_DIR = Path("F:/claude-hdd-scratch/theory/T07/trees")

# Reserved seed blocks (topics/theory/used-games.md)
T13A_GAME_SEED_START = 966_000
T13A_GAME_SEED_END = 966_489
T13A_SAMPLE_SEEDS = [966_490, 966_491, 966_492]
T13A_TARGET_N = 16
T13A_TOUCHES = 10_000_000
T13A_FIRST = 1_000_000
T13A_MIN_NODES = 20
T13A_MAX_NODES = 1200

T13B_SEED_START = 966_500
T13B_SEED_END = 966_599
T13B_TARGET_N = 12
T13B_EPS = [0.1, 10.0 ** -1.5, 0.01]
T13B_HORIZON = 5_000_000
T13B_STOP_BELOW = 1e-7
T13B_S1_MIX_TOL = 1e-6


# ---------------------------------------------------------------------------- T13-A: Oshi-Zumo settled_kappa_pos


def build_oshi_zumo_t13(
    K: int,
    c0_set: tuple[int, ...],
    c1_set: tuple[int, ...],
    max_rounds: int,
    ring_pay: tuple[float, ...],
    min_bid: int = 0,
    coin_tie: float = 0.0,
    prior0: tuple[float, ...] | None = None,
    prior1: tuple[float, ...] | None = None,
    name: str = "t13a_oz",
    tree_path: Path | None = None,
) -> G.Game:
    """Exact copy of th07_games.build_oshi_zumo tree construction, saving/roundtripping
    strictly inside T13's scratch directory (never writes to T07/)."""
    assert len(ring_pay) == 2 * K + 1, "ring_pay must have length 2K+1"
    p0 = [1.0 / len(c0_set)] * len(c0_set) if prior0 is None else list(prior0)
    p1 = [1.0 / len(c1_set)] * len(c1_set) if prior1 is None else list(prior1)
    p0 = [x / sum(p0) for x in p0]
    p1 = [x / sum(p1) for x in p1]

    def pay(pos: int, r0: int, r1: int) -> float:
        return float(ring_pay[pos + K] + coin_tie * (r0 - r1))

    def rec(r: int, pos: int, r0: int, r1: int, hist: tuple):
        if abs(pos) >= K or (r0 == 0 and r1 == 0) or r >= max_rounds:
            return G.End(pay(pos, r0, r1))
        b0s = list(range(min(min_bid, r0), r0 + 1))
        b1s = list(range(min(min_bid, r1), r1 + 1))
        m0 = {}
        for b0 in b0s:
            m1 = {}
            for b1 in b1s:
                npos = pos + (1 if b0 > b1 else (-1 if b1 > b0 else 0))
                m1[b1] = rec(r + 1, npos, r0 - b0, r1 - b1, hist + ((b0, b1),))
            m0[b0] = G.Decision(1, ("p1", r, pos, r1, hist), m1)
        return G.Decision(0, ("p0", r, pos, r0, hist), m0)

    branches = [
        (p0[i] * p1[j], rec(0, 0, c0, c1, ()))
        for i, c0 in enumerate(c0_set)
        for j, c1 in enumerate(c1_set)
    ]
    raw = G.Game.from_tree(G.Chance(branches), name=name)
    dst = tree_path if tree_path is not None else (TREE_DIR / f"{name}.tree")
    return G7.roundtrip(raw, path=dst, name=name)


def load_t07_oshi_zumo_sigs(t07_tree_dir: Path = T07_TREE_DIR) -> set[str]:
    """Read-only scan of all T7 940k Oshi-Zumo base trees to deduplicate against T7."""
    sigs: set[str] = set()
    if not t07_tree_dir.exists():
        return sigs
    for p in sorted(t07_tree_dir.glob("*oshi_zumo*.tree")):
        # Skip rewritten ways() copies (contain "__") and huge A_large trees (>100k nodes)
        if "__" in p.name or "large" in p.name:
            continue
        g = G.Game.load(str(p), name=p.stem)
        sigs.add(G7.structure_signature(g))
    return sigs


def inspect_t13a_candidate(
    seed: int,
    seen_sigs: set[str],
    tree_dir: Path = TREE_DIR,
) -> tuple[bool, G.Game | None, dict[str, Any]]:
    """Draw one part_b Oshi-Zumo game from `seed` and check all T13-A pre-checks.

    Accepted iff:
      - nodes in [20, 1200], non-trivial payoff, feasible_for_analysis
      - structure_signature not in seen_sigs (deduped vs T7 940k & within-T13)
      - exact LP solve(g, inner=True): free is not None, nash_conv <= 1e-11 * range
      - rot == 0 AND kappa = floor_price(g, s.sigma).sum() > 0

    Temporary .tree file is removed if rejected.
    """
    rng = np.random.default_rng(seed)
    params = G7.draw_oshi_zumo_params(rng, "part_b")
    name = f"T13A_oz_{seed}"
    tpath = tree_dir / f"{name}.tree"
    g = build_oshi_zumo_t13(**params, name=name, tree_path=tpath)

    rec: dict[str, Any] = {
        "seed": int(seed),
        "tree": name,
        "nodes": int(len(g.nodes)),
        "ends": int(len(g.end_value)),
        "sets0": int(g.side[0].m),
        "sets1": int(g.side[1].m),
        "range": float(g.range),
        "K": int(params["K"]),
        "c0_set": list(params["c0_set"]),
        "max_rounds": int(params["max_rounds"]),
        "min_bid": int(params["min_bid"]),
        "coin_tie": float(params["coin_tie"]),
        "accepted": False,
        "reason": "",
    }

    def _reject(reason: str):
        rec["reason"] = reason
        if tpath.exists():
            tpath.unlink()
        return False, None, rec

    if not (T13A_MIN_NODES <= len(g.nodes) <= T13A_MAX_NODES):
        return _reject("nodes_out_of_range")
    if G7.is_trivial_payoff(g):
        return _reject("trivial_payoff")
    if not G7.feasible_for_analysis(g):
        return _reject("infeasible_for_analysis")

    sig = G7.structure_signature(g)
    rec["sig"] = sig
    if sig in seen_sigs:
        return _reject("duplicate_sig")

    s = G.solve(g, inner=True)
    if s.free is None or s.nash_conv > 1e-11 * g.range:
        return _reject("lp_solve_failed")

    rot = int(G._shares(g, s.used)[0] - s.free[0])
    kappa = float(W.floor_price(g, s.sigma).sum())
    rec["rot"] = rot
    rec["free0"] = int(s.free[0])
    rec["free1"] = int(s.free[1])
    rec["lp_nc_rel"] = float(s.nash_conv / g.range)
    rec["kappa"] = kappa

    if rot != 0:
        return _reject("rot_nonzero")
    if not (kappa > 0.0):
        return _reject("kappa_zero")

    seen_sigs.add(sig)
    rec["accepted"] = True
    rec["reason"] = "accepted"
    rec["tree_path"] = str(tpath)
    return True, g, rec


def draw_t13a_suite(
    target_n: int = T13A_TARGET_N,
    start_seed: int = T13A_GAME_SEED_START,
    end_seed: int = T13A_GAME_SEED_END,
    tree_dir: Path = TREE_DIR,
    exclude_sigs: set[str] | None = None,
) -> tuple[list[tuple[G.Game, dict[str, Any]]], list[dict[str, Any]]]:
    """Deterministically scan start_seed..end_seed to collect `target_n` fresh
    settled_kappa_pos Oshi-Zumo (part_b) games."""
    seen = set(exclude_sigs) if exclude_sigs is not None else load_t07_oshi_zumo_sigs()
    accepted: list[tuple[G.Game, dict[str, Any]]] = []
    audit_log: list[dict[str, Any]] = []
    for seed in range(start_seed, end_seed + 1):
        if len(accepted) >= target_n:
            break
        ok, g, rec = inspect_t13a_candidate(seed, seen, tree_dir=tree_dir)
        audit_log.append(rec)
        if ok and g is not None:
            accepted.append((g, rec))
    return accepted, audit_log


# ---------------------------------------------------------------------------- T13-B: Non-degenerate D_neither_two_stage


def draw_t13b_params(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[np.ndarray]], np.ndarray, np.ndarray, float]:
    """Exact b17f_theory draw_p1 RNG stream + strictly mixing stage-2 value offsets
    V = 0.6 * _mat2x2(rng), with range-normalized event payoff tensor E[a1, b1, a2, b2].

    Returns (M, N1, N2, sub, V, E, ev_span).
    """
    rng = np.random.default_rng(seed)
    M = M11._mat2x2(rng)
    N1 = M11._mat2x2(rng)
    N2 = M11._mat2x2(rng)
    sub = [[M11._mat2x2(rng) for _ in range(2)] for _ in range(2)]
    V = 0.6 * M11._mat2x2(rng)
    E_raw = np.array(
        [[sub[a1][b1] + V[a1, b1] for b1 in range(2)] for a1 in range(2)],
        dtype=float,
    )
    ev_span = float(E_raw.max() - E_raw.min())
    assert ev_span > 1e-12, f"Degenerate zero event span on seed {seed}"
    E = E_raw / ev_span
    return M, N1, N2, sub, V, E, ev_span


def check_t13b_nondeg(E: np.ndarray, s1_tol: float = T13B_S1_MIX_TOL) -> tuple[bool, G.Game, G.Solution, dict[str, Any]]:
    """Solve event_alone(E) via exact LP (inner=True) and verify:
      - s.free == [0, 0]
      - s.nash_conv <= 1e-11 * event_alone.range
      - strictly mixed stage-1 actions for both players (x[p][1:3] > s1_tol)
    """
    ev_alone = T4.event_alone(E)
    s = G.solve(ev_alone, inner=True)
    ok_free = (s.free == [0, 0])
    ok_nc = bool(s.nash_conv <= 1e-11 * max(ev_alone.range, 1e-12))
    s1_p0 = [float(v) for v in s.x[0][1:3]]
    s1_p1 = [float(v) for v in s.x[1][1:3]]
    ok_mix = bool(min(s1_p0) > s1_tol and min(s1_p1) > s1_tol)
    rot = int(G._shares(ev_alone, s.used)[0] - s.free[0]) if s.free is not None else -1
    ok = ok_free and ok_nc and ok_mix
    reasons = []
    if not ok_free:
        reasons.append(f"free={s.free}")
    if not ok_nc:
        reasons.append(f"nc={s.nash_conv:.2e}")
    if not ok_mix:
        reasons.append(f"pure_s1(min={min(min(s1_p0), min(s1_p1)):.3e})")
    info = {
        "ok": ok,
        "reason": "accepted" if ok else ";".join(reasons),
        "free": list(s.free) if s.free is not None else None,
        "rot": rot,
        "ev_range": float(ev_alone.range),
        "lp_nc_rel": float(s.nash_conv / max(ev_alone.range, 1e-12)),
        "s1_p0": s1_p0,
        "s1_p1": s1_p1,
        "min_s1_share": float(min(min(s1_p0), min(s1_p1))),
    }
    return ok, ev_alone, s, info


def build_d_neither_nondeg(seed: int, eps: float, require_nondeg: bool = True):
    """Build non-degenerate D_neither_two_stage in th_games format.

    Stage 1: neither player sees the event; P0 picks x in {0..3} (i=x//2, a1=x%2),
             P1 picks y in {0..3} (j=y//2, b1=y%2).
    Usual (1 - eps): ends immediately paying M[x//2, y//2].
    Event (eps): enters stage-2 subgame (x%2, y%2); P0 observes own x (infoset s2_x),
                 P1 observes own y (infoset s2_y), paying E[x%2, y%2, a2, b2] where
                 E = (sub + V) / span(sub + V), range(E) == 1.0.
    Stage-2 infosets remain strictly event-only.
    Returns (game, alone, event_alone, meta).
    """
    M, _N1, _N2, _sub, _V, E, ev_span = draw_t13b_params(seed)
    ok, ev_alone, _s, info = check_t13b_nondeg(E)
    info["seed"] = int(seed)
    info["eps"] = float(eps)
    info["ev_raw_span"] = float(ev_span)
    if require_nondeg:
        assert ok, f"T13-B non-degenerate assertion failed for seed={seed}: {info['reason']}"
        assert abs(ev_alone.range - 1.0) < 1e-12, f"Expected unit event range, got {ev_alone.range}"

    acts4 = list("wxyz")
    acts2 = ["c", "d"]

    usual_node = G.Decision(0, ("s1_blind", 0), {
        acts4[x]: G.Decision(1, ("s1_blind", 1), {
            acts4[y]: G.End(float(M[x // 2, y // 2])) for y in range(4)
        }) for x in range(4)
    })

    def ev_s2(x: int, y: int):
        mat = E[x % 2, y % 2]
        return G.Decision(0, ("s2", 0, x), {
            acts2[a2]: G.Decision(1, ("s2", 1, y), {
                acts2[b2]: G.End(float(mat[a2, b2])) for b2 in (0, 1)
            }) for a2 in (0, 1)
        })

    ev_node = G.Decision(0, ("s1_blind", 0), {
        acts4[x]: G.Decision(1, ("s1_blind", 1), {
            acts4[y]: ev_s2(x, y) for y in range(4)
        }) for x in range(4)
    })

    tree = G.Chance([(1.0 - eps, usual_node), (eps, ev_node)])
    game = G.Game.from_tree(tree, f"t13b_D_nondeg_{seed}_{eps:g}")
    alone = M9.make_alone(game)
    return game, alone, ev_alone, info


def draw_t13b_seeds(
    target_n: int = T13B_TARGET_N,
    start_seed: int = T13B_SEED_START,
    end_seed: int = T13B_SEED_END,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan start_seed..end_seed, keeping the first `target_n` draws that pass
    the non-degenerate assertion and logging every accepted and skipped draw."""
    accepted: list[dict[str, Any]] = []
    audit_log: list[dict[str, Any]] = []
    for seed in range(start_seed, end_seed + 1):
        if len(accepted) >= target_n:
            break
        _M, _N1, _N2, _sub, _V, E, ev_span = draw_t13b_params(seed)
        ok, _ev_alone, _s, info = check_t13b_nondeg(E)
        info["seed"] = int(seed)
        info["ev_raw_span"] = float(ev_span)
        audit_log.append(info)
        if ok:
            accepted.append(info)
    return accepted, audit_log
