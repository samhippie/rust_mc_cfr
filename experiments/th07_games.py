"""Theory Batch 2 (T7): Out-of-pool published-rule game families, round-trip helpers,
deduplication (structure hash + renaming check), feasibility pre-check, and frozen heuristics.

Pre-registered spec: topics/theory/batch-02/T7.md (pre-run amendment: Family 1 = Oshi-Zumo,
replacing Bargaining whose zero-summed u0 - u1, disagreement=0 form had unilateral vetoes).
Seed block: 940,000-941,999 (trial/timing: 941,800-941,899; test: 940,000-941,799).

All builders call `Game.from_tree()`, save as CFRTREE1 via `.save()`, and reload via
`Game.load()` so `side.keys` are plain `int`s compatible with `th02_games.ways()` / `lift()`.
"""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path
from typing import Any

import numpy as np

import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/T07")
TREE_DIR = HOME / "trees"

# Feasibility limits matching th_games.py:826
MAX_MIN_USED = 2500
MAX_SEQ_PROD = 5e7

# Seed partitions (all strictly inside 940,000-941,999)
TRIAL_SEED_BASE = 941_800       # 941,800 - 941,899 (Phase A ONLY)
TEST_A_SMALL_BASE = 940_000     # Part A small/medium game generation
TEST_A_LARGE_BASE = 940_600     # Part A large game generation
TEST_B_BASE = 940_900           # Part B game generation
TEST_B1_SEEDS = list(range(941_400, 941_408))              # 8 seeds
TEST_B1_EXTRA_SEEDS = list(range(941_420, 941_428))        # +8 seeds on "as it is" (total 16)
TEST_B2_SEEDS = list(range(941_410, 941_414))              # 4 paired seeds
TEST_C_ES_SEEDS = list(range(941_500, 941_504))            # 4 seeds for es_early_2k
TEST_C_OS_SEEDS = list(range(941_510, 941_514))            # 4 seeds for os_early_5k


# ---------------------------------------------------------------------------- round-trip & checks


def roundtrip(game: G.Game, path: Path | None = None, name: str | None = None) -> G.Game:
    """Save CFRTREE1 and reload via Game.load() so side.keys are ints for th02_games.ways/lift."""
    TREE_DIR.mkdir(parents=True, exist_ok=True)
    nm = name or game.name
    dst = path if path is not None else (TREE_DIR / f"{nm}.tree")
    dst.parent.mkdir(parents=True, exist_ok=True)
    game.save(str(dst))
    loaded = G.Game.load(str(dst), name=nm)
    return loaded


def tree_bytes_hash(game: G.Game) -> str:
    """SHA-256 of the raw tree arrays (without name)."""
    h = hashlib.sha256()
    h.update(game.nodes.tobytes())
    h.update(game.child.astype("<u4").tobytes())
    h.update(game.prob.astype("<f8").tobytes())
    h.update(game.owner.astype("u1").tobytes())
    return h.hexdigest()


def canonical_preorder_hash(game: G.Game) -> str:
    """Renaming-invariant hash: DFS preorder relabeling infosets by first visit,
    rounding float payoffs/probs to 12 sig digits, ignoring game name & key labels."""
    kind = game.nodes["kind"]
    edges = game.nodes["edges"].astype(int)
    info = game.nodes["info"].astype(int)
    val = game.nodes["value"]
    first = np.cumsum(edges) - edges
    seen_info: dict[int, int] = {}
    h = hashlib.sha256()
    stack = [0]
    while stack:
        u = stack.pop()
        k = int(kind[u])
        n = int(edges[u])
        if k == 0:
            h.update(f"E:{val[u]:.12g};".encode())
        elif k == 1:
            f = int(first[u])
            ps = ",".join(f"{p:.12g}" for p in game.prob[f:f + n])
            h.update(f"C:{n}:{ps};".encode())
            for j in range(n - 1, -1, -1):
                stack.append(int(game.child[f + j]))
        else:
            raw_i = int(info[u])
            cid = seen_info.setdefault(raw_i, len(seen_info))
            h.update(f"D:{k}:{n}:{cid};".encode())
            f = int(first[u])
            for j in range(n - 1, -1, -1):
                stack.append(int(game.child[f + j]))
    return h.hexdigest()


def structure_signature(game: G.Game) -> str:
    """Combined renaming-invariant structural signature (action-order-insensitive
    subtree hash + preorder canonical hash)."""
    kind = game.nodes["kind"]
    edges = game.nodes["edges"].astype(int)
    val = game.nodes["value"]
    first = np.cumsum(edges) - edges
    # Post-order sorted-child hash ignores action/branch permutation and infoset names
    sub = [""] * len(kind)
    for u in np.flatnonzero(kind == 0):
        u = int(u)
        sub[u] = f"E{val[u]:.10g}"
    for nodes, _, _ in reversed(game.floors):
        for u in nodes:
            u = int(u)
            k = int(kind[u])
            f, n = int(first[u]), int(edges[u])
            if k == 1:
                items = sorted(f"{game.prob[f + j]:.10g}:{sub[int(game.child[f + j])]}" for j in range(n))
                sub[u] = hashlib.sha1(("C|" + "|".join(items)).encode()).hexdigest()[:16]
            else:
                items = sorted(sub[int(game.child[f + j])] for j in range(n))
                sub[u] = hashlib.sha1((f"D{k}|" + "|".join(items)).encode()).hexdigest()[:16]
    return f"{canonical_preorder_hash(game)[:24]}:{sub[0]}"


def feasible_for_analysis(game: G.Game) -> bool:
    """Pre-check th_games.py:826 limits before running solve/couplings."""
    n0, n1 = game.side[0].n, game.side[1].n
    return min(n0, n1) <= MAX_MIN_USED and (n0 * n1) <= MAX_SEQ_PROD


def is_trivial_payoff(game: G.Game) -> bool:
    return game.range < 1e-12


def game_meta(game: G.Game, family: str, params: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "name": game.name,
        "family": family,
        "seed": seed,
        "nodes": int(len(game.nodes)),
        "ends": int(len(game.end_value)),
        "sets0": int(game.side[0].m),
        "sets1": int(game.side[1].m),
        "n0": int(game.side[0].n),
        "n1": int(game.side[1].n),
        "range": float(game.range),
        "sig": structure_signature(game),
        "params": params,
    }


def _heuristic_plans_from_raw(raw_game: G.Game, rule_fn) -> list[np.ndarray]:
    """Compute frozen rule-based strategy & plans directly from pre-round-trip string/tuple keys."""
    sigma = []
    for p, side in enumerate(raw_game.side):
        s = np.zeros(side.n, dtype=float)
        s[0] = 1.0
        for k in range(side.m):
            key = side.keys[k]
            acts = side.acts[k]
            probs = np.asarray(rule_fn(p, key, acts), dtype=float)
            probs = np.maximum(probs, 0.0)
            tot = probs.sum()
            if tot <= 0.0:
                probs = np.full(len(acts), 1.0 / len(acts))
            else:
                probs = probs / tot
            s[side.start[k]:side.start[k] + side.count[k]] = probs
        sigma.append(s)
    return raw_game.plans(sigma)


# ---------------------------------------------------------------------------- 1. Oshi-Zumo (Buro 2003 / OpenSpiel oshi_zumo)


def _oshi_zumo_heuristic_fn(max_rounds: int, min_bid: int):
    """Frozen heuristic: proportional-to-remaining-coins bid.
    At round r (0-indexed), bid clamp(round(rem / max(1, max_rounds - r)), min_bid, rem).
    """

    def pick(p: int, key, acts):
        _, r, pos, rem, _ = key
        rounds_left = max(1, max_rounds - r)
        lo = min(min_bid, rem)
        target = max(lo, min(rem, int(round(rem / rounds_left))))
        best_j = min(range(len(acts)), key=lambda j: abs(int(acts[j]) - target))
        out = np.zeros(len(acts))
        out[best_j] = 1.0
        return out

    return pick


def build_oshi_zumo(
    K: int,
    c0_set: tuple[int, ...],
    c1_set: tuple[int, ...],
    max_rounds: int,
    ring_pay: tuple[float, ...],
    min_bid: int = 0,
    coin_tie: float = 0.0,
    prior0: tuple[float, ...] | None = None,
    prior1: tuple[float, ...] | None = None,
    name: str = "oshi_zumo",
) -> tuple[G.Game, list[np.ndarray]]:
    """Published Oshi-Zumo (Buro 2003 / OpenSpiel oshi_zumo): simultaneous coin-bidding
    push game on a 2K+1 ring (-K..+K), private starting coin endowments drawn by chance,
    randomized ring/bonus payoffs (naturally zero-sum, no unilateral veto).
    """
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
    h_plans = _heuristic_plans_from_raw(raw, _oshi_zumo_heuristic_fn(max_rounds, min_bid))
    return roundtrip(raw, name=name), h_plans


def draw_oshi_zumo_params(rng: np.random.Generator, tier: str) -> dict[str, Any]:
    if tier == "part_b":
        # Strictly <= 1,200 nodes, with private starting coin chance draws (presents & bets shifts)
        cfgs = [
            (1, (2, 3), (2, 3), 2, 0),       # 179 nodes
            (1, (2, 3, 4), (2, 3, 4), 2, 0), # 543 nodes
            (2, (2, 3), (2, 3), 2, 0),       # 428 nodes
            (2, (3, 4), (3, 4), 2, 0),       # 946 nodes
            (2, (2, 3, 4), (2, 3, 4), 3, 1), # 591 nodes
            (3, (3, 4), (3, 4), 4, 1),       # 482 nodes
        ]
        K, c0_set, c1_set, max_rounds, min_bid = cfgs[int(rng.integers(len(cfgs)))]
    elif tier == "large":
        cfgs = [
            (2, (6, 7, 8), (6, 7, 8), 3, 0),       # 149,487 nodes
            (2, (5, 6, 7, 8), (5, 6, 7, 8), 3, 0), # 201,597 nodes
            (2, (7, 8, 9), (7, 8, 9), 4, 1),       # 155,659 nodes
        ]
        K, c0_set, c1_set, max_rounds, min_bid = cfgs[int(rng.integers(len(cfgs)))]
    else:  # small/medium (balanced 0-rot and >=1-rot)
        cfgs = [
            (1, (1, 2), (1, 2), 2, 0),
            (1, (2, 3), (2, 3), 2, 0),
            (1, (2, 3), (2, 3), 2, 1),
            (1, (3, 4), (1, 2), 2, 0),
            (1, (2, 3, 4), (2, 3, 4), 2, 0),
            (2, (2, 3), (2, 3), 2, 0),
            (2, (2, 3), (1, 3), 3, 1),
            (2, (3, 4), (3, 4), 2, 0),
            (2, (2, 3, 4), (2, 3, 4), 3, 1),
            (2, (3, 4, 5), (3, 4, 5), 3, 1),
            (3, (3, 4), (3, 4), 4, 1),
        ]
        K, c0_set, c1_set, max_rounds, min_bid = cfgs[int(rng.integers(len(cfgs)))]
    ring = np.sort(rng.uniform(-2.0, 2.0, size=2 * K + 1))
    bonus = float(rng.uniform(1.0, 5.0))
    ring[0] -= bonus
    ring[-1] += bonus
    ring_pay = tuple(float(x) for x in ring)
    coin_tie = 0.0 if rng.random() < 0.6 else float(rng.choice([0.1, 0.25, 0.5]))
    p0 = rng.uniform(0.5, 1.5, size=len(c0_set))
    p1 = rng.uniform(0.5, 1.5, size=len(c1_set))
    return dict(
        K=K, c0_set=c0_set, c1_set=c1_set, max_rounds=max_rounds,
        ring_pay=ring_pay, min_bid=min_bid, coin_tie=coin_tie,
        prior0=tuple(float(x) for x in (p0 / p0.sum())),
        prior1=tuple(float(x) for x in (p1 / p1.sum())),
    )


# ---------------------------------------------------------------------------- 2. Sheriff


def _sheriff_heuristic_fn(M: int, val: float, fine: float, max_bribe: int):
    """Frozen heuristic: Sheriff inspects if max possible fine (M*fine) > offered bribe, else accepts;
    Smuggler chooses k = max(1, M // 2) and offers bribe closest to 0.5 * k * val."""

    def pick(p: int, key, acts):
        kind = key[0]
        out = np.zeros(len(acts))
        if kind == "choose_k":
            target_k = max(1, M // 2)
            idx = acts.index(target_k) if target_k in acts else 0
            out[idx] = 1.0
        elif kind == "bribe":
            _, r, k, _ = key
            target_b = 0.5 * k * val
            best_j = min(range(len(acts)), key=lambda j: abs(acts[j] - target_b))
            out[best_j] = 1.0
        else:  # sheriff respond
            _, r, b, _ = key
            if M * fine > b:
                out[acts.index("ins")] = 1.0
            else:
                out[acts.index("acc")] = 1.0
        return out

    return pick


def build_sheriff(
    M: int,
    R: int,
    bribe_grid: list[int],
    val: float,
    fine: float,
    s_pen: float,
    name: str = "sheriff",
) -> tuple[G.Game, list[np.ndarray]]:
    """Published Sheriff (Farina et al. 2019 / OpenSpiel sheriff) in zero-sum form.
    Smuggler (P0) picks k in {0..M} illegal items, offers bribe b across R rounds.
    Sheriff (P1) inspects (P0 gets -k*fine if k>0 else +s_pen), accepts (P0 gets k*val - b),
    or waits for next round (when r < R).
    """
    bribes = list(bribe_grid)

    def rec(r: int, k: int, hist: tuple):
        moves0 = {}
        for b in bribes:
            pay_ins = -float(k * fine) if k > 0 else float(s_pen)
            pay_acc = float(k * val - b)
            if r == R:
                resp = {"ins": G.End(pay_ins), "acc": G.End(pay_acc)}
            else:
                resp = {
                    "ins": G.End(pay_ins),
                    "acc": G.End(pay_acc),
                    "wait": rec(r + 1, k, hist + (b,)),
                }
            moves0[b] = G.Decision(1, ("resp", r, b, hist), resp)
        return G.Decision(0, ("bribe", r, k, hist), moves0)

    root = G.Decision(0, ("choose_k",), {k: rec(1, k, ()) for k in range(M + 1)})
    raw = G.Game.from_tree(root, name=name)
    h_plans = _heuristic_plans_from_raw(raw, _sheriff_heuristic_fn(M, val, fine, max(bribes)))
    return roundtrip(raw, name=name), h_plans


def draw_sheriff_params(rng: np.random.Generator, tier: str) -> dict[str, Any]:
    if tier == "large":
        M = int(rng.choice([3, 4]))
        R = 2
        if M == 3:
            B = int(rng.integers(95, 130))
        else:
            B = int(rng.integers(85, 120))
        bribe_grid = list(range(B + 1))
        val = float(rng.choice([1.0, 2.0, 3.0, 5.0]))
        ratio = float(rng.choice([1.0, 2.0, 5.0, 10.0, 15.0, 20.0]))
        fine = val * ratio
        s_pen = float(rng.choice([0.0, 1.0, 2.0, 3.0, 5.0]))
    else:  # small/medium
        M = int(rng.choice([2, 3, 4]))
        R = int(rng.choice([1, 2]))
        B = int(rng.integers(2, 11)) if R == 2 else int(rng.integers(3, 18))
        bribe_grid = list(range(B + 1))
        val = float(rng.choice([1.0, 2.0, 3.0, 4.0, 5.0]))
        ratio = float(rng.choice([1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0]))
        fine = val * ratio
        # Include s_pen = 0 sometimes so Sheriff naturally produces both 0-rot and >=1-rot games
        s_pen = 0.0 if rng.random() < 0.4 else float(rng.choice([1.0, 2.0, 3.0, 5.0, 10.0]))
    return dict(M=M, R=R, bribe_grid=bribe_grid, val=val, fine=fine, s_pen=s_pen)


# ---------------------------------------------------------------------------- 3. Mini-Battleship


def _battleship_placements(W: int, H: int, n_ships: int, ship_len: int) -> list[tuple[tuple[int, int], ...]]:
    single = []
    for r in range(H):
        for c in range(W):
            if c + ship_len <= W:
                single.append(tuple((r, c + i) for i in range(ship_len)))
            if ship_len > 1 and r + ship_len <= H:
                single.append(tuple((r + i, c) for i in range(ship_len)))
    if n_ships == 1:
        return single
    out = []
    for a, b in itertools.combinations(single, 2):
        if not (set(a) & set(b)):
            out.append(a + b)
    return out


def _battleship_heuristic_fn(W: int, H: int):
    """Frozen heuristic: checkerboard hunt — place on first valid placement;
    when shooting, target orthogonally adjacent unshot squares after any non-sunk hit,
    else prefer checkerboard cells (r + c) % 2 == 0, then remaining cells."""

    def pick(p: int, key, acts):
        kind = key[0]
        out = np.zeros(len(acts))
        if kind in ("place0", "place1"):
            out[0] = 1.0
            return out
        # key = ("s0"/"s1", own_pos, feedback_tuple, opp_shots)
        fb = key[2]
        hit_cells = [c for c, tag in fb if tag == "H"]
        sunk_present = any(tag == "S" for _, tag in fb)
        # Adjacent targets if a ship is currently wounded
        if hit_cells and not sunk_present:
            adj = []
            for r, c in hit_cells:
                for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nc = (r + dr, c + dc)
                    if nc in acts and nc not in adj:
                        adj.append(nc)
            if adj:
                out[acts.index(adj[0])] = 1.0
                return out
        checker = [c for c in acts if (c[0] + c[1]) % 2 == 0]
        target = checker[0] if checker else acts[0]
        out[acts.index(target)] = 1.0
        return out

    return pick


def build_battleship(
    W: int,
    H: int,
    n_ships: int,
    ship_len: int,
    shots0: int,
    shots1: int,
    hit_pay: float = 1.0,
    sunk_pay: float = 2.0,
    name: str = "bs",
) -> tuple[G.Game, list[np.ndarray]]:
    """Mini-Battleship on W x H board with n_ships of length ship_len.
    Alternating hidden placements, then alternating shots up to (shots0, shots1) with hit/miss/sunk feedback.
    Zero-sum payoff: hit_pay*(hits0 - hits1) + sunk_pay*(sunk0 - sunk1).
    """
    cells = [(r, c) for r in range(H) for c in range(W)]
    places = _battleship_placements(W, H, n_ships, ship_len)
    total_ship_cells = n_ships * ship_len
    # Split each placement into individual ship sets for exact sunk feedback
    place_ships = [
        [frozenset(pl[i * ship_len:(i + 1) * ship_len]) for i in range(n_ships)]
        for pl in places
    ]
    place_all = [frozenset(pl) for pl in places]

    def shoot(turn: int, i0: int, i1: int, s0: tuple, s1: tuple, h0: int, h1: int, k0: int, k1: int, f0: tuple, f1: tuple):
        done0 = len(s0) >= shots0
        done1 = len(s1) >= shots1
        if done0 and done1:
            return G.End(float(hit_pay * (h0 - h1) + sunk_pay * (k0 - k1)))
        if turn == 0 and done0:
            turn = 1
        elif turn == 1 and done1:
            turn = 0
        if turn == 0:
            avail = [c for c in cells if c not in s0]
            moves = {}
            opp_all = place_all[i1]
            opp_ships = place_ships[i1]
            s0_set = set(s0)
            for c in avail:
                hit = 1 if c in opp_all else 0
                new_s0 = s0_set | {c}
                new_k0 = sum(1 for sh in opp_ships if sh <= new_s0)
                if new_k0 > k0:
                    fb = "S"
                elif hit:
                    fb = "H"
                else:
                    fb = "M"
                moves[c] = shoot(1, i0, i1, s0 + (c,), s1, h0 + hit, h1, new_k0, k1, f0 + ((c, fb),), f1)
            return G.Decision(0, ("s0", i0, f0, s1), moves)
        else:
            avail = [c for c in cells if c not in s1]
            moves = {}
            opp_all = place_all[i0]
            opp_ships = place_ships[i0]
            s1_set = set(s1)
            for c in avail:
                hit = 1 if c in opp_all else 0
                new_s1 = s1_set | {c}
                new_k1 = sum(1 for sh in opp_ships if sh <= new_s1)
                if new_k1 > k1:
                    fb = "S"
                elif hit:
                    fb = "H"
                else:
                    fb = "M"
                moves[c] = shoot(0, i0, i1, s0, s1 + (c,), h0, h1 + hit, k0, new_k1, f0, f1 + ((c, fb),))
            return G.Decision(1, ("s1", i1, f1, s0), moves)

    root = G.Decision(
        0,
        ("place0",),
        {
            i0: G.Decision(
                1,
                ("place1",),
                {
                    i1: shoot(0, i0, i1, (), (), 0, 0, 0, 0, (), ())
                    for i1 in range(len(places))
                },
            )
            for i0 in range(len(places))
        },
    )
    raw = G.Game.from_tree(root, name=name)
    h_plans = _heuristic_plans_from_raw(raw, _battleship_heuristic_fn(W, H))
    return roundtrip(raw, name=name), h_plans


def draw_battleship_params(rng: np.random.Generator, tier: str) -> dict[str, Any]:
    if tier == "large":
        cfg = int(rng.choice([0, 1, 2]))
        if cfg == 0:
            W, H, n_ships, ship_len, shots0, shots1 = 2, 3, 2, 2, 2, 2   # 135,895 nodes
        elif cfg == 1:
            W, H, n_ships, ship_len, shots0, shots1 = 2, 3, 1, 1, 3, 2   # 170,065 nodes
        else:
            W, H, n_ships, ship_len, shots0, shots1 = 2, 3, 1, 2, 3, 2   # 231,477 nodes
        hit_pay = float(rng.choice([1.0, 2.0, 3.0]))
        sunk_pay = float(rng.choice([0.0, 1.0, 2.0, 4.0]))
    else:  # small/medium
        configs = [
            (2, 2, 1, 1, 1, 1),   # 341 nodes
            (2, 2, 1, 2, 1, 1),   # 341 nodes
            (2, 2, 2, 1, 1, 1),   # 763 nodes
            (2, 3, 1, 1, 1, 1),   # 1,555 nodes
            (2, 3, 1, 2, 1, 1),   # 2,115 nodes
            (2, 2, 1, 1, 2, 2),   # 3,413 nodes
            (2, 2, 1, 2, 2, 2),   # 3,413 nodes
        ]
        W, H, n_ships, ship_len, shots0, shots1 = configs[int(rng.integers(len(configs)))]
        hit_pay = float(rng.choice([1.0, 2.0, 3.0, 5.0]))
        sunk_pay = float(rng.choice([0.0, 1.0, 2.0, 3.0, 5.0]))
    return dict(W=W, H=H, n_ships=n_ships, ship_len=ship_len, shots0=shots0, shots1=shots1, hit_pay=hit_pay, sunk_pay=sunk_pay)


# ---------------------------------------------------------------------------- 4. River & 3-street poker endgames


def _poker_heuristic_fn(K: int):
    """Frozen heuristic: pot-odds MDF caller.
    When facing a bet of `to_call` into `pot_before`, call if hand rank is in the top
    MDF = pot_before / (pot_before + to_call) fraction of possible ranks (0..K-1), else fold.
    When opening (check/bet), bet smallest size with top 1/3 or bottom 1/6, else check."""

    def pick(p: int, key, acts):
        # key = (p, card_strength_frac, to_call, pot_before, ...)
        strength = float(key[1])
        to_call = float(key[2])
        pot_before = float(key[3])
        out = np.zeros(len(acts))
        if to_call > 0.0:
            mdf = pot_before / max(pot_before + to_call, 1e-12)
            # Call with top MDF fraction of hands (threshold = 1 - mdf)
            if strength >= 1.0 - mdf - 1e-12:
                out[acts.index("c")] = 1.0
            else:
                out[acts.index("f")] = 1.0
        else:
            bet_acts = [a for a in acts if a != "k"]
            if bet_acts and (strength >= 2.0 / 3.0 - 1e-12 or strength <= 1.0 / 6.0 + 1e-12):
                out[acts.index(bet_acts[0])] = 1.0
            else:
                out[acts.index("k")] = 1.0
        return out

    return pick


def build_river(
    K: int,
    bets: tuple[float, ...],
    cap: int,
    pot: float = 2.0,
    name: str = "river",
    card_probs: list[float] | None = None,
) -> tuple[G.Game, list[np.ndarray]]:
    """River call/bluff poker endgame: distinct private ranks c0 != c1 in {0..K-1},
    pot size `pot`, bet/raise fractions `bets` of current pot, raise cap `cap`."""
    half_pot = 0.5 * pot
    denom = max(K - 1, 1)

    def showdown(c0: int, c1: int, inv0: float, inv1: float) -> float:
        if c0 == c1:
            return 0.0
        return (half_pot + inv1) if c0 > c1 else -(half_pot + inv0)

    def act(p: int, c0: int, c1: int, hist: tuple, raises: int, inv0: float, inv1: float, last_check: bool):
        pot_now = pot + inv0 + inv1
        to_call = (inv1 - inv0) if p == 0 else (inv0 - inv1)
        card = c0 if p == 0 else c1
        strength = card / denom
        key = (p, strength, to_call, pot_now - to_call, card, hist)
        moves = {}
        if to_call <= 0.0:
            if last_check:
                moves["k"] = G.End(showdown(c0, c1, inv0, inv1))
            else:
                moves["k"] = act(1 - p, c0, c1, hist + ("k",), raises, inv0, inv1, True)
            if raises < cap:
                for b in bets:
                    amt = b * pot_now
                    ni0 = inv0 + amt if p == 0 else inv0
                    ni1 = inv1 + amt if p == 1 else inv1
                    moves[f"b{b:g}"] = act(1 - p, c0, c1, hist + (f"b{b:g}",), raises + 1, ni0, ni1, False)
        else:
            # Fold: player p loses half_pot + own invested
            moves["f"] = G.End(-(half_pot + inv0) if p == 0 else (half_pot + inv1))
            # Call: match opponent's invested
            ci = max(inv0, inv1)
            moves["c"] = G.End(showdown(c0, c1, ci, ci))
            if raises < cap:
                pot_after_call = pot + 2.0 * ci
                for b in bets:
                    amt = b * pot_after_call
                    ni0 = ci + amt if p == 0 else inv0
                    ni1 = ci + amt if p == 1 else inv1
                    moves[f"r{b:g}"] = act(1 - p, c0, c1, hist + (f"r{b:g}",), raises + 1, ni0, ni1, False)
        return G.Decision(p, key, moves)

    pairs = [(c0, c1) for c0 in range(K) for c1 in range(K) if c0 != c1]
    if card_probs is None:
        probs = [1.0 / len(pairs)] * len(pairs)
    else:
        ps = np.asarray([card_probs[c0] * card_probs[c1] for c0, c1 in pairs], dtype=float)
        probs = (ps / ps.sum()).tolist()
    branches = [(pr, act(0, c0, c1, (), 0, 0.0, 0.0, False)) for pr, (c0, c1) in zip(probs, pairs)]
    raw = G.Game.from_tree(G.Chance(branches), name=name)
    h_plans = _heuristic_plans_from_raw(raw, _poker_heuristic_fn(K))
    return roundtrip(raw, name=name), h_plans


def build_3street(
    K: int,
    B: int,
    bets: tuple[float, ...],
    cap: int,
    pot: float = 2.0,
    board_probs: tuple[float, ...] | None = None,
    match_bonus: int = 1,
    name: str = "poker3s",
    distinct_hole: bool = False,
    B_river: int | None = None,
    hole_probs: tuple[float, ...] | None = None,
) -> tuple[G.Game, list[np.ndarray]]:
    """3-street poker endgame with public board card draws between streets.
    Street 0: private hole cards (c0, c1) in {0..K-1}.
    Between street 0->1: public board card b1 in {0..B-1}.
    Between street 1->2: public board card b2 in {0..B_river-1} (B_river defaults to B).
    Hand rank: matches = count of board cards matching hole card; score = matches * match_bonus * K + hole.
    """
    half_pot = 0.5 * pot
    b_r = B if B_river is None else B_river
    b_probs_t = [1.0 / B] * B if (board_probs is None or len(board_probs) < B) else list(board_probs[:B])
    b_probs_t = [p / sum(b_probs_t) for p in b_probs_t]
    b_probs_r = [1.0 / b_r] * b_r if (board_probs is None or len(board_probs) < b_r) else list(board_probs[:b_r])
    b_probs_r = [p / sum(b_probs_r) for p in b_probs_r]
    max_score = 2 * match_bonus * K + (K - 1)

    def hand_score(c: int, board: tuple) -> int:
        matches = sum(1 for bc in board if bc == c)
        return matches * match_bonus * K + c

    def showdown(c0: int, c1: int, board: tuple, inv0: float, inv1: float) -> float:
        s0, s1 = hand_score(c0, board), hand_score(c1, board)
        if s0 == s1:
            return 0.0
        return (half_pot + inv1) if s0 > s1 else -(half_pot + inv0)

    def next_street(st: int, c0: int, c1: int, board: tuple, hist: tuple, inv0: float, inv1: float):
        if st >= 2:
            return G.End(showdown(c0, c1, board, inv0, inv1))
        if st == 0:
            probs_s = b_probs_t
            cnt_s = B
        else:
            probs_s = b_probs_r
            cnt_s = b_r
        if cnt_s == 1:
            return act(0, st + 1, c0, c1, board + (0,), hist + ("/0",), 0, inv0, inv1, False)
        return G.Chance([
            (probs_s[bc], act(0, st + 1, c0, c1, board + (bc,), hist + (f"/{bc}",), 0, inv0, inv1, False))
            for bc in range(cnt_s)
        ])

    def act(p: int, st: int, c0: int, c1: int, board: tuple, hist: tuple, raises: int, inv0: float, inv1: float, last_check: bool):
        pot_now = pot + inv0 + inv1
        to_call = (inv1 - inv0) if p == 0 else (inv0 - inv1)
        card = c0 if p == 0 else c1
        strength = hand_score(card, board) / max(max_score, 1)
        key = (p, strength, to_call, pot_now - to_call, st, card, board, hist)
        moves = {}
        if to_call <= 0.0:
            if last_check:
                moves["k"] = next_street(st, c0, c1, board, hist + ("k",), inv0, inv1)
            else:
                moves["k"] = act(1 - p, st, c0, c1, board, hist + ("k",), raises, inv0, inv1, True)
            if raises < cap:
                for b in bets:
                    amt = b * pot_now
                    ni0 = inv0 + amt if p == 0 else inv0
                    ni1 = inv1 + amt if p == 1 else inv1
                    moves[f"b{b:g}"] = act(1 - p, st, c0, c1, board, hist + (f"b{b:g}",), raises + 1, ni0, ni1, False)
        else:
            moves["f"] = G.End(-(half_pot + inv0) if p == 0 else (half_pot + inv1))
            ci = max(inv0, inv1)
            moves["c"] = next_street(st, c0, c1, board, hist + ("c",), ci, ci)
            if raises < cap:
                pot_after_call = pot + 2.0 * ci
                for b in bets:
                    amt = b * pot_after_call
                    ni0 = ci + amt if p == 0 else inv0
                    ni1 = ci + amt if p == 1 else inv1
                    moves[f"r{b:g}"] = act(1 - p, st, c0, c1, board, hist + (f"r{b:g}",), raises + 1, ni0, ni1, False)
        return G.Decision(p, key, moves)

    if distinct_hole:
        pairs = [(c0, c1) for c0 in range(K) for c1 in range(K) if c0 != c1]
    else:
        pairs = [(c0, c1) for c0 in range(K) for c1 in range(K)]
    if hole_probs is None:
        h_ps = [1.0 / len(pairs)] * len(pairs)
    else:
        arr = np.asarray([hole_probs[c0] * hole_probs[c1] for c0, c1 in pairs], dtype=float)
        h_ps = (arr / arr.sum()).tolist()
    branches = [(pr, act(0, 0, c0, c1, (), (), 0, 0.0, 0.0, False)) for pr, (c0, c1) in zip(h_ps, pairs)]
    raw = G.Game.from_tree(G.Chance(branches), name=name)
    h_plans = _heuristic_plans_from_raw(raw, _poker_heuristic_fn(K))
    return roundtrip(raw, name=name), h_plans


def draw_river_params(rng: np.random.Generator, tier: str) -> dict[str, Any]:
    K = int(rng.integers(4, 13))
    n_bets = int(rng.choice([1, 2, 3]))
    pool = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    bets = tuple(sorted(float(x) for x in rng.choice(pool, size=n_bets, replace=False)))
    cap = 1 if (n_bets >= 3 or K >= 10) else int(rng.choice([1, 2]))
    pot = float(rng.choice([1.0, 2.0, 4.0]))
    if rng.random() < 0.3:
        raw_p = rng.uniform(0.5, 2.5, size=K)
        card_probs = (raw_p / raw_p.sum()).tolist()
    else:
        card_probs = None
    return dict(K=K, bets=bets, cap=cap, pot=pot, card_probs=card_probs)


def draw_3street_params(rng: np.random.Generator, tier: str) -> dict[str, Any]:
    if tier == "part_b":
        K = 2
        if rng.random() < 0.5:
            B, B_river = 2, 1
        else:
            B, B_river = 1, 2
        cap = 1
        bets = (float(rng.choice([0.5, 0.75, 1.0, 1.5, 2.0])),)
        pot = float(rng.choice([1.0, 2.0, 4.0]))
        raw_b = rng.uniform(0.3, 1.7, size=max(B, B_river))
        board_probs = tuple(float(x) for x in (raw_b / raw_b.sum()))
        match_bonus = int(rng.choice([1, 2]))
        hole_probs = None
        if rng.random() < 0.4:
            rh = rng.uniform(0.5, 2.0, size=K)
            hole_probs = tuple(float(x) for x in (rh / rh.sum()))
        return dict(K=K, B=B, B_river=B_river, bets=bets, cap=cap, pot=pot, board_probs=board_probs,
                    match_bonus=match_bonus, distinct_hole=False, hole_probs=hole_probs)
    elif tier == "large":
        K = 4
        if rng.random() < 0.5:
            B, B_river = 2, 1   # 166,765 nodes
        else:
            B, B_river = 1, 2   # 164,581 nodes
        cap = 2
        pool = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0]
        bets = tuple(sorted(float(x) for x in rng.choice(pool, size=2, replace=False)))
        pot = float(rng.choice([1.0, 2.0, 4.0]))
        raw_b = rng.uniform(0.4, 1.6, size=max(B, B_river))
        board_probs = tuple(float(x) for x in (raw_b / raw_b.sum()))
        match_bonus = int(rng.choice([1, 2]))
        return dict(K=K, B=B, B_river=B_river, bets=bets, cap=cap, pot=pot, board_probs=board_probs,
                    match_bonus=match_bonus, distinct_hole=True)
    else:
        K = int(rng.choice([2, 3]))
        B = 2
        cap = 1
        bets = (float(rng.choice([0.5, 1.0, 1.5, 2.0])),)
        pot = float(rng.choice([1.0, 2.0, 4.0]))
        board_probs = tuple(float(x) for x in (rng.uniform(0.4, 1.6, size=B)))
        match_bonus = int(rng.choice([1, 2]))
        return dict(K=K, B=B, bets=bets, cap=cap, pot=pot, board_probs=board_probs, match_bonus=match_bonus, distinct_hole=False)


# ---------------------------------------------------------------------------- unified builder & registry


FAMILIES = ("oshi_zumo", "sheriff", "battleship", "poker")


def build_game(family: str, params: dict[str, Any], name: str) -> tuple[G.Game, list[np.ndarray]]:
    if family == "oshi_zumo":
        return build_oshi_zumo(**params, name=name)
    elif family == "sheriff":
        return build_sheriff(**params, name=name)
    elif family == "battleship":
        return build_battleship(**params, name=name)
    elif family == "river":
        return build_river(**params, name=name)
    elif family == "3street":
        return build_3street(**params, name=name)
    else:
        raise ValueError(f"unknown family: {family}")


def draw_params(family: str, rng: np.random.Generator, tier: str) -> tuple[str, dict[str, Any]]:
    """Return (builder_kind, params_dict)."""
    if family == "oshi_zumo":
        return "oshi_zumo", draw_oshi_zumo_params(rng, tier)
    elif family == "sheriff":
        return "sheriff", draw_sheriff_params(rng, tier)
    elif family == "battleship":
        return "battleship", draw_battleship_params(rng, tier)
    elif family == "poker":
        if tier in ("part_b", "large"):
            return "3street", draw_3street_params(rng, tier)
        return "river", draw_river_params(rng, tier)
    else:
        raise ValueError(f"unknown family: {family}")


def sample_one(family: str, seed: int, tier: str, name: str, seen_sigs: set[str] | None = None,
               check_feasible: bool = True, max_tries: int = 50,
               min_nodes: int = 1, max_nodes: int = 10_000_000) -> tuple[G.Game, list[np.ndarray], dict[str, Any]]:
    """Deterministically draw one feasible, non-duplicate game for (family, tier) starting from seed."""
    rng = np.random.default_rng(seed)
    for attempt in range(max_tries):
        kind, params = draw_params(family, rng, tier)
        game, h_plans = build_game(kind, params, name=name)
        n = len(game.nodes)
        if n < min_nodes or n > max_nodes:
            continue
        if is_trivial_payoff(game):
            continue
        if check_feasible and not feasible_for_analysis(game):
            continue
        sig = structure_signature(game)
        if seen_sigs is not None and sig in seen_sigs:
            continue
        if seen_sigs is not None:
            seen_sigs.add(sig)
        meta = game_meta(game, family, {"kind": kind, **params}, seed)
        meta["attempt"] = attempt
        return game, h_plans, meta
    raise RuntimeError(f"could not draw feasible unique game for {family}/{tier} seed={seed} in {max_tries} tries")


def build_suite_part_a_large(base_seed: int = TEST_A_LARGE_BASE) -> list[tuple[G.Game, dict[str, Any]]]:
    """10 large games (100k-250k nodes): Oshi-Zumo (3), Sheriff (2), Battleship (2), 3-street poker (3)."""
    spec = [("oshi_zumo", 3), ("sheriff", 2), ("battleship", 2), ("poker", 3)]
    out, seen = [], set()
    idx = 0
    for fam, count in spec:
        for j in range(count):
            nm = f"A_large_{fam}_{j}"
            g, _, meta = sample_one(
                fam, base_seed + idx * 17, "large", nm,
                seen_sigs=seen, check_feasible=False,
                min_nodes=100_000, max_nodes=250_000,
            )
            out.append((g, meta))
            idx += 1
    return out


def build_suite_part_b(n_per_family: int = 12, base_seed: int = TEST_B_BASE) -> list[tuple[G.Game, dict[str, Any]]]:
    """24-36 trees <= 1,200 nodes: equal split of Oshi-Zumo and 3-street poker."""
    out, seen = [], set()
    idx = 0
    for fam in ("oshi_zumo", "poker"):
        for j in range(n_per_family):
            nm = f"B_{fam}_{j}"
            g, _, meta = sample_one(
                fam, base_seed + idx * 13, "part_b", nm,
                seen_sigs=seen, check_feasible=True,
                min_nodes=20, max_nodes=1200,
            )
            out.append((g, meta))
            idx += 1
    return out


def build_suite_part_a_small(target_per_stratum: int = 24, base_seed: int = TEST_A_SMALL_BASE,
                             max_draws_per_fam: int = 120) -> list[tuple[G.Game, list[np.ndarray], G.Solution, int, dict[str, Any]]]:
    """Draw >=24 0-rotation and >=24 >=1-rotation games balanced across the 4 families.
    Returns list of (game, heuristic_plans, solution_inner, rotations, meta).
    """
    zero, pos, seen = [], [], set()
    zero_by_fam = {f: 0 for f in FAMILIES}
    pos_by_fam = {f: 0 for f in FAMILIES}
    # Round-robin across families up to max_draws_per_fam
    for step in range(max_draws_per_fam):
        if len(zero) >= target_per_stratum and len(pos) >= target_per_stratum:
            break
        for fi, fam in enumerate(FAMILIES):
            if len(zero) >= target_per_stratum and len(pos) >= target_per_stratum:
                break
            seed = base_seed + fi * 150 + step
            nm = f"A_{fam}_{step:03d}"
            try:
                g, h_plans, meta = sample_one(
                    fam, seed, "small", nm,
                    seen_sigs=seen, check_feasible=True, max_tries=5,
                    min_nodes=25, max_nodes=6000,
                )
            except RuntimeError:
                continue
            s = G.solve(g, inner=True)
            if s.free is None or s.nash_conv > 1e-11 * g.range:
                continue
            rot = int(G._shares(g, s.used)[0] - s.free[0])
            meta["rotations"] = rot
            meta["free0"], meta["free1"] = int(s.free[0]), int(s.free[1])
            meta["nash_conv_sol"] = float(s.nash_conv / g.range)
            # Balance cap: don't flood one family beyond half the stratum unless needed
            if rot == 0:
                if len(zero) < target_per_stratum and zero_by_fam[fam] < max(target_per_stratum // 2, 12):
                    zero.append((g, h_plans, s, rot, meta))
                    zero_by_fam[fam] += 1
            else:
                if len(pos) < target_per_stratum and pos_by_fam[fam] < max(target_per_stratum // 2, 12):
                    pos.append((g, h_plans, s, rot, meta))
                    pos_by_fam[fam] += 1
    return zero + pos
