"""Topic T10: Game generation, card-rename deduplication, and exact LP box bounds.

Implements all Batch 2 critic fixes required by topics/theory/batch-03/T10.md:
  1. Card-rename deduplication via deterministic WL `colours` (mirroring
     th_pool_twins.py) against ALL Batch 1 pool trees, th_pool.used() (topics
     4, 17, 25, 34, 35), concrete names in wiki/games/used-games.md, and
     already-accepted T10 games.
  2. Exact LP box denominator (`box_diag`, `box_max`, plus reached-only
     sensitivity) computed from 2n exact LPs over the Nash polytope E_0 via
     th_games.extent() — NO MCMC diam(E_0).
  3. Game-trait stratification: `norot` (rotations == 0) vs `rot` (rotations > 0)
     from the exact interior Nash solution `solve(game, inner=True)`.
  4. Active 2-stage same-path tree verification (`has_active_2stage`).

Seed blocks (reserved in topics/theory/used-games.md):
  - Trial / timing: 962,900–962,999
  - Fresh test runs: 961,000–962,899
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import th_games as G
import th_pool as P
import th_pool_twins as TW

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RESULTS = HERE.parent / "results"
HOME = Path("F:/claude-hdd-scratch/theory/T10")

TRIAL_START, TRIAL_END = 962_900, 962_999
TEST_START, TEST_END = 961_000, 962_899

DEDUP_CACHE = HOME / "dedup_index.json"


# ----------------------------------------------------------------------------
# Deterministic WL card-rename isomorphism signature (mirrors th_pool_twins.py)
# ----------------------------------------------------------------------------

def _h(obj) -> str:
    """Process-independent 64-bit digest (replaces salted Python hash())."""
    s = repr(obj).encode("utf-8")
    return hashlib.blake2b(s, digest_size=8).hexdigest()


def numbers_key(game: G.Game) -> str:
    """Cheap renaming-invariant fingerprint identical in structure to th_pool_twins.numbers()."""
    return repr(TW.numbers(game))


def colours_det(game: G.Game, rounds: int = 5) -> str:
    """Deterministic Weisfeiler-Leman colour signature mirroring th_pool_twins.colours().

    Blind to chance branch ordering and information-set numbering, so renamed-card
    twins receive identical signatures while perturbed payoffs differ.
    """
    r = game.range if game.range > 0 else 1.0
    kind = game.nodes["kind"].tolist()
    edges = game.nodes["edges"].tolist()
    info = game.nodes["info"].tolist()
    child = game.child.tolist()
    first = (np.cumsum(edges) - edges).tolist()
    prob = np.round(game.prob, 12).tolist()
    value = (np.round(game.nodes["value"] / r, 9) + 0.0).tolist()
    sets = ["0"] * len(game.owner)
    below = ["0"] * len(kind)
    for _ in range(rounds):
        below = ["0"] * len(kind)
        above = ["0"] * len(kind)
        there: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for i in reversed(range(len(kind))):
            e = range(first[i], first[i] + edges[i])
            if kind[i] == 1:
                kids = sorted((prob[j], below[child[j]]) for j in e)
            else:
                kids = [below[child[j]] for j in e]
            below[i] = _h((kind[i], value[i], sets[info[i]] if kind[i] > 1 else "0", kids))
        for i in range(len(kind)):
            if kind[i] > 1:
                there[info[i]].append((below[i], above[i]))
            for j in range(first[i], first[i] + edges[i]):
                tag = prob[j] if kind[i] == 1 else j - first[i]
                above[child[j]] = _h((above[i], below[i], tag))
        sets = [_h(sorted(there[k])) for k in range(len(sets))]
    return _h((below[0], sorted(sets)))


def game_signature(game: G.Game) -> tuple[str, str]:
    """(numbers_key, colours_det) pair for exact card-rename deduplication."""
    return numbers_key(game), colours_det(game)


def scrape_wiki_used_names() -> list[str]:
    """Extract concrete game names listed in wiki/games/used-games.md (if exportable)."""
    paths = [
        REPO_ROOT / "wiki" / "games" / "used-games.md",
        REPO_ROOT / "wiki" / "games" / "used-games-history.md",
    ]
    pat = re.compile(
        r"\b(?:signal|duel|leduc|goofspiel|liars-dice|kuhn)(?::[A-Za-z0-9_=:+\-.]+)*"
    )
    found: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for m in pat.findall(txt):
            # Skip placeholders like :S, :B, :N, :D or trailing punctuation
            m = m.rstrip(".,;:")
            if re.search(r"[:+](?:S|B|N|D)\b", m):
                continue
            if m in ("signal", "duel", "goofspiel", "liars-dice"):
                continue
            found.add(m)
    return sorted(found)


class DedupIndex:
    """Lazy two-step card-rename deduplication index covering pool + used + accepted T10 games.

    Step 1: exact renaming-invariant `numbers(game)` bucket (size + moments + sorted losses).
    Step 2: deterministic WL `colours_det(game)` evaluated ONLY on `numbers` collisions
    (exact same two-step architecture as th_pool_twins.py, but deterministic & fast).
    """

    def __init__(
        self,
        by_num_names: dict[str, list[str]] | None = None,
        by_num_cols: dict[str, list[str]] | None = None,
        meta: dict | None = None,
    ):
        self.by_num_names: dict[str, list[str]] = defaultdict(list)
        self.by_num_cols: dict[str, set[str]] = defaultdict(set)
        self.meta: dict = meta or {}
        if by_num_names:
            for k, vs in by_num_names.items():
                self.by_num_names[k].extend(vs)
        if by_num_cols:
            for k, vs in by_num_cols.items():
                self.by_num_cols[k].update(vs)
        self._col_cache: dict[str, str] = {}

    def _get_ref_col(self, name: str) -> str | None:
        if name in self._col_cache:
            return self._col_cache[name]
        try:
            g = G.Game.lab(name)
            col = colours_det(g)
            self._col_cache[name] = col
            return col
        except Exception:
            return None

    def has_game(self, game: G.Game) -> tuple[bool, tuple[str, str]]:
        num = numbers_key(game)
        names = self.by_num_names.get(num, ())
        cols = self.by_num_cols.get(num, ())
        if not names and not cols:
            # No collision at all -> definitely not a twin; skip colours_det until added
            return False, (num, "")
        col = colours_det(game)
        if col in cols:
            return True, (num, col)
        # Resolve any lazy reference names in this numbers bucket
        for ref_name in names:
            rcol = self._get_ref_col(ref_name)
            if rcol is not None:
                self.by_num_cols[num].add(rcol)
                if rcol == col:
                    return True, (num, col)
        return False, (num, col)

    def add_game(self, game: G.Game, num: str, col: str) -> None:
        if not col:
            col = colours_det(game)
        self.by_num_cols[num].add(col)

    def add_ref_name(self, num: str, name: str) -> None:
        if name not in self.by_num_names[num]:
            self.by_num_names[num].append(name)

    def save(self, path: Path = DEDUP_CACHE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": self.meta,
            "by_num_names": {k: v for k, v in self.by_num_names.items() if v},
            "by_num_cols": {k: sorted(v) for k, v in self.by_num_cols.items() if v},
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path = DEDUP_CACHE) -> "DedupIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            data.get("by_num_names", {}),
            data.get("by_num_cols", {}),
            data.get("meta", {}),
        )


def build_dedup_index(
    cache_path: Path = DEDUP_CACHE,
    force: bool = False,
    max_nodes: int = 600,
) -> DedupIndex:
    """Build (or load cached) lazy two-step dedup index for trees with nodes <= max_nodes.

    Covers ALL Batch 1 pool trees (nodes <= max_nodes), ALL th_pool.used() trees
    (topics 4, 17, 25, 34, 35, nodes <= max_nodes), and concrete game names scraped
    from wiki/games/used-games.md. Skipping trees with nodes > max_nodes is exact
    because card-rename isomorphism preserves node count.
    """
    if cache_path.exists() and not force:
        return DedupIndex.load(cache_path)

    idx = DedupIndex()
    counts = {
        "max_nodes": max_nodes,
        "pool_ok": 0,
        "pool_skipped_size": 0,
        "pool_fail": 0,
        "th_pool_used_ok": 0,
        "th_pool_used_skipped_size": 0,
        "th_pool_used_fail": 0,
        "wiki_ok": 0,
        "wiki_skipped_size": 0,
        "wiki_skip": 0,
        "unique_numbers": 0,
    }
    seen_names: set[str] = set()

    # 1. ALL Batch 1 pool trees (filter by nodes <= max_nodes — exact for isomorphism)
    pool_df = P.pool()
    for row in pool_df.itertuples(index=False):
        name = row.name
        if name in seen_names:
            continue
        seen_names.add(name)
        if int(row.nodes) > max_nodes:
            counts["pool_skipped_size"] += 1
            continue
        try:
            g = G.Game.lab(name)
            idx.add_ref_name(numbers_key(g), name)
            counts["pool_ok"] += 1
        except Exception:
            counts["pool_fail"] += 1

    # 2. ALL used games from th_pool.used() (topics 4, 17, 25, 34, 35)
    known = P.Lines(P.HOME / "trees.jsonl")
    used_map = P.used(known)
    for text in used_map.values():
        name, _, _ = text.rpartition(" of topic ")
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        info = known.get(name)
        if info is not None and int(info.get("nodes", 0)) > max_nodes:
            counts["th_pool_used_skipped_size"] += 1
            continue
        try:
            g = G.Game.lab(name)
            if len(g.nodes) > max_nodes:
                counts["th_pool_used_skipped_size"] += 1
                continue
            idx.add_ref_name(numbers_key(g), name)
            counts["th_pool_used_ok"] += 1
        except Exception:
            counts["th_pool_used_fail"] += 1

    # 3. Concrete names scraped from wiki/games/used-games.md (+ history)
    for name in scrape_wiki_used_names():
        if name in seen_names:
            continue
        seen_names.add(name)
        info = known.get(name)
        if info is not None and int(info.get("nodes", 0)) > max_nodes:
            counts["wiki_skipped_size"] += 1
            continue
        try:
            g = G.Game.lab(name)
            if len(g.nodes) > max_nodes:
                counts["wiki_skipped_size"] += 1
                continue
            idx.add_ref_name(numbers_key(g), name)
            counts["wiki_ok"] += 1
        except Exception:
            counts["wiki_skip"] += 1

    counts["unique_numbers"] = len(idx.by_num_names)
    idx.meta = counts
    idx.save(cache_path)
    return idx


# ----------------------------------------------------------------------------
# Exact LP box denominator over the Nash polytope E_0 (NO MCMC diam(E_0))
# ----------------------------------------------------------------------------

def exact_box_bounds(game: G.Game, s: G.Solution) -> dict:
    """Compute exact bounding box of the Nash polytope E_0 via 2n LPs (th_games.extent).

    For unused sequences (s.used[p][i] == False), strict complementarity guarantees
    lo_i = hi_i = 0 over all Nash equilibria. For every used sequence i >= 1,
    compute lo_i, hi_i = extent(game, s, p, e_i).

    Returns both full-E_0 metrics (`box_diag`, `box_max`) and reached-only metrics
    (`box_diag_reached`, `box_max_reached`) restricted to information sets reached
    by chance and opponent equilibrium play (`game.reach(p, s.x)[info[i]] > 0`).
    """
    lo_list = []
    hi_list = []
    span_list = []
    reached_list = []
    used_lps = 0

    per_player = {}
    for p, side in enumerate(game.side):
        n = side.n
        lo = np.zeros(n, dtype=float)
        hi = np.zeros(n, dtype=float)
        reach_info = game.reach(p, s.x)
        reach_seq = np.zeros(n, dtype=bool)
        reach_seq[1:] = reach_info[side.info[1:]] > 1e-12
        for i in range(1, n):
            if not s.used[p][i]:
                continue
            c = np.zeros(n, dtype=float)
            c[i] = 1.0
            a, b = G.extent(game, s, p, c)
            lo[i] = max(0.0, a)
            hi[i] = max(lo[i], b)
            used_lps += 2
        span = np.maximum(0.0, hi - lo)
        lo_list.append(lo)
        hi_list.append(hi)
        span_list.append(span)
        reached_list.append(reach_seq)
        per_player[f"box_diag_{p}"] = float(np.sqrt(np.sum(span[1:] ** 2)))
        per_player[f"box_max_{p}"] = float(np.max(span[1:], initial=0.0))
        rspan = span[1:][reach_seq[1:]]
        per_player[f"box_diag_reached_{p}"] = float(np.sqrt(np.sum(rspan ** 2)))
        per_player[f"box_max_reached_{p}"] = float(np.max(rspan, initial=0.0))
        per_player[f"n_free_coord_{p}"] = int(np.sum(span[1:] > 1e-8))
        per_player[f"n_free_coord_reached_{p}"] = int(np.sum(rspan > 1e-8))

    all_span = np.concatenate([span_list[0][1:], span_list[1][1:]])
    all_reach = np.concatenate([reached_list[0][1:], reached_list[1][1:]])
    r_span = all_span[all_reach]

    box_diag = float(np.sqrt(np.sum(all_span ** 2)))
    box_max = float(np.max(all_span, initial=0.0))
    box_diag_reached = float(np.sqrt(np.sum(r_span ** 2)))
    box_max_reached = float(np.max(r_span, initial=0.0))

    return {
        "lo": lo_list,
        "hi": hi_list,
        "span": span_list,
        "reached_mask": reached_list,
        "lps_solved": used_lps,
        "box_diag": box_diag,
        "box_max": box_max,
        "box_diag_reached": box_diag_reached,
        "box_max_reached": box_max_reached,
        "n_free_coord": int(np.sum(all_span > 1e-8)),
        "n_free_coord_reached": int(np.sum(r_span > 1e-8)),
        **per_player,
    }


def plan_distances(
    z_a: list[np.ndarray],
    z_b: list[np.ndarray],
    box: dict,
) -> dict:
    """Normalized distances between two joint plans z_a, z_b using exact LP box bounds."""
    diff0 = z_a[0][1:] - z_b[0][1:]
    diff1 = z_a[1][1:] - z_b[1][1:]
    diff = np.concatenate([diff0, diff1])
    rmask = np.concatenate([box["reached_mask"][0][1:], box["reached_mask"][1][1:]])
    rdiff = diff[rmask]

    l2 = float(np.sqrt(np.sum(diff ** 2)))
    linf = float(np.max(np.abs(diff), initial=0.0))
    rl2 = float(np.sqrt(np.sum(rdiff ** 2)))
    rlinf = float(np.max(np.abs(rdiff), initial=0.0))

    bd = box["box_diag"]
    bm = box["box_max"]
    bdr = box["box_diag_reached"]
    bmr = box["box_max_reached"]

    return {
        "l2": l2,
        "linf": linf,
        "d_box": l2 / bd if bd > 1e-12 else math.nan,
        "d_linf": linf / bm if bm > 1e-12 else math.nan,
        "d_box_reached": rl2 / bdr if bdr > 1e-12 else math.nan,
        "d_linf_reached": rlinf / bmr if bmr > 1e-12 else math.nan,
    }


def box_outside_dist(z: list[np.ndarray], box: dict) -> float:
    """L2 distance of joint plan z outside the exact [lo, hi] bounding box of E_0, divided by box_diag."""
    bd = box["box_diag"]
    if bd <= 1e-12:
        return math.nan
    zv = np.concatenate([z[0][1:], z[1][1:]])
    lo = np.concatenate([box["lo"][0][1:], box["lo"][1][1:]])
    hi = np.concatenate([box["hi"][0][1:], box["hi"][1][1:]])
    out = np.maximum(0.0, np.maximum(lo - zv, zv - hi))
    return float(np.sqrt(np.sum(out ** 2)) / bd)


# ----------------------------------------------------------------------------
# Game-trait diagnostics (strictly equilibrium/structure traits, no run outcomes)
# ----------------------------------------------------------------------------

def game_traits(game: G.Game, s: G.Solution) -> dict:
    """Compute exact game traits: rotations, free_path, free_all, active 2-stage same-path."""
    if s.free is None:
        raise ValueError(f"{game.name}: too large for exact traits")
    h = G.couplings(game, s.x)
    rot_count = int(len(h))
    here = [(s.x[p][side.parent] > 0) & (game.reach(p, s.x) > 0) for p, side in enumerate(game.side)]
    inside = [np.r_[False, np.repeat(hr, side.count)] for hr, side in zip(here, game.side)]
    on = [ins & u for ins, u in zip(inside, s.used)]
    free_path = [int(o.sum()) - int(hr.sum()) - rot_count for o, hr in zip(on, here)]

    # Depth = number of own decisions strictly before this info set
    max_depth = [len(side.levels) - 1 for side in game.side]
    active_2stage = [False, False]
    for p, side in enumerate(game.side):
        if len(side.levels) >= 2:
            # Slice for depth >= 1
            for ks, _ in side.levels[1:]:
                if bool(here[p][ks].any()):
                    active_2stage[p] = True
                    break

    return {
        "nodes": int(len(game.nodes)),
        "ends": int(len(game.end_value)),
        "sets0": int(game.side[0].m),
        "sets1": int(game.side[1].m),
        "seq0": int(game.side[0].n - 1),
        "seq1": int(game.side[1].n - 1),
        "range": float(game.range),
        "value": float(s.value),
        "nash_conv_lp": float(s.nash_conv),
        "rotations": rot_count,
        "trait": "norot" if rot_count == 0 else "rot",
        "free_all0": int(s.free[0]),
        "free_all1": int(s.free[1]),
        "free_path0": int(free_path[0]),
        "free_path1": int(free_path[1]),
        "free_path": int(free_path[0] + free_path[1]),
        "max_own_depth0": int(max_depth[0]),
        "max_own_depth1": int(max_depth[1]),
        "active_2stage0": bool(active_2stage[0]),
        "active_2stage1": bool(active_2stage[1]),
        "has_2stage_tree": bool(max(max_depth) >= 1),
        "has_active_2stage": bool(any(active_2stage)),
        "coupling_max": float(h[0]) if len(h) else 0.0,
        "coupling_min": float(h[-1]) if len(h) else 0.0,
    }


def solve_checked(game: G.Game) -> tuple[G.Solution | None, str]:
    """Solve game with inner=True and reject numerically ambiguous solutions."""
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            s = G.solve(game, inner=True)
    except Exception as exc:
        return None, f"solve_error:{exc}"
    if game.range <= 1e-12:
        return None, "zero_range"
    if s.nash_conv > 1e-11 * game.size:
        return None, f"high_nc:{s.nash_conv:.2e}"
    if s.free is None:
        return None, "too_large"
    if any("could not be told" in str(w.message) for w in ws):
        return None, "ambiguous_support"
    return s, "ok"


# ----------------------------------------------------------------------------
# Family 1: Fresh 2-stage same-path trees (`two_stage`)
# ----------------------------------------------------------------------------

def build_two_stage_tree(seed: int, mode: str = "auto") -> G.Game:
    """Build a fresh 2-stage same-path extensive-form game with discrete payoffs.

    Structure:
      - Chance deals private cards (c0, c1) in {0..C0-1} x {0..C1-1}.
      - Stage 1: Player 0 chooses a1 in {0..A1-1}; Player 1 observes a1 and
        chooses b1 in {0..B1-1}.
      - Terminal branches settle with discrete payoffs; continuing branches go
        to Stage 2 where Player 0 (seeing c0, a1, b1) chooses a2 in {0..A2-1}
        and Player 1 (seeing c1, a1, b1, a2) chooses b2 in {0..B2-1}, then end.

    Modes:
      - "discrete": general discrete integer payoffs in {-k..k} (mixes rot & norot).
      - "betting": 2-stage poker/betting skeleton with pot, fold, check, call, raise,
        and discrete tie-prone card strengths (produces natural multi-place polytopes).
    """
    rng = np.random.default_rng(seed)
    if mode == "auto":
        mode = "betting" if (seed % 2 == 0) else "discrete"

    if mode == "betting":
        n_c0 = int(rng.choice([2, 3]))
        n_c1 = int(rng.choice([2, 3]))
        # Card ranks with possible ties to create natural indifference / polytopes
        max_rank = int(rng.choice([1, 2]))  # small rank space -> frequent ties
        r0 = rng.integers(0, max_rank + 1, size=n_c0)
        r1 = rng.integers(0, max_rank + 1, size=n_c1)
        # Ensure at least slight asymmetry or non-trivial payoff spread
        p0 = rng.dirichlet(np.ones(n_c0) * 3.0) if rng.random() < 0.3 else np.full(n_c0, 1.0 / n_c0)
        p1 = rng.dirichlet(np.ones(n_c1) * 3.0) if rng.random() < 0.3 else np.full(n_c1, 1.0 / n_c1)
        p0 = np.round(p0, 3); p0 /= p0.sum()
        p1 = np.round(p1, 3); p1 /= p1.sum()

        pot = float(rng.choice([1.0, 2.0]))
        b1 = float(rng.choice([1.0, 2.0]))
        b2 = float(rng.choice([1.0, 2.0, 3.0]))
        a1_actions = ("c", "b") if rng.random() < 0.65 else ("c", "b", "r")
        a2_actions = ("c", "b") if rng.random() < 0.65 else ("c", "b", "r")
        bias = int(rng.choice([-1, 0, 0, 1]))
        tie_val = float(rng.choice([-1.0, 0.0, 0.0, 1.0]))

        def showdown(c0: int, c1: int, mult: float) -> float:
            if r0[c0] > r1[c1]:
                return mult
            if r0[c0] < r1[c1]:
                return -mult
            return tie_val if mult <= pot else 0.0

        def stage2(c0: int, c1: int, a1: str, b1_act: str, contrib0: float, contrib1: float) -> G.Decision:
            moves0 = {}
            for a2 in a2_actions:
                c0_new = contrib0 + (0.0 if a2 == "c" else b2 if a2 == "b" else 2 * b2)
                if a2 == "c":
                    b2_opts = ("k", "x")  # check / bet
                    moves1 = {}
                    for b2_act in b2_opts:
                        if b2_act == "k":
                            moves1["k"] = G.End(showdown(c0, c1, 0.5 * pot + contrib1))
                        else:
                            # Player 1 bets -> simple terminal showdown or scaled payoff
                            moves1["x"] = G.End(showdown(c0, c1, 0.5 * pot + contrib1 + b2) + 0.5 * bias)
                    moves0[a2] = G.Decision(1, ("s2", c1, a1, b1_act, a2), moves1)
                else:
                    moves1 = {
                        "f": G.End(0.5 * pot + contrib1),
                        "l": G.End(showdown(c0, c1, 0.5 * pot + c0_new)),
                    }
                    moves0[a2] = G.Decision(1, ("s2", c1, a1, b1_act, a2), moves1)
            return G.Decision(0, ("s2", c0, a1, b1_act), moves0)

        branches = []
        for c0 in range(n_c0):
            for c1 in range(n_c1):
                prob = float(p0[c0] * p1[c1])
                moves0 = {}
                for a1 in a1_actions:
                    if a1 == "c":
                        moves1 = {
                            "k": stage2(c0, c1, a1, "k", 0.0, 0.0),
                            "x": G.End(showdown(c0, c1, 0.5 * pot + b1)),
                        }
                        # Optionally let P1's bet also lead to stage 2
                        if rng.random() < 0.5:
                            moves1["x"] = stage2(c0, c1, a1, "x", b1, b1)
                    else:
                        add = b1 if a1 == "b" else 2 * b1
                        moves1 = {
                            "f": G.End(0.5 * pot),
                            "l": stage2(c0, c1, a1, "l", add, add),
                        }
                    moves0[a1] = G.Decision(1, ("s1", c1, a1), moves1)
                branches.append((prob, G.Decision(0, ("s1", c0), moves0)))
        return G.Game.from_tree(G.Chance(branches), name=f"ts_bet:{seed}")

    # mode == "discrete": general 2-stage sequential tree with integer payoffs
    n_c0 = int(rng.choice([2, 3]))
    n_c1 = int(rng.choice([2, 3]))
    a1_n = int(rng.choice([2, 3]))
    b1_n = 2
    a2_n = 2
    b2_n = 2
    pay_hi = int(rng.choice([1, 2]))  # {-1,0,1} or {-2..2}
    # Decide which (a1, b1) edges continue to stage 2 (at least 2)
    edges1 = [(i, j) for i in range(a1_n) for j in range(b1_n)]
    n_cont = int(rng.integers(2, len(edges1) + 1))
    cont_idx = set(rng.choice(len(edges1), size=n_cont, replace=False).tolist())
    cont = {edges1[k] for k in cont_idx}

    # Pre-draw payoff tables indexed by (c0, c1, ...)
    term1 = rng.integers(-pay_hi, pay_hi + 1, size=(n_c0, n_c1, a1_n, b1_n)).astype(float)
    term2 = rng.integers(-pay_hi, pay_hi + 1, size=(n_c0, n_c1, a1_n, b1_n, a2_n, b2_n)).astype(float)
    # Small chance of tying a row or column across cards for richer norot polytopes
    if rng.random() < 0.35:
        row_val = float(rng.integers(-pay_hi, pay_hi + 1))
        a_fix = int(rng.integers(0, a1_n))
        b_fix = int(rng.integers(0, b1_n))
        if (a_fix, b_fix) in cont:
            a2_fix = int(rng.integers(0, a2_n))
            term2[:, :, a_fix, b_fix, a2_fix, :] = row_val
        else:
            term1[:, :, a_fix, b_fix] = row_val

    prob_each = 1.0 / (n_c0 * n_c1)
    branches = []
    for c0 in range(n_c0):
        for c1 in range(n_c1):
            moves0 = {}
            for a1 in range(a1_n):
                moves1 = {}
                for b1 in range(b1_n):
                    if (a1, b1) in cont:
                        s2_0 = {}
                        for a2 in range(a2_n):
                            s2_1 = {
                                f"d{b2}": G.End(float(term2[c0, c1, a1, b1, a2, b2]))
                                for b2 in range(b2_n)
                            }
                            s2_0[f"c{a2}"] = G.Decision(1, ("s2", c1, a1, b1, a2), s2_1)
                        moves1[f"b{b1}"] = G.Decision(0, ("s2", c0, a1, b1), s2_0)
                    else:
                        moves1[f"b{b1}"] = G.End(float(term1[c0, c1, a1, b1]))
                moves0[f"a{a1}"] = G.Decision(1, ("s1", c1, a1), moves1)
            branches.append((prob_each, G.Decision(0, ("s1", c0), moves0)))
    return G.Game.from_tree(G.Chance(branches), name=f"ts_disc:{seed}")


# ----------------------------------------------------------------------------
# Family 2: Small natural multi-place polytopes from lab families
# ----------------------------------------------------------------------------

def natural_candidate_name(seed: int) -> str:
    """Map a seed deterministically to a fresh natural lab game name."""
    bucket = seed % 5
    if bucket in (0, 1, 2):
        # signal produces rich norot AND rot multi-place polytopes <= 600 nodes
        return f"signal:seed={seed}"
    elif bucket == 3:
        return f"signal:seed={seed}+drop:0.25:{seed + 10000}" if seed < 962_000 else f"signal:seed={seed}+skew:0.5:{seed - 1000}"
    else:
        return f"duel:seed={seed}"


def build_natural_game(seed: int, kind: str = "auto") -> G.Game:
    """Export and load a natural lab game for the given seed.

    Note: for modifier seeds (+drop / +skew), we keep modifier seed inside the
    SAME reserved block [961,000, 962,999] by deriving mod_seed strictly inside it.
    """
    if kind == "auto":
        r = seed % 10
        if r < 6:
            name = f"signal:seed={seed}"
        elif r < 8:
            mod_seed = seed  # stays strictly inside the reserved block!
            name = f"signal:seed={seed}+drop:0.25:{mod_seed}"
        elif r == 8:
            mod_seed = seed
            name = f"signal:seed={seed}+skew:0.5:{mod_seed}"
        else:
            name = f"duel:seed={seed}"
    elif kind == "signal":
        name = f"signal:seed={seed}"
    elif kind == "signal_drop":
        name = f"signal:seed={seed}+drop:0.25:{seed}"
    elif kind == "signal_skew":
        name = f"signal:seed={seed}+skew:0.5:{seed}"
    elif kind == "liars_dice_skew":
        name = f"liars-dice:3+skew:0.5:{seed}"
    elif kind == "goofspiel_drop":
        name = f"goofspiel:3+drop:0.25:{seed}"
    elif kind == "duel":
        name = f"duel:seed={seed}"
    else:
        raise ValueError(f"unknown natural kind: {kind}")

    HOME.mkdir(parents=True, exist_ok=True)
    tmp_tree = HOME / f"_nat_{os.getpid()}.tree"
    try:
        G.lab("export", name, tmp_tree)
        g = G.Game.load(tmp_tree, name)
    finally:
        if tmp_tree.exists():
            tmp_tree.unlink()
    return g


def draw_manifest(
    dedup: DedupIndex,
    seed_range: range,
    target_per_cell: dict[tuple[str, str], int],
    max_nodes_ts: int = 400,
    max_nodes_nat: int = 600,
    max_seq_per_side: int = 120,
    require_box_diag: float = 1e-4,
    require_box_diag_reached: float = 1e-4,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Deterministically draw unique, multi-place polytope games into balanced (family, trait) cells.

    Strictly uses only exact game traits (rotations == 0 vs > 0, free_path > 0,
    has_active_2stage, box_diag > threshold) — NO rule runs occur during drawing!
    Every candidate is checked by deterministic WL `colours` against the full
    dedup index (Batch 1 pool + th_pool.used + wiki/games/used-games.md + T10).
    """
    accepted: list[dict] = []
    counts: dict[tuple[str, str], int] = {k: 0 for k in target_per_cell}
    stats = {
        "tried": 0,
        "dup_skipped": 0,
        "too_large": 0,
        "unique_polytope_skipped": 0,
        "inactive_2stage_skipped": 0,
        "solve_fail": 0,
        "box_tiny_skipped": 0,
        "cell_full_skipped": 0,
        "accepted": 0,
    }

    # Partition seeds cleanly without overlap:
    # Even offset seeds -> two_stage; odd offset seeds -> natural (within seed_range)
    ts_seeds = [s for s in seed_range if (s - seed_range.start) % 2 == 0]
    nat_seeds = [s for s in seed_range if (s - seed_range.start) % 2 == 1]

    def need(fam: str, trait: str) -> bool:
        return counts.get((fam, trait), 0) < target_per_cell.get((fam, trait), 0)

    def need_any(fam: str) -> bool:
        return need(fam, "norot") or need(fam, "rot")

    # 1. Draw two_stage games
    for idx_i, seed in enumerate(ts_seeds):
        if not need_any("two_stage"):
            break
        stats["tried"] += 1
        # Mix discrete and betting skeletons deterministically
        mode = "discrete" if (idx_i % 2 == 0) else "betting"
        try:
            g = build_two_stage_tree(seed, mode=mode)
        except Exception:
            stats["solve_fail"] += 1
            continue
        if len(g.nodes) > max_nodes_ts or max(g.side[0].n, g.side[1].n) > max_seq_per_side:
            stats["too_large"] += 1
            continue
        is_dup, (num, col) = dedup.has_game(g)
        if is_dup:
            stats["dup_skipped"] += 1
            continue
        s, status = solve_checked(g)
        if s is None:
            stats["solve_fail"] += 1
            continue
        tr = game_traits(g, s)
        if not tr["has_active_2stage"]:
            stats["inactive_2stage_skipped"] += 1
            continue
        if tr["free_path"] <= 0:
            stats["unique_polytope_skipped"] += 1
            continue
        if not need("two_stage", tr["trait"]):
            stats["cell_full_skipped"] += 1
            continue
        box = exact_box_bounds(g, s)
        if box["box_diag"] < require_box_diag or box["box_diag_reached"] < require_box_diag_reached:
            stats["box_tiny_skipped"] += 1
            continue
        if not col:
            col = colours_det(g)
        dedup.add_game(g, num, col)
        counts[("two_stage", tr["trait"])] += 1
        stats["accepted"] += 1
        rec = {
            "id": f"ts-{seed}",
            "family": "two_stage",
            "mode": mode,
            "seed": seed,
            "name": g.name,
            "num_key": num,
            "col_sig": col,
            "box_diag": box["box_diag"],
            "box_max": box["box_max"],
            "box_diag_reached": box["box_diag_reached"],
            "box_max_reached": box["box_max_reached"],
            "n_free_coord": box["n_free_coord"],
            "n_free_coord_reached": box["n_free_coord_reached"],
            "lps_solved": box["lps_solved"],
            **tr,
        }
        accepted.append(rec)
        if verbose and stats["accepted"] % 10 == 0:
            print(f"[draw] accepted={stats['accepted']} counts={counts} tried={stats['tried']}", flush=True)

    # 2. Draw natural multi-place polytope games (signal family yields both norot & rot <= 600 nodes)
    nat_kinds = ["signal", "signal", "signal_drop", "signal_skew", "signal", "duel"]
    for idx_i, seed in enumerate(nat_seeds):
        if not need_any("natural"):
            break
        stats["tried"] += 1
        kind = nat_kinds[idx_i % len(nat_kinds)]
        try:
            g = build_natural_game(seed, kind=kind)
        except Exception:
            stats["solve_fail"] += 1
            continue
        if len(g.nodes) > max_nodes_nat or max(g.side[0].n, g.side[1].n) > max_seq_per_side:
            stats["too_large"] += 1
            continue
        is_dup, (num, col) = dedup.has_game(g)
        if is_dup:
            stats["dup_skipped"] += 1
            continue
        s, status = solve_checked(g)
        if s is None:
            stats["solve_fail"] += 1
            continue
        tr = game_traits(g, s)
        if tr["free_path"] <= 0:
            stats["unique_polytope_skipped"] += 1
            continue
        if not need("natural", tr["trait"]):
            stats["cell_full_skipped"] += 1
            continue
        box = exact_box_bounds(g, s)
        if box["box_diag"] < require_box_diag or box["box_diag_reached"] < require_box_diag_reached:
            stats["box_tiny_skipped"] += 1
            continue
        if not col:
            col = colours_det(g)
        dedup.add_game(g, num, col)
        counts[("natural", tr["trait"])] += 1
        stats["accepted"] += 1
        rec = {
            "id": f"nat-{seed}",
            "family": "natural",
            "mode": kind,
            "seed": seed,
            "name": g.name,
            "num_key": num,
            "col_sig": col,
            "box_diag": box["box_diag"],
            "box_max": box["box_max"],
            "box_diag_reached": box["box_diag_reached"],
            "box_max_reached": box["box_max_reached"],
            "n_free_coord": box["n_free_coord"],
            "n_free_coord_reached": box["n_free_coord_reached"],
            "lps_solved": box["lps_solved"],
            **tr,
        }
        accepted.append(rec)
        if verbose and stats["accepted"] % 10 == 0:
            print(f"[draw] accepted={stats['accepted']} counts={counts} tried={stats['tried']}", flush=True)

    stats["counts"] = {f"{k[0]}_{k[1]}": v for k, v in counts.items()}
    return accepted, stats


def rebuild_game_from_rec(rec: dict) -> G.Game:
    """Reconstruct exact Game object from a manifest record."""
    if rec["family"] == "two_stage":
        return build_two_stage_tree(int(rec["seed"]), mode=rec["mode"])
    elif rec["family"] == "natural":
        return build_natural_game(int(rec["seed"]), kind=rec["mode"])
    raise ValueError(f"unknown family: {rec['family']}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dedup", "trial-draw"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "dedup":
        idx = build_dedup_index(force=args.force)
        print("Dedup index built:", json.dumps(idx.meta, indent=2))
    elif args.cmd == "trial-draw":
        idx = build_dedup_index(force=False)
        targets = {
            ("two_stage", "norot"): 3,
            ("two_stage", "rot"): 3,
            ("natural", "norot"): 3,
            ("natural", "rot"): 3,
        }
        acc, st = draw_manifest(idx, range(TRIAL_START, TRIAL_END + 1), targets)
        print("Trial draw stats:", json.dumps(st, indent=2))
        for r in acc:
            print(
                f"  {r['id']:12s} {r['family']:9s} {r['mode']:15s} {r['trait']:5s} "
                f"nodes={r['nodes']:3d} free_p={r['free_path']:2d} box={r['box_diag']:.3f} "
                f"box_r={r['box_diag_reached']:.3f} rot={r['rotations']:2d} act2={r['has_active_2stage']}"
            )
