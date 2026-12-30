"""Topic T15: Game generation, lazy two-step card-rename dedup (including T10 + T12), and exact LP box bounds.

Inherits all T10 + RT10 + T12 methodology guarantees required by
topics/theory/batch-05/T15.md and review/pre-run-review.md:
  1. Lazy two-step WL `colours_det` dedup against ALL Batch 1 pool trees,
     th_pool.used() (topics 4, 17, 25, 34, 35), wiki/games/used-games.md,
     ALL T10 (961k–962k) games, ALL T12 (964k–965k) manifests (main + trial),
     and already-accepted T15 games.
  2. Exact LP box denominator (`box_diag`, `box_max`, plus reached-only
     sensitivity) computed from 2n exact LPs via th_games.extent() — NO MCMC.
  3. Pre-stratification strictly by exact game trait `norot` (rotations == 0)
     vs `rot` (rotations > 0) from `solve(game, inner=True)`.
  4. Active 2-stage same-path tree verification (`has_active_2stage`).

Seed blocks (reserved in topics/theory/used-games.md):
  - Trial / timing:  973,900–973,999
  - Fresh test runs: 973,000–973,899
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import th_games as G
import th10_games as T10G
import th12_games as T12G

# Re-export pure helpers so WL signatures, exact LP bounds, traits, and
# two-stage tree builder are bit-for-bit consistent across T10, T12 & T15.
colours_det = T10G.colours_det
numbers_key = T10G.numbers_key
game_signature = T10G.game_signature
DedupIndex = T10G.DedupIndex
exact_box_bounds = T10G.exact_box_bounds
plan_distances = T10G.plan_distances
box_outside_dist = T10G.box_outside_dist
game_traits = T10G.game_traits
solve_checked = T10G.solve_checked
build_two_stage_tree = T10G.build_two_stage_tree

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RESULTS = HERE.parent / "results"
HOME = Path("F:/claude-hdd-scratch/theory/T15")
T10_HOME = Path("F:/claude-hdd-scratch/theory/T10")
T12_HOME = Path("F:/claude-hdd-scratch/theory/T12")

TRIAL_START, TRIAL_END = 973_900, 973_999
TEST_START, TEST_END = 973_000, 973_899

DEDUP_CACHE = HOME / "dedup_index.json"


def build_dedup_index(
    cache_path: Path = DEDUP_CACHE,
    force: bool = False,
    max_nodes: int = 600,
) -> DedupIndex:
    """Build (or load cached) lazy two-step dedup index covering:
      - ALL Batch 1 pool trees (nodes <= max_nodes)
      - ALL th_pool.used() trees (topics 4, 17, 25, 34, 35, nodes <= max_nodes)
      - Concrete names from wiki/games/used-games.md (+ history)
      - ALL T10 games (main_manifest.json + trial_manifest.json, 961k–962k)
      - ALL T12 games (main_manifest.json + trial_manifest.json, 964k–965k)

    Reuses T12's read-only base dedup_index.json if present (never mutating T10/ or T12/),
    or rebuilds directly into T15 cache if absent.
    """
    if cache_path.exists() and not force:
        return DedupIndex.load(cache_path)

    t12_base = T12_HOME / "dedup_index.json"
    if t12_base.exists():
        idx = DedupIndex.load(t12_base)
        meta = dict(idx.meta)
        meta["base_source"] = str(t12_base)
    else:
        # Fallback: build base into T15 cache directly without touching T10/ or T12/
        idx = T12G.build_dedup_index(cache_path=cache_path, force=True, max_nodes=max_nodes)
        meta = dict(idx.meta)
        meta["base_source"] = "rebuilt_from_t12"

    # Ingest all T12 games (main + trial) so T15 never duplicates any T12 tree
    t12_main_added = 0
    t12_trial_added = 0
    for mname, key in (("main_manifest.json", "main"), ("trial_manifest.json", "trial")):
        mpath = T12_HOME / mname
        if not mpath.exists():
            continue
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        for rec in mdata.get("manifest", []):
            num = rec.get("num_key", "")
            col = rec.get("col_sig", "")
            if num and col:
                idx.by_num_cols[num].add(col)
                if key == "main":
                    t12_main_added += 1
                else:
                    t12_trial_added += 1

    meta["t12_main_added"] = t12_main_added
    meta["t12_trial_added"] = t12_trial_added
    meta["unique_numbers_total"] = len(set(idx.by_num_names.keys()) | set(idx.by_num_cols.keys()))
    idx.meta = meta
    idx.save(cache_path)
    return idx


def build_natural_game(seed: int, kind: str = "auto") -> G.Game:
    """Export and load a natural lab game for the given seed.

    Writes temporary tree file strictly inside T15 HOME (never touching T10/ or T12/).
    Modifier seeds (+drop / +skew) use the SAME seed to stay strictly inside
    the reserved T15 seed block [973,000, 973,999].
    """
    if kind == "auto":
        r = seed % 10
        if r < 6:
            name = f"signal:seed={seed}"
        elif r < 8:
            name = f"signal:seed={seed}+drop:0.25:{seed}"
        elif r == 8:
            name = f"signal:seed={seed}+skew:0.5:{seed}"
        else:
            name = f"duel:seed={seed}"
    elif kind == "signal":
        name = f"signal:seed={seed}"
    elif kind == "signal_drop":
        name = f"signal:seed={seed}+drop:0.25:{seed}"
    elif kind == "signal_skew":
        name = f"signal:seed={seed}+skew:0.5:{seed}"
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
            print(f"[T15 draw] accepted={stats['accepted']} counts={counts} tried={stats['tried']}", flush=True)

    # 2. Draw natural multi-place polytope games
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
            print(f"[T15 draw] accepted={stats['accepted']} counts={counts} tried={stats['tried']}", flush=True)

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
        print("T15 dedup index built:", json.dumps(idx.meta, indent=2))
    elif args.cmd == "trial-draw":
        idx = build_dedup_index(force=False)
        targets = {
            ("two_stage", "norot"): 2,
            ("two_stage", "rot"): 2,
            ("natural", "norot"): 2,
            ("natural", "rot"): 2,
        }
        acc, st = draw_manifest(idx, range(TRIAL_START, TRIAL_END + 1), targets)
        print("T15 trial draw stats:", json.dumps(st, indent=2))
        for r in acc:
            print(
                f"  {r['id']:12s} {r['family']:9s} {r['mode']:15s} {r['trait']:5s} "
                f"nodes={r['nodes']:3d} free_p={r['free_path']:2d} box={r['box_diag']:.3f} "
                f"box_r={r['box_diag_reached']:.3f} rot={r['rotations']:2d} act2={r['has_active_2stage']}"
            )
