"""Topic T23: High-branching external vs outcome sampling — game generation,
unsettled screening, and exact tree-hash deduplication.

Game grid (6 cells, pinned types=2 throughout; all <= 442K terminals under duel.rs's 5e6 cap):
  S = 2: A in {3, 6, 10}  ->  2,916 / 46,656 / 360,000 max terminals (9 / 36 / 100 leaves/trav for es)
  S = 3: A in {2, 3, 4}   ->  6,912 / 78,732 / 442,368 max terminals (8 / 27 / 64 leaves/trav for es)

Seed partitions (pre-registered in topics/theory/used-games.md):
  - Main test trees (n = 6 unsettled per cell, 36 total): disjoint sub-ranges in 995,000-995,799
  - Sampling & timing seeds: 995,800-995,899
  - Trial gate trees (1 unsettled per cell, 6 total): disjoint sub-ranges in 995,900-995,999

Dedup discipline (TB8 lesson):
  - Trial build writes F:/claude-hdd-scratch/theory/T23/trial_manifest.json with exact SHA-256
    tree hashes (exported binary .tree bytes) and seed/name sets.
  - Main build loads trial_manifest.json into its dedup filter before scanning 995,000-995,799,
    guaranteeing zero overlap or identical trees across trial and main or across cells.

CLI (run under th_slot.py with C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th23_games.py trial [--out F:/claude-hdd-scratch/theory/T23/trial]
    python experiments/th23_games.py build [--out F:/claude-hdd-scratch/theory/T23/main]
                                           [--trial-manifest F:/claude-hdd-scratch/theory/T23/trial_manifest.json]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

LAB_BIN = Path("F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe")
LAB_COMMIT = "cb01a5a283dea13658df4f974b4cf1c76e96d7a3"
HOME = Path("F:/claude-hdd-scratch/theory/T23")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"

TYPES = 2
N_TRIAL_PER_CELL = 1
N_MAIN_PER_CELL = 6

# Unsettled screening: plain full-pass CFR for SCREEN_STEPS iterations must leave
# both nash_conv_last / payoff_range and nash_conv / payoff_range > UNSETTLED_MIN_NC_NORM.
SCREEN_STEPS = 200
UNSETTLED_MIN_NC_NORM = 1e-6

# 6-cell grid with disjoint seed sub-ranges so every cell is strictly independent
# (required for S3 two-sample Welch t-CI comparing A=10 vs A=3 at S=2).
CELLS = [
    dict(
        cell="s2_a3",
        stages=2,
        actions=3,
        types=TYPES,
        es_leaves=3**2,
        max_terminals=4 * (3 * 3 * 3) ** 2,
        trial_seeds=(995900, 995915),
        main_seeds=(995000, 995129),
    ),
    dict(
        cell="s2_a6",
        stages=2,
        actions=6,
        types=TYPES,
        es_leaves=6**2,
        max_terminals=4 * (3 * 6 * 6) ** 2,
        trial_seeds=(995916, 995931),
        main_seeds=(995130, 995259),
    ),
    dict(
        cell="s2_a10",
        stages=2,
        actions=10,
        types=TYPES,
        es_leaves=10**2,
        max_terminals=4 * (3 * 10 * 10) ** 2,
        trial_seeds=(995932, 995947),
        main_seeds=(995260, 995389),
    ),
    dict(
        cell="s3_a2",
        stages=3,
        actions=2,
        types=TYPES,
        es_leaves=2**3,
        max_terminals=4 * (3 * 2 * 2) ** 3,
        trial_seeds=(995948, 995963),
        main_seeds=(995390, 995519),
    ),
    dict(
        cell="s3_a3",
        stages=3,
        actions=3,
        types=TYPES,
        es_leaves=3**3,
        max_terminals=4 * (3 * 3 * 3) ** 3,
        trial_seeds=(995964, 995979),
        main_seeds=(995520, 995649),
    ),
    dict(
        cell="s3_a4",
        stages=3,
        actions=4,
        types=TYPES,
        es_leaves=4**3,
        max_terminals=4 * (3 * 4 * 4) ** 3,
        trial_seeds=(995980, 995999),
        main_seeds=(995650, 995799),
    ),
]
CELL_BY_NAME = {c["cell"]: c for c in CELLS}


def binary_sha256(path: Path = LAB_BIN) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def game_name(seed: int, stages: int, actions: int, types: int = TYPES) -> str:
    return f"duel:seed={int(seed)}:types={int(types)}:stages={int(stages)}:actions={int(actions)}"


def lab_cmd(*args: str, binary: Path = LAB_BIN) -> str:
    if not binary.exists():
        raise FileNotFoundError(f"Pinned lab binary missing: {binary}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    proc = subprocess.run(
        [str(binary), *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"lab {' '.join(map(str, args))} failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}")
    return proc.stdout


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    out = []
    for row in reader:
        out.append({k.strip(): v.strip() for k, v in row.items() if k is not None})
    return out


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def lab_info(game: str, binary: Path = LAB_BIN) -> dict:
    out = lab_cmd("info", game, binary=binary)
    rows = parse_csv_rows(out)
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 info row for {game}, got {len(rows)}: {out}")
    r = rows[0]
    pmin = float(r["payoff_min"])
    pmax = float(r["payoff_max"])
    return dict(
        game=r["game"],
        nodes=int(r["nodes"]),
        terminals=int(r["terminals"]),
        chance_nodes=int(r["chance_nodes"]),
        infosets_p1=int(r["infosets_p1"]),
        infosets_p2=int(r["infosets_p2"]),
        infosets=int(r["infosets_p1"]) + int(r["infosets_p2"]),
        actions_total=int(r["actions"]),
        max_actions=int(r["max_actions"]),
        depth=int(r["depth"]),
        payoff_min=pmin,
        payoff_max=pmax,
        payoff_range=pmax - pmin,
        uniform_nash_conv=float(r["uniform_nash_conv"]),
    )


def export_tree_hash(game: str, tmp_dir: Path, binary: Path = LAB_BIN) -> str:
    """Export the exact GameTree bytes via `lab export` and hash with SHA-256 (first 16 hex)."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"hash_{os.getpid()}.tree"
    try:
        lab_cmd("export", game, str(tmp_file), binary=binary)
        h = hashlib.sha256()
        with open(tmp_file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    finally:
        if tmp_file.exists():
            tmp_file.unlink()


def screen_unsettled(game: str, payoff_range: float, steps: int = SCREEN_STEPS, binary: Path = LAB_BIN) -> dict:
    """Run short full-pass plain CFR to screen out settled pure-NE draws (nash_conv_last == 0)."""
    out = lab_cmd(
        "run",
        "--games",
        game,
        "--algos",
        "cfr",
        "--est",
        "full",
        "--steps",
        str(steps),
        "--first",
        str(steps),
        "--points",
        "1",
        "--jobs",
        "1",
        "--nc",
        "plain",
        binary=binary,
    )
    rows = parse_csv_rows(out)
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 screen row for {game}, got {len(rows)}")
    r = rows[0]
    nc = float(r["nash_conv"])
    nc_last = float(r["nash_conv_last"])
    sec = float(r["seconds"])
    nc_norm = nc / payoff_range if payoff_range > 0.0 else 0.0
    nc_last_norm = nc_last / payoff_range if payoff_range > 0.0 else 0.0
    unsettled = (
        payoff_range > 0.0
        and nc > 0.0
        and nc_last > 0.0
        and nc_norm > UNSETTLED_MIN_NC_NORM
        and nc_last_norm > UNSETTLED_MIN_NC_NORM
    )
    return dict(
        screen_steps=int(steps),
        screen_nash_conv=nc,
        screen_nash_conv_last=nc_last,
        screen_nc_norm=nc_norm,
        screen_nc_last_norm=nc_last_norm,
        screen_seconds=sec,
        unsettled=bool(unsettled),
    )


class DedupFilter:
    """Exact seed, game-name, and binary tree-hash deduplication filter."""

    def __init__(self) -> None:
        self.seeds: set[int] = set()
        self.games: set[str] = set()
        self.tree_hashes: set[str] = set()
        self.loaded_count: int = 0

    def load_manifest(self, path: Path) -> int:
        if not path.exists():
            raise FileNotFoundError(f"Dedup manifest not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        added = 0
        for rec in data.get("games", []):
            self.seeds.add(int(rec["seed"]))
            self.games.add(str(rec["game"]))
            if rec.get("tree_hash"):
                self.tree_hashes.add(str(rec["tree_hash"]))
            added += 1
        self.loaded_count += added
        return added

    def is_dup_pre(self, seed: int, game: str) -> bool:
        return int(seed) in self.seeds or str(game) in self.games

    def is_dup_hash(self, tree_hash: str) -> bool:
        return str(tree_hash) in self.tree_hashes

    def add(self, seed: int, game: str, tree_hash: str) -> None:
        self.seeds.add(int(seed))
        self.games.add(str(game))
        self.tree_hashes.add(str(tree_hash))


def build_manifest(
    mode: str,
    out_dir: Path,
    manifest_json: Path,
    trial_manifest: Path | None = None,
    n_per_cell: int | None = None,
    binary: Path = LAB_BIN,
) -> dict:
    assert mode in ("trial", "main"), mode
    target_n = int(n_per_cell) if n_per_cell is not None else (N_TRIAL_PER_CELL if mode == "trial" else N_MAIN_PER_CELL)
    dedup = DedupFilter()
    if trial_manifest is not None:
        dedup.load_manifest(trial_manifest)

    t0 = time.time()
    accepted: list[dict] = []
    skipped_settled: list[dict] = []
    dup_skipped = 0
    tried_total = 0
    tmp_dir = out_dir / "_tmp_export"

    for cell_cfg in CELLS:
        cell = cell_cfg["cell"]
        stages = cell_cfg["stages"]
        actions = cell_cfg["actions"]
        lo, hi = cell_cfg["trial_seeds" if mode == "trial" else "main_seeds"]
        kept_cell: list[dict] = []

        for seed in range(lo, hi + 1):
            if len(kept_cell) >= target_n:
                break
            gname = game_name(seed, stages, actions, TYPES)
            tried_total += 1
            if dedup.is_dup_pre(seed, gname):
                dup_skipped += 1
                continue

            info = lab_info(gname, binary=binary)
            if info["payoff_range"] <= 0.0 or info["uniform_nash_conv"] <= 1e-9:
                skipped_settled.append(dict(cell=cell, seed=seed, game=gname, reason="degenerate_payoff_or_uniform"))
                continue

            thash = export_tree_hash(gname, tmp_dir, binary=binary)
            if dedup.is_dup_hash(thash):
                dup_skipped += 1
                continue

            scr = screen_unsettled(gname, info["payoff_range"], steps=SCREEN_STEPS, binary=binary)
            if not scr["unsettled"]:
                skipped_settled.append(
                    dict(
                        cell=cell,
                        seed=seed,
                        game=gname,
                        reason="settled_pure_ne",
                        screen_nc_last_norm=scr["screen_nc_last_norm"],
                    )
                )
                continue

            rec = dict(
                cell=cell,
                stages=stages,
                actions=actions,
                types=TYPES,
                es_leaves=cell_cfg["es_leaves"],
                seed=seed,
                tree_hash=thash,
                **info,
                **scr,
            )
            dedup.add(seed, gname, thash)
            kept_cell.append(rec)
            accepted.append(rec)
            print(
                f"  [{mode}] {cell:6s} ({len(kept_cell)}/{target_n}) seed={seed} "
                f"nodes={info['nodes']:7d} terms={info['terminals']:7d} info={info['infosets']:5d} "
                f"cfr200_last={scr['screen_nc_last_norm']:.3e} hash={thash}",
                flush=True,
            )

        if len(kept_cell) < target_n:
            raise RuntimeError(f"Cell {cell} only found {len(kept_cell)}/{target_n} unsettled trees in {lo}..{hi}")

    if tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    elapsed = time.time() - t0
    manifest = dict(
        topic="T23",
        mode=mode,
        binary=str(binary),
        binary_commit=LAB_COMMIT,
        binary_sha256=binary_sha256(binary),
        screen_steps=SCREEN_STEPS,
        unsettled_min_nc_norm=UNSETTLED_MIN_NC_NORM,
        dedup_loaded=dedup.loaded_count,
        dup_skipped=dup_skipped,
        tried_total=tried_total,
        settled_skipped_count=len(skipped_settled),
        settled_skipped=skipped_settled,
        elapsed_s=round(elapsed, 3),
        n_per_cell=target_n,
        n_total=len(accepted),
        cells=[c["cell"] for c in CELLS],
        games=accepted,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(manifest_json, json.dumps(manifest, indent=2) + "\n")

    csv_cols = [
        "cell", "stages", "actions", "types", "es_leaves", "seed", "game", "tree_hash",
        "nodes", "terminals", "chance_nodes", "infosets_p1", "infosets_p2", "infosets",
        "actions_total", "max_actions", "depth", "payoff_min", "payoff_max", "payoff_range",
        "uniform_nash_conv", "screen_steps", "screen_nc_norm", "screen_nc_last_norm", "screen_seconds",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=csv_cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(accepted)
    atomic_write_text(out_dir / "manifest.csv", buf.getvalue())

    print(
        f"[{mode}] built {len(accepted)} unsettled trees ({target_n}/cell) in {elapsed:.1f}s "
        f"(tried={tried_total}, settled_skipped={len(skipped_settled)}, "
        f"dedup_loaded={dedup.loaded_count}, dup_skipped={dup_skipped})",
        flush=True,
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="T23 unsettled duel tree generator & dedup manifest builder")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("trial", help="Build 6-tree (1/cell) trial manifest on 995,900-995,999")
    pt.add_argument("--out", type=Path, default=HOME / "trial")
    pt.add_argument("--manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)

    pb = sub.add_parser("build", help="Build 36-tree (6/cell) main manifest on 995,000-995,799 with trial dedup")
    pb.add_argument("--out", type=Path, default=HOME / "main")
    pb.add_argument("--manifest", type=Path, default=DEFAULT_MAIN_MANIFEST)
    pb.add_argument("--trial-manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)

    args = p.parse_args()
    if args.cmd == "trial":
        build_manifest("trial", args.out, args.manifest, trial_manifest=None)
    elif args.cmd == "build":
        build_manifest("main", args.out, args.manifest, trial_manifest=args.trial_manifest)


if __name__ == "__main__":
    main()
