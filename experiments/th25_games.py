"""Topic T25: Deep & ultra-wide external vs outcome sampling — game generation,
.tree caching, fast cfr+ unsettled screening, and exact tree-hash deduplication.

Game grid (4 cells, pinned types=2 throughout; all <= 2.36M terminals under duel.rs's 5e6 cap):
  s2_a16: S=2, A=16, types=2 -> 2,359,296 max terminals (256 leaves/trav for es)
  s3_a5:  S=3, A=5,  types=2 -> 1,687,500 max terminals (125 leaves/trav for es)
  s4_a3:  S=4, A=3,  types=2 -> 2,125,764 max terminals ( 81 leaves/trav for es)
  s5_a2:  S=5, A=2,  types=2 ->   995,328 max terminals ( 32 leaves/trav for es)

Seed partitions (pre-registered in topics/theory/used-games.md):
  - Main test trees (n = 6 unsettled per cell, 24 total): disjoint sub-ranges in 998,000-998,799
  - Sampling & timing seeds: 998,800-998,899
  - Trial gate trees (1 unsettled per cell, 4 total): disjoint sub-ranges in 998,900-998,999

Pre-run critic runtime/RAM optimizations:
  - Export each candidate GameTree ONCE (`lab export`) and reuse the cached `.tree` file
    via `file:<path>` (`GameTree::load`) across `info`, screening, timing, and main eval.
  - Screen candidates with `SCREEN_STEPS = 25` full passes of `cfr+` (`--algos cfr+ --nc plain`,
    keeping trees with `nash_conv_last / range > 1e-5` and `nash_conv / range > 1e-5`).
  - On `trial` mode, also run `100`-step `cfr+` on every screened candidate to verify
    `25`- vs `100`-step screen parity.
  - Dedup discipline: `main` loads BOTH `trial_manifest.json` AND `results/th23-games.csv`
    into its dedup filter before scanning `998,000-998,799`.

CLI (run under th_slot.py --who T25 --gb 4 with C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th25_games.py trial [--out F:/claude-hdd-scratch/theory/T25/trial]
    python experiments/th25_games.py build [--out F:/claude-hdd-scratch/theory/T25/main]
                                           [--trial-manifest F:/claude-hdd-scratch/theory/T25/trial_manifest.json]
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
HOME = Path("F:/claude-hdd-scratch/theory/T25")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"
T23_GAMES_CSV = Path(__file__).resolve().parent.parent / "results" / "th23-games.csv"

TYPES = 2
N_TRIAL_PER_CELL = 1
N_MAIN_PER_CELL = 6

# Fast unsettled screen: 25 full passes of cfr+ (--nc plain); must leave both
# nash_conv_last / payoff_range and nash_conv / payoff_range > 1e-5.
SCREEN_ALGO = "cfr+"
SCREEN_STEPS = 25
SCREEN_VERIFY_STEPS = 100
UNSETTLED_MIN_NC_NORM = 1e-5

# 4-cell grid with disjoint seed sub-ranges in 998,000-998,799 (main) and 998,900-998,999 (trial)
CELLS = [
    dict(
        cell="s2_a16",
        stages=2,
        actions=16,
        types=TYPES,
        es_leaves=16**2,
        max_terminals=4 * (3 * 16 * 16) ** 2,
        trial_seeds=(998900, 998924),
        main_seeds=(998000, 998199),
    ),
    dict(
        cell="s3_a5",
        stages=3,
        actions=5,
        types=TYPES,
        es_leaves=5**3,
        max_terminals=4 * (3 * 5 * 5) ** 3,
        trial_seeds=(998925, 998949),
        main_seeds=(998200, 998399),
    ),
    dict(
        cell="s4_a3",
        stages=4,
        actions=3,
        types=TYPES,
        es_leaves=3**4,
        max_terminals=4 * (3 * 3 * 3) ** 4,
        trial_seeds=(998950, 998974),
        main_seeds=(998400, 998599),
    ),
    dict(
        cell="s5_a2",
        stages=5,
        actions=2,
        types=TYPES,
        es_leaves=2**5,
        max_terminals=4 * (3 * 2 * 2) ** 5,
        trial_seeds=(998975, 998999),
        main_seeds=(998600, 998799),
    ),
]
CELL_BY_NAME = {c["cell"]: c for c in CELLS}


def binary_sha256(path: Path = LAB_BIN) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256_prefix(path: Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def game_name(seed: int, stages: int, actions: int, types: int = TYPES) -> str:
    return f"duel:seed={int(seed)}:types={int(types)}:stages={int(stages)}:actions={int(actions)}"


def tree_file_spec(tree_path: Path) -> str:
    return "file:" + tree_path.as_posix()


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


def lab_export(game: str, out_path: Path, binary: Path = LAB_BIN) -> str:
    """Export GameTree binary to out_path and return 16-hex SHA-256 hash."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lab_cmd("export", game, out_path.as_posix(), binary=binary)
    return file_sha256_prefix(out_path, 16)


def lab_info(game_or_spec: str, binary: Path = LAB_BIN) -> dict:
    out = lab_cmd("info", game_or_spec, binary=binary)
    rows = parse_csv_rows(out)
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 info row for {game_or_spec}, got {len(rows)}: {out}")
    r = rows[0]
    pmin = float(r["payoff_min"])
    pmax = float(r["payoff_max"])
    return dict(
        info_game=r["game"],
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


def screen_unsettled(
    game_or_spec: str,
    payoff_range: float,
    steps: int = SCREEN_STEPS,
    algo: str = SCREEN_ALGO,
    binary: Path = LAB_BIN,
) -> dict:
    """Run short full-pass cfr+ (--nc plain) to screen out settled pure-NE draws."""
    out = lab_cmd(
        "run",
        "--games",
        game_or_spec,
        "--algos",
        algo,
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
        raise RuntimeError(f"Expected 1 screen row for {game_or_spec}, got {len(rows)}")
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
        screen_algo=algo,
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
        self.sources: list[dict] = []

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
        self.sources.append(dict(path=str(path), count=added))
        return added

    def load_csv(self, path: Path) -> int:
        if not path.exists():
            raise FileNotFoundError(f"Dedup CSV not found: {path}")
        added = 0
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("seed"):
                    self.seeds.add(int(row["seed"]))
                if row.get("game"):
                    self.games.add(str(row["game"]))
                if row.get("tree_hash"):
                    self.tree_hashes.add(str(row["tree_hash"]))
                added += 1
        self.loaded_count += added
        self.sources.append(dict(path=str(path), count=added))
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
    t23_games_csv: Path | None = None,
    n_per_cell: int | None = None,
    verify_screen_100: bool = False,
    binary: Path = LAB_BIN,
) -> dict:
    assert mode in ("trial", "main"), mode
    target_n = int(n_per_cell) if n_per_cell is not None else (N_TRIAL_PER_CELL if mode == "trial" else N_MAIN_PER_CELL)
    dedup = DedupFilter()
    if trial_manifest is not None:
        dedup.load_manifest(trial_manifest)
    if t23_games_csv is not None:
        dedup.load_csv(t23_games_csv)

    t0 = time.time()
    accepted: list[dict] = []
    skipped_settled: list[dict] = []
    screen_parity_checks: list[dict] = []
    dup_skipped = 0
    tried_total = 0
    trees_dir = out_dir / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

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

            tree_path = trees_dir / f"{cell}_{seed}.tree"
            tree_spec = tree_file_spec(tree_path)

            # Export ONCE and reuse cached .tree via GameTree::load for info, screening, timing, eval.
            if tree_path.exists():
                thash = file_sha256_prefix(tree_path, 16)
            else:
                thash = lab_export(gname, tree_path, binary=binary)

            if dedup.is_dup_hash(thash):
                dup_skipped += 1
                if tree_path.exists():
                    tree_path.unlink()
                continue

            info = lab_info(tree_spec, binary=binary)
            if info["payoff_range"] <= 0.0 or info["uniform_nash_conv"] <= 1e-9:
                skipped_settled.append(dict(cell=cell, seed=seed, game=gname, reason="degenerate_payoff_or_uniform"))
                if tree_path.exists():
                    tree_path.unlink()
                continue

            scr = screen_unsettled(tree_spec, info["payoff_range"], steps=SCREEN_STEPS, algo=SCREEN_ALGO, binary=binary)

            extra_parity: dict = {}
            if verify_screen_100:
                scr100 = screen_unsettled(
                    tree_spec, info["payoff_range"], steps=SCREEN_VERIFY_STEPS, algo=SCREEN_ALGO, binary=binary
                )
                agree = bool(scr["unsettled"]) == bool(scr100["unsettled"])
                parity_rec = dict(
                    cell=cell,
                    seed=seed,
                    game=gname,
                    unsettled_25=scr["unsettled"],
                    unsettled_100=scr100["unsettled"],
                    agree=agree,
                    nc_norm_25=scr["screen_nc_norm"],
                    nc_last_norm_25=scr["screen_nc_last_norm"],
                    nc_norm_100=scr100["screen_nc_norm"],
                    nc_last_norm_100=scr100["screen_nc_last_norm"],
                    sec_25=scr["screen_seconds"],
                    sec_100=scr100["screen_seconds"],
                )
                screen_parity_checks.append(parity_rec)
                extra_parity = dict(
                    screen100_nc_norm=scr100["screen_nc_norm"],
                    screen100_nc_last_norm=scr100["screen_nc_last_norm"],
                    screen100_unsettled=scr100["unsettled"],
                    screen100_seconds=scr100["screen_seconds"],
                    screen25_100_agree=agree,
                )

            if not scr["unsettled"]:
                skipped_settled.append(
                    dict(
                        cell=cell,
                        seed=seed,
                        game=gname,
                        reason="settled_pure_ne",
                        screen_nc_norm=scr["screen_nc_norm"],
                        screen_nc_last_norm=scr["screen_nc_last_norm"],
                        **extra_parity,
                    )
                )
                if tree_path.exists():
                    tree_path.unlink()
                continue

            rec = dict(
                cell=cell,
                stages=stages,
                actions=actions,
                types=TYPES,
                es_leaves=cell_cfg["es_leaves"],
                seed=seed,
                game=gname,
                tree_file=tree_path.as_posix(),
                tree_spec=tree_spec,
                tree_bytes=tree_path.stat().st_size,
                tree_hash=thash,
                **{k: v for k, v in info.items() if k != "info_game"},
                **scr,
                **extra_parity,
            )
            dedup.add(seed, gname, thash)
            kept_cell.append(rec)
            accepted.append(rec)
            p100_str = ""
            if verify_screen_100:
                p100_str = f" cfr+100_last={extra_parity['screen100_nc_last_norm']:.3e}(agree={extra_parity['screen25_100_agree']})"
            print(
                f"  [{mode}] {cell:6s} ({len(kept_cell)}/{target_n}) seed={seed} "
                f"nodes={info['nodes']:7d} terms={info['terminals']:7d} info={info['infosets']:5d} "
                f"cfr+25_last={scr['screen_nc_last_norm']:.3e}{p100_str} "
                f"tree={rec['tree_bytes']/1e6:.1f}MB hash={thash}",
                flush=True,
            )

        if len(kept_cell) < target_n:
            raise RuntimeError(f"Cell {cell} only found {len(kept_cell)}/{target_n} unsettled trees in {lo}..{hi}")

    elapsed = time.time() - t0
    manifest = dict(
        topic="T25",
        mode=mode,
        binary=str(binary),
        binary_commit=LAB_COMMIT,
        binary_sha256=binary_sha256(binary),
        screen_algo=SCREEN_ALGO,
        screen_steps=SCREEN_STEPS,
        unsettled_min_nc_norm=UNSETTLED_MIN_NC_NORM,
        dedup_loaded=dedup.loaded_count,
        dedup_sources=dedup.sources,
        dup_skipped=dup_skipped,
        tried_total=tried_total,
        settled_skipped_count=len(skipped_settled),
        settled_skipped=skipped_settled,
        screen_parity_checks=screen_parity_checks,
        elapsed_s=round(elapsed, 3),
        n_per_cell=target_n,
        n_total=len(accepted),
        cells=[c["cell"] for c in CELLS],
        games=accepted,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(manifest_json, json.dumps(manifest, indent=2) + "\n")

    csv_cols = [
        "cell", "stages", "actions", "types", "es_leaves", "seed", "game", "tree_hash", "tree_bytes",
        "nodes", "terminals", "chance_nodes", "infosets_p1", "infosets_p2", "infosets",
        "actions_total", "max_actions", "depth", "payoff_min", "payoff_max", "payoff_range",
        "uniform_nash_conv", "screen_algo", "screen_steps", "screen_nc_norm", "screen_nc_last_norm", "screen_seconds",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=csv_cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(accepted)
    atomic_write_text(out_dir / "manifest.csv", buf.getvalue())

    print(
        f"[{mode}] built {len(accepted)} unsettled cached .tree files ({target_n}/cell) in {elapsed:.1f}s "
        f"(tried={tried_total}, settled_skipped={len(skipped_settled)}, "
        f"dedup_loaded={dedup.loaded_count}, dup_skipped={dup_skipped})",
        flush=True,
    )
    if verify_screen_100 and screen_parity_checks:
        n_ok = sum(1 for c in screen_parity_checks if c["agree"])
        print(
            f"[{mode}] screen parity (cfr+ 25 vs 100 steps): {n_ok}/{len(screen_parity_checks)} agree",
            flush=True,
        )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="T25 unsettled duel .tree generator & dedup manifest builder")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("trial", help="Build 4-tree (1/cell) trial manifest on 998,900-998,999 with 25 vs 100 parity")
    pt.add_argument("--out", type=Path, default=HOME / "trial")
    pt.add_argument("--manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)
    pt.add_argument("--t23-csv", type=Path, default=T23_GAMES_CSV)

    pb = sub.add_parser("build", help="Build 24-tree (6/cell) main manifest on 998,000-998,799 with trial+T23 dedup")
    pb.add_argument("--out", type=Path, default=HOME / "main")
    pb.add_argument("--manifest", type=Path, default=DEFAULT_MAIN_MANIFEST)
    pb.add_argument("--trial-manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)
    pb.add_argument("--t23-csv", type=Path, default=T23_GAMES_CSV)

    args = p.parse_args()
    if args.cmd == "trial":
        build_manifest(
            "trial",
            args.out,
            args.manifest,
            trial_manifest=None,
            t23_games_csv=args.t23_csv,
            verify_screen_100=True,
        )
    elif args.cmd == "build":
        build_manifest(
            "main",
            args.out,
            args.manifest,
            trial_manifest=args.trial_manifest,
            t23_games_csv=args.t23_csv,
            verify_screen_100=False,
        )


if __name__ == "__main__":
    main()
