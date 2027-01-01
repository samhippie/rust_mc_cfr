"""Topic T34: Skewed rare-type stages=8 bounded-branching private-type stopping/escalation ladders
with dedicated WL (num_key, col_sig) + seed deduplication against T18, T20, T31, T32-B, T33, and T34 trial.

Wraps th18_games.py's exact generator, LP screener, NashConv mappers, per-type cond_expl(t),
and dropped_1e3/dropped_1e2 evaluators with ZERO edits to any existing files:
  - P_TYPE = (0.55, 0.25, 0.14, 0.06), K = 4 private types, stages = 8
  - nodes = 785, NI = 64, L = 400, range == 2.0
  - deterministic LP screen: rot >= 1, free = (0, 0), reach_last >= 0.10

Dedicated dedup wrapper:
  - Loads [results/th18-games.csv, results/th20-games.csv, results/th31-games.csv,
    results/th32-b-games.csv, results/th33-games.csv] (40 prior signatures in trial mode;
    unconditionally raises FileNotFoundError if any file is missing!).
  - Rebuilds exact WL (num_key, col_sig) signatures via th10_games.game_signature(
    build_th_game(STAGES, seed, p_type=P_TYPE)).
  - In main/build mode, adds trial_manifest.json for 41 prior signatures (also raising
    FileNotFoundError if missing).
  - Writes trial_manifest.json / main_manifest.json alongside manifest.csv under
    F:/claude-hdd-scratch/theory/t34/{trial,main}/.

Pre-registered T34 seed block (reserved in topics/theory/used-games.md):
  - trial/timing: 1,212,900-1,212,999 (count = 1)
  - fresh main:   1,212,000-1,212,799 (count = 8)
  - train seeds:  1,212,801-1,212,802 (2 seeds per arm)

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th34_games.py trial [--out F:/claude-hdd-scratch/theory/t34/trial/games]
    python th34_games.py main  [--out F:/claude-hdd-scratch/theory/t34/main/games]
                               [--trial-manifest F:/claude-hdd-scratch/theory/t34/trial/trial_manifest.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th18_games as G18  # noqa: E402

# Re-export exact T18 game-family constants & evaluators
STAGES = G18.STAGES
K_TYPES = G18.K_TYPES
N_TEST_GAMES = G18.N_TEST_GAMES
P_TYPE = G18.P_TYPE

EXPECTED_NODES = G18.EXPECTED_NODES
EXPECTED_NI = G18.EXPECTED_NI
EXPECTED_L = G18.EXPECTED_L

# Pre-registered T34 seed blocks (reserved in topics/theory/used-games.md)
TEST_SEED_START = 1212000
TEST_SEED_MAX = 1212799
TRIAL_SEED_START = 1212900
TRIAL_SEED_MAX = 1212999
TRAIN_SEEDS = (1212801, 1212802)
MAX_TRIED = 800

HOME = Path("F:/claude-hdd-scratch/theory/t34")
RESULTS_DIR = SCRIPT_DIR.parent / "results"
DEFAULT_TRIAL_DIR = HOME / "trial" / "games"
DEFAULT_MAIN_DIR = HOME / "main" / "games"
DEFAULT_TRIAL_MANIFEST = HOME / "trial" / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main" / "main_manifest.json"

DEFAULT_PRIOR_CSVS = (
    RESULTS_DIR / "th18-games.csv",
    RESULTS_DIR / "th20-games.csv",
    RESULTS_DIR / "th31-games.csv",
    RESULTS_DIR / "th32-b-games.csv",
    RESULTS_DIR / "th33-games.csv",
)

validate_p_type = G18.validate_p_type
build_t29_dict = G18.build_t29_dict
build_th_game = G18.build_th_game
map_th_sigma_to_t29 = G18.map_th_sigma_to_t29
map_t29_to_th_sigma = G18.map_t29_to_th_sigma
cond_expl_by_type = G18.cond_expl_by_type
dropped_metrics = G18.dropped_metrics
passes_screen = G18.passes_screen


def analyze_game(stages: int = STAGES, seed: int = 0, k_types: int = K_TYPES, p_type=P_TYPE) -> dict:
    """Solve skewed stages=8 ladder via th18_games.analyze_game and attach exact WL (num_key, col_sig)."""
    import th10_games as T10G

    meta = G18.analyze_game(stages, seed, k_types=k_types, p_type=p_type)
    g_th = build_th_game(stages, seed, k_types=k_types, p_type=p_type)
    num_key, col_sig = T10G.game_signature(g_th)
    meta["num_key"] = num_key
    meta["col_sig"] = col_sig
    return meta


def require_prior_files(paths: list[Path] | tuple[Path, ...]) -> list[Path]:
    """Unconditionally raise FileNotFoundError if any required dedup file is missing."""
    resolved = [Path(p) for p in paths]
    for p in resolved:
        if not p.exists():
            raise FileNotFoundError(
                f"T34 dedup discipline requires prior games/manifest file, but it is missing: {p}"
            )
    return resolved


def load_dedup_filter(
    manifest_paths: list[Path] | None = None,
    csv_paths: list[Path] | None = None,
    p_type=P_TYPE,
) -> tuple[set[tuple[str, str]], set[int]]:
    """Load exact WL (num_key, col_sig) signatures AND seeds from JSON manifests and prior CSV tables.

    Unconditionally raises FileNotFoundError if any listed file does not exist.
    Rebuilds WL signatures via th10_games.game_signature(build_th_game(st, seed, p_type=p_type))
    for every CSV row (cross-checking against stored num_key/col_sig if present).
    """
    import th10_games as T10G

    m_paths = require_prior_files(manifest_paths or [])
    c_paths = require_prior_files(csv_paths or [])

    sigs: set[tuple[str, str]] = set()
    seeds: set[int] = set()

    for mp in m_paths:
        data = json.loads(mp.read_text(encoding="utf-8"))
        for rec in data.get("manifest", []):
            has_seed = "seed" in rec and rec["seed"] != "" and rec["seed"] is not None
            if has_seed:
                seeds.add(int(rec["seed"]))
            nk = rec.get("num_key", "")
            cs = rec.get("col_sig", "")
            if nk and cs:
                sigs.add((nk, cs))
            elif has_seed:
                st = int(rec.get("stages", STAGES))
                nk2, cs2 = T10G.game_signature(build_th_game(st, int(rec["seed"]), p_type=p_type))
                sigs.add((nk2, cs2))

    for cp in c_paths:
        with open(cp, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                s_val = int(row["seed"])
                st = int(row["stages"]) if row.get("stages") else STAGES
                seeds.add(s_val)
                nk2, cs2 = T10G.game_signature(build_th_game(st, s_val, p_type=p_type))
                nk_stored = row.get("num_key", "")
                cs_stored = row.get("col_sig", "")
                if nk_stored and cs_stored:
                    if (nk_stored, cs_stored) != (nk2, cs2):
                        raise AssertionError(
                            f"Stored WL signature mismatch in {cp} for seed={s_val}: "
                            f"stored=({nk_stored}, {cs_stored}) vs rebuilt=({nk2}, {cs2})"
                        )
                sigs.add((nk2, cs2))

    return sigs, seeds


def select_and_export(
    out_dir: str | Path,
    seed_start: int,
    seed_max: int,
    count: int,
    manifest_json_path: str | Path,
    dedup_manifests: list[Path] | None = None,
    dedup_csvs: list[Path] | None = None,
    p_type=P_TYPE,
) -> tuple[list[dict], dict]:
    """Deterministically scan stages=8 skewed seeds in [seed_start, seed_max], enforce seed + WL dedup,
    and export JSON game specs + manifest.csv + JSON manifest."""
    p_type = validate_p_type(p_type, K_TYPES)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mjson = Path(manifest_json_path)
    mjson.parent.mkdir(parents=True, exist_ok=True)

    dedup_manifests = list(dedup_manifests or [])
    dedup_csvs = list(dedup_csvs or [])
    seen_sigs, seen_seeds = load_dedup_filter(dedup_manifests, dedup_csvs, p_type=p_type)
    initial_dedup_sigs = len(seen_sigs)
    initial_dedup_seeds = len(seen_seeds)

    rows = []
    seed = int(seed_start)
    found = 0
    tried = 0
    dup_skipped = 0
    screen_skipped = 0

    while found < count:
        if seed > seed_max or tried >= MAX_TRIED:
            raise RuntimeError(
                f"Could not find {count} passing T34 stages={STAGES} skewed games in "
                f"[{seed_start}, {seed_max}] (tried={tried}, found={found}, "
                f"dup_skipped={dup_skipped}, screen_skipped={screen_skipped})"
            )

        if seed in seen_seeds:
            tried += 1
            dup_skipped += 1
            print(f"[DUP ] seed={seed}: seed collides with dedup set", flush=True)
            seed += 1
            continue

        meta = analyze_game(STAGES, seed, k_types=K_TYPES, p_type=p_type)
        tried += 1
        assert meta["nodes"] == EXPECTED_NODES, f"unexpected nodes={meta['nodes']}"
        assert meta["NI"] == EXPECTED_NI, f"unexpected NI={meta['NI']}"
        assert meta["L"] == EXPECTED_L, f"unexpected L={meta['L']}"
        assert abs(meta["range"] - 2.0) <= 1e-12, f"unexpected range={meta['range']}"

        sig_pair = (meta["num_key"], meta["col_sig"])
        if sig_pair in seen_sigs:
            dup_skipped += 1
            print(f"[DUP ] {meta['game']}: WL signature collides with dedup set", flush=True)
            seed += 1
            continue

        if passes_screen(meta):
            seen_sigs.add(sig_pair)
            seen_seeds.add(seed)
            d = build_t29_dict(STAGES, seed, k_types=K_TYPES, p_type=p_type)
            json_path = out / f"{meta['game']}.json"
            json_path.write_text(json.dumps(d), encoding="utf-8")
            meta["json_path"] = str(json_path)
            rows.append(meta)
            found += 1
            print(
                f"[KEEP] {meta['game']}: nodes={meta['nodes']} NI={meta['NI']} L={meta['L']} "
                f"rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"mixed={meta['mixed_infosets']} reach_last={meta['reach_last']:.3f} "
                f"lp_used={meta['lp_used_actions']}(thin={meta['lp_used_thin']},t3={meta['lp_used_t3']})",
                flush=True,
            )
        else:
            screen_skipped += 1
            print(
                f"[SKIP] {meta['game']}: rot={meta['rot']} free=({meta['free0']},{meta['free1']}) "
                f"reach_last={meta['reach_last']:.3f} lp_nc={meta['lp_nash_conv']:.2e}",
                flush=True,
            )
        seed += 1

    manifest_csv = out / "manifest.csv"
    fieldnames = [k for k in rows[0].keys() if k not in ("num_key", "col_sig")] + ["num_key", "col_sig"]
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    stats = dict(
        seed_start=int(seed_start),
        seed_max=int(seed_max),
        count=int(count),
        tried=int(tried),
        dup_skipped=int(dup_skipped),
        screen_skipped=int(screen_skipped),
        initial_dedup_signatures=int(initial_dedup_sigs),
        initial_dedup_seeds=int(initial_dedup_seeds),
        dedup_sources=[str(p) for p in dedup_manifests + dedup_csvs],
    )
    payload = dict(stats=stats, manifest=rows)
    mjson.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(rows)} T34 stages={STAGES} skewed games ({tried} tried, {dup_skipped} dup_skipped, "
        f"dedup_sigs={initial_dedup_sigs}, dedup_seeds={initial_dedup_seeds}) -> {manifest_csv} & {mjson}",
        flush=True,
    )
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "main", "build"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--trial-manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    ap.add_argument("--th18-games", default=str(DEFAULT_PRIOR_CSVS[0]))
    ap.add_argument("--th20-games", default=str(DEFAULT_PRIOR_CSVS[1]))
    ap.add_argument("--th31-games", default=str(DEFAULT_PRIOR_CSVS[2]))
    ap.add_argument("--th32-b-games", default=str(DEFAULT_PRIOR_CSVS[3]))
    ap.add_argument("--th33-games", default=str(DEFAULT_PRIOR_CSVS[4]))
    ap.add_argument("--manifest-json", default=None)
    args = ap.parse_args()

    dedup_csvs = require_prior_files(
        [
            Path(args.th18_games),
            Path(args.th20_games),
            Path(args.th31_games),
            Path(args.th32_b_games),
            Path(args.th33_games),
        ]
    )

    if args.mode == "trial":
        out = args.out or str(DEFAULT_TRIAL_DIR)
        mjson = args.manifest_json or str(DEFAULT_TRIAL_MANIFEST)
        select_and_export(
            out,
            TRIAL_SEED_START,
            TRIAL_SEED_MAX,
            count=1,
            manifest_json_path=mjson,
            dedup_manifests=[],
            dedup_csvs=dedup_csvs,
        )
    else:
        trial_mp = require_prior_files([Path(args.trial_manifest)])[0]
        out = args.out or str(DEFAULT_MAIN_DIR)
        mjson = args.manifest_json or str(DEFAULT_MAIN_MANIFEST)
        select_and_export(
            out,
            TEST_SEED_START,
            TEST_SEED_MAX,
            count=N_TEST_GAMES,
            manifest_json_path=mjson,
            dedup_manifests=[trial_mp],
            dedup_csvs=dedup_csvs,
        )


if __name__ == "__main__":
    main()
