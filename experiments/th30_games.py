"""Topic T30: Stability-vs-bias frontier on cyclic A=5 games — low-share moving magnet
(share=0.01 vs 0.05) and gentler static entropy (c_ent=0.030 vs 0.045) at 1,200 passes on
genuine full multi-branching 2-stage simultaneous high-action games
(stages=2, actions=5, types=2, NI=104, seq=261/side, L=2,500).

Reuses th24_games / th22_games's exact game generator, LP screener, exact Kuhn mixture helpers,
and strategy/plan mappers with zero edits, and enforces strict TB13 dedup discipline (M4):
  - Trial build loads results/th22-games.csv + results/th24-games.csv + results/th26-games.csv +
    results/th28-games.csv (32 prior signatures) before scanning 1,206,900-1,206,999 and writes
    F:/claude-hdd-scratch/theory/T30/trial_manifest.json.
  - Main build loads trial_manifest.json + those 4 CSVs (33 prior signatures, checking BOTH seed
    collisions and exact WL (num_key, col_sig) hashes!) before scanning 1,206,000-1,206,799 for
    n = 8 fresh games.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th30_games.py trial [--out F:/claude-hdd-scratch/theory/T30/trial]
    python th30_games.py build [--out F:/claude-hdd-scratch/theory/T30/games]
                               [--trial-manifest F:/claude-hdd-scratch/theory/T30/trial_manifest.json]
                               [--th22-games code/rust_mc_cfr-lab/results/th22-games.csv]
                               [--th24-games code/rust_mc_cfr-lab/results/th24-games.csv]
                               [--th26-games code/rust_mc_cfr-lab/results/th26-games.csv]
                               [--th28-games code/rust_mc_cfr-lab/results/th28-games.csv]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th24_games as G24  # noqa: E402

# Re-export exact game-family constants & helpers (zero edits to th22_games / th24_games / th26_games / th28_games)
STAGES = G24.STAGES
ACTIONS = G24.ACTIONS
K_TYPES = G24.K_TYPES
N_TEST_GAMES = G24.N_TEST_GAMES

EXPECTED_NI = G24.EXPECTED_NI
EXPECTED_SEQ_PER_SIDE = G24.EXPECTED_SEQ_PER_SIDE
EXPECTED_L = G24.EXPECTED_L
EXPECTED_NODES = G24.EXPECTED_NODES

# Pre-registered T30 seed blocks (reserved in topics/theory/used-games.md)
TEST_SEED_START = 1206000
TEST_SEED_MAX = 1206799
TRIAL_SEED_START = 1206900
TRIAL_SEED_MAX = 1206999
MAX_TRIED = 800

HOME = Path("F:/claude-hdd-scratch/theory/T30")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"
DEFAULT_TH22_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th22-games.csv"
DEFAULT_TH24_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th24-games.csv"
DEFAULT_TH26_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th26-games.csv"
DEFAULT_TH28_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th28-games.csv"

UNIFORM_MIX_WEIGHTS = G24.UNIFORM_MIX_WEIGHTS

build_t29_dict = G24.build_t29_dict
build_th_game = G24.build_th_game
map_th_sigma_to_t29 = G24.map_th_sigma_to_t29
map_t29_to_th_sigma = G24.map_t29_to_th_sigma
dropped_metrics = G24.dropped_metrics
analyze_game = G24.analyze_game
passes_screen = G24.passes_screen
kuhn_weighted_mix_plans = G24.kuhn_weighted_mix_plans
kuhn_mix_plans = G24.kuhn_mix_plans
load_dedup_filter = G24.load_dedup_filter
select_and_export = G24.select_and_export


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--trial-manifest", default=str(DEFAULT_TRIAL_MANIFEST))
    ap.add_argument("--th22-games", default=str(DEFAULT_TH22_GAMES_CSV))
    ap.add_argument("--th24-games", default=str(DEFAULT_TH24_GAMES_CSV))
    ap.add_argument("--th26-games", default=str(DEFAULT_TH26_GAMES_CSV))
    ap.add_argument("--th28-games", default=str(DEFAULT_TH28_GAMES_CSV))
    ap.add_argument("--manifest-json", default=None)
    args = ap.parse_args()

    th22_csv = Path(args.th22_games)
    th24_csv = Path(args.th24_games)
    th26_csv = Path(args.th26_games)
    th28_csv = Path(args.th28_games)
    for label, p in (("T22", th22_csv), ("T24", th24_csv), ("T26", th26_csv), ("T28", th28_csv)):
        if not p.exists():
            raise FileNotFoundError(f"T30 dedup discipline requires {label} games table: {p} not found!")

    dedup_csvs = [th22_csv, th24_csv, th26_csv, th28_csv]

    if args.mode == "trial":
        out = args.out or str(HOME / "trial")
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
        trial_mp = Path(args.trial_manifest)
        if not trial_mp.exists():
            raise FileNotFoundError(
                f"T30 dedup discipline requires trial manifest before main build: {trial_mp} not found! "
                "Run `th30_games.py trial` first."
            )
        out = args.out or str(HOME / "games")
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
