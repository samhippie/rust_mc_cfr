"""Topic T26: Entropy regularization (static uniform KL pull, every=10_000, share=0.0) +
matched-sample historical opponent pool vs moving-anchor magnetic pull on genuine full
multi-branching 2-stage simultaneous high-action games (stages=2, actions=5, types=2, NI=104, L=2,500).

Reuses th24_games / th22_games's exact game generator, LP screener, exact Kuhn mixture helpers,
and strategy/plan mappers with zero edits, and enforces strict TB11 dedup discipline:
  - Trial build loads results/th22-games.csv + results/th24-games.csv before scanning 1,200,900-1,200,999
    and writes F:/claude-hdd-scratch/theory/T26/trial_manifest.json.
  - Main build loads trial_manifest.json + results/th22-games.csv + results/th24-games.csv
    (checking BOTH seed collisions and exact WL (num_key, col_sig) hashes!) before scanning
    1,200,000-1,200,799 for n = 8 fresh games.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th26_games.py trial [--out F:/claude-hdd-scratch/theory/T26/trial]
    python th26_games.py build [--out F:/claude-hdd-scratch/theory/T26/games]
                               [--trial-manifest F:/claude-hdd-scratch/theory/T26/trial_manifest.json]
                               [--th22-games code/rust_mc_cfr-lab/results/th22-games.csv]
                               [--th24-games code/rust_mc_cfr-lab/results/th24-games.csv]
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

# Re-export exact game-family constants & helpers (zero edits to th22_games / th24_games)
STAGES = G24.STAGES
ACTIONS = G24.ACTIONS
K_TYPES = G24.K_TYPES
N_TEST_GAMES = G24.N_TEST_GAMES

EXPECTED_NI = G24.EXPECTED_NI
EXPECTED_SEQ_PER_SIDE = G24.EXPECTED_SEQ_PER_SIDE
EXPECTED_L = G24.EXPECTED_L
EXPECTED_NODES = G24.EXPECTED_NODES

# Pre-registered T26 seed blocks (reserved in topics/theory/used-games.md & wiki/games/used-games.md)
TEST_SEED_START = 1200000
TEST_SEED_MAX = 1200799
TRIAL_SEED_START = 1200900
TRIAL_SEED_MAX = 1200999
MAX_TRIED = 800

HOME = Path("F:/claude-hdd-scratch/theory/T26")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"
DEFAULT_TH22_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th22-games.csv"
DEFAULT_TH24_GAMES_CSV = SCRIPT_DIR.parent / "results" / "th24-games.csv"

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
    ap.add_argument("--manifest-json", default=None)
    args = ap.parse_args()

    th22_csv = Path(args.th22_games)
    th24_csv = Path(args.th24_games)
    if not th22_csv.exists():
        raise FileNotFoundError(
            f"T26 dedup discipline requires T22 games table: {th22_csv} not found!"
        )
    if not th24_csv.exists():
        raise FileNotFoundError(
            f"T26 dedup discipline requires T24 games table: {th24_csv} not found!"
        )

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
            dedup_csvs=[th22_csv, th24_csv],
        )
    else:
        trial_mp = Path(args.trial_manifest)
        if not trial_mp.exists():
            raise FileNotFoundError(
                f"T26 dedup discipline requires trial manifest before main build: {trial_mp} not found! "
                "Run `th26_games.py trial` first."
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
            dedup_csvs=[th22_csv, th24_csv],
        )


if __name__ == "__main__":
    main()
