"""Topic T39: Two-domain paired game selection and deduplication for magnet refresh cadence
(every in {50, 100, 200}) and continuous EMA magnet (ref_ema99: ref=ema, decay=0.99, every=1)
across Cyclic A = 5 (share = 0.05) and Skewed stages = 8 ladders (share = 0.01).

Zero edits to th22_games.py, th24_games.py, th31_games.py, th18_games.py, th32_games.py,
th35_games.py, th36_games.py, th37_games.py, th38_games.py, or th10_games.py.

Part A — Cyclic A=5 (stages=2, actions=5, types=2, NI=104, seq=261/side, L=2,500, nodes=3,125,
         range==2.0, rot>=1, free=(0,0), mixed>=2):
  - trial_a: scans 1,219,900-1,219,949 (n=1), deduped against
             [th22, th24, th26, th28, th30, th32-a, th35-a, th36-a, th37-a, th38-a] (80 prior signatures & seeds),
             writes F:/claude-hdd-scratch/theory/t39/trial/trial_a_manifest.json.
  - main_a:  scans 1,219,000-1,219,399 (n=8), deduped against those 10 CSVs + trial_a_manifest.json
             (81 prior signatures & seeds),
             writes F:/claude-hdd-scratch/theory/t39/main/main_a_manifest.json.

Part B — Skewed rare-type S=8 ladders (P_TYPE=(0.55, 0.25, 0.14, 0.06), K=4, stages=8,
         nodes=785, NI=64, L=400, range==2.0, rot>=1, free=(0,0), reach_last>=0.10):
  - trial_b: scans 1,219,950-1,219,999 (n=1), deduped against
             [th18, th20, th31, th32-b, th33, th34, th35-b, th36-b, th37-b, th38-b] (80 prior signatures rebuilt via th10_games.game_signature),
             writes F:/claude-hdd-scratch/theory/t39/trial/trial_b_manifest.json.
  - main_b:  scans 1,219,400-1,219,799 (n=8), deduped against those 10 CSVs + trial_b_manifest.json
             (81 prior signatures & seeds),
             writes F:/claude-hdd-scratch/theory/t39/main/main_b_manifest.json.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th39_games.py trial_a
    python th39_games.py main_a
    python th39_games.py trial_b
    python th39_games.py main_b
"""

from __future__ import annotations

import argparse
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

import th24_games as G24  # noqa: E402
import th31_games as G31  # noqa: E402

RESULTS_DIR = SCRIPT_DIR.parent / "results"
HOME = Path("F:/claude-hdd-scratch/theory/t39")

# --- Part A (Cyclic A=5) constants & pre-registered seeds (1,219,000-1,219,999) ---
A_STAGES = G24.STAGES
A_ACTIONS = G24.ACTIONS
A_K_TYPES = G24.K_TYPES
A_N_TEST_GAMES = G24.N_TEST_GAMES
A_EXPECTED_NI = G24.EXPECTED_NI
A_EXPECTED_SEQ_PER_SIDE = G24.EXPECTED_SEQ_PER_SIDE
A_EXPECTED_L = G24.EXPECTED_L
A_EXPECTED_NODES = G24.EXPECTED_NODES
A_UNIFORM_MIX_WEIGHTS = G24.UNIFORM_MIX_WEIGHTS

A_TEST_SEED_START = 1219000
A_TEST_SEED_MAX = 1219399
A_TRIAL_SEED_START = 1219900
A_TRIAL_SEED_MAX = 1219949
A_TRAIN_SEEDS = (1219801, 1219802)

DEFAULT_TRIAL_A_DIR = HOME / "trial" / "games_a"
DEFAULT_MAIN_A_DIR = HOME / "main" / "games_a"
DEFAULT_TRIAL_A_MANIFEST = HOME / "trial" / "trial_a_manifest.json"
DEFAULT_MAIN_A_MANIFEST = HOME / "main" / "main_a_manifest.json"

DEFAULT_PART_A_PRIOR_CSVS = (
    RESULTS_DIR / "th22-games.csv",
    RESULTS_DIR / "th24-games.csv",
    RESULTS_DIR / "th26-games.csv",
    RESULTS_DIR / "th28-games.csv",
    RESULTS_DIR / "th30-games.csv",
    RESULTS_DIR / "th32-a-games.csv",
    RESULTS_DIR / "th35-a-games.csv",
    RESULTS_DIR / "th36-a-games.csv",
    RESULTS_DIR / "th37-a-games.csv",
    RESULTS_DIR / "th38-a-games.csv",
)

A_STAGE0_INDICES = tuple(range(0, 2 * A_K_TYPES))
A_STAGE1_INDICES = tuple(range(2 * A_K_TYPES, A_EXPECTED_NI))

# Re-export Part A helpers
a_build_t29_dict = G24.build_t29_dict
a_build_th_game = G24.build_th_game
a_map_th_sigma_to_t29 = G24.map_th_sigma_to_t29
a_map_t29_to_th_sigma = G24.map_t29_to_th_sigma
a_dropped_metrics = G24.dropped_metrics
a_analyze_game = G24.analyze_game
a_passes_screen = G24.passes_screen
a_kuhn_weighted_mix_plans = G24.kuhn_weighted_mix_plans

# --- Part B (Skewed Rare-Type S=8 Ladders) constants & pre-registered seeds ---
B_STAGES = G31.STAGES
B_K_TYPES = G31.K_TYPES
B_N_TEST_GAMES = G31.N_TEST_GAMES
B_P_TYPE = G31.P_TYPE
B_EXPECTED_NODES = G31.EXPECTED_NODES
B_EXPECTED_NI = G31.EXPECTED_NI
B_EXPECTED_L = G31.EXPECTED_L

B_TEST_SEED_START = 1219400
B_TEST_SEED_MAX = 1219799
B_TRIAL_SEED_START = 1219950
B_TRIAL_SEED_MAX = 1219999
B_TRAIN_SEEDS = (1219803, 1219804)

DEFAULT_TRIAL_B_DIR = HOME / "trial" / "games_b"
DEFAULT_MAIN_B_DIR = HOME / "main" / "games_b"
DEFAULT_TRIAL_B_MANIFEST = HOME / "trial" / "trial_b_manifest.json"
DEFAULT_MAIN_B_MANIFEST = HOME / "main" / "main_b_manifest.json"

DEFAULT_PART_B_PRIOR_CSVS = (
    RESULTS_DIR / "th18-games.csv",
    RESULTS_DIR / "th20-games.csv",
    RESULTS_DIR / "th31-games.csv",
    RESULTS_DIR / "th32-b-games.csv",
    RESULTS_DIR / "th33-games.csv",
    RESULTS_DIR / "th34-games.csv",
    RESULTS_DIR / "th35-b-games.csv",
    RESULTS_DIR / "th36-b-games.csv",
    RESULTS_DIR / "th37-b-games.csv",
    RESULTS_DIR / "th38-b-games.csv",
)

B_TYPE_INDICES = tuple(
    tuple(i for i in range(B_EXPECTED_NI) if i % B_K_TYPES == typ) for typ in range(B_K_TYPES)
)

# Re-export Part B helpers
b_validate_p_type = G31.validate_p_type
b_build_t29_dict = G31.build_t29_dict
b_build_th_game = G31.build_th_game
b_map_th_sigma_to_t29 = G31.map_th_sigma_to_t29
b_map_t29_to_th_sigma = G31.map_t29_to_th_sigma
b_cond_expl_by_type = G31.cond_expl_by_type
b_dropped_metrics = G31.dropped_metrics
b_analyze_game = G31.analyze_game
b_passes_screen = G31.passes_screen


def require_files(paths: list[Path], label: str) -> None:
    """Unconditionally raise FileNotFoundError if any required dedup file is missing."""
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise FileNotFoundError(f"T39 {label} dedup discipline requires {pp}, not found!")


def a_load_dedup_filter(
    manifest_paths: list[Path] | None = None,
    csv_paths: list[Path] | None = None,
) -> tuple[set[tuple[str, str]], set[int]]:
    mp = [Path(x) for x in (manifest_paths or [])]
    cp = [Path(x) for x in (csv_paths or [])]
    require_files(mp + cp, "Part A")
    return G24.load_dedup_filter(mp, cp)


def b_load_dedup_filter(
    manifest_paths: list[Path] | None = None,
    csv_paths: list[Path] | None = None,
    p_type=B_P_TYPE,
) -> tuple[set[tuple[str, str]], set[int]]:
    mp = [Path(x) for x in (manifest_paths or [])]
    cp = [Path(x) for x in (csv_paths or [])]
    require_files(mp + cp, "Part B")
    return G31.load_dedup_filter(mp, cp, p_type=p_type)


def a_select_and_export(
    out_dir: str | Path,
    seed_start: int,
    seed_max: int,
    count: int,
    manifest_json_path: str | Path,
    dedup_manifests: list[Path] | None = None,
    dedup_csvs: list[Path] | None = None,
) -> tuple[list[dict], dict]:
    mp = [Path(x) for x in (dedup_manifests or [])]
    cp = [Path(x) for x in (dedup_csvs or [])]
    require_files(mp + cp, "Part A")
    return G24.select_and_export(
        out_dir,
        seed_start,
        seed_max,
        count=count,
        manifest_json_path=manifest_json_path,
        dedup_manifests=mp,
        dedup_csvs=cp,
    )


def b_select_and_export(
    out_dir: str | Path,
    seed_start: int,
    seed_max: int,
    count: int,
    manifest_json_path: str | Path,
    dedup_manifests: list[Path] | None = None,
    dedup_csvs: list[Path] | None = None,
    p_type=B_P_TYPE,
) -> tuple[list[dict], dict]:
    mp = [Path(x) for x in (dedup_manifests or [])]
    cp = [Path(x) for x in (dedup_csvs or [])]
    require_files(mp + cp, "Part B")
    return G31.select_and_export(
        out_dir,
        seed_start,
        seed_max,
        count=count,
        manifest_json_path=manifest_json_path,
        dedup_manifests=mp,
        dedup_csvs=cp,
        p_type=p_type,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial_a", "main_a", "trial_b", "main_b"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--manifest-json", default=None)
    ap.add_argument("--trial-a-manifest", default=str(DEFAULT_TRIAL_A_MANIFEST))
    ap.add_argument("--trial-b-manifest", default=str(DEFAULT_TRIAL_B_MANIFEST))
    args = ap.parse_args()

    if args.mode in ("trial_a", "main_a"):
        prior_csvs = list(DEFAULT_PART_A_PRIOR_CSVS)
        require_files(prior_csvs, "Part A")
        if args.mode == "trial_a":
            out = args.out or str(DEFAULT_TRIAL_A_DIR)
            mjson = args.manifest_json or str(DEFAULT_TRIAL_A_MANIFEST)
            a_select_and_export(
                out,
                A_TRIAL_SEED_START,
                A_TRIAL_SEED_MAX,
                count=1,
                manifest_json_path=mjson,
                dedup_manifests=[],
                dedup_csvs=prior_csvs,
            )
        else:
            trial_mp = Path(args.trial_a_manifest)
            require_files([trial_mp], "Part A trial_a_manifest")
            out = args.out or str(DEFAULT_MAIN_A_DIR)
            mjson = args.manifest_json or str(DEFAULT_MAIN_A_MANIFEST)
            a_select_and_export(
                out,
                A_TEST_SEED_START,
                A_TEST_SEED_MAX,
                count=A_N_TEST_GAMES,
                manifest_json_path=mjson,
                dedup_manifests=[trial_mp],
                dedup_csvs=prior_csvs,
            )
    else:
        prior_csvs = list(DEFAULT_PART_B_PRIOR_CSVS)
        require_files(prior_csvs, "Part B")
        if args.mode == "trial_b":
            out = args.out or str(DEFAULT_TRIAL_B_DIR)
            mjson = args.manifest_json or str(DEFAULT_TRIAL_B_MANIFEST)
            b_select_and_export(
                out,
                B_TRIAL_SEED_START,
                B_TRIAL_SEED_MAX,
                count=1,
                manifest_json_path=mjson,
                dedup_manifests=[],
                dedup_csvs=prior_csvs,
            )
        else:
            trial_mp = Path(args.trial_b_manifest)
            require_files([trial_mp], "Part B trial_b_manifest")
            out = args.out or str(DEFAULT_MAIN_B_DIR)
            mjson = args.manifest_json or str(DEFAULT_MAIN_B_MANIFEST)
            b_select_and_export(
                out,
                B_TEST_SEED_START,
                B_TEST_SEED_MAX,
                count=B_N_TEST_GAMES,
                manifest_json_path=mjson,
                dedup_manifests=[trial_mp],
                dedup_csvs=prior_csvs,
            )


if __name__ == "__main__":
    main()
