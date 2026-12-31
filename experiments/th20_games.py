"""Topic T20: Skewed rare-type stages=8 ladders for intermediate uniform share (share=0.01 vs 0.05 vs 0.00).

Reuses th18_games.py's exact generator, LP screen, NashConv mapping, per-type cond_expl(t), and
dropped_1e3 / dropped_1e2 evaluators (P_TYPE = (0.55, 0.25, 0.14, 0.06), stages=8, nodes=785,
NI=64, L=400, range==2.0, deterministic LP screen rot>=1, free=(0,0), reach_last>=0.10).

Fresh T20 seed block 985,000-986,999:
  - trial calibration: 1 game starting at 986,900 -> F:/claude-hdd-scratch/theory/T20/trial
  - fresh test games:  8 games starting at 985,000 -> F:/claude-hdd-scratch/theory/T20/games

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python th20_games.py trial [--out F:/claude-hdd-scratch/theory/T20/trial]
    python th20_games.py build [--out F:/claude-hdd-scratch/theory/T20/games]
"""

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from th14_games import K_TYPES, passes_screen  # noqa: E402
from th18_games import (  # noqa: E402
    EXPECTED_L,
    EXPECTED_NI,
    EXPECTED_NODES,
    MAX_TRIED,
    N_TEST_GAMES,
    P_TYPE,
    STAGES,
    analyze_game,
    build_t29_dict,
    build_th_game,
    cond_expl_by_type,
    dropped_metrics,
    map_t29_to_th_sigma,
    map_th_sigma_to_t29,
    select_and_export,
    validate_p_type,
)

TEST_SEED_START = 985000
TEST_SEED_MAX = 985999
TRIAL_SEED_START = 986900
TRIAL_SEED_MAX = 986999

assert STAGES == 8 and N_TEST_GAMES == 8
assert P_TYPE == (0.55, 0.25, 0.14, 0.06)

__all__ = [
    "EXPECTED_L",
    "EXPECTED_NI",
    "EXPECTED_NODES",
    "K_TYPES",
    "MAX_TRIED",
    "N_TEST_GAMES",
    "P_TYPE",
    "STAGES",
    "TEST_SEED_MAX",
    "TEST_SEED_START",
    "TRIAL_SEED_MAX",
    "TRIAL_SEED_START",
    "analyze_game",
    "build_t29_dict",
    "build_th_game",
    "cond_expl_by_type",
    "dropped_metrics",
    "map_t29_to_th_sigma",
    "map_th_sigma_to_t29",
    "passes_screen",
    "select_and_export",
    "validate_p_type",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("trial", "build"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "trial":
        out = args.out or "F:/claude-hdd-scratch/theory/T20/trial"
        select_and_export(out, TRIAL_SEED_START, TRIAL_SEED_MAX, count=1)
    else:
        out = args.out or "F:/claude-hdd-scratch/theory/T20/games"
        select_and_export(out, TEST_SEED_START, TEST_SEED_MAX, count=N_TEST_GAMES)


if __name__ == "__main__":
    main()
