"""E16: the open questions after E15

screen   The gain with the projected fit (`/gainp:10:C`, E16: the plain fit reads a rare
         action's response as half of it, which is why `/gain` needed C = 0.3) on R/sparse,
         C 0.6, 0.8 and 0.9, on the 192 mixed games at 5,000 iterations: half A picks C.
         Half A: C 0.6 is 0.113 times R/sparse (0.8: 0.147, 0.9: 0.293; `/gain:10:0.3` 0.128).
small    The chosen C (GAINP, 0.6) on the 14 hard games (100,000) and E11's 69 stalled
         games (50,000).
big      GAINP on the six big games.
fresh    GAINP on the 18 fresh big games (E14's six and E15's twelve) at their budgets.

    LAB=path/to/lab python experiments/e16.py screen|small|big|fresh

Results go to results/e16-*.csv; runs already there are skipped.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e12  # noqa: E402
import e14  # noqa: E402
import e15  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
T = e15.T
SCREEN = [f"pdcfr+/gainp:10:{c}{T}" for c in (0.6, 0.8, 0.9)]
GAINP = os.environ.get("GAINP", f"pdcfr+/gainp:10:0.6{T}")


def screen():
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, SCREEN, 5000, RESULTS / "e16-mixed.csv", e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)


def small():
    import e11
    e12.lab(e12.HARD, [GAINP], 100_000, RESULTS / "e16-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    e12.lab(e11.stuck_games(), [GAINP], 50_000, RESULTS / "e16-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)


def main():
    e5.LAB = os.environ["LAB"]
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "screen":
        screen()
    elif part == "small":
        small()
    elif part == "big":
        e12.big([GAINP], "e16-big")
    elif part == "fresh":
        e15.queued({**e14.FRESH, **e15.FRESH2}, [GAINP], "e16-fresh")
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
