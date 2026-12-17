"""E13: a prediction scale that adapts during the run

E12 found the restart rule with a quarter of PDCFR+'s prediction best on small games but a
gamble on big ones: it wins where the full prediction's restarts stall and loses where they
cascade. These rules pick the scale as the run goes:

switch   The restart rule, switching its prediction's scale between 1 and a quarter
         whenever it goes F times as many iterations as it had at its last restart without
         another (`/switch:0.25:F`), for F 3 and 1.
adapt    The restart rule with each infoset's guess scaled by how well its guesses
         predicted the regrets that followed, over about 10 iterations (`/adapt:10`).

small    The three on the 14 hard games (100,000 iterations), the 192 mixed games (5,000)
         and E11's 69 stalled games (50,000).
big      Both switches on E11's six big games, as E12's `big`.
min      The switch at 3 counting the last restart as at least 1,000 iterations
         (`/switch:0.25:3:1000`), so none comes before about 3,000: on all four sets.

    LAB=path/to/lab python experiments/e13.py small|big|min

Results go to results/e13-*.csv; runs already there are skipped.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e11  # noqa: E402
import e12  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
SWITCH = e12.CHOSEN + "/switch:0.25:3"
RULES = [SWITCH, e12.CHOSEN + "/switch:0.25:1", "pdcfr+/adapt:10/restart-avg:0.5:1.5/extrapolate:10:10/sparse"]
BIG_RULES = [SWITCH, e12.CHOSEN + "/switch:0.25:1"]
MIN_RULE = SWITCH + ":1000"


def small(rules=RULES):
    e12.lab(e12.HARD, rules, 100_000, RESULTS / "e13-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, rules, 5000, RESULTS / "e13-mixed.csv", e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)
    e12.lab(e11.stuck_games(), rules, 50_000, RESULTS / "e13-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)


def main():
    e5.LAB = os.environ["LAB"]
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "small":
        small()
    elif part == "big":
        e12.big(BIG_RULES, "e13-big")
    elif part == "min":
        small([MIN_RULE])
        e12.big([MIN_RULE], "e13-bigmin")
    else:
        sys.exit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
