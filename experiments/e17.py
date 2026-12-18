"""E17: a step size per infoset (`/pace`)

E16 found pokesim's e10 stalling on a step size: a few well-reached infosets crawl because
the regret sum S they built up early is far too large for the regrets they get now, while
rarely reached ones cycle because theirs is too small, and shrinking the crawlers' sums by
hand cut NashConv 3x. `/pace:LO[:HI[:RATE]]` does that per infoset from the projected
gain's g = k/S: below LO it shrinks S towards g = LO (at most a factor RATE, 0.5, a pass),
above HI it grows S to g = HI.

screen   Pace on R/sparse with `/gainp:10:0.6` (E16's), on the 192 mixed games at 5,000
         iterations: shrinking only, to g 0.1 and to 0.4 (where the gain's guess is whole
         at C 0.6); 0.4 with growth above 2 (the cycle without a guess); and g held to
         [0.8, 1.2] around the one-infoset model's best, 1. Half A: shrinking to 0.1 is
         0.40 times `/gain:10:0.3` (0.4: 0.60), and growing S above HI is 500 times worse.
screen2  The pace bracketed around 0.1: to 0.03, to 0.2, and to 0.1 at most a factor 0.9 a
         pass. Half A (every run within 5 of 5,000): 0.03 0.78 times the gain, 0.2 0.41,
         0.1 at 0.9 a pass 0.48; 0.1 at 0.5 (0.40) stays the choice.
small    The chosen pace (PACE, 0.1) on the 14 hard games (100,000) and E11's 69 stalled games
         (50,000): 0.35 and 1.03 times the gain.
fresh    PACE on the 18 fresh big games (E14's six and E15's twelve) at their budgets: 0.042
         times the gain, one game 10 times behind it.
undo     After the stalled games (pace 1.03 times the gain, 1.76 times gainp, with 9 orders
         lost on `leduc:bets=2-2`, `duel:seed=24` and `signal:seed=554+mistake:30:1:257`,
         where restarts keep jumping off: with the pace's smaller sums a restart point no
         longer holds): `/pace:0.1:undo`, whose restarts take back what the pace did, on the
         192 mixed games, the hard and the stalled games. Chosen after seeing the stalled
         games, so a look, not a test. Half A 0.52 and half B 0.45 times the gain, the hard
         games 0.235 and the stalled 0.65.
fresh-undo  UNDO on the 18 fresh big games, which it wasn't chosen on: 0.0011 times the gain,
         never 10 times behind it, R/sparse or gainp.

    LAB=path/to/lab python experiments/e17.py screen|screen2|small|fresh|undo|fresh-undo

Results go to results/e17-*.csv; runs already there are skipped. pokesim's endgames are
experiments/e17_endgames.py.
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
GAINP = f"pdcfr+/gainp:10:0.6{T}"
PACES = ["0.1", "0.4", "0.4:2", "0.8:1.2"]
SCREEN = [f"pdcfr+/gainp:10:0.6/pace:{p}{T}" for p in PACES]
SCREEN2 = [f"pdcfr+/gainp:10:0.6/pace:{p}{T}" for p in ("0.03", "0.2", "0.1:0:0.9")]
PACE = os.environ.get("PACE", SCREEN[0])
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"


def screen(rules):
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, rules, 5000, RESULTS / "e17-mixed.csv", e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)


def small(rule):
    import e11
    e12.lab(e12.HARD, [rule], 100_000, RESULTS / "e17-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    e12.lab(e11.stuck_games(), [rule], 50_000, RESULTS / "e17-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)


def main():
    e5.LAB = os.environ["LAB"]
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "screen":
        screen(SCREEN)
    elif part == "screen2":
        screen(SCREEN2)
    elif part == "small":
        small(PACE)
    elif part == "undo":
        screen([UNDO])
        small(UNDO)
    elif part == "fresh":
        e15.queued({**e14.FRESH, **e15.FRESH2}, [PACE], "e17-fresh")
    elif part == "fresh-undo":
        e15.queued({**e14.FRESH, **e15.FRESH2}, [UNDO], "e17-fresh-undo")
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
