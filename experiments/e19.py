"""E19: where the pace's late shrinking helps and where it harms

E18 left open where the pace's shrinking through a long stretch without restarts helps
(duel:seed=51 and leduc:ranks=9+mistake:10:0.5, where it brings restarts back) and where it
harms (leduc:bets=2-2, where they never come back). Cycle records inside those stretches
show two kinds of shrinking. It is persistent where an infoset's g stays far below LO pass
after pass, a crawl (leduc:ranks=9+mistake's stretch), and sporadic where a moving
infoset's g, mostly well above LO, dips below it now and then as its fit of k jitters.
Only a restart takes a shrink back, so those dips ratchet a sum down by orders
(bets=2-2's infoset 254 from 0.01 at iteration 1,500 to 1e-11 at 20,000).

records  lab cycle windows under gainp and UNDO inside the stretches of leduc:bets=2-2,
         duel:seed=24, duel:seed=51 and leduc:ranks=9+mistake:10:0.5, and two under the
         waits below (into results/e19-cycles/, which git ignores: about 1 GB).
wait     UNDO with /pacewait:N (the pace shrinks an infoset only once its g has been
         below LO for N passes in a row), N 3, 10 and 30, on the seven sensitive games and
         duel:seed=53 (50,000), then leduc:ranks=9+mistake:10:0.5 (50,000) and
         goofspiel:6:order=fixed (5,000).
screen   the waits (3, 10, 30 and 100 passes) on the 192 mixed games (5,000).
small    the waits of 10 and 30 passes on the 14 hard games (100,000) and E11's 69 stalled
         games (50,000).

free     UC with the cap lifted where g is below FREE (/pacecap:100:FREE), FREE 0.001 and
         0.01, on the sensitive games and duel:seed=53 (50,000), the 14 hard games (100,000)
         and leduc:ranks=9+mistake:10:0.5 (50,000).
free-goof  the same on goofspiel:6:order=fixed (5,000).
free-sets  both free caps on the 192 mixed games (5,000) and E11's 69 stalled games
         (50,000).
free-big   the free cap at 0.001 on the 18 fresh big games and E11's six big games, at their
         budgets.

    LAB=path/to/lab python experiments/e19.py records|wait|screen|small|free|free-goof|free-sets|free-big

Results go to results/e19-*.csv; runs already there are skipped.
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e12  # noqa: E402
import e15  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
T = e15.T
GAINP = f"pdcfr+/gainp:10:0.6{T}"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
WAITS = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:{n}{T}" for n in (3, 10, 30)]
WAIT100 = f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacewait:100{T}"
FREES = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:{f}{T}" for f in ("0.001", "0.01")]
# (name, game, iteration the window starts after, window)
RECORDS = [("bets-1500", "leduc:bets=2-2", 1500, 100), ("bets-3000", "leduc:bets=2-2", 3000, 100),
           ("bets-10000", "leduc:bets=2-2", 10000, 100), ("d24-3000", "duel:seed=24", 3000, 100),
           ("d24-12000", "duel:seed=24", 12000, 100), ("d24-20000", "duel:seed=24", 20000, 100),
           ("d51-3000", "duel:seed=51", 3000, 100), ("d51-6000", "duel:seed=51", 6000, 100),
           ("d51-12000", "duel:seed=51", 12000, 100), ("d51-16000", "duel:seed=51", 16000, 100),
           ("r9m-1000", "leduc:ranks=9+mistake:10:0.5", 1000, 50), ("r9m-4000", "leduc:ranks=9+mistake:10:0.5", 4000, 50),
           ("r9m-7000", "leduc:ranks=9+mistake:10:0.5", 7000, 50)]


def records():
    out = RESULTS / "e19-cycles"
    out.mkdir(exist_ok=True)
    waits = [("bets-wait-10000", "leduc:bets=2-2", 10000, 100, WAITS[1:]), ("d24-wait-10000", "duel:seed=24", 10000, 200, [GAINP, WAITS[2]])]
    for name, game, steps, window, rules in [r + ([GAINP, UNDO],) for r in RECORDS] + waits:
        path = out / f"cycle-{name}.csv"
        if path.exists():
            continue
        with open(out / f"cycle-{name}-log.txt", "w") as log:
            subprocess.run([e5.LAB, "cycle", "--games", game, "--algos", ",".join(rules), "--steps", str(steps),
                            "--window", str(window), "--jobs", "2", "--out", str(path)], check=True, stdout=log)
        print(f"  {name} done", flush=True)


def screen(rules, name):
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, rules, 5000, RESULTS / name, e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)


def main():
    e5.LAB = os.environ["LAB"]
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "records":
        records()
    elif part == "wait":
        e12.lab(SENSITIVE + ["duel:seed=53"], WAITS, 50_000, RESULTS / "e19-wait.csv", e5.JOBS, events=RESULTS / "e19-wait-events.csv")
        print("  sensitive games done", flush=True)
        e15.queued({"leduc:ranks=9+mistake:10:0.5": (50_000, 0.45), "goofspiel:6:order=fixed": (5_000, 2.7)}, WAITS, "e19-wait-big")
    elif part == "screen":
        screen(WAITS + [WAIT100], "e19-mixed.csv")
    elif part == "free":
        e12.lab(SENSITIVE + ["duel:seed=53"], FREES, 50_000, RESULTS / "e19-free.csv", e5.JOBS, events=RESULTS / "e19-free-events.csv")
        print("  sensitive games done", flush=True)
        e12.lab(e12.HARD, FREES, 100_000, RESULTS / "e19-free-hard.csv", e5.JOBS)
        print("  hard games done", flush=True)
        e15.queued({"leduc:ranks=9+mistake:10:0.5": (50_000, 0.45)}, FREES, "e19-free-big")
    elif part == "free-goof":
        e15.queued({"goofspiel:6:order=fixed": (5_000, 2.7)}, FREES, "e19-free-goof")
    elif part == "free-sets":
        import e11
        screen(FREES, "e19-free-mixed.csv")
        e12.lab(e11.stuck_games(), FREES, 50_000, RESULTS / "e19-free-long.csv", e5.JOBS)
        print("  stalled games done", flush=True)
    elif part == "free-big":
        import e14
        e15.queued({**e14.FRESH, **e15.FRESH2}, FREES[:1], "e19-free-fresh")
        print("  fresh games done", flush=True)
        e12.big(FREES[:1], "e19-free-bigsix")
    elif part == "small":
        import e11
        e12.lab(e12.HARD, WAITS[1:], 100_000, RESULTS / "e19-hard.csv", e5.JOBS)
        print("  hard games done", flush=True)
        e12.lab(e11.stuck_games(), WAITS[1:], 50_000, RESULTS / "e19-long.csv", e5.JOBS)
        print("  stalled games done", flush=True)
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
