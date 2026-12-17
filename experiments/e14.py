"""E14: what's left after E13, cheapest first

warmscreen  R/sparse with no restart checks before iteration N (`/warmup:N`), N 20, 100 and
            300, on the 192 mixed games at 5,000 iterations: half A picks N.
warmup      The chosen N (WARMUP) on the 14 hard games (100,000), E11's 69 stalled games
            (50,000) and the six big games, as E13.
fresh       Six big games no rule was designed against (FRESH: other versions of the lab's
            families, 0.3 to 2.7 million nodes), with FRESH_RULES, as E12's `big`.

    LAB=path/to/lab python experiments/e14.py warmscreen|warmup|fresh

Results go to results/e14-*.csv; runs already there are skipped.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e11  # noqa: E402
import e12  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
SCREEN = [f"{e12.CHOSEN}/warmup:{n}" for n in (20, 100, 300)]
QUARTER = "pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
# game: (budget, millions of nodes)
FRESH = {"goofspiel:6:info=winners": (5000, 2.67), "liars-dice:sides=7:wild=0": (20_000, 1.61), "leduc:ranks=12": (20_000, 0.92),
         "leduc:ranks=7:suits=3": (50_000, 0.60), "leduc:ranks=9:bets=3-3": (50_000, 0.37), "liars-dice:sides=6:wild=0": (50_000, 0.29)}
WARMUP = f"{e12.CHOSEN}/warmup:100"  # half A of the screen chose 100 (0.76 times R/sparse; 20 0.85, 300 0.77)


def warmscreen():
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, SCREEN, 5000, RESULTS / "e14-mixed.csv", e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)


def warmup():
    rules = [WARMUP]
    e12.lab(e12.HARD, rules, 100_000, RESULTS / "e14-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    e12.lab(e11.stuck_games(), rules, 50_000, RESULTS / "e14-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)
    e12.big(rules, "e14-big")


FRESH_RULES = [e12.CHOSEN, QUARTER, e12.CHOSEN + "/switch:0.25:3", WARMUP]


def fresh():
    """Each run on its own, four at a time, longest first, with every check logged"""
    import queue
    import threading
    runs = sorted(((g, r) for g in FRESH for r in FRESH_RULES), key=lambda gr: -FRESH[gr[0]][0] * FRESH[gr[0]][1])
    parts = RESULTS / "e14-fresh-parts"
    parts.mkdir(exist_ok=True)
    todo = queue.Queue()
    for i, run in enumerate(runs):
        todo.put((i, run))

    def worker():
        while True:
            try:
                i, (game, rule) = todo.get_nowait()
            except queue.Empty:
                return
            e12.lab([game], [rule], FRESH[game][0], parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv")
            print(f"  {game} {rule}: done", flush=True)
    threads = [threading.Thread(target=worker) for _ in range(int(e5.JOBS))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for out, suffix in [("e14-fresh.csv", ".csv"), ("e14-fresh-events.csv", "-events.csv")]:
        lines = []
        for i in range(len(runs)):
            path = parts / f"{i}{suffix}"
            if path.exists():
                text = path.read_text().splitlines()
                lines += text[1:] if lines else text
        (RESULTS / out).write_text("\n".join(lines) + "\n")


def main():
    e5.LAB = os.environ["LAB"]
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "warmscreen":
        warmscreen()
    elif part == "warmup":
        warmup()
    elif part == "fresh":
        fresh()
    else:
        sys.exit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
