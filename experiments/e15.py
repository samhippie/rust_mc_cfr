"""E15: after E14, cheapest first

fresh2      Twelve more big games no rule was designed against (FRESH2: 0.29 to 2.7 million
            nodes, none run before), with R/sparse, the quarter and the switch at 3, each run
            on its own with every check logged, four at a time, longest first. E14's six
            fresh games favoured the quarter and E11's six favoured R/sparse; these settle
            which default to use on big games.

gainscreen  E12's cycle model per infoset (`/gain:10:C`, the guess held to at most C/g - 1/2
            where g = k/S is the infoset's gain) on R/sparse in place of the quarter, C 0.3,
            0.5 and 0.7, on the 192 mixed games at 5,000 iterations: half A picks C.

sets        The chosen gain (GAIN, C 0.3: 0.13 times R/sparse on half A, 0.16 for the quarter)
            on the 14 hard games (100,000), E11's 69 stalled games (50,000) and the six big
            games; E12's trend restart (`/trend`, a third restart candidate: the iterate's
            drift extrapolated until a sequence reaches zero, taken when it is no worse than
            the last restart) with the quarter on the same three sets and the 192 mixed
            games, and with R/sparse on the 192.

gainfresh   GAIN on the 18 fresh big games (E14's six and FRESH2) at their budgets: the
            test E12 to E14's rules were never designed against, before it replaces the
            switch as the default.

    LAB=path/to/lab python experiments/e15.py fresh2|gainscreen|sets|gainfresh

Results go to results/e15-*.csv; runs already there are skipped. Part 1 of E15 (pokesim's
e10) is experiments/e15_e10.py.
"""

import os
import queue
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e12  # noqa: E402
import e14  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
# game: (budget, millions of nodes); budgets by size as E14's fresh games
FRESH2 = {
    "goofspiel:6:payoff=points": (5000, 2.67),
    "goofspiel:6:info=winners:payoff=points": (5000, 2.67),
    "leduc:ranks=5:rounds=3": (10_000, 1.95),
    "leduc:ranks=8:suits=3": (20_000, 0.92),
    "leduc:ranks=6:suits=4": (20_000, 0.92),
    "leduc:ranks=11": (20_000, 0.70),
    "leduc:ranks=11+skew:1": (20_000, 0.70),
    "leduc:ranks=10:independent=1": (50_000, 0.61),
    "leduc:ranks=10:table=7": (50_000, 0.52),
    "leduc:ranks=9+mistake:10:0.5": (50_000, 0.45),
    "liars-dice:dice=1-2:sides=4": (50_000, 0.33),
    "duel:seed=201:stages=4": (50_000, 0.29),
}
FRESH2_RULES = [e12.CHOSEN, e14.QUARTER, e12.CHOSEN + "/switch:0.25:3"]
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
GAIN_SCREEN = [f"pdcfr+/gain:10:{c}{T}" for c in (0.3, 0.5, 0.7)]


GAIN = f"pdcfr+/gain:10:0.3{T}"  # half A: 0.13 times R/sparse (0.5: 0.21, 0.7: 1.07; the quarter 0.16)
Q_TREND = f"{e14.QUARTER}/trend"
R_TREND = f"{e12.CHOSEN}/trend"


def sets():
    import e11
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, [Q_TREND, R_TREND], 5000, RESULTS / "e15-mixed.csv", e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)
    rules = [GAIN, Q_TREND]
    e12.lab(e12.HARD, rules, 100_000, RESULTS / "e15-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    e12.lab(e11.stuck_games(), rules, 50_000, RESULTS / "e15-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)
    e12.big(rules, "e15-big")


def gainscreen():
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, GAIN_SCREEN, 5000, RESULTS / "e15-mixed.csv", e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)


def queued(games, rules, name):
    """Each (game, rule) on its own, JOBS at a time, longest first; merged into
    results/NAME.csv and NAME-events.csv"""
    runs = sorted(((g, r) for g in games for r in rules), key=lambda gr: -games[gr[0]][0] * games[gr[0]][1])
    parts = RESULTS / f"{name}-parts"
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
            e12.lab([game], [rule], games[game][0], parts / f"{i}.csv", 1, events=parts / f"{i}-events.csv")
            print(f"  {game} {rule}: done", flush=True)
    threads = [threading.Thread(target=worker) for _ in range(int(e5.JOBS))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for out, suffix in [(f"{name}.csv", ".csv"), (f"{name}-events.csv", "-events.csv")]:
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
    if part == "fresh2":
        queued(FRESH2, FRESH2_RULES, "e15-fresh2")
    elif part == "gainscreen":
        gainscreen()
    elif part == "sets":
        sets()
    elif part == "gainfresh":
        queued({**e14.FRESH, **FRESH2}, [GAIN], "e15-gainfresh")
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
