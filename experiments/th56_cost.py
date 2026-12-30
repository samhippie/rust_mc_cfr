"""T56, looks at costs, without a line. One core, medians of 5.
    th56_cost.py trial|test       -> printed: (1) today's call with and without the sums for the reading, 3 visits, large and huge trees; (2) half prediction in full passes: the reading of the average and of the
last strategy against the exact ones, and the seconds of a pass, of the extra sums, of a reading and of an exact scoring. Large and huge trees, and the first small one of each family"""
import subprocess
import sys
from statistics import median

import th56_games as X

RUN = str(X.HOME / "bin/run.exe")


def call(*a):
    return [x.split() for x in subprocess.run([RUN, *map(str, a)], check=True, capture_output=True, text=True, creationflags=0x4000).stdout.splitlines()]


def main(kind):
    games = X.games(kind)
    big = [g for g in games if g["group"] in ("large", "huge")]
    print("sums for the reading: seconds of the run with them over without, 3 visits")
    for g in big:
        pairs = [(float(call(X.path(g["name"]), "today", 3, X.LOTS[kind] + 70, 1, "quick")[0][-4]), float(call(X.path(g["name"]), "today+bare", 3, X.LOTS[kind] + 70, 1, "quick")[0][-4])) for _ in range(5)]
        print(f"  {g['name']:62} {median(a for a, _ in pairs) / median(b for _, b in pairs):.3f}", flush=True)
    print("full passes, half prediction: pass, error of the average as met, reading off by, error of the last strategy, reading off by | average as the lab keeps it over average as met")
    small = {g["family"]: g for g in reversed(games) if g["group"] == "small"}
    for g in [*small.values(), *big]:
        runs = [call(X.path(g["name"]), "full", "3,10,30,100") for _ in range(5)]
        print(f"  {g['name']} {g['nodes']} nodes, {runs[0][0][8]} moves at places")
        for i, x in enumerate(runs[0]):
            v = [float(y) for y in x[2:7]]
            print(f"    pass {x[1]:>3}: {v[1]:.3e} {abs(v[2] / v[1] - 1):.0e} | {v[3]:.3e} {abs(v[4] / v[3] - 1) if v[3] > 0 else 0:.0e} | {v[0] / v[1]:.2f}")
        s = [median(float(r[-1][k]) for r in runs) * 1000 for k in range(9, 14)]
        print(f"    milliseconds: a pass {s[0]:.3f}, the extra sums {s[1]:.4f}, reading the average {s[2]:.4f}, the last strategy {s[3]:.4f}, an exact scoring of one strategy {s[4]:.3f}. Both readings and the sums over one pass {(s[1] + s[2] + s[3]) / s[0]:.1%}, two exact scorings over one pass {2 * s[4] / s[0]:.0%}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
