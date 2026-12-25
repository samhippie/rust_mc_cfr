"""Topic 63, step 2, amendment 8: where the error of the plain duels sits, with the instrumented copy of the program (results/t63-places.patch, t63_build.py)

    python experiments/t63_places.py solve     UC's answer for the four duels -> HOME/solutions, results/t63-solutions.csv
    python experiments/t63_places.py run       both ways, seeds 1 to 4 -> HOME/places-runs; checks each run's NashConv against the pinned program's, digit by digit
    python experiments/t63_places.py rest      added after seeing `run`: the same with seeds 1 and 2 for the other failures and the variants of step 2,
                                               to read when the last strategy stops changing (solutions -> results/t63-solutions-rest.csv)
"""

import csv
import subprocess
import sys

import t63_lib as T

EXE = T.HOME / "bin/t63_places.exe"
PLAIN = ["duel:seed=39", "duel:seed=73"]
SOLUTIONS, RUNS = T.HOME / "solutions", T.HOME / "places-runs"


def games():
    c = {r["game"]: r["control"] for r in csv.DictReader(open(T.RESULTS / "t63-controls.csv", newline=""))}
    return PLAIN + [c[g] for g in PLAIN]


def rest():
    var = [r["game"] for r in csv.DictReader(open(T.RESULTS / "t63-variants.csv", newline=""))]
    return [g for g in dict.fromkeys(T.EIGHT + var) if g not in PLAIN and g != "signal:seed=600+reveal:0.1"]   # that one has 29,328 infosets: minutes a run


def slug(game):
    return "".join(x if x.isalnum() else "_" for x in game)


def solve(game):
    out = SOLUTIONS / f"{slug(game)}.f64"
    note = out.with_suffix(".txt")
    if not note.exists():
        SOLUTIONS.mkdir(exist_ok=True)
        r = subprocess.run([str(EXE), "solve", game, str(out)], check=True, capture_output=True, text=True, creationflags=0x40)
        note.write_text(r.stdout)
    return note.read_text().strip()


def run(game, est, seed):
    out = RUNS / f"{slug(game)}-{'one' if est == T.OS else 'every'}-{seed}"
    if not out.with_name(out.name + ".groups.csv").exists():
        RUNS.mkdir(exist_ok=True)
        subprocess.run([str(EXE), "run", game, est, str(seed), str(SOLUTIONS / f"{slug(game)}.f64"), str(out)], check=True, creationflags=0x40)
    mine = {int(r["nodes"]): float(r["average"]) for r in csv.DictReader(open(f"{out}.curve.csv", newline=""))}
    for r in T.run(game, est, seed):
        assert mine[int(r["touches"])] == float(r["nash_conv"]), (game, est, seed, r)
    print("same as the pinned program:", game, est, seed, flush=True)


if __name__ == "__main__":
    T.settle()
    if sys.argv[1:] == ["solve"]:
        rows = []
        T.in_parts(games(), lambda g: rows.append(solve(g)))
        print("\n".join(rows))
        (T.RESULTS / "t63-solutions.csv").write_text("game,passes,answer_over_range,last_over_range,kept\n" + "\n".join(rows) + "\n", newline="\n")
    elif sys.argv[1:] == ["run"]:
        T.in_parts([(g, e, s) for g in games() for s in T.SEEDS for e in (T.OS, T.ES)], lambda j: run(*j))
    elif sys.argv[1:] == ["rest"]:
        rows = []
        T.in_parts(rest(), lambda g: rows.append(solve(g)))
        print("\n".join(rows))
        (T.RESULTS / "t63-solutions-rest.csv").write_text("game,passes,answer_over_range,last_over_range,kept\n" + "\n".join(rows) + "\n", newline="\n")
        T.in_parts([(g, e, s) for g in rest() for s in (1, 2) for e in (T.OS, T.ES)], lambda j: run(*j))
    else:
        sys.exit(__doc__)
