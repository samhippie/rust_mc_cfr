"""Topic 63, after A2: the same built settled game (no other size) in the instrumented program, place by place, beside the two duels. A look after the fact, no line

    python experiments/t63_why_built.py       -> results/t63-why-built.csv

For the infosets the solution reaches, by stage: the last visit at which the solution's move wasn't played for sure, in traversals and in nodes (geometric means over
infosets and seeds, at 1e8 nodes). Checks that every instrumented run gives the pinned program's NashConv digit by digit.
"""

import csv
import math

import t63_lib as T
from t63_built import name_of
from t63_places import EXE, PLAIN, RUNS, SOLUTIONS, slug
import subprocess

WAYS = (("one", T.OS), ("every", T.ES))


def solve(game):
    out = SOLUTIONS / f"{slug(game)}.f64"
    if not out.exists():
        print(subprocess.run([str(EXE), "solve", game, str(out)], check=True, capture_output=True, text=True, creationflags=0x40).stdout.strip())
    return out


def run(job):
    game, way, est, seed = job
    out = RUNS / f"{slug(game)}-{way}-{seed}"
    if not out.with_name(out.name + ".groups.csv").exists():
        subprocess.run([str(EXE), "run", game, est, str(seed), str(solve(game)), str(out)], check=True, creationflags=0x40, stdout=subprocess.DEVNULL)
    mine = {int(r["nodes"]): float(r["average"]) for r in csv.DictReader(open(f"{out}.curve.csv", newline=""))}
    theirs = [r for r in T.run(game, est, seed, first=10**4, folder="built-runs", points=4) if int(r["touches"]) in mine]
    assert len(theirs) > 10 and all(mine[int(r["touches"])] == float(r["nash_conv"]) for r in theirs), job


def main():
    settled = name_of("settled3")
    T.in_parts([(settled, w, e, s) for s in T.SEEDS for w, e in WAYS], run)
    print("the 8 instrumented runs give the pinned program's NashConv")
    rows = []
    for g in PLAIN + [settled]:
        name = "settled3" if g == settled else g
        for stage in ("0", "1", "2"):
            row = dict(game=name, stage=int(stage) + 1)
            for way, _ in WAYS:
                logs, visits = [], []
                for s in T.SEEDS:
                    per = 1e8 / int(list(csv.DictReader(open(RUNS / f"{slug(g)}-{way}-{s}.curve.csv")))[-1]["traversals"])
                    mine = [r for r in csv.DictReader(open(RUNS / f"{slug(g)}-{way}-{s}.places.csv")) if r["budget"] == "100000000" and r["stage"] == stage and float(r["own"]) > 0 and float(r["others"]) > 0]
                    logs += [math.log(max(1.0, float(r["last_wrong"]))) for r in mine]
                    visits += [float(r["learn_n"]) * per / 1e8 for r in mine]
                row.update({"infosets": len(mine), f"traversals_{way}": math.exp(sum(logs) / len(logs)), f"nodes_{way}": per * math.exp(sum(logs) / len(logs)), f"learning_visits_a_traversal_{way}": sum(visits) / len(visits), f"nodes_a_traversal_{way}": per})
            rows.append(row)
            print(f"{name:13} stage {row['stage']}, {row['infosets']:2} infosets: last wrong play after {row['traversals_one']:9.3g} / {row['traversals_every']:9.3g} traversals = {row['nodes_one']:8.2g} / {row['nodes_every']:8.2g} nodes, "
                  f"{row['nodes_one'] / row['nodes_every']:5.1f} times; learning visits a traversal {row['learning_visits_a_traversal_one']:.3f} / {row['learning_visits_a_traversal_every']:.3f}; nodes a traversal {row['nodes_a_traversal_one']:.1f} / {row['nodes_a_traversal_every']:.1f}")
    with open(T.RESULTS / "t63-why-built.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    T.settle()
    main()
