"""T56: the runs. Finished pieces are kept, so it can go on after a stop.
    th56_go.py trial|test GROUP[,GROUP...]       lines -> F:/claude-hdd-scratch/theory/T56/runs-KIND.txt
A line: group, family, game, nodes, then what th56_run.rs prints. Today's call also gets the fresh sampled best answers."""
import subprocess
import sys

import th56_games as X

SEED = {"trial": 1_119_020, "test": 1_117_000}
ARMS = ("today", "ci", "es")
LOOKS, RUNS = "0.1,0.3,1,3,10,30", 3             # large and huge trees: also 0.01 and 0.03, without a line


def main(kind, groups):
    out = X.HOME / f"runs-{kind}.txt"
    done = {(x.split()[2], x.split()[4]) for x in open(out)} if out.exists() else set()
    for i, g in enumerate(X.games(kind)):
        if g["group"] not in groups:
            continue
        huge = g["group"] == "huge"
        for arm in ARMS[:1] if huge else ARMS:
            if (g["name"], arm) in done:
                continue
            a = [str(X.HOME / "bin/run.exe"), str(X.path(g["name"])), arm, ("0.01,0.03," if g["group"] in ("large", "huge") else "") + LOOKS, str(SEED[kind] + 3 * i), str(1 if huge else RUNS)]
            r = subprocess.run(a + ([] if arm == "today" else ["quick"]), capture_output=True, text=True, creationflags=0x4000)
            if r.returncode:
                sys.exit(f"{g['name']} {arm}: {r.stderr}")
            with open(out, "a") as f:
                f.writelines(f"{g['group']} {g['family']} {g['name']} {g['nodes']} {x}\n" for x in r.stdout.splitlines())
        print(g["name"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","))
