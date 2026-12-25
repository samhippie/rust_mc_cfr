"""Topic 63, step 2: how much of the error is the added loss, still played in the average (examples/t63_loss.rs in HOME/places) -> results/t63-loss.csv

    python experiments/t63_loss.py build
    python experiments/t63_loss.py run        the three failures with an added loss, both ways, seeds 1 to 4; NashConv is checked against the pinned program's
"""

import csv
import os
import shutil
import subprocess
import sys

import t63_lib as T

EXE = T.HOME / "bin/t63_loss.exe"
FIELDS = "game,estimator,seed,nodes,average,average_without,last,last_without,places,places_over_0.001".split(",")

if __name__ == "__main__":
    T.settle()
    if sys.argv[1:] == ["build"]:
        assert not EXE.exists()
        with T.lock():
            subprocess.run(["cargo", "build", "--release", "--offline", "-j", "1", "--example", "t63_loss"], cwd=T.HOME / "places", env=dict(os.environ, CARGO_TARGET_DIR=str(T.HOME / "target")), check=True, creationflags=0x40)
        shutil.copy2(T.HOME / "target/release/examples/t63_loss.exe", EXE)
    elif sys.argv[1:] == ["run"]:
        rows = []

        def work(j):
            text = subprocess.run([str(EXE), *map(str, j)], check=True, capture_output=True, text=True, creationflags=0x40).stdout
            mine = [dict(zip(FIELDS, x.split(","))) for x in text.split()]
            assert [(int(r["nodes"]), float(r["average"])) for r in mine] == [(int(r["touches"]), float(r["nash_conv"])) for r in T.run(*j)], j
            rows.extend(mine)

        T.in_parts([(g, e, s) for g in T.EIGHT if "mistake" in g for e in (T.OS, T.ES) for s in T.SEEDS], work)
        with open(T.RESULTS / "t63-loss.csv", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        for g in dict.fromkeys(r["game"] for r in rows):
            for b in (6, 7, 8):
                x = {e: [r for r in rows if r["game"] == g and r["estimator"] == e and len(r["nodes"]) == b + 1] for e in (T.OS, T.ES)}
                geo = {(e, k): T.geo(max(float(r[k]), 1e-300) for r in x[e]) for e in x for k in ("average", "average_without", "last", "last_without")}
                print(f"{g:45} 1e{b}  " + "   ".join(f"{k}: {geo[T.OS, k]:.3g} / {geo[T.ES, k]:.3g} = {geo[T.OS, k] / geo[T.ES, k]:.3g}" for k in ("average", "average_without", "last")), " places:", x[T.OS][0]["places"],
                      [int(r["places_over_0.001"]) for r in x[T.OS]], [int(r["places_over_0.001"]) for r in x[T.ES]])
    else:
        sys.exit(__doc__)
