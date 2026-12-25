"""Topic 63, step 2: the regrets at the places where one path's error sits, in the dice game with a loss of 100 -> results/t63-look.log (examples/t63_look.rs)

    python experiments/t63_look.py GAME SEED INFOSETS
"""

import os
import shutil
import subprocess
import sys

import t63_lib as T
from t63_places import SOLUTIONS, slug

EXE = T.HOME / "bin/t63_look.exe"

if __name__ == "__main__":
    T.settle()
    game, seed, places = sys.argv[1:]
    with T.lock():
        if not EXE.exists():
            subprocess.run(["cargo", "build", "--release", "--offline", "-q", "-j", "1", "--example", "t63_look"], cwd=T.HOME / "places", env=dict(os.environ, CARGO_TARGET_DIR=str(T.HOME / "target")), check=True, creationflags=0x40)
            shutil.copy2(T.HOME / "target/release/examples/t63_look.exe", EXE)
        for est in (T.OS, T.ES):
            out = subprocess.run([str(EXE), game, est, seed, str(SOLUTIONS / f"{slug(game)}.f64"), places], check=True, capture_output=True, text=True, creationflags=0x40).stdout
            with open(T.RESULTS / "t63-look.log", "a", newline="\n") as f:
                f.write(f"== {game} {est} seed {seed}\n{out}")
            print(f"== {game} {est} seed {seed}\n{out}")
