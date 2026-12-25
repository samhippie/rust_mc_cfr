"""Topic 63: builds examples/t63_places.rs in a copy of the source of 75e4b82 (the pinned program's) with results/t63-places.patch, both in HOME/places

    python experiments/t63_build.py          -> HOME/bin/t63_places.exe, never written over
"""

import os
import shutil
import subprocess
import sys
import time

import t63_lib as T

if __name__ == "__main__":
    T.settle()
    env = dict(os.environ, CARGO_TARGET_DIR=str(T.HOME / "target"))
    for what in (["--lib"], ["--example", "t63_places"]):
        with T.lock():
            start = time.time()
            subprocess.run(["cargo", "build", "--release", "--offline", "-j", "1", *what], cwd=T.HOME / "places", env=env, check=True, creationflags=0x40)
            print(what, f"{time.time() - start:.0f} s", flush=True)
        time.sleep(3)
    out = T.HOME / "bin" / (sys.argv[1] if len(sys.argv) > 1 else "t63_places.exe")
    assert not out.exists(), out
    out.parent.mkdir(exist_ok=True)
    shutil.copy2(T.HOME / "target/release/examples/t63_places.exe", out)
