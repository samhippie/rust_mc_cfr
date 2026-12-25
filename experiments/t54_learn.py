"""Topic 54: one cell, all its seeds side by side            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch). Started by t54_runs.py

    python t54_learn.py STEM GAME.json SEEDS PASSES NAME=SETTINGS       -> STEM.f64, STEM.json, STEM.csv (readings; written last, so that it marks a finished cell)

Prints no result. STEM.f64 holds policies as plain doubles, seeds x infosets x actions after every single pass: first the network's, then the averaged weights' from the pass on
in which these begin. STEM.json names the passes of both. The settings are t45_learn.py's.
"""
import ctypes
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import torch
import t45_learn as N                                                       # sets idle priority and one thread

if "T54_CORE" in os.environ:                                                # one logical processor, as in topic 51
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ["T54_CORE"])))


def main(stem, path, seeds, passes, variant):
    seeds, passes = [int(s) for s in seeds.split(",")], int(passes)
    label, o = N.options(variant)
    game = N.L.Game(path)
    _, _, _, exact = N.run(game, alpha=o["alpha"], passes=passes, keep=set(range(1, passes + 1)))       # only for the readings' columns beside the level
    keep, kept_avg, start = {}, {}, time.process_time()
    rows, _ = N.learn(game, seeds, passes, o, exact, N.mixed_infosets(game, exact[passes]), keep, kept_avg, keep_at=range(1, passes + 1))
    sec = (time.process_time() - start) / len(seeds)
    with open(stem + ".f64", "wb") as f:
        for x in (*keep.values(), *kept_avg.values()):
            f.write(ctypes.string_at(x.contiguous().data_ptr(), 8 * x.numel()))
    name = os.path.basename(path)[:-5]
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=name, variant=variant, settings=o, seeds=seeds, infosets=game.NI, actions=game.A, net=list(keep), avg=list(kept_avg)), f)
    with open(stem + ".tmp", "w") as f:
        f.write(N.COLUMNS.replace(",seconds", ",average,seconds") + "\n")
        for r in rows:
            f.write(f"{name},{label},{passes}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + f",{sec:.2f}\n")
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
