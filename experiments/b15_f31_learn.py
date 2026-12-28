"""Follow-up F31 of batch 15: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copies in b15-f31/bin/98/bin and b15-f31/bin/thin/bin, by b15_f31_run.py. Prints no result

    python b15_f31_learn.py STEM JOB        the `train` of the rivals' own program beside it (98: t69_learn.py, thin: b11_f14_learn.py); the job is b15_f31_core.py's

The arms are settings the trainers have had all along. Changed in this process alone:
  eased        called once at the beginning of every pass: looks for STOP
  nash_conv    gives nan: no error of a new player is worked out here. Nothing in the training reads one
  read_exact   (thin) even play instead of exact play: only readings compare with it, and they are not wanted
"""

import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path(__file__).resolve().parent
FAMILY, HOME = BIN.parent.name, BIN.parents[2]                              # 98 or thin, b15-f31
if FAMILY == "98":
    import t69_learn as T                                                   # sets idle priority, one thread and one logical processor (T51_CORE)
else:
    import b11_f14_core as C14
    C14.C.HOME, C14.C.BIN = HOME, BIN                                       # t64_learn.py takes its trainer from there and makes sure of it
    import b11_f14_learn as T
import torch

N, L = T.N, T.N.L
assert all(os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(str(BIN)) for m in (T, N, L))
eased, NOW = N.eased, {}


def look(o, t):
    if (HOME / "STOP").exists():
        print(f"STOP is there: ended before pass {t}", flush=True)
        sys.exit(3)                                                         # the files are written after the last pass
    return eased(o, t)


class Game(L.Game):
    def __init__(self, *x):
        super().__init__(*x)
        NOW["game"] = self

    def nash_conv(self, policy):
        return math.nan


def nothing_exact(path, name):
    game = NOW["game"]                                                      # t51_learn.py has just read it
    return dict.fromkeys(T.V.MARKS, game.legal.double() / game.legal.sum(1, keepdim=True)), torch.zeros(game.NI, dtype=torch.bool)


N.eased, L.Game = look, Game
if FAMILY == "thin":
    T.V.read_exact = nothing_exact


def train(stem, text):
    job = json.loads(text)
    seeds = ",".join(map(str, job["seeds"]))
    if FAMILY == "98":
        T.train(stem, job["file"], seeds, job["passes"], job["variant"], 0)
    else:
        T.train(stem, job["file"], None, seeds, job["passes"], job["variant"])
    m = json.load(open(stem + ".json")) | {k: job[k] for k in ("arm", "rival", "differs", "file")}
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and HOME.name == "b15-f31", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
