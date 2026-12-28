"""Follow-ups F25 to F27 of batch 14, game T: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b14/bin/T/bin, by b14_run.py. Prints no result

    python b14_learn.py STEM JOB        t94_learn.py's `train`; the job is b14_core.py's `job_t`

Beside it lie topic 94's pinned files as they are. Changed in this process: `eased` in t94_trainer.py, so that a pull with `fall` and `alpha_end` changes in one step instead of sliding, and where STOP is looked for (b14).
"""

import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path(__file__).resolve().parent
import t94_core as C
C.HOME = C.E.HOME = C.F.HOME = BIN.parent                                   # the old files take the trainer from HOME/bin and make sure of it
import t94_learn as A
C.HOME = BIN.parents[2]                                                     # b14: t94_learn.py's Watch looks for STOP there, once a pass
G, smooth = A.G, A.G.eased


def stepped(o, t):
    """The pull and the share in pass t: `alpha` up to pass `fall` - 1, `alpha_end` from pass `fall` on, the share as it was"""
    if not o["fall"]:
        return smooth(o, t)
    assert o["share_end"] == o["share"]
    return o["alpha"] if t < o["fall"] else o["alpha_end"], o["share"]


G.eased = stepped


def train(stem, text):
    job = json.loads(text)
    A.train(stem, text)
    m = json.load(open(stem + ".json")) | {k: job[k] for k in ("step", "rival", "differs")}
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and C.HOME.name == "b14", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
