"""Follow-up F26 of batch 14, topic 98's games: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b14/bin/98/bin, by b14_run.py. Prints no result

    python b14_learn98.py STEM JOB        t69_learn.py's `train`; the job is b14_core.py's `job_98`

Beside it lie the three trainer files of t71/bin that topic 98 used, as they are. Changed in this process: `eased` in t45_learn.py, through which topic 98 looked for STOP, too. With `fall` and `alpha_end` the pull changes in one step instead of sliding.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path(__file__).resolve().parent
HOME = BIN.parents[2]                                                       # b14
import t69_learn as T                                                       # sets idle priority, one thread and one logical processor (T51_CORE)

assert os.path.normcase(os.path.dirname(os.path.abspath(T.__file__))) == os.path.normcase(str(BIN))
smooth = T.N.eased


def stepped(o, t):
    """The trainer calls it at the beginning of every pass. The pull and the share in pass t: `alpha` up to pass `fall` - 1, `alpha_end` from pass `fall` on, the share as it was"""
    if (HOME / "STOP").exists():
        print(f"STOP is there: ended before pass {t}", flush=True)
        sys.exit(3)                                                         # the files are written after the last pass
    if not o["fall"]:
        return smooth(o, t)
    assert o["share_end"] == o["share"]
    return o["alpha"] if t < o["fall"] else o["alpha_end"], o["share"]


T.N.eased = stepped


def train(stem, text):
    job = json.loads(text)
    T.train(stem, job["game"], ",".join(map(str, job["seeds"])), job["passes"], job["variant"], 0)
    m = json.load(open(stem + ".json")) | {k: job[k] for k in ("arm", "step", "rival", "differs")}
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and HOME.name == "b14", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
