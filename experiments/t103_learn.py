"""Topic 103: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t103/bin/T/bin, by t103_run.py. Prints no result

    python t103_learn.py STEM JOB        b14_learn.py's `train`; the job is t103_core.py's `job`

Beside it lie topic 94's pinned files and b14_learn.py as they are. Changed in this process: how many real and empty places a game has, F18's numbers for game T's.
"""

import sys
import time

sys.dont_write_bytecode = True
import b14_learn as B                                                       # moves the HOMEs, so it has to come first; STOP is looked for in t103

A, G, C = B.A, B.G, B.C
C.REAL, C.EMPTY = C.F.PLACES, C.F.EMPTY = 4_880, 7_200                      # topic 94's look for the empty places, and b12_f18_learn.py's for exact play there

if __name__ == "__main__":
    assert len(sys.argv) == 3 and C.HOME.name == "t103", __doc__
    B.train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
