"""Topic 108: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t108/bin/T/bin, by t108_run.py. Prints no result

    python t108_learn.py STEM JOB        as t103_learn.py, which lies beside it with its files and sets the numbers of places; the job is t108_core.py's `job`. STOP is looked for in t108
"""

import sys
import time

sys.dont_write_bytecode = True
import t103_learn as Q

B, A, G, C = Q.B, Q.A, Q.G, Q.C

if __name__ == "__main__":
    assert len(sys.argv) == 3 and C.HOME.name == "t108", __doc__
    B.train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
