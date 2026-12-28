"""Follow-up F29 of batch 15: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b15-f29/bin/T/bin, by b15_f29_run.py. Prints no result

    python b15_f29_learn.py STEM JOB        as t103_learn.py, which lies beside it with its files; the job is b15_f29_core.py's `job`. STOP is looked for in b15-f29
"""

import sys
import time

sys.dont_write_bytecode = True
import t103_learn as Q

B, A, G, C = Q.B, Q.A, Q.G, Q.C

if __name__ == "__main__":
    assert len(sys.argv) == 3 and C.HOME.name == "b15-f29", __doc__
    B.train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
