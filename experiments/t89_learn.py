"""Topic 89: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t89/bin, by t89_runs.py. Prints no result

    python t89_learn.py train STEM JOB        b12_f18_learn.py's `train`, with the trainer files in t89/bin
"""

import sys
import time

sys.dont_write_bytecode = True
import t89_core                                                              # moves b12_f18_core's HOME, so it has to come first
import b12_f18_learn as R

if __name__ == "__main__":
    assert sys.argv[1] == "train" and len(sys.argv) == 4 and R.BIN.endswith("/t89/bin"), __doc__
    R.train(*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
