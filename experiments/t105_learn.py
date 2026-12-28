"""Topic 105: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t105/bin/T/bin, by t105_run.py. Prints no result

    python t105_learn.py STEM JOB        as t103_learn.py, which lies beside it with its files; the job is t105_core.py's `job`. STOP is looked for in t105

Changed in this process alone:
  t94_trainer   every file that asks for it gets t105_trainer.py, its copy with the sparring games
  nash_conv     gives nan: no error of a player is worked out here. Nothing in the training reads one
  read_exact    even play instead of exact play: only the trainer's readings compare with it, and they are not wanted
"""

import math
import sys
import time

sys.dont_write_bytecode = True
import t105_trainer
assert "t94_trainer" not in sys.modules
sys.modules["t94_trainer"] = t105_trainer                                   # before anything imports it
import t103_learn as Q

B, A, G, C = Q.B, Q.A, Q.G, Q.C
L, V, torch, NOW = A.L, A.V, A.torch, {}
assert G is A.G is B.G is t105_trainer and G.L is L


class Game(L.Game):
    def __init__(self, *x):
        super().__init__(*x)
        NOW["game"] = self

    def nash_conv(self, policy):
        return math.nan


def nothing_exact(path, name):
    """For the real places; b12_f18_learn.py adds the empty ones"""
    game = NOW["game"]                                                      # b12_f18_learn.py has just read it
    return dict.fromkeys(V.MARKS, (game.legal.double() / game.legal.sum(1, keepdim=True))[:C.REAL]), torch.zeros(C.REAL, dtype=torch.bool)


L.Game, V.read_exact = Game, nothing_exact

if __name__ == "__main__":
    assert len(sys.argv) == 3 and C.HOME.name == "t105", __doc__
    B.train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
