"""Follow-up F16 of batch 11: the teaching of a value, for b11_f16_run.py            (C:/Users/Sam/.venvs/t29-torch, no numpy)

    python b11_f16_value.py teach JOB       topic 81's own teaching (t81_value.teach), unchanged

If the job's header says `twice`, every lesson is learned twice: by the state's number z as seat 1 sees it, and by z + half as seat 2 sees it (Goofspiel, where both seats move next). The games, the states they learn from and the
minibatches are drawn as before; only the list of lessons is written down a second time.
"""

import sys

sys.dont_write_bytecode = True
import t81_value as V

import torch


def teach(job):
    if V.K.opened(job)[0].get("twice"):
        plain = V.played

        def both(state, *rest):
            game, z, v, u = plain(state, *rest)
            return torch.cat([game, game]), torch.cat([z, z + both.half]), torch.cat([v, v]), torch.cat([u, u])
        both.half = V.K.opened(job)[1]["inputs"][1][0] // 2
        V.played = both
    V.teach(job)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "teach":
        sys.exit(__doc__)
    teach(sys.argv[2])
