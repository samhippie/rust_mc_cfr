"""Topic 56, step 2: the trainer of step 1 on a small game            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t56_small_learn.py train STEM GAME.json SEEDS ROUNDS SETTINGS EARLY      -> as t56_learn.py train, and the same files. Started by t56_small_runs.py

Every update is t56_learn.Learner's, taken from its pinned copy in HOME/bin; the settings now also name the games a round. New is only one more reading of the last network, kept as well, after round
EARLY (0: none).
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/t56/bin")
import t56_learn as T                                                       # sets idle priority, one thread and the logical processor (T56_CORE)
import ctypes
import torch

assert os.path.normcase(os.path.dirname(os.path.abspath(T.__file__))) == os.path.normcase(os.path.abspath(T.BIN)), T.__file__


def train(stem, path, seeds, rounds, text, early):
    game, o, rounds, early, rows, index, kept = T.L.Game(path), T.options(text), int(rounds), int(early), [], [], []
    uniform = game.nash_conv(game.legal.double() / game.legal.sum(1, keepdim=True))
    for seed in map(int, seeds.split(",")):
        l = T.Learner(game, o, seed)
        rows.append((seed, 0, "uniform", uniform))

        def reading(t, policy, average):
            if t % T.READ and t != early:
                return
            for who, q in (("last", policy), ("avg", None if average is None else l.everywhere(average)[2])):
                if q is None:
                    continue
                rows.append((seed, t, who, game.nash_conv(q)))
                if t % T.KEEP == 0 or t == early and who == "last":
                    index.append([who, seed, t])
                    kept.append(q)
        _, _, spreads = l.train(rounds, reading)
        rows += [(seed, t, "spread", x) for t, x in enumerate(spreads, 1)]
    if kept:
        x = torch.stack(kept).contiguous()
        with open(stem + ".f64", "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=json.load(open(path))["game"], settings=text, rounds=rounds, early=early, infosets=game.NI, actions=game.A, index=index), f)
    with open(stem + ".tmp", "w") as f:
        f.write("seed,t,what,value\n")
        f.writelines(f"{s},{t},{what},{x:.17g}\n" for s, t, what, x in rows)
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(train=train)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
