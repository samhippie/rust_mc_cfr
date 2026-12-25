"""Topic 61: the parts that train (C:/Users/Sam/.venvs/t29-torch). Started by t61_runs.py, which says what they are for

    python t61_learn.py exact SEED.f64 GAME.json OUT.pt                             exact play (t61_games.py) in the form in which the trainer and the scorer read it
    python t61_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS    one arm on one game -> STEM.csv (readings; written last), STEM.f64, STEM.json (kept policies: `net` the network or
                                                                                    table itself, `avg` its averaged weights) and with an attacker STEM-foe.f64, .json (its policies, as `foe`)

None of them prints a result. The trainer is t61/bin's: every import of it comes from there, never from this folder. t45_learn.py there is t61_trainer.py here, the other three files are topic 55's.
With T61_LOCK=1 in the environment (t61_runs.py sets it) it takes the lock of processor 20 itself and lets it go for a moment after about every 50 seconds, between two passes: a part with an attacker takes minutes.
The columns of STEM.csv that compare with exact play have, unlike topic 55's, the same solution in every pass. Training doesn't see them.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t61_core as C
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t61/bin"
TURN = C.turn(60) if os.environ.get("T61_LOCK") == "1" else None
if TURN:
    TURN.__enter__()
    HAD, HOLD = time.time(), float(os.environ.get("T61_HOLD", 50))
sys.path.insert(0, BIN)
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__
KEPT = sorted({*range(100, 1001, 100), 460, 480, 960, 980})


def exact(policy, path, out):
    game = L.Game(path)
    p = torch.frombuffer(bytearray(open(policy, "rb").read()), dtype=torch.float64).view(game.NI, game.A)
    assert not p[~game.legal].any() and (p.sum(1) - 1).abs().max() < 1e-9 and game.nash_conv(p) < 1e-4
    torch.save(dict(game=H.name_of(path), marks=V.MARKS, policies=torch.stack([p] * len(V.MARKS)), mixed=N.mixed_infosets(game, p)), out + ".tmp")
    os.replace(out + ".tmp", out)


def train(stem, path, exact_path, seeds, passes, variant):
    """t51_learn.train, which writes what topic 55's parts have, with KEPT instead of every 100th pass, and the attacker's policies"""
    learn, write, eased, foes = N.learn, V.write, N.eased, {}

    def between(o, t):                                                      # the trainer calls it once at the beginning of every pass
        global TURN, HAD
        if TURN and time.time() - HAD > HOLD:
            TURN.__exit__(None, None, None)
            TURN = C.turn(0)
            TURN.__enter__()
            HAD = time.time()
        return eased(o, t)

    def both(where, x):                                                     # STEM.f64 is written before STEM.csv, and that one last: the attacker's file goes in between
        write(where, x)
        if foes and where == stem + ".f64":
            runs = [int(s) for s in seeds.split(",")]
            write(stem + "-foe.f64", torch.stack([p[r] for p in foes.values() for r in range(len(runs))]))
            with open(stem + "-foe.json", "w") as f:
                json.dump(dict(game=H.name_of(path), infosets=x.shape[1], actions=x.shape[2], index=[["foe", s, t] for t in foes for s in runs]), f)

    N.learn = lambda *a, **k: learn(*a, **k, keep_at=[t for t in KEPT if t <= int(passes)], kept_foe=foes)
    V.write, N.eased = both, between
    try:
        V.train(stem, path, exact_path, seeds, passes, variant)
    finally:
        N.learn, V.write, N.eased = learn, write, eased


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=exact, train=train)[what](*rest)
    if TURN:
        TURN.__exit__(None, None, None)
    print(f"cpu {time.process_time():.2f}")
