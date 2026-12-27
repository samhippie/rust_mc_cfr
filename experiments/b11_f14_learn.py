"""Follow-up F14 of batch 11: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b11-f14/bin, by b11_f14_runs.py

    python b11_f14_learn.py exact EXACT GAME.json                                              t64_learn.py's: exact play as the trainer reads it
    python b11_f14_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS           one arm on one bet size, both seeds side by side
    python b11_f14_learn.py part STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS SCORES.csv      the same, then its scores
    python b11_f14_learn.py finite STEM ...                                                    prints how many of these parts have a number that isn't finite, in their policies, weights or readings

None of them prints a result. t64_learn.py does the work, with b11-f14/bin's trainer (t45_learn.py there is b11_f14_trainer.py here). New is only STEM.pt: the weights after the last pass, latest and averaged.
"""

import os
import sys
import time

sys.dont_write_bytecode = True
import b11_f14_core as K
import t64_learn as T                                                       # takes its trainer from C.BIN, which b11_f14_core has moved, and makes sure of it

torch, V, N = T.torch, T.V, T.N


def train(stem, path, exact_path, seeds, passes, variant):
    learn, last = N.learn, {}
    write = V.write

    def both(where, x):                                                     # called for STEM.f64, before STEM.csv, which marks a finished part
        write(where, x)
        if where.endswith(".f64"):
            torch.save(dict(weights=last["weights"], avg=last["avg"]), stem + ".pt")
    N.learn, V.write = (lambda *a, **k: learn(*a, **k, end=last)), both
    try:
        T.train(stem, path, exact_path, seeds, passes, variant)
    finally:
        N.learn, V.write = learn, write


def part(stem, path, exact_path, seeds, passes, variant, out):
    if not os.path.exists(stem + ".csv"):
        train(stem, path, exact_path, seeds, passes, variant)
    T.score(stem, path, exact_path, out)


def finite(*stems):
    bad = []
    for stem in stems:
        w = torch.load(stem + ".pt")
        ok = all(torch.isfinite(x).all() for k in ("weights", "avg") for x in w[k]) and all(torch.isfinite(p).all() for p in V.policies(stem).values())
        with open(stem + ".csv") as f:
            next(f)
            for line in f:
                ok = ok and all(x == "" or torch.isfinite(torch.tensor(float(x))) for x in line.strip().split(",")[2:])      # after the game's and the variant's names
        if not ok:
            bad.append(os.path.basename(stem))
    print(f"not finite: {len(bad)} of {len(stems)}" + "".join(f" {x}" for x in bad))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=T.exact, train=train, part=part, finite=finite)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
