"""Follow-up F17 of batch 12: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b12-f17/bin, by b12_f17_runs.py. Prints no result

    python b12_f17_learn.py exact BET                exact play (exact/*.f64, t64_games.py) -> .pt, as the trainer reads it (t64_learn.exact)
    python b12_f17_learn.py train STEM JOB           JOB in JSON: bet, variant, keep, save, start (a trunk's stem or null), start_pass
    python b12_f17_learn.py finite STEM ...          prints how many of these parts have a number that isn't finite, in their policies, weights, memories, readings or step lengths

After t84_learn.py. New is only `start_pass`: the start is the trunk's latest weights after that pass, and the policy at pass 0 has to be the one the trunk kept after it. The largest difference is written down, and one over 1e-12 ends the run.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import b12_f17_core as K
BIN = str(K.HOME / "bin").replace("\\", "/")
sys.path.insert(0, BIN)
os.environ.setdefault("T51_CORE", "22")
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (K, V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__


def exact(bet):
    game, out = L.Game(str(K.game(bet))), str(K.exact(bet))
    p = torch.frombuffer(bytearray(K.exact(bet).with_suffix(".f64").read_bytes()), dtype=torch.float64).view(game.NI, game.A).clone()
    assert not p[~game.legal].any() and (p.sum(1) - 1).abs().max() < 1e-9 and game.nash_conv(p) < 1e-4
    torch.save(dict(game=H.name_of(str(K.game(bet))), marks=V.MARKS, policies=p.expand(len(V.MARKS), -1, -1), mixed=N.mixed_infosets(game, p)), out + ".tmp")
    os.replace(out + ".tmp", out)


def weights_after(stem, t):
    """A trunk's latest weights after pass t"""
    return torch.load(f"{stem}.pt")["at"][t]["weights"]


def start_off(first, stem, t):
    """Largest difference between the policies `first` (runs x places x moves) and those the trunk kept after pass t; over 1e-12 it isn't the same start"""
    theirs = V.policies(str(stem))
    off = max((first[r] - theirs["net", s, t]).abs().max().item() for r, s in enumerate(K.SEEDS))
    if not off <= 1e-12:
        raise ValueError(f"the start is off by {off:.1e}")
    return off


def train(stem, job):
    job = json.loads(job)
    path, seeds, begin, at = str(K.game(job["bet"])), list(K.SEEDS), job["start"], job["start_pass"]
    game, (policies, mixed) = L.Game(path), V.read_exact(str(K.exact(job["bet"])), H.name_of(path))
    label, o = N.options(job["variant"])
    keep, kept_avg, seen, last, saved, lengths = {}, {}, {}, {}, {}, []
    start = weights_after(begin, at) if begin else None
    clock = time.process_time()
    rows, _ = N.learn(game, seeds, K.PASSES, o, policies, mixed, keep, kept_avg, start=start, end=last, keep_at=job["keep"], kept_seen=seen, lengths=lengths, save_at=job["save"], saved=saved)
    took = time.process_time() - clock
    off = start_off(keep[0], begin, at) if begin else None
    index, data = [], []
    for who, x in (("net", keep), ("avg", kept_avg)):
        for t, p in x.items():
            for r, s in enumerate(seeds):
                index.append([who, s, t]); data.append(p[r])
    V.write(stem + ".f64", torch.stack(data))
    V.write(stem + "-seen.i64", torch.stack(list(seen.values())))           # eight bytes a number, as doubles have
    torch.save(dict(weights=last["weights"], avg=last["avg"], at=saved), stem + ".pt")
    with open(stem + ".steps.csv", "w") as f:
        f.write("pass,seed,rms,mean_abs\n" + "".join(f"{t},{s},{a:.17g},{b:.17g}\n" for t, s, a, b in lengths))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=H.name_of(path), variant=job["variant"], settings=o, passes=K.PASSES, infosets=game.NI, actions=game.A, index=index, start=begin, start_pass=at, start_off=off, seconds=took), f)
    with open(stem + ".tmp", "w") as f:
        f.write(N.COLUMNS.replace(",seconds", ",average,seconds") + "\n")
        for r in rows:
            f.write(f"{H.name_of(path)},{label},{K.PASSES}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + f",{took / len(seeds):.2f}\n")
    os.replace(stem + ".tmp", stem + ".csv")


def finite(*stems):
    bad = []
    for stem in stems:
        w = torch.load(stem + ".pt")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k] or ()] + list(V.policies(stem).values())      # a trunk has no average yet after pass 100
        ok = all(torch.isfinite(x).all() for x in tensors)
        for end, first in ((".csv", 2), (".steps.csv", 0)):                 # the readings begin with the game's and the variant's names
            with open(stem + end) as f:
                next(f)
                ok = ok and all(x == "" or torch.isfinite(torch.tensor(float(x))) for line in f for x in line.strip().split(",")[first:])
        if not ok:
            bad.append(os.path.basename(stem))
    print(f"not finite: {len(bad)} of {len(stems)}" + "".join(f" {x}" for x in bad))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=exact, train=train, finite=finite)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
