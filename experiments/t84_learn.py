"""Topic 84: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t84/bin, by t84_runs.py. Prints no result

    python t84_learn.py train STEM '{"bet": ..., "variant": ..., "passes": ..., "start": STEM or null, "keep": [passes], "save": [passes]}'
    python t84_learn.py finite STEM ...        prints how many of these parts have a number that isn't finite, in their policies, weights, memories, readings or step lengths

t84/bin/t45_learn.py is t84_trainer.py here (t51_learn.py imports it by that name); t29, t46 and t51_learn.py are the files of b11-f14/bin. What a part consists of: t84_core.py.
`start` is a trunk's stem: the weights are those of its .pt, and the policy at pass 0 has to be the one it kept after its pass 1,000. The largest difference is written down, and one over 1e-12 ends the run.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t84_core as K
BIN = str(K.HOME / "bin").replace("\\", "/")
sys.path.insert(0, BIN)
os.environ.setdefault("T51_CORE", "22")
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (K, V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__


def weights_of(stem):
    return torch.load(f"{stem}.pt")["weights"]


def train(stem, job):
    job = json.loads(job)
    path, seeds, passes, begin = str(K.game(job["bet"])), list(K.SEEDS), job["passes"], job["start"]
    game, (policies, mixed) = L.Game(path), V.read_exact(str(K.exact(job["bet"])), H.name_of(path))
    label, o = N.options(job["variant"])
    keep, kept_avg, seen, last, saved, lengths = {}, {}, {}, {}, {}, []
    start = weights_of(begin) if begin else None
    clock = time.process_time()
    rows, _ = N.learn(game, seeds, passes, o, policies, mixed, keep, kept_avg, start=start, end=last, keep_at=job["keep"], kept_seen=seen, lengths=lengths, save_at=job["save"], saved=saved)
    took = time.process_time() - clock
    off = None
    if begin and 0 in keep:
        theirs = V.policies(begin)
        off = max((keep[0][r] - theirs["net", s, K.FULL]).abs().max().item() for r, s in enumerate(seeds))
        assert off <= 1e-12, f"the start is off by {off:.1e}"
    index, data = [], []
    for who, x in (("net", keep), ("avg", kept_avg)):
        for t, p in x.items():
            for r, s in enumerate(seeds):
                index.append([who, s, t]); data.append(p[r])
    if data:
        V.write(stem + ".f64", torch.stack(data))
    if seen and o["noise"]:                                                 # eight bytes a number, as doubles have. Without drawn games the trainer counts rounded expected visits of 50,000 games: no use to anybody
        V.write(stem + "-seen.i64", torch.stack(list(seen.values())))
    torch.save(dict(weights=last["weights"], avg=last["avg"], at=saved), stem + ".pt")
    with open(stem + ".steps.csv", "w") as f:
        f.write("pass,seed,rms,mean_abs\n" + "".join(f"{t},{s},{a:.17g},{b:.17g}\n" for t, s, a, b in lengths))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=H.name_of(path), variant=job["variant"], settings=o, passes=passes, infosets=game.NI, actions=game.A, index=index, start=begin, start_off=off, seconds=took), f)
    with open(stem + ".tmp", "w") as f:
        f.write(N.COLUMNS.replace(",seconds", ",average,seconds") + "\n")
        for r in rows:
            f.write(f"{H.name_of(path)},{label},{passes}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + f",{took / len(seeds):.2f}\n")
    os.replace(stem + ".tmp", stem + ".csv")


def finite(*stems):
    bad = []
    for stem in stems:
        w = torch.load(stem + ".pt")
        tensors = [x for k in ("weights", "avg") for x in w[k]] + [x for a in w["at"].values() for k in ("weights", "avg", "m", "v") for x in a[k]] + list(V.policies(stem).values())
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
    dict(train=train, finite=finite)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
