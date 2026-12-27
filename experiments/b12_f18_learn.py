"""Follow-up F18 of batch 12: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b12-f18/bin, by b12_f18_runs.py. Prints no result

    python b12_f18_learn.py train STEM '{"game": PATH, "exact": PATH, "variant": NAME=SETTINGS, "lambda": 0, "seeds": [...], "passes": ..., "keep": [passes], "save": [passes]}'

Beside it in bin lie topic 84's t29, t45, t46 and t51_learn.py as they are. The only thing changed in them is t29_learn's global LAMBDA, set here from the job before anything is learned. What a part consists of: b12_f18_core.py.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import b12_f18_core as K
BIN = str(K.HOME / "bin").replace("\\", "/")
sys.path.insert(0, BIN)
os.environ.setdefault("T51_CORE", "20")
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (K, V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__


def exact_of(path, game, name):
    """The old game's exact play and its mixed places; at the empty moves 1, and none of them mixed"""
    policies, mixed = V.read_exact(path, name)
    more = game.legal[len(mixed):]
    if len(more):
        assert len(mixed) == K.PLACES and len(more) == K.EMPTY and (more.sum(1) == 1).all() and more[:, 1].all()
        policies, mixed = {t: torch.cat([p, more.double()]) for t, p in policies.items()}, torch.cat([mixed, torch.zeros(len(more), dtype=torch.bool)])
    return policies, mixed


def learn(job, keep, kept_avg, seen, last=None, saved=None):
    """Every run and every test that trains goes through here"""
    game = L.Game(job["game"])
    policies, mixed = exact_of(job["exact"], game, H.name_of(job["game"]))
    label, o = N.options(job["variant"])
    L.LAMBDA = job["lambda"]
    clock = time.process_time()
    rows, _ = N.learn(game, job["seeds"], job["passes"], o, policies, mixed, keep, kept_avg, end=last, keep_at=job["keep"], kept_seen=seen, save_at=job["save"], saved=saved)
    assert L.LAMBDA == job["lambda"]
    return game, label, o, rows, time.process_time() - clock


def train(stem, job):
    job, keep, kept_avg, seen, last, saved = json.loads(job), {}, {}, {}, {}, {}
    seeds = job["seeds"]
    game, label, o, rows, took = learn(job, keep, kept_avg, seen, last, saved)
    index, data = [], []
    for who, x in (("net", keep), ("avg", kept_avg)):
        for t, p in x.items():
            for r, s in enumerate(seeds):
                index.append([who, s, t]); data.append(p[r])
    V.write(stem + ".f64", torch.stack(data))
    V.write(stem + "-seen.i64", torch.stack(list(seen.values())))           # eight bytes a number, as doubles have
    torch.save(dict(weights=last["weights"], avg=last["avg"], at=saved), stem + ".pt")
    name = H.name_of(job["game"])
    with open(stem + ".json", "w") as f:
        json.dump({"game": name, "file": job["game"], "variant": job["variant"], "settings": o, "lambda": L.LAMBDA, "passes": job["passes"], "infosets": game.NI, "actions": game.A, "index": index, "seconds": took}, f)
    with open(stem + ".tmp", "w") as f:
        f.write(N.COLUMNS.replace(",seconds", ",average,seconds") + "\n")
        for r in rows:
            f.write(f"{name},{label},{job['passes']}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + f",{took / len(seeds):.2f}\n")
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    assert sys.argv[1] == "train" and len(sys.argv) == 4, __doc__
    train(*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
