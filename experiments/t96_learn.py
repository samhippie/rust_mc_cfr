"""Topic 96: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t96/bin, by t96_runs.py. Prints no result

    python t96_learn.py train STEM JOB        JOB as t96_core.job makes it

Beside it in bin lie topic 64's t29, t46 and t51_learn.py as they are and t96_trainer.py as t45_learn.py.

A PART, both seeds side by side; kept passes are 0, 50, ... 300 of its own phase, pass 0 is the start (in phase 2 the turn, with phase 1's last weights):
  .f64        play, doubles, (kept pass and seed as in `index`) x places x moves
  -seen.i64   visits so far in the usual games, kept passes x seeds x places
  -tries.i16  only with forced tries: how many every place got in each pass, 300 passes x seeds x places
  -push.f64   the same arms: the sum so far of the tries' credits, kept passes x seeds x places
  .pt         {"at": {pass: {"weights": one tensor a parameter, the seed first}}}
  .json       settings, index and so on; `start_off`: largest difference between the play at pass 0 and phase 1's last one, which has to be 0
  .csv        the trainer's readings, written last. There is no exact play here: it gets even play in its place, so the columns that compare with it mean nothing
"""

import ctypes
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t96_core as K
BIN = str(K.HOME / "bin").replace("\\", "/")
sys.path.insert(0, BIN)
os.environ.setdefault("T51_CORE", str(K.C.CORE))
import t51_learn as V                                                       # sets idle priority, one thread and one logical processor (T51_CORE)
import torch

N, H, L = V.N, V.H, V.L
for m in (K, V, N, H, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(BIN)), m.__file__


def write(path, x):
    x = x.contiguous()
    with open(path, "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), x.element_size() * x.numel()))


def slots(job):
    """The slots that get forced tries, or None"""
    return [i * K.MOVES + K.RAISE for i in json.load(open(job["marks"]))["tries"]] if job["forced"] else None


def learn(job, **more):
    """Every run and every test that trains goes through here -> the game, the settings, what was kept, the readings, core-seconds"""
    game, (_, o) = L.Game(job["game"]), N.options(job["variant"])
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    start = torch.load(job["start"] + ".pt")["at"][K.PASSES if "start_pass" not in job else job["start_pass"]]["weights"] if job["start"] else None
    kept = dict(keep={}, kept_seen={}, kept_weights={}) | (dict(kept_tries={}, kept_push={}) if job["forced"] else {})
    clock = time.process_time()
    rows, _ = N.learn(game, job["seeds"], job["passes"], o, {t: even for t in range(1, job["passes"] + 1)}, torch.zeros(game.NI, dtype=torch.bool), start=start, keep_at=job["keep"], forced=slots(job), **kept, **more)
    assert L.LAMBDA == 0.95
    return game, o, kept, rows, time.process_time() - clock


def train(stem, text):
    job = json.loads(text)
    game, o, kept, rows, took = learn(job)
    index = [["net", s, t] for t in kept["keep"] for s in job["seeds"]]
    assert list(kept["keep"]) == job["keep"] == list(kept["kept_seen"]) == list(kept["kept_weights"])
    off = None
    if job["start"]:
        before = V.policies(job["start"])
        off = max((kept["keep"][0][r] - before["net", s, job.get("start_pass", K.PASSES)]).abs().max().item() for r, s in enumerate(job["seeds"]))
        assert off == 0, f"the start is off by {off:.1e}"
    write(stem + ".f64", torch.stack(list(kept["keep"].values())))
    write(stem + "-seen.i64", torch.stack(list(kept["kept_seen"].values())))
    m = dict(game=H.name_of(job["game"]), file=job["game"], arm=job["arm"], variant=job["variant"], settings=o, **{"lambda": L.LAMBDA}, passes=job["passes"], infosets=game.NI, actions=game.A, seeds=job["seeds"], start=job["start"], start_off=off, index=index, seconds=took)
    if job["forced"]:
        tries = torch.stack(list(kept["kept_tries"].values()))
        assert list(kept["kept_tries"]) == list(range(1, job["passes"] + 1)) and tries.dtype == torch.int16
        write(stem + "-tries.i16", tries)
        write(stem + "-push.f64", torch.stack(list(kept["kept_push"].values())))
        m["tries_a_pass"] = tries.long().sum(2).tolist()
    torch.save(dict(at={t: dict(weights=w) for t, w in kept["kept_weights"].items()}), stem + ".pt")
    with open(stem + ".json", "w") as f:
        json.dump(m, f)
    with open(stem + ".tmp", "w") as f:
        f.write(N.COLUMNS + "\n")
        for r in rows:
            f.write(f"{m['game']},{job['arm']},{job['passes']}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + f",{took / len(job['seeds']):.2f}\n")
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    assert sys.argv[1] == "train" and len(sys.argv) == 4, __doc__
    train(*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
