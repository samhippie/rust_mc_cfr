"""Follow-ups F21 and F22 of batch 13: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b13-f21/bin or b13-f22/bin, by b13_runs.py; which of the two it is, it knows from where it lies. Prints no result

    python b13_learn.py train STEM JOB        t89_part2_learn.py's `train`; the job has `start` (a part's stem or null) and `start_pass` beside

New is only the start: the trainer's own argument `start` gets the latest weights that part had after that pass. The play at pass 0 has to be the one it kept then; the largest difference is written down, and one over 1e-12 ends the run before anything is written.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import b13_core as C
C.use(Path(__file__).resolve().parent.parent.name)                          # moves b12_f18_core's HOME, so it has to come before the trainer
import t89_part2_learn as T

R, L, N, V, torch = T.R, T.L, T.N, T.V, T.torch
assert R.BIN == str(C.HOME / "bin").replace("\\", "/")
plain, OFF = N.learn, {}


def weights_after(stem, t):
    return torch.load(f"{stem}.pt")["at"][t]["weights"]


def start_off(first, job):
    theirs = V.policies(job["start"])
    off = max((first[r] - theirs["net", s, job["start_pass"]]).abs().max().item() for r, s in enumerate(job["seeds"]))
    if not off <= 1e-12:
        raise ValueError(f"the start is off by {off:.1e}")
    return off


def started(job):
    if not job["start"]:
        return plain
    begin = weights_after(job["start"], job["start_pass"])

    def learn(game, seeds, passes, o, policies, mixed, keep, kept_avg, saved=None, **more):
        if saved is not None and 0 in job["save"]:
            saved[0] = dict(weights=[w.clone() for w in begin], avg=None, m=[torch.zeros_like(w) for w in begin], v=[torch.zeros_like(w) for w in begin], steps=0)
        out = plain(game, seeds, passes, o, policies, mixed, keep, kept_avg, start=begin, saved=saved, **more)
        OFF["start_off"] = start_off(keep[0], job)
        return out
    return learn


def learn(job, *rest):
    """As t89_part2_learn.learn. Every run and every test that trains goes through `started`"""
    N.learn = started(job)
    try:
        return T.learn(job, *rest)
    finally:
        N.learn = plain


def train(stem, text):
    job = json.loads(text)
    N.learn = started(job)
    T.train(stem, text)
    m = json.load(open(stem + ".json")) | dict(start=job["start"], start_pass=job["start_pass"], start_off=OFF.get("start_off"))
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert sys.argv[1] == "train" and len(sys.argv) == 4, __doc__
    train(*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
