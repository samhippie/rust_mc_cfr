"""Follow-up F32 of batch 15, topic 101's Loud taken apart: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b15-f32/bin/96/bin, by b15_f32_run.py. Prints no result

    python b15_f32_learn.py STEM JOB        t101_learn.py's `train` with its Loud's one factor split in two: at the run's winning places the gain's sums count `loud_gain` times and the pull `loud_pull` times

Beside it lie topic 101's pinned files as they are. Everything t101_learn.py changes in topic 96's trainer stays: payoffs by seed, the log of the steps, STOP (looked for in b15-f32 from there), no error worked out.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t101_learn as B
import torch

N, L, HOME = B.N, B.L, B.HOME
TIMES = dict(gain=None, pull=None)                                          # runs x places
ready = B.ready


def prepared(job):
    """t101_learn.py's `ready` without its own loudness, and the two tables"""
    assert job["loud"] is None and job["four"] == "FewRandom"
    ready(job)
    for k in TIMES:
        TIMES[k] = torch.ones(len(job["seeds"]), B.K.PLACES, dtype=torch.float64)
        for r, places in enumerate(B.winning(job)):
            TIMES[k][r, places] = float(job[f"loud_{k}"])


def loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
    """t101_learn.py's `loss_of`, line by line, but for the two tables instead of one"""
    assert turned is None and brake is None
    up, down, visits, returns = batch
    gains, pulls = (TIMES[k].to(visits.dtype).gather(1, B.NOW["at"]) for k in ("gain", "pull"))
    slots = gains.repeat_interleave(game.legal.shape[2], 1)
    logits, values = model()
    logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
    ratio = (logp - old).exp().flatten(1)
    n = visits.sum(1)
    gain = (ratio.clamp_max(1 + L.CLIP) * (slots * up) + ratio.clamp_min(1 - L.CLIP) * (slots * down)).sum(1) / n
    pull = (pulls * visits * (logp.exp() * (logp - toward)).sum(2)).sum(1) / n
    error = (visits * values * values - 2 * returns * values).sum(1) / n
    return (alpha * pull - gain) / spread + L.VALUE * error


B.ready, N.loss_of = prepared, loss_of


def train(stem, text):
    job = json.loads(text)
    B.train(stem, text)
    for s in job["seeds"]:                                                  # `loud` was one number for both; here it says nothing
        m = json.load(open(f"{stem}-{s}.json")) | dict(loud=None, loud_gain=job["loud_gain"], loud_pull=job["loud_pull"])
        B.put(f"{stem}-{s}.json", json.dumps(m))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and HOME.name == "b15-f32" and os.path.samefile(B.BIN, os.path.dirname(os.path.abspath(__file__))), __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
