"""Follow-up F28 of batch 14, topic 96's thin poker: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b14/bin/96/bin, by b14_run28.py. Prints no result

    python b14_learn96.py STEM JOB        t96_learn.py's `train`; the job is b14_core28.py's `job`

Beside it lie topic 96's pinned files as they are. Changed in this process, all in t45_learn.py (t96_trainer.py): `eased`, called once a pass, looks for STOP; and if the job names silent places,
  touched   notes which places the minibatch has
  loss_of   is given logits that are constants at the silent places. The loss is the pinned one with the same numbers in it, the same divisor and the same part for the value; but gain and pull hand no gradient to the logits there
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path(__file__).resolve().parent
HOME = BIN.parents[2]                                                       # b14
import t96_core as K
K.HOME = BIN.parent                                                         # t96_learn.py takes the trainer from HOME/bin and makes sure of it
import t96_learn as T
import torch

N = T.N
usual, dealt, eased = N.loss_of, N.touched, N.eased
NOW = dict(silent=None, at=None)                                            # by place: is it silent (None: no such thing); the places of the minibatch at work, runs x places


def look(o, t):
    if (HOME / "STOP").exists():
        print(f"STOP is there: ended before pass {t}", flush=True)
        sys.exit(3)                                                         # the files are written after the last pass
    return eased(o, t)


def touched(game, *rest):
    assert NOW["silent"] is None or len(NOW["silent"]) == game.NI
    for minibatch in dealt(game, *rest):
        NOW["at"] = minibatch[0]
        yield minibatch


def loss_of(game, model, *rest):
    if NOW["silent"] is None:
        return usual(game, model, *rest)

    def held():
        logits, values = model()
        return torch.where(NOW["silent"][NOW["at"]][:, :, None], logits.detach(), logits), values
    return usual(game, held, *rest)


N.eased, N.touched, N.loss_of = look, touched, loss_of


def silent(job):
    """None: no such thing; "outside": the places with a raise that aren't in the tenth; or a list"""
    if job["silent"] is None:
        return None
    m = json.load(open(job["marks"]))
    some = sorted(set(m["raise"]) - set(m["tenth"])) if job["silent"] == "outside" else job["silent"]
    return torch.zeros(K.PLACES, dtype=torch.bool).index_fill_(0, torch.tensor(some, dtype=torch.long), True)


def learn(job):
    """Every run and every test that trains goes through here or `train`"""
    NOW.update(silent=silent(job), at=None)
    return T.learn(job)


def train(stem, text):
    job = json.loads(text)
    for path in (job["game"], job["marks"]):
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == job["sha"][os.path.basename(path)], f"{path} has changed"
    NOW.update(silent=silent(job), at=None)
    T.train(stem, text)
    m = json.load(open(stem + ".json")) | {k: job[k] for k in ("step", "rival", "differs")} | dict(silent=None if NOW["silent"] is None else int(NOW["silent"].sum()))
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and HOME.name == "b14", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
