"""Topic 101: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t101/bin/96/bin, by t101_runs.py. Prints no result

    python t101_learn.py STEM JOB        t96_learn.py's `train` and STEM-steps.csv; the job is t101_core.py's `job`. Phase 2's two seeds, trained side by side, are then taken apart: STEM-1 and STEM-2

Beside it lie topic 96's pinned files as they are. Changed in this process alone, all in t45_learn.py (t96_trainer.py) and t29_learn.py:
  eased      called once a pass before anything else: looks for STOP, and says that run 0 comes next
  Drawn      called once a run and pass with the games just drawn: it hands out the payoffs of this run's own game file (job `games`). Nothing else in the training reads payoffs
  touched    compares the weights before and after each minibatch's step (the log: it only reads)
  loss_of    Loud alone: the pinned loss written out once more, with the gain's sums and the pull counted `loud` times at the run's winning places; visits (the divisor), spread and the value's loss stay
  nash_conv  gives nan: no error of a new player is worked out here
"""

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path(__file__).resolve().parent
HOME = BIN.parents[2]                                                       # t101
import t96_core as K
K.HOME = BIN.parent                                                         # t96_learn.py takes the trainer from HOME/bin and makes sure of it
import t96_learn as T
import torch

N, L = T.N, T.L
usual_loss, dealt, eased, usual_drawn = N.loss_of, N.touched, N.eased, N.Drawn
NOW = dict(final=None, run=0, loud=None, at=None)                           # by run: payoffs by row (None: the game's own), how many times each place counts (runs x places; None: once); the minibatch's places (runs x places)
LOG = dict(on=False, model=None, t=None, rate=None, steps={})               # by pass its steps: (mean square over the weights, longest single one) by run, as the weights moved


def look(o, t):
    if (HOME / "STOP").exists():
        print(f"STOP is there: ended before pass {t}", flush=True)
        sys.exit(3)                                                         # the files are written after the last pass
    LOG.update(t=t, rate=o["rate"])
    NOW["run"] = 0
    return eased(o, t)


class Drawn(usual_drawn):
    def __init__(self, game, leaves):
        if NOW["final"] is not None:
            game.final = NOW["final"][NOW["run"]].to(game.final.dtype)
        NOW["run"] += 1
        super().__init__(game, leaves)


def touched(game, *rest):
    for minibatch in dealt(game, *rest):
        NOW["at"] = minibatch[0]
        before = weights() if LOG["on"] else None
        yield minibatch                                                     # the trainer makes the step and then asks for the next one
        if LOG["on"]:
            x = (weights() - before).abs()
            LOG["steps"].setdefault(LOG["t"], []).append((x.square().mean(1), x.max(1).values))


def loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
    if NOW["loud"] is None:
        return usual_loss(game, model, old, toward, spread, alpha, batch, turned, brake)
    assert turned is None and brake is None
    up, down, visits, returns = batch
    times = NOW["loud"].to(visits.dtype).gather(1, NOW["at"])               # runs x places
    slots = times.repeat_interleave(game.legal.shape[2], 1)
    logits, values = model()                                                # from here on L.loss_of line by line
    logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
    ratio = (logp - old).exp().flatten(1)
    n = visits.sum(1)
    gain = (ratio.clamp_max(1 + L.CLIP) * (slots * up) + ratio.clamp_min(1 - L.CLIP) * (slots * down)).sum(1) / n
    pull = (times * visits * (logp.exp() * (logp - toward)).sum(2)).sum(1) / n
    error = (visits * values * values - 2 * returns * values).sum(1) / n
    return (alpha * pull - gain) / spread + L.VALUE * error


class Game(L.Game):
    def nash_conv(self, policy):
        return math.nan


class Network(L.Network):
    def __init__(self, *x):
        super().__init__(*x)
        LOG["model"] = self


def weights():
    """All of them in a row, by run; a copy"""
    return torch.cat([p.detach().flatten(1) for p in LOG["model"].parameters()], 1).double()


L.Game, L.Network = Game, Network
N.eased, N.touched, N.loss_of, N.Drawn = look, touched, loss_of, Drawn


def winning(job):
    """The places at which a raise earns, by seed (t101_core.py's `winning`)"""
    legal, few = json.load(open(job["game"]))["legal"], json.load(open(job["sets"]))[job["bet"]]
    which, others = job["which"]                                           # the few of this name, or all others
    return [[i for i, moves in enumerate(legal) if K.RAISE in moves and (i in some) != others] for s in job["seeds"] for some in [set(few[str(s)][which])]]


def ready(job):
    final = loud = None
    if job["games"]:
        assert len(job["games"]) == len(job["seeds"]) and job["game"] == job["games"][0]
        values = [torch.tensor(json.load(open(f))["value"], dtype=torch.float64) for f in job["games"]]
        final = [torch.cat([v, -v]).float() for v in values]                # as L.Game has them
    if job["loud"] is not None:
        loud = torch.ones(len(job["seeds"]), K.PLACES, dtype=torch.float64)
        for r, places in enumerate(winning(job)):
            loud[r, places] = float(job["loud"])
    NOW.update(final=final, run=0, loud=loud, at=None)
    LOG.update(on=job.get("log", True), model=None, t=None, rate=None, steps={})


def learn(job):
    """Every run and every test that trains goes through here or `train`"""
    ready(job)
    return T.learn(job)


def lengths():
    """{pass: [(root mean square over all weights and the pass's steps, longest single one) by run]}, in units of the rate"""
    out = {}
    for t, steps in LOG["steps"].items():
        squares, longest = (torch.stack(x) for x in zip(*steps))
        assert len(steps) == 32
        out[t] = [(a / LOG["rate"], b / LOG["rate"]) for a, b in zip(squares.mean(0).sqrt().tolist(), longest.max(0).values.tolist())]
    return out


def write_lengths(path, job):
    rows = lengths()
    assert list(rows) == list(range(1, job["passes"] + 1)) and N.options(job["variant"])[1]["end"] == 1      # the rate stays
    put(path, "t,seed,rms,longest\n" + "".join(f"{t},{s},{rms:.6g},{longest:.6g}\n" for t, by in rows.items() for s, (rms, longest) in zip(job["seeds"], by)))


def put(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def apart(stem, job):
    """STEM's files -> STEM-1's and STEM-2's, as if each seed had been trained alone. STEM's go away"""
    m, R = json.load(open(stem + ".json")), len(job["seeds"])
    kept = len(m["index"]) // R
    play, seen = (torch.frombuffer(bytearray(open(stem + e, "rb").read()), dtype=d).view(kept, R, -1) for e, d in ((".f64", torch.float64), ("-seen.i64", torch.int64)))
    saved = torch.load(stem + ".pt")["at"]
    csv = {e: open(stem + e).read().splitlines() for e in ("-steps.csv", ".csv")}
    for r, (s, places) in enumerate(zip(job["seeds"], winning(job))):
        one, game = f"{stem}-{s}", os.path.basename(job["games"][r])[:-5]
        T.write(one + ".f64", play[:, r].clone())
        T.write(one + "-seen.i64", seen[:, r].clone())
        torch.save(dict(at={t: dict(weights=[w[r:r + 1].clone() for w in x["weights"]]) for t, x in saved.items()}), one + ".pt")
        put(one + ".json", json.dumps(m | dict(game=game, file=job["games"][r], seeds=[s], index=[x for x in m["index"] if x[1] == s], bet=job["bet"], sets=job["sets"], loud=job["loud"] or 1, winning=places, beside=[x for x in job["seeds"] if x != s])))
        for e, lines in csv.items():
            at = lines[0].split(",").index("seed")
            rows = [x.split(",") for x in lines[1:]]
            rows = [([game] if e == ".csv" else x[:1]) + x[1:] for x in rows if x[at] == str(s)]
            put(one + e, "\n".join([lines[0], *map(",".join, rows)]) + "\n")
    for e in (".f64", "-seen.i64", ".pt", ".json", "-steps.csv", ".csv"):
        os.remove(stem + e)


def train(stem, text):
    job = json.loads(text)
    for path in {job["game"], *(job["games"] or ()), job["sets"]} - {None}:
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == job["sha"][path], f"{path} has changed"
    ready(job)
    T.train(stem, text)
    write_lengths(stem + "-steps.csv", job)
    if job["games"]:
        apart(stem, job)


if __name__ == "__main__":
    assert len(sys.argv) == 3 and HOME.name == "t101", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
