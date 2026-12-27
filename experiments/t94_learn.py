"""Topic 94: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t94/bin, by t94_runs.py. Prints no result

    python t94_learn.py train STEM JOB        t89_part2_learn.py's `train`, with t94_trainer.py; the job is t94_core.py's `job`
    python t94_learn.py exact FOLDER BET      exact play (FOLDER/exact, .f64 of t89_part2_games.py) -> .pt, as the trainer reads it

`advantages` is t29_learn's with the coin in it, and topic 89's `twice` calls it as it called the old one: once for the moves' credit, once for the value's aim, both with the tosses the trainer gave this pass's games. Every run goes through it, those without a coin with tosses of 0.
Once a pass, after the ordinary rounds, `Watch` is called: it ends the program with code 3 if HOME/STOP is there (nothing is written then), and lets F23's `More` do V's extra rounds. What a part consists of: t94_core.py.
"""

import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t94_core as C                                                        # moves HOME, so it has to come first
import b13_f23_learn as B                                                   # its `More`, as it is
import t94_trainer as G

T, R, L, N, V, torch = B.T, B.R, B.L, B.N, B.V, B.torch
assert R.BIN == C.text(C.HOME / "bin") and all(os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == os.path.normcase(os.path.abspath(R.BIN)) for m in (C, B, T, G)) and G.L is L
usual, LAST, GENERATORS = (N.learn, N.options), {}, ("draws", "later", "tosses")


def paid(game):
    """What every own place of the drawn games pays at once (rows x own places): the j-th empty place of either seat the j-th toss, +c to seat 0 and -c to seat 1"""
    empty = game.valid & (game.infosets >= C.REAL)
    each = torch.cat([game.coins, -game.coins])
    return torch.where(empty, each.gather(1, (empty.cumsum(1) - 1).clamp_min(0)), 0.0)


def advantages(game, values):
    """t29_learn.advantages for games drawn by the trainer, and the coin received at the empty places"""
    v, coin = torch.cat([values, torch.zeros(1)])[game.infosets], paid(game)
    adv, after, later = torch.zeros_like(v), torch.zeros(len(v)), game.final
    for k in reversed(range(v.shape[1])):
        ok = game.valid[:, k]
        a = later - v[:, k] + L.LAMBDA * after + coin[:, k]
        adv[:, k] = torch.where(ok, a, 0.0)
        after, later = torch.where(ok, a, after), torch.where(ok, v[:, k], later)
    return adv[game.valid], (adv + v)[game.valid]


T.once = advantages                                                         # what `twice` calls


class Watch:
    """Called once a pass, after the ordinary rounds"""

    def __init__(self, game, seeds, job):
        e = job["extra"]
        self.more = B.More(game, seeds, e["kind"], e["rounds"], job["save"]) if e else None
        self.first = None

    def __call__(self, t, played, **rest):
        if (C.HOME / "STOP").exists():
            print(f"STOP is there: ended in pass {t}", flush=True)
            sys.exit(3)
        if self.first is None:
            self.first = [dict(places=x[0].place.clone(), coins=x[0].coins.clone()) for x in played]
        if self.more:
            self.more(t=t, played=played, **rest)


def extended(job):
    def learn(game, seeds, *rest, saved=None, **other):
        assert torch.equal((game.legal.sum(1) == 1).nonzero()[:, 0], torch.arange(C.REAL, C.REAL + C.EMPTY)) and game.NI == C.REAL + C.EMPTY      # the empty places are where `paid` looks for them
        watch = LAST["watch"] = Watch(game, seeds, job)
        out = G.learn(game, seeds, *rest, saved=saved, more=watch, **other)
        LAST["states"] = {t: {k: [hashlib.sha256(bytes(d.tolist())).hexdigest() for d in x.pop(k)] for k in GENERATORS} for t, x in saved.items()}
        if watch.more:
            for t, x in watch.more.kept.items():
                saved[t]["extra"] = x
        return out
    return learn


@contextlib.contextmanager
def ours(job):
    N.learn, N.options = extended(job), G.options
    try:
        yield
    finally:
        N.learn, N.options = usual


def learn(job, *rest):
    """As t89_part2_learn.learn. Every run and every test that trains goes through `ours`"""
    with ours(job):
        return T.learn(job, *rest)


def train(stem, text):
    job = json.loads(text)
    with ours(job):
        T.train(stem, text)
    watch, extra = LAST["watch"], None
    if watch.more:
        extra = job["extra"] | dict(steps=watch.more.steps)
        with open(stem + "-extra.csv", "w") as f:
            f.write("t,seed,steps,kl_choices,kl_places,kl_pass_choices,kl_pass_places,spread,rate\n" + "".join(",".join(f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in watch.more.rows))
    torch.save(torch.load(stem + ".pt") | dict(first=watch.first), stem + ".pt.tmp")
    os.replace(stem + ".pt.tmp", stem + ".pt")
    m = json.load(open(stem + ".json"))
    m |= dict(arm=job["arm"], pull=m["settings"]["alpha"], coin=m["settings"]["coin"], states=LAST["states"]) | (dict(extra=extra) if extra else {})
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


def exact(folder, bet):
    C.K.HOME = Path(folder)
    T.exact(bet)


if __name__ == "__main__":
    dict(train=train, exact=exact)[sys.argv[1]](*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
