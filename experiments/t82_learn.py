"""Topic 82: topic 79's trainer with the network of tokens and attention in place of the plain one, and the fit to a given play            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    train("WHERE/STEM", "GAME.json", [1, 2], 1000, "", "2x16")            the last one: a build of t82_core.py, or `plain` for topic 79's own network
    fit("WHERE/STEM", "GAME.json", [1, 2], AIM, "2x16")                   AIM: chances, run x place x move

This file is run from its pinned copy in t82/bin; the trainer is topic 79's, pinned in t79/bin, and nothing of it is changed: while `train` runs, its `Network` is ours, and its `sums` also tells our network which places each minibatch came to
(t82_net.py, `only`). With `plain` arm P comes out bit for bit (t82_run.py test).

THE FIT. Adam as in the trainer, but at a rate that stays 0.003, for 3,000 steps, no limit on the gradient; the loss is KL(aim || network), the mean over all places with a choice, each alike; the value learns nothing. `towards=1` turns the KL round:
on the used game that fails to hold the aim's play for every network (whole error 0.08 to 0.42 where the aim has 0.04), as it cares little for moves the network drops.
"""

import contextlib
import csv
import json
import os
import sys

sys.dont_write_bytecode = True
import t82_core as X

sys.path.insert(0, str(X.K.BIN))
import t79_learn as T
import t82_net as W

import torch

L = T.L
assert os.path.normcase(os.path.dirname(os.path.abspath(T.__file__))) == os.path.normcase(str(X.K.BIN))
STEPS, RATE = 3000, 0.003


def network(build, game, seeds):
    return PLAIN(game, seeds) if build == "plain" else W.Attention(game, seeds, **X.BUILDS[build])


PLAIN, SUMS = L.Network, L.sums


@contextlib.contextmanager
def ours(build):
    """Inside, the trainer's network is `build`'s"""
    made, came = [], []

    def make(game, seeds):
        made.append(network(build, game, seeds))
        return made[-1]

    def sums(game, adv, ret, weight):
        out = SUMS(game, adv, ret, weight)
        came.append(out[2])                                                 # a run's visits, minibatch x place; the trainer asks for all runs' and then takes a step for each minibatch
        if build != "plain" and len(came) == made[-1].runs:
            assert not made[-1].steps
            made[-1].only(sum(came))
            came.clear()
        return out
    L.Network, L.sums = make, sums
    try:
        yield made
    finally:
        L.Network, L.sums = PLAIN, SUMS


def train(stem, path, seeds, passes, text, build, pause=None, stop=0, more=None):
    """Topic 79's files for one arm: STEM.f64, .json, .pt, .moved.csv and, last, .csv"""
    with ours(build):
        T.train([stem], path, [seeds], passes, [text], None, None, stop, pause, [dict(build=build, **(more or {}))])


def fit(stem, path, seeds, aim, build, towards=0, steps=STEPS, pause=None, more=None):
    """-> STEM.csv: whole error and mean KL by seed after every 100th step, payoffs of range 2; STEM.pt: the weights at the end and the policies"""
    game = L.Game(path)
    model, places = network(build, game, seeds), (game.legal.sum(1) > 1)
    if build != "plain":
        only = places[None].float()
    its_own = [2 * game.nash_conv(a) for a in aim]
    chance, params, rows = torch.where(game.legal, aim, 0.0).float(), list(model.parameters()), []
    aim = torch.where(game.legal, aim.clamp_min(1e-300).log(), L.MASKED).float()
    adam = torch.optim.Adam(params, lr=RATE)
    for t in range(steps + 1):
        if pause:
            pause(t)
        if t % 100 == 0:
            with torch.no_grad():
                logp = torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2)
                kl = torch.where(game.legal, chance * (aim - logp), 0.0).sum(2)[:, places].mean(1)
                back = torch.where(game.legal, logp.exp() * (logp - aim), 0.0).sum(2)[:, places].mean(1)
                rows += [(s, t, 2 * game.nash_conv(logp[r].double().exp()), float(kl[r]), float(back[r])) for r, s in enumerate(seeds)]
        if t == steps:
            break
        if build != "plain":
            model.only(only)
        logp = torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2)
        loss = (torch.where(game.legal, logp.exp() * (logp - aim) if towards else chance * (aim - logp), 0.0).sum(2) * places).sum(1) / places.sum()
        adam.zero_grad()
        loss.sum().backward()
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        adam.step()
    torch.save(dict(weights=[p.detach().clone() for p in params], policies=logp.detach().exp(), build=build), stem + ".pt")
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=json.load(open(path))["game"], build=build, seeds=seeds, steps=steps, rate=RATE, towards=towards, aims_error=its_own, **(more or {})), f)
    with open(stem + ".tmp", "w", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "step", "error", "kl_from_the_aim", "kl_to_the_aim"])
        w.writerows((s, t, f"{e:.17g}", f"{a:.8g}", f"{b:.8g}") for s, t, e, a, b in rows)
    os.replace(stem + ".tmp", stem + ".csv")


def policies(path, who="avg", seed=1, at=1000):
    """One kept policy of a trainer's STEM, place x move"""
    j = json.load(open(path + ".json"))
    x = torch.frombuffer(bytearray(open(path + ".f64", "rb").read()), dtype=torch.float64).view(len(j["index"]), j["infosets"], j["actions"])
    return x[j["index"].index([who, seed, at])]
