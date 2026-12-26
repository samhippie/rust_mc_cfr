"""Topic 76, "Is it the network, or how it is taught?": one training loop for all arms            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

Plan and amendments: research_topics_10/76-the-network-or-how-it-is-taught.md in claude-scratch. This file is run from its pinned copy in t76/bin, beside topic 61's t45_learn.py and t29_learn.py, which are only called. t76_run.py starts it.
Any game file in t29_views.py's format will do, whatever its family and number of places (topic 77 uses arm PT on small duels):

    train("WHERE/STEM", "GAME.json", [1, 2], 2000, "arm:PT,every:200,avg_from:400,rate:0.001")

THE LOOP is t45_learn.learn's without its luck and its other options: every pass uses every ending with its exact chance (`noise:0`), then takes 32 steps of the same Adam on the whole of it. Starting weights, inputs, the copy with its 5%
share, the rate that falls to a tenth and the averaged weights are the same for all arms. Arm P comes out bit for bit as t45_learn.learn's (t76_run.py check).

ARMS
  P    PPO's loss (t29_learn.loss_of): clip 0.2, values of the network's own with lambda 0.95, the gradient's norm limited to 1
  P25  P with a pull of 0.25
  PT   P with the seats learning in turn: in odd passes only seat 1's decisions count (in the loss, in the advantages' mean and spread, in the number of decisions it is divided by), in even passes only seat 2's. A seat without places
       has nothing to learn, and its passes take no step
  V    each place is taught its AIM by KL(network || aim); a place counts by its visits, as in PPO. Up to the factor 1 + pull this is PPO's goal with exact worths and a KL brake in place of the clip
  M    each place is taught its aim by half the mean over its legal moves of the squared gap between the logits, both less their mean there; a place counts by its visits. The first step is NeuRD's push
  E    as M, but every place with a choice counts alike, whichever seat's it is
V, M and E have no value output in their loss and no limit on the gradient.

THE AIM of a place: log aim = (log play + pull * log reference + q) / (1 + pull), normalised. `play` is the network's, with moves under 1e-4 lifted to 1e-4; the reference is the copy with its share; q is each move's exact worth against the
other seat, 0 where the other seat can't come, in the payoffs of the file. IN TURN: seat 1's aim first, from the play of both; then seat 2's, whose q is worked out against seat 1's aim (amendment 1). Fixed during a pass's 32 steps.
"""

import ctypes
import json
import math
import os
import sys
import types

sys.dont_write_bytecode = True
import t45_learn as N                                                       # sets idle priority and one thread

import torch

L = N.L
HERE = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
FLOOR = 1e-4
DEFAULTS = dict(arm="P", rate=0.001, alpha=0.045, share=0.05, every=100, avg=0.99, avg_from=200, end=0.1, table=0)
TAUGHT = ("V", "M", "E")


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        o[k] = type(o[k])(w)
    assert o["arm"] in ("P", "PT", *TAUGHT)
    return o


def lift(game, play, floor=FLOOR):
    """Moves under the floor are raised to it"""
    x = torch.where(game.legal, play.clamp_min(floor), 0.0)
    return x / x.sum(1, keepdim=True)


def aims(game, play, toward, alpha, step=1.0, in_turn=True):
    """log aim by place and move (0 at moves that aren't legal). play: chances, already lifted; toward: the log of the reference with its share; step: how much of worth and pull is taken"""
    new, out = play.clone(), torch.zeros_like(play)
    for p in (0, 1):
        q, _ = N.values(game, new if in_turn else play, p)
        x = (play.clamp_min(1e-300).log() + step * alpha * toward + step * q) / (1 + step * alpha)
        x = torch.log_softmax(torch.where(game.legal, x, -math.inf), 1)
        mine = (game.player == p)[:, None]
        out, new = torch.where(mine & game.legal, x, out), torch.where(mine, x.exp(), new)
    return out


def visits(game, n):
    """n by ending -> visits by place"""
    return torch.zeros(game.NI, dtype=n.dtype).index_add_(0, game.d_infoset, n[game.d_leaf])


def taught(game, logits, aim, weight, alike):
    """Each run's loss. aim: log chances, 0 at moves that aren't legal; weight: by place, sums to 1"""
    if alike:
        c = game.legal.sum(1)

        def centred(x):
            return torch.where(game.legal, x - torch.where(game.legal, x, 0.0).sum(-1, keepdim=True) / c[:, None], 0.0)
        each = 0.5 * ((centred(logits) - centred(aim)) ** 2).sum(2) / c
    else:
        logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
        each = (logp.exp() * torch.where(game.legal, logp - aim, 0.0)).sum(2)
    return (weight * each).sum(1)


def counted(game, values, n, seat=None):
    """What PPO's loss reads, for one run: (sums over the decisions, spread of the advantages). n: games by ending. seat: only this one's decisions count; None if it has none"""
    at = game
    if seat is not None:
        if not bool((game.player == seat).any()):
            return None
        at = types.SimpleNamespace(NI=game.NI, A=game.A, d_leaf=game.d_row, d_slot=game.d_slot, d_infoset=game.d_infoset)      # as t45_learn's `seen`: counts by seat and ending
        n = torch.cat([n * (seat == 0), n * (seat == 1)])
    adv, ret = L.advantages(game, values)
    nd = n[at.d_leaf]
    mean = (nd * adv).sum() / nd.sum()
    return L.sums(at, adv, ret, n[:, None]), ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8


def learn(game, seeds, passes, o, keep, kept_avg, end=None, pause=None):
    """keep, kept_avg: get every run's policy after every 100th pass, by the last and by the averaged weights. pause: called with the pass at its beginning"""
    R, arm, alpha = len(seeds), o["arm"], torch.full((len(seeds),), o["alpha"])
    game.final, L.CLIP = game.final.float(), 0.2
    model = (L.Table if o["table"] else L.Network)(game, seeds)
    everything = list(model.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).repeat(R, 1, 1)
    choice = (game.legal.sum(1) > 1).float()

    def now():
        with torch.no_grad():
            logits, v = model()
            return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()

    def policy_with(weights):
        with torch.no_grad():
            own = [p.clone() for p in everything]
            for p, w in zip(everything, weights):
                p.copy_(w)
            x = now()[0]
            for p, w in zip(everything, own):
                p.copy_(w)
        return x
    old, values = now()
    plans, beside, steps, levels = [game.plan(x) for x in old.double().exp()], None, 0, []
    for t in range(1, passes + 1):
        if pause:
            pause(t)
        lr = o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))
        toward = N.with_share(game, reference, o["share"])
        counts, turns = [(game.reach(x) * N.BATCH).float() for x in plans], 2 * N.M
        if arm in TAUGHT:
            aim = torch.stack([aims(game, lift(game, x.double().exp()), y.double(), o["alpha"]) for x, y in zip(old, toward)]).float()
            w = torch.stack([visits(game, n) for n in counts]) if arm != "E" else choice.repeat(R, 1)
            w = w / w.sum(1, keepdim=True)
        else:
            played = [counted(game, v, n, (t - 1) % 2 if arm == "PT" else None) for v, n in zip(values, counts)]
            if played[0] is None:
                turns = 0
            else:
                spread, whole = torch.stack([x[1] for x in played]), [torch.stack(x, 1)[0] for x in zip(*(x[0] for x in played))]
        for _ in range(turns):
            loss = taught(game, model()[0], aim, w, arm != "V") if arm in TAUGHT else L.loss_of(game, model, old, toward, spread, alpha, *whole)
            grads = torch.autograd.grad(loss.sum(), everything, allow_unused=True)
            grads = [torch.zeros_like(p) if g is None else g for g, p in zip(grads, everything)]
            norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
            shrink = torch.ones(R) if arm in TAUGHT else (1.0 / (norm + 1e-6)).clamp_max(1.0)
            steps += 1
            with torch.no_grad():
                for p, g, (m, v) in zip(everything, grads, moments):
                    d = g * shrink.view(-1, *[1] * (p.dim() - 1))
                    m.mul_(0.9).add_(d, alpha=0.1)
                    v.mul_(0.999).addcmul_(d, d, value=0.001)
                    p.sub_(lr * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8))
        old, values = now()
        if t >= o["avg_from"]:
            with torch.no_grad():
                if beside is None:
                    beside = [p.detach().clone() for p in everything]
                else:
                    for a, p in zip(beside, everything):
                        a.mul_(o["avg"]).add_(p, alpha=1 - o["avg"])
        if t % o["every"] == 0:
            reference = old.clone()
        policies = old.double().exp()
        plans = [game.plan(x) for x in policies]
        if t % 100 == 0:
            keep[t] = policies.clone()
            if beside is not None:
                kept_avg[t] = policy_with(beside).double().exp()
            levels += [(s, t, 2 * game.nash_conv(keep[t][r]), 2 * game.nash_conv(kept_avg[t][r]) if t in kept_avg else None) for r, s in enumerate(seeds)]
    if end is not None:
        end.update(weights=[p.detach().clone() for p in everything], avg=beside)
    return levels


def train(stem, path, seeds, passes, text, pause=None):
    """One arm on one game -> STEM.f64, .json, .pt as t69_learn.py writes them, and STEM.csv: the whole error of both seats together in the file's payoffs, by the last and the averaged weights; written last"""
    for m in (N, L):
        assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == HERE, m.__file__
    o, game, keep, kept_avg, end = options(text), L.Game(path), {}, {}, {}
    levels = learn(game, seeds, passes, o, keep, kept_avg, end, pause)
    index, data = [], []
    for who, x in (("net", keep), ("avg", kept_avg)):
        for t, p in x.items():
            for r, s in enumerate(seeds):
                index.append([who, s, t])
                data.append(p[r])
    x = torch.stack(data).contiguous()
    with open(stem + ".f64", "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    torch.save(end, stem + ".pt")
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=json.load(open(path))["game"], settings=o, passes=passes, infosets=game.NI, actions=game.A, index=index), f)
    with open(stem + ".tmp", "w", newline="\n") as f:
        f.write("seed,t,last,average\n")
        for s, t, a, b in levels:
            f.write(f"{s},{t},{a:.17g},{'' if b is None else f'{b:.17g}'}\n")
    os.replace(stem + ".tmp", stem + ".csv")
