"""Topic 77: topic 76's training loop (t76_learn.py, arms P and PT) with played games            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    train("WHERE/STEM", "GAME.json", [1, 2, 3], 1000, "arm:P,rate:0.001")

This file is run from its pinned copy in t77/bin, beside topic 61's t45_learn.py and t29_learn.py, which are only called. t77_run.py starts it.

New here: `games`. 0 is t76_learn.py's way, every ending with its exact chance. Else a pass plays that many games with both seats' policies, takes its advantages' mean and spread from them, and learns from them in two rounds of 16 minibatches,
drawn and shuffled by t45_learn.learn's own lines (`noise:1`). Arm P then comes out bit for bit as t45_learn.learn's, network and table (t77_run.py check).
  P    both seats learn in every pass
  PT   the seats learn in turn: in odd passes only seat 1's decisions of the played games count, in even passes only seat 2's
  PL   ("P long") P with PT's schedule: 2,000 passes, a copy every 200, the average from pass 400 on
`table:1`: a table in the network's place, at a rate of 0.003333. Policies are kept after passes 25 and 50 and every 100th. With PT also how far each seat's play moved in every pass (STEM.moved.csv).
"""

import ctypes
import json
import os
import sys
import types

sys.dont_write_bytecode = True
import t45_learn as N                                                       # sets idle priority and one thread

import torch

L, M = N.L, N.M
HERE = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = dict(arm="P", rate=0.001, alpha=0.045, share=0.05, every=100, avg=0.99, avg_from=200, end=0.1, table=0, games=49_880)
EARLY = (25, 50)


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        o[k] = type(o[k])(w)
    assert o["arm"] in ("P", "PT")
    return o


def visits(game, n):
    """n by ending -> visits by place"""
    return torch.zeros(game.NI, dtype=n.dtype).index_add_(0, game.d_infoset, n[game.d_leaf])


def by_seat(game):
    """The game as `sums` reads it if counts are by seat and ending"""
    return types.SimpleNamespace(NI=game.NI, A=game.A, d_leaf=game.d_row, d_slot=game.d_slot, d_infoset=game.d_infoset)


def learn(game, seeds, passes, o, keep, kept_avg, end=None, pause=None, moved=None):
    """keep, kept_avg: get every run's policy by the last and by the averaged weights. pause: called at the beginning of every pass. moved: gets (pass, seed, how far the learning seat moved, how far the resting one)"""
    R, alpha, batch = len(seeds), torch.full((len(seeds),), o["alpha"]), o["games"]
    game.final, L.CLIP = game.final.float(), 0.2
    model = (L.Table if o["table"] else L.Network)(game, seeds)
    everything = list(model.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).repeat(R, 1, 1)
    draws, part, choice, turn = [torch.Generator().manual_seed(1000 + s) for s in seeds], torch.arange(batch) * M // max(1, batch), game.legal.sum(1) > 1, o["arm"] == "PT"
    at = by_seat(game) if turn else game
    assert not turn or all(bool((game.player == p).any()) for p in (0, 1))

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
        lr, seat = o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1)), (t - 1) % 2
        toward = N.with_share(game, reference, o["share"])

        def rows(n):
            """In turn: counts by ending -> by seat and ending, those of the resting seat 0"""
            return torch.cat([n * (seat == 0), n * (seat == 1)]) if turn else n      # noqa: B023
        played = []
        for r in range(R):
            chances = game.reach(plans[r])
            adv, ret = L.advantages(game, values[r])
            if batch:
                ends = chances.cumsum(0)
                leaves = torch.searchsorted(ends, torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1], right=True).clamp_max(game.L - 1)
                n = rows(torch.bincount(leaves, minlength=game.L).float())
            else:
                leaves, n = None, rows((chances * N.BATCH).float())
            nd = n[at.d_leaf]
            mean = (nd * adv).sum() / nd.sum()
            played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, n))
        spread = torch.stack([x[3] for x in played])
        whole = None if batch else [torch.stack(x, 1)[0] for x in zip(*[L.sums(at, adv, ret, n[:, None]) for _, adv, ret, _, n in played])]
        for _ in range(2):
            if batch:
                parts = []
                for r, (leaves, adv, ret, _, _) in enumerate(played):
                    order = torch.randperm(batch, generator=draws[r])
                    parts.append(L.sums(at, adv, ret, rows(torch.bincount(part + M * leaves[order], minlength=M * game.L).view(game.L, M).float())))
                minibatches = list(zip(*[torch.stack(x, 1) for x in zip(*parts)]))      # minibatch, run, slot or infoset
            else:
                minibatches = [whole] * M
            for minibatch in minibatches:
                grads = torch.autograd.grad(L.loss_of(game, model, old, toward, spread, alpha, *minibatch).sum(), everything)
                norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
                shrink = (1.0 / (norm + 1e-6)).clamp_max(1.0)
                steps += 1
                with torch.no_grad():
                    for p, g, (m, v) in zip(everything, grads, moments):
                        d = g * shrink.view(-1, *[1] * (p.dim() - 1))
                        m.mul_(0.9).add_(d, alpha=0.1)
                        v.mul_(0.999).addcmul_(d, d, value=0.001)
                        p.sub_(lr * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8))
        before, before_plans = old, plans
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
        if moved is not None:
            for r, s in enumerate(seeds):
                n = visits(game, game.reach(before_plans[r])) * choice
                far = ((policies[r] - before[r].double().exp()).abs() * game.legal).sum(1) / 2
                x = [float((n * far)[game.player == p].sum() / n[game.player == p].sum()) for p in (0, 1)]
                moved.append((t, s, x[seat], x[1 - seat]))
        if t % 100 == 0 or t in EARLY:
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
    moved = [] if o["arm"] == "PT" else None
    levels = learn(game, seeds, passes, o, keep, kept_avg, end, pause, moved)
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
    if moved is not None:
        with open(stem + ".moved.csv", "w", newline="\n") as f:
            f.write("t,seed,learning,resting\n" + "".join(f"{t},{s},{a:.9g},{b:.9g}\n" for t, s, a, b in moved))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=json.load(open(path))["game"], settings=o, passes=passes, infosets=game.NI, actions=game.A, index=index), f)
    with open(stem + ".tmp", "w", newline="\n") as f:
        f.write("seed,t,last,average\n")
        for s, t, a, b in levels:
            f.write(f"{s},{t},{a:.17g},{'' if b is None else f'{b:.17g}'}\n")
    os.replace(stem + ".tmp", stem + ".csv")
