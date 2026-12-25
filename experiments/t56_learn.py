"""Topic 56: a small network that learns a large card or duel game in one recipe            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t56_learn.py train STEM GAME.json SEEDS ROUNDS SETTINGS          -> STEM.f64 with STEM.json (kept policies), then STEM.csv (readings), which marks a finished part
Started by t56_runs.py. It prints no result, only its core-seconds and how long its parts took.

THE UPDATE is that of t52_learn.py without the disguises, and with `old:1` and two passes that of t45_learn.py (t56_tests.py compares both): self-play with the policy at the round's start, both
players learning from the same games; advantages with lambda 0.95; PPO's clip 0.2; 16 minibatches of whole games, shuffled anew in every pass; Adam; the gradient's norm at most 1. The loss is
    pull * KL(policy, copy with the share) - gain / spread + 0.5 * value error            (spread: of the round's advantages; `old:1` divides the pull by it as well)
HOW IT IS COMPUTED. In a minibatch the decisions of one place have the same inputs, so the loss needs only their sums (t29_learn.py): advantages above and below 0 by action, visits, returns. The
network is called once for every place the minibatch visits, and for no other (t45_learn.py calls it for all places of the game). `rows:single` calls it once for every decision, `rows:all` for all
places: the same update up to rounding.
The start of the weights, the draws of the games and their shuffles are those of t45_learn.py for the same seed.

SETTINGS, key:value,...: pull, passes, rate, share, games 4000, every 10 (rounds between copies), end 0.1 (share of the rate left at the last round, in a straight line), avg 0.99 (a round) from
round avg_from 100, beginning as the weights then are; old 0, double 0, rows seen.
READINGS. NashConv over the payoff range (payoffs are scaled to a range of 2), after every 10th round, of the last network and from avg_from on of the averaged weights. Policies of both are kept
after every 100th round. `spread` after every round: the standard deviation of the round's advantages, in payoffs. `uniform`: NashConv of uniform play.
"""

import ctypes
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
BIN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t56/bin"
sys.path.insert(0, BIN)

import torch
import t45_learn as N                                                       # sets idle priority and one thread, and hides the graphics card

L = N.L
for _m in (N, L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(_m.__file__))) == os.path.normcase(os.path.abspath(BIN)), _m.__file__
if "T56_CORE" in os.environ:                                                # one logical processor
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ["T56_CORE"])))
M, WIDTH = L.MINIBATCHES, 64
DEFAULTS = dict(pull=0.1, passes=1, rate=0.001, share=0.0, games=4000, every=10, end=0.1, avg=0.99, avg_from=100, old=0, double=0, rows="seen")
READ, KEEP = 10, 100


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        o[k] = type(o[k])(w)
    assert o["rows"] in ("seen", "single", "all") and 0 <= o["share"] < 1
    return o


class Learner:
    def __init__(self, game, o, seed):
        self.game, self.o, self.real = game, o, torch.float64 if o["double"] else torch.float32
        net = L.Network(game, [seed])                                       # the start of t45_learn.py
        assert L.WIDTH == WIDTH
        self.shapes = [tuple(p.shape[1:]) for p in net.parameters()]       # three layers' weights, then their biases
        self.cuts = [a * b for a, b in self.shapes]
        self.start = torch.cat([p.detach().flatten() for p in net.parameters()]).to(self.real)
        self.x, self.final = game.inputs.to(self.real), game.final.to(self.real)      # payoffs rounded to single precision, as in the older trainers
        self.draws = torch.Generator().manual_seed(1000 + seed)

    # ---------------------------------------------------------------- the network

    def net(self, w, x):
        p = [y.view(s) for y, s in zip(w.split(self.cuts), self.shapes)]
        for k in range(3):
            x = torch.addmm(p[k + 3], x, p[k])
            if k < 2:
                x = torch.nn.functional.gelu(x)
        return x[:, :-1], x[:, -1]

    def everywhere(self, w):
        """Log-policy and values at all places, and the policy in double precision"""
        with torch.no_grad():
            logits, v = self.net(w, self.x)
            return torch.log_softmax(torch.where(self.game.legal, logits, L.MASKED), 1), v, torch.softmax(torch.where(self.game.legal, logits.double(), -math.inf), 1)

    # ---------------------------------------------------------------- one round's games

    def play(self, policy, values):
        """The round's decisions: game, slot, advantage and return; and the advantages' spread"""
        game, n = self.game, self.o["games"]
        ends = game.reach(game.plan(policy)).cumsum(0)
        leaves = torch.searchsorted(ends, torch.rand(n, dtype=torch.float64, generator=self.draws) * ends[-1], right=True).clamp_max(game.L - 1)
        rows = torch.cat([leaves, leaves + game.L])                         # every game as player 1 saw it, then as player 2 did
        ok, slots = game.valid[rows], game.slots[rows]
        v = torch.cat([values, torch.zeros(1, dtype=self.real)])[game.infosets[rows]]
        adv, after, later = torch.zeros_like(v), torch.zeros(2 * n, dtype=self.real), self.final[rows]
        for k in reversed(range(v.shape[1])):
            a = later - v[:, k] + L.LAMBDA * after
            adv[:, k] = torch.where(ok[:, k], a, 0.0)
            after, later = torch.where(ok[:, k], a, after), torch.where(ok[:, k], v[:, k], later)
        ret, adv, which = (adv + v)[ok], adv[ok], ok.nonzero()[:, 0] % n
        return which, slots[ok], adv, ret, ((adv - adv.mean()) ** 2).mean().sqrt() + 1e-8

    # ---------------------------------------------------------------- one pass over them

    def minibatches(self, which, slot, adv, ret, old, toward):
        """For each minibatch and each of its rows (see `rows`): inputs, legal actions, old log-policy, reference, advantages above and below 0 by action, visits, returns"""
        game, n = self.game, self.o["games"]
        part = torch.empty(n, dtype=torch.long)
        part[torch.randperm(n, generator=self.draws)] = torch.arange(n) * M // n
        part, place = part[which], slot // game.A
        key, size = part * game.NI + place, M * game.NI
        if self.o["rows"] == "single":
            order = key.argsort(stable=True)
            ids, row = key[order], torch.empty_like(key)
            row[order] = torch.arange(len(key))
        else:
            seen = torch.zeros(size, dtype=torch.bool)
            seen[key] = True
            if self.o["rows"] == "all":
                seen[:] = True
            ids, row = seen.nonzero()[:, 0], (seen.cumsum(0) - 1)[key]
        R, at, i = len(ids), row * game.A + slot % game.A, ids % game.NI
        zeros = lambda k: torch.zeros(k, dtype=self.real)
        up, down = (zeros(R * game.A).index_add_(0, at, x).view(R, game.A) for x in (adv.clamp_min(0), adv.clamp_max(0)))
        visits, returns = zeros(R).index_add_(0, row, torch.ones_like(adv)), zeros(R).index_add_(0, row, ret)
        cuts = torch.bincount(ids // game.NI, minlength=M).tolist()
        return zip(*(x.split(cuts) for x in (self.x[i], game.legal[i], old[i], toward[i], up, down, visits, returns)))

    def loss(self, w, spread, x, legal, old, toward, up, down, visits, returns):
        logits, v = self.net(w, x)
        logp, n = torch.log_softmax(torch.where(legal, logits, L.MASKED), 1), visits.sum()
        ratio = (logp - old).exp()
        gain = (ratio.clamp_max(1 + L.CLIP) * up + ratio.clamp_min(1 - L.CLIP) * down).sum() / n
        pull = (visits * (logp.exp() * (logp - toward)).sum(1)).sum() / n
        error = (visits * v * v - 2 * returns * v).sum() / n                # without the returns' own squares, which no weight changes
        return self.o["pull"] * pull / (spread if self.o["old"] else 1) - gain / spread + L.VALUE * error

    # ---------------------------------------------------------------- the run

    def train(self, rounds, reading=None):
        """reading(t, weights, average) after every round. Returns the last weights, the average and the spreads"""
        o, w, average, spreads, steps = self.o, self.start.clone(), None, [], 0
        m, v = torch.zeros_like(w), torch.zeros_like(w)
        old, values, policy = self.everywhere(w)
        copy = torch.log_softmax(torch.where(self.game.legal, 0.0, L.MASKED), 1).to(self.real)       # uniform play until the first copy
        for t in range(1, rounds + 1):
            lr = o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, rounds - 1))
            toward = N.with_share(self.game, copy, o["share"]) if o["share"] else copy
            *batch, spread = self.play(policy, values)
            spreads.append(spread.item())
            for _ in range(o["passes"]):
                for minibatch in self.minibatches(*batch, old, toward):
                    w.requires_grad_(True)
                    g, = torch.autograd.grad(self.loss(w, spread, *minibatch), w)
                    w.requires_grad_(False)
                    steps += 1
                    g.mul_((L.NORM / (g.norm() + 1e-6)).clamp_max(1.0))
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    w.sub_(lr * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8))
            if t >= o["avg_from"]:
                average = w.clone() if average is None else average.mul_(o["avg"]).add_(w, alpha=1 - o["avg"])
            old, values, policy = self.everywhere(w)
            if t % o["every"] == 0:
                copy = old
            if reading:
                reading(t, policy, average)
        return w, average, spreads


def train(stem, path, seeds, rounds, text):
    game, o, rounds, rows, index, kept = L.Game(path), options(text), int(rounds), [], [], []
    uniform = game.nash_conv(game.legal.double() / game.legal.sum(1, keepdim=True))
    for seed in map(int, seeds.split(",")):
        l = Learner(game, o, seed)
        rows.append((seed, 0, "uniform", uniform))

        def reading(t, policy, average):
            if t % READ:
                return
            for who, q in (("last", policy), ("avg", None if average is None else l.everywhere(average)[2])):
                if q is None:
                    continue
                rows.append((seed, t, who, game.nash_conv(q)))
                if t % KEEP == 0:
                    index.append([who, seed, t])
                    kept.append(q)
        _, _, spreads = l.train(rounds, reading)
        rows += [(seed, t, "spread", x) for t, x in enumerate(spreads, 1)]
    if kept:
        x = torch.stack(kept).contiguous()
        with open(stem + ".f64", "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    name = json.load(open(path))["game"]
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=name, settings=text, rounds=rounds, infosets=game.NI, actions=game.A, index=index), f)
    with open(stem + ".tmp", "w") as f:
        f.write("seed,t,what,value\n")
        f.writelines(f"{s},{t},{what},{x:.17g}\n" for s, t, what, x in rows)
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(train=train)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
