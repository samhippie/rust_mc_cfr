"""Topic 52: a small network that learns a card game in which every deal wears a disguise            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t52_learn.py trunk STEM GAME.json SEEDS ROUNDS SETTINGS          a run from the start -> STEM.csv, STEM.pt (where branches begin), STEM.f64 with STEM.json (policies)
    python t52_learn.py branches STEM GAME.json TRUNK.pt SEEDS SETTINGS     `keep` and `pull+share` from that run -> the same, without .pt
    python t52_learn.py merged OUT.csv GAME.json STEM                       both seeds' kept policies averaged, for the branches of one part
Started by t52_runs.py. None prints a result. STEM.csv is written last, so that it marks a finished part.

DISGUISE. 16 standard normal numbers, appended to the network's inputs at every decision of a game, the same for both players. `one:0`: each game draws its own. `one:1`: one draw for
the whole run, by game and seed. They come from a random stream of their own, so the deals are the same in both settings. UNSEEN: 64 draws from another stream, the same for all runs.

THE UPDATE is that of t45_learn.py (kind net): self-play with the policy at the round's start, both players learning from the same games; advantages with lambda 0.95; PPO's clip 0.2; 16
minibatches of games, shuffled anew in every pass; Adam; the gradient's norm at most 1; a copy of the network every 100 rounds. New here:
  - Every decision is a row of its own, place and disguise. Nothing is summed by place first. (With one disguise the network is called once a place and its answers are handed to the rows:
    the same numbers up to rounding, t52_tests.py.)
  - The copy is a network, its weights, because its policy is asked for under disguises it hasn't met.
  - The loss is pull * KL(policy, copy with the share) - gain / spread + 0.5 * value error. In t45_learn.py the pull is divided by the spread as well (here `old:1`).

SETTINGS, key:value,...: games (a round), width (of both hidden layers), passes (over each batch), one, rate 0.001, end 0.1 (share of the rate left at a trunk's last round), alpha 0.1,
share 0.05, every 100, avg 0.99 (weights averaged beside the run, a round), avg_from 200 (in the trunk), old 0, double 0, gauge 0.

BRANCHES (topic 49). Both start from the trunk's averaged weights, which are also the first copy, with a new Adam, a new average and the trunk's random state, so both see the same random
numbers. First part, 200 rounds: in `pull+share` the pull falls to a fifth in a straight line and the share to 0.5% by a constant factor a round, both at their end from round 200 on; a copy
after round 100. Second part, 100 rounds at the end values, again from the branch's own average with a new Adam and a new average. `keep`: the same without a fall. THE RATE stays where the
trunk ended, 0.0001, in both branches and both parts: in topic 49 neither of these two branches changes its step, and the 2v2 test kept its rate, too.
THE AVERAGE begins as the weights a part starts with, as at 2v2 (t45_learn.py's avg_from:0). `fresh` is the average without them: only weights after rounds of this part, scaled to 1.

READINGS. NashConv over the payoff range under each unseen disguise (with one disguise, under that one), then the mean. `nofold`: the same with the folds that can't be right taken out, the
other actions scaled up: places where every game that ends straight after the call pays the caller at least 0 (amendment 17). Trunk: rounds 100, 200, ... and every 10th from 700 on.

GAUGE (amendments 3 and 4), after rounds 710, 720, ... 800. For each decision of a set of games: (new probability of the action played / old one - 1) * its advantage; the advantages from the
network before the update, minus the set's mean, over the set's spread. `own`: mean over the update's own batch. `other`: mean over 20 times as many games, played for this only by the
policy before the update, with new disguises (or the one). Their random numbers are their own, so the gauge doesn't change a run.
"""

import ctypes
import json
import math
import os
import sys
import time
import zlib

sys.dont_write_bytecode = True
import torch
import t45_learn as N                                                       # sets idle priority and one thread

L = N.L
if "T52_CORE" in os.environ:                                                # one logical processor, as in topic 51
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ["T52_CORE"])))
DIM, UNSEEN, M, OTHER, CHUNK = 16, 64, L.MINIBATCHES, 20, 8192
DEFAULTS = dict(games=1000, width=64, passes=4, one=0, rate=0.001, end=0.1, alpha=0.1, share=0.05, every=100, avg=0.99, avg_from=200, old=0, double=0, gauge=0)
FALL, HOLD, FIFTH, LAST_SHARE, JUDGED = 200, 100, 0.2, 0.005, (20, 40, 60, 80, 100)
BRANCHES = ("keep", "pull+share")


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        o[k] = type(o[k])(w)
    return o


def stream(*words):
    """A random stream of its own for these words"""
    return torch.Generator().manual_seed(zlib.crc32("|".join(map(str, words)).encode()))


def sure_places(g):
    """Places where a fold can't be right, by the payoffs alone: every game that ends straight after the call pays the caller at least 0, and there is one, and no game goes on for the caller"""
    A, poker, least = g["actions"], g["game"].split(":")[0] in ("signal", "kuhn", "leduc"), {}      # in these, action 0 folds and action 1 calls
    for own, v in zip(g["own"], g["value"]):
        for p in (0, 1):
            if own[p]:
                least[own[p][-1]] = min(least.get(own[p][-1], math.inf), v if p == 0 else -v)
    on = set(g["before"])                                                   # slots with a later decision of the same player
    return [poker and 0 in g["legal"][i] and i * A + 1 not in on and least.get(i * A + 1, -1) >= 0 for i in range(len(g["player"]))]


class Game(L.Game):
    """t29_learn's game, and its tree to walk down"""

    def __init__(self, path):
        super().__init__(path)
        g = json.load(open(path))
        t, self.name = g["tree"], g["game"]
        self.kind = torch.tensor(t["infoset"])                             # a node's infoset, -1 at chance, -2 at a leaf
        n, wide = len(self.kind), max(self.A, *map(len, t["kids"]))
        self.leaf = torch.where(self.kind == -2, (self.kind == -2).cumsum(0) - 1, -1)
        assert int(self.leaf.max()) + 1 == self.L
        child, odds = torch.zeros(n, wide, dtype=torch.long), torch.zeros(n, wide, dtype=torch.float64)
        for u, (i, kids, p) in enumerate(zip(t["infoset"], t["kids"], t["odds"])):
            if kids:
                at = g["legal"][i] if i >= 0 else list(range(len(kids)))
                child[u, at] = torch.tensor(kids)
                if i == -1:
                    odds[u, at] = torch.tensor(p, dtype=torch.float64)
        self.child, self.odds = child, odds.cumsum(1)
        depth, self.depth = [0] * n, 0
        for u, kids in enumerate(t["kids"]):                                # children come after their parents
            for v in kids:
                depth[v] = depth[u] + 1
        self.depth = max(depth)
        self.sure = torch.tensor(sure_places(g))

    def plans(self, q):
        """`plan` for many policies at once, B x infosets x actions"""
        x = torch.zeros(len(q), self.NI * self.A + 1, dtype=torch.float64)
        x[:, -1] = 1
        for level in self.levels:
            x[:, level[:, None] * self.A + torch.arange(self.A)] = x[:, self.before[level]][:, :, None] * q[:, level]
        return x

    def nash_convs(self, q):
        """`nash_conv` for many policies at once"""
        plan, total = self.plans(q), 0.0
        for p in (0, 1):
            g = torch.zeros(len(q), self.NI * self.A + 1, dtype=torch.float64)
            g.index_add_(1, self.last[p], (self.value if p == 0 else -self.value) * self.chance * plan[:, self.last[1 - p]])
            for level in reversed(self.levels):
                mine = level[self.player[level] == p]
                if len(mine):
                    best = torch.where(self.legal[mine], g[:, :-1].view(len(q), self.NI, self.A)[:, mine], -math.inf).amax(2)
                    g.index_add_(1, self.before[mine], best)
            total = total + g[:, -1]
        return total / 2

    def unfolded(self, q):
        """The policies without the folds that can't be right"""
        h = q.clone()
        h[:, self.sure, 0] = 0
        rest = h[:, self.sure].sum(2, keepdim=True)
        even = torch.tensor([0.0] + [1.0] * (self.A - 1), dtype=torch.float64) * self.legal[self.sure]
        h[:, self.sure] = torch.where(rest > 0, h[:, self.sure] / rest.clamp_min(1e-300), even / even.sum(1, keepdim=True).clamp_min(1))
        return h


class Net:
    """t29_learn's network, its weights in one long vector: first the three layers' weights, then their biases"""

    def __init__(self, inputs, actions, width, real):
        sizes = [inputs, width, width, actions + 1]
        self.shapes = [(a, b) for a, b in zip(sizes, sizes[1:])] + [(1, b) for b in sizes[1:]]
        self.cuts, self.real, self.sizes = [a * b for a, b in self.shapes], real, sizes

    def start(self, seed):
        """The weights t29_learn.Network starts with"""
        before, L.WIDTH = L.WIDTH, self.sizes[1]
        try:
            net = L.Network(type("Shape", (), dict(inputs=torch.zeros(1, self.sizes[0]), A=self.sizes[3] - 1)), [seed])
        finally:
            L.WIDTH = before
        return torch.cat([p.detach().flatten() for p in net.parameters()]).to(self.real)

    def __call__(self, w, x):
        p = [y.view(s) for y, s in zip(w.split(self.cuts), self.shapes)]
        for k in range(3):
            x = torch.matmul(x, p[k]) + p[k + 3]
            if k < 2:
                x = torch.nn.functional.gelu(x)
        return x[:, :-1], x[:, -1]


class Batch:
    """Played games: a leaf and a disguise each, and one row a decision"""


class Learner:
    def __init__(self, game, o, seed):
        self.game, self.o, self.seed = game, o, seed
        self.real = torch.float64 if o["double"] else torch.float32
        self.x = game.inputs.to(self.real)
        self.net = Net(self.x.shape[1] + DIM, game.A, o["width"], self.real)
        self.draws, self.masks = torch.Generator().manual_seed(1000 + seed), stream("disguises", game.name, seed)
        self.only = torch.randn(1, DIM, generator=stream("one disguise", game.name, seed)).to(self.real)
        self.unseen = self.only if o["one"] else torch.randn(UNSEEN, DIM, generator=stream("unseen disguises")).to(self.real)
        self.places = torch.cat([self.x, self.only.expand(game.NI, -1)], 1)  # the network's inputs with one disguise
        self.uniform = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(self.real)

    # ---------------------------------------------------------------- the network's answers

    def answer(self, w, x, infoset):
        """Log-policy and value on rows of inputs"""
        logits, v = self.net(w, x)
        return torch.log_softmax(torch.where(self.game.legal[infoset], logits, L.MASKED), 1), v

    def table(self, w):
        return self.answer(w, self.places, torch.arange(self.game.NI))

    def on(self, w, b, rows=None):
        """The same on (some) decisions of a batch; with one disguise the network is called once a place"""
        i = b.infoset if rows is None else b.infoset[rows]
        if self.o["one"]:
            logp, v = self.table(w)
            return logp[i], v[i]
        g = b.g if rows is None else b.g[rows]
        return self.answer(w, torch.cat([self.x[i], b.disguise[g]], 1), i)

    def policies(self, w):
        """The policy under every unseen disguise (or the one), in double precision"""
        with torch.no_grad():
            n, NI = len(self.unseen), self.game.NI
            logits, _ = self.net(w, torch.cat([self.x.repeat(n, 1), self.unseen.repeat_interleave(NI, 0)], 1))
            return torch.softmax(torch.where(self.game.legal, logits.double().view(n, NI, -1), -math.inf), 2)

    # ---------------------------------------------------------------- play

    def play(self, w, games, draws, masks):
        """Games between copies of the network, walked down the tree; what it answered on the way is kept in the rows"""
        game, A = self.game, self.game.A
        with torch.no_grad():
            disguise = None if self.o["one"] else torch.randn(games, DIM, generator=masks).to(self.real)
            luck = torch.rand(games, game.depth, dtype=torch.float64, generator=draws)
            table = self.table(w) if self.o["one"] else None
            node, step = torch.zeros(games, dtype=torch.long), torch.zeros(2, games, dtype=torch.long)
            K = game.valid.shape[1]
            logp, value = torch.zeros(2, games, K, A, dtype=self.real), torch.zeros(2, games, K, dtype=self.real)
            for s in range(game.depth):
                on = (game.kind[node] != -2).nonzero()[:, 0]
                if not len(on):
                    break
                u, odds = node[on], game.odds[node[on]]
                d = (game.kind[u] >= 0).nonzero()[:, 0]
                if len(d):
                    g, i = on[d], game.kind[u[d]]
                    p = game.player[i]
                    lp, v = (table[0][i], table[1][i]) if table else self.answer(w, torch.cat([self.x[i], disguise[g]], 1), i)
                    k = step[p, g]
                    logp[p, g, k], value[p, g, k] = lp, v
                    step[p, g] = k + 1
                    c = lp.double().exp().cumsum(1)
                    odds[d] = torch.cat([c, c[:, -1:].expand(-1, odds.shape[1] - A)], 1)
                k = (luck[on, s, None] * odds[:, -1:] >= odds).sum(1)
                node[on] = game.child[u, k]
        return self.batch(game.leaf[node], disguise, logp.flatten(0, 1), value.flatten(0, 1))

    def batch(self, leaf, disguise, logp, value):
        """logp, value: by player and game, then by the player's how-manieth decision"""
        game, b, n = self.game, Batch(), len(leaf)
        b.leaf, b.disguise, b.games = leaf, disguise, n
        rows = torch.cat([leaf, leaf + game.L])
        ok, slots, final = game.valid[rows], game.slots[rows], game.final[rows].to(self.real)
        adv, after, later = torch.zeros_like(value), torch.zeros(2 * n, dtype=self.real), final
        for k in reversed(range(value.shape[1])):
            a = later - value[:, k] + L.LAMBDA * after
            adv[:, k] = torch.where(ok[:, k], a, 0.0)
            after, later = torch.where(ok[:, k], a, after), torch.where(ok[:, k], value[:, k], later)
        at = ok.nonzero()
        b.g, slot = at[:, 0] % n, slots[ok]
        b.infoset, b.action = slot // game.A, slot % game.A
        b.old, b.value, b.adv = logp[ok], value[ok], adv[ok]
        b.ret = b.adv + b.value
        b.mean = b.adv.mean()
        b.spread = ((b.adv - b.mean) ** 2).mean().sqrt() + 1e-8
        return b

    # ---------------------------------------------------------------- the update

    def reference(self, copy, share, b):
        """The copy's log-policy on the batch's decisions, with a share of uniform play over the legal actions"""
        if copy is None:
            return self.uniform[b.infoset]
        with torch.no_grad():
            logp, _ = self.on(copy, b)
            legal = self.game.legal[b.infoset]
            return torch.where(legal, ((1 - share) * logp.exp() + share * legal.to(self.real) / legal.sum(1, keepdim=True)).log(), logp) if share else logp

    def loss(self, w, b, rows, toward, alpha):
        logp, v = self.on(w, b, rows)
        action, adv = b.action[rows, None], b.adv[rows]
        ratio = (logp.gather(1, action) - b.old[rows].gather(1, action))[:, 0].exp()
        gain = torch.minimum(ratio * adv, ratio.clamp(1 - L.CLIP, 1 + L.CLIP) * adv).mean()
        pull = (logp.exp() * (logp - toward[rows])).sum(1).mean()
        return alpha * pull / (b.spread if self.o["old"] else 1) - gain / b.spread + L.VALUE * ((v - b.ret[rows]) ** 2).mean()

    def minibatches(self, b):
        """The rows of each minibatch: whole games, in a new order"""
        part = torch.empty(b.games, dtype=torch.long)
        part[torch.randperm(b.games, generator=self.draws)] = torch.arange(b.games) * M // b.games
        p = part[b.g]
        return p.argsort(stable=True).split(torch.bincount(p, minlength=M).tolist())

    def gain(self, w, b):
        """Mean over the batch's decisions of (new / old probability of the action played - 1) * advantage, minus the batch's mean and over its spread"""
        with torch.no_grad():
            logp, _ = self.on(w, b)
            ratio = (logp - b.old).gather(1, b.action[:, None])[:, 0].double().exp()
            return ((ratio - 1) * ((b.adv - b.mean) / b.spread).double())

    def train(self, w, rounds, schedule, rate, copy=None, avg_from=0, reading=None, gauge=()):
        """ROUNDS updates from the weights W. schedule(t): pull and share in round t; rate(t). copy: weights, None for uniform play until the first copy. reading(t, w, average) after
        every round. Adam and the average begin here. Returns the last weights, the average, the spreads and the gauge's readings"""
        o = self.o
        w, start = w.clone(), w
        m, v, steps = torch.zeros_like(w), torch.zeros_like(w), 0
        average = w.clone() if avg_from == 0 else None
        spreads, gauges = [], []
        for t in range(1, rounds + 1):
            alpha, share = schedule(t)
            lr = rate(t)
            b = self.play(w, o["games"], self.draws, self.masks)
            toward = self.reference(copy, share, b)
            spreads.append(b.spread.item())
            old = w.clone() if t in gauge else None
            for _ in range(o["passes"]):
                for rows in self.minibatches(b):
                    w.requires_grad_(True)
                    g, = torch.autograd.grad(self.loss(w, b, rows, toward, alpha), w)
                    w.requires_grad_(False)
                    g = g * (L.NORM / (g.norm() + 1e-6)).clamp_max(1.0)
                    steps += 1
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    w.sub_(lr * (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.999 ** steps)).sqrt() + 1e-8))
            if t in gauge:
                gauges.append((t, *self.measure(old, w, b, t)))
            if average is None and t >= avg_from:
                average = w.clone()
            elif average is not None:
                average.mul_(o["avg"]).add_(w, alpha=1 - o["avg"])
            if t % o["every"] == 0:
                copy = w.clone()
            if reading:
                reading(t, w, average, start)
        return w, average, spreads, gauges

    def measure(self, old, new, b, t):
        """own, other, and how many decisions each rests on"""
        draws, masks, total, count = stream("gauge", self.seed, t), stream("gauge's disguises", self.game.name, self.seed, t), [], 0
        games = OTHER * b.games
        parts = [self.play(old, min(CHUNK, games - k), draws, masks) for k in range(0, games, CHUNK)]
        n = sum(len(x.adv) for x in parts)
        mean = sum(x.adv.double().sum() for x in parts) / n
        spread = (sum(((x.adv.double() - mean) ** 2).sum() for x in parts) / n).sqrt()
        for x in parts:
            x.mean, x.spread = mean, spread
        return self.gain(new, b).mean().item(), (sum(self.gain(new, x).sum() for x in parts) / n).item(), len(b.adv), n


# ---------------------------------------------------------------- parts


class Notes:
    """Rows of STEM.csv, and the kept policies"""

    def __init__(self, learner, o):
        self.l, self.rows, self.index, self.data, self.o = learner, [], [], [], o

    def read(self, part, branch, t, who, w, keep):
        q = self.l.policies(w)
        g = self.l.game
        self.rows.append((self.l.seed, part, branch, t, who, g.nash_convs(q).mean().item(), g.nash_convs(g.unfolded(q)).mean().item()))
        if keep:
            self.index.append([part, branch, who, self.l.seed, t])
            self.data.append(q)

    def value(self, what, part, branch, t, x, y=None):
        self.rows.append((self.l.seed, part, branch, t, what, x, y))


def write(stem, notes, o, name, state=None):
    index, data = [k for n in notes for k in n.index], [q for n in notes for q in n.data]
    x = torch.stack(data).contiguous()
    with open(stem + ".f64", "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=name, settings=o, shape=list(x.shape), index=index), f)
    if state is not None:
        torch.save(state, stem + ".pt.tmp")
        os.replace(stem + ".pt.tmp", stem + ".pt")
    with open(stem + ".tmp", "w") as f:
        f.write("game,seed,part,branch,t,what,value,second\n")
        for n in notes:
            for r in n.rows:
                f.write(f"{name}," + ",".join("" if x is None else f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + "\n")
    os.replace(stem + ".tmp", stem + ".csv")


def uniform_play(game):
    q = (game.legal.double() / game.legal.sum(1, keepdim=True))[None]
    return game.nash_convs(q).item(), game.nash_convs(game.unfolded(q)).item()


def trunk(stem, path, seeds, rounds, text):
    game, o, rounds, notes, state = Game(path), options(text), int(rounds), [], {}
    marks = {t for t in range(1, rounds + 1) if t % 100 == 0 or t % 10 == 0 and t >= rounds - 100}
    for seed in map(int, seeds.split(",")):
        l = Learner(game, o, seed)
        n = Notes(l, o)
        notes.append(n)

        def reading(t, w, average, start):
            if t in marks:
                n.read("trunk", "", t, "last", w, t == rounds)
                if average is not None:
                    n.read("trunk", "", t, "avg", average, t == rounds)
        w, average, spreads, gauges = l.train(l.net.start(seed), rounds, lambda t: (o["alpha"], o["share"]), lambda t: o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, rounds - 1)),
                                              avg_from=o["avg_from"], reading=reading, gauge=range(rounds - 90, rounds + 1, 10) if o["gauge"] else ())
        n.value("uniform", "trunk", "", 0, *uniform_play(game))
        for t, s in enumerate(spreads, 1):
            n.value("spread", "trunk", "", t, s)
        for t, own, other, a, b in gauges:
            n.value("own", "trunk", "", t, own, float(a))
            n.value("other", "trunk", "", t, other, float(b))
        state[seed] = dict(last=w, average=average, draws=l.draws.get_state(), masks=l.masks.get_state())
    write(stem, notes, o, game.name, state)


def branch(l, name, state, reading=None):
    """One branch: its two parts"""
    o = l.o
    l.draws.set_state(state["draws"])
    l.masks.set_state(state["masks"])
    ease = {"keep": False, "pull+share": True}[name]
    e = dict(alpha=o["alpha"], share=o["share"], alpha_end=o["alpha"] * (FIFTH if ease else 1), share_end=LAST_SHARE if ease else o["share"], fall=FALL)
    rate, w, spreads = o["rate"] * o["end"], state["average"], []
    for part, rounds, schedule in (("first", FALL, lambda t: N.eased(e, t)), ("second", HOLD, lambda t: (e["alpha_end"], e["share_end"]))):
        see = (lambda t, *x, part=part: reading(part, t, *x)) if reading else None
        _, w, s, _ = l.train(w, rounds, schedule, lambda t: rate, copy=w, reading=see)
        spreads.append(s)
    return w, spreads


def branches(stem, path, trunk_path, seeds, text):
    game, o, notes, state = Game(path), options(text), [], torch.load(trunk_path)
    for seed in map(int, seeds.split(",")):
        l = Learner(game, o, seed)
        n = Notes(l, o)
        notes.append(n)
        for name in BRANCHES:
            def reading(part, t, w, average, start):
                if part == "first" and t == FALL:
                    n.read(part, name, t, "avg", average, False)
                    n.read(part, name, t, "last", w, False)
                if part == "second" and t in JUDGED:
                    n.read(part, name, t, "avg", average, True)
                    n.read(part, name, t, "last", w, True)
                    past = o["avg"] ** t
                    n.read(part, name, t, "fresh", (average - past * start) / (1 - past), False)
            _, spreads = branch(l, name, state[seed], reading)
            for part, s in zip(("first", "second"), spreads):
                for t, x in enumerate(s, 1):
                    n.value("spread", part, name, t, x)
    write(stem, notes, o, game.name)


def policies(stem):
    """{(part, branch, who, seed, round): policies by disguise} of one part"""
    m = json.load(open(stem + ".json"))
    x = torch.frombuffer(bytearray(open(stem + ".f64", "rb").read()), dtype=torch.float64).view(m["shape"])
    return {tuple(k): q for k, q in zip(m["index"], x)}


def mixture(game, qs):
    """What the average of the policies' plans plays: each weighted by the player's own reach"""
    x = sum(game.plans(q) for q in qs)[:, :-1].view(len(qs[0]), game.NI, game.A)
    total = x.sum(2, keepdim=True)
    return torch.where(total > 0, x / total.clamp_min(1e-300), game.legal.double() / game.legal.sum(1, keepdim=True))


def merged(out, path, stem):
    """Amendment 13: NashConv of both seeds' policies averaged, under the same disguise"""
    game, d = Game(path), policies(stem)
    seeds = sorted({k[3] for k in d})
    with open(out + ".tmp", "w") as f:
        f.write("game,branch,t,who,merged,merged_nofold\n")
        for part, name, who, seed, t in d:
            if part == "second" and seed == seeds[0]:
                q = mixture(game, [d[part, name, who, s, t] for s in seeds])
                f.write(f"{game.name},{name},{t},{who},{game.nash_convs(q).mean():.17g},{game.nash_convs(game.unfolded(q)).mean():.17g}\n")
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(trunk=trunk, branches=branches, merged=merged)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
