"""Topic 80: a small network that learns "four against four" by self-play, on four fixed draws or on a new one every game            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t80_learn.py trunk DIR ARM PULL SEED [SETTINGS]       from the start -> DIR/trunk.csv, .json with .f32 (policies), .pt (weights, where branches begin), gauge.csv
    python t80_learn.py keep DIR ARM PULL SEED [SETTINGS]        300 more passes from DIR/trunk.pt, everything kept -> DIR/keep.*
    python t80_learn.py eased DIR ARM PULL SEED [SETTINGS]       the same with the pull and the share eased off -> DIR/eased.*
Started by t80_run.py from the pinned copies. Prints no result, only seconds. A part's .csv is written last, so that it marks a finished part.

THE UPDATE is t52_learn.py's, by inheritance: its loss with old:1 (the whole policy part, the pull included, over the spread of the advantages), its network, its start. Self-play with the policy at the pass's
start, both seats learning from the same games; lambda 0.95, clip 0.2, 16 minibatches of whole games, Adam begun with the run, the gradient's norm at most 1, a copy of the network every 100 passes with 5% of
even play in it, weights averaged beside it from pass 200 on (0.99 a pass). New here: the game, and that every kind of random number has a stream of its own.

ARMS. new: every game its own draw. four: the run's own four draws, one of them by chance in every game. new4: `new` with each batch used four times, 800 passes' schedule stopped at 400. table: `four` with a row
of logits and a value for each of the 4 x 106 places in place of the network, rate 0.003333 as every table since topic 29. wide: `new` with 256 units a layer, only if the coordinator asks for it.
With four draws there are only 424 different rows, so the network is called once for each and its answers are handed to the decisions: the same numbers up to rounding.

A ROW is a decision: the draw from the player's own side (seat 2 sees the table turned over with the sign changed), who is left on both sides, own side first. REWARDS: each round's number / 3 is paid in the round it
is won, and a value is of what is still to come. The network doesn't see what the rounds before have brought; paid at the end, that would be noise in every later advantage.

READINGS, last and averaged weights: every 25th pass, and every 10th from 360 to 400. The error (both best answers' gains, exact) on the 256 test draws, on the 40 draws of the *Four* runs, and on the run's own
four. Policies on all these draws every 100th pass, .f32: readings x draws x 2 seats x 53 states x 4 fighters, as in t80_core.py; .json has the readings' names. The table is asked only about its own four.

GAUGE, passes 100, 200, ... of the gate's `new` and `four`. small: the run's own update. large: from the same weights, Adam and batch, four passes at three times the rate, thrown away. For each decision
(new / old chance of the move played - 1) x (advantage less the set's mean) / the set's spread; `own`: mean over the batch, `fresh`: over 20 times as many games played for this by the policy before the update.
`exact`: the same without luck, in payoffs (divide by `fresh_spread` to set it beside `fresh`), on 2,000 new draws, with `four` on its own four; `exact_se` is the scatter of the draws. The gauge has its own random
numbers and changes nothing in the run.

BRANCHES, as topic 52's `keep` and `pull+share`: both start from the trunk's averaged weights, also the first copy, with a new Adam, a new average that begins as these weights, the trunk's random streams, rate
0.0001. 200 passes in which `eased` lets the pull fall to a fifth in a straight line and the share to 0.5% by a constant factor, a copy after 100. Then 100 passes at the end values, again from the branch's own
average, with a new Adam, a new average and that as the copy. Readings in these at 20, 40, ... 100.

STOPPED AND STARTED AGAIN: a trunk leaves everything it needs in DIR/state.pt every 100 passes and goes on from there, to the same bit.

SETTINGS, key:value,... for tests: games, rounds, stop, gauge, width, every, avg_from, double, quit (ends after that pass, as if stopped).
"""

import ctypes
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import torch
import t52_learn as T                                                       # sets idle priority and one thread, no graphics card
import t80_core as G

L, N = T.L, T.N
ARMS = dict(new={}, four=dict(four=1), new4=dict(passes=4, stop=400), table=dict(four=1, table=1, rate=0.003333), wide=dict(width=256))
DEFAULTS = T.DEFAULTS | dict(games=4000, passes=1, old=1, four=0, table=0, rounds=800, stop=0, quit=0)
PLACES, DECISIONS, CHUNK = 2 * G.STATES, 6, 8000
STEP, TIMES, NEW_DRAWS = 3, 4, 2000                                         # the gauge's large step: three times the rate, four passes; its draws without luck
NEXT, SEES = torch.tensor(G.NEXT), torch.tensor(G.SEES)
THERE = torch.tensor(G.SIDES) > 0


def views(M):
    """Both seats' tables, n x 2 x 16"""
    return torch.stack([M.flatten(1), -M.transpose(1, 2).flatten(1)], 1)


def inputs(M):
    """What the network sees at every place of every draw: n x 2 seats x 53 states x 24"""
    return torch.cat([views(M)[:, :, None].expand(-1, -1, G.STATES, -1), SEES.to(M)[None].expand(len(M), -1, -1, -1)], 3)


class Rows:
    """The table: its own logits and value for every place, no matter what the inputs say"""

    def __init__(self, places, real):
        self.places, self.real = places, real

    def start(self, seed):
        return torch.zeros(5 * self.places, dtype=self.real)

    def __call__(self, w, x):
        return w[:4 * self.places].view(-1, 4), w[4 * self.places:]


class Learner(T.Learner):
    def __init__(self, arm, pull, seed, **more):
        o = self.o = DEFAULTS | dict(alpha=pull) | ARMS[arm] | more
        self.arm, self.seed, self.real = arm, seed, torch.float64 if o["double"] else torch.float32
        self.pool = torch.tensor(G.draws(4, "four", seed), dtype=torch.float64) if o["four"] else None
        self.net = Rows(4 * PLACES, self.real) if o["table"] else T.Net(24, 4, o["width"], self.real)
        if o["four"]:
            self.places, self.legal = inputs(self.pool).to(self.real).view(-1, 24), THERE.expand(4, -1, -1, -1).reshape(-1, 4)
        self.streams = {k: T.stream("t80", k, seed) for k in ("draws", "luck", "order")}
        self.gauge_seconds = 0.0
        assert o["games"] % T.M == 0

    # ---------------------------------------------------------------- the network's answers

    def answer(self, w, x, legal):
        logits, v = self.net(w, x)
        return torch.log_softmax(torch.where(legal, logits, L.MASKED), 1), v

    def table(self, w):
        return self.answer(w, self.places, self.legal)

    def on(self, w, b, rows=None):
        """Log-policy and value on (some) decisions of a batch"""
        if self.pool is not None:
            logp, v = self.table(w)
            i = b.place if rows is None else b.place[rows]
            return logp[i], v[i]
        return self.answer(w, b.x, b.legal) if rows is None else self.answer(w, b.x[rows], b.legal[rows])

    def policies(self, w, M):
        """The play on these draws, in double precision and t80_core's shape"""
        with torch.no_grad():
            legal = THERE.expand(len(M), -1, -1, -1)
            logits, _ = self.net(w, inputs(M).to(self.real).view(-1, 24))
            return torch.softmax(torch.where(legal, logits.double().view(-1, 2, G.STATES, 4), -math.inf), 3)

    # ---------------------------------------------------------------- play

    def play(self, w, games, draws, luck):
        """Games between copies of the network; what it answered on the way is kept in the rows, six for each game: by round, then by seat"""
        b, four, all_ = T.Batch(), self.pool is not None, torch.arange(games)
        with torch.no_grad():
            u = torch.rand(games, 3, 2, dtype=torch.float64, generator=luck)
            if four:
                which = torch.randint(4, (games,), generator=draws)
                M, (table_p, table_v), place = self.pool[which], self.table(w), torch.empty(games, 3, 2, dtype=torch.long)
            else:
                M = 2 * torch.rand(games, 4, 4, dtype=torch.float64, generator=draws) - 1
                x = torch.empty(games, 3, 2, 24, dtype=self.real)
                x[..., :16] = views(M)[:, None]
            state, legal = torch.zeros(games, dtype=torch.long), torch.empty(games, 3, 2, 4, dtype=torch.bool)
            logp, value, action = torch.empty(games, 3, 2, 4, dtype=self.real), torch.empty(games, 3, 2, dtype=self.real), torch.empty(games, 3, 2, dtype=torch.long)
            won = torch.empty(games, 3, dtype=torch.float64)
            for k in range(3):
                legal[:, k] = THERE[:, state].transpose(0, 1)
                if four:
                    place[:, k] = (which * PLACES + state)[:, None] + torch.tensor([0, G.STATES])
                    logp[:, k], value[:, k] = table_p[place[:, k]], table_v[place[:, k]]
                else:
                    x[:, k, :, 16:] = SEES[:, state].transpose(0, 1).to(self.real)
                    lp, v = self.answer(w, x[:, k].reshape(-1, 24), legal[:, k].reshape(-1, 4))
                    logp[:, k], value[:, k] = lp.view(-1, 2, 4), v.view(-1, 2)
                c = logp[:, k].double().exp().cumsum(2)
                a = action[:, k] = (u[:, k, :, None] * c[..., -1:] >= c).sum(2)
                won[:, k] = M[all_, a[:, 0], a[:, 1]] / 3
                state = NEXT[state, a[:, 0], a[:, 1]]
            reward = torch.stack([won, -won], 2).to(self.real)
            adv, after, later = torch.empty_like(value), 0.0, 0.0
            for k in (2, 1, 0):
                after = adv[:, k] = reward[:, k] + later - value[:, k] + L.LAMBDA * after
                later = value[:, k]
        b.games, b.M, b.g, b.won = games, M, all_.repeat_interleave(DECISIONS), won
        b.old, b.legal, b.action, b.value, b.adv = logp.view(-1, 4), legal.view(-1, 4), action.view(-1), value.view(-1), adv.view(-1)
        if four:
            b.place = place.view(-1)
        else:
            b.x = x.view(-1, 24)
        b.ret = b.adv + b.value
        b.mean = b.adv.mean()
        b.spread = ((b.adv - b.mean) ** 2).mean().sqrt() + 1e-8
        return b

    # ---------------------------------------------------------------- the update

    def reference(self, copy, share, b):
        """The copy's log-policy on the batch's decisions, with a share of even play"""
        with torch.no_grad():
            if copy is None:
                return torch.log_softmax(torch.where(b.legal, 0.0, L.MASKED).to(self.real), 1)
            logp, _ = self.on(copy, b)
            return torch.where(b.legal, ((1 - share) * logp.exp() + share * b.legal.to(self.real) / b.legal.sum(1, keepdim=True)).log(), logp) if share else logp

    def minibatches(self, b, order):
        """The rows of each minibatch: whole games, in a new order"""
        return ((torch.randperm(b.games, generator=order).view(T.M, -1, 1) * DECISIONS) + torch.arange(DECISIONS)).flatten(1)

    def update(self, s, b, toward, alpha, rate, passes, order):
        """Moves the weights in s, and Adam's memory with them"""
        w, m, v = s["w"], s["m"], s["v"]
        for _ in range(passes):
            for rows in self.minibatches(b, order):
                w.requires_grad_(True)
                g, = torch.autograd.grad(self.loss(w, b, rows, toward, alpha), w)
                w.requires_grad_(False)
                g = g * (L.NORM / (g.norm() + 1e-6)).clamp_max(1.0)
                s["steps"] += 1
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                w.sub_(rate * (m / (1 - 0.9 ** s["steps"])) / ((v / (1 - 0.999 ** s["steps"])).sqrt() + 1e-8))

    def begin(self, w, copy=None):
        """Where a training stands. copy: weights, None for even play until the first copy"""
        return dict(t=0, w=w.clone(), m=torch.zeros_like(w), v=torch.zeros_like(w), steps=0, average=None, copy=copy)

    def train(self, s, upto, schedule, rate, avg_from=0, reading=None, gauge=()):
        """From pass s["t"] + 1 to `upto`. schedule(t): pull and share in pass t; rate(t). reading(t, last weights, average) after every pass; gauge: the passes read by it -> its rows"""
        out = []
        if s["average"] is None and avg_from == 0:
            s["average"] = s["w"].clone()
        while s["t"] < upto:
            t = s["t"] = s["t"] + 1
            (alpha, share), lr = schedule(t), rate(t)
            b = self.play(s["w"], self.o["games"], self.streams["draws"], self.streams["luck"])
            toward = self.reference(s["copy"], share, b)
            before = {k: x.clone() if torch.is_tensor(x) else x for k, x in s.items() if k in ("w", "m", "v", "steps")} if t in gauge else None
            self.update(s, b, toward, alpha, lr, self.o["passes"], self.streams["order"])
            if before:
                begun = time.process_time()
                out += self.measure(before, s["w"], b, toward, alpha, lr, t)
                self.gauge_seconds += time.process_time() - begun
            if s["average"] is not None:
                s["average"].mul_(self.o["avg"]).add_(s["w"], alpha=1 - self.o["avg"])
            elif t >= avg_from:
                s["average"] = s["w"].clone()
            if t % self.o["every"] == 0:
                s["copy"] = s["w"].clone()
            if reading:
                reading(t, s["w"], s["average"])
        return out

    def measure(self, before, small, b, toward, alpha, rate, t):
        """The gauge's two rows for pass t"""
        own_stream = lambda k: T.stream("t80", "gauge", k, self.seed, t)      # noqa: E731
        old = before["w"].clone()
        self.update(before, b, toward, alpha, STEP * rate, TIMES, own_stream("order"))
        draws, luck, games = own_stream("draws"), own_stream("luck"), T.OTHER * b.games
        fresh = [self.play(old, min(CHUNK, games - k), draws, luck) for k in range(0, games, CHUNK)]
        n = sum(len(x.adv) for x in fresh)
        mean = sum(x.adv.double().sum() for x in fresh) / n
        spread = (sum(((x.adv.double() - mean) ** 2).sum() for x in fresh) / n).sqrt()
        for x in fresh:
            x.mean, x.spread = mean, spread
        M = self.pool if self.pool is not None else 2 * torch.rand(NEW_DRAWS, 4, 4, dtype=torch.float64, generator=own_stream("exact")) - 1
        was, out = self.policies(old, M), []
        for step, w in (("small", small), ("large", before["w"])):
            e = G.exact_gain(M, was, self.policies(w, M))
            out.append(dict(t=t, step=step, own=self.gain(w, b).mean().item(), fresh=(sum(self.gain(w, x).sum() for x in fresh) / n).item(), own_spread=b.spread.item(), fresh_spread=spread.item(),
                            exact=e.mean().item(), exact_se=(e.std() / len(e) ** 0.5).item() if self.pool is None else 0.0, decisions=len(b.adv), fresh_decisions=n))
        return out


# ---------------------------------------------------------------- parts


class Notes:
    """The rows of a part's .csv, and the kept policies"""

    def __init__(self, l):
        self.l, self.rows, self.index, self.data = l, [], [], []
        if l.o["table"]:
            self.M, self.sets = l.pool, {"own": (0, 4)}
        else:
            self.M, self.sets = torch.tensor(G.scored(), dtype=torch.float64), dict(G.SETS)
            if l.o["four"]:
                self.sets["own"] = G.own_four(l.seed)

    def read(self, part, t, who, w, keep):
        q = self.l.policies(w, self.M)
        e = G.error(self.M, q)
        self.rows += [(part, t, who, k, e[a:b].mean().item()) for k, (a, b) in self.sets.items()]
        if keep:
            self.index.append([part, t, who])
            self.data.append(q.float())


def write(path, text):
    """In one step, so that a file that is there is whole"""
    with open(path + ".tmp", "w", newline="\n") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def save(path, x):
    torch.save(x, path + ".tmp")
    os.replace(path + ".tmp", path)


def table_of(rows, head):
    return head + "\n" + "".join(",".join(f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in rows)


def finish(folder, name, notes, weights):
    l = notes.l
    save(f"{folder}/{name}.pt", weights)
    x = torch.stack(notes.data).contiguous()
    with open(f"{folder}/{name}.f32", "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), 4 * x.numel()))
    write(f"{folder}/{name}.json", json.dumps(dict(arm=l.arm, seed=l.seed, settings=l.o, sets=notes.sets, shape=list(x.shape), index=notes.index, axes="reading, draw, seat, state, fighter; states and fighters as in t80_core.LEFT")))
    write(f"{folder}/{name}.csv", table_of(notes.rows, "part,t,who,set,error"))


def trunk(folder, arm, pull, seed, pause=None, **more):
    """`pause(seconds)` is called after every 100 passes, when everything is on disk"""
    if os.path.exists(f"{folder}/trunk.csv"):
        return
    l = Learner(arm, pull, seed, **more)
    o, n, begun = l.o, Notes(l), time.process_time()
    end, state = o["stop"] or o["rounds"], f"{folder}/state.pt"
    s, gauge, took = l.begin(l.net.start(seed)), [], dict(all=0.0, read=0.0, gauge=0.0)
    if os.path.exists(state):
        k = torch.load(state)
        s, gauge, took, n.rows, n.index, n.data = (k[x] for x in ("s", "gauge", "took", "rows", "index", "data"))
        for x, y in k["streams"].items():
            l.streams[x].set_state(y)

    def reading(t, w, average):
        if t % 25 == 0 or t % 10 == 0 and 360 <= t <= 400:
            a = time.process_time()
            for who, x in (("last", w), ("avg", average)):
                if x is not None:
                    n.read("trunk", t, who, x, t % 100 == 0)
            took["read"] += time.process_time() - a
    while s["t"] < end:
        upto = min(end, s["t"] - s["t"] % 100 + 100)
        gauge += l.train(s, upto, lambda t: (o["alpha"], o["share"]), lambda t: o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, o["rounds"] - 1)), avg_from=o["avg_from"], reading=reading,
                         gauge=range(100, end + 1, 100) if o["gauge"] else ())
        took["all"] += time.process_time() - begun
        took["gauge"] += l.gauge_seconds
        begun, l.gauge_seconds = time.process_time(), 0.0
        save(state, dict(s=s, gauge=gauge, took=took, rows=n.rows, index=n.index, data=n.data, streams={k: x.get_state() for k, x in l.streams.items()}))
        if s["t"] == o["quit"]:
            return
        if pause:
            pause()
    if gauge:
        write(f"{folder}/gauge.csv", table_of([r.values() for r in gauge], ",".join(gauge[0])))
    finish(folder, "trunk", n, dict(last=s["w"], average=s["average"], streams={k: x.get_state() for k, x in l.streams.items()}, took=took))
    os.remove(state)
    return took


def branch(folder, name, arm, pull, seed, fall=None, see=None, **more):
    """`keep` or `eased`, from the trunk in the folder. fall: the pull and the share at the end, instead of the branch's own; see(part, t, last, average): for tests"""
    if os.path.exists(f"{folder}/{name}.csv"):
        return
    l, k = Learner(arm, pull, seed, **more), torch.load(f"{folder}/trunk.pt")
    for x, y in k["streams"].items():
        l.streams[x].set_state(y)
    o, n, begun, w = l.o, Notes(l), time.process_time(), k["average"]
    fall = fall or {"keep": (o["alpha"], o["share"]), "eased": (o["alpha"] * T.FIFTH, T.LAST_SHARE)}[name]
    e = dict(alpha=o["alpha"], share=o["share"], alpha_end=fall[0], share_end=fall[1], fall=T.FALL)
    for part, passes, schedule in (("first", T.FALL, lambda t: N.eased(e, t)), ("second", T.HOLD, lambda t: fall)):
        def reading(t, last, average):
            if part == "first" and t % 100 == 0 or part == "second" and t in T.JUDGED:
                for who, x in (("last", last), ("avg", average)):
                    n.read(part, t, who, x, t % 100 == 0)
            if see:
                see(part, t, last, average)
        s = l.begin(w, copy=w)
        l.train(s, passes, schedule, lambda t: o["rate"] * o["end"], reading=reading)
        w = s["average"]
    took = dict(all=time.process_time() - begun)
    finish(folder, name, n, dict(last=s["w"], average=w, took=took))
    return took


if __name__ == "__main__":
    what, folder, arm, pull, seed, *text = sys.argv[1:]
    more = {k: type(DEFAULTS[k])(float(x)) for k, x in (y.split(":") for y in ",".join(text).split(",") if y)}
    os.makedirs(folder, exist_ok=True)
    trunk(folder, arm, float(pull), int(seed), **more) if what == "trunk" else branch(folder, what, arm, float(pull), int(seed), **more)
    print(f"cpu {time.process_time():.2f}")
