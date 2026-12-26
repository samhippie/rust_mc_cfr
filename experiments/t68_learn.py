"""Topic 68: topic 52's trainer with 64 disguises that come back, with a table, and with policies kept on the way            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    python t68_learn.py run STEM GAME.json SEEDS ROUNDS SETTINGS [STOP]        -> STEM.f64 with STEM.json (policies), STEM.pt (the last weights and the averaged ones), STEM.csv (readings; written last)

Started by t68_runs.py. Prints no result. STOP ends the run after that round of the ROUNDS, by which the rate falls (for tests and timing).

Everything that isn't named here is t52_learn.py's, which is imported and not changed: the play, the update, the loss, the copy every 100 rounds, the averaged weights, the random numbers.
New SETTINGS, both off by default:
  many   how many disguises a run has. They are drawn once, by game and seed, from a stream of their own. Each game takes one of them, all alike likely, from another stream of its own. So the deals are the same as with
         `one:1` and `one:0`. 0: as in topic 52, a new disguise every game or, with `one:1`, one for the whole run
  kind   net | table: a logit for each move and a value for each place, all 0 at the start, in place of the network. Needs one:1, as it doesn't see the disguise
`play` is t52_learn.py's word for word, but for the line that draws the disguises. t68_tests.py compares it, and whole runs with topic 52's stored ones.

THE PULL. With old:1 the loss is (alpha * KL - gain) / spread: both are in payoffs, whose range is 2 in the game files. So alpha is the pull in payoffs, whatever the spread does. With old:0 it is alpha * spread.
The spread of each round is a row of STEM.csv, `strength` the pull in payoffs in that round.

POLICIES are kept after every 100th round, of the last weights (`last`) and of the averaged ones (`avg`, from round 200 on). index: [set, who, seed, round]. set `own`: under the disguises that count for the setting, the one,
the run's own 64, or with new disguises the 64 unseen ones, which are the same for all runs. set `unseen`: with many:64, under those 64 unseen ones, too.
"""

import ctypes
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import torch
import t52_learn as T                                                       # sets idle priority, one thread and one logical processor (T52_CORE)

L, DIM, stream = T.L, T.DIM, T.stream
HERE = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
for m in (T, T.N, T.L):
    assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == HERE, m.__file__
DEFAULTS = T.DEFAULTS | dict(many=0, kind="net")
EACH = 100


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        o[k] = type(o[k])(w)
    assert o["kind"] in ("net", "table") and not (o["one"] and o["many"]) and (o["kind"] == "net" or o["one"]), text
    return o


class Flat:
    """A table in the network's place: the weights are the logits, place by place, then the values. It is only ever asked about all places in their order"""

    def __init__(self, game, real):
        self.NI, self.A, self.real = game.NI, game.A, real

    def start(self, seed):
        return torch.zeros(self.NI * (self.A + 1), dtype=self.real)

    def __call__(self, w, x):
        assert len(x) == self.NI
        logits, values = w.split([self.NI * self.A, self.NI])
        return logits.view(self.NI, self.A), values


class Learner(T.Learner):
    def __init__(self, game, o, seed):
        super().__init__(game, o, seed)
        self.own = None
        if o["many"]:
            self.own = torch.randn(o["many"], DIM, generator=stream("many disguises", o["many"], game.name, seed)).to(self.real)
            self.masks = stream("which of the disguises", o["many"], game.name, seed)
        if o["kind"] == "table":
            self.net = Flat(game, self.real)

    def dress(self, games, masks):
        """The disguise of each game, None with one for the whole run"""
        if self.o["one"]:
            return None
        if self.own is not None:
            return self.own[torch.randint(len(self.own), (games,), generator=masks)]
        return torch.randn(games, DIM, generator=masks).to(self.real)

    def play(self, w, games, draws, masks):
        """t52_learn.Learner.play, with `dress` in it"""
        game, A = self.game, self.game.A
        with torch.no_grad():
            disguise = self.dress(games, masks)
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

    def under(self, w, disguises):
        """The policy under each of these disguises, in double precision"""
        kept, self.unseen = self.unseen, disguises
        try:
            return self.policies(w)
        finally:
            self.unseen = kept


class Enough(Exception):
    pass


def run(stem, path, seeds, rounds, text, stop=0):
    game, o, rounds, stop = T.Game(path), options(text), int(rounds), int(stop)
    index, data, rows, state = [], [], [], {}
    for seed in map(int, seeds.split(",")):
        l, spreads = Learner(game, o, seed), []
        sets = dict(own=l.own, unseen=l.unseen) if o["many"] else dict(own=l.unseen)
        batch = l.batch

        def watched(*x):
            b = batch(*x)
            spreads.append(b.spread.item())                                # one batch is played a round
            return b
        l.batch = watched

        def reading(t, w, average, start):
            if t % EACH == 0:
                for who, x in (("last", w), ("avg", average)):
                    for name, d in sets.items() if x is not None else ():
                        q = l.under(x, d)
                        index.append([name, who, seed, t])
                        data.append(q)
                        rows.append((seed, t, f"{who} {name}", game.nash_convs(q).mean().item(), game.nash_convs(game.unfolded(q)).mean().item()))
            if t == (stop or rounds):
                state[seed] = dict(last=w.clone(), average=None if average is None else average.clone())
                if stop:
                    raise Enough
        try:
            l.train(l.net.start(seed), rounds, lambda t: (o["alpha"], o["share"]), lambda t: o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, rounds - 1)), avg_from=o["avg_from"], reading=reading)
        except Enough:
            pass
        assert len(spreads) == (stop or rounds)
        rows.append((seed, 0, "uniform", *T.uniform_play(game)))
        rows += [(seed, t, "spread", s, o["alpha"] * (1 if o["old"] else s)) for t, s in enumerate(spreads, 1)]
    if data:
        x = torch.stack(data).contiguous()
        with open(stem + ".f64", "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
        with open(stem + ".json", "w") as f:
            json.dump(dict(game=game.name, settings=o, text=text, rounds=rounds, shape=list(x.shape), index=index), f)
    torch.save(state, stem + ".pt.tmp")
    os.replace(stem + ".pt.tmp", stem + ".pt")
    with open(stem + ".tmp", "w") as f:
        f.write("game,seed,t,what,value,second\n")                         # second: without the folds that can't be right; for `spread` the pull's strength in payoffs
        for r in rows:
            f.write(f"{game.name}," + ",".join(f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + "\n")
    os.replace(stem + ".tmp", stem + ".csv")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(run=run)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
