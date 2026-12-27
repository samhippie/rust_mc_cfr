"""Follow-up F23 of batch 13: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b13-f23/bin, by b13_f23_runs.py. Prints no result

    python b13_f23_learn.py train STEM JOB        t89_part2_learn.py's `train`; the job has `extra` beside

b13_f23_trainer.py is the trainer with one hook a pass; `More` is what hangs on it. What an extra step is: b13_f23_core.py.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import b13_f23_core as C                                                    # moves b12_f18_core's HOME, so it has to come first
import t89_part2_learn as T
import b13_f23_trainer as G

R, L, N, V, torch = T.R, T.L, T.N, T.V, T.torch
assert R.BIN == str(C.HOME / "bin").replace("\\", "/") and os.path.normcase(os.path.dirname(os.path.abspath(G.__file__))) == os.path.normcase(os.path.abspath(R.BIN)) and G.L is L
plain, LAST = N.learn, {}


def dealt(places, games, aims, part, orders, many, NI):
    """One round's minibatches, all runs side by side as the trainer's `touched` has them: places (runs x n, filled up with place 0 and visits of 0), visits, sums of the aims. orders: each run's shuffled games"""
    out = []
    for place, game, aim, order in zip(places, games, aims, orders):
        of = torch.empty_like(order); of[order] = part
        key, slot = torch.unique(of[game] * NI + place, return_inverse=True)
        n = len(key)
        total = torch.zeros(n, dtype=aim.dtype).index_add_(0, slot, aim)
        sizes = torch.bincount(key // NI, minlength=many).tolist()
        out.append([x.split(sizes) for x in (key % NI, torch.bincount(slot, minlength=n).to(aim.dtype), total)])
    for m in range(many):
        most = max(len(run[0][m]) for run in out)
        yield tuple(torch.stack([torch.cat([run[k][m], run[k][m].new_zeros(most - len(run[k][m]))]) for run in out]) for k in range(3))


def loss_of(logits, values, legal, held, visits, sums, size):
    """Each run's loss. size: 0.1 / spread by run"""
    n = visits.sum(1)
    logp = torch.log_softmax(torch.where(legal, logits, L.MASKED), 2)
    return L.VALUE * (visits * values * values - 2 * sums * values).sum(1) / n + size * (visits * (logp.exp() * (logp - held)).sum(2)).sum(1) / n


class More:
    """The extra rounds and all they remember"""

    def __init__(self, game, seeds, kind, rounds, save=()):
        self.game, self.seeds, self.every, self.rounds, self.save = game, seeds, C.KINDS[kind], rounds, save
        self.dice = [torch.Generator().manual_seed(C.DICE + s) for s in seeds]
        self.memory, self.steps, self.past, self.kept, self.rows, self.first = None, 0, [], {}, [], None

    def play(self, model, inputs):
        """The log-policy everywhere"""
        with torch.no_grad():
            model.x = inputs
            return torch.log_softmax(torch.where(self.game.legal, model()[0], L.MASKED), 2)

    def __call__(self, t, old, played, spread, rate, model, inputs, everything):
        if self.first is None:
            self.first = [x[0].place.clone() for x in played]
        self.past.append([(x[0].place, x[0].game, x[2]) for x in played])   # places, numbers of the games, aims of this pass
        if t % self.every == 0:
            self.rounds_over(t, old, spread, rate, model, inputs, everything)
            self.past = []
        if t in self.save:
            m, v = self.memory or ([], [])
            self.kept[t] = dict(m=[x.clone() for x in m], v=[x.clone() for x in v], steps=self.steps)

    def rounds_over(self, t, old, spread, rate, model, inputs, everything):
        NI, batch = self.game.NI, int(self.past[0][0][1].max()) + 1
        assert all(int(run[1].max()) + 1 == batch for x in self.past for run in x)
        places, games, aims = (list(x) for x in zip(*[(torch.cat([x[r][0] for x in self.past]), torch.cat([x[r][1] + batch * j for j, x in enumerate(self.past)]), torch.cat([x[r][2] for x in self.past])) for r in range(len(self.seeds))]))
        whole = batch * len(self.past)
        many = whole // C.EACH
        part = torch.arange(whole) * many // whole
        held = self.play(model, inputs)
        for _ in range(self.rounds):
            for batch_ in dealt(places, games, aims, part, [torch.randperm(whole, generator=d) for d in self.dice], many, NI):
                self.step(batch_, held, C.HOLD / spread, rate, model, inputs, everything)
        if self.rounds:
            then, real = self.play(model, inputs), self.game.legal.sum(1) > 1
            for r, s in enumerate(self.seeds):
                n = torch.bincount(places[r], minlength=NI).double()
                far = [(a[r].double().exp() * (a[r] - b[r]).double()).sum(1) for a, b in ((held, then), (old, held))]      # the second: from the start of this pass to the end of its ordinary rounds
                self.rows.append((t, s, self.steps, *(((n * x * here).sum() / (n * here).sum()).item() for x in far for here in (real, torch.ones_like(real))), spread[r].item(), rate))

    def step(self, batch, held, size, rate, model, inputs, everything):
        at, visits, sums = batch
        model.x = inputs[at]
        logits, values = model()
        model.x = inputs
        runs = torch.arange(len(at))[:, None]
        grads = torch.autograd.grad(loss_of(logits, values, self.game.legal[at], held[runs, at], visits, sums, size).sum(), everything)
        shrink = (1.0 / (sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt() + 1e-6)).clamp_max(1.0)
        if self.memory is None:
            self.memory = [torch.zeros_like(p) for p in everything], [torch.zeros_like(p) for p in everything]
        self.steps += 1
        with torch.no_grad():
            for p, g, m, v in zip(everything, grads, *self.memory):
                d = g * shrink.view(-1, *[1] * (p.dim() - 1))
                m.mul_(0.9).add_(d, alpha=0.1); v.mul_(0.999).addcmul_(d, d, value=0.001)
                p.sub_(rate * (m / (1 - 0.9 ** self.steps)) / ((v / (1 - 0.999 ** self.steps)).sqrt() + 1e-8))


def extended(job):
    def learn(game, seeds, *rest, saved=None, **other):
        more = LAST["more"] = More(game, seeds, job["extra"]["kind"], job["extra"]["rounds"], job["save"])
        out = G.learn(game, seeds, *rest, saved=saved, more=more, **other)
        for t, x in more.kept.items():
            saved[t]["extra"] = x
        return out
    return learn


def learn(job, *rest):
    """As t89_part2_learn.learn. Every run and every test that trains goes through `extended`"""
    N.learn = extended(job)
    try:
        return T.learn(job, *rest)
    finally:
        N.learn = plain


def train(stem, text):
    job = json.loads(text)
    N.learn = extended(job)
    T.train(stem, text)
    more = LAST["more"]
    with open(stem + "-extra.csv", "w") as f:
        f.write("t,seed,steps,kl_choices,kl_places,kl_pass_choices,kl_pass_places,spread,rate\n" + "".join(",".join(f"{x:.17g}" if isinstance(x, float) else str(x) for x in r) + "\n" for r in more.rows))
    torch.save(torch.load(stem + ".pt") | dict(first=more.first), stem + ".pt.tmp")
    os.replace(stem + ".pt.tmp", stem + ".pt")
    m = json.load(open(stem + ".json")) | dict(extra=job["extra"] | dict(steps=more.steps))
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert sys.argv[1] == "train" and len(sys.argv) == 4, __doc__
    train(*sys.argv[2:])
    print(f"cpu {time.process_time():.2f}")
