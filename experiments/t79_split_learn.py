"""Topic 79, amendment 16: arm B split into its two parts            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    train(["WHERE/STEM", ...], "GAME.json", [[1], [1]], 1000, ["rate:0.003,brake:4,clip:0", "own:1"])         one text for every arm; t79_split.py names them

t79_learn.py trains arms side by side only if all of them have B's two changes or none. Here each run chooses for itself:

  clip:SIZE     PPO's clip; 0: none
  brake:SIZE    SIZE x KL(policy || play at the pass's start), as in t79_learn.py
  own:1         values from a network of its own (t79_learn.Two's, seeds 5000 + s). own:0: values from the moves' network, as P has them

B is brake, no clip and own:1; P is none of it. Every run carries both networks, and only the values that are used come from one or the other: the other value output gets gradients of exactly 0 and stays as it began.
The gradient limit holds for each of the two networks alone, so with own:0 it is P's.

This file is run from its pinned copy in t79/bin-split, beside unchanged copies of t79/bin's files. THE LOOP is t79_learn.learn's without tables, tries, given weights and games without luck; the loss is t79_learn.loss_of itself.
B and P in one company come out bit for bit as t79_learn.py stored them (t79_split.py test).
"""

import csv
import ctypes
import json
import os
import sys

sys.dont_write_bytecode = True
import t79_learn as T                                                       # sets idle priority and one thread through t45_learn

import torch

L, N, M = T.L, T.N, T.M
HERE = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = T.DEFAULTS | dict(clip=0.2, own=0)
EACH = ("alpha", "rate", "brake", "clip", "own")                            # what may differ between runs that are trained side by side


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        assert k in EACH, k
        o[k] = float(w) if o[k] is None else type(o[k])(w)
    o["rate"] = 0.001 if o["rate"] is None else o["rate"]
    return o


class Clip:
    """Stands for L.CLIP, which the pinned loss uses only as 1 + CLIP and 1 - CLIP: a clip for each run, rounded to single precision last, as PyTorch does with a plain number"""

    def __init__(self, sizes):
        self.sizes = torch.tensor([x or 1e9 for x in sizes], dtype=torch.float64)[:, None]

    def __radd__(self, one):
        return (one + self.sizes).float()

    def __rsub__(self, one):
        return (one - self.sizes).float()


class Both(T.Two):
    """The moves' network with its value output, and the values' own network; own: which of the two values each run uses"""

    def __init__(self, game, seeds, own):
        super().__init__(game, seeds)
        self.own = torch.tensor(own, dtype=torch.bool)[:, None]

    def forward(self):
        logits, shared = self.moves()
        h = self.moves.x
        for k in range(2):
            h = torch.nn.functional.gelu(torch.matmul(h, self.weights[k]) + self.biases[k])
        one = len(self.own) == 1                                            # PyTorch works out a single run's layer with one output another way, up to 3e-8 off; doubled, it takes the way of several runs
        h = torch.matmul(h.repeat(2, 1, 1), self.weights[2].repeat(2, 1, 1))[:1] if one else torch.matmul(h, self.weights[2])
        return logits, torch.where(self.own, (h + self.biases[2])[..., 0], shared)


def learn(game, seeds, passes, settings, stop=0, pause=None):
    """As t79_learn.learn; also `begin` and `end`: all weights at the start and after the last pass"""
    R, usual, o = len(seeds), L.CLIP, {k: v for k, v in settings[0].items() if k not in EACH}
    assert len(settings) == R and all(x[k] == v for x in settings for k, v in o.items())
    alpha, brake = T.column(settings, "alpha"), T.column(settings, "brake")
    game.final, L.CLIP = game.final.float(), Clip([x["clip"] for x in settings])
    model = Both(game, seeds, [x["own"] for x in settings])
    nets = model.nets()
    everything = [p for x in nets for p in x]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
    draws = [torch.Generator().manual_seed(1000 + s) for s in seeds]
    part = torch.arange(o["games"]) * N.M // o["games"]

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
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).repeat(R, 1, 1)
    policies = old.double().exp()
    plans, beside, steps = [game.plan(x) for x in policies], None, 0
    out = dict(net={}, avg={}, weights={}, averaged={}, levels=[], moved=[], begin=[p.detach().clone() for p in everything])
    for t in range(1, passes + 1):
        if stop and t > stop:
            break
        if pause:
            pause(t)
        falls = 1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1)
        lr = [x["rate"] * falls for x in settings]
        lr = lr[0] if len(set(lr)) == 1 else torch.tensor(lr)               # rounded to single precision only now, as PyTorch does with a plain number
        toward = N.with_share(game, reference, o["share"])
        reaches, played = [game.reach(x) for x in plans], []
        for r in range(R):
            adv, ret = L.advantages(game, values[r])
            ends = reaches[r].cumsum(0)
            leaves = torch.searchsorted(ends, torch.rand(o["games"], dtype=torch.float64, generator=draws[r]) * ends[-1], right=True).clamp_max(game.L - 1)
            nd = torch.bincount(leaves, minlength=game.L).float()[game.d_leaf]
            mean = (nd * adv).sum() / nd.sum()
            played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8))
        spread = torch.stack([x[3] for x in played])
        for _ in range(2):
            parts = []
            for r, (leaves, adv, ret, _) in enumerate(played):
                order = torch.randperm(o["games"], generator=draws[r])
                parts.append(L.sums(game, adv, ret, torch.bincount(part + N.M * leaves[order], minlength=N.M * game.L).view(game.L, N.M).float()))
            for minibatch in zip(*(torch.stack(x, 1) for x in zip(*parts))):
                logits, v = model()
                grads = torch.autograd.grad(T.loss_of(game, logits, v, old, toward, spread, alpha, minibatch, None, brake).sum(), everything)
                steps += 1
                with torch.no_grad():
                    k = 0
                    for net in nets:
                        norm = sum((g.flatten(1) ** 2).sum(1) for g in grads[k:k + len(net)]).sqrt()
                        shrink = (1.0 / (norm + 1e-6)).clamp_max(1.0)
                        for p in net:
                            m, w = moments[k]
                            d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1))
                            k += 1
                            m.mul_(0.9).add_(d, alpha=0.1)
                            w.mul_(0.999).addcmul_(d, d, value=0.001)
                            p.sub_((lr if isinstance(lr, float) else lr.view(-1, *[1] * (p.dim() - 1))) * (m / (1 - 0.9 ** steps)) / ((w / (1 - 0.999 ** steps)).sqrt() + 1e-8))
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
        before, policies = policies, old.double().exp()
        for r, s in enumerate(seeds):
            by = M.visits(game, reaches[r])
            best = M.aims(game, before[r], toward[r].double(), settings[r]["alpha"], 1 / settings[r]["brake"], in_turn=False).exp() if settings[r]["brake"] and t % 10 == 0 else None
            out["moved"].append((r, s, t, T.far(game, policies[r], before[r], by), None if best is None else T.far(game, torch.where(game.legal, best, 0.0), before[r], by)))
        plans = [game.plan(x) for x in policies]
        if t % 100 == 0:
            out["net"][t], out["weights"][t] = policies.clone(), [p.detach().clone() for p in everything]
            if beside is not None:
                out["avg"][t], out["averaged"][t] = policy_with(beside).double().exp(), [p.clone() for p in beside]
            out["levels"] += [(r, s, t, 2 * game.nash_conv(policies[r]), 2 * game.nash_conv(out["avg"][t][r]) if t in out["avg"] else None) for r, s in enumerate(seeds)]
    out["end"], out["moves"] = [p.detach().clone() for p in everything], len(nets[0])
    L.CLIP = usual
    return out


def train(stems, path, seeds, passes, texts, pause=None, more=None):
    """Arms of one game side by side, each to its own files, in t79_learn.train's formats. STEM.pt has P's weights for an arm with own:0 and B's (the moves' network, then the values') for one with own:1"""
    for m in (N, L, M, T):
        assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == HERE, m.__file__
    settings, game = [options(x) for x in texts], L.Game(path)
    out = learn(game, [s for x in seeds for s in x], passes, [o for o, x in zip(settings, seeds) for _ in x], 0, pause)
    first = 0
    for k, (stem, mine) in enumerate(zip(stems, seeds)):
        rows = range(first, first + len(mine))                              # this arm's runs
        first += len(mine)
        if not settings[k]["own"]:                                          # the network that isn't used hasn't moved by a bit
            assert all(torch.equal(a[rows.start:rows.stop], b[rows.start:rows.stop]) for a, b in list(zip(out["begin"], out["end"]))[out["moves"]:])
        index, data = [], []
        for who in ("net", "avg"):
            for t, p in out[who].items():
                for r, s in zip(rows, mine):
                    index.append([who, s, t])
                    data.append(p[r])
        x = torch.stack(data).contiguous()
        with open(stem + ".f64", "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
        used = None if settings[k]["own"] else out["moves"]
        cut = lambda weights: None if weights is None else [w[rows.start:rows.stop].clone() for w in weights[:used]]      # noqa: B023, E731
        at = {t: dict(weights=cut(w), avg=cut(out["averaged"].get(t))) for t, w in out["weights"].items()}
        torch.save(dict(at[max(at)], at=at), stem + ".pt")
        with open(stem + ".json", "w") as f:
            json.dump(dict(game=json.load(open(path))["game"], variant=texts[k], settings=settings[k], passes=passes, stop=0, **(more[k] if more else {}), infosets=game.NI, actions=game.A, index=index), f)
        with open(stem + ".moved.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["seed", "t", "kl", "kl_of_the_brakes_optimum"])
            w.writerows((s, t, f"{a:.6g}", "" if b is None else f"{b:.6g}") for r, s, t, a, b in out["moved"] if r in rows)
        with open(stem + ".tmp", "w", newline="\n") as f:
            f.write("seed,t,last,average\n")
            for r, s, t, a, b in out["levels"]:
                if r in rows:
                    f.write(f"{s},{t},{a:.17g},{'' if b is None else f'{b:.17g}'}\n")
        os.replace(stem + ".tmp", stem + ".csv")
