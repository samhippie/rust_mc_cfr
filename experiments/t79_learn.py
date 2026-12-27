"""Topic 79, "Calm, or a way back?": one training loop for its arms            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    train(["WHERE/STEM", ...], "GAME.json", [[1, 2], ...], 1000, ["turned:0.045", ...])         the settings are DEFAULTS' keys; t79_core.py names the arms

Several arms of a game can be trained side by side, each with its seeds, because PyTorch's cost for a call is shared then: eight runs cost a fifth less than four times two. Nothing else is shared, and a run comes out bit for bit the same
in any company (t79_run.py test). Arms of one call may differ in the keys of EACH only; each arm gets its own files.

This file is run from its pinned copy in t79/bin, beside topic 61's t45_learn.py and t29_learn.py and topic 76's t76_learn.py, which are only called. THE LOOP is t45_learn.learn's without its other options and its readings:
the same draws, sums, loss, gradient limit, Adam, copies and averages. Arm P comes out bit for bit as stored (t79_run.py test). New terms, each off by default:

  turned:SIZE   SIZE x KL(reference || policy) beside the usual pull: same visits, same copy with its 5% share, inside PPO's fraction (divided by the spread of the advantages)
  brake:SIZE    SIZE x KL(policy || play at the pass's start) inside the fraction, no clip; the values come from a network of their own, inputs-64-64-1. The policy network keeps its value output, which nothing trains, so that it starts
                as P's of the same seed. The gradient limit holds for each of the two networks alone
  tries:SIZE    SIZE x topic 76's arm M: a place counts by its tried decisions, the loss is half the mean squared gap between centred logits and aim. Outside the fraction, and not counted toward the gradient limit.
                Each decision that was played is tried with a chance of `part`: every legal move once from that game's true state (t79_games.py's tree file), the foe by its play. A try is worth the result, or the learner's own value of
                its next own place. Tries at a place are averaged; the squared gap is linear in the worth, so this is the same step as with an aim for each. All 32 steps of a pass see all of its tries. Draws of its own: size 0 is P
  exact:1       the same decisions, with exact worths (both seats against the play at the pass's start)
  turns:1       only one seat's decisions are tried, seat 1's in odd passes, seat 2's in even ones; PPO itself learns for both as ever

STEM.moved.csv has for every pass how far play went: KL(new play || play before), a place by its visits before. For the brake also the same for the brake's own optimum with exact worths (every tenth pass).
"""

import csv
import ctypes
import json
import os
import sys

sys.dont_write_bytecode = True
import t45_learn as N                                                       # sets idle priority and one thread
import t76_learn as M

import torch

L = N.L
HERE = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = dict(alpha=0.045, rate=None, end=0.1, share=0.05, games=49880, noise=1, every=100, avg=0.99, avg_from=200, table=0, turned=None, brake=None, tries=None, part=0.1, exact=0, turns=0)
EACH = ("alpha", "rate", "turned", "brake", "tries", "exact")               # what may differ between runs that are trained side by side
FLOOR = 1e-12                                                               # under the play that goes into the tries' aim, only so that its log exists


def options(text):
    o = dict(DEFAULTS)
    for x in filter(None, text.split(",")):
        k, w = x.split(":")
        o[k] = float(w) if o[k] is None else type(o[k])(w)
    if o["rate"] is None:
        o["rate"] = 0.003333 if o["table"] else 0.001
    assert o["noise"] in (0, 1) and not (o["table"] and (o["brake"] is not None or o["tries"] is not None)) and (o["tries"] is None or o["noise"])
    return o


class Two(torch.nn.Module):
    """P's network for the moves, and one more for the values"""

    def __init__(self, game, seeds):
        super().__init__()
        self.moves, sizes, layers = L.Network(game, seeds), [game.inputs.shape[1], L.WIDTH, L.WIDTH, 1], []
        for s in seeds:
            torch.manual_seed(5000 + s)
            layers.append([torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])])
        with torch.no_grad():
            self.weights = torch.nn.ParameterList(torch.stack([x[k].weight.T for x in layers]) for k in range(3))
            self.biases = torch.nn.ParameterList(torch.stack([x[k].bias[None] for x in layers]) for k in range(3))

    def nets(self):
        return [list(self.moves.parameters()), [*self.weights, *self.biases]]

    def forward(self):
        h = self.moves.x
        for k in range(3):
            h = torch.matmul(h, self.weights[k]) + self.biases[k]
            if k < 2:
                h = torch.nn.functional.gelu(h)
        return self.moves()[0], h[..., 0]


def loss_of(game, logits, values, old, toward, spread, alpha, batch, turned=None, brake=None):
    """Each run's loss: PPO's, and beside its pull the turned one and the brake. batch: what t29_learn.sums gives"""
    loss = L.loss_of(game, lambda: (logits, values), old, toward, spread, alpha, *batch)
    visits = batch[2]
    logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2) if turned is not None or brake is not None else None
    if turned is not None:
        loss = loss + turned * (visits * (toward.exp() * (toward - logp)).sum(2)).sum(1) / visits.sum(1) / spread
    if brake is not None:
        loss = loss + brake * (visits * (logp.exp() * (logp - old)).sum(2)).sum(1) / visits.sum(1) / spread
    return loss


class Tree:
    """The game's true states, from t79_games.py's file, and tries from them"""

    def __init__(self, path, game):
        g = json.load(open(path))
        self.game = game
        self.kind, self.first, self.many, self.infoset, self.leaf, self.child, self.move = (torch.tensor(g[k]) for k in ("kind", "first", "many", "infoset", "leaf", "child", "move"))
        self.chance = torch.tensor(g["chance"], dtype=torch.float64)
        above = torch.repeat_interleave(torch.arange(len(self.kind)), self.many)      # edges lie parent by parent
        assert torch.equal(self.first[self.many > 0], (self.many.cumsum(0) - self.many)[self.many > 0])
        self.slot = torch.where(self.move >= 0, self.infoset[above] * game.A + self.move, -1)
        self.at = torch.tensor([u for p in (0, 1) for leaf in g["at"] for u in leaf[p]])      # the state of each decision in the game's list
        assert torch.equal(self.infoset[self.at], game.d_infoset) and torch.equal(self.kind[self.at] - 2, game.player[game.d_infoset])

    def tried(self, policy, values, n, part, draw, seat=None):
        """policy: chances; values: the learner's by place; n: games by ending -> (each move's mean worth by place, how many decisions were tried by place)"""
        game = self.game
        played = n[game.d_leaf]
        if seat is not None:
            played = played * (game.player[game.d_infoset] == seat)
        chosen = torch.zeros(len(self.kind)).index_add_(0, self.at, torch.binomial(played, torch.full_like(played, part), generator=draw))
        u = chosen.nonzero()[:, 0]
        count = torch.zeros(game.NI, dtype=torch.float64).index_add_(0, self.infoset[u], chosen[u].double())
        m = self.many[u]
        e = torch.repeat_interleave(self.first[u] - (m.cumsum(0) - m), m) + torch.arange(int(m.sum()))
        times = torch.repeat_interleave(chosen[u].long(), m)
        e, seats = e.repeat_interleave(times), torch.repeat_interleave(self.kind[u] - 2, m).repeat_interleave(times)
        worth = self.walk(self.child[e], seats, policy, values.double(), draw)
        total = torch.zeros(game.NI * game.A, dtype=torch.float64).index_add_(0, self.slot[e], worth).view(game.NI, game.A)
        return total / count.clamp_min(1)[:, None], count

    def walk(self, state, seats, policy, values, draw):
        """From each state on until its seat is to move again or the game ends"""
        each = torch.where(self.slot >= 0, policy.reshape(-1)[self.slot], self.chance)
        ends = torch.cat([torch.zeros(1, dtype=torch.float64), each.cumsum(0)])
        state, worth, on = state.clone(), torch.zeros(len(state), dtype=torch.float64), torch.arange(len(state))
        while len(on):
            u, p = state[on], seats[on]
            over, own = self.kind[u] == 0, self.kind[u] == 2 + p
            worth[on[over]] = self.game.value[self.leaf[u[over]]] * (1 - 2 * p[over])
            worth[on[own]] = values[self.infoset[u[own]]]
            on, u = on[~(over | own)], u[~(over | own)]
            low, high = ends[self.first[u]], ends[self.first[u] + self.many[u]]
            x = torch.searchsorted(ends[1:], low + torch.rand(len(u), dtype=torch.float64, generator=draw) * (high - low), right=True)
            state[on] = self.child[torch.minimum(torch.maximum(x, self.first[u]), self.first[u] + self.many[u] - 1)]
        return worth


def aim_of(game, play, toward, alpha, worth):
    """M.aims for worths that are given: log aim by place and move, 0 at moves that aren't legal"""
    x = (play.clamp_min(1e-300).log() + alpha * toward + worth) / (1 + alpha)
    return torch.where(game.legal, torch.log_softmax(torch.where(game.legal, x, -torch.inf), 1), 0.0)


def far(game, new, before, visits):
    """KL(new play || play before), a place by its visits"""
    x = torch.where(game.legal, new * (new.clamp_min(1e-300).log() - before.clamp_min(1e-300).log()), 0.0).sum(1)
    return float((visits * x).sum() / visits.sum())


def column(os_, key):
    """A setting by run, for the loss: None if no run has it; runs without it get 0"""
    x = [o[key] for o in os_]
    return None if all(v is None for v in x) else torch.tensor([v or 0.0 for v in x])


def learn(game, seeds, passes, settings, start=None, tree=None, stop=0, pause=None):
    """seeds, settings: one of each for every run. -> dict: `net` and `avg` (every run's policy after every 100th pass, by the last and by the averaged weights), `weights` and `averaged` (the same passes' weights), `levels`, `moved`.
    start: weights to begin with, as t45_learn takes them: the first copy is then their policy, optimizer and average begin anew. stop: end after this pass, with the rates of a run of `passes`"""
    R, usual, o = len(seeds), L.CLIP, {k: v for k, v in settings[0].items() if k not in EACH}
    assert len(settings) == R and all(x[k] == v for x in settings for k, v in o.items()) and len({x["brake"] is None for x in settings}) == 1
    alpha, turned, brake, tries = (column(settings, k) for k in ("alpha", "turned", "brake", "tries"))
    game.final, L.CLIP = game.final.float(), 0.2 if brake is None else 1e9
    model = (L.Table if o["table"] else L.Network if brake is None else Two)(game, seeds)
    nets = [list(model.parameters())] if brake is None else model.nets()
    everything = [p for x in nets for p in x]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
    if start is not None:
        with torch.no_grad():
            for p, w in zip(everything, start, strict=True):
                assert p.shape == w.shape
                p.copy_(w)
    draws, more = [torch.Generator().manual_seed(1000 + s) for s in seeds], [torch.Generator().manual_seed(7900 + s) for s in seeds]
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
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).repeat(R, 1, 1) if start is None else old.clone()
    policies = old.double().exp()
    plans, beside, steps = [game.plan(x) for x in policies], None, 0
    out = dict(net={0: policies.clone()}, avg={}, weights={}, averaged={}, levels=[], moved=[])
    for t in range(1, passes + 1):
        if stop and t > stop:
            break
        if pause:
            pause(t)
        falls = 1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1)
        lr = [x["rate"] * falls for x in settings]
        lr = lr[0] if len(set(lr)) == 1 else torch.tensor(lr)               # rounded to single precision only now, as PyTorch does with a plain number
        toward = N.with_share(game, reference, o["share"]) if o["share"] else reference
        reaches, played = [game.reach(x) for x in plans], []
        for r in range(R):
            adv, ret = L.advantages(game, values[r])
            if o["noise"]:
                ends = reaches[r].cumsum(0)
                leaves = torch.searchsorted(ends, torch.rand(o["games"], dtype=torch.float64, generator=draws[r]) * ends[-1], right=True).clamp_max(game.L - 1)
                n = torch.bincount(leaves, minlength=game.L).float()
            else:
                leaves, n = None, (reaches[r] * N.BATCH).float()
            nd = n[game.d_leaf]
            mean = (nd * adv).sum() / nd.sum()
            played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, n))
        spread = torch.stack([x[3] for x in played])
        whole = None if o["noise"] else [torch.stack(x, 1)[0] for x in zip(*[L.sums(game, adv, ret, n[:, None]) for _, adv, ret, _, n in played])]
        if tries is not None:
            seat, aim, weight = (t - 1) % 2 if o["turns"] else None, [], []
            for r in range(R):
                worth, count = tree.tried(policies[r], values[r], played[r][4], o["part"], more[r], seat)
                if settings[r]["exact"]:
                    worth = sum(N.values(game, policies[r], p)[0] * (game.player == p)[:, None] for p in (0, 1))
                aim.append(aim_of(game, M.lift(game, policies[r], FLOOR), toward[r].double(), settings[r]["alpha"], worth))
                weight.append(count / count.sum().clamp_min(1))
            aim, weight = torch.stack(aim).float(), torch.stack(weight).float()
        for _ in range(2):
            if o["noise"]:
                parts = []
                for r, (leaves, adv, ret, _, _) in enumerate(played):
                    order = torch.randperm(o["games"], generator=draws[r])
                    parts.append(L.sums(game, adv, ret, torch.bincount(part + N.M * leaves[order], minlength=N.M * game.L).view(game.L, N.M).float()))
                minibatches = list(zip(*(torch.stack(x, 1) for x in zip(*parts))))
            else:
                minibatches = [whole] * N.M
            for minibatch in minibatches:
                logits, v = model()
                loss = loss_of(game, logits, v, old, toward, spread, alpha, minibatch, turned, brake)
                grads = torch.autograd.grad(loss.sum(), everything, retain_graph=tries is not None)
                extra = torch.autograd.grad((tries * M.taught(game, logits, aim, weight, True)).sum(), everything) if tries is not None else None
                steps += 1
                with torch.no_grad():
                    k = 0
                    for net in nets:
                        norm = sum((g.flatten(1) ** 2).sum(1) for g in grads[k:k + len(net)]).sqrt()
                        shrink = (1.0 / (norm + 1e-6)).clamp_max(1.0)
                        for p in net:
                            m, w = moments[k]
                            d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1))
                            if extra is not None:
                                d = d + extra[k]
                            k += 1
                            m.mul_(0.9).add_(d, alpha=0.1)
                            w.mul_(0.999).addcmul_(d, d, value=0.001)
                            p.sub_((lr if isinstance(lr, float) else lr.view(-1, *[1] * (p.dim() - 1))) * (m / (1 - 0.9 ** steps)) / ((w / (1 - 0.999 ** steps)).sqrt() + 1e-8))
        old, values = now()
        if o["avg"] and t >= max(1, o["avg_from"]):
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
            out["moved"].append((r, s, t, far(game, policies[r], before[r], by), None if best is None else far(game, torch.where(game.legal, best, 0.0), before[r], by)))
        plans = [game.plan(x) for x in policies]
        if t % 100 == 0:
            out["net"][t], out["weights"][t] = policies.clone(), [p.detach().clone() for p in everything]
            if beside is not None:
                out["avg"][t], out["averaged"][t] = policy_with(beside).double().exp(), [p.clone() for p in beside]
            out["levels"] += [(r, s, t, 2 * game.nash_conv(policies[r]), 2 * game.nash_conv(out["avg"][t][r]) if t in out["avg"] else None) for r, s in enumerate(seeds)]
    L.CLIP = usual
    return out


def train(stems, path, seeds, passes, texts, start=None, tree=None, stop=0, pause=None, more=None):
    """Arms of one game side by side; stems, seeds and texts: one of each for every arm. start: weights for one arm's seeds, the same for all arms. more: a dict for every arm's JSON file.
    Each arm -> STEM.f64 and .json (kept policies as plain doubles, their index [who, seed, pass], `net` for the last weights and `avg` for the averaged ones, and the settings), STEM.pt (`weights` and `avg` at the end, in t69_learn.py's
    form, and under `at` the same after every 100th pass), STEM.moved.csv, and STEM.csv: the whole error of both seats together, payoffs of range 2; written last"""
    for m in (N, L, M):
        assert os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))) == HERE, m.__file__
    settings, game = [options(x) for x in texts], L.Game(path)
    if start is not None:
        assert len({tuple(s) for s in seeds}) == 1
        start = [torch.cat([w] * len(stems)) for w in start]
    out = learn(game, [s for x in seeds for s in x], passes, [o for o, x in zip(settings, seeds) for _ in x], start, Tree(tree, game) if settings[0]["tries"] is not None else None, stop, pause)
    first = 0
    for k, (stem, mine) in enumerate(zip(stems, seeds)):
        rows = range(first, first + len(mine))                              # this arm's runs
        first += len(mine)
        index, data = [], []
        for who in ("net", "avg"):
            for t, p in out[who].items():
                if t or start is not None:                                  # the play at the start is kept only where it was given
                    for r, s in zip(rows, mine):
                        index.append([who, s, t])
                        data.append(p[r])
        x = torch.stack(data).contiguous()
        with open(stem + ".f64", "wb") as f:
            f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
        cut = lambda weights: None if weights is None else [w[rows.start:rows.stop].clone() for w in weights]      # noqa: B023, E731
        at = {t: dict(weights=cut(w), avg=cut(out["averaged"].get(t))) for t, w in out["weights"].items()}
        torch.save(dict(at[max(at)], at=at), stem + ".pt")
        with open(stem + ".json", "w") as f:
            json.dump(dict(game=json.load(open(path))["game"], variant=texts[k], settings=settings[k], passes=passes, stop=stop, **(more[k] if more else {}), infosets=game.NI, actions=game.A, index=index), f)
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
