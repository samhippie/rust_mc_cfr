"""Topic 29, rungs 3 and 4: PPO with a pull to a copied reference, from self-play episodes; a table (rung 3) or a network (rung 4)

    python t29_learn.py GAME.json RUNG RATE EPOCHS BATCH ALPHA:EVERY:SEED,... [PASSES MARKS]      the columns of examples/t29_rungs.rs, for each run
    python t29_learn.py check GAME.json                                                           the loss, against itself written out by decision

Needs only PyTorch (C:/Users/Sam/.venvs/t29-torch); the games come from t29_views.py. The settings are named in the topic's amendments.

A pass plays BATCH episodes with the policy at its start, both seats learning from the same ones. An episode is a leaf of the tree, and its
advantages depend only on the leaf and the values, so a minibatch is a count per leaf, and its loss a sum over (infoset, action) of the
advantages above 0 and of those below, which clipping treats differently. That is the loss over single decisions exactly (`check`).

The runs of one call are trained side by side, because the steps are small and PyTorch's cost per call is not: every parameter has the run as its
first dimension. Nothing is shared between them: each has its own seed, play, reference and gradient norm.
"""

import ctypes
import json
import math
import sys

import torch

CLIP, LAMBDA, VALUE, NORM, MINIBATCHES, WIDTH, PAST = 0.2, 0.95, 0.5, 1.0, 16, 64, 0.99
MASKED = -1e9


class Game:
    def __init__(self, path):
        g = json.load(open(path))
        self.A, self.NI = A, NI = g["actions"], len(g["player"])
        self.player = torch.tensor(g["player"])
        self.legal = torch.zeros(NI, A, dtype=torch.bool)
        for i, kinds in enumerate(g["legal"]):
            self.legal[i, kinds] = True
        self.inputs = torch.tensor(g["inputs"], dtype=torch.float32)
        self.chance, self.value = (torch.tensor(g[k], dtype=torch.float64) for k in ("chance", "value"))
        L = self.L = len(self.value)
        # own slots by seat: rows are leaves for player 1, then for player 2; slot A * NI pads
        steps = max(len(o) for leaf in g["own"] for o in leaf)
        rows = [leaf[p] + [A * NI] * (steps - len(leaf[p])) for p in (0, 1) for leaf in g["own"]]
        self.slots = torch.tensor(rows)
        self.valid = self.slots < A * NI
        self.infosets = torch.where(self.valid, self.slots // A, NI)
        self.final = torch.cat([self.value, -self.value]).float()
        self.last = [torch.tensor([leaf[p][-1] if leaf[p] else A * NI for leaf in g["own"]]) for p in (0, 1)]
        # infosets by the number of own decisions before them
        self.before = torch.tensor([b if b >= 0 else A * NI for b in g["before"]])
        depth = [0] * NI
        for i in range(NI):
            b, d = g["before"][i], 0
            while b >= 0:
                b, d = g["before"][b // A], d + 1
            depth[i] = d
        self.levels = [torch.tensor([i for i in range(NI) if depth[i] == d]) for d in range(max(depth) + 1)]
        # the decisions as one list
        at = self.valid.nonzero()
        self.d_row, self.d_slot, self.d_infoset = at[:, 0], self.slots[self.valid], self.infosets[self.valid]
        self.d_leaf = self.d_row % L

    def plan(self, policy):
        """Each slot's own reach times probability, with a 1 at the end for `no slot`"""
        x = torch.zeros(self.NI * self.A + 1, dtype=torch.float64)
        x[-1] = 1
        for level in self.levels:
            x[level[:, None] * self.A + torch.arange(self.A)] = x[self.before[level]][:, None] * policy[level]
        return x

    def policy(self, plan):
        """The policy a sum of plans plays"""
        x = plan[:-1].view(self.NI, self.A)
        total = x.sum(1, keepdim=True)
        return torch.where(total > 0, x / total.clamp_min(1e-300), self.legal / self.legal.sum(1, keepdim=True))

    def reach(self, plan):
        return self.chance * plan[self.last[0]] * plan[self.last[1]]

    def nash_conv(self, policy):
        """Over the payoff range"""
        plan, total = self.plan(policy), 0.0
        for p in (0, 1):
            g = torch.zeros(self.NI * self.A + 1, dtype=torch.float64)
            g.index_add_(0, self.last[p], (self.value if p == 0 else -self.value) * self.chance * plan[self.last[1 - p]])
            for level in reversed(self.levels):
                mine = level[self.player[level] == p]
                best = torch.where(self.legal[mine], g[:-1].view(self.NI, self.A)[mine], -math.inf).max(1).values
                g.index_add_(0, self.before[mine], best)
            total += g[-1].item()
        return total / 2


class Table(torch.nn.Module):
    def __init__(self, game, seeds):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(len(seeds), game.NI, game.A))
        self.values = torch.nn.Parameter(torch.zeros(len(seeds), game.NI))

    def forward(self):
        return self.logits, self.values


class Network(torch.nn.Module):
    """Two hidden layers, then a linear layer whose last output is the value; weights as torch.nn.Linear starts them"""

    def __init__(self, game, seeds):
        super().__init__()
        self.x = game.inputs
        sizes, layers = [self.x.shape[1], WIDTH, WIDTH, game.A + 1], []
        for seed in seeds:
            torch.manual_seed(seed)
            layers.append([torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])])
            with torch.no_grad():
                layers[-1][-1].weight[:game.A] *= 0.01
                layers[-1][-1].bias[:game.A] *= 0.01
        with torch.no_grad():
            self.weights = torch.nn.ParameterList(torch.stack([x[k].weight.T for x in layers]) for k in range(3))
            self.biases = torch.nn.ParameterList(torch.stack([x[k].bias[None] for x in layers]) for k in range(3))

    def forward(self):
        h = self.x
        for k in range(3):
            h = torch.matmul(h, self.weights[k]) + self.biases[k]
            if k < 2:
                h = torch.nn.functional.gelu(h)
        return h[..., :-1], h[..., -1]


def advantages(game, values):
    """Per decision, for one run's values: the generalised advantage and the return it aims at"""
    v = torch.cat([values, torch.zeros(1)])[game.infosets]
    adv, after, later = torch.zeros_like(v), torch.zeros(len(v)), game.final
    for k in reversed(range(v.shape[1])):
        ok = game.valid[:, k]
        a = later - v[:, k] + LAMBDA * after
        adv[:, k] = torch.where(ok, a, 0.0)
        after, later = torch.where(ok, a, after), torch.where(ok, v[:, k], later)
    return adv[game.valid], (adv + v)[game.valid]


def sums(game, adv, ret, weight):
    """Per minibatch (weight: leaves x minibatches): the advantages above and below 0 by slot, and visits and returns by infoset"""
    seen = (weight.sum(1) > 0)[game.d_leaf].nonzero()[:, 0]                # the decisions of leaves that were played
    w, adv, ret, slot, infoset = weight[game.d_leaf[seen]], adv[seen, None], ret[seen, None], game.d_slot[seen], game.d_infoset[seen]
    slots, infosets, m = game.NI * game.A, game.NI, weight.shape[1]
    signed = torch.zeros(2 * slots, m).index_add_(0, slot + slots * (adv[:, 0] < 0), w * adv)
    visits = torch.zeros(infosets, m).index_add_(0, infoset, w)
    returns = torch.zeros(infosets, m).index_add_(0, infoset, w * ret)
    return signed[:slots].T, signed[slots:].T, visits.T, returns.T


def loss_of(game, model, old, reference, spread, alpha, up, down, visits, returns):
    """Each run's loss; everything has the run as its first dimension"""
    logits, values = model()
    logp = torch.log_softmax(torch.where(game.legal, logits, MASKED), 2)
    ratio = (logp - old).exp().flatten(1)
    n = visits.sum(1)
    gain = (ratio.clamp_max(1 + CLIP) * up + ratio.clamp_min(1 - CLIP) * down).sum(1) / n
    pull = (visits * (logp.exp() * (logp - reference)).sum(2)).sum(1) / n
    error = (visits * values * values - 2 * returns * values).sum(1) / n
    return (alpha * pull - gain) / spread + VALUE * error


def learn(path, rung, rate, epochs, batch, runs, passes=1000, marks=(300, 1000)):
    """runs: (alpha, every, seed) each"""
    game, R = Game(path), len(runs)
    model = (Table if rung == 3 else Network)(game, [seed for _, _, seed in runs])
    params = list(model.parameters())
    adam = torch.optim.Adam(params, lr=rate, fused=True)
    draws = [torch.Generator().manual_seed(1000 + seed) for _, _, seed in runs]
    alpha = torch.tensor([a for a, _, _ in runs], dtype=torch.float32)
    reference = torch.log_softmax(torch.where(game.legal, 0.0, MASKED), 1).repeat(R, 1, 1)
    recent = [0.0] * R
    totals = {m: [[[[0.0, 0], [0.0, 0]] for _ in range(2)] for _ in runs] for m in marks}
    spreads = []
    part = torch.arange(batch) * MINIBATCHES // batch

    def now():
        with torch.no_grad():
            logits, values = model()
            return torch.log_softmax(torch.where(game.legal, logits, MASKED), 2), values.clone()

    old, values = now()
    plans = [game.plan(x) for x in old.double().exp()]
    print("alpha,every,seed,budget,policy,level,before,at,spread")
    for t in range(1, passes + 1):
        for group in adam.param_groups:
            group["lr"] = rate * (1 - 0.9 * (t - 1) / max(1, passes - 1))
        played = []
        for r in range(R):
            ends = game.reach(plans[r]).cumsum(0)
            leaves = torch.searchsorted(ends, torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1], right=True).clamp_max(game.L - 1)
            adv, ret = advantages(game, values[r])
            n = torch.bincount(leaves, minlength=game.L).float()[game.d_leaf]
            mean = (n * adv).sum() / n.sum()
            played.append((leaves, adv, ret, ((n * (adv - mean) ** 2).sum() / n.sum()).sqrt() + 1e-8))
        spread = torch.stack([x[3] for x in played])
        spreads.append(spread)
        for _ in range(epochs):
            parts = []
            for r, (leaves, adv, ret, _) in enumerate(played):
                order = torch.randperm(batch, generator=draws[r])
                weight = torch.bincount(part + MINIBATCHES * leaves[order], minlength=MINIBATCHES * game.L).view(game.L, MINIBATCHES).float()
                parts.append(sums(game, adv, ret, weight))
            parts = [torch.stack(x, 1) for x in zip(*parts)]               # minibatch, run, slot or infoset
            for minibatch in zip(*parts):
                loss = loss_of(game, model, old, reference, spread, alpha, *minibatch)
                for p, g in zip(params, torch.autograd.grad(loss.sum(), params)):
                    p.grad = g
                norm = sum((p.grad.flatten(1) ** 2).sum(1) for p in params).sqrt()
                scale = (NORM / (norm + 1e-6)).clamp_max(1.0)
                for p in params:
                    p.grad *= scale.view(-1, *[1] * (p.dim() - 1))
                adam.step()
        old, values = now()
        for r, (_, every, _) in enumerate(runs):
            if every and t % every == 0:
                reference[r] = old[r]
        policies = old.double().exp()
        fifths = {m: 5 * (m - t) // m for m in marks if t <= m}
        reading = t in marks or t % 7 == 0 and any(f < 2 for f in fifths.values())
        for r in range(R):
            plans[r] = game.plan(policies[r])
            recent[r] = PAST * recent[r] + plans[r]
            if not reading:
                continue
            level = [game.nash_conv(p) for p in (policies[r], game.policy(recent[r]))]
            for m, f in fifths.items():
                for k, name in enumerate(("last", "recent")):
                    if f < 2 and t % 7 == 0:
                        totals[m][r][k][f][0] += math.log(max(level[k], 1e-17))
                        totals[m][r][k][f][1] += 1
                    if t == m:
                        a, b = (math.exp(x / c) if c else math.nan for x, c in totals[m][r][k])
                        wide = torch.stack(spreads[-max(1, m // 5):])[:, r].mean()
                        print(f"{runs[r][0]},{runs[r][1]},{runs[r][2]},{m},{name},{a:.10e},{b:.10e},{level[k]:.10e},{wide:.6f}")


def check(path):
    """The summed loss and its gradient against PPO's over the single decisions, for two runs side by side, at policies that have moved off the old ones"""
    game = Game(path)
    for kind in (Table, Network):
        model = kind(game, [1, 2])
        torch.manual_seed(5)
        with torch.no_grad():
            for p in model.parameters():
                p += 0.3 * torch.randn_like(p)
        logits, values = (x.detach() for x in model())
        old = torch.log_softmax(torch.where(game.legal, logits + 0.4 * torch.randn_like(logits), MASKED), 2)
        reference = torch.log_softmax(torch.where(game.legal, torch.randn_like(logits), MASKED), 2)
        spread, alpha, parts, plain, moved = torch.tensor([0.37, 0.52]), torch.tensor([0.1, 0.4]), [], [], []
        for r in range(2):
            leaves = torch.multinomial(game.reach(game.plan(old[r].double().exp())), 700, replacement=True)
            adv, ret = advantages(game, values[r])
            parts.append(sums(game, adv, ret, torch.bincount(leaves, minlength=game.L).float()[:, None]))
            rows = torch.cat([(game.d_leaf == z).nonzero()[:, 0] for z in leaves])
            slot, infoset, a, ret = game.d_slot[rows], game.d_infoset[rows], adv[rows], ret[rows]
            logits, v = (x[r] for x in model())
            logp = torch.log_softmax(torch.where(game.legal, logits, MASKED), 1)
            ratio = (logp.flatten()[slot] - old[r].flatten()[slot]).exp()
            gain = torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
            pull = (logp.exp() * (logp - reference[r])).sum(1)[infoset].mean()
            plain.append((alpha[r] * pull - gain) / spread[r] + VALUE * (((v[infoset] - ret) ** 2).mean() - (ret * ret).mean()))
            moved.append(((ratio - 1).abs() > CLIP).float().mean().item())
        found = [loss_of(game, model, old, reference, spread, alpha, *(torch.stack(x, 1)[0] for x in zip(*parts))), torch.stack(plain)]
        a, b = (torch.cat([g.flatten() for g in torch.autograd.grad(x.sum(), list(model.parameters()))]) for x in found)
        print(f"{kind.__name__}: losses {found[0].tolist()} and {found[1].tolist()}; gradients differ by {(a - b).norm() / b.norm():.1e}; {moved[0]:.0%} and {moved[1]:.0%} of ratios clipped")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        path, rung, rate, epochs, batch, runs = sys.argv[1:7]
        runs = [(float(a), int(n), int(s)) for a, n, s in (x.split(":") for x in runs.split(","))]
        more = dict(passes=int(sys.argv[7]), marks=tuple(int(m) for m in sys.argv[8].split(","))) if len(sys.argv) > 7 else {}
        learn(path, int(rung), float(rate), int(epochs), int(batch), runs, **more)
