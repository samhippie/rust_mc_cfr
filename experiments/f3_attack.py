"""F3: an attacker against a player that stands still (C:/Users/Sam/.venvs/t29-torch). Topic 61's attacker (class Foe of t61_trainer.py, from t61/bin) with two things added: a fixed target, and even play
that the update corrects for

WHAT IT PLAYS   m = (1 - e) * p + e * even play, with p its policy at the beginning of the pass. PPO's old probability is p, not m.
WEIGHTS         c(move) = p / m, at most 1 / (1 - e), no cap. For the k-th own decision of a game, with v its values and `later` the value at the next own decision or the payoff:
                    advantage(k) = later - v(k) + lambda * c(move k+1) * advantage(k+1)             only the weights of LATER own moves
                    return(k)    = advantage(k) + v(k)
                and the whole row k counts c(move k) times: in the gain, in the entropy, in the value's error, in the number of rows these are divided by, and in the advantages' mean and spread.
                So a return is weighted by both. With q the target's play and the chance: the sum over all moves and what follows of m * c * advantage is that of p * advantage in the game without even play,
                at every place, for each arrival there. How often a place is reached isn't corrected: even play brings the attacker to more places, and that is its point.
WITHOUT EVEN PLAY   every c is exactly 1, and this is topic 61's attacker bit for bit (f3_tests.py).
"""

import t61_learn as E                                                       # first: the trainer from t61/bin, idle priority, one thread, one processor, and the lock with T61_LOCK=1
import torch

N, L = E.N, E.L


def advantages(game, values, weight):
    """Per decision, for one run's values and its weights by slot: advantage and return as above; t29_learn.advantages with the weights of the later own moves"""
    v = torch.cat([values, torch.zeros(1, dtype=values.dtype)])[game.infosets]
    c = torch.cat([weight.flatten(), torch.ones(1, dtype=weight.dtype)])[game.slots]
    adv, after, later = torch.zeros_like(v), torch.zeros(len(v), dtype=v.dtype), game.final
    for k in reversed(range(v.shape[1])):
        ok = game.valid[:, k]
        a = later - v[:, k] + L.LAMBDA * after
        adv[:, k] = torch.where(ok, a, 0.0)
        after, later = torch.where(ok, a * c[:, k], after), torch.where(ok, v[:, k], later)
    return adv[game.valid], (adv + v)[game.valid]


def sums(game, adv, ret, weight, own):
    """t29_learn.sums for decisions that count `own` times each: advantages above and below 0 by slot, and visits and returns by infoset, for each minibatch (weight: rows x minibatches)"""
    seen = (weight.sum(1) > 0)[game.d_row].nonzero()[:, 0]
    w, adv, ret, slot, infoset = weight[game.d_row[seen]] * own[seen, None], adv[seen, None], ret[seen, None], game.d_slot[seen], game.d_infoset[seen]
    slots, infosets, m = game.NI * game.A, game.NI, weight.shape[1]
    signed = torch.zeros(2 * slots, m, dtype=w.dtype).index_add_(0, slot + slots * (adv[:, 0] < 0), w * adv)
    visits = torch.zeros(infosets, m, dtype=w.dtype).index_add_(0, infoset, w)
    returns = torch.zeros(infosets, m, dtype=w.dtype).index_add_(0, infoset, w * ret)
    return signed[:slots].T, signed[slots:].T, visits.T, returns.T


class Attacker(N.Foe):
    def __init__(self, game, seeds, o, start, games):
        """start: its first weights, one tensor for each parameter with the run as its first dimension"""
        super().__init__(game, seeds, o, torch.float32, start, games)
        self.restart()

    def look(self):
        super().look()
        self.weight = torch.where(self.game.legal, (self.old - self.played).exp(), 1.0)     # c by slot; without even play `played` is `old`

    def learn(self, ends):
        """ends: for each run its games, those as player 1 first, as rows (the end of the game, plus the number of ends as player 2). Topic 61's Foe.learn with the weights"""
        game, o, R, batches = self.game, self.o, len(ends), []
        for r in range(R):
            adv, ret = advantages(game, self.values[r], self.weight[r])
            own = self.weight[r].flatten()[game.d_slot]
            nd = torch.bincount(ends[r], minlength=2 * game.L).to(self.real)[game.d_row] * own
            mean = (nd * adv).sum() / nd.sum()
            batches.append((adv - mean, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, own))
        spread = torch.stack([x[2] for x in batches])
        for _ in range(o["foe_rounds"]):
            parts = []
            for r, (adv, ret, _, own) in enumerate(batches):
                order = torch.cat([k * self.games + torch.randperm(self.games, generator=self.draws[r]) for k in (0, 1)])
                weight = torch.bincount(self.part + N.M * ends[r][order], minlength=2 * N.M * game.L).view(2 * game.L, N.M).to(self.real)
                parts.append(sums(game, adv, ret, weight, own))
            for up, down, visits, returns in zip(*[torch.stack(x, 1) for x in zip(*parts)]):
                self.step(up, down, visits, returns, spread)
        self.look()

    def step(self, up, down, visits, returns, spread):
        game, o, R = self.game, self.o, len(spread)
        logits, v = self.model()
        logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
        ratio, n = (logp - self.old).exp().flatten(1), visits.sum(1)
        gain = (ratio.clamp_max(1 + L.CLIP) * up + ratio.clamp_min(1 - L.CLIP) * down).sum(1) / n
        entropy = -(visits * (logp.exp() * logp).sum(2)).sum(1) / n
        error = (visits * v * v - 2 * returns * v).sum(1) / n
        loss = -gain / spread - o["foe_ent"] * entropy + L.VALUE * error
        grads = torch.autograd.grad(loss.sum(), self.params)
        norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
        shrink = (o["norm"] / (norm + 1e-6)).clamp_max(1.0) if o["norm"] else torch.ones(R, dtype=self.real)
        self.bites += shrink < 1; self.steps += 1; self.all_steps += 1
        with torch.no_grad():
            for p, g, (m, w) in zip(self.params, grads, self.moments):
                d = g * shrink.view(-1, *[1] * (p.dim() - 1))
                m.mul_(0.9).add_(d, alpha=0.1); w.mul_(0.999).addcmul_(d, d, value=0.001)
                p.sub_(o["foe_rate"] * (m / (1 - 0.9 ** self.steps)) / ((w / (1 - 0.999 ** self.steps)).sqrt() + 1e-8))

    def policies(self):
        return self.old.double().exp()


def new_weights(game, seeds):
    """Of a network that nobody has trained; topic 29's start with seeds that no target has"""
    return [p.detach() for p in L.Network(game, [4000 + s for s in seeds]).parameters()]


def policy_of(game, weights):
    """The policy of each run's weights"""
    net = L.Network(game, [1] * len(weights[0]))
    with torch.no_grad():
        for p, w in zip(net.parameters(), weights, strict=True):
            p.copy_(w)
        return torch.log_softmax(torch.where(game.legal, net()[0], L.MASKED), 2).double().exp()


def games_of(game, attacker, target, u):
    """One run's games in a pass, as rows: u, two halves of numbers in [0, 1), picks them, the first half with the attacker as player 1. attacker, target: plans"""
    a, b = game.last
    out = []
    for k, (one, two) in enumerate(((attacker, target), (target, attacker))):
        ends = (game.chance * one[a] * two[b]).cumsum(0)
        out.append(k * game.L + torch.searchsorted(ends, u[k] * ends[-1], right=True).clamp_max(game.L - 1))
    return torch.cat(out)


def attack(game, seeds, start, target, even, passes, settings, keep_at=(), games=6235, numbers=None, seen=None, between=lambda: None):
    """start: the attackers' first weights; target: the players that stand still, runs x infosets x actions. Returns their policies (never the mixture) after the passes in keep_at, and themselves.
    numbers(r): where a pass's games come from, two tensors of `games` numbers; without it a generator of the attacker's own (5000 + seed)"""
    game.final = torch.cat([game.value, -game.value]).float()
    foe = Attacker(game, seeds, N.options(settings(even))[1], start, games)
    plans, kept = [game.plan(p) for p in target], {}
    draws = [torch.Generator().manual_seed(5000 + s) for s in seeds]
    numbers = numbers or (lambda r: torch.rand(2 * games, dtype=torch.float64, generator=draws[r]).split(games))
    for t in range(1, passes + 1):
        between()
        ends = [games_of(game, foe.plans[r], plans[r], numbers(r)) for r in range(len(seeds))]
        if seen is not None:
            seen.append(ends)
        foe.learn(ends)
        if t in keep_at:
            kept[t] = foe.policies()
    return kept, foe


def wins(game, one, two):
    """What policy `one` wins against `two`, both seats together, over the range"""
    a, b, (p, q) = game.plan(one), game.plan(two), game.last
    return ((game.chance * game.value * a[p] * b[q]).sum() - (game.chance * game.value * b[p] * a[q]).sum()).item() / 2
