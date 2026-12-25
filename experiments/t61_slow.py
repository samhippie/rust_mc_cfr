"""Topic 61: a pass with the attacker written a second time, slowly: every game drawn and followed by itself, every decision a row of its own, PyTorch's own Adam and gradient limit

Written from the plan and its amendments (points 4 to 7), for t61_tests.py. It takes from the trainer only the weights a network starts with and the order of its random calls: for each run a generator
(1000 + seed) that draws the games of a pass and then, in each of two rounds, one shuffle for each kind of game; and one (3000 + seed) that shuffles the attacker's games, those as player 1 first.
"""

import json
import math

import torch

M, CLIP, LAM = 16, 0.2, 0.95


class Net:
    def __init__(self, weights, biases):
        self.w = [x.clone().requires_grad_() for x in weights]
        self.b = [x.clone().requires_grad_() for x in biases]

    def parameters(self):
        return [*self.w, *self.b]

    def copy(self):
        return Net([x.detach() for x in self.w], [x.detach() for x in self.b])

    def __call__(self, x):
        for k in range(3):
            x = x @ self.w[k] + self.b[k]
            if k < 2:
                x = x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))             # GELU
        return x[:, :-1], x[:, -1]


class Run:
    def __init__(self, path, weights, biases, seed, passes, games, rate, alpha, share, every, foe_games, even, foe_rate, foe_rounds, entropy, foe_every, limit, centred=True, end=0.1):
        g = json.load(open(path))
        self.A, self.NI = g["actions"], len(g["player"])
        self.legal, self.x = g["legal"], torch.tensor(g["inputs"], dtype=torch.float64)
        self.ends = list(zip(g["chance"], g["value"], g["own"]))
        self.net, self.passes, self.games, self.rate, self.end = Net(weights, biases), passes, games, rate, end
        self.alpha, self.share, self.every, self.foe_games, self.even = alpha, share, every, foe_games, even
        self.foe_rate, self.foe_rounds, self.entropy, self.foe_every, self.limit, self.centred = foe_rate, foe_rounds, entropy, foe_every, limit, centred
        self.adam = torch.optim.Adam(self.net.parameters(), lr=rate, betas=(0.9, 0.999), eps=1e-8)
        self.draw, self.draw_foe = torch.Generator().manual_seed(1000 + seed), torch.Generator().manual_seed(3000 + seed)
        self.copy = [[1 / len(m) if a in m else 0.0 for a in range(self.A)] for m in self.legal]
        self.clipped = dict(learner=[0, 0, 0], foe=[0, 0, 0])               # over the clip upwards, downwards, and all decisions seen
        self.limited = 0
        self.after = []                                                     # after each pass: both policies

    def log_policy(self, logits, places):
        """Rows of log-probabilities, illegal moves at 0 and never looked at"""
        out = []
        for row, i in zip(logits, places):
            m = self.legal[i]
            p = torch.log_softmax(row[m], 0)
            out.append(torch.stack([p[m.index(a)] if a in m else torch.zeros((), dtype=torch.float64) for a in range(self.A)]))
        return torch.stack(out)

    def plays(self, net):
        with torch.no_grad():
            logits, values = net(self.x)
            p = self.log_policy(logits, range(self.NI)).exp()
        return [[p[i, a].item() if a in self.legal[i] else 0.0 for a in range(self.A)] for i in range(self.NI)], values.tolist()

    def even_play(self, policy, share):
        return [[(1 - share) * x + share / len(m) if a in m else 0.0 for a, x in enumerate(row)] for row, m in zip(policy, self.legal)]

    def play(self, u, one, two):
        """The end of the game that the number u in [0, 1) picks if player 1 plays `one` and player 2 `two`"""
        total, sums = 0.0, []
        for c, _, own in self.ends:
            for policy, moves in zip((one, two), own):
                for z in moves:
                    c = c * policy[z // self.A][z % self.A]
            total += c
            sums.append(total)
        return next(k for k, s in enumerate(sums) if s > u * total)

    def rows(self, end, seat, values):
        """One seat's decisions in one game: (place, move, advantage, return)"""
        _, pay, own = self.ends[end]
        pay, moves = pay if seat == 0 else -pay, own[seat]
        out, after = [], 0.0
        for k in reversed(range(len(moves))):
            v = values[moves[k] // self.A]
            later = pay if k == len(moves) - 1 else values[moves[k + 1] // self.A]
            after = later - v + LAM * after
            out.append((moves[k] // self.A, moves[k] % self.A, after, after + v))
        return out[::-1]

    def step(self, net, adam, rows, old, mean, spread, extra, who):
        """One minibatch: its rows, the old probabilities of what was played, and a term by place"""
        places = [r[0] for r in rows]
        logits, values = net(self.x[places])
        logp = self.log_policy(logits, places)
        total = torch.zeros((), dtype=torch.float64)
        for k, (i, a, adv, ret) in enumerate(rows):
            ratio, adv = logp[k, a].exp() / old[i][a], (adv - mean) / spread
            total = total - torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv) + 0.5 * (values[k] - ret) ** 2 + extra(i, logp[k])
            count = self.clipped[who]
            count[0] += ratio.item() > 1 + CLIP and adv > 0
            count[1] += ratio.item() < 1 - CLIP and adv < 0
            count[2] += 1
        adam.zero_grad()
        (total / len(rows)).backward()
        self.limited += torch.nn.utils.clip_grad_norm_(net.parameters(), self.limit).item() > self.limit
        adam.step()

    def train(self):
        kinds = [self.games - 2 * self.foe_games, self.foe_games, self.foe_games]                       # learner against itself, attacker as player 1, attacker as player 2
        for t in range(1, self.passes + 1):
            if (t - 1) % self.foe_every == 0:
                self.foe = self.net.copy()
                self.foe_adam = torch.optim.Adam(self.foe.parameters(), lr=self.foe_rate, betas=(0.9, 0.999), eps=1e-8)
            for group in self.adam.param_groups:
                group["lr"] = self.rate * (1 - (1 - self.end) * (t - 1) / (self.passes - 1))
            mine, my_values = self.plays(self.net)
            its, its_values = self.plays(self.foe)
            its = self.even_play(its, self.even) if self.even else its
            u = torch.rand(self.games, dtype=torch.float64, generator=self.draw).tolist()
            groups, k = [], 0
            for kind, (one, two) in zip(range(3), ((mine, mine), (its, mine), (mine, its))):
                groups.append([self.play(x, one, two) for x in u[k:k + kinds[kind]]])
                k += kinds[kind]
            learner = [[self.rows(e, 0, my_values) + self.rows(e, 1, my_values) for e in groups[0]], [self.rows(e, 1, my_values) for e in groups[1]], [self.rows(e, 0, my_values) for e in groups[2]]]
            attacker = [[self.rows(e, 0, its_values) for e in groups[1]], [self.rows(e, 1, its_values) for e in groups[2]]]

            def spread_of(kinds_):
                a = [r[2] for games in kinds_ for rows in games for r in rows]
                m = sum(a) / len(a)
                return m, math.sqrt(sum((x - m) ** 2 for x in a) / len(a)) + 1e-8

            m, s = spread_of(attacker)
            entropy = lambda i, logp: self.entropy * sum(logp[a].exp() * logp[a] for a in self.legal[i])                     # noqa: E731  minus the entropy, times its weight
            for _ in range(self.foe_rounds):
                for batch in self.minibatches(attacker, self.draw_foe):
                    self.step(self.foe, self.foe_adam, batch, its, m if self.centred else 0.0, s, entropy, "foe")
            _, s = spread_of(learner)
            toward = self.even_play(self.copy, self.share)
            pull = lambda i, logp, s=s, toward=toward: self.alpha / s * sum(logp[a].exp() * (logp[a] - math.log(toward[i][a])) for a in self.legal[i])       # noqa: E731
            for _ in range(2):
                for batch in self.minibatches(learner, self.draw):
                    self.step(self.net, self.adam, batch, mine, 0.0, s, pull, "learner")
            if t % self.every == 0:
                self.copy = self.plays(self.net)[0]
            self.after.append((self.plays(self.net)[0], self.plays(self.foe)[0]))
        return self

    @staticmethod
    def minibatches(kinds, draw):
        """Each kind shuffled on its own and dealt evenly over the minibatches"""
        out = [[] for _ in range(M)]
        for games in kinds:
            for place, k in enumerate(torch.randperm(len(games), generator=draw).tolist()):
                out[place * M // len(games)] += games[k]
        return out
