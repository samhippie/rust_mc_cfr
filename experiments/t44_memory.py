"""Topic 44, independent check: how much of the loss of a policy with little memory is the way it was found, and not the memory

    python experiments/t44_memory.py check                    a second implementation, relabelled actions                       (8 seconds)
    python experiments/t44_memory.py learn N FROM TO          A and B on draws FROM to TO with N stages, 1,000 passes (N = 4: `all` too)  -> parts on F:
    python experiments/t44_memory.py climb N FROM TO S STEPS  way C from S random starts a player                              -> parts on F:
    python experiments/t44_memory.py again N DRAW...          both once more on these draws, bit for bit against the parts
    python experiments/t44_memory.py tables                   -> results/t44-memory.csv, results/t44-memory-tables.md

and for part 3 (P7 to P9 and amendments 6 and 9 of the topic file, six stages, 1,000 passes): what the training partner has to remember
    python experiments/t44_memory.py partner TWIST FROM TO         every pair of memories on draws FROM to TO                   -> parts on F:
    python experiments/t44_memory.py partner-check                 last 3 against the dictionary learner, winnings by walking histories
    python experiments/t44_memory.py partner-again TWIST DRAW...   once more on these draws, bit for bit against the parts
    python experiments/t44_memory.py quarter FROM TO               P11: a full-memory opponent in a quarter of the games, twist 1 -> parts on F:
    python experiments/t44_memory.py quarter-check                 a share of 0 and of 1 against the parts of `partner`, a quarter against dictionaries
    python experiments/t44_memory.py quarter-again DRAW...         once more on these draws, bit for bit against the parts
    python experiments/t44_memory.py start FROM TO                 copy and all once more, twist 1, from one random start       -> parts on F:
    python experiments/t44_memory.py start-again DRAW...           once more on these draws, bit for bit against the parts
    python experiments/t44_memory.py partner-tables                -> results/t44-partner.csv, results/t44-partner-tables.md

THE GAME (44-pilot/chain.py in claude-scratch; `moves` is copied from there, the rest is written from its docstring). Two hidden types a player, N stages, at each
both pick one of two actions at the same time and then see both. Player 1 gets erf(sum / (0.85 sqrt(2N))), the sum adds R[t1, t2, a, b].

MEMORY. A player knows the stage, its own type and: `last2` (`last3`), the pairs (a, b) of the last two (three) stages in order; `counts`, how often each pair came up; `all`.

LOSS. Per player: what an opponent who remembers everything gets against its policy (`gain`). NashConv is the sum of the two gains, and the loss is that over
the NashConv of uniform play. So each player's policy can be picked by itself.

WAYS. A: both players have the memory and learn by DCFR(1.5, 0, 2) with alternating updates, regrets of histories that look the same are summed, and so is the own
reach in the average. B: the same, but the opponent of the player in question remembers everything (two runs). Both take the better of average and last policy.
C: ascent on -gain itself: one logit an infoset, Adam, exact gradient. The opponent's max is a soft one (tau log sum exp) whose tau falls to almost zero with the
step size; every step is scored by the true gain, the best step counts, and then the best start. C sees nothing of A or B. Its settings were chosen on draws 1 to 6 with N = 4.

t44-memory.csv, gains not divided by anything: n, draw, memory, way (uniform, A, B, C), player, steps (passes, or steps of C), start (C), avg, last, seen (A and B:
the smallest gain of either at any checkpoint so far, one every 10 passes; C: the best step).
The band in the tables: resamplings of the draws in which A's median loss is 0 (half of the test draws have none) have no share and are left out; how many is
given beside it. That rule was added after the first look at the test. Nothing starts while a training of the ML session writes its log, unless --beside is given.

PART 3. A player with little memory (last2 or counts) learns against a partner who remembers something else: a copy of itself, last3, counts (only for last2) or
all. The loss is as above and always against an opponent who remembers everything. What decides, fixed before the runs: draws 151 to 190, twist 1, 1,000 passes,
per player the better of average and last policy, the ratio of the two medians over the draws (LINES). The 90% band draws the games again; a verdict is called
narrow if the band crosses the line it rests on, and a failed claim if that is so for all of its failed conditions.
Winnings (amendment 9) are the average payoff of the forgetful player's policy minus the game's value for its seat, the mean over the two seats, in % of uniform
play's NashConv. PLUS MEANS THE FORGETFUL PLAYER WINS MORE THAN THE VALUE; between the two trainings, plus means the one against `all` wins. The loss adds the two
seats, so the worst that can happen to these winnings is minus HALF the loss. The value is the payoff between the two average policies of the control (all against
all); it is off by at most the control's NashConv, and it cancels in the mean over the seats.
t44-partner.csv, payoffs not divided by anything, draws 1 to 12 for the comparison with the pilot: twist, draw, memory, partner (none: uniform play), player, steps,
avg and last (gains against the two policies), and of the better one at the end, as payoffs to this player: equilibrium (against the control's average policy),
uniform (against uniform play), other (memory last2 and counts, partner copy or all: against the other training's policy in the other seat).
P11, partner `quarter`: four learners at once. In each seat a forgetful player, whose action values are 0.75 times those against the forgetful player of the other
seat plus 0.25 times those against that seat's opponent; and this opponent, who remembers everything and learns only against the forgetful player of the other seat,
at full weight. Its columns in the csv, for partner copy, quarter and all at 1,000 passes, twist 1, draws 151 to 190: half (against a half-trained player, the average policy
of the copies after 10 passes), copy, quarter and all (against that training's policy in the other seat, the same memory).
Partner `copy-start` and `all-start`: the same trainings from one random start, every regret uniform from 0 to 1e-9 and seeded by the draw (both learners). They
decide nothing; the tables say how far the medians and the claims' ratios move with them.
Histories are numbered in base 4, digit 2a + b, the last stage lowest. Arrays are [batch, history, own type, own action].
"""

import ctypes
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS, HOME = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t44/memory")
TRAINING = Path("D:/claud-ssd-scratch/randbats9/learn/runs")
MEMORIES, PASSES, EVERY, NONE = ("last2", "counts"), 1000, 10, 0.01        # a loss of NONE % of uniform play's or less counts as none
KEYS = ["n", "draw", "memory", "way", "player", "steps", "start"]
COLUMNS = KEYS + ["avg", "last", "seen"]


def moves(seed, spread=1.0, edge=0.5, twist=1.0):                            # chain.py's, unchanged
    r = np.random.default_rng([44000, seed]); g, d = r.normal(size=(2, 2)), r.normal(size=(2, 2, 2, 2)); t = np.array([0, 1])
    return 0.8 * np.tanh((spread * g[None, None] + edge * (t[:, None] - t[None, :])[:, :, None, None] + twist * d) / 2)


# ---------------------------------------------------------------- the game


def payoffs(R, n):
    """[player 1's, player 2's] payoff [1, end history, own type, other's type], chance's 1/4 included"""
    total = np.zeros((1, 2, 2))
    for _ in range(n):
        total = (total[:, None] + R.transpose(2, 3, 0, 1).reshape(1, 4, 2, 2)).reshape(-1, 2, 2)
    u = np.vectorize(math.erf)(total / (0.85 * math.sqrt(2 * n)))[None] / 4
    return [u, -u.swapaxes(2, 3)]


def states(memory, n):
    """For every stage k: the memory state of each of the 4^k histories"""
    out = []
    for k in range(n):
        h = np.arange(4 ** k)
        if memory[:4] == "last":
            h = h % 4 ** min(k, int(memory[4:]))
        elif memory == "counts":
            digits = np.array(list(itertools.product(range(4), repeat=k)), int).reshape(4 ** k, k)
            h = np.unique(np.stack([(digits == c).sum(1) for c in range(4)], 1), axis=0, return_inverse=True)[1].ravel()
        out.append(h)
    return out


def gather(maps):
    return [np.eye(m.max() + 1)[m].T for m in maps]                          # [state, history], ones where they match


def push(reach, s, p):
    """Own reach [B, H, type] and policy [B, H, type, action] -> own reach at the 4H next histories"""
    q = (reach[..., None] * s).swapaxes(2, 3)
    q = q[:, :, :, None] if p == 0 else q[:, :, None]
    return np.broadcast_to(q, (*q.shape[:2], 2, 2, 2)).reshape(q.shape[0], -1, 2)


def pull(v, p):
    """Values [B, 4H, type] -> values of player p's actions [B, H, type, action]; the other's action is summed out (its reach is in v)"""
    return v.reshape(v.shape[0], -1, 2, 2, 2).sum(3 if p == 0 else 2).swapaxes(2, 3)


def ends(u, reach):
    return u[..., 0] * reach[..., :1] + u[..., 1] * reach[..., 1:]           # [B, H, own type], the other's type summed out


def reaches(s, p):
    out = [np.ones((s[0].shape[0], 1, 2))]
    for x in s:
        out.append(push(out[-1], x, p))
    return out


def gain(U, p, s, tau=0.0):
    """What an opponent who remembers everything gets against player p's s (per batch), and its action values"""
    v, q = ends(U[1 - p], reaches(s, p)[-1]), []
    for _ in s:
        x = pull(v, 1 - p)
        q.append(x)
        top = x.max(-1)
        v = top + tau * np.log(np.exp((x - top[..., None]) / tau).sum(-1)) if tau else top
    return v.sum((1, 2)), q[::-1]


# ---------------------------------------------------------------- ways A and B


def matched(r):
    r = np.maximum(r, 0)
    total = r.sum(-1, keepdims=True)
    return np.where(total > 0, r / np.where(total > 0, total, 1), 0.5)


def learn(U, memory, passes=PASSES, every=EVERY, trace=None, start=None):
    """DCFR; memory = (player 1's, player 2's). Yields (pass, player, gain of the average, gain of the last policy). start: a seed for every game, or none"""
    n, batch = round(math.log(U[0].shape[1], 4)), U[0].shape[0]
    maps = [states(m, n) for m in memory]
    G = [gather(m) for m in maps]
    zero = lambda: [[np.zeros((batch, len(g), 2, 2)) for g in G[p]] for p in (0, 1)]
    regret, total, policy = zero(), zero(), [[np.full((batch, len(g), 2, 2), 0.5) for g in G[p]] for p in (0, 1)]
    if start is not None:
        chance = [np.random.default_rng([44, 1, x]) for x in start]
        regret = [[np.stack([c.uniform(0, 1e-9, x.shape[1:]) for c in chance]) for x in regret[p]] for p in (0, 1)]
        policy = [[matched(x) for x in regret[p]] for p in (0, 1)]
    whole = [[np.array_equal(m, np.arange(len(m))) for m in maps[p]] for p in (0, 1)]                                     # nothing to add up
    add = lambda p, k, x: x if whole[p][k] else (G[p][k] @ x.reshape(batch, x.shape[1], -1)).reshape(batch, -1, *x.shape[2:])
    spread = lambda p, table: [x if same else x[:, m] for x, m, same in zip(table, maps[p], whole[p])]
    wide = [spread(p, policy[p]) for p in (0, 1)]
    reach = [reaches(wide[p], p) for p in (0, 1)]
    for t in range(1, passes + 1):
        up, average = t ** 1.5 / (t ** 1.5 + 1), (t / (t + 1)) ** 2
        for p in (0, 1):
            own, v = reach[p], ends(U[p], reach[1 - p][-1])
            for k in reversed(range(n)):
                q = pull(v, p)
                v = (q * wide[p][k]).sum(-1)
                r = regret[p][k] + add(p, k, q - v[..., None])
                regret[p][k] = np.where(r > 0, r * up, r * 0.5)
                total[p][k] = (total[p][k] + add(p, k, own[k])[..., None] * policy[p][k]) * average
                policy[p][k] = matched(r)
            wide[p] = spread(p, policy[p])
            reach[p] = reaches(wide[p], p)
        if t % every == 0 or t == passes:
            for p in (0, 1):
                yield t, p, gain(U, p, [matched(x)[:, m] for x, m in zip(total[p], maps[p])])[0], gain(U, p, wide[p])[0]
    if trace is not None:
        trace.extend([policy, [[matched(x) for x in total[p]] for p in (0, 1)]])


def rows_learn(n, draws):
    U = [np.concatenate(x) for x in zip(*(payoffs(moves(d), n) for d in draws))]
    out = []
    for p in (0, 1):
        g = gain(U, p, [np.full((1, 4 ** k, 2, 2), 0.5) for k in range(n)])[0]
        out += [(n, d, "none", "uniform", p + 1, 0, 0, x, x, x) for d, x in zip(draws, g)]
    runs = [("A", m, (m, m), (0, 1)) for m in MEMORIES] + [("B", m, (m, "all"), (0,)) for m in MEMORIES] + [("B", m, ("all", m), (1,)) for m in MEMORIES]
    for way, name, memory, whose in runs + ([("A", "all", ("all", "all"), (0, 1))] if n <= 4 else []):
        seen = np.full((2, len(draws)), np.inf)
        for t, p, a, b in learn(U, memory):
            seen[p] = np.minimum(seen[p], np.minimum(a, b))
            if p in whose and t in (100, 300, PASSES):
                out += [(n, d, name, way, p + 1, t, 0, *x) for d, x in zip(draws, zip(a, b, seen[p]))]
    return out


# ---------------------------------------------------------------- way C


RATE, TAU = (0.1, 0.0003), (0.003, 0.000001)                                 # first and last, falling geometrically


def climb(U, p, memory, starts, steps, z=None, seed=0, rate=RATE, tau=TAU):
    """Best true gain and the last step's, per start (and the best policies)"""
    n = round(math.log(U[0].shape[1], 4))
    maps = states(memory, n)
    G = gather(maps)
    if z is None:
        r = np.random.default_rng([44, seed, p, MEMORIES.index(memory)])
        z = [np.log(1 / r.uniform(0.02, 0.98, (starts, len(g), 2)) - 1) for g in G]
    z = [x.copy() for x in z]
    m1, m2 = [np.zeros_like(x) for x in z], [np.zeros_like(x) for x in z]
    best, kept = np.full(len(z[0]), np.inf), [np.zeros((*x.shape, 2)) for x in z]
    for i in range(steps + 1):
        f = i / steps
        lr, soft = rate[0] * (rate[1] / rate[0]) ** f, tau[0] * (tau[1] / tau[0]) ** f
        x1 = [1 / (1 + np.exp(-x)) for x in z]
        policy = [np.stack([1 - x, x], -1) for x in x1]
        s = [x[:, m] for x, m in zip(policy, maps)]
        now = gain(U, p, s)[0]
        better = now < best
        best = np.where(better, now, best)
        for a, b in zip(kept, policy):
            a[better] = b[better]
        if i == steps:
            return best, now, kept
        q = gain(U, p, s, soft)[1]
        reply = [np.exp((x - x.max(-1, keepdims=True)) / soft) for x in q]
        v, own = ends(U[p], reaches([x / x.sum(-1, keepdims=True) for x in reply], 1 - p)[-1]), reaches(s, p)
        for k in reversed(range(n)):
            q = pull(v, p)
            v = (q * s[k]).sum(-1)
            g = (G[k] @ (own[k] * (q[..., 1] - q[..., 0]))) * x1[k] * (1 - x1[k])
            m1[k] = 0.9 * m1[k] + 0.1 * g
            m2[k] = 0.999 * m2[k] + 0.001 * g * g
            z[k] = np.clip(z[k] + lr * (m1[k] / (1 - 0.9 ** (i + 1))) / (np.sqrt(m2[k] / (1 - 0.999 ** (i + 1))) + 1e-12), -12, 12)


def rows_climb(n, draws, starts, steps):
    out = []
    for d in draws:
        U = payoffs(moves(d), n)
        for m in MEMORIES:
            for p in (0, 1):
                best, last, _ = climb(U, p, m, starts, steps, seed=d)
                out += [(n, d, m, "C", p + 1, steps, i + 1, np.nan, y, x) for i, (x, y) in enumerate(zip(best, last))]
    return out


# ---------------------------------------------------------------- checks: the rules once more, history by history


def slow_state(memory, h):
    return h[-int(memory[4:]):] if memory[:4] == "last" else tuple(sorted(h)) if memory == "counts" else h


def slow_pay(R, n, t, h):
    return math.erf(sum(R[t[0], t[1], a, b] for a, b in h) / (0.85 * math.sqrt(2 * n)))


def slow_gain(R, n, p, policy):
    """policy(own type, history) -> two probabilities. By recursion over the opponent's infosets"""
    def value(tq, h, reach):
        if len(h) == n:
            return sum(reach[tp] * (1 if p else -1) * slow_pay(R, n, (tq, tp) if p else (tp, tq), h) / 4 for tp in (0, 1))
        return max(sum(value(tq, h + (((y, x) if p else (x, y)),), [reach[tp] * policy(tp, h)[x] for tp in (0, 1)]) for x in (0, 1)) for y in (0, 1))
    return sum(value(tq, (), [1.0, 1.0]) for tq in (0, 1))


def slow_plans(R, n, p, policy):
    """The same by trying every pure plan of the opponent (n = 2)"""
    spots = [h for k in range(n) for h in itertools.product(itertools.product((0, 1), repeat=2), repeat=k)]
    result = 0
    for tq in (0, 1):
        best = -9
        for plan in itertools.product((0, 1), repeat=len(spots)):
            does, v = dict(zip(spots, plan)), 0
            for tp in (0, 1):
                for own in itertools.product((0, 1), repeat=n):
                    h, chance = (), 0.25
                    for x in own:
                        chance *= policy(tp, h)[x]
                        h += (((does[h], x) if p else (x, does[h])),)
                    v += chance * (1 if p else -1) * slow_pay(R, n, (tq, tp) if p else (tp, tq), h)
            best = max(best, v)
        result += best
    return result


def slow_learn(R, n, memory, passes):
    """Way A or B on dictionaries. Returns the last and the average policy, both keyed by (player, stage, type, state)"""
    regret, total = {}, {}
    def now(table, key):
        r = [max(x, 0) for x in table.get(key, (0, 0))]
        return [x / sum(r) for x in r] if sum(r) > 0 else [0.5, 0.5]
    key = lambda p, t, h: (p, len(h), t[p], slow_state(memory[p], h))
    for t in range(1, passes + 1):
        for p in (0, 1):
            add, weight = {}, {}
            def walk(types, h, reach):
                if len(h) == n:
                    return (-1 if p else 1) * slow_pay(R, n, types, h)
                k, mine, other = key(p, types, h), now(regret, key(p, types, h)), now(regret, key(1 - p, types, h))
                q = [0, 0]
                for x in (0, 1):
                    for y in (0, 1):
                        after = [0, 0]
                        after[p], after[1 - p] = reach[p] * mine[x], reach[1 - p] * other[y]
                        q[x] += other[y] * walk(types, h + (((y, x) if p else (x, y)),), after)
                v = mine[0] * q[0] + mine[1] * q[1]
                for x in (0, 1):
                    add.setdefault(k, [0, 0])[x] += reach[1 - p] * (q[x] - v) / 4
                    weight.setdefault(k, [0, 0])[x] += reach[p] * mine[x] / 2   # each own history is met once for each type of the other
                return v
            for types in itertools.product((0, 1), repeat=2):
                walk(types, (), [1, 1])
            for k in add:
                r = [a + b for a, b in zip(regret.get(k, (0, 0)), add[k])]
                regret[k] = [x * (t ** 1.5 / (t ** 1.5 + 1) if x > 0 else 0.5) for x in r]
                total[k] = [(a + b) * (t / (t + 1)) ** 2 for a, b in zip(total.get(k, (0, 0)), weight[k])]
    return {k: now(regret, k) for k in regret}, {k: now(total, k) for k in total}


def pairs(h, k):
    return tuple(divmod(h // 4 ** (k - 1 - i) % 4, 2) for i in range(k))


def check():
    source = Path("C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot/chain.py").read_text(encoding="utf-8")
    space = {"np": np}
    exec(source[source.index("def moves"):source.index("def write")], space)
    print("moves is chain.py's on draws 1 to 150:", all(np.array_equal(moves(d), space["moves"](d)) for d in range(1, 151)))
    r, worst, plans = np.random.default_rng(1), 0, 0
    for n, d, memory in [(n, d, m) for n in (2, 3) for d in (201, 202, 203) for m in ("last2", "counts", "all")]:
        R, maps = moves(d), states(memory, n)
        U = payoffs(R, n)
        for p in (0, 1):
            policy = [r.dirichlet((0.5, 0.5), (1, m.max() + 1, 2)) for m in maps]
            table = {(k, t, slow_state(memory, pairs(h, k))): policy[k][0, maps[k][h], t] for k in range(n) for h in range(4 ** k) for t in (0, 1)}
            fast, look = gain(U, p, [x[:, m] for x, m in zip(policy, maps)])[0][0], lambda t, h: table[len(h), t, slow_state(memory, h)]
            worst = max(worst, abs(fast - slow_gain(R, n, p, look)))
            if n == 2:
                plans = max(plans, abs(fast - slow_plans(R, n, p, look)))
    print(f"gain against the recursion, N = 2 and 3, 36 random policies: largest difference {worst:.1e}; against all pure plans, N = 2: {plans:.1e}")
    worst = 0
    for n, d, memory, passes in [(2, 204, ("counts", "counts"), 30), (3, 205, ("last2", "last2"), 12), (3, 206, ("counts", "all"), 12), (3, 207, ("all", "last2"), 12)]:
        fast, slow = [], slow_learn(moves(d), n, memory, passes)
        list(learn(payoffs(moves(d), n), memory, passes, trace=fast))
        for p, k in itertools.product((0, 1), range(n)):
            for h, t, which in itertools.product(range(4 ** k), (0, 1), (0, 1)):
                worst = max(worst, np.abs(fast[which][p][k][0, states(memory[p], n)[k][h], t] - slow[which][p, k, t, slow_state(memory[p], pairs(h, k))]).max())
    print(f"A and B against a learner on dictionaries, 4 runs, last and average policies: largest difference {worst:.1e}")
    n, h0 = 4, np.arange(256)
    for flips in ((1, 0), (0, 1), (1, 1)):
        worst = {"A": 0, "B": 0, "C": 0}
        for d in (208, 209):
            R = moves(d)
            other = R[:, :, ::-1] if flips[0] else R
            other = other[..., ::-1] if flips[1] else other
            U, V = payoffs(R, n), payoffs(other, n)
            for m in MEMORIES:
                for way, memory in (("A", (m, m)), ("B", (m, "all"))):
                    x, y = (np.array([(a[0], b[0]) for _, _, a, b in learn(u, memory, 100)]) for u in (U, V))
                    worst[way] = max(worst[way], np.abs(x - y).max())
                maps = states(m, n)
                for p in (0, 1):
                    z = [np.random.default_rng([d, k]).normal(size=(3, x.max() + 1, 2)) for k, x in enumerate(maps)]
                    w = [x.copy() for x in z]
                    for k in range(n):
                        h = np.arange(4 ** k)
                        w[k][:, maps[k][h ^ sum((2 * flips[0] + flips[1]) * 4 ** i for i in range(k))]] = z[k][:, maps[k][h]] * (-1 if flips[p] else 1)
                    worst["C"] = max(worst["C"], np.abs(climb(U, p, m, 3, 300, z)[0] - climb(V, p, m, 3, 300, w)[0]).max())
        print("relabelled actions of player", {(1, 0): "1", (0, 1): "2", (1, 1): "1 and 2"}[flips], "- largest difference in gains:", {k: f"{v:.1e}" for k, v in worst.items()})


def losses(t, n, memory):
    """Per draw, in % of uniform play's NashConv: every way and `other`, per player the better of B and C"""
    t = t[t.n == n]
    whole = t[t.way == "uniform"].groupby("draw").avg.sum()
    t = t[t.memory == memory].assign(gain=t[["avg", "last"]].min(axis=1))
    two = lambda x: (100 * x.unstack().sum(axis=1, min_count=2) / whole).dropna()
    by = lambda x, c="gain", how="min": getattr(x.groupby(["draw", "player"])[c], how)()
    out = {}
    for way in ("A", "B"):
        x = t[t.way == way]
        for steps in sorted(x.steps.unique()):
            out[f"{way}{steps}" if steps < PASSES else way] = two(by(x[x.steps == steps]))
        end = x[x.steps == PASSES]
        for c in ("avg", "last", "seen"):
            out[f"{way} {c}"] = two(by(end, c))
    c = t[t.way == "C"]
    if len(c):
        out |= {"C": two(by(c, "seen")), "C median start": two(by(c, "seen", "median")), "C worst start": two(by(c, "seen", "max"))}
        b, c = by(t[(t.way == "B") & (t.steps == PASSES)]), by(c, "seen")
        out["other"] = two(np.minimum(b, c))
        out["all three"] = two(np.minimum(np.minimum(b, c), by(t[(t.way == "A") & (t.steps == PASSES)])))
    return pd.DataFrame(out)


def removed(x, way, against="A"):
    """1 - median(way) / median(A), its 90% band over 20,000 resamplings of the draws, and what part of them has no such number because A's median loss is 0"""
    a, b = x[against].to_numpy(), x[way].to_numpy()
    i = np.random.default_rng(44).integers(len(a), size=(20000, len(a)))
    a2, b2 = np.median(a[i], 1), np.median(b[i], 1)
    low, high = np.quantile(1 - b2[a2 > NONE] / a2[a2 > NONE], (0.05, 0.95))
    return f"{100 * (1 - np.median(b) / np.median(a)):.0f}% ({100 * low:.0f} to {100 * high:.0f}; none in {100 * (a2 <= NONE).mean():.0f}%)"


def tables():
    t = read().sort_values(KEYS)
    t.to_csv(RESULTS / "t44-memory.csv", index=False)
    out = ["# Topic 44: the loss of little memory, by the way the policy was found", "",
           "Made by `python experiments/t44_memory.py tables`; the words are explained in that script. Losses are in % of uniform play's NashConv.", ""]
    row = lambda *c: out.append("| " + " | ".join(str(x) for x in c) + " |")
    for n, name, draws in [(4, "Test: draws 141 to 150, N = 4", range(141, 151)), (6, "Exploring: draws 1 to 12, N = 6", range(1, 13)), (4, "Exploring: draws 1 to 6, N = 4 (A and B only, for the comparison with the pilot)", range(1, 7))]:
        part = t[(t.n == n) & t.draw.isin(draws)]
        if not len(part):
            continue
        got = {m: losses(part, n, m) for m in MEMORIES}
        out += ["## " + name, ""]
        ways = [w for w in ("A100", "A300", "A", "A avg", "A last", "A seen", "B100", "B300", "B", "B avg", "B last", "B seen", "C median start", "C worst start", "C", "other", "all three") if w in got["last2"]]
        row("Median loss", *MEMORIES); row(*["---"] * 3)
        for w in ways:
            row(w, *(f"{got[m][w].median():.3f}" for m in MEMORIES))
        if n == 4 and len(x := losses(part, n, "all")):
            out += ["", f"`all` with A, 1,000 passes: median loss {x.A.median():.4f}, largest {x.A.max():.4f}."]
        if "C" in ways:
            c = part[part.way == "C"]
            out += ["", f"C: {c.start.max()} starts, {c.steps.max()} steps.", ""]
            row("Share of A's loss removed: 1 - median / median, 90% band over draws", *MEMORIES); row(*["---"] * 3)
            for w in ("other", "B", "C"):
                row(w, *(removed(got[m], w) for m in MEMORIES))
            row("other, against A seen", *(removed(got[m], "other", "A seen") for m in MEMORIES))
            row("other, median of the draws' own shares", *(f"{100 * (1 - got[m].other / got[m].A).median():.0f}%" for m in MEMORIES))
            lossy = {m: got[m][got[m].A > NONE] for m in MEMORIES}
            row("draws where A has a loss (over 0.01%)", *(f"{len(lossy[m])} of {len(got[m])}" for m in MEMORIES))
            row("other, medians over those draws only", *(removed(lossy[m], "other").split(";")[0] + ")" for m in MEMORIES))
            row("other, sums over all draws", *(f"{100 * (1 - got[m].other.sum() / got[m].A.sum()):.0f}%" for m in MEMORIES))
            row("draws where other removes more than a third", *(f"{(got[m].other < got[m].A * 2 / 3).sum()} of {len(got[m])}" for m in MEMORIES))
        out.append("")
        row("Loss at 1,000 passes over that at 300, draws with a loss: smallest, median, largest", *MEMORIES); row(*["---"] * 3)
        for w in ("A", "B"):
            r = {m: (got[m][w] / got[m][w + "300"])[got[m][w + "300"] > NONE] for m in MEMORIES}
            row(w, *(f"{r[m].min():.2f}, {r[m].median():.2f}, {r[m].max():.2f} ({len(r[m])} draws)" for m in MEMORIES))
        out.append("")
        cols = [w for w in ("A", "B", "C", "other") if w in ways]
        row("Draw", *(f"{m} {w}" for m in MEMORIES for w in cols)); row(*["---"] * (1 + 2 * len(cols)))
        for d in got["last2"].index:
            row(d, *(f"{got[m][w][d]:.3f}" for m in MEMORIES for w in cols))
        out.append("")
    (RESULTS / "t44-memory-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


# ---------------------------------------------------------------- part 3: the training partner


STAGES, TEST, PILOT, TWISTS = 6, range(151, 191), range(1, 13), (1.0, 0.5)
PARTNERS = {"last2": ("copy", "last3", "counts", "all"), "counts": ("copy", "last3", "all")}
PKEYS = ["twist", "draw", "memory", "partner", "player", "steps"]
PCOLUMNS = PKEYS + ["avg", "last", "equilibrium", "uniform", "other"]
# claim, memory, partner, over which partner, "at most" or "at least" this and it holds, beyond this and it speaks against
LINES = [("P7", "last2", "all", "copy", "at most", 0.5, 0.8), ("P7", "counts", "all", "copy", "at most", 0.5, 0.8), ("P8", "counts", "last3", "copy", "at least", 0.7, 0.4),
         ("P9", "last2", "last3", "copy", "at most", 0.75, 0.75), ("P9", "last2", "last3", "all", "at least", 1.3, 1.3)]


def payoff(U, p, s, other):
    """Player p's average payoff with s against the other player's `other`, per batch"""
    return (reaches(s, p)[-1] * ends(U[p], reaches(other, 1 - p)[-1])).sum((1, 2))


def rows_partner(twist, draws, n=STAGES, passes=PASSES):
    U = [np.concatenate(x) for x in zip(*(payoffs(moves(d, twist=twist), n) for d in draws))]
    none, out = np.full(len(draws), np.nan), []
    even = [np.full((len(draws), 4 ** k, 2, 2), 0.5) for k in range(n)]
    def row(memory, partner, p, steps, *x):
        out.extend((twist, d, memory, partner, p + 1, steps, *y) for d, y in zip(draws, zip(*x)))
    def train(memory):
        """Per player: gains at 300 and at the end, the better policy and the average one, a row for every history"""
        end = []
        gains = {(t, p): (a, b) for t, p, a, b in learn(U, memory, passes, 100, end) if t in (300, passes)}
        result = []
        for p in (0, 1):
            maps, (a, b) = states(memory[p], n), gains[passes, p]
            last, average = ([x[:, m] for x, m in zip(end[i][p], maps)] for i in (0, 1))
            result.append((gains, [np.where((a <= b)[:, None, None, None], x, y) for x, y in zip(average, last)], average))
        return result
    for p in (0, 1):
        g = gain(U, p, even)[0]
        row("uniform", "none", p, 0, g, g, none, none, none)
    control = train(("all", "all"))
    perfect = [control[p][2] for p in (0, 1)]
    kept = {("all", "all"): control}
    for memory, partners in PARTNERS.items():
        for partner in partners:
            if partner == "copy":
                kept[memory, partner] = train((memory, memory))
            else:
                kept[memory, partner] = [train((memory, partner))[0], train((partner, memory))[1]]
    for (memory, partner), result in kept.items():
        for p in (0, 1):
            gains, best, average = result[p]
            row(memory, partner, p, 300, *gains[300, p], none, none, none)
            s, rival = average if memory == "all" else best, {"copy": "all", "all": "copy"}.get(partner) if memory != "all" else None
            against = payoff(U, p, s, kept[memory, rival][1 - p][1]) if rival else none
            row(memory, partner, p, passes, *gains[passes, p], payoff(U, p, s, perfect[1 - p]), payoff(U, p, s, even), against)
    return pd.DataFrame(out, columns=PCOLUMNS)


def partner_losses(t, steps=PASSES):
    """Per draw (rows) and (memory, partner), in % of uniform play's NashConv"""
    whole = t[t.memory == "uniform"].groupby("draw").avg.sum()
    x = t[(t.memory != "uniform") & (t.steps == steps)]
    x = x.assign(gain=x[["avg", "last"]].min(axis=1)).pivot_table(index="draw", columns=["memory", "partner"], values="gain", aggfunc="sum")
    return 100 * x.div(whole, axis=0)


def winnings(t):
    """Per draw: mean over the seats of payoff minus value, in % of uniform play's NashConv; and the value for player 1 with the control's NashConv"""
    whole = t[t.memory == "uniform"].groupby("draw").avg.sum()
    end = t[(t.steps == PASSES)]
    c = end[end.memory == "all"]
    value = c[c.player == 1].set_index("draw").equilibrium
    x = end[end.partner.isin(["copy", "all"]) & (end.memory != "all")]
    mine = x.draw.map(value) * np.where(x.player == 1, 1, -1)
    x = x.assign(**{k: 100 * (x[k] - mine) / x.draw.map(whole) for k in ("equilibrium", "uniform", "other")})
    return x.groupby(["memory", "partner", "draw"])[["equilibrium", "uniform", "other"]].mean(), pd.DataFrame({"value": 100 * value / whole, "error": 100 * c.groupby("draw").avg.sum() / whole})


class Learner:
    """`learn`'s update for one seat, so that a seat can have two of them"""

    def __init__(s, p, memory, n, batch):
        s.p, s.maps = p, states(memory, n)
        s.whole, s.G = [np.array_equal(m, np.arange(len(m))) for m in s.maps], gather(s.maps)
        s.regret, s.total = ([np.zeros((batch, len(g), 2, 2)) for g in s.G] for _ in (0, 1))
        s.settle([np.full((batch, len(g), 2, 2), 0.5) for g in s.G])

    def settle(s, policy):
        s.policy, s.wide = policy, s.spread(policy)
        s.reach = reaches(s.wide, s.p)

    def spread(s, table):
        return [x if same else x[:, m] for x, m, same in zip(table, s.maps, s.whole)]

    def add(s, k, x):
        return x if s.whole[k] else (s.G[k] @ x.reshape(len(x), x.shape[1], -1)).reshape(len(x), -1, *x.shape[2:])

    def step(s, U, rival, t):
        """One pass against an opponent who gets to the ends with chances `rival`"""
        up, average, v, policy = t ** 1.5 / (t ** 1.5 + 1), (t / (t + 1)) ** 2, ends(U[s.p], rival), [None] * len(s.maps)
        for k in reversed(range(len(s.maps))):
            q = pull(v, s.p)
            v = (q * s.wide[k]).sum(-1)
            r = s.regret[k] + s.add(k, q - v[..., None])
            s.regret[k] = np.where(r > 0, r * up, r * 0.5)
            s.total[k] = (s.total[k] + s.add(k, s.reach[k])[..., None] * s.policy[k]) * average
            policy[k] = matched(r)
        s.settle(policy)

    def average(s):
        return s.spread([matched(x) for x in s.total])


def learn_share(U, memory, share, passes=PASSES, at=(300, PASSES)):
    """P11's four learners. {(passes, player): gains of average and last} and the two forgetful learners"""
    n, batch, gains = round(math.log(U[0].shape[1], 4)), U[0].shape[0], {}
    F, O = ([Learner(p, m, n, batch) for p in (0, 1)] for m in (memory, "all"))
    for t in range(1, passes + 1):
        for p in (0, 1):
            forgetful, knowing = F[1 - p].reach[-1], O[1 - p].reach[-1]
            F[p].step(U, (1 - share) * forgetful + share * knowing, t)
            O[p].step(U, forgetful, t)
        if t in at:
            gains |= {(t, p): (gain(U, p, F[p].average())[0], gain(U, p, F[p].wide)[0]) for p in (0, 1)}
    return gains, F


SHARE, HALF, TRAININGS = 0.25, 10, ("copy", "quarter", "all")
QLINES = [("P11", "last2", "quarter", "copy", "at most", 0.7, 0.9), ("P11", "counts", "quarter", "copy", "at most", 0.5, 0.9)]
QCOLUMNS = PCOLUMNS[:-1] + ["half", *TRAININGS]


def better(gains, average, last):
    return [np.where((gains[0] <= gains[1])[:, None, None, None], x, y) for x, y in zip(average, last)]


def rows_quarter(draws, n=STAGES, passes=PASSES):
    """The other two trainings are run again for their policies, which `partner` doesn't keep; partner-tables compares their gains with the parts"""
    U = [np.concatenate(x) for x in zip(*(payoffs(moves(d), n) for d in draws))]
    even, none, out = [np.full((len(draws), 4 ** k, 2, 2), 0.5) for k in range(n)], np.full(len(draws), np.nan), []
    def train(memory, passes=passes):
        end = []
        gains = {p: (a, b) for t, p, a, b in learn(U, memory, passes, passes, end)}
        last, average = ([[x[:, m] for x, m in zip(end[i][p], states(memory[p], n))] for p in (0, 1)] for i in (0, 1))
        return gains, average, [better(gains[p], average[p], last[p]) for p in (0, 1)]
    def row(memory, partner, p, steps, *x):
        out.extend((1.0, d, memory, partner, p + 1, steps, *y) for d, y in zip(draws, zip(*x)))
    perfect = train(("all", "all"))[1]
    for memory in PARTNERS:
        half = train((memory, memory), HALF)[1]
        same, one, two = train((memory, memory)), train((memory, "all")), train(("all", memory))
        gains, F = learn_share(U, memory, SHARE, passes)
        policy = {"copy": same[2], "all": [one[2][0], two[2][1]], "quarter": [better(gains[passes, p], F[p].average(), F[p].wide) for p in (0, 1)]}
        last = {"copy": same[0], "all": {0: one[0][0], 1: two[0][1]}, "quarter": {p: gains[passes, p] for p in (0, 1)}}
        for p in (0, 1):
            row(memory, "quarter", p, 300, *gains[300, p], *[none] * 6)
            for name in TRAININGS:
                s = policy[name][p]
                row(memory, name, p, passes, *last[name][p], *(payoff(U, p, s, x[1 - p]) for x in (perfect, (even, even), half)),
                    *(payoff(U, p, s, policy[x][1 - p]) if x != name else none for x in TRAININGS))
    return pd.DataFrame(out, columns=QCOLUMNS)


def rows_start(draws, n=STAGES, passes=PASSES):
    U = [np.concatenate(x) for x in zip(*(payoffs(moves(d), n) for d in draws))]
    out = []
    for m in PARTNERS:
        for name, memory, whose in (("copy", (m, m), (0, 1)), ("all", (m, "all"), (0,)), ("all", ("all", m), (1,))):
            for t, p, a, b in learn(U, memory, passes, 100, start=draws):
                if p in whose and t in (300, passes):
                    out += [(1.0, d, m, name + "-start", p + 1, t, *x) + (np.nan,) * 6 for d, x in zip(draws, zip(a, b))]
    return pd.DataFrame(out, columns=QCOLUMNS)


def start_section(t, row, head, band):
    t = t[t.draw.isin(t[t.partner == "all-start"].draw)]
    loss = partner_losses(t)
    yield from [f"## One random start instead of none. Draws {loss.index.min()} to {loss.index.max()} ({len(loss)} draws), twist 1. Decides nothing", "",
                "The columns without a start are for the same draws, so they are not the numbers that decide.", ""]
    yield head("The player remembers", "Trained against", "Median loss without a start", "From a random start", "Draws lower, higher, same with it", "Largest move of a draw, points", "Loss with it over loss without, draws where neither is 0: smallest, median, largest")
    for q in ("copy", "all"):
        for m in PARTNERS:
            a, b = loss[m, q + "-start"], loss[m, q]
            r = (a / b)[(a > NONE) & (b > NONE)]
            yield row(m, q, band(middle(b), 3), band(middle(a), 3), f"{(a < b - NONE).sum()}, {(a > b + NONE).sum()}, {((a - b).abs() <= NONE).sum()}", f"{(a - b).abs().max():.2f}", f"{r.min():.2f}, {r.median():.2f}, {r.max():.2f}")
    copies, both = loss.copy(), loss.copy()
    for m in PARTNERS:
        copies[m, "copy"] = both[m, "copy"] = loss[m, "copy-start"]
        both[m, "all"] = loss[m, "all-start"]
    yield ""
    yield head("Claim", "Ratio of medians", "Line", "No start, these draws", "Copy from a random start", "Copy and all from a random start")
    for a, b, c in zip(*(verdicts(x, LINES + QLINES)[1] for x in (loss, copies, both))):
        yield row(a[0], a[1], a[3], *(f"{x[2]}: {x[4]}" for x in (a, b, c)))
    yield ""


def quarter_read():
    parts = [pd.read_csv(f) for f in sorted((HOME / "quarter").glob("*.csv"))]
    return pd.concat(parts, ignore_index=True)[QCOLUMNS].sort_values(PKEYS, ignore_index=True) if parts else pd.DataFrame(columns=QCOLUMNS)


def quarter_section(t, row, head, band):
    """P11's part of the tables; t is the csv's twist 1 and draws 151 to 190"""
    loss, early = partner_losses(t), partner_losses(t, 300)
    claims, lines = verdicts(loss, QLINES)
    yield from ["## P11: a partner who remembers everything in a quarter of the games. Draws 151 to 190, twist 1", "", f"{loss['last2', 'quarter'].count()} draws.", "", f"**{claims[0][0]}: {claims[0][1]}**.", ""]
    yield head("Claim", "Ratio of medians", "Value and band", "Line", "Reading")
    for x in lines:
        yield row(*x)
    yield ""
    yield head("The player remembers", "Trained against", "Median loss", "At 300 passes", "Over the copy: ratio of medians", "Ratio of geometric means", "Draws lower, higher, same than the copy", "1,000 over 300 passes: smallest, median, largest")
    for m in PARTNERS:
        for q in TRAININGS:
            a, b, r = loss[m, q], loss[m, "copy"], (loss[m, q] / early[m, q])[early[m, q] > NONE]
            both = (a > NONE) & (b > NONE)
            logs = np.log(a[both] / b[both]).to_numpy()
            g = np.exp((logs.mean(), *np.quantile(logs[again_drawn(len(logs))].mean(1), (0.05, 0.95))))
            yield row(m, q, band(middle(a), 3), f"{early[m, q].median():.3f}", *(("-", "-", "-") if q == "copy" else (band(ratio(a, b), 3), f"{band(g, 3)}, {both.sum()} draws where neither is 0", f"{(a < b - NONE).sum()}, {(a > b + NONE).sum()}, {((a - b).abs() <= NONE).sum()}")), f"{r.min():.2f}, {r.median():.2f}, {r.max():.2f}")
    whole = t[t.memory == "uniform"].groupby("draw").avg.sum()
    value = t[(t.memory == "all") & (t.player == 1) & (t.steps == PASSES)].set_index("draw").equilibrium
    x = t[t.partner.isin(TRAININGS) & (t.memory != "all") & (t.steps == PASSES)]
    mine, rivals = x.draw.map(value) * np.where(x.player == 1, 1, -1), ["equilibrium", "uniform", "half", *TRAININGS]
    won = x.assign(**{k: 100 * (x[k] - mine) / x.draw.map(whole) for k in rivals}).groupby(["memory", "partner", "draw"])[rivals].mean()
    yield from ["", "Winnings of the three trainings, as above: payoff minus the game's value, mean over the two seats, medians over the draws; plus means more than the value. Half-trained: the copies' average policy after 10 passes.", ""]
    yield head("Memory", "Trained against", "Against the near-equilibrium", "Against uniform play", "Against the half-trained", *(f"Against `{q}`" for q in TRAININGS))
    for m in PARTNERS:
        for q in TRAININGS:
            yield row(m, q, *(band(middle(won.loc[m, q][c]), 3) if c != q else "-" for c in rivals))
    yield ""
    yield head("Memory", "Difference in winnings, draw by draw", "Against", "Median", "Mean", "Draws more, less, same")
    for m in PARTNERS:
        for a, b in (("quarter", "copy"), ("all", "copy"), ("quarter", "all")):
            for c, name in (("equilibrium", "the near-equilibrium"), ("uniform", "uniform play"), ("half", "the half-trained"), (b, f"`{b}`, head to head")):
                d = won.loc[m, a][c] - (won.loc[m, b][c] if c != b else 0)
                yield row(m, f"{a} minus {b}", name, band(middle(d), 3), f"{d.mean():.3f}", f"{(d > NONE).sum()}, {(d < -NONE).sum()}, {(d.abs() <= NONE).sum()}")
    yield ""
    yield head("Draw", *(f"{m}, {q}" for m in PARTNERS for q in TRAININGS))
    for d in loss.index:
        yield row(d, *(f"{loss[m, q][d]:.3f}" for m in PARTNERS for q in TRAININGS))
    yield ""


def slow_share(R, n, memory, share, passes):
    """learn_share's forgetful players on dictionaries: last and average policy, keyed by (player, stage, type, state)"""
    regret, total = {}, {}
    def now(table, key):
        r = [max(x, 0) for x in table.get(key, (0, 0))]
        return [x / sum(r) for x in r] if sum(r) > 0 else [0.5, 0.5]
    key = lambda who, p, types, h: (who, p, len(h), types[p], slow_state(memory if who == "forgetful" else "all", h))
    for t in range(1, passes + 1):
        for p in (0, 1):
            add, weight = {}, {}
            def walk(who, rival, games, types, h, own, other):
                if len(h) == n:
                    return (-1 if p else 1) * slow_pay(R, n, types, h)
                k, y = key(who, p, types, h), now(regret, key(rival, 1 - p, types, h))
                x = now(regret, k)
                q = [sum(y[b] * walk(who, rival, games, types, h + (((b, a) if p else (a, b)),), own * x[a], other * y[b]) for b in (0, 1)) for a in (0, 1)]
                v = x[0] * q[0] + x[1] * q[1]
                for a in (0, 1):
                    add.setdefault(k, [0, 0])[a] += games * other * (q[a] - v) / 4
                    weight.setdefault(k, [0, 0])[a] += own * x[a]
                return v
            for who, rival, games in (("forgetful", "forgetful", 1 - share), ("forgetful", "knowing", share), ("knowing", "forgetful", 1)):
                for types in itertools.product((0, 1), repeat=2):
                    walk(who, rival, games, types, (), 1, 1)
            for k in add:
                r = [a + b for a, b in zip(regret.get(k, (0, 0)), add[k])]
                regret[k] = [x * (t ** 1.5 / (t ** 1.5 + 1) if x > 0 else 0.5) for x in r]
                total[k] = [(a + b) * (t / (t + 1)) ** 2 for a, b in zip(total.get(k, (0, 0)), weight[k])]
    return [{k[1:]: now(table, k) for k in table if k[0] == "forgetful"} for table in (regret, total)]


def quarter_check():
    worst, moved = 0, 9
    for n, d, memory in ((4, 224, "last2"), (3, 222, "counts"), (4, 223, "last2")):
        U, slow = payoffs(moves(d), n), slow_share(moves(d), n, memory, SHARE, 10)
        F, copy = learn_share(U, memory, SHARE, 10)[1], learn_share(U, memory, 0, 10)[1]
        for p, k in itertools.product((0, 1), range(n)):
            for h, t in itertools.product(range(4 ** k), (0, 1)):
                at = p, k, t, slow_state(memory, pairs(h, k))
                worst = max(worst, *(np.abs(x[k][0, h, t] - y[at]).max() for x, y in ((F[p].wide, slow[0]), (F[p].average(), slow[1]))))
        moved = min(moved, max(np.abs(x - y).max() for p in (0, 1) for x, y in zip(F[p].average(), copy[p].average())))
    print(f"a share of a quarter against dictionaries, N = 3 and 4, 3 runs of 10 passes, last and average policies: largest difference {worst:.1e} (a share of 0 is {moved:.2f} or more away)")
    old, draws = partner_read().set_index(PKEYS), list(PILOT)
    U = [np.concatenate(x) for x in zip(*(payoffs(moves(d), STAGES) for d in draws))]
    for share, partner in ((0, "copy"), (1, "all")):
        for memory in PARTNERS:
            gains, off = learn_share(U, memory, share)[0], []
            for (t, p), x in gains.items():
                for name, y in zip(("avg", "last"), x):
                    off += list(np.abs(y - [old.loc[(1.0, d, memory, partner, p + 1, t), name] for d in draws]))
            print(f"a share of {share} against the parts of `{partner}`, {memory}, draws 1 to 12, 300 and 1,000 passes: {len(off)} gains, largest difference {max(off):.1e}")


def again_drawn(n):
    return np.random.default_rng(44).integers(n, size=(20000, n))


def ratio(a, b):
    """median(a) / median(b), its 90% band over resamplings of the draws, and what part of these has no ratio because median(b) is 0"""
    a, b = np.asarray(a), np.asarray(b)
    i = again_drawn(len(a))
    a2, b2 = np.median(a[i], 1), np.median(b[i], 1)
    return np.median(a) / np.median(b), *np.quantile(a2[b2 > NONE] / b2[b2 > NONE], (0.05, 0.95)), (b2 <= NONE).mean()


def middle(x):
    x = np.asarray(x)
    return np.median(x), *np.quantile(np.median(x[again_drawn(len(x))], 1), (0.05, 0.95))


def verdicts(loss, conditions=LINES):
    """[(claim, verdict)] and a line for every condition"""
    parts, lines = {}, []
    for claim, memory, partner, over, way, good, bad in conditions:
        r, low, high, none = ratio(loss[memory, partner], loss[memory, over])
        sign = 1 if way == "at most" else -1
        state = "holds" if sign * r <= sign * good else "against" if sign * r > sign * bad else "undecided"
        narrow = any(low < x < high for x in {"holds": (good,), "against": (bad,), "undecided": (good, bad)}[state])
        parts.setdefault(claim, []).append((state, narrow))
        lines.append((claim, f"{memory}: {partner} / {over}", f"{r:.3f} ({low:.3f} to {high:.3f})", f"{way} {good}" + (f", against beyond {bad}" if bad != good else ""), state + (", narrow" if narrow else "")))
    out = []
    for claim, x in parts.items():
        state = "against" if any(s == "against" for s, _ in x) else "undecided" if any(s == "undecided" for s, _ in x) else "holds"
        narrow = [b for s, b in x if s == state]
        out.append((claim, state + (", narrow" if (all(narrow) if state == "against" else any(narrow)) else "")))
    return out, lines


def partner_read():
    parts = [pd.read_csv(f) for f in sorted((HOME / "partner").glob("*.csv"))]
    return pd.concat(parts, ignore_index=True)[PCOLUMNS].sort_values(PKEYS, ignore_index=True)


def partner_tables():
    t, more = partner_read(), quarter_read()
    if len(more):                                                           # the runs that both have must be the same, then one row each
        both = t.merge(more, on=PKEYS, suffixes=("", "_again"))
        assert len(both) == (more.partner != "quarter").sum() and all((both[c] == both[c + "_again"]).all() for c in ("avg", "last", "equilibrium", "uniform"))
        started = [pd.read_csv(f) for f in sorted((HOME / "start").glob("*.csv"))]
        t = pd.concat([t.merge(more[PKEYS + ["half", *TRAININGS]], on=PKEYS, how="left"), more[more.partner == "quarter"], *started], ignore_index=True).sort_values(PKEYS, ignore_index=True)
    t.to_csv(RESULTS / "t44-partner.csv", index=False)
    out = ["# Topic 44, part 3: what the training partner remembers", "",
           "Made by `python experiments/t44_memory.py partner-tables`; the words are explained in that script. Six stages, win or loss. Losses are in % of uniform play's NashConv, bands are 90% over the draws.", ""]
    row = lambda *c: out.append("| " + " | ".join(str(x) for x in c) + " |")
    head = lambda *c: (row(*c), row(*["---"] * len(c)))
    band = lambda x, d=2: f"{x[0]:.{d}f} ({x[1]:.{d}f} to {x[2]:.{d}f})"
    pairs_ = [(m, q) for m, qs in PARTNERS.items() for q in qs]
    for name, twist, draws in [("The test: draws 151 to 190, twist 1", 1.0, TEST), ("Without a line: draws 151 to 190, twist 0.5", 0.5, TEST), ("Exploring: draws 1 to 12, twist 1", 1.0, PILOT)]:
        part = t[(t.twist == twist) & t.draw.isin(draws)]
        if not len(part):
            continue
        loss, early = partner_losses(part), partner_losses(part, 300)
        out += ["## " + name, "", f"{len(loss)} draws." + ("" if len(loss) == len(draws) else " INCOMPLETE."), ""]
        if draws is TEST and twist == 1:
            claims, lines = verdicts(loss)
            out += ["; ".join(f"**{c}: {v}**" for c, v in claims) + ".", ""]
            head("Claim", "Ratio of medians", "Value and band", "Line", "Reading")
            for x in lines:
                row(*x)
            out.append("")
        head("The player remembers", "The partner remembers", "Median loss", "At 300 passes", "1,000 over 300 passes: smallest, median, largest", "Draws with no loss (0.01% or less)")
        for m, q in pairs_ + [("all", "all")]:
            x, y = loss[m, q], early[m, q]
            r = (x / y)[y > NONE]
            row(m, q, band(middle(x), 3), f"{y.median():.3f}", f"{r.min():.2f}, {r.median():.2f}, {r.max():.2f}" if len(r) else "-", f"{(x <= NONE).sum()} of {len(x)}")
        out += ["", f"Control, `all` on both sides: largest loss {loss['all', 'all'].max():.3f}.", ""]
        head("Memory", "Partner", "Over partner", "Ratio of medians", "Ratio of geometric means", "Lower, higher, same (within 0.01 points)", "Resamplings without a ratio")
        for m, qs in PARTNERS.items():
            for i, over in enumerate(qs):
                for q in qs[i + 1:]:
                    a, b = loss[m, q], loss[m, over]
                    r, both = ratio(a, b), (a > NONE) & (b > NONE)
                    logs = np.log(a[both] / b[both]).to_numpy()
                    g = np.exp((logs.mean(), *np.quantile(logs[again_drawn(len(logs))].mean(1), (0.05, 0.95))))
                    row(m, q, over, band(r, 3), band(g, 3) + ("" if both.all() else f", the {both.sum()} draws where neither is 0"), f"{(a < b - NONE).sum()}, {(a > b + NONE).sum()}, {((a - b).abs() <= NONE).sum()}", f"{100 * r[3]:.0f}%")
        won, value = winnings(part)
        out += ["", "Winnings: average payoff minus the game's value, mean over the two seats, medians over the draws. Plus: the forgetful player wins more than the value.", ""]
        head("Memory", "Trained against", "Against the near-equilibrium", "Against uniform play", "Against the other training", "For comparison, minus half the loss")
        for m in PARTNERS:
            for q in ("copy", "all"):
                x = won.loc[m, q]
                row(m, q, *(band(middle(x[c]), 3) for c in ("equilibrium", "uniform", "other")), f"{-loss[m, q].median() / 2:.3f}")
        out.append("")
        head("Memory", "`all` minus copy, draw by draw", "Median", "Mean", "Draws where `all` wins more, less, same")
        for m in PARTNERS:
            for c, what in (("equilibrium", "against the near-equilibrium"), ("uniform", "against uniform play"), ("other", "against each other (`all`'s own winnings)")):
                d = won.loc[m, "all"][c] - (won.loc[m, "copy"][c] if c != "other" else 0)
                row(m, what, band(middle(d), 3), f"{d.mean():.3f}", f"{(d > NONE).sum()}, {(d < -NONE).sum()}, {(d.abs() <= NONE).sum()}")
        out += ["", f"The game's value for player 1, in the same unit: median size {value.value.abs().median():.2f}, from {value.value.min():.2f} to {value.value.max():.2f}; its error bar (the control's NashConv) at most {value.error.max():.3f}.", ""]
        head("Draw", *(f"{m}, {q}" for m, q in pairs_), "all, all", "value")
        for d in loss.index:
            row(d, *(f"{loss[c][d]:.3f}" for c in pairs_ + [("all", "all")]), f"{value.value[d]:.2f}")
        out.append("")
        if draws is TEST and twist == 1 and len(more):
            for x in quarter_section(part, row, head, band):                 # row and head write their line themselves
                out.extend([x] if isinstance(x, str) else [])
            if (part.partner == "copy-start").any():
                for x in start_section(part, row, head, band):
                    out.extend([x] if isinstance(x, str) else [])
    (RESULTS / "t44-partner-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


def partner_check():
    r, worst, apart = np.random.default_rng(2), 0, 9
    for d, memory in ((211, ("last3", "last3")), (212, ("last2", "last3")), (213, ("last3", "counts"))):
        fast, full, slow, n = [], [], slow_learn(moves(d), 5, memory, 8), 5
        U = payoffs(moves(d), n)
        list(learn(U, memory, 8, trace=fast)), list(learn(U, [m if m != "last3" else "all" for m in memory], 8, trace=full))
        for p, k in itertools.product((0, 1), range(n)):
            for h, t, which in itertools.product(range(4 ** k), (0, 1), (0, 1)):
                worst = max(worst, np.abs(fast[which][p][k][0, states(memory[p], n)[k][h], t] - slow[which][p, k, t, slow_state(memory[p], pairs(h, k))]).max())
        p = memory.index("last3")
        apart = min(apart, np.abs(fast[1][p][4][0][states("last3", n)[4]] - full[1][p][4][0]).max())
    print(f"last 3 against the learner on dictionaries, N = 5, 3 runs of 8 passes, last and average policies: largest difference {worst:.1e} (`all` in its place is {apart:.2f} or more away)")
    worst = 0
    for n, d in itertools.product((2, 3), (214, 215, 216)):
        R, U = moves(d, twist=0.5 if d == 215 else 1), None
        U = payoffs(R, n)
        s = [[r.dirichlet((0.5, 0.5), (1, 4 ** k, 2)) for k in range(n)] for _ in (0, 1)]
        number = lambda h: sum((2 * a + b) * 4 ** (len(h) - 1 - i) for i, (a, b) in enumerate(h))
        def walk(types, h):
            if len(h) == n:
                return slow_pay(R, n, types, h)
            x, y = (s[p][len(h)][0, number(h), types[p]] for p in (0, 1))
            return sum(x[a] * y[b] * walk(types, h + ((a, b),)) for a in (0, 1) for b in (0, 1))
        v = sum(walk(types, ()) / 4 for types in itertools.product((0, 1), repeat=2))
        worst = max(worst, abs(v - payoff(U, 0, s[0], s[1])[0]), abs(v + payoff(U, 1, s[1], s[0])[0]))
    print(f"average winnings against walking the histories, N = 2 and 3, 6 pairs of random policies, both seats: largest difference {worst:.1e}")


# ---------------------------------------------------------------- stages


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_uint32]
    assert k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def quiet():
    ages = [time.time() - f.stat().st_mtime for f in TRAINING.glob("*/log.jsonl")]
    if ages and min(ages) < 180:
        sys.exit(f"a training wrote its log {min(ages):.0f} s ago: not started")


def read(pattern="*.csv"):
    parts = [pd.read_csv(f) for f in sorted(HOME.glob(pattern))]
    return pd.concat(parts, ignore_index=True)[COLUMNS] if parts else pd.DataFrame(columns=COLUMNS)


def main(what, *more):
    idle()
    HOME.mkdir(parents=True, exist_ok=True)
    if what in ("tables", "partner-tables"):
        return tables() if what == "tables" else partner_tables()
    if "--beside" in more:
        more = [x for x in more if x != "--beside"]
    else:
        quiet()
    if what == "check":
        check()
    elif what in ("learn", "climb"):
        n, first, last, *size = map(int, more)
        draws = list(range(first, last + 1))
        rows = rows_learn(n, draws) if what == "learn" else rows_climb(n, draws, *size)
        pd.DataFrame(rows, columns=COLUMNS).to_csv(HOME / f"{what}-{n}-{first}-{last}.csv", index=False)
    elif what == "again":
        n, *draws = map(int, more)
        old = read()
        old = old[(old.n == n) & old.draw.isin(draws)]
        c = old[old.way == "C"]
        rows = rows_learn(n, draws) + rows_climb(n, draws, int(c.start.max()), int(c.steps.max()))
        both = old.merge(pd.DataFrame(rows, columns=COLUMNS), on=KEYS, how="outer", suffixes=("", "_new"), indicator=True)
        same = all(((both[c] == both[c + "_new"]) | (both[c].isna() & both[c + "_new"].isna())).all() for c in ("avg", "last", "seen"))
        print(f"N = {n}, draws {draws}: {len(both)} rows, all in both: {(both._merge == 'both').all()}, bit for bit the same: {same}")
    elif what == "partner":
        (HOME / "partner").mkdir(exist_ok=True)
        rows_partner(float(more[0]), list(range(int(more[1]), int(more[2]) + 1))).to_csv(HOME / "partner" / f"{'-'.join(more)}.csv", index=False)
    elif what == "partner-check":
        partner_check()
    elif what == "quarter":
        (HOME / "quarter").mkdir(exist_ok=True)
        rows_quarter(list(range(int(more[0]), int(more[1]) + 1))).to_csv(HOME / "quarter" / f"{'-'.join(more)}.csv", index=False)
    elif what == "start":
        (HOME / "start").mkdir(exist_ok=True)
        rows_start(list(range(int(more[0]), int(more[1]) + 1))).to_csv(HOME / "start" / f"{'-'.join(more)}.csv", index=False)
    elif what == "start-again":
        draws, old = list(map(int, more)), pd.concat([pd.read_csv(f) for f in sorted((HOME / "start").glob("*.csv"))])
        old, new = (x.sort_values(PKEYS, ignore_index=True)[PCOLUMNS[:8]] for x in (old[old.draw.isin(draws)], rows_start(draws)))
        print(f"draws {draws}: {len(old)} rows against {len(new)}, bit for bit the same: {old.equals(new)}")
    elif what == "quarter-check":
        quarter_check()
    elif what == "quarter-again":
        draws, old = list(map(int, more)), quarter_read()
        old, new = old[old.draw.isin(draws)].reset_index(drop=True), rows_quarter(draws).sort_values(PKEYS, ignore_index=True)
        print(f"draws {draws}: {len(old)} rows against {len(new)}, bit for bit the same: {old.equals(new)}")
    elif what == "partner-again":
        twist, draws = float(more[0]), list(map(int, more[1:]))
        old, new = partner_read(), rows_partner(twist, draws).sort_values(PKEYS, ignore_index=True)
        old = old[(old.twist == twist) & old.draw.isin(draws)].reset_index(drop=True)
        print(f"twist {twist}, draws {draws}: {len(old)} rows against {len(new)}, bit for bit the same: {old.equals(new)}")
    print(f"{what} {' '.join(more)}: {time.process_time():.0f} s of processor time")
    with open(HOME / "cost.txt", "a") as f:
        f.write(f"{time.process_time():.1f} {what} {' '.join(more)}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
