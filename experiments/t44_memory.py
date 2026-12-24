"""Topic 44, independent check: how much of the loss of a policy with little memory is the way it was found, and not the memory

    python experiments/t44_memory.py check                    a second implementation, relabelled actions                       (8 seconds)
    python experiments/t44_memory.py learn N FROM TO          A and B on draws FROM to TO with N stages, 1,000 passes (N = 4: `all` too)  -> parts on F:
    python experiments/t44_memory.py climb N FROM TO S STEPS  way C from S random starts a player                              -> parts on F:
    python experiments/t44_memory.py again N DRAW...          both once more on these draws, bit for bit against the parts
    python experiments/t44_memory.py tables                   -> results/t44-memory.csv, results/t44-memory-tables.md

THE GAME (44-pilot/chain.py in claude-scratch; `moves` is copied from there, the rest is written from its docstring). Two hidden types a player, N stages, at each
both pick one of two actions at the same time and then see both. Player 1 gets erf(sum / (0.85 sqrt(2N))), the sum adds R[t1, t2, a, b].

MEMORY. A player knows the stage, its own type and: `last2`, the pairs (a, b) of the last two stages in order; `counts`, how often each pair came up; `all`.

LOSS. Per player: what an opponent who remembers everything gets against its policy (`gain`). NashConv is the sum of the two gains, and the loss is that over
the NashConv of uniform play. So each player's policy can be picked by itself.

WAYS. A: both players have the memory and learn by DCFR(1.5, 0, 2) with alternating updates, regrets of histories that look the same are summed, and so is the own
reach in the average. B: the same, but the opponent of the player in question remembers everything (two runs). Both take the better of average and last policy.
C: ascent on -gain itself: one logit an infoset, Adam, exact gradient. The opponent's max is a soft one (tau log sum exp) whose tau falls to almost zero with the
step size; every step is scored by the true gain, the best step counts, and then the best start. C sees nothing of A or B. Its settings were chosen on draws 1 to 6 with N = 4.

t44-memory.csv, gains not divided by anything: n, draw, memory, way (uniform, A, B, C), player, steps (passes, or steps of C), start (C), avg, last, seen (A and B:
the smallest gain of either at any checkpoint so far, one every 10 passes; C: the best step).
The band in the tables: resamplings of the draws in which A's median loss is 0 (half of the test draws have none) have no share and are left out; how many is
given beside it. That rule was added after the first look at the test. Nothing starts while a training of the ML session writes its log.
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
        if memory == "last2":
            h = h % 4 ** min(k, 2)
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


def learn(U, memory, passes=PASSES, every=EVERY, trace=None):
    """DCFR; memory = (player 1's, player 2's). Yields (pass, player, gain of the average, gain of the last policy)"""
    n, batch = round(math.log(U[0].shape[1], 4)), U[0].shape[0]
    maps = [states(m, n) for m in memory]
    G = [gather(m) for m in maps]
    zero = lambda: [[np.zeros((batch, len(g), 2, 2)) for g in G[p]] for p in (0, 1)]
    regret, total, policy = zero(), zero(), [[np.full((batch, len(g), 2, 2), 0.5) for g in G[p]] for p in (0, 1)]
    wide = [[x[:, m] for x, m in zip(policy[p], maps[p])] for p in (0, 1)]
    for t in range(1, passes + 1):
        up, average = t ** 1.5 / (t ** 1.5 + 1), (t / (t + 1)) ** 2
        for p in (0, 1):
            own, v = reaches(wide[p], p), ends(U[p], reaches(wide[1 - p], 1 - p)[-1])
            for k in reversed(range(n)):
                q = pull(v, p)
                v = (q * wide[p][k]).sum(-1)
                r = regret[p][k] + (G[p][k] @ (q - v[..., None]).reshape(batch, -1, 4)).reshape(batch, -1, 2, 2)
                regret[p][k] = np.where(r > 0, r * up, r * 0.5)
                total[p][k] = (total[p][k] + (G[p][k] @ own[k])[..., None] * policy[p][k]) * average
                policy[p][k] = matched(r)
            wide[p] = [x[:, m] for x, m in zip(policy[p], maps[p])]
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
    return h[-2:] if memory == "last2" else tuple(sorted(h)) if memory == "counts" else h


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
    if what == "tables":
        return tables()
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
    print(f"{what} {' '.join(more)}: {time.process_time():.0f} s of processor time")
    with open(HOME / "cost.txt", "a") as f:
        f.write(f"{time.process_time():.1f} {what} {' '.join(more)}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
