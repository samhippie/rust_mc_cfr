"""Topic T4 of the theory branch: one decision asked as a tree of small ones. The trees, the games, and an engine that runs many games at once.
Plan: topics/theory/batch-01/T4.md in the docs repository. Runs: th04_run.py. Reading by the lines: th04_read.py.

    python experiments/th04_games.py            the tests on known answers (about 5 s, through th_slot.py)

TREES are nested tuples of action numbers: (0, 1, 2, 3) is one decision, ((0, 1), (2, 3)) three small ones. A list instead of a number means
"these actions as one, played evenly" (the coarse game of the warm start). `fitted` draws one from a table V of values, a row for each action,
`spread` says what the law at the end of a run foretells for it.

GAMES come from th_games.py, or are a `Shot`: every player moves once, at the same time, with K equally likely private values.
"""
import copy
import os
import sys
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import th_games as G
from scipy.cluster.hierarchy import fcluster, linkage

HALF = replace(G.RULES["pdcfr+"], theta=0.5)                      # half prediction, the rule of the main line
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
LOOKS = sorted({round(10 ** (k / 20)) for k in range(121)})       # 20 looks a decade, as in the draft's first look

# ------------------------------------------------------------------------------------------------ trees


def flat(n):
    return tuple(range(n))


def halving(names):
    """Neighbours together: the range cut in two again and again"""
    names = list(names)
    if len(names) <= 2:
        return tuple(names) if len(names) > 1 else names[0]
    cut = round(len(names) / 2)
    return halving(names[:cut]), halving(names[cut:])


def leaves(tree):
    return [tree] if not isinstance(tree, tuple) else [a for t in tree for a in leaves(t)]


def by_lot(tree, rng):
    """The same shape, the actions dealt by lot"""
    names = dict(zip(sorted(leaves(tree)), rng.permutation(sorted(leaves(tree))).tolist()))
    deal = lambda t: tuple(map(deal, t)) if isinstance(t, tuple) else names[t]
    return deal(tree)


def fitted(V, step=0.5):
    """The draft's tree. The most alike actions are joined first (average distance between the rows of V). Then a small decision goes
    into the one above it, unless the distance at which it was joined is at most `step` times the one above"""
    n = len(V)
    if n < 3:
        return flat(n)
    L = linkage(V, "average")
    high = np.r_[np.zeros(n), L[:, 2]]

    def go(c):
        if c < n:
            return c
        out, todo = [], [int(k) for k in L[c - n, :2]]
        while todo:
            k = todo.pop(0)
            if k >= n and high[k] > step * high[c]:
                todo = [int(j) for j in L[k - n, :2]] + todo
            else:
                out.append(go(k))
        return tuple(out)
    return go(2 * n - 2)


def derived(V):
    """The same with the step that the law at the end of a run gives for many large groups (T4.md)"""
    return fitted(V, 0.5 ** 0.5)


def spread(A, trees):
    """What the law at the end of a run says beforehand (T4.md): (strongest over weakest rotation)^2 of a matrix game whose players ask their choice
    as these trees, at even play over the actions, if every decision has seen the same swings of the other player"""
    sides = []
    for V, tree in ((A, trees[0]), (-A.T, trees[1])):
        rows, todo = [], [(tree, 1.0)]                             # rows' rows = M, the player's part of a rotation
        while todo:
            t, reach = todo.pop()
            parts = [leaves(u) for u in t]
            w = np.array([len(p) for p in parts]) / sum(map(len, parts))
            x = np.array([np.isin(np.arange(len(V)), p) / len(p) for p in parts])
            D = x - w @ x                                         # each part's play less the decision's
            seen = D @ V
            total = np.linalg.norm(seen - seen.mean(1, keepdims=True)) / np.linalg.norm(w)      # the decision's regret sum, in some unit
            rows.append((reach / total) ** 0.5 * D)
            todo += [(u, reach * share) for u, share in zip(t, w) if isinstance(u, tuple)]
        sides.append(np.concatenate(rows))
    # Until 29 December 2026, 07:00 (T4's runs) this took eigenvalues and dropped squares below 1e-9 of the largest. In 3 of the 1,152 forecasts at 16 actions
    # and 14 of the 576 at 64 that was the weakest rotation itself. The stored `foretold` are the old ones
    h = np.linalg.svd(sides[0] @ A @ sides[1].T, compute_uv=False)
    h = h[h > 1e-9 * h[0]]
    return (h[0] / h[-1]) ** 2


def groups(V, k):
    """At most k groups of alike actions, each to be played as one action"""
    label = fcluster(linkage(V, "average"), k, "maxclust")
    return tuple(np.flatnonzero(label == c).tolist() for c in np.unique(label))


# ------------------------------------------------------------------------------------------------ games in which everybody moves once


class Table:
    """A game given by both players' sequences (G.Side) and the payoffs, times chance, by pairs of sequences"""

    def __init__(self, side, A, span):
        self.side, self.A, self.range = side, sp.csr_matrix(A), float(span)

    def gradient(self, p, other):
        return self.A @ other if p == 0 else -(self.A.T @ other)


class Shot(Table):
    """Payoffs A[k, i, l, j] to player 0 when it has the private value k and picks i, and player 1 has l and picks j"""

    def __init__(self, A):
        A = np.asarray(A, float)
        self.pay = A = A[None, :, None] if A.ndim == 2 else A
        K, n, L, m = A.shape
        side = lambda k, n: G.Side(np.zeros(k, int), np.full(k, n), np.zeros(k, int), None, None, None)
        super().__init__([side(K, n), side(L, m)], np.pad(A.reshape(K * n, L * m) / (K * L), ((1, 0), (1, 0))), A.max() - A.min())

    def tree(self):
        """The same as a tree, for the lab's program"""
        K, n, L, m = self.pay.shape
        if K * L == 1:
            return G.Game.matrix(self.pay[0, :, 0])
        return G.Game.from_tree(G.Chance([(1 / (K * L), G.Decision(0, k, {i: G.Decision(1, l, {j: G.End(self.pay[k, i, l, j]) for j in range(m)})
                                                                          for i in range(n)})) for k in range(K) for l in range(L)]))


def waves(n, length, seed, count=60):
    """Payoffs that change smoothly, over a distance `length` of the range of actions (0 to 1). The same waves on every grid"""
    s, rng = (np.arange(n) + 0.5) / n, np.random.default_rng(seed)
    w, start = rng.normal(size=(count, 2)) / length, rng.uniform(0, 2 * np.pi, count)
    return sum(np.cos(a * s[:, None] + b * s[None] + c) for (a, b), c in zip(w, start))


def auction(n, seed, everybody_pays):
    """Sealed bids from 0 to 1 for one thing, four private values a player. Player 0 gets its own gain less the other's"""
    b, v = np.arange(n) / (n - 1), np.sort(np.random.default_rng(seed).uniform(size=(2, 4)))
    win = (np.sign(np.subtract.outer(b, b)) + 1) / 2
    p, q, mine, other = v[0][:, None, None, None], v[1][None, None, :, None], b[None, :, None, None], b[None, None, None]
    win = win[None, :, None]
    return win * p - (1 - win) * q - mine + other if everybody_pays else win * (p - mine) - (1 - win) * (q - other)


def duel(n, seed):
    """When to shoot, one silent shot each. The chance to hit is time to a random power"""
    a, b = np.exp(np.random.default_rng(seed).uniform(-np.log(2), np.log(2), 2)) if seed is not None else (1, 1)
    time, i = (np.arange(n) + 1) / n, np.arange(n)
    s, r, i, j = (time ** a)[:, None], (time ** b)[None], i[:, None], i[None]
    return np.where(i < j, s - (1 - s) * r, np.where(i > j, (1 - r) * s - r, s - r))


def planted(k, m, eps, rng):
    """k groups of m actions a player. The groups are unlike, their members differ by eps as much. The actions are dealt by lot"""
    n = k * m
    a, b = (rng.permutation(n) for _ in (0, 1))
    A = np.kron(rng.normal(size=(k, k)), np.ones((m, m))) + eps * rng.normal(size=(n, n))
    return A[np.ix_(a, b)], [tuple(tuple(np.flatnonzero(c // m == g).tolist()) for g in range(k)) for c in (a, b)]


def mixture(n, seed):
    rng, k = np.random.default_rng((seed, n)), round(n ** 0.5)
    return planted(k, n // k, 10 ** rng.uniform(-1.5, -0.5), rng)[0]


def one_side_smooth(n, seed, length=0.3):
    """Critic 3's: every column is a smooth random function of the row, drawn on its own"""
    t = np.arange(n) / (n - 1)
    K = np.linalg.cholesky(np.exp(-np.subtract.outer(t, t) ** 2 / (2 * length ** 2)) + 1e-9 * np.eye(n))
    return K @ np.random.default_rng((seed, n)).normal(size=(n, n))


ONE_MOVE = {                                                      # set 1. The first seven have alike actions on both sides
    "smooth 0.1": lambda n, s: waves(n, 0.1, s), "smooth 0.3": lambda n, s: waves(n, 0.3, s), "smooth 1": lambda n, s: waves(n, 1.0, s),
    "first-price": lambda n, s: auction(n, s, False), "all-pay": lambda n, s: auction(n, s, True), "duel": duel, "mixture": mixture,
    "unlike": lambda n, s: np.random.default_rng((s, n)).normal(size=(n, n)), "one side": one_side_smooth}
ALIKE = list(ONE_MOVE)[:7]


def one_move(family, n, seed):
    """In units of the payoff range"""
    A = ONE_MOVE[family](n, seed)
    return Shot(A / (A.max() - A.min()))


# ------------------------------------------------------------------------------------------------ games with several decisions


def two_turns(first, later):
    """A Side: one decision of `first` actions, and after action i, for each (i, number) in `later`, a decision of so many actions"""
    return G.Side(np.array([0] + [1 + i for i, _ in later]), np.array([first] + [c for _, c in later]), np.array([0] + [1] * len(later)), None, None, None)


def two_auctions(seed, units=24):
    """Two things sold one after the other to the highest sealed bid (equal bids: not sold). The winner pays from a budget of 1. Both learn who
    won the first, not the bids. What a thing is worth to whom is drawn between 0.3 and 1.3, and known"""
    v, bids = np.random.default_rng(seed).uniform(0.3, 1.3, (2, 2)), np.arange(units + 1)
    gain = lambda thing, i, j: np.where(i > j, v[0, thing] - i / units, np.where(j > i, j / units - v[1, thing], 0.0))
    later = [(i, units - i * (won > 0) + 1) for i in bids for won in (1, 0, -1)]      # a player's own bid, and how many bids are left to it
    side, second = two_turns(units + 1, later), gain(1, bids[:, None], bids[None])
    A = np.zeros((side.n, side.n))
    for i in bids:
        for j in bids:
            won = np.sign(i - j)
            a, b = 1 + 3 * i + 1 - won, 1 + 3 * j + 1 + won
            A[side.start[a]:, side.start[b]:][:side.count[a], :side.count[b]] = gain(0, i, j) + second[:side.count[a], :side.count[b]]
    return Table([side, copy.copy(side)], A, A.max() - A.min())


def two_shots(seed, n=24):
    """When to shoot, two silent shots each. The first hit wins. The chance to hit is time to a random power"""
    power, time = np.exp(np.random.default_rng(seed).uniform(-np.log(2), np.log(2), 2)), (np.arange(n) + 1) / n
    pairs = np.array([(i, j) for i in range(n - 1) for j in range(i + 1, n)])
    hit = [np.where((pairs[:, :1] == np.arange(n)) | (pairs[:, 1:] == np.arange(n)), time ** a, 0.0) for a in power]
    nobody, pay = 1.0, 0.0                                        # the chance that nobody has hit so far, by pair of plans
    for t in range(n):
        s, r = hit[0][:, t][:, None], hit[1][:, t][None]
        pay, nobody = pay + nobody * (s - r), nobody * (1 - s) * (1 - r)
    side = lambda: two_turns(n - 1, [(i, n - 1 - i) for i in range(n - 1)])
    return Table([side(), side()], np.pad(pay, ((n, 0), (n, 0))), pay.max() - pay.min())


def poker(seed, seen, ranks=10, count=64):
    """One street: check, or bet one of 64 sizes, then fold or call. The caller sees the size, or only that there is a bet"""
    rng = np.random.default_rng(seed)
    hand, sizes = np.sort(rng.uniform(size=(2, ranks))), np.geomspace(rng.uniform(0.1, 0.5), rng.uniform(2, 8), count)
    pot = np.tanh(3 * np.subtract.outer(*hand))                   # what is left of the pot of 1 a player after more cards, on average

    def dealt(a, b):
        call = {m: G.Decision(1, (b, m if seen else 0), {"fold": G.End(1.0), "call": G.End(pot[a, b] * (1 + s))}) for m, s in enumerate(sizes)}
        return G.Decision(0, a, {"check": G.End(pot[a, b])} | call)
    return G.Game.from_tree(G.Chance([(ranks ** -2, dealt(a, b)) for a in range(ranks) for b in range(ranks)]), f"poker {seed}")


SEVERAL = {"two auctions": two_auctions, "two shots": two_shots, "hidden sizes": lambda s: poker(s, False), "seen sizes": lambda s: poker(s, True),
           "dice": lambda s: G.Game.lab(f"liars-dice:4+skew:0.5:{s}")}


def table(game, p, seed=None):
    """By sequence of player p: what the action is worth against every single action of the other (seed None, for a Shot), or against 16 random
    players, if player p goes on evenly"""
    side, other = game.side[p], game.side[1 - p]
    if seed is None:
        return game.A.toarray()[:, 1:] if p == 0 else -game.A.toarray().T[:, 1:]
    rng = np.random.default_rng(seed + p)
    Y = np.stack([other.plan(other.share(rng.exponential(size=other.n))) for _ in range(16)], 1)
    return side.values(game.gradient(p, Y), side.uniform)[0]


def ask(game, how, seed=None):
    """Both players' trees: {information set: how(the rows of its actions in the table)}"""
    out = []
    for p, side in enumerate(game.side):
        V = table(game, p, seed)
        out.append({k: how(V[a:a + n]) for k, (a, n) in enumerate(zip(side.start, side.count)) if n > 2})
    return out


# ------------------------------------------------------------------------------------------------ many games at once


class Many:
    """Several games side by side, each with its own trees, for th_games.State. games: anything with .side and .A. trees: for each game a pair
    of {information set: tree}, sets without one stay one decision. at[p]: for each sequence of the games as given, one after the other, the
    sequence that takes its place here. w[p]: its share there, 1 unless several actions are played as one. game[p]: whose sequence it is."""

    def __init__(self, games, trees=None):
        self.side, self.at, self.w, self.home, self.first, self.game = [], [], [], [], [], []
        for p in (0, 1):
            sides = [g.side[p] for g in games]
            first = np.cumsum([0] + [s.n for s in sides])
            at, w = np.zeros(first[-1], int), np.ones(first[-1])
            after = [{} for _ in games]                           # the information sets that follow each sequence
            for s, a in zip(sides, after):
                for k, q in enumerate(s.parent.tolist()):
                    a.setdefault(q, []).append(k)
            tree = lambda g, k: (trees[g][p] if trees else {}).get(k) or flat(sides[g].count[k])
            level, parent, count, depth, home, n, d = [(g, k, tree(g, k), 0) for g in range(len(games)) for k in after[g].get(0, [])], [], [], [], [], 1, 0
            while level:
                deeper = []
                for g, k, t, above in level:
                    parent.append(above), count.append(len(t)), depth.append(d), home.append(g)
                    for s, part in enumerate(t, n):
                        if isinstance(part, tuple):
                            deeper.append((g, k, part, s))
                            continue
                        for a in part if isinstance(part, list) else [part]:
                            old = int(sides[g].start[k]) + a
                            at[first[g] + old], w[first[g] + old] = s, 1 / len(part) if isinstance(part, list) else 1.0
                            deeper += [(g, j, tree(g, j), s) for j in after[g].get(old, [])]
                    n += len(t)
                level, d = deeper, d + 1
            self.side.append(G.Side(np.array(parent), np.array(count), np.array(depth), None, None, None))
            self.at.append(at), self.w.append(w), self.first.append(first[:-1])
            self.game.append(np.repeat(np.arange(len(games)), np.diff(first)))
            self.home.append(np.array(home)[:self.side[p].levels[0][0].stop])
        self.count, self.range = len(games), np.array([g.range for g in games])
        self.A = sp.block_diag([g.A for g in games], "csr")
        self.AT = self.A.T.tocsr()

    def given(self, plans):
        """Both players' plans by the sequences of the games as given"""
        return [x[at] * w for x, at, w in zip(plans, self.at, self.w)]

    def outcome(self, p, y):
        """What player p gets by ending right after each of the sequences as given, against the other's plan (by sequences as given)"""
        return self.A @ y if p == 0 else -(self.AT @ y)

    def gradient(self, p, plan):
        return np.bincount(self.at[p], self.outcome(p, plan[self.at[1 - p]] * self.w[1 - p]) * self.w[p], self.side[p].n)

    def errors(self, x):
        """NashConv of each game, in payoffs. x: plans by sequences as given"""
        out = 0.0
        for p, side in enumerate(self.side):
            g = self.outcome(p, x[1 - p])
            v = side.values(np.bincount(self.at[p], g * self.w[p], side.n))[1]
            out = out + g[self.first[p]] + np.bincount(self.home[p], v[:len(self.home[p])], self.count)
        return out


def plays(many, state):
    """Both players' plans, by sequences of the games as given: [the average's, the last strategy's]"""
    return many.given([X / X[0] for X in state.X]), many.given([side.plan(s) for side, s in zip(many.side, state.current())])


def reached(many, state, games):
    """For each game (without trees) both players' regret sums, by its own information sets"""
    return [[S[np.searchsorted(side.start, at[first[g] + own.start], "right") - 1] for S, side, at, first, own in
             zip(state.sums(), many.side, many.at, many.first, game.side)] for g, game in enumerate(games)]


def race(many, rule, most, stop, state=None):
    """Runs all games until each has had an error (average or last strategy) below `stop`, at most `most` passes. Errors are shares of the
    payoff range. -> the passes looked at, errors[look, game, (average, last)], and for each player the plays (average, last) by sequence of the
    games as given, from each game's first look below `stop`"""
    state, at, out, done = state or G.State(many, rule), [], [], np.zeros(many.count, bool)
    kept, begun = [np.full((2, len(a)), np.nan, "f4") for a in many.at], state.t
    for t in [t for t in LOOKS if t <= most]:
        while state.t < begun + t:
            state.step()
        both = plays(many, state)
        at.append(t), out.append(np.stack([many.errors(x) for x in both], 1) / many.range[:, None])
        new = (out[-1].min(1) < stop) & ~done
        for p in (0, 1) if new.any() else ():
            here = new[many.game[p]]
            for k, x in enumerate(both):
                kept[p][k][here] = x[p][here]
        done |= new
        if done.all():
            break
    return np.array(at), np.array(out), kept


def first_below(at, errors, line):
    """[game, (the better of both, average, last)]: the first look with an error below the line, inf if there is none"""
    e = np.concatenate([errors.min(2, keepdims=True), errors], 2) < line
    return np.where(e.any(0), at[e.argmax(0)], np.inf)


def warm(games, rule, passes, share=4, clock=True):
    """The second rival. First the coarse game: each decision's actions in n / share groups of alike ones, each played as one action, evenly
    inside. After `passes` passes every action of the full, flat game gets its group's regret sum and last regret, times (n / number of groups) /
    (size of its group). So play goes on as it was, and with steps as long as before. The average begins anew. clock: the pass number goes on
    (discounts near 1), else it begins at 1 again. -> the full games, the State to go on from, and what the coarse passes cost in full ones"""
    coarse = Many(games, [ask(g, lambda V: groups(V, len(V) // share)) for g in games])
    c, full = G.run(coarse, rule, passes), Many(games)
    s = G.State(full, replace(rule, delay=passes) if clock else rule)
    s.t = passes if clock else 0
    for p, side in enumerate(coarse.side):
        size = np.bincount(coarse.at[p], minlength=side.n)
        mean = np.r_[1.0, np.repeat(np.add.reduceat(size[1:], side.start - 1) / side.count, side.count)]
        for new, old in ((s.R, c.R), (s.m, c.m)):
            new[p][full.at[p]] = (old[p] * mean)[coarse.at[p]] * coarse.w[p]
            new[p][0] = 0.0
    return full, s, passes * coarse.side[0].n * coarse.side[1].n / full.side[0].n / full.side[1].n


# ------------------------------------------------------------------------------------------------ for the lab's program


def write(path, game, trees):
    """A tree file of a th_games.Game with its decisions asked as trees"""
    kind, edges, info, value = (game.nodes[k].tolist() for k in ("kind", "edges", "info", "value"))
    first = (np.cumsum(game.nodes["edges"], dtype=int) - game.nodes["edges"]).tolist()
    mine = {int(s): (p, k) for p in (0, 1) for k, s in enumerate(game.side[p].number)}
    nodes, child, prob, owner, ids, child0, prob0 = [], [], [], [], {}, game.child.tolist(), game.prob.tolist()
    stack = [(0, None, (), None)]                                 # old node, what is left of its tree, the way there, the slot that points here
    while stack:
        old, tree, way, slot = stack.pop()
        if slot is not None:
            child[slot] = len(nodes)
        k, at, slots = kind[old], first[old], len(child)
        if k < 2:
            nodes.append((k, edges[old], G.NONE, value[old]))
            prob += prob0[at:at + edges[old]]
            todo = [(child0[at + j], None, (), slots + j) for j in range(edges[old])]
        else:
            p, s = mine[info[old]]
            tree = tree or trees[p].get(s) or flat(edges[old])
            i = ids.setdefault((info[old], way), len(ids))
            owner += [p] * (i == len(owner))
            nodes.append((k, len(tree), i, 0.0))
            prob += [0.0] * len(tree)
            todo = [(old, t, way + (j,), slots + j) if isinstance(t, tuple) else (child0[at + t], None, (), slots + j) for j, t in enumerate(tree)]
        child += [0] * len(todo)
        stack += todo[::-1]
    new = G.Game(np.array(nodes, G.NODE), np.array(child, int), np.array(prob, float), np.array(owner, "u1"), name="x")
    return new.save(path)


# ------------------------------------------------------------------------------------------------ rare events (critic 5's check)

# E: learns of the event at once, L: after the first move, N: never. Player 0's letter, then player 1's. In all five somebody never learns
PATTERNS = ["EN", "NE", "LN", "NL", "NN"]


def mixing(rng):
    """2x2 payoffs of range 1 whose solution plays the first moves p and q of the time, both between 0.15 and 0.4 or 0.6 and 0.85"""
    p, q = (rng.uniform(0.15, 0.4) if rng.random() < 0.5 else rng.uniform(0.6, 0.85) for _ in (0, 1))
    A = np.outer([1 - p, -p], [1 - q, -q]) * rng.choice([-1, 1])
    return A / (A.max() - A.min()), (p, q)


def event_alone(E):
    """The event by itself, known to both: both pick a first move, then, without having seen the other's, a second one"""
    return G.Game.from_tree(G.Decision(0, "first", {a: G.Decision(1, "first", {b: G.Decision(0, a, {c: G.Decision(1, b, {
        d: G.End(E[a, b, c, d]) for d in (0, 1)}) for c in (0, 1)}) for b in (0, 1)}) for a in (0, 1)}))


def draw_event(seed, least=0.15, price=0.05):
    """The first random event game from this seed on that has one solution, in which both first moves mix, everything used has a share of at
    least `least`, and everything unused where its player gets costs at least `price` -> usual games of both turns, event payoffs, solution"""
    rng = np.random.default_rng(seed)
    while True:
        E = rng.uniform(-0.5, 0.5, (2, 2, 2, 2))
        s = G.solve(event_alone(E), inner=True)
        used, there = s.used, [s.x[p][side.above] > 0 for p, side in enumerate(event_alone(E).side)]
        if s.free == [0, 0] and all((u[1:3] & (x[1:3] >= least)).all() and (q[u] >= least).all() and (l[t & ~u] >= price).all()
                                    for u, x, q, l, t in zip(used, s.x, s.sigma, s.loss, there)):
            return [mixing(rng), mixing(rng)], E, s.sigma


def rare(who, eps, usual, E, sigma):
    """Two turns, moves aren't shown. The event has chance eps and pays E. Otherwise each turn pays its own 2x2 game. Whoever doesn't know yet
    which it is answers both questions in one move (a pair). -> the game, the same with the event's payoffs alone, a solution's plans"""
    (M, qm), (N, qn) = usual
    share, both = [{}, {}], [(u, e) for u in (0, 1) for e in (0, 1)]
    first = lambda p, u, e: (qm[p] if u == 0 else 1 - qm[p]) if e is None else sigma[p][1 + e]
    later = lambda p, u, own, e: (qn[p] if u == 0 else 1 - qn[p]) if e is None else sigma[p][3 + 2 * own + e]

    def moves(p, event, turn, own=None):
        """(information set, moves) of player p. A move is (usual answer, event answer), None where the question isn't asked"""
        knows = who[p] == "E" or (who[p] == "L" and turn == 2)
        key = (turn, own, event if knows else None)
        options = both if not knows else [(None, e) for e in (0, 1)] if event else [(u, None) for u in (0, 1)]
        if turn == 1:
            share[p][key] = [np.prod([first(p, u, None) if u is not None else 1, first(p, None, e) if e is not None else 1]) for u, e in options]
        else:
            share[p][key] = [np.prod([later(p, u, None, None) if u is not None else 1,
                                      later(p, None, own[1] or 0, e) if e is not None else 1]) for u, e in options]
        return key, options

    def branch(event):
        def end(x, y, x2, y2):
            return G.End(E[x[1], y[1], x2[1], y2[1]] if event else M[x[0], y[0]] + N[x2[0], y2[0]])

        def turn(p, k, own, then):
            key, options = moves(p, event, k, own)
            return G.Decision(p, key, {o: then(o) for o in options})
        return turn(0, 1, None, lambda x: turn(1, 1, None, lambda y: turn(0, 2, x, lambda x2: turn(1, 2, y, lambda y2: end(x, y, x2, y2)))))
    game = G.Game.from_tree(G.Chance([(1 - eps, branch(False)), (eps, branch(True))]), who)
    ends = np.flatnonzero(game.nodes["kind"] == 0) >= game.child[1]
    alone = copy.copy(game)
    alone.A = sp.csr_matrix(((game.end_chance * game.end_value)[ends], tuple(game.end_seq[:, ends])), shape=game.A.shape)
    alone.AT = alone.A.T.tocsr()
    x = game.plans([np.r_[1.0, np.concatenate([share[p][k] for k in side.keys])] for p, side in enumerate(game.side)])
    return game, alone, x


def passes_a_digit(game, x):
    """Critic 5's formula (d) for PDCFR+: ln 10 x 9/4 x (strongest rotation / weakest)^2, with regret sums of 1 a visit"""
    h = G.couplings(game, x, [game.reach(p, x) for p in (0, 1)])
    return np.log(10) * 9 / 4 * (h[0] / h[-1]) ** 2


# ------------------------------------------------------------------------------------------------ tests


def tests():
    rng, ok = np.random.default_rng(935000), lambda what, good, note="": print("ok  " if good else "FAIL", what, note, flush=True)
    f = f"F:/claude-hdd-scratch/theory/T04/{os.getpid()}.tree"
    os.makedirs(os.path.dirname(f), exist_ok=True)

    # 1. A game solved by hand: 2x2 with shares p, q. Both arms' engine and the value
    A, (p, q) = mixing(rng)
    m = Many([Shot(A)])
    x = [np.array([1, p, 1 - p]), np.array([1, q, 1 - q])]                        # one decision: as given and in the engine's order are the same
    even = [np.array([1, 0.5, 0.5])] * 2
    want = max(A.mean(1)) - min(A.mean(0))
    ok("solved by hand", abs(m.errors(x)[0]) < 1e-15 and abs(m.errors(even)[0] - want) < 1e-15)

    # 2. Two games in one move (draft D, statement 4): split = the runs of A and B side by side
    def a3():                                                     # 3x3, all actions needed
        while True:
            M = rng.normal(size=(3, 3))
            if min((v > 0.1).sum() for v in G.solve(G.Game.matrix(M)).x) == 4:
                return M
    split, worst, far = tuple(tuple(range(3 * g, 3 * g + 3)) for g in range(3)), 0.0, np.inf
    for rule in (HALF, G.RULES["pdcfr+"], G.RULES["cfr"], G.RULES["dcfr"], G.RULES["plus"]):
        P, Q = a3(), a3()
        both = (P[:, None, :, None] + 0.03 * Q[None, :, None, :]).reshape(9, 9)
        m = Many([Shot(P), Shot(Q), Shot(both), Shot(both)], [[{}, {}], [{}, {}], [{0: split}, {0: split}], [{}, {}]])
        e = race(m, rule, 1000, 0)[1] * m.range[:, None]
        sure = e[:, 2] > 1e-9
        worst = max(worst, abs(e[:, 2] / (e[:, 0] + 0.03 * e[:, 1]) - 1)[sure].max())
        far = min(far, abs(e[:, 3] / (e[:, 0] + 0.03 * e[:, 1]) - 1)[sure].max())
    ok("split run = runs of A and B side by side", worst < 1e-5 and far > 0.1, f"largest relative difference {worst:.1e}, flat differs by at least {far:.1g}")

    # 3. This engine against th_games' own and the lab's program, on trees and on a game with several decisions
    A = planted(3, 3, 0.2, rng)[0]
    trees = [{0: fitted(A)}, {0: derived(A.T)}]
    write(f, G.Game.matrix(A), trees)
    at, e, _ = race(Many([Shot(A)], [trees]), HALF, 300, 0)
    own = G.lab_run([f"file:{f}"], HALF, 300, at.tolist())[f"file:{f}"]
    same = abs(own[:, 1:3] / np.ptp(A) / e[:, 0] - 1).max()
    ok("a tree in the lab's program", same < 1e-6 and trees[0][0] != flat(9), f"300 passes, largest relative difference {same:.1e}")
    k = G.Game.lab("kuhn")
    s, m = G.run(k, HALF, 50), Many([k, k, Shot(A)])
    e = race(m, HALF, 50, 0)[1][-1] * m.range[:, None]
    ok("a game with several decisions", abs(e[:2] / s.errors() - 1).max() < 1e-9, f"{abs(e[:2] / s.errors() - 1).max():.1e}")

    # 4. Warm start: the coarse game's play goes on unchanged, and with exact copies the whole run does
    B = rng.normal(size=(4, 4))
    copies = np.kron(B, np.ones((4, 4)))
    full, s, cost = warm([Shot(copies)], HALF, 20)
    small = G.run(Many([Shot(B)]), replace(HALF, delay=20), 20)
    e0, e1 = (race(g, s.rule, 100, 0, s)[1][:, 0] for g, s in ((full, s), (Many([Shot(B)]), small)))
    ok("warm start on exact copies", abs(e0 / e1 - 1)[e1 > 1e-9].max() < 1e-6 and cost < 20 / 9, f"cost of 20 coarse passes {cost:.2f} (of 17 x 17 entries)")

    # 5. Planted groups come back as decisions of their own (at 0.5 the step 0.71 may miss one by chance), unlike actions stay in one decision
    nodes = lambda t: [frozenset(leaves(t))] + [s for u in t if isinstance(u, tuple) for s in nodes(u)]
    found = {how.__name__: [sum(frozenset(g) in nodes(how(V)) for g in gs) for eps in (0.05, 0.2, 0.5) for A, gs in [planted(8, 8, eps, rng)]
                            for V, gs in ((A, gs[0]), (A.T, gs[1]))] for how in (fitted, derived)}
    alone = {how.__name__: [len(nodes(how(rng.normal(size=(64, 64))))) for _ in range(4)] for how in (fitted, derived)}
    ok("planted groups", min(found["fitted"] + found["derived"][:4]) == 8 and alone["fitted"] == [1] * 4, f"of 8 found at 0.05, 0.2, 0.5: {found}. Decisions made of 64 unlike actions: {alone}")

    # 6. The law's forecast: with equal groups on one side and many columns, splitting them gains the ratio of the distances (to their mean)
    rms, off, own = lambda V: ((V - V.mean(0)) ** 2).mean() ** 0.5, [], tuple(tuple(range(4 * g, 4 * g + 4)) for g in range(4))
    for eps in (0.1, 0.5, 1.0, 1.4):
        V = np.kron(rng.normal(size=(4, 2000)), np.ones((4, 1))) + eps * rng.normal(size=(16, 2000))
        r = rms(np.array([V[list(g)].mean(0) for g in own])) / np.mean([rms(V[list(g)]) for g in own])
        off.append(abs(np.log(spread(V, [flat(16), flat(2000)]) / spread(V, [own, flat(2000)]) / r)))
    ok("the law's gain for one side", max(off) < 0.1, f"largest miss of the ratio of distances x{np.exp(max(off)):.3f}")

    # 7. The draft's first look (candidates/D-scripts/first-look.txt): passes to 0.1% and to 10^-6 of the range, the better of average and last
    def smooth24(length, seed):
        t = np.arange(24) / 23
        K = np.linalg.cholesky(np.exp(-np.subtract.outer(t, t) ** 2 / (2 * length ** 2)) + 1e-9 * np.eye(24))
        return K @ np.random.default_rng(seed).normal(size=(24, 24)) @ K.T
    none, inf = lambda s: np.random.default_rng(50 + s).normal(size=(16, 16)), np.inf
    old = [(duel(8, None), 35, 71, 40, 56, 32, 56), (duel(16, None), 251, inf, 126, 3548, 141, 1778), (duel(32, None), 398, 2512, 126, 708, 112, 1000),
           (smooth24(.1, 0), 398, inf, 89, 891, 112, 631), (smooth24(.1, 2), 141, 1778, 126, 1259, 50, 501), (smooth24(.3, 14), 282, 4467, 56, 224, 63, 224),
           (smooth24(1, 367), 282, inf, 35, 794, 20, 1122), (smooth24(1, 4891), 316, inf, 22, inf, 22, inf),
           (none(0), 112, 794, 251, 1995, 112, 708), (none(1), 40, 158, 45, 141, 35, 158), (none(3), 56, 631, 141, 631, 50, 794)]
    g = [Shot(a) for a, *_ in old]
    mine = []
    for trees in (None, [ask(x, lambda V: halving(range(len(V)))) for x in g], [ask(x, fitted) for x in g]):
        at, e, _ = race(Many(g, trees), HALF, 5000, 1e-6)
        mine += [np.minimum(first_below(at, e, line)[:, 0], np.inf) for line in (1e-3, 1e-6)]
    mine, old = np.array(mine).T, np.array([row[1:] for row in old], float)
    hit = [int((mine[:, k::2] == old[:, k::2]).sum()) for k in (0, 1)]
    ok("the first look's numbers", hit[0] == 33 and hit[1] >= 31, f"{hit[0]} of 33 to 0.1% and {hit[1]} of 33 to 1e-6 are the same. Others: {[(a, b) for a, b in zip(mine.ravel(), old.ravel()) if a != b]}")

    # 8. A rare event: the solution put together from its parts solves the whole, for every pattern; the slowest rotation goes as foretold
    for who in PATTERNS:
        parts = draw_event(935000)
        g = [rare(who, eps, *parts) for eps in (0.1, 0.01, 0.001)]
        worst = max(game.nash_conv(x) for game, _, x in g)
        d = [passes_a_digit(game, x) for game, _, x in g]
        ok(f"rare event {who}", worst < 1e-12 and abs(np.log10(d[2] / d[1]) - (1 if "E" in who else 2)) < 0.2, f"error {worst:.0e}, passes a digit {d[0]:.3g} {d[1]:.3g} {d[2]:.3g}")
    os.remove(f)


if __name__ == "__main__":
    tests()
