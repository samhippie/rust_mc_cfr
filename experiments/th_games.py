"""Small two-player zero-sum games in tables: build one, solve it exactly, run CFR pass by pass and look inside.

    import th_games as G                              # ~/.venvs/cfr-lab: numpy and scipy, nothing else
    game = G.Game.lab("leduc")                        # any game the lab's program knows
    game = G.Game.matrix([[2, -1], [-1, 1]])          # one simultaneous choice. A tree of your own: Game.from_tree
    s = G.solve(game)                                 # s.value, s.sigma (strategies), s.x (plans), s.nash_conv (the proof)
    s = G.solve(game, inner=True)                     # the largest support, too: s.used, s.loss, s.free (0: unique)
    r = G.run(game, G.RULES["pdcfr+"], 200)           # r.R (regret sums), r.m, r.current(), r.average(), r.errors()
    G.run(game, G.Rule(alpha=1.5, beta=0, gamma=2), 200, look=lambda t, r: print(t, *r.errors()))
    G.traits(game, s)                                 # sizes, support, smallest share and loss, couplings
    G.couplings(game, s.x, r.sums())                  # the h of the law at the end of a run
    game.save("F:/claude-hdd-scratch/theory/T01/mine.tree")      # then: lab run --games file:F:/.../mine.tree ...
    G.lab_run(["leduc"], G.RULES["pdcfr+"], 200)      # the same run by the lab's program

PLAYERS are 0 and 1 here, "player 1" and "player 2" in texts. Payoffs are what player 0 gets. Whatever exists for both
players is a PAIR: a list with player 0's array and player 1's.

SEQUENCES. An action at an information set, together with the own actions that lead there, is a sequence. Number 0 is the
empty one. Arrays "by sequence" are numbered as in class Side. Two kinds of pairs look alike, and mixing them up is the
classic mistake:
    sigma   strategies: the chance of the action once its information set is reached. Entry 0 is 1
    x       plans: that chance times those of all own actions before it. Payoffs are linear in each player's plan
`game.plans(sigma)` and `game.strategies(x)` lead from one to the other. Functions that want plans refuse anything else.

UNITS. Counterfactual values, regrets and losses are the lab's: payoffs times the chance that luck and the opponent (not
the player) let play get there. NashConv is the lab's, too: what BOTH players together would gain by answering perfectly,
in payoffs, good to about 1e-15 of game.size (the payoff range, as a rule). Exploitability is half of it.

ROUNDING. `run` adds up in another order than the lab's program, so their last digits differ. As long as a run hasn't
settled, such a difference grows: from 1e-16 to something you can see in 60 to 200 passes, on Leduc for one. Neither run
is wrong, but single runs can't be compared then. With exact=True regrets are added in the lab's order, and all regret sums
and strategies are the lab's bit for bit. That takes up to four times as long. th_games_tests.py checks both.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import re
import struct
import subprocess
import warnings
import zlib
from collections import namedtuple
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

LAB = "F:/claude-hdd-scratch/theory/bin/lab-edf5768.exe"
TREES = Path("F:/claude-hdd-scratch/theory/trees")               # where the lab's games are kept once exported

# ------------------------------------------------------------------------------------------------ a tree by hand

End = namedtuple("End", "payoff")                                # what player 0 gets
Chance = namedtuple("Chance", "branches")                        # [(probability, node), ...]
Decision = namedtuple("Decision", "player key moves")            # {action: node}. Same player and key: same information set

NODE = np.dtype([("kind", "u1"), ("edges", "<u4"), ("info", "<u4"), ("value", "<f8")])     # as in a tree file
NONE = 0xFFFFFFFF                                                # kind: 0 an end, 1 chance, 2 and 3 the players


def ranges(first, count):
    """first[0], first[0] + 1, ... (count[0] numbers), first[1], first[1] + 1, ..."""
    return np.repeat(first - (np.cumsum(count) - count), count) + np.arange(int(np.sum(count)))


class Side:
    """One player's information sets and sequences.

    Information set k: its actions are the sequences start[k], ..., start[k] + count[k] - 1. They follow the own sequence
    parent[k]. keys[k] and acts[k] are the names from the tree (numbers for the lab's games), number[k] is the set's number
    in the tree file. Sets are sorted by the number of own decisions before them, so each of `levels` is a pair of slices
    (sets, sequences). Sequence s belongs to set info[s] (-1 for the empty one) and follows the own sequence above[s].
    """

    def __init__(self, parent, count, depth, keys, acts, number):
        self.parent, self.count, self.keys, self.acts, self.number = parent, count, keys, acts, number
        self.m, self.n = len(count), 1 + int(count.sum())
        self.start = 1 + np.cumsum(count) - count
        self.info = np.r_[-1, np.repeat(np.arange(self.m), count)]
        self.above = np.r_[0, np.repeat(parent, count)].astype(int)
        self.uniform = np.r_[1.0, np.repeat(1.0 / count, count)]
        cuts, ends = np.r_[np.flatnonzero(np.diff(depth, prepend=-1)), self.m], np.r_[self.start, self.n]
        self.levels = [(slice(a, b), slice(ends[a], ends[b])) for a, b in zip(cuts[:-1], cuts[1:])]

    def sums(self, w):
        """Per information set, w added up over its actions"""
        return np.bincount(self.info[1:], w[1:], self.m)

    def share(self, w):
        """w >= 0 divided by its sum at each information set, uniform where that is 0. Turns a plan into its strategy, and
        positive regrets into the strategy of regret matching"""
        total = np.r_[1.0, np.repeat(self.sums(w), self.count)]
        out = np.divide(w, total, out=self.uniform.copy(), where=total > 0)
        out[0] = 1.0
        return out

    def plan(self, sigma):
        x = np.ones(self.n)
        for _, s in self.levels:
            x[s] = sigma[s] * x[self.above[s]]
        return x

    def values(self, g, sigma=None):
        """(u, v): what each sequence and each information set is worth if the player goes on with sigma, or, without sigma,
        as well as possible. g: what ending right after each sequence pays (`Game.gradient`), in one column or several"""
        u, v = np.array(g, float), np.zeros((self.m, *np.shape(g)[1:]))
        for k, s in reversed(self.levels):
            at = self.start[k] - s.start
            v[k] = np.maximum.reduceat(u[s], at) if sigma is None else np.add.reduceat((sigma[s] * u[s].T).T, at)
            np.add.at(u, self.parent[k], v[k])
        return u, v

    def regrets(self, g, sigma):
        """How much more each action is worth than the player's own play at its information set"""
        u, v = self.values(g, sigma)
        u[1:] -= np.repeat(v, self.count, axis=0)
        u[0] = 0.0
        return u

    def flow(self):
        """The matrix E with E x = (1, 0, 0, ...) for plans. Row 1 + k: the actions of set k weigh what the sequence above does"""
        rows, cols = np.r_[0, 1 + self.info[1:], 1 + np.arange(self.m)], np.r_[0, np.arange(1, self.n), self.parent]
        return sp.csr_matrix((np.r_[np.ones(self.n), -np.ones(self.m)], (rows, cols)), shape=(1 + self.m, self.n))

    def find(self, key, action):
        """The sequence of an action, by the names from the tree"""
        k = self.keys.index(key)
        return int(self.start[k] + self.acts[k].index(action))

    def name(self, s):
        """The sequence in words: "key:action > key:action" """
        path = []
        while s:
            k = self.info[s]
            path.append(f"{self.keys[k]}:{self.acts[k][s - self.start[k]]}")
            s = self.parent[k]
        return " > ".join(reversed(path)) or "(start)"


class Game:
    """side: both players' sequences, a pair of Side. range: largest minus smallest payoff. size: the same, or the largest payoff
    if that is more. Rounding errors go by it.
    A: payoff times chance, added up by (sequence of player 0, sequence of player 1), sparse. Plans x are worth x[0] A x[1].
    end_seq (two rows), end_chance, end_value: the ends one by one.
    come[p]: by (information set of player p, sequence of the other), chance's part in getting there."""

    def __init__(self, nodes, child, prob, owner, tags=None, name="game", keys=None, acts=None):
        """From the arrays of a tree file: the nodes in preorder, child and chance of each edge, player of each set"""
        self.name, self.nodes, self.child, self.prob, self.owner = name, nodes, child.astype(int), prob, owner
        self.tags = np.arange(len(owner), dtype="<u8") if tags is None else tags
        kind, edges, value = nodes["kind"], nodes["edges"].astype(int), nodes["value"]
        info = np.where(kind >= 2, nodes["info"], 0).astype(int)
        turn, first = np.flatnonzero(kind >= 2), np.cumsum(edges) - edges
        self.source = np.repeat(np.arange(len(nodes)), edges)
        self.mover = kind[self.source]
        total = np.bincount(self.source, prob, len(nodes))[kind == 1]
        if (abs(total - 1) > 1e-9).any() or (prob < 0).any():
            raise ValueError(f"{name}: a chance node's probabilities don't add up to 1, or one is negative")
        m, count = len(owner), np.zeros(len(owner), int)
        count[info[turn]] = edges[turn]
        if (count[info[turn]] != edges[turn]).any() or (owner[info[turn]] != kind[turn] - 2).any() or (count == 0).any():
            raise ValueError(f"{name}: nodes of one information set differ in player or number of actions, or it has none")
        # Down the tree: chance's reach, and the last own action of each player, numbered base[set] + action + 1 for now
        base = np.r_[0, np.cumsum(count)]
        act = np.where(self.mover >= 2, base[info[self.source]] + ranges(0 * edges, edges) + 1, 0)
        last, reach, level, self.floors = np.zeros((2, len(nodes)), int), np.ones(len(nodes)), np.array([0]), []
        while len(level := level[edges[level] > 0]):
            e = ranges(first[level], edges[level])
            up, down = self.source[e], self.child[e]
            self.floors.append((level, np.repeat(np.arange(len(level)), edges[level]), e))
            reach[down] = reach[up] * np.where(self.mover[e] == 1, prob[e], 1.0)
            for p in (0, 1):
                last[p, down] = np.where(self.mover[e] == 2 + p, act[e], last[p, up])
            level = down
        own, parent = last[kind[turn] - 2, turn], np.zeros(m, int)
        parent[info[turn]] = own
        if (bad := np.flatnonzero(parent[info[turn]] != own)).size:
            k = info[turn[bad[0]]]
            raise ValueError(f"{name}: no perfect recall: player {owner[k]} comes to information set "
                             f"{k if keys is None else repr(keys[k])} after different own actions")
        above, depth = np.r_[-1, np.repeat(np.arange(m), count)][parent], np.zeros(m, int)      # the own set before
        while not np.array_equal(depth, deeper := np.where(above >= 0, depth[above] + 1, 0)):
            depth = deeper
        # Each player's own numbering: sets by depth, their actions side by side
        self.side, final, place, self.back = [], np.zeros(1 + count.sum(), int), np.zeros(m, int), []
        for p in (0, 1):
            sets = np.flatnonzero(owner == p)
            sets = sets[np.argsort(depth[sets], kind="stable")]
            final[ranges(base[sets] + 1, count[sets])] = 1 + np.arange(count[sets].sum())
            place[sets] = np.arange(len(sets))
            words = [int(k) if keys is None else keys[k] for k in sets]
            moves = [tuple(range(count[k])) if acts is None else acts[k] for k in sets]
            self.side.append(Side(final[parent[sets]], count[sets], depth[sets], words, moves, sets))
            mine = np.flatnonzero(kind == 2 + p)[::-1]
            self.back.append(ranges(first[mine], edges[mine]))   # player p's edges, last node first
        self.step = final[act]                                   # each edge's sequence, by its mover's numbering
        end = np.flatnonzero(kind == 0)
        self.end_seq, self.end_chance, self.end_value = final[last[:, end]], reach[end], value[end]
        self.low, self.high = float(value[end].min()), float(value[end].max())
        self.range = self.high - self.low
        self.size = max(self.range, abs(self.low), abs(self.high))
        shape = self.side[0].n, self.side[1].n
        self.A = sp.csr_matrix((self.end_chance * self.end_value, tuple(self.end_seq)), shape=shape)
        self.AT = self.A.T.tocsr()
        self.come = []
        for p in (0, 1):
            h = turn[kind[turn] == 2 + p]
            cells = place[info[h]], final[last[1 - p, h]]
            self.come.append(sp.csr_matrix((reach[h], cells), shape=(self.side[p].m, self.side[1 - p].n)))

    def __repr__(self):
        a, b = self.side
        return (f"<{self.name}: {len(self.nodes)} nodes, {len(self.end_value)} ends, {a.m} + {b.m} information sets, "
                f"{a.n} + {b.n} sequences, payoffs {self.low:g} to {self.high:g}>")

    # ---------------------------- where games come from

    @classmethod
    def from_tree(cls, root, name="tree"):
        """A tree of End, Chance and Decision. Player 0 holds a good or a bad card and bets or not, player 1 calls or folds:

            def dealt(card, worth):
                call = Decision(1, "bet", {"call": End(2 * worth), "fold": End(1)})
                return Decision(0, card, {"bet": call, "check": End(worth)})
            Game.from_tree(Chance([(0.5, dealt("good", 1)), (0.5, dealt("bad", -1))]))

        Refused: chances that don't add up to 1, nodes of one information set with different actions or another order of
        them, and a player who forgets what it did (no perfect recall)."""
        nodes, child, prob, number, acts, stack = [], [], [], {}, [], [(root, None)]
        while stack:                                             # preorder, as the lab wants it
            node, slot = stack.pop()
            if slot is not None:
                child[slot] = len(nodes)
            kids = []
            if isinstance(node, End):
                nodes.append((0, 0, NONE, node.payoff))
            elif isinstance(node, Chance):
                chances, kids = zip(*node.branches)
                nodes.append((1, len(kids), NONE, 0.0))
                prob += chances
            else:
                names, kids = tuple(node.moves), list(node.moves.values())
                k = number.setdefault((node.player, node.key), len(number))
                if k == len(acts):
                    acts.append(names)
                if node.player not in (0, 1) or not kids:
                    raise ValueError(f"{name}: at {node.key!r}: players are 0 and 1, and a decision needs actions")
                if acts[k] != names:
                    raise ValueError(f"{name}: player {node.player}, set {node.key!r}: actions {names}, elsewhere {acts[k]}")
                nodes.append((2 + node.player, len(kids), k, 0.0))
                prob += [0.0] * len(kids)
            stack += [(kid, len(child) + j) for j, kid in reversed(list(enumerate(kids)))]
            child += [0] * len(kids)
        owner = np.array([p for p, _ in number], "u1")
        return cls(np.array(nodes, NODE), np.array(child, int), np.array(prob, float), owner, None, name,
                   [k for _, k in number], acts)

    @classmethod
    def matrix(cls, A, name="matrix"):
        """One simultaneous choice: player 0 picks a row, player 1 a column, player 0 gets A[row, column]"""
        A = np.asarray(A, float)
        r, c = A.shape
        rows = 1 + np.arange(r) * (1 + c)                        # the nodes: the root, then each row's and its ends
        ends = (rows[:, None] + 1 + np.arange(c)).ravel()
        nodes = np.zeros(1 + r * (1 + c), NODE)
        nodes["info"], nodes["value"][ends] = NONE, A.ravel()
        nodes[0], nodes[rows] = (2, r, 0, 0.0), (3, c, 1, 0.0)
        names = [tuple(range(r)), tuple(range(c))]
        return cls(nodes, np.r_[rows, ends], np.zeros(r + r * c), np.array([0, 1], "u1"), None, name, ["row", "column"], names)

    @classmethod
    def lab(cls, name):
        """Any game the lab's program knows (`lab --help`, wiki/games/families.md). Its tree is kept in TREES. Payoffs of `duel`
        are single precision numbers there: 0.6 is 0.60000002384"""
        if name.startswith("file:"):
            return cls.load(name[5:], name)
        short = re.sub(r"[^0-9A-Za-z.=-]+", "_", name)[:80]
        path = TREES / Path(LAB).stem / f"{short}-{zlib.crc32(name.encode()):08x}.tree"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fresh = path.with_suffix(f".{os.getpid()}")
            lab("export", name, fresh)
            os.replace(fresh, path)
        return cls.load(path, name)

    @classmethod
    def load(cls, path, name=None):
        b = Path(path).read_bytes()
        if b[:8] != b"CFRTREE1":
            raise ValueError(f"{path} isn't a tree file")
        letters, n, e, m = struct.unpack("<4Q", b[8:40])
        parts, at = [], 40 + letters
        for kind, size in ((NODE, n), ("<u4", e), ("<f8", e), ("u1", m), ("<u8", m)):
            parts.append(np.frombuffer(b, kind, size, at).copy())
            at += parts[-1].nbytes
        return cls(*parts, name or b[40:40 + letters].decode())

    def save(self, path):
        """A tree file for the lab's program: `lab run --games file:PATH`. The names of sets and actions aren't kept"""
        name = self.name.encode()
        with open(path, "wb") as f:
            f.write(b"CFRTREE1" + struct.pack("<4Q", len(name), len(self.nodes), len(self.child), len(self.owner)) + name)
            for a, kind in ((self.nodes, NODE), (self.child, "<u4"), (self.prob, "<f8"), (self.owner, "u1"), (self.tags, "<u8")):
                f.write(np.asarray(a, kind).tobytes())
        return path

    # ---------------------------- looking inside

    def uniform(self):
        """The strategies that play every action alike"""
        return [side.uniform.copy() for side in self.side]

    def plans(self, sigma):
        return [self.side[p].plan(sigma[p]) for p in (0, 1)]

    def strategies(self, x):
        """Uniform where the player's own plan doesn't go"""
        return [self.side[p].share(x[p]) for p in (0, 1)]

    def only(self, x, used):
        """The plans x without the actions that aren't used, a pair of yes and no by sequence such as Solution.used"""
        return self.plans(self.strategies([np.where(u, v, 0.0) for u, v in zip(used, x)]))

    def check(self, x):
        """Refuses a pair that isn't two plans"""
        for p, side in enumerate(self.side):
            if len(x[p]) != side.n or abs(x[p][0] - 1) > 1e-7 or abs(side.sums(x[p]) - x[p][side.parent]).max(initial=0) > 1e-7:
                raise ValueError(f"player {p}: not a plan. From strategies take game.plans(sigma) first")

    def gradient(self, p, other):
        """What player p gets by ending right after each own sequence, against the other player's plan"""
        return self.A @ other if p == 0 else -(self.AT @ other)

    def value(self, x):
        """What player 0 gets"""
        self.check(x)
        return float(x[0] @ (self.A @ x[1]))

    def values(self, p, x, sigma=None):
        """(u, v): the counterfactual value of each action and each information set of player p against the plan x[1 - p],
        if it goes on with the strategies sigma[p], or, without sigma, as well as possible"""
        self.check(x)
        return self.side[p].values(self.gradient(p, x[1 - p]), None if sigma is None else sigma[p])

    def losses(self, p, x):
        """By sequence: how much worse the action is than the best one at its information set, against the plan x[1 - p] and
        with best play afterwards. Counterfactual, never negative"""
        u, v = self.values(p, x)
        return np.r_[0.0, np.repeat(v, self.side[p].count) - u[1:]]

    def best_response(self, p, x):
        """(what player p gets with it, the strategy). Of equally good actions it takes the first"""
        side, (u, v) = self.side[p], self.values(p, x)
        best = 1 + np.flatnonzero(u[1:] == np.repeat(v, side.count))
        sigma = np.zeros(side.n)
        sigma[np.r_[0, best[np.unique(side.info[best], return_index=True)[1]]]] = 1.0
        return float(u[0]), sigma

    def nash_conv(self, x):
        """What both players together would gain by answering the other's plan perfectly"""
        self.check(x)
        return float(sum(self.side[p].values(self.gradient(p, x[1 - p]))[0][0] for p in (0, 1)))

    def reach(self, p, x):
        """Per information set of player p: the chance that luck and the plan x[1 - p] let play get there"""
        self.check(x)
        return self.come[p] @ x[1 - p]

    def regrets_in_order(self, p, sigma, onto):
        """`onto` plus the regrets of sigma[p] against sigma[1 - p], added up node by node in the order of the lab's program,
        so that every rounding is the same. The numbers are those of Side.regrets up to that"""
        chance = self.prob.copy()                                # of each edge, under sigma
        for q in (0, 1):
            chance[self.back[q]] = sigma[q][self.step[self.back[q]]]
        v, w = self.nodes["value"].copy(), np.ones(len(self.nodes))
        for nodes, row, e in reversed(self.floors):              # what each node is worth to player 0
            v[nodes] = np.bincount(row, chance[e] * v[self.child[e]], len(nodes))
        for _, _, e in self.floors:                              # how likely luck and the other player go there
            w[self.child[e]] = w[self.source[e]] * np.where(self.mover[e] == 2 + p, 1.0, chance[e])
        e, sign = self.back[p], 1.0 if p == 0 else -1.0
        r = w[self.source[e]] * (sign * (v[self.child[e]] - v[self.source[e]]))
        return np.bincount(np.r_[np.arange(len(onto)), self.step[e]], np.r_[onto, r], len(onto))


# ------------------------------------------------------------------------------------------------ rules


@dataclass(frozen=True)
class Rule:
    """One pass t = 1, 2, ... at each information set. R: the regret sums, m: the regrets the last pass added, both 0 at first.

        R     <- d R                       d = c / (c + 1) with c = (t - 1)^alpha where R > 0, (t - 1)^beta elsewhere
        sigma <- [R + theta m]+ / its sum  the strategy this pass plays; uniform if nothing is above 0
        m     <- u - (sigma's mean of u)   u: the actions' counterfactual values under this pass's strategies
        R     <- R + m                     with `floor` max(R + m, 0)

    alpha or beta None: no discount there. Pass 1 discounts nothing. The average weighs the plan of pass t with
    max(t - delay, 0)^gamma.

    Player 0 goes first. Player 1 then meets player 0's NEXT strategy, [R + theta m]+ / its sum with the sums just updated and
    not yet discounted. With `sim` each meets the strategy that the other plays in this pass.
    """
    alpha: float = None
    beta: float = None
    gamma: float = 0.0
    floor: bool = False
    theta: float = 0.0
    delay: int = 0
    sim: bool = False

    def discounted(self, R, t, power=pow):
        """The sums that pass t left, as pass t + 1 finds them"""
        if t == 0 or self.alpha is self.beta is None:
            return R
        d = [1.0 if a is None else (c := power(t, a)) / (c + 1.0) for a in (self.alpha, self.beta)]
        return R * np.where(R > 0, *d)

    def weight(self, t):
        return float(t - self.delay) ** self.gamma if t > self.delay else 0.0

    @property
    def lab(self):
        """What `lab run --algos` calls it"""
        a, b = ("-" if e is None else float(e) for e in (self.alpha, self.beta))
        guess = {0: "", 1: "/predict"}.get(self.theta, f"/predict/guess:cur:1:{self.theta}")
        return f"dcfr:{a}:{b}:{float(self.gamma)}{'+' * self.floor}{guess}{f'/delay:{self.delay}' * (self.delay > 0)}{'/sim' * self.sim}"


RULES = {                                                        # the lab's names. Others: Rule(...), or with
    "cfr": Rule(),                                               # dataclasses.replace(RULES["pdcfr+"], theta=0.5)
    "linear": Rule(alpha=1, beta=1, gamma=1),
    "dcfr": Rule(alpha=1.5, beta=0, gamma=2),
    "plus": Rule(floor=True, gamma=1),                           # CFR+
    "pcfr+": Rule(floor=True, theta=1, gamma=2),                 # predictive CFR+
    "dcfr+": Rule(alpha=1.5, floor=True, gamma=4),
    "pdcfr+": Rule(alpha=2.3, floor=True, theta=1, gamma=5),
}


class State:
    """A run after t passes, by sequence and as pairs. R: the regret sums as the last pass left them, not yet discounted.
    m: the regrets it added. X: the weighted sum of all plans played. Entry 0 of R and m means nothing and stays 0.
    All of them may be read and changed between passes. A pass makes new arrays, so keeping the old ones needs no copy."""

    def __init__(self, game, rule, sigma=None, sums=1.0, exact=False):
        """Pass 1 plays uniformly, or the strategies `sigma`. For these every information set begins with the regret sums
        `sums` x sigma, where sums is a number or a pair of arrays by information set. The larger, the longer they last.
        exact: add up as the lab's program does (ROUNDING, at the top)"""
        self.game, self.rule, self.exact, self.t = game, rule, exact, 0
        self.R, self.m, self.X = ([np.zeros(side.n) for side in game.side] for _ in range(3))
        if sigma is not None:
            for p, side in enumerate(game.side):
                size = np.broadcast_to(sums if np.isscalar(sums) else sums[p], side.m)
                self.R[p][1:] = np.repeat(size, side.count) * sigma[p][1:]

    def play(self, p, R):
        """Player p's strategy from the sums R and the last regrets"""
        return self.game.side[p].share(np.maximum(R[p] + self.rule.theta * self.m[p], 0.0))

    def begin(self):
        """(sums, strategies): with what the next pass begins"""
        R = [self.rule.discounted(R, self.t, lab_power if self.exact else pow) for R in self.R]
        # Without a prediction a discount changes no strategy. The lab then takes them from the sums before it, and so do we
        return R, [self.play(p, R if self.rule.theta else self.R) for p in (0, 1)]

    def add(self, p, R, sigma, other):
        """(R + m, m), m being the regrets of player p's strategy sigma against the other player's"""
        side, pair = self.game.side[p], (sigma, other) if p == 0 else (other, sigma)
        if self.exact and not self.rule.theta:                   # the lab adds each node's regrets onto the sums themselves
            total = self.game.regrets_in_order(p, pair, R)
            return total, total - R
        if self.exact:                                           # and with a prediction it collects them first
            m = self.game.regrets_in_order(p, pair, np.zeros(side.n))
        else:
            m = side.regrets(self.game.gradient(p, self.game.side[1 - p].plan(other)), sigma)
        return R + m, m

    def step(self):
        """One pass"""
        rule, t = self.rule, self.t + 1
        R, sigma = self.begin()
        met = list(sigma)                                        # the strategies as the other player meets them
        for p, side in enumerate(self.game.side):
            R[p], self.m[p] = self.add(p, R[p], sigma[p], met[1 - p])
            if rule.floor:
                R[p] = np.maximum(R[p], 0.0)
            self.X[p] = self.X[p] + rule.weight(t) * side.plan(sigma[p])
            if not rule.sim:
                met[p] = self.play(p, R)
        self.R, self.t = R, t
        return self

    def current(self):
        """The strategies the next pass will play: the lab's "last iterate" """
        return self.begin()[1]

    def average(self):
        """The average strategies, uniform where no pass that counts ever went"""
        return self.game.strategies(self.X)

    def sums(self):
        """Per information set the sum that the current strategy is divided by: S in the law of a run's end"""
        R, _ = self.begin()
        return [side.sums(np.maximum(R[p] + self.rule.theta * self.m[p], 0.0)) for p, side in enumerate(self.game.side)]

    def errors(self):
        """NashConv of the average and of the current strategies"""
        return [self.game.nash_conv(self.game.plans(sigma)) for sigma in (self.average(), self.current())]


def run(game, rule, passes, look=None, start=None, exact=False):
    """The State after so many passes. look(t, state) is called after each of them, and ends the run by returning True.
    start: go on from this State (it is changed). For a start other than uniform: State(game, rule, sigma, sums)"""
    state = start or State(game, rule, exact=exact)
    for _ in range(passes):
        state.step()
        if look and look(state.t, state) is True:
            break
    return state


@lru_cache(maxsize=None)
def lab_power(t, a):
    """t^a as the lab's program gets it. Its C library works out 2^(a log2 t) on the old x87 unit, which there rounds the
    product to 53 bits (src/fp_mode.rs), so the result is often a few units in the last place off. In c / (c + 1) that seldom
    shows: with a = 2.3 in passes 9 and 1,024 only (of the first 2,000), with a = 1.5 in none"""
    if t == 1 or a == 0.5 or float(a).is_integer():
        return float(t) ** a
    with localcontext() as c:
        c.prec = 60

        def rounded(x, bits):
            unit = Decimal(2) ** (math.frexp(float(x))[1] - bits)
            return (x / unit).to_integral_value(ROUND_HALF_EVEN) * unit

        ln2 = Decimal(2).ln()
        y = rounded(Decimal(a) * rounded(Decimal(t).ln() / ln2, 64), 53)
        whole = y.to_integral_value(ROUND_HALF_EVEN)
        return float(rounded(1 + rounded(((y - whole) * ln2).exp() - 1, 64), 53)) * 2.0 ** int(whole)


# ------------------------------------------------------------------------------------------------ the lab's program


def lab(*args):
    """Runs the lab's program (at idle priority) and returns what it prints"""
    r = subprocess.run([LAB, *map(str, args)], capture_output=True, text=True, encoding="utf-8", creationflags=0x40)
    if r.returncode:
        raise RuntimeError(f"lab {' '.join(map(str, args))}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def lab_run(games, rule, passes, at=None):
    """{game: rows of (pass, NashConv of the average, of the last strategies, value of the average)}, by the lab's program with
    full passes. rule: a Rule, or any name the program knows. at: the passes to report, all of them if not given"""
    name, at = rule.lab if isinstance(rule, Rule) else rule, set(at or range(1, passes + 1))
    lines = lab("run", "--games", ",".join(games), "--algos", name, "--est", "full", "--steps", passes,
                "--at", ",".join(map(str, sorted(at))), "--jobs", 1)
    head, *rows = [line.split(",") for line in lines.split()]
    out = {g: [] for g in games}
    for row in rows:
        row = dict(zip(head, row))
        if int(row["steps"]) in at:                              # the program adds passes of its own choice
            out[row["game"]].append([float(row[c]) for c in ("steps", "nash_conv", "nash_conv_last", "value")])
    return {g: np.array(rows) for g, rows in out.items()}


# ------------------------------------------------------------------------------------------------ solving

INF = np.inf
ZERO = 1e-12                                                     # in `solve` a share, or a loss over (size x reach), up to this is 0


@dataclass
class Solution:
    """x: the plans. sigma: the strategies. value: what player 0 gets. nash_conv: the proof, 0 up to rounding.

    With inner=True this equilibrium plays every action that any equilibrium plays, and has, as pairs and by sequence,
    used    whether it plays the action. What it doesn't play, no equilibrium does. Where the player's own play gets but the
            other's never does, every action is as good as any other, so all of them count as used
    loss    how much worse the action is than the best at its information set, against this equilibrium and with best play
            afterwards (counterfactual). Above 0 for all unused actions where the player's own play gets. Against another
            equilibrium the loss may differ: `largest_loss`
    free    per player: in how many independent directions its plan can move and still solve the game. 0: it is unique.
            None: the game was too large to tell
    """
    x: list
    sigma: list
    value: float
    nash_conv: float
    used: list = None
    loss: list = None
    free: list = None


def solve(game, inner=False):
    """An equilibrium by one linear program: the plan x of player 0 that leaves it the most, w[0], when player 1 answers best.

        largest w[0]  with  E x = e, x >= 0      x is a plan. E, F: Side.flow of player 0 and 1, e = (1, 0, 0, ...)
                            A'x - F'w >= 0       w: the worst that player 1's information sets can do to player 0

    Player 1's plan solves the dual program and comes with it. inner=True: see Solution. That takes a few more programs, and
    gives an equilibrium as far inside the set of all of them as possible (`_innermost`)."""
    a, b = game.side
    n, k = a.n, 1 + b.m
    r = _program(-np.eye(1, n + k, n)[0], sp.hstack([-game.AT / _unit(game), b.flow().T]), np.zeros(b.n),
                 sp.hstack([a.flow(), sp.csr_matrix((1 + a.m, k))]), np.eye(1, 1 + a.m)[0],
                 np.r_[np.zeros(n), np.full(k, -INF)], np.full(n + k, INF))
    x = _polished(game, _tidy(game, [r.x[:n], -r.ineqlin.marginals]))
    s = Solution(x, game.strategies(x), game.value(x), game.nash_conv(x))
    if not inner:
        return s
    x = _widest(game, x)
    used, lose, still = _sorted(game, x)
    free = freedom(game, used)
    if any(v.any() for v in still):
        warnings.warn(f"{game.name}: {[int(v.sum()) for v in still]} actions could not be told used or losing")
    elif free != [0, 0]:
        y = _polished(game, _tidy(game, [_innermost(game, p, used, lose) for p in (0, 1)]))
        same = all((v > 0).tolist() == u.tolist() for v, u in zip(y, used)) and not any(v.any() for v in _sorted(game, y)[2])
        x = y if same and game.nash_conv(y) <= 1e-14 * game.size else x
    return Solution(x, game.strategies(x), game.value(x), game.nash_conv(x), used, [game.losses(p, x) for p in (0, 1)], free)


def extent(game, s, p, c):
    """(least, most) of c @ (plan of player p) over all plans that solve the game, to about 1e-9. s: solve(game, inner=True).
    With c = np.eye(side.n)[side.find(key, action)] it is the least and the most weight of one action"""
    c = np.r_[c, np.zeros(1 + game.side[1 - p].m)]
    return float(_least(game, s, p, c)), float(-_least(game, s, p, -c))


def largest_loss(game, s, p, action):
    """The most that an action (a sequence) of player p, at an information set its own play reaches, can lose against a
    plan that solves the game for the other player. s: solve(game, inner=True)"""
    loss = _optimal(game, 1 - p, s.used)[1][[action]].toarray()[0]
    return float(-_least(game, s, 1 - p, -loss) * _unit(game))


def _least(game, s, p, c):
    """The least c @ (y, w) over all plans y of player p that solve the game. w: see `_optimal`"""
    H, G = _optimal(game, p, s.used)
    n, N = game.side[p].n, H.shape[1]
    low, high = np.r_[np.zeros(n), np.full(N - n, -INF)], np.r_[np.where(s.used[p], INF, 0.0), np.full(N - n, INF)]
    return _program(c, -G, np.zeros(G.shape[0]), H, np.eye(1, H.shape[0])[0], low, high).fun


def _program(c, A_ub, b_ub, A_eq, b_eq, low, high):
    """The least c z with A_ub z <= b_ub, A_eq z = b_eq, low <= z <= high, by HiGHS at its finest tolerance"""
    fine = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
    for method in ("highs-ds", "highs-ipm"):
        r = linprog(c, A_ub, b_ub, A_eq, b_eq, np.c_[low, high], method, options=fine)
        if r.status == 0:
            return r
    raise RuntimeError(f"linear program: {r.message}")


def _unit(game):
    """What payoffs are divided by in a program"""
    return abs(game.A).max() or 1.0


def _tidy(game, x):
    """Plans again, without shares up to ZERO"""
    sigma = game.strategies([np.maximum(v, 0.0) for v in x])
    return game.plans(game.strategies([np.where(v > ZERO, v, 0.0) for v in sigma]))


def _polished(game, x):
    """If x isn't exact to 1e-15 of the size: the nearest plans (least squares) on the same actions that make all of them worth the
    same at each information set. x itself if that is no better, or too large for a dense matrix"""
    before = game.nash_conv(x)
    if before <= 1e-15 * game.size or max(np.count_nonzero(v) for v in x) > 1500:
        return x
    sigma, new = game.strategies(x), []
    for p, side in enumerate(game.side):
        q, on = 1 - p, np.flatnonzero(x[p] > 0)
        pay = (game.AT if p == 0 else game.A)[:, on].toarray() / game.range
        M = np.vstack([side.flow()[:, on].toarray(), game.side[q].regrets(pay, sigma[q])[x[q] > 0]])
        y = x[p].copy()
        y[on] += np.linalg.lstsq(M, np.eye(1, len(M))[0] - M @ y[on], rcond=1e-13)[0]
        new.append(y)
    new = _tidy(game, new)
    return new if game.nash_conv(new) < before else x


def _sorted(game, x):
    """By player and sequence: played in the equilibrium x; losing against it; and neither, with nothing that loses before it"""
    used, lose, still = [v > 0 for v in x], [], []
    for p, side in enumerate(game.side):
        reach = np.r_[0.0, np.repeat(game.reach(p, x), side.count)]
        lose.append(game.losses(p, x) > ZERO * game.size * reach)
        still.append((side.plan(1.0 - lose[p]) > 0) & ~used[p])
    return used, lose, still


def _optimal(game, p, used):
    """(H, G). A plan y of player p solves the game exactly if y = 0 where p loses against a known equilibrium, y >= 0, and with
    some w H @ (y, w) = (1, 0, 0, ...) and G @ (y, w) >= 0. G has a row for each sequence of the other player: what it loses
    against y. H: y is a plan, and what the other player uses in the known equilibrium loses nothing"""
    own, other = game.side[p], game.side[1 - p]
    G = sp.hstack([(game.AT if p == 0 else -game.A) / _unit(game), -other.flow().T]).tocsr()
    plan = sp.hstack([own.flow(), sp.csr_matrix((1 + own.m, 1 + other.m))])
    return sp.vstack([plan, G[used[1 - p]]]).tocsr(), G


def _yardsticks(game, p):
    """With player p playing uniformly: the weights of its sequences, and range x reach for those of the other player"""
    weight = game.side[p].plan(game.side[p].uniform)
    return weight, np.r_[0.0, np.repeat(game.come[1 - p] @ weight, game.side[1 - p].count)] * game.range / _unit(game)


def _widest(game, x):
    """From any equilibrium to one with the largest support. As long as an action is neither used nor losing, look for a
    direction in which a plan stays optimal and the action gains weight or, for the other player's, starts to lose. By the
    theorem of strict complementarity there always is one, and the end is the proof that no equilibrium uses the others"""
    for _ in range(40):
        used, lose, still = _sorted(game, x)
        if not any(v.any() for v in still):
            break
        before = x
        for p in (0, 1):
            d, answers = _direction(game, p, used, still)
            if answers > 1e-6:
                x = _polished(game, _moved(game, p, x, d, used, lose))
                used, lose, still = _sorted(game, x)
        if x is before:
            break
    return x


def _direction(game, p, used, still):
    """(d, answers): a direction for player p's plan that settles as many open actions, its own and the other's, as it can"""
    H, G = _optimal(game, p, used)
    n, N = game.side[p].n, H.shape[1]
    weight, worth = _yardsticks(game, p)
    mine, theirs = np.flatnonzero(still[p]), np.flatnonzero(still[1 - p] & (worth > 0))
    gain = sp.vstack([sp.identity(N, format="csr")[mine], G[theirs]])
    z = gain.shape[0]
    low, high = np.full(N, -INF), np.full(N, INF)
    low[:n], high[:n] = -1e4 * weight * used[p], 1e4 * weight * (used[p] | still[p])
    r = _program(np.r_[np.zeros(N), -np.ones(z)], sp.hstack([-gain, sp.diags(np.r_[weight[mine], worth[theirs]])]), np.zeros(z),
                 sp.hstack([H, sp.csr_matrix((H.shape[0], z))]), np.zeros(H.shape[0]),
                 np.r_[low, np.zeros(z)], np.r_[high, np.ones(z)])
    return np.where(used[p] | (r.x[:n] > 1e-9), r.x[:n], 0.0), -r.fun      # without rounding dust at the unused actions


def _moved(game, p, x, d, used, lose):
    """x with player p's plan moved along d: half as far as it stays an equilibrium that uses what x uses and in which what
    loses against x still does"""
    q = 1 - p
    watch, before = used[q][game.side[q].above] & lose[q], game.losses(q, x)
    down = used[p] & (d < 0)
    t = (x[p][down] / -d[down]).min(initial=1.0) / 2
    while t > 1e-30:
        y = _tidy(game, [x[r] + t * d if r == p else x[r] for r in (0, 1)])
        exact = game.nash_conv(y) <= max(1e-15 * game.size, 2 * game.nash_conv(x))
        if exact and (y[p][used[p]] > 0).all() and (game.losses(q, y)[watch] >= 0.3 * before[watch]).all():
            return y
        t /= 2
    return x


def _innermost(game, p, used, lose):
    """Player p's plan deepest inside the set of its solutions: the smallest of (weight of a used action / its weight in uniform
    play) and (loss of an unused action of the other player / range x reach in uniform play) is as large as possible"""
    H, G = _optimal(game, p, used)
    n, N, q = game.side[p].n, H.shape[1], 1 - p
    weight, worth = _yardsticks(game, p)
    least = np.r_[weight * used[p], worth * (lose[q] & used[q][game.side[q].above])]
    rows = sp.vstack([sp.identity(N, format="csr")[:n], G])
    low, high = np.r_[np.zeros(n), np.full(N - n, -INF), 0.0], np.r_[np.where(used[p], INF, 0.0), np.full(N - n + 1, INF)]
    r = _program(-np.eye(1, N + 1, N)[0], sp.hstack([-rows, sp.csr_matrix(least[:, None])]), np.zeros(rows.shape[0]),
                 sp.hstack([H, sp.csr_matrix((H.shape[0], 1))]), np.eye(1, H.shape[0])[0], low, high)
    return r.x[:n]


# ------------------------------------------------------------------------------------------------ couplings and traits


def coupling(game, x, S=None):
    """The matrix K of the law at the end of a run (wiki/concepts/end-of-run-law.md), by played action of player 0 and of player 1
    (their sequences: np.flatnonzero(x[p] > 0)[1:]). K[a, b] is what player 0 gains in the ends below both if it plays a
    instead of its mix at that information set, and player 1 plays b instead of its mix, not counting how likely their own
    earlier actions are. With S, a pair of regret sums by information set (State.sums): every row and column times
    sqrt(own reach / S), or 0 where S is 0. The singular values are then the h of the law. Dense: for up to some 5,000
    sequences a player.

    WHICH x: s.x of s = solve(game, inner=True) if that is the only solution (s.free is [0, 0]). Otherwise couplings differ from
    solution to solution, and a run ends at one that `solve` doesn't know. Then take the place where the run r is,
    game.only(game.plans(r.average()), s.used), with S = r.sums(). On duel:seed=10 the largest h is 0.633 there, as in
    results/t18-edge.csv.gz, but 0.854 at s.x"""
    game.check(x)
    K, sigma, on = game.A.toarray(), game.strategies(x), [np.flatnonzero(v > 0)[1:] for v in x]
    for p, side in enumerate(game.side):                         # take each decision's average off the rows, then the columns
        K = side.regrets(K, sigma[p])[on[p]].T
    if S is not None:
        root = []
        for p, side in enumerate(game.side):
            reach, sums = x[p][side.above[on[p]]], np.asarray(S[p], float)[side.info[on[p]]]
            root.append(np.sqrt(np.divide(reach, sums, out=np.zeros(len(sums)), where=sums > 0)))
        K = root[0][:, None] * K * root[1]
    return K


def couplings(game, x, S=None):
    """The singular values of `coupling` that aren't 0, largest first. Largest over smallest is the kappa of the wiki"""
    used = [v > 0 for v in x]
    free = freedom(game, used)
    if free is None:
        raise ValueError(f"{game.name}: too large for couplings")
    return np.linalg.svd(coupling(game, x, S), compute_uv=False)[:_shares(game, used)[0] - free[0]]


def _shares(game, used):
    """Per player: how many shares it can choose freely on these actions, as long as only its own rules count"""
    return [int(u.sum()) - 1 - int(np.count_nonzero(side.sums(u))) for u, side in zip(used, game.side)]


def freedom(game, used):
    """Per player: in how many independent directions its plan can move on the used actions so that the used actions of the other
    player all stay equally good. That is the number of free shares less the rank of the coupling. For the actions of the
    largest support: the dimension of the set of its solutions. None if the game is too large (dense matrices)"""
    if min(int(u.sum()) for u in used) > 2500 or game.side[0].n * game.side[1].n > 5e7:
        return None
    # The rank doesn't depend on the shares, so take even ones, and measure each entry by all terms that cancel in it, those of
    # its decision's average too: an action that ends the game early has none of its own
    sigma = [side.share(u.astype(float)) * u for u, side in zip(used, game.side)]
    K, size = coupling(game, game.plans(sigma)), abs(game.A).toarray()
    for p, side in enumerate(game.side):
        size, average = side.values(size, sigma[p])
        size[1:] += np.repeat(average, side.count, axis=0)
        size = size[np.flatnonzero(used[p])[1:]].T
    shares = _shares(game, used)
    if not K.any():
        return shares
    rows = np.maximum(size.max(1, keepdims=True), 1e-300)
    columns = np.maximum((size / rows).max(0, keepdims=True), 1e-300)
    h = np.linalg.svd(K / rows / columns, compute_uv=False)
    return [n - int((h > 1e-11).sum()) for n in shares]


def traits(game, s=None):
    """A few numbers about a game and its solution s = solve(game, inner=True), as a dictionary. From `support` on they are about
    the information sets that the play of both reaches. If the solution isn't unique (free), shares, losses and couplings are
    those of the equilibrium s alone. None: the game is too large, or there is nothing of the kind"""
    s = s or solve(game, inner=True)
    here = [(s.x[p][side.parent] > 0) & (game.reach(p, s.x) > 0) for p, side in enumerate(game.side)]
    inside = [np.r_[False, np.repeat(h, side.count)] for h, side in zip(here, game.side)]
    on, off = [i & u for i, u in zip(inside, s.used)], [i & ~u for i, u in zip(inside, s.used)]
    least = lambda pair, where: min((float(v[w].min()) for v, w in zip(pair, where) if w.any()), default=None)
    h = [] if s.free is None else couplings(game, s.x).tolist()
    return dict(
        game=game.name, nodes=len(game.nodes), ends=len(game.end_value), sets=[side.m for side in game.side],
        actions=[side.n - 1 for side in game.side], low=game.low, high=game.high, range=game.range,
        value=s.value, nash_conv=s.nash_conv, free=s.free,
        reached=[int(v.sum()) for v in here],                    # information sets
        support=[int(v.sum()) for v in on],                      # actions used there
        least_share=least(s.sigma, on),                          # of a used action at its information set
        least_weight=least(s.x, on),                             # the same times the shares of the own actions before it
        least_loss=least(s.loss, off),                           # of an unused action, counterfactual, in payoffs
        couplings=None if s.free is None else len(h),            # support - reached - couplings: the freedom at these sets
        coupling_max=h[0] if h else None, coupling_min=h[-1] if h else None)
