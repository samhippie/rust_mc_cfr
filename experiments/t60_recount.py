"""Topic 60, part C: C1 and C2 once more, on another way to the numbers. Shares no code with the other t60 scripts but the processor's lock (t60_core.py)

    python experiments/t60_recount.py

  network   from topic 53's kept policies (last weights, pass 1,000, both seeds) and its game files, scored here in sequence form
  G, cfr    from the program's exported trees with a reader of its own: plain CFR in sequence form (payoff matrix times plan), 100 passes, both players in turn, plain average; the ordinary best answers in sequence form,
            the one that sees everything by a walk up the tree, node by node
  sampled   the last line of the runs' files, over the range of the ends of the tree
  link      ranks by hand; the curve taken out by an orthonormal basis of 1, r, r^2, r^3 in each family; bands and controls in plain loops with other random numbers
Compares all numbers with results/t60-numbers.csv and the verdicts with t60-verdicts.json, and writes results/t60-recount.json.
"""

import csv
import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.sparse import csr_matrix

import t60_core as C

T53 = C.DATA / "t53"
FAMILY = ("signal", "duel", "leduc")


class Side:
    """One player's plans: sequences, 0 the empty one; infosets by depth"""

    def __init__(self, before, moves):
        """before: the sequence that leads to each infoset; moves: how many moves it has"""
        self.before, self.moves = np.array(before, int), np.array(moves, int)
        self.start = 1 + np.concatenate([[0], np.cumsum(self.moves)[:-1]]).astype(int) if len(moves) else np.zeros(0, int)
        self.size = 1 + int(self.moves.sum())
        self.at = np.repeat(np.arange(len(self.moves)), self.moves)          # infoset of each sequence but the empty one
        depth = np.zeros(len(self.moves), int)
        for i, b in enumerate(self.before):
            d, s = 0, b
            while s:
                d, s = d + 1, self.before[self.at[s - 1]]
            depth[i] = d
        self.levels = [np.nonzero(depth == d)[0] for d in range(depth.max() + 1)] if len(depth) else []
        self.seqs = [np.nonzero(depth[self.at] == d)[0] + 1 for d in range(len(self.levels))]

    def plan(self, q):
        """q: chance of each sequence's last move (index 0 unused)"""
        x = np.ones(self.size)
        for s in self.seqs:
            x[s] = q[s] * x[self.before[self.at[s - 1]]]
        return x

    def values(self, g, q=None):
        """Worth of each sequence for a payoff vector g, below it played by q or (None) best; the empty one's is the whole worth"""
        u = g.copy()
        for s, level in zip(self.seqs[::-1], self.levels[::-1]):
            i = self.at[s - 1]
            if q is None:
                v = np.full(len(self.moves), -np.inf)
                np.maximum.at(v, i, u[s])
            else:
                v = np.bincount(i, q[s] * u[s], len(self.moves))
            np.add.at(u, self.before[level], v[level])
        return u

    def even(self):
        return np.concatenate([[1.0], 1.0 / self.moves[self.at]])

    def share(self, r):
        """r over its infoset's sum, or even"""
        t = np.bincount(self.at, r[1:], len(self.moves))[self.at]
        return np.concatenate([[1.0], np.where(t > 0, r[1:] / np.where(t > 0, t, 1), 1.0 / self.moves[self.at])])


def nash(sides, A, x, y):
    return sides[0].values(A @ y)[0] + sides[1].values(-(A.T @ x))[0]


# ---------------------------------------------------------------- G


def tree(game, folder):
    out = folder / "recount.tree"
    subprocess.run([str(C.LAB), "export", game, str(out)], check=True, capture_output=True, creationflags=C.IDLE)
    raw = out.read_bytes()
    out.unlink()
    name, n, edges, places = struct.unpack_from("<4Q", raw, 8)
    a = np.frombuffer(raw, np.dtype([("kind", "u1"), ("edges", "<u4"), ("place", "<u4"), ("value", "<f8")]), n, 40 + name)
    at = 40 + name + 17 * n
    return a, np.frombuffer(raw, "<u4", edges, at), np.frombuffer(raw, "<f8", edges, at + 4 * edges), np.frombuffer(raw, "u1", places, at + 12 * edges)


def g_and_cfr(game, folder):
    a, child, chance, _ = tree(game, folder)
    kind, count, place, value = (a[k].tolist() for k in ("kind", "edges", "place", "value"))
    child, chance, first = child.tolist(), chance.tolist(), np.concatenate([[0], np.cumsum(a["edges"].astype(np.int64))]).tolist()
    # one walk down: the sequences on the way to every node and the chance of the draws
    before, moves, index, starts = ([], []), ([], []), {}, ([1], [1])
    seq, luck, ends = [None] * len(kind), [0.0] * len(kind), {}
    seq[0], luck[0] = (0, 0), 1.0
    slot = [0] * len(kind)                                                  # first sequence of a decision node's infoset
    for n in range(len(kind)):
        k, s = kind[n], seq[n]
        if k == 0:
            ends[s] = ends.get(s, 0.0) + luck[n] * value[n]
            continue
        p = k - 2
        if k >= 2:
            if (p, place[n]) not in index:
                index[p, place[n]] = starts[p][-1]
                before[p].append(s[p])
                moves[p].append(count[n])
                starts[p].append(starts[p][-1] + count[n])
            slot[n] = index[p, place[n]]
        for j in range(count[n]):
            c = child[first[n] + j]
            assert c > n
            luck[c] = luck[n] * (chance[first[n] + j] if k == 1 else 1.0)
            seq[c] = s if k == 1 else (slot[n] + j, s[1]) if p == 0 else (s[0], slot[n] + j)
    sides = [Side(before[p], moves[p]) for p in (0, 1)]
    i, j = np.array(list(ends)).T
    A = csr_matrix((list(ends.values()), (i, j)), (sides[0].size, sides[1].size))
    B = (A, csr_matrix(-A.T))
    q = [s.even() for s in sides]
    regret, total = [np.zeros(s.size) for s in sides], [np.zeros(s.size) for s in sides]
    for _ in range(100):
        for p in (0, 1):
            s = sides[p]
            total[p] += s.plan(q[p])
            u = s.values(B[p] @ sides[1 - p].plan(q[1 - p]), q[p])
            v = np.bincount(s.at, (q[p] * u)[1:], len(s.moves))
            regret[p][1:] += u[1:] - v[s.at]
            q[p] = s.share(np.maximum(regret[p], 0))
    mean = [s.share(t) for s, t in zip(sides, total)]
    span = max(v for k, v in zip(kind, value) if k == 0) - min(v for k, v in zip(kind, value) if k == 0)
    sees = []
    for p in (0, 1):                                                        # from the last node up
        w, sign, other = [0.0] * len(kind), 1 - 2 * p, mean[1 - p].tolist()
        for n in range(len(kind) - 1, -1, -1):
            k, f = kind[n], first[n]
            down = [w[c] for c in child[f:f + count[n]]]
            if k == 0:
                w[n] = sign * value[n]
            elif k == 1:
                w[n] = sum(x * c for x, c in zip(down, chance[f:f + count[n]]))
            elif k == 2 + p:
                w[n] = max(down)
            else:
                w[n] = sum(x * other[slot[n] + j] for j, x in enumerate(down))
        sees.append(w[0])
    plans = [s.plan(m) for s, m in zip(sides, mean)]
    plain = [sides[0].values(A @ plans[1])[0], sides[1].values(-(A.T @ plans[0]))[0]]
    return (sum(sees) - sum(plain)) / span, sum(plain) / span, span


# ---------------------------------------------------------------- the network


def network(game):
    stem = re.sub(r"[^a-z0-9.]+", "_", game)
    g = json.loads((T53 / "games" / f"{stem}.json").read_text())
    K, n = g["actions"], len(g["player"])
    sides, where = [], np.zeros((n, K), int)                                # the learner's place and action -> my sequence
    mine = [[i for i in range(n) if g["player"][i] == p] for p in (0, 1)]
    for p in (0, 1):
        at = 1
        for i in mine[p]:
            for a in g["legal"][i]:
                where[i, a] = at
                at += 1
    for p in (0, 1):
        sides.append(Side([where[divmod(g["before"][i], K)] if g["before"][i] >= 0 else 0 for i in mine[p]], [len(g["legal"][i]) for i in mine[p]]))
    last = [[where[divmod(o[p][-1], K)] if o[p] else 0 for o in g["own"]] for p in (0, 1)]
    A = csr_matrix((np.array(g["chance"]) * np.array(g["value"]), last), (sides[0].size, sides[1].size))
    j = json.loads((T53 / "parts" / f"{stem}-net.json").read_text())
    f = np.fromfile(T53 / "parts" / f"{stem}-net.f64").reshape(-1, n, K)
    out = []
    for seed in (1, 2):
        (k,) = [k for k, x in enumerate(j["index"]) if x == ["net", seed, 1000]]
        q = [np.concatenate([[1.0], [f[k][i, a] for i in mine[p] for a in g["legal"][i]]]) for p in (0, 1)]
        out.append(nash(sides, A, *(s.plan(v) for s, v in zip(sides, q))) / (max(g["value"]) - min(g["value"])))
    return sum(map(math.log, out)) / 2


# ---------------------------------------------------------------- the link


def order(x):
    """Ranks from 0, equal values in the middle of their places"""
    x = list(map(float, x))
    s = sorted(x)
    place = {}
    for i, v in enumerate(s):
        place.setdefault(v, []).append(i)
    return np.array([sum(place[v]) / len(place[v]) for v in x])


def link(a, b, nodes, blocks, less=None):
    """blocks: the places of each family"""
    a, b, z = order(a), order(b), order(np.log(nodes))
    c = None if less is None else order(less)
    u, v = [], []
    for i in blocks:
        t = z[i] / len(z)
        U, s, _ = np.linalg.svd(np.column_stack([t ** k for k in range(4)] + ([] if c is None else [c[i] / len(z)])), full_matrices=False)
        U = U[:, s > 1e-9 * s[0]]
        u.append(a[i] - U @ (U.T @ a[i]))
        v.append(b[i] - U @ (U.T @ b[i]))
    u, v = np.concatenate(u), np.concatenate(v)
    return float(u @ v / math.sqrt((u @ u) * (v @ v)))


def full(a, b, nodes, family, less=None, draws=4000, swaps=500, seed=2026):
    rng = np.random.default_rng(seed)
    a, b, nodes = np.asarray(a), np.asarray(b), np.asarray(nodes, float)
    less = None if less is None else np.asarray(less)
    names = [f for f in FAMILY if f in family]
    own = [np.array([i for i, x in enumerate(family) if x == f]) for f in names]
    pick = lambda x, j: None if x is None else x[j]                         # noqa: E731
    many = []
    for _ in range(draws):
        j = np.concatenate([rng.choice(i, len(i)) for i in own])
        cut = np.cumsum([0] + [len(i) for i in own])
        many.append(link(a[j], b[j], nodes[j], [np.arange(x, y) for x, y in zip(cut, cut[1:])], pick(less, j)))
    moved = []
    for _ in range(swaps):
        j = np.arange(len(a))
        for i in own:
            o = sorted(i, key=lambda k: (nodes[k], rng.random()))
            for s in range(0, len(o), 5):
                five = o[s:s + 5]
                while True:
                    q = list(rng.permutation(five))
                    if all(x != y for x, y in zip(q, five)):
                        break
                j[five] = q
        moved.append(link(a, b[j], nodes, own, less))
    return dict(r=link(a, b, nodes, own, less), low=float(np.quantile(many, 0.05)), high=float(np.quantile(many, 0.95)), control=float(np.mean(moved)))


def main():
    with open(C.RESULTS / "t53-games.csv") as f:
        games = list(csv.DictReader(f))
    with open(C.RESULTS / "t60-numbers.csv") as f:
        theirs = {r["game"]: r for r in csv.DictReader(f)}
    folder = C.HOME / "tmp"
    rows = []
    todo = list(games)
    while todo:
        with C.turn():
            begun = time.time()
            while todo and time.time() - begun < 45:
                r = todo.pop(0)
                g, cfr, span = g_and_cfr(r["game"], folder)
                runs = []
                for s in (1, 2, 3, 4):
                    x = list(csv.reader(y for y in open(C.HOME / "runs" / f"{int(r['number']):02d}-{s}.csv") if not y.startswith("#")))
                    runs.append(math.log(float(x[-1][x[0].index("nash_conv")]) / span))
                rows.append(dict(game=r["game"], family=r["family"], nodes=float(r["nodes"]), net=network(r["game"]), sampled=sum(runs) / 4, G=g, cfr=math.log(cfr)))
    off = {}
    for mine, name in (("net", "net_1000"), ("sampled", "sampled"), ("cfr", "cfr"), ("G", "G")):
        off[mine] = max(abs(x[mine] - float(theirs[x["game"]][name])) for x in rows)
    print("largest differences from t60-numbers.csv (logs; G as it is):", {k: f"{v:.1e}" for k, v in off.items()})
    col = lambda k, w=rows: [x[k] for x in w]                               # noqa: E731
    out = dict(largest_difference=off)
    less = [x for x in rows if x["game"] not in ("signal:seed=8988", "signal:seed=1190")]
    with C.turn():
        for key, b, c in (("C1", "sampled", None), ("C2", "G", None), ("C2 less cfr", "G", "cfr")):
            for which, w in (("all", rows), ("without the two old ones", less), *((f, [x for x in rows if x["family"] == f]) for f in FAMILY)):
                if which in FAMILY and c:
                    continue
                x = full(col("net", w), col(b, w), col("nodes", w), col("family", w), c and col(c, w), *((1000, 100) if which != "all" else ()))
                x["verdict"] = "holds" if x["r"] >= 0.35 and x["low"] > 0 else "against" if x["r"] <= 0.15 else "between"
                out[f"{key}, {which}"] = x
                print(f"{key}, {which}: {x['r']:+.4f} ({x['low']:+.2f} to {x['high']:+.2f}), control {x['control']:+.2f}, {x['verdict'] if not c else ''}")
    said = json.loads((C.RESULTS / "t60-verdicts.json").read_text())
    for k in ("C1", "C2"):
        print(k, "verdict", said[k]["verdict"], "and here", out[f"{k}, all"]["verdict"], f"; r differs by {abs(said[k]['r'] - out[f'{k}, all']['r']):.1e}")
    (C.RESULTS / "t60-recount.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    C.settle()
    main()
    C.note("recount", C.cpu())
    print(f"{C.cpu():.1f} core-seconds")
