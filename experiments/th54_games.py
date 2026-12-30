"""Games of topic T54: fresh trees of five families, and built games whose weakest rotation and dearest wait are dials.

    import th54_games as X
    X.draw("test", 20)                         # names, in a fixed order; every draw with what became of it -> results/th54-draws-test.csv
    g = X.game(name, seed)                     # the tree with noise of 1e-10 of its payoff range on every payoff (all arms run this very tree)
    g, unused = X.built(spread, loss, seed)    # a table with a known solution

FRESH TREES. The names are drawn by th_pool.draw (the common pool's own lot), with other seeds: 1,040,000 to 1,048,999 for the test, 1,049,000 to 1,049,999 for trials.
A game is kept if (1) it has 101 to 5,000 nodes and both players have a choice, (2) DCFR's last strategy isn't exact after 100 passes (error above 1e-10 of the payoff range:
the wiki's own test for a rotation; no arm of this topic), (3) it is no used tree and no twin of one with the cards renamed: used are the lists of topics 4, 17, 25, 34, 35,
the pool, the lists of draft L and its critic, and for the test the games of the trial, (4) nor of one that is kept already."""
import csv
import random
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import th_games as G
import th_pool as P
import th_pool_twins as W

HOME = Path("F:/claude-hdd-scratch/theory/T54")
RESULTS = Path(__file__).resolve().parent.parent / "results"
SIDE = Path(__file__).resolve().parents[3] / "topics/theory/side-2"
FAMILIES = ("signal", "duel", "leduc", "liars-dice", "goofspiel")
NODES = (101, 5000)
NOISE = 1e-10


class Lot(random.Random):
    """The pool's lot draws its seeds as SEEDS + randint(1000, 9999). For trials the last thousand is wanted, for the test the rest"""
    last = False

    def randint(self, a, b):
        if (a, b) != (1000, 9999):
            return super().randint(a, b)
        return super().randint(10000, 10999) if self.last else super().randint(1000, 9999)


def lot(kind, family):
    r = Lot(1_040_000 + FAMILIES.index(family) + {"test": 0, "trial": 9_000, "more": 100}[kind])
    r.last = kind == "trial"
    return r


def drawn(family, r):
    keep, P.SEEDS = P.SEEDS, 1_039_000
    try:
        return P.draw(family, r)
    finally:
        P.SEEDS = keep


def info(names):
    """{name: its row of `lab info`}, for names the program knows"""
    text = G.lab("info", *names).splitlines()
    head = text[0].split(", ")
    return {r[0]: dict(zip(head, r)) for r in (x.split(", ") for x in text[1:])}


class Known:
    """Trees that aren't fresh, and those kept so far: by the hash of the tree, by what a renaming can't change (among trees of one size), and then by colours"""

    def __init__(self):
        lines = P.Lines(P.HOME / "trees.jsonl")
        lines.add = lambda *a: sys.exit(f"{a[0]} isn't in the pool's file, and this program doesn't write there")
        self.trees = {**P.used(lines), **dict(zip(P.pool().tree, P.pool().id))}
        names = {t.rpartition(" of topic ")[0] for t in P.used(lines).values()}
        size = {n: lines[n]["nodes"] for n in names} | dict(zip(P.pool().name, P.pool().nodes))
        ours = set()
        for f in [*SIDE.glob("critique-L/names*.txt"), *SIDE.glob("candidates/L/*.jsonl")]:
            ours |= set(re.findall(r"(?:signal|duel|leduc|liars-dice|goofspiel)[0-9A-Za-z:=.+-]*", f.read_text(encoding="utf-8")))
        if (RESULTS / "th54-draws-trial.csv").exists():             # the trial's own games, too: names without a seed can come up again
            ours |= {r["name"] for r in csv.DictReader(open(RESULTS / "th54-draws-trial.csv", encoding="utf-8")) if r["became"] in ("kept", "DCFR is exact")}
        ours = sorted(n for n in ours if n not in size)
        size |= {n: int(r["nodes"]) for n, r in info(ours).items()}
        self.by_size, self.numbers, self.colours = {}, {}, {}
        for n, k in size.items():
            self.by_size.setdefault(int(k), []).append(n)

    def of(self, table, make, name, g=None):
        if name not in table:
            table[name] = make(g or G.Game.lab(name))
        return table[name]

    def twin(self, name, g):
        """The name of a tree seen before that is this one, up to the names of cards, or None"""
        for other in self.by_size.get(len(g.nodes), []):
            if other == name or (self.of(self.numbers, W.numbers, other) == self.of(self.numbers, W.numbers, name, g)
                                 and self.of(self.colours, W.colours, other) == self.of(self.colours, W.colours, name, g)):
                return other
        return None

    def add(self, name, g):
        self.by_size.setdefault(len(g.nodes), []).append(name)


def dcfr(name):
    """Error of DCFR's last strategy after 100 passes, over the payoff range"""
    text = G.lab("run", "--games", name, "--algos", "dcfr", "--est", "full", "--steps", 100, "--at", 100, "--jobs", 1).split()
    row = dict(zip(text[0].split(","), text[-1].split(",")))
    assert row["steps"] == "100"
    return float(row["nash_conv_last"]) / G.Game.lab(name).range


def draw(kind, each, known, out):
    """Draws until `each` games of every family are kept. known: a Known that has the used games. Rows go to the list `out`, one a draw"""
    for family in FAMILIES:
        r, kept, n = lot(kind, family), 0, 0
        while kept < each and n < 3000:
            name, n = drawn(family, r), n + 1
            row = dict(family=family, draw=n, name=name, nodes="", dcfr="", became="")
            out.append(row)
            try:
                row["nodes"] = int(info([name])[name]["nodes"])
            except RuntimeError:
                row["became"] = "refused"
                continue
            if not NODES[0] <= row["nodes"] <= NODES[1]:
                row["became"] = "size"
                continue
            g = G.Game.lab(name)
            if not all((side.count > 1).any() for side in g.side):
                row["became"] = "one player has no choice"
            elif P.tree_id(tree_path(name))["tree"] in known.trees:
                row["became"] = "used"
            elif (e := dcfr(name)) <= 1e-10:
                row["dcfr"], row["became"] = f"{e:.1e}", "DCFR is exact"
            elif (t := known.twin(name, g)):
                row["dcfr"], row["became"] = f"{e:.1e}", f"twin of {t}"
            else:
                known.add(name, g)
                kept += 1
                row["dcfr"], row["became"] = f"{e:.1e}", "kept"
    return out


def tree_path(name):
    import zlib
    short = re.sub(r"[^0-9A-Za-z.=-]+", "_", name)[:80]
    return G.TREES / Path(G.LAB).stem / f"{short}-{zlib.crc32(name.encode()):08x}.tree"


def write(kind, rows):
    with open(RESULTS / f"th54-draws-{kind}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["family", "draw", "name", "nodes", "dcfr", "became"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def shaken(g, seed):
    nodes = g.nodes.copy()
    end = nodes["kind"] == 0
    nodes["value"][end] += NOISE * g.range * np.random.default_rng([seed, 54]).standard_normal(int(end.sum()))
    return G.Game(nodes, g.child, g.prob, g.owner, g.tags, g.name)


def game(name, seed):
    return shaken(G.Game.lab(name), seed)


def built(spread, loss, seed, used=4, extra=2):
    """A table with one solution, that uses `used` moves a player. Rotations: strengths 1 to 1 / spread, evenly in the logarithm. Each player has `extra` more moves that lose
    `loss` against the solution. Value 0. Payoffs aren't scaled: they are of order 1. Returns the game (shaken) and per player which sequences aren't used"""
    rng = np.random.default_rng([1_040_000 + seed, 7])
    share = [0.5 / used + 0.5 * rng.dirichlet(np.ones(used)) for _ in range(2)]                     # no used move under 1 / (2 used)
    turn = []
    for x in share:                                                                                  # orthonormal directions at right angles to the solution
        q, _ = np.linalg.qr(np.c_[x, rng.standard_normal((used, used - 1))])
        turn.append(q[:, 1:])
    h = np.geomspace(1, 1 / spread, used - 1)
    core = (turn[0] * h) @ turn[1].T                                                                 # x core = 0 and core y = 0: solution (x, y), value 0, couplings h
    A = rng.standard_normal((used + extra, used + extra))
    A[:used, :used] = core
    A[used:, :used] -= (A[used:, :used] @ share[1] + loss)[:, None]                                  # extra rows get -loss against the solution
    A[:used, used:] -= share[0] @ A[:used, used:] - loss                                             # and extra columns pay loss more
    order = [rng.permutation(used + extra) for _ in range(2)]
    g = G.Game.matrix(A[np.ix_(*order)], f"built:{spread:g}:{loss:g}:{seed}")
    return shaken(g, 1_040_000 + seed), [np.r_[False, o >= used] for o in order]


def at_solution(g, unused, total, head):
    """Sums to start from: `total` shared as the solution shares, and `head` on every losing move"""
    x = G.solve(g).x
    return [np.where(u, head, total * v) * (np.arange(len(v)) > 0) for u, v in zip(unused, x)]
