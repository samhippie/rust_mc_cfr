"""Topic 68: the verdicts counted again, with another reader and another scorer            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t68_recount.py test     on Kuhn poker and on policies whose errors are known by hand
    python experiments/t68_recount.py          P1 and P2 from the kept policies and the game files; compared with results/t68-scores.csv and t68-verdicts.json
    python experiments/t68_recount.py tables   only the errors of the tables that are there

Shares no code with t68_score.py and t68_tables.py. It walks the game's tree node by node depth (`tree` and `value` of the file); the other one works on sequences (`own`, `before`, `chance`) and never looks at the tree. The
lines are written out again from the plan.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t68_core as K

import numpy as np


class Tree:
    def __init__(self, path):
        g = json.load(open(path))
        t = g["tree"]
        self.name, self.place, self.seat = g["game"], np.array(t["infoset"]), g["player"]
        n, self.I, self.A = len(self.place), len(g["player"]), g["actions"]
        self.pays, k = np.zeros(n), 0
        for u in range(n):                                                  # the leaves' payoffs are listed in the order of the nodes
            if self.place[u] == -2:
                self.pays[u] = g["value"][k]
                k += 1
        assert k == len(g["value"])
        self.pays *= 2 / (max(g["value"]) - min(g["value"]))
        self.parent, self.move, self.odds, self.depth = np.full(n, -1), np.full(n, -1), np.ones(n), np.zeros(n, int)
        self.may = np.zeros((self.I, self.A), bool)
        for u, kids in enumerate(t["kids"]):
            for j, v in enumerate(kids):
                self.parent[v], self.depth[v] = u, self.depth[u] + 1
                if self.place[u] == -1:
                    self.odds[v] = t["odds"][u][j]
                else:
                    self.move[v] = g["legal"][self.place[u]][j]
                    self.may[self.place[u], self.move[v]] = True
        self.mover = np.array([-1 if i < 0 else self.seat[i] for i in self.place])
        self.rows = [np.flatnonzero(self.depth == d) for d in range(self.depth.max() + 1)]
        seen = {}
        for u in range(n):                                                  # all nodes of a place are equally deep, so that one walk up is enough
            if self.place[u] >= 0:
                assert seen.setdefault(self.place[u], self.depth[u]) == self.depth[u]

    def answer(self, q, seat, allowed):
        """What a perfect answer of this seat wins against q (disguises last), using only allowed moves"""
        n, D = len(self.place), q.shape[2]
        weight = np.ones((n, D))
        for row in self.rows[1:]:
            up = self.parent[row]
            other = self.mover[up] == 1 - seat
            step = np.repeat(self.odds[row][:, None], D, 1)
            step[other] = q[self.place[up[other]], self.move[row[other]]]
            weight[row] = weight[up] * step
        worth = weight * (self.pays if seat == 0 else -self.pays)[:, None] * (self.place == -2)[:, None]
        for d in range(len(self.rows) - 1, 0, -1):                          # hand the worth of depth d up to depth d - 1
            row = self.rows[d]
            up = self.parent[row]
            mine = self.mover[up] == seat
            np.add.at(worth, up[~mine], worth[row[~mine]])
            if mine.any():
                kids, at = row[mine], up[mine]
                total = np.zeros((self.I, self.A, D))
                np.add.at(total, (self.place[at], self.move[kids]), worth[kids])
                pick = np.where(allowed, total, -np.inf).argmax(1)          # places x disguises
                np.add.at(worth, at, np.where(pick[self.place[at]] == self.move[kids][:, None], worth[kids], 0.0))
        return worth[0]

    def won(self, q, allowed):
        return self.answer(q, 0, allowed) + self.answer(q, 1, allowed)


def three(tree, sets):
    """Whole, hidden and stricter hidden error of one policy set (disguises x places x moves), means over the disguises"""
    q = np.moveaxis(sets, 0, 2)
    D, may = q.shape[2], np.repeat(tree.may[:, :, None], q.shape[2], 2)
    under = q < 0.001
    gone = under.sum(2) * 10 >= 9 * D                                       # at least nine in ten
    whole = tree.won(q, may)
    return whole.mean(), (whole - tree.won(q, may & ~under)).mean(), (whole - tree.won(q, may & ~gone[:, :, None])).mean()


def band(x, fam, seed=2025):
    """90%, games redrawn within their families, one redrawing at a time"""
    rng, out = np.random.default_rng(seed), []
    groups = [[k for k, f in enumerate(fam) if f == name] for name in sorted(set(fam))]
    for _ in range(20_000):
        out.append(np.mean([x[k] for g in groups for k in rng.choice(g, len(g))]))
    out.sort()
    return out[1000], out[-1001]


def test():
    path, ok = K.T52 / "games/kuhn_3.json", []
    t = Tree(path)
    g = json.load(open(path))
    even = np.array([[1 / len(l) if a in l else 0 for a in range(t.A)] for l in g["legal"]])
    # exact play of Kuhn poker (cards J Q K; places by own card, seat and what was done), found from the inputs: first number the seat, then the round, then the card, then call or raise by move
    exact = np.zeros_like(even)
    for i, x in enumerate(g["inputs"]):
        seat, card, facing = x[0], x[2:5].index(1), 0 in g["legal"][i]      # facing a bet: a fold is legal
        raises = ((0.0, 0.0, 0.0), (1 / 3, 0.0, 1.0))[seat][card]          # player 1 never bets, player 2 bluffs a third of the jacks and bets the king
        calls = (0.0, 1 / 3, 1.0)[card]
        for a, p in ((0, 1 - calls), (1, calls)) if facing else ((1, 1 - raises), (2, raises)):
            exact[i, a] = p
    assert np.allclose(exact.sum(1), 1)
    e, h, s = three(t, exact[None])
    ok.append(("exact play loses nothing", abs(e) < 1e-12 and abs(h) < 1e-12 and abs(s) < 1e-12, e))
    e, h, _ = three(t, even[None])
    ok.append(("uniform play: 11/12 of a chip, 11/24 in payoffs of range 2, none of it hidden", abs(e - 11 / 24) < 1e-12 and abs(h) < 1e-12, e))
    king = next(i for i, x in enumerate(g["inputs"]) if x[0] == 1 and x[4] == 1 and 0 in g["legal"][i])
    base = 0.9 * exact + 0.1 * even                                        # no move is given up here
    fold = base.copy()
    fold[king, 0], fold[king, 1] = 0.9995, 0.0005
    e, h, s = three(t, base[None])
    ok.append(("a policy that still plays everything hides nothing", e > 0.01 and abs(h) < 1e-15 and abs(s) < 1e-15, e))
    e, h, s = three(t, fold[None])
    # by hand: player 2 has the king in 1/3 of the deals, player 1 bets a jack or a queen in 0.05, a call brings 2 chips instead of -1: 0.05 chips, 0.025 in payoffs of range 2
    ok.append(("player 2 folds the king to a bet: 0.025 is hidden", abs(h - 0.025) < 1e-12 and abs(h - s) < 1e-15, h))
    for k in (57, 58):
        x = np.repeat(base[None], 64, 0)
        x[:k, king] = fold[king]
        _, h2, s2 = three(t, x)
        ok.append((f"given up under {k} of 64", abs(h2 - h * k / 64) < 1e-12 and abs(s2 - (0.025 if k == 58 else 0)) < 1e-12, s2))
    for name, good, v in ok:
        print(f"{'ok  ' if good else 'FAIL'} {name}: {v:.6f}")
    print(f"{sum(o[1] for o in ok)} of {len(ok)} hold")
    return all(o[1] for o in ok)


def main(tables=False):
    games = K.tabled() if tables else K.games()
    fam = [g.split(":")[0] for g in games]
    print("   ", len(games), "games")
    found, wanted = {}, [("new", "045"), ("64", "045"), ("new", "100"), ("one", "045"), ("64", "100"), ("one", "100")]
    if tables:
        wanted = [("table", "045"), ("table", "100")]
    turns = K.C.Turns()
    for g in games:
        t = Tree(K.json_of(g))
        assert t.name == g
        for wear, pull in wanted:
            stem = str(K.PARTS / f"{K.file_of(g)}-{wear}-{pull}")
            m = json.load(open(stem + ".json"))
            assert m["game"] == g and m["settings"]["alpha"] == dict(zip(("045", "100"), (0.045, 0.1)))[pull] and m["settings"]["many"] == (64 if wear == "64" else 0) and m["settings"]["one"] == int(wear in ("one", "table")) and m["settings"]["old"] == 1
            x = np.memmap(stem + ".f64", dtype=float, mode="r", shape=tuple(m["shape"]))
            with turns.piece(4):
                for who in ("avg", "last"):
                    for seed in (1, 2):
                        k = m["index"].index(["own", who, seed, 800])
                        found[g, wear, pull, who, seed] = three(t, np.array(x[k]))
    turns.end()
    # against the other scorer, number by number
    import csv
    theirs = {(r["game"], r["wear"], r["pull"], r["who"], int(r["seed"])): (float(r["err"]), float(r["hidden"]), float(r["strict"])) for r in csv.DictReader(open(K.SCORES)) if r["set"] == "own" and r["t"] == "800" and (r["wear"], r["pull"]) in wanted}
    off = max(abs(a - b) for k in found for a, b in zip(found[k], theirs[k]))
    print(f"{'ok  ' if off < 1e-10 and set(found) == set(theirs) else 'FAIL'} whole, hidden and stricter hidden error of {len(found)} policy sets at round 800 against t68-scores.csv: off by at most {off:.0e}")
    good = off < 1e-10 and set(found) == set(theirs)
    if tables:
        return good
    told = json.loads(K.VERDICTS.read_text())
    for who in ("avg", "last"):
        mean = lambda wear, pull, col: [(found[g, wear, pull, who, 1][col] + found[g, wear, pull, who, 2][col]) / 2 for g in games]      # noqa: E731
        a, b, c = mean("new", "045", 1), mean("64", "045", 1), mean("new", "100", 1)
        diff, strict = [x - y for x, y in zip(a, b)], [x - y for x, y in zip(mean("new", "045", 2), mean("64", "045", 2))]
        plain, tight, (lo, hi) = math.fsum(diff) / 12, math.fsum(strict) / 12, band(diff, fam)
        p1 = "against" if plain <= 0.005 else "holds" if plain >= 0.02 and lo > 0 and tight >= 0.01 else "between"
        base, high = math.fsum(a) / 12, math.fsum(c) / 12
        p2 = "no verdict" if base < 0.01 else "holds" if high / base <= 0.25 else "against" if high / base >= 0.6 else "between"
        t1, t2 = told[who]["P1"], told[who]["P2"]
        same = [p1 == t1["verdict"], p2 == t2["verdict"], abs(plain - t1["plain"]) < 1e-10, abs(tight - t1["strict"]) < 1e-10, abs(base - t2["at_045"]) < 1e-10, abs(high - t2["at_100"]) < 1e-10,
                abs(lo - t1["plain_band"][0]) < 0.003 and abs(hi - t1["plain_band"][1]) < 0.003]
        good &= all(same)
        print(f"{'ok  ' if all(same) else 'FAIL'} {who}: P1 {p1}, {plain:.4f} ({lo:.4f} to {hi:.4f}), stricter {tight:.4f}; P2 {p2}, {high:.4f} over {base:.4f} = {high / base if base else math.nan:.3f}")
    return good


if __name__ == "__main__":
    K.C.settle()
    meter = K.C.Meter("recount")
    if sys.argv[1:] == ["test"]:
        with K.C.turn(5):
            good = test()
    else:
        good = main(sys.argv[1:] == ["tables"])
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds")
    sys.exit(not good)
