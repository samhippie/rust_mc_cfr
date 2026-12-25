"""Topic 61: everything that is judged, counted a second time from the kept policies alone (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t61_recount.py test          topic 55's hole factor of a and b over a, from its stored policies
    python experiments/t61_recount.py ARM ...       the lines that these arms allow (a first): `a` alone gives the stop rule

Its own reading of the game file, own visits, own best answers (numpy), own list of rare places, own means; bands from the normal curve instead of redrawings:
the mean plus or minus 1.645 standard errors of ten games, so they only come close to t61_tables.py's. Nothing is imported from the trainer or the scorers.
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t61_core as C

import numpy as np


class Game:
    """The learner's file; `none` is the number that stands for no own move before"""

    def __init__(self, path):
        g = json.loads(path.read_text())
        self.A, self.n = g["actions"], len(g["player"])
        self.none = self.A * self.n
        self.player, self.before = np.array(g["player"]), np.array([b if b >= 0 else self.none for b in g["before"]])
        self.legal = np.zeros((self.n, self.A), bool)
        for i, m in enumerate(g["legal"]):
            self.legal[i, m] = True
        self.chance = np.array(g["chance"])
        self.path = g["own"]
        ends = np.array([[o[-1] if o else self.none for o in own] for own in g["own"]])
        self.last = ends
        self.value, self.even = np.array(g["value"]), self.legal / self.legal.sum(1, keepdims=True)
        depth = np.zeros(self.n, int)
        for i in range(self.n):
            b = self.before[i]
            while b < self.none:
                depth[i], b = depth[i] + 1, self.before[b // self.A]
        self.levels = [np.nonzero(depth == d)[0] for d in range(depth.max() + 1)]

    def plan(self, policy):
        x = np.ones(self.none + 1)
        for level in self.levels:
            for a in range(self.A):
                x[level * self.A + a] = x[self.before[level]] * policy[level, a]
        return x

    def error(self, policy):
        x, total = self.plan(policy), 0.0
        for p in (0, 1):
            q = np.bincount(self.last[:, p], self.chance * self.value * (1 - 2 * p) * x[self.last[:, 1 - p]], minlength=self.none + 1)
            for level in self.levels[::-1]:
                mine = level[self.player[level] == p]
                best = np.where(self.legal[mine], q[mine[:, None] * self.A + np.arange(self.A)], -np.inf).max(1)
                np.add.at(q, self.before[mine], best)
            total += q[self.none]
        return total / 2

    def answer(self, policy):
        """A perfect answer to `policy`, for both players"""
        x, out = self.plan(policy), np.zeros((self.n, self.A))
        for p in (0, 1):
            q = np.bincount(self.last[:, p], self.chance * self.value * (1 - 2 * p) * x[self.last[:, 1 - p]], minlength=self.none + 1)
            for level in self.levels[::-1]:
                mine = level[self.player[level] == p]
                each = np.where(self.legal[mine], q[mine[:, None] * self.A + np.arange(self.A)], -np.inf)
                out[mine, each.argmax(1)] = 1
                np.add.at(q, self.before[mine], each.max(1))
        return out

    def wins(self, one, two):
        """What policy `one` wins against `two`, both seats together, over the range"""
        x, y = self.plan(one), self.plan(two)
        return float((self.chance * self.value * (x[self.last[:, 0]] * y[self.last[:, 1]] - y[self.last[:, 0]] * x[self.last[:, 1]])).sum() / 2)

    def visits(self, policy):
        """How often a pass each place is reached: the chance of all ends after it, each end counted once for every place on its way"""
        x = self.plan(policy)
        reach, out = self.chance * x[self.last[:, 0]] * x[self.last[:, 1]], np.zeros(self.n)
        for r, own in zip(reach, self.path):
            for moves in own:
                for z in moves:
                    out[z // self.A] += r
        return C.GAMES * out


def policies(stem, game, kind="net"):
    index = json.loads(open(f"{stem}.json").read())["index"]
    x = np.fromfile(f"{stem}.f64").reshape(len(index), game.n, game.A)
    return {(s, t): p for (who, s, t), p in zip(index, x) if who == kind}


def one(seed, home, arms, exact):
    """arm -> (ln stage error, ln hole factor), each the mean of the two seeds"""
    game, out = Game(C.json_of(seed, home=home)), {}
    right = np.fromfile(exact).reshape(-1, game.n, game.A)[-1]
    for arm in arms:
        d = policies(home / f"parts/{seed}-{arm}", game)
        rare = np.median([game.visits(d[s, t]) for s in (1, 2) for t in (800, 900, 1000)], axis=0) < 1
        stage = [math.log(sum(game.error(d[s, t]) for t in (960, 980, 1000)) / 3) for s in (1, 2)]
        hole = [math.log(game.error(d[s, 1000]) / game.error(np.where(rare[:, None], right, d[s, 1000]))) for s in (1, 2)]
        out[arm] = sum(stage) / 2, sum(hole) / 2
    return out


def say(name, x):
    x = np.array(x)
    e = 1.645 * x.std(ddof=1) / math.sqrt(len(x))
    print(f"  {name}: {math.exp(x.mean()):.4f} ({math.exp(x.mean() - e):.2f} to {math.exp(x.mean() + e):.2f})")
    return math.exp(x.mean())


def count(seeds, home, arms, exact):
    rows = []
    C.in_turns(seeds, lambda s: rows.append(one(s, home, arms, exact(s))), 10)
    hole = {a: np.array([r[a][1] for r in rows]) for a in arms}
    stage = {a: np.array([r[a][0] for r in rows]) for a in arms}
    out = {f"hole {a}": say(f"hole factor of {a}", hole[a]) for a in arms}
    out |= {f"stage {a}": say(f"stage error of {a}", stage[a]) for a in arms}
    for net, table in (("a", "ta"), ("b", "tb")):
        if table in arms:
            say(f"network {net} over its table", stage[net] - stage[table])
    if "b" in arms:
        out["P1"] = say("P1, stage error of b over a", stage["b"] - stage["a"])
    for name, arm in (("P2", "s"), ("P4", "w")):
        if arm in arms:
            out[name] = 1 - hole[arm].mean() / hole["a"].mean()
            print(f"  {name}, share gone in {arm}: {out[name]:.4f}")
    if {"x", "x20"} <= set(arms):
        out["P3"] = say("P3, hole factor of x20 over x", hole["x20"] - hole["x"])
        out["x"] = say("x's hole factor over a's", hole["x"] - hole["a"])
    return out


def more(seeds, home, arms, exact):
    """The price of each arm over a (exact play at the places rare in either, passes 960 to 1,000), and what the attackers win over what a perfect answer wins, at passes 300, 600 and 1,000"""
    price, won = {k: [] for k in arms if k not in ("a", "ta", "tb")}, {}

    def one_game(seed):
        game = Game(C.json_of(seed, home=home))
        right = np.fromfile(exact(seed)).reshape(-1, game.n, game.A)[-1]
        d = {k: policies(home / f"parts/{seed}-{k}", game) for k in ("a", *price)}
        rare = {k: np.median([game.visits(x[s, t]) for s in (1, 2) for t in (800, 900, 1000)], axis=0) < 1 for k, x in d.items()}
        for k in price:
            either = (rare[k] | rare["a"])[:, None]
            e = {w: np.mean([math.log(sum(game.error(np.where(either, right, d[w][s, t])) for t in (960, 980, 1000)) / 3) for s in (1, 2)]) for w in (k, "a")}
            price[k].append(e[k] - e["a"])
        for k in {"x", "x20"} & set(arms):
            f = policies(home / f"parts/{seed}-{k}-foe", game, "foe")
            for t in (300, 600, 1000):
                for s in (1, 2):
                    won.setdefault((k, t), []).append((game.wins(f[s, t], d[k][s, t]), game.error(d[k][s, t])))

    C.in_turns(seeds, one_game, 25)
    for k, x in price.items():
        say(f"price of {k} over a", x)
    for (k, t), x in sorted(won.items()):
        print(f"  {k}'s attacker at pass {t}: {100 * sum(a for a, _ in x) / sum(b for _, b in x):.1f}% of the best")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter("recount")
    if sys.argv[1:] == ["test"]:
        x = count(C.draws(C.RESULTS / "t55-games.csv"), C.T55, ["a", "b"], lambda s: C.T55 / f"exact/{s}.f64")
        ok = [f"{x['hole a']:.2f}" == "3.21", f"{x['P1']:.2f}" == "0.30"]
        print("ok" if all(ok) else "FAIL")
    else:
        count(C.draws(), C.HOME, sys.argv[1:], lambda s: C.HOME / f"exact/{s}.f64")
        if len(sys.argv) > 2:
            more(C.draws(), C.HOME, sys.argv[1:], lambda s: C.HOME / f"exact/{s}.f64")
    meter.write()
