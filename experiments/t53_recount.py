"""Topic 53: what the verdicts rest on once more, from the raw parts and the games' files alone

    python experiments/t53_recount.py

Written from the plan. Shares no code with t53_tables.py, t53_learn.py or the trainer: plain Python and numpy, its own reading of the files, its own NashConv and visits, the partial correlation from
the inverse of the correlation matrix, and other random numbers for the band (so the bands agree only roughly). Compares with results/t53-verdicts.json, t53-holes.csv and t53-signs-holes.csv.
"""
import collections
import csv
import ctypes
import gzip
import json
import math
import random
import re
import statistics
import sys

sys.dont_write_bytecode = True
import numpy as np

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
HOME, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t53/", __file__.replace("\\", "/").rsplit("/", 2)[0] + "/results/"


def table(path):
    return list(csv.DictReader(open(path, encoding="utf-8", newline="")))


def name(game):
    return re.sub("[^a-z0-9.]+", "_", game)


class File:
    """One game as the learner reads it"""

    def __init__(self, game):
        g = json.load(open(f"{HOME}games/{name(game)}.json"))
        assert g["game"] == game
        self.A, self.who, self.legal, self.before = g["actions"], g["player"], g["legal"], g["before"]
        self.leaves = list(zip(g["chance"], g["value"], g["own"]))
        self.next = collections.defaultdict(list)
        for i, b in enumerate(self.before):
            self.next[self.who[i], b].append(i)
        self.span = max(v for _, v, _ in self.leaves) - min(v for _, v, _ in self.leaves)
        order, todo = [], [(p, -1) for p in (0, 1)]                         # infosets from the root down
        while todo:
            p, s = todo.pop()
            for i in self.next[p, s]:
                order.append(i)
                todo += [(p, i * self.A + a) for a in self.legal[i]]
        assert len(order) == len(self.who)
        self.up = order[::-1]

    def nash_conv(self, x):
        """Over the payoff range; x: probabilities by slot"""
        total = 0.0
        for p in (0, 1):
            ends = collections.defaultdict(float)
            for c, v, own in self.leaves:
                w = c * (v if p == 0 else -v)
                for s in own[1 - p]:
                    w *= x[s]
                ends[own[p][-1] if own[p] else -1] += w
            for i in self.up:
                if self.who[i] == p:
                    ends[self.before[i]] += max(ends[i * self.A + a] for a in self.legal[i])
            total += ends[-1]
        return total / self.span

    def visits(self, x, games=50_000):
        out = [0.0] * len(self.who)
        for c, _, own in self.leaves:
            w = c * games
            for s in own[0] + own[1]:
                w *= x[s]
            for s in own[0] + own[1]:
                out[s // self.A] += w
        return out


def kept(game, what):
    m = json.load(open(f"{HOME}parts/{name(game)}-{what}.json"))
    x = np.fromfile(f"{HOME}parts/{name(game)}-{what}.f64").reshape(len(m["index"]), -1)
    return {tuple(k): p.tolist() for k, p in zip(m["index"], x)}


def error(game, what, t=1000):
    """Mean of ln over the two seeds at one pass"""
    x = [math.log(float(r["level"])) for r in csv.DictReader(open(f"{HOME}parts/{name(game)}-{what}.csv")) if int(r["t"]) == t]
    assert len(x) == 2
    return sum(x) / 2


def ranks(x):
    order, out, i = sorted(range(len(x)), key=x.__getitem__), [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            out[k] = (i + j) / 2
        i = j + 1
    return out


def partial(a, b, size, family):
    rows = [ranks(a), ranks(b), ranks(size)] + [[float(f == g) for f in family] for g in sorted(set(family))[1:]]
    P = np.linalg.inv(np.corrcoef(rows))
    return -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])


def correlation(games, stored):
    data = {what: [error(g["game"], what) for g in games] for what in ("net", "table")}
    size, family = [float(g["nodes"]) for g in games], [g["family"] for g in games]
    ucf = {r["game"]: float(r["ucf"]) for r in table(HOME + "ucf.csv")}
    for key, other, few in [("decides", data["table"], None), ("ucf", [ucf[g["game"]] for g in games], None)] + [("decides", data["table"], f) for f in ("signal", "duel", "leduc")]:
        at = [i for i in range(len(games)) if few in (None, family[i])]
        pick, groups, many = random.Random(f"recount {key} {few}"), [[i for i in at if family[i] == f] for f in sorted({family[i] for i in at})], []
        get = lambda i: partial(*([x[k] for k in i] for x in (data["net"], other, size, family)))
        while len(many) < 5000:
            try:
                many.append(get([k for g in groups for k in pick.choices(g, k=len(g))]))
            except np.linalg.LinAlgError:
                pass
        many.sort()
        s = stored["numbers"][key][few or "all"]
        mine = get(at)
        print(f"  {key:8}{few or 'all':7}  recounted {mine:+.4f} ({many[250]:+.2f} to {many[4749]:+.2f})   stored {s['r']:+.4f} ({s['low']:+.2f} to {s['high']:+.2f})   {'same' if abs(mine - s['r']) < 1e-9 else 'DIFFERENT'}")


def holes(games, part):
    """{game: ln of the hole factor}, from the kept policies"""
    theirs = {(r["game"], r["who"], r["seed"]): r for r in table(RESULTS + "t53-holes.csv") if r["what"] == "net"}
    out, off, places = {}, 0.0, True
    for g in games:
        g = g["game"]
        f, x, m = File(g), kept(g, "net"), []
        exact = np.fromfile(f"{HOME}exact/{name(g)}.f64").tolist()
        seen = [f.visits(x["net", s, t]) for s in (1, 2) for t in (800, 900, 1000)]
        rare = [statistics.median(v) < 1 for v in zip(*seen)]
        for s in (1, 2):
            p = x["net", s, 1000]
            q = [exact[k] if rare[k // f.A] else p[k] for k in range(len(p))]
            a, b, r = f.nash_conv(p), f.nash_conv(q), theirs[g, "net", str(s)]
            off = max(off, abs(a / float(r["as_is"]) - 1), abs(b / float(r["exact"]) - 1))
            places &= sum(rare) == int(r["rare"])
            m.append(math.log(a / b))
        out[g] = sum(m) / 2
    print(f"{part}: {len(games)} games, network's error and that with exact play at the rare places off the stored ones by at most {off:.1e} of themselves; rare places {'the same' if places else 'DIFFERENT'}")
    return out


def folds(games):
    """The network's error without folds where a call can't lose, against t53-numbers.csv; in a duel nothing may change"""
    theirs, off, changed = {r["game"]: r for r in table(RESULTS + "t53-numbers.csv")}, 0.0, 0
    for g in games:
        g, mine = g["game"], []
        f, x = File(g), kept(g, "net")
        least = collections.defaultdict(lambda: math.inf)
        for _, v, own in f.leaves:
            for p in (0, 1):
                if own[p]:
                    least[own[p][-1]] = min(least[own[p][-1]], v if p == 0 else -v)
        poker = not g.startswith("duel")
        for s in (1, 2):
            q = list(x["net", s, 1000])
            for i in range(len(f.who)):
                k = i * f.A
                if poker and f.legal[i][:2] == [0, 1] and f.A == 3 and 0 <= least[k + 1] < math.inf and not f.next[f.who[i], k + 1]:
                    rest = q[k + 1] + q[k + 2]
                    q[k:k + 3] = [0.0, q[k + 1] / rest, q[k + 2] / rest]
            mine.append(math.log(f.nash_conv(q)))
        a = math.exp(sum(mine) / 2)
        off, changed = max(off, abs(a / float(theirs[g]["net_no_folds"]) - 1)), changed + (abs(a / float(theirs[g]["net_1000"]) - 1) > 1e-12)
    print(f"without folds: {len(games)} games off the stored numbers by at most {off:.1e} of themselves; it changes {changed} of them")


def main():
    stored, games = json.load(open(RESULTS + "t53-verdicts.json")), table(RESULTS + "t53-games.csv")
    print("partial rank correlations")
    correlation(games, stored)
    pick, worst, n = random.Random("t53 recount"), 0.0, 0
    for family in ("signal", "duel", "leduc"):
        for g in pick.sample([g["game"] for g in games if g["family"] == family], 4):
            f = File(g)
            for what in ("net", "table"):
                x, r = kept(g, what), {(q["seed"], q["t"]): q for q in csv.DictReader(open(f"{HOME}parts/{name(g)}-{what}.csv"))}
                for who, column in (("net", "level"), ("avg", "average")):
                    for s, t in ((1, 300), (2, 1000)):
                        worst, n = max(worst, abs(f.nash_conv(x[who, s, t]) / float(r[str(s), str(t)][column]) - 1)), n + 1
    print(f"NashConv: {n} kept policies of 12 games, four a family, networks, tables and averaged weights: off the trainer's by at most {worst:.1e} of itself")
    folds(games)
    h = holes(games, "part 2")
    for f in ("signal", "duel", "leduc"):
        mine = sum(h[g["game"]] >= math.log(1.5) for g in games if g["family"] == f)
        print(f"  {f}: {mine} holes, stored {stored['holes'][f]['net_hole']}")
    if not stored["part3"]:
        return print("part 3 has no runs")
    walk = {r["game"]: r for r in table(RESULTS + "t53-signs-walk.csv")}
    chosen = table(RESULTS + "t53-signs-games.csv")
    h = holes(chosen, "part 3")
    right = collections.Counter()
    for r in chosen:
        w, f = walk[r["game"]], File(r["game"])
        # some hand always wins, worked out here from the leaves: after a call that ends the caller's play every ending pays it more than 0
        least = collections.defaultdict(lambda: math.inf)
        for _, v, own in f.leaves:
            for p in (0, 1):
                if own[p]:
                    least[own[p][-1]] = min(least[own[p][-1]], v if p == 0 else -v)
        wins = any(f.legal[i][:1] == [0] and least[i * f.A + 1] > 0 and not f.next[f.who[i], i * f.A + 1] for i in range(len(f.who)))
        rule = wins and int(re.search(r"\bcap: (\d+)", w["rules"])[1]) >= 2
        habit = float(w["factor"]) >= 3
        assert rule != habit and (habit or float(w["factor"]) < 1.5)
        hole = h[r["game"]] >= math.log(1.5)
        right["plain rule"] += hole == rule
        right["habit factor"] += hole == habit
    n = len(chosen)
    best = [k for k, v in right.items() if 4 * v >= 3 * n]
    print(f"  right: {dict(right)} of {n}, stored {stored['part3']['right']}; verdict {best[0] if best else 'neither'}, stored {stored['part3']['verdict']}")


if __name__ == "__main__":
    main()
