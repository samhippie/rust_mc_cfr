"""Topic 52: everything the verdicts rest on once more, from the raw parts and the games' files alone

    python experiments/t52_recount.py nash       NashConv of kept policies, with and without the folds that can't be right, and both seeds averaged, against the trainer's readings
    python experiments/t52_recount.py check      gauges, errors and the setting taken, against results/t52-check.csv
    python experiments/t52_recount.py control    against HOME/control.json
    python experiments/t52_recount.py p1         effects, P1, its band and the verdict, the pull, against results/t52-verdicts.json

Written from the plan and shares no code with t52_tables.py, t52_report.py, t52_learn.py or the drivers: plain Python (numpy only to read policies and to draw), its own reading of the files,
its own NashConv, and other random numbers for the band (so that agrees only roughly).
"""
import collections
import csv
import ctypes
import glob
import json
import math
import os
import random
import re
import statistics
import sys

import numpy as np

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
HOME, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t52/", os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/") + "/results/"


def names():
    return [r["game"] for r in csv.DictReader(open(RESULTS + "t52-games.csv"))]


def part(game, wear, games, width, passes, what):
    return f"{HOME}parts/{re.sub('[^a-z0-9.]+', '_', game)}-{wear}-g{games}-w{width}-p{passes}-{what}"


def rows(path):
    """(seed, part, branch, round, what) -> (value, second)"""
    out = {}
    for r in csv.DictReader(open(path + ".csv")):
        k = int(r["seed"]), r["part"], r["branch"], int(r["t"]), r["what"]
        assert k not in out
        out[k] = float(r["value"]), float(r["second"] or "nan")
    return out


def error(d, seed, column=0):
    """ln of the averaged weights' error, mean of rounds 700, 710, ... 800"""
    return sum(math.log(d[seed, "trunk", "", t, "avg"][column]) for t in range(700, 801, 10)) / 11


class File:
    def __init__(self, game):
        g = json.load(open(f"{HOME}games/{re.sub('[^a-z0-9.]+', '_', game)}.json"))
        self.game, self.A, self.who, self.legal, self.before, self.leaves = game, g["actions"], g["player"], g["legal"], g["before"], list(zip(g["chance"], g["value"], g["own"]))
        self.next = collections.defaultdict(list)
        for i, b in enumerate(self.before):
            self.next[self.who[i], b].append(i)
        # an unbeatable hand facing a bet, by the showdowns: every game that ends with this call pays at least 0, and no later decision follows
        self.wrong = []
        if not game.startswith("duel"):
            for i, p in enumerate(self.who):
                pays = [v * (1 - 2 * p) for _, v, own in self.leaves if own[p] and own[p][-1] == i * self.A + 1]
                if 0 in self.legal[i] and pays and min(pays) >= 0 and not self.next[p, i * self.A + 1]:
                    self.wrong.append(i)

    def nash_conv(self, q):
        x, total = [p for row in q for p in row], 0.0
        for p in (0, 1):
            ends = collections.defaultdict(float)
            for c, v, own in self.leaves:
                w = c * (v if p == 0 else -v)
                for s in own[1 - p]:
                    w *= x[s]
                ends[own[p][-1] if own[p] else -1] += w

            def worth(slot):
                return ends[slot] + sum(max(worth(i * self.A + a) for a in self.legal[i]) for i in self.next[p, slot])
            total += worth(-1)
        return total / 2                                                    # the file's payoffs are times 2 / range

    def without(self, q):
        q = [list(r) for r in q]
        for i in self.wrong:
            rest = sum(q[i][1:])
            q[i] = [0.0] + [x / rest for x in q[i][1:]]
        return q

    def average(self, qs):
        """One policy from several: each player's sequences averaged"""
        def reach(q, i):
            r, b = 1.0, self.before[i]
            while b >= 0:
                r, b = r * q[b // self.A][b % self.A], self.before[b // self.A]
            return r
        out = []
        for i in range(len(self.who)):
            w = [reach(q, i) for q in qs]
            out.append([sum(a * q[i][k] for a, q in zip(w, qs)) / sum(w) for k in range(self.A)])
        return out


def nash():
    setting, pick = json.load(open(HOME + "choice.json"))["setting"], random.Random("t52 recount")
    worst, n, worst2, m = 0.0, 0, 0.0, 0
    todo = [(g, w, what) for w in ("new", "one") for what in ("trunk", "branches") for g in pick.sample([x for x in names() if x.startswith("signal")], 2) + pick.sample([x for x in names() if x.startswith("duel")], 2)]
    for g, w, what in todo:
        f, p = File(g), part(g, w, *setting, 1, what)
        d, index = rows(p), json.load(open(p + ".json"))
        q = np.fromfile(p + ".f64").reshape(index["shape"])
        keys = [tuple(k) for k in index["index"]]
        for j in pick.sample(range(len(keys)), 3):
            kind, branch, who, seed, t = keys[j]
            x = [f.nash_conv(y) for y in q[j].tolist()], [f.nash_conv(f.without(y)) for y in q[j].tolist()]
            for have, theirs in zip(x, d[seed, kind, branch, t, who]):
                worst, n = max(worst, abs(statistics.fmean(have) / theirs - 1)), n + 1
        if what == "branches":
            for r in pick.sample(list(csv.DictReader(open(part(g, w, *setting, 1, "merged") + ".csv"))), 2):
                a, b = (q[keys.index(("second", r["branch"], r["who"], s, int(r["t"])))].tolist() for s in (1, 2))
                both = [f.average([y, z]) for y, z in zip(a, b)]
                worst2, m = max(worst2, abs(statistics.fmean(map(f.nash_conv, both)) / float(r["merged"]) - 1)), m + 1
    print(f"{n} readings of kept policies ({q.shape[1]} or 64 disguises each), with and without the folds that can't be right: off the trainer's by at most {worst:.1e} of itself; {m} of both seeds averaged: {worst2:.1e}")


def check():
    theirs, sets, off, good = {(int(r["games"]), int(r["width"]), r["game"]): r for r in csv.DictReader(open(RESULTS + "t52-check.csv"))}, collections.defaultdict(list), 0.0, []
    for (n, w, g), r in theirs.items():
        x = {}
        for wear in ("new", "one"):
            d = rows(part(g, wear, n, w, 4, "trunk"))
            own, other = (sum(d[s, "trunk", "", t, k][0] for s in (1, 2) for t in range(710, 801, 10)) for k in ("own", "other"))
            x[wear] = own / other if other > 0 else math.inf, math.exp((error(d, 1) + error(d, 2)) / 2)
            for a, b in zip(x[wear], (r["gauge_" + wear], r["level_" + wear])):
                off = max(off, 0 if a == float(b) else abs(a / float(b) - 1))
        even = File(g)
        u = even.nash_conv([[1 / len(l) if a in l else 0.0 for a in range(even.A)] for l in even.legal])
        ok = x["new"][0] > 5 and x["new"][0] >= 2 * x["one"][0] and x["new"][1] <= u / 2
        assert ok == (r["passes"] == "True"), r
        sets[n, w].append((ok, math.log(x["new"][1])))
    good = sorted((sum(l for _, l in v), k) for k, v in sets.items() if all(o for o, _ in v) and len(v) == 2)
    took = json.load(open(HOME + "choice.json"))["setting"] if os.path.exists(HOME + "choice.json") else None
    print(f"gauges and errors off by at most {off:.0e}; settings that pass: {[k for _, k in good]}; taken here {good[0][1] if good else None}, there {took}")


def band(x):
    r = random.Random(4)
    m = sorted(statistics.fmean(r.choices(x, k=len(x))) for _ in range(20_000))
    return m[1000], m[18999]


def control():
    setting, theirs, out = json.load(open(HOME + "choice.json"))["setting"], json.load(open(HOME + "control.json")), {}
    for wear in ("new", "one"):
        x = []
        for g in names()[:10]:
            four, one = (rows(part(g, wear, *setting, p, "trunk")) for p in (4, 1))
            x.append(sum(error(four, s) - error(one, s) for s in (1, 2)) / 2)
        out[wear] = math.exp(statistics.fmean(x)), *map(math.exp, band(x))
    v = "shows it" if out["new"][0] >= 1.3 else "doesn't show it" if out["new"][0] <= 1.05 else "in between"
    print(f"new disguises {out['new'][0]:.4f} ({out['new'][1]:.2f} to {out['new'][2]:.2f}), there {theirs['ratio']:.4f} ({theirs['low']:.2f} to {theirs['high']:.2f}); {v}, there {theirs['verdict']}; one disguise {out['one'][0]:.4f} ({out['one'][1]:.2f} to {out['one'][2]:.2f})")


def p1():
    setting, theirs = json.load(open(HOME + "choice.json"))["setting"], json.load(open(RESULTS + "t52-verdicts.json"))
    pulls = collections.defaultdict(list)
    for column, name in ((0, "P1"), (1, "P1_nofold")):
        eff = collections.defaultdict(list)
        for g in names():
            for wear in ("new", "one"):
                d, one = rows(part(g, wear, *setting, 1, "branches")), []
                for s in (1, 2):
                    a, b = (statistics.median(d[s, "second", k, t, "avg"][column] for t in (20, 40, 60, 80, 100)) for k in ("pull+share", "keep"))
                    one.append(math.log(a) - math.log(b))
                eff[wear].append(sum(one) / 2)
                if column == 0:
                    t = rows(part(g, wear, *setting, 1, "trunk"))
                    pulls[wear].append(statistics.fmean(math.log(0.1 * t[s, "trunk", "", k, "spread"][0]) for s in (1, 2) for k in range(701, 801)))
        x = [a - b for a, b in zip(eff["new"], eff["one"])]
        m, (low, high) = statistics.fmean(x), band(x)
        v = "holds" if abs(m) >= math.log(1.5) and low * high > 0 else "against" if abs(m) <= math.log(1.15) and max(-low, high) < math.log(1.5) else "undecided"
        r = theirs[name]
        print(f"{name}: easing {math.exp(statistics.fmean(eff['new'])):.4f} with new disguises, {math.exp(statistics.fmean(eff['one'])):.4f} with one; {math.exp(m):.4f} ({math.exp(low):.2f} to {math.exp(high):.2f}), there {r['factor']:.4f} ({r['low']:.2f} to {r['high']:.2f}); {v}, there {r['verdict']}")
        if column == 0:
            first = statistics.stdev(x[:5])
            print(f"spread over the first five {first:.4f}, chance reaches {math.exp(1.96 * first / math.sqrt(20)):.3f}; there {theirs['spread_first_five']['s']:.4f}, {theirs['spread_first_five']['reach']:.3f}")
    a, b = (math.exp(statistics.fmean(pulls[w])) for w in ("new", "one"))
    print(f"pull in payoffs {a:.4f} and {b:.4f}, ratio {a / b:.3f}; there {theirs['pull']['new']:.4f}, {theirs['pull']['one']:.4f}, {theirs['pull']['ratio']:.3f}")


if __name__ == "__main__":
    dict(nash=nash, check=check, control=control, p1=p1)[sys.argv[1]]()
