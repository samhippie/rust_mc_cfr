"""Topic 51: everything the verdicts rest on once more, from the raw parts and the games' files alone

    python experiments/t51_recount.py nash          NashConv of kept policies, network and averaged, against the trainer's readings
    python experiments/t51_recount.py spreads       the spreads between the first five draws, against HOME/go.json; prints no effect
    python experiments/t51_recount.py verdicts      lag, raw error, hole factors, effects, bands and verdicts, against results/t51-verdicts.json

Written from the plan and shares no code with t51_tables.py, t51_learn.py or the trainer: plain Python and numpy, its own reading of the files, its own NashConv and visits, and other
random numbers for the bands (so these agree only roughly). With `v1` behind the command it reads the first, stopped version.
"""
import collections
import csv
import ctypes
import json
import math
import os
import random
import statistics
import sys

sys.dont_write_bytecode = True
import numpy as np

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
OLD = "v1" in sys.argv
sys.argv = [x for x in sys.argv if x != "v1"]
HOME, RESULTS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t51/" + ("" if OLD else "v2/"), __file__.replace("\\", "/").rsplit("/", 2)[0] + "/results/" + ("t51-" if OLD else "t51b-")
LARGE, EQUAL, DRAWS = (49880, 50000, 20) if OLD else (61920, 61920, 12)     # games a pass on the largest shape, on the others at equal games
ALL = ["31", "51", "33", "53"]


class File:
    """One game, from the learner's file"""

    def __init__(self, seed, shape):
        g = json.load(open(f"{HOME}games/signal_seed_{seed}_ranks_{shape[0]}_cap_{shape[1]}_suits_1_rounds_2_independent_{0 if OLD else 1}.json"))
        self.A, self.who, self.chance, self.pay, self.own, self.legal, self.before = g["actions"], g["player"], g["chance"], g["value"], g["own"], g["legal"], g["before"]
        self.children = collections.defaultdict(list)                       # a slot (or -1) -> the infosets that come next for its player
        for i, b in enumerate(self.before):
            self.children[self.who[i], b].append(i)

    def best(self, x, p):
        """What player p gets with a best answer; x: probabilities by slot"""
        ends = collections.defaultdict(float)
        for c, v, own in zip(self.chance, self.pay, self.own):
            w = c * (v if p == 0 else -v)
            for s in own[1 - p]:
                w *= x[s]
            ends[own[p][-1] if own[p] else -1] += w

        def worth(slot):
            return ends[slot] + sum(max(worth(i * self.A + a) for a in self.legal[i]) for i in self.children[p, slot])
        return worth(-1)

    def nash_conv(self, x):
        return (self.best(x, 0) + self.best(x, 1)) / 2                      # the file's payoffs are times 2 / range

    def visits(self, x, games):
        out = [0.0] * len(self.who)
        for c, own in zip(self.chance, self.own):
            w = c * games
            for s in own[0] + own[1]:
                w *= x[s]
            for s in own[0] + own[1]:
                out[s // self.A] += w
        return out


def kept(seed, shape, arm):
    m = json.load(open(f"{HOME}parts/{seed}-{shape[0]}-{shape[1]}-{arm}.json"))
    x = np.fromfile(f"{HOME}parts/{seed}-{shape[0]}-{shape[1]}-{arm}.f64").reshape(len(m["index"]), -1)
    return {tuple(k): p.tolist() for k, p in zip(m["index"], x)}


def rows(seed, shape, arm):
    return list(csv.DictReader(open(f"{HOME}parts/{seed}-{shape[0]}-{shape[1]}-{arm}.csv")))


def late(pairs):
    x = [math.log(v) for t, v in pairs if 800 < t <= 1000 and t % 7 == 0]
    assert len(x) == 28
    return sum(x) / 28


def seeds():
    return [int(r["seed"]) for r in csv.DictReader(open(RESULTS + "draws.csv")) if not r["dropped"]]


def nash():
    pick, worst, n = random.Random("t51 recount"), 0.0, 0
    for shape in ALL:
        for arm in ("practice", "table", "games", "plain", "share"):
            if arm == "games" and shape == "53" or arm in ("plain", "share") and shape != "53":
                continue
            s = pick.choice([s for s in seeds() if os.path.exists(f"{HOME}parts/{s}-5-3-share.csv")])
            g, x, r = File(s, shape), kept(s, shape, arm), {(int(q["seed"]), int(q["t"])): q for q in rows(s, shape, arm)}
            for who, column in (("net", "level"), ("avg", "average")):
                for t in (300, 1000):
                    for run in (1, 2):
                        mine, theirs = g.nash_conv(x[who, run, t]), float(r[run, t][column])
                        worst, n = max(worst, abs(mine / theirs - 1)), n + 1
    print(f"{n} kept policies, network and averaged, from every arm and shape: NashConv off the trainer's by at most {worst:.1e} of itself")


def band(x, seed=7):
    """90%, 20,000 redrawings with other random numbers than the analysis"""
    x, r = np.array(x), np.random.RandomState(seed)
    m = np.sort(np.mean(r.choice(x, size=(20_000, len(x))), axis=1))
    return m[1000], m[18999]


def gather(draws):
    """{(prediction, measure): {draw: ln effect}} for P1 to P4"""
    raw, base = {}, {}
    for s in draws:
        for k in ALL:
            base[s, k] = late([(int(r["t"]), float(r["level"])) for r in csv.DictReader(open(f"{HOME}exact/{s}-{k[0]}-{k[1]}.csv"))])
            for arm in ("practice", "table", "games"):
                if arm == "games" and k == "53":
                    continue
                r = rows(s, k, arm)
                raw[s, k, arm] = statistics.mean(late([(int(q["t"]), float(q["level"])) for q in r if q["seed"] == run]) for run in "12")
    small = {q for q, v in base.items() if v < math.log(1e-6)}
    found = {}

    def pairs(tops, arm, lag):
        """Mean over the pairs (above, below) of a draw's ln ratio; without a draw's pair if one of its games has no lag"""
        out = {}
        for s in draws:
            x = [raw[s, a, arm] - raw[s, b, arm] - (base[s, a] - base[s, b] if lag else 0) for a, b in tops if not (lag and ((s, a) in small or (s, b) in small))]
            if x:
                out[s] = sum(x) / len(x)
        return out
    five, three = [("51", "31"), ("53", "33")], [("33", "31"), ("53", "51")]
    for lag in (True, False):
        m = "lag" if lag else "raw"
        found["P1", m], found["P2", m] = pairs(five, "practice", lag), pairs(three, "practice", lag)
        t = pairs(five, "table", lag)
        found["P3", m] = {s: v - t[s] for s, v in found["P1", m].items()}
        found["P4", m] = {s: raw[s, "31", "games"] - raw[s, "31", "practice"] for s in draws if not (lag and (s, "31") in small)}
    return found


def spreads():
    d, good = gather(seeds()[:5]), True
    for r in json.load(open(HOME + "go.json"))["spreads"]:
        x = list(d[r["prediction"], r["measure"]].values())
        sd = statistics.stdev(x)
        reach = math.exp(1.96 * sd / math.sqrt(DRAWS))
        same = round(sd, 3) == r["spread"] and round(reach, 3) == r["reach"] and (reach <= 1.5) == r["fine"] and len(x) == r["draws"]
        good &= same
        print(f"{'ok  ' if same else 'FAIL'} {r['prediction']} {r['measure']}: spread {sd:.3f}, chance reaches {reach:.3f}")
    print("the spreads agree" if good else "SOMETHING DIFFERS")


def verdicts():
    found, stored = gather(seeds()), json.load(open(RESULTS + "verdicts.json"))
    good = True
    for name, holds, against in (("P1", 1.5, 1.15), ("P2", 1.5, 1.15), ("P3", 1.3, 1.1), ("P4", 0.67, 0.87)):
        v = [math.exp(statistics.mean(found[name, m].values())) for m in ("lag", "raw")]
        w = [tuple(map(math.exp, band(list(found[name, m].values())))) for m in ("lag", "raw")]
        if name == "P4":
            word = "holds" if max(v) <= holds and max(h for _, h in w) < 1 else "against" if min(v) >= against and min(a for a, _ in w) > holds else "undecided"
        else:
            word = "holds" if min(v) >= holds and min(a for a, _ in w) > 1 else "against" if max(v) <= against and max(h for _, h in w) < holds else "undecided"
        old = stored[name]
        same = word == old["verdict"] and all(abs(a / b - 1) < 1e-9 for a, b in zip(v, old["values"])) and all(abs(math.log(a / b)) < 0.03 for x, y in zip(w, old["bands"]) for a, b in zip(x, y))
        good &= same
        print(f"{'ok  ' if same else 'FAIL'} {name}: lag {v[0]:.3f} ({w[0][0]:.2f} to {w[0][1]:.2f}), raw {v[1]:.3f} ({w[1][0]:.2f} to {w[1][1]:.2f}), {word}; stored {old['values'][0]:.3f}, {old['values'][1]:.3f}, {old['verdict']}")
    # hole factors, from the kept policies and the games' files
    hole, common = {}, {}
    for s in seeds():
        for k, arm, games in [("53", "plain", LARGE), ("53", "share", LARGE), ("53", "practice", LARGE), ("31", "games", EQUAL), ("51", "games", EQUAL), ("33", "games", EQUAL)]:
            g, x = File(s, k), kept(s, k, arm)
            seen = [g.visits(x["net", run, t], games) for run in (1, 2) for t in (800, 900, 1000)]
            rare = [statistics.median(v) < 1 for v in zip(*seen)]
            answer = exact_policy(s, k)
            f = []
            for run in (1, 2):
                p = x["net", run, 1000]
                q = [answer[j] if rare[j // g.A] else p[j] for j in range(len(p))]
                f.append(math.log(g.nash_conv(p) / g.nash_conv(q)))
            hole[s, k, arm] = f
    a, b = ([statistics.mean(hole[s, "53", arm]) for s in seeds()] for arm in ("plain", "share"))
    gone = 1 - statistics.mean(b) / statistics.mean(a)
    i = np.random.RandomState(8).randint(len(a), size=(20_000, len(a)))
    some = np.sort(1 - np.array(b)[i].sum(1) / np.array(a)[i].sum(1))
    low, high = some[1000], some[18999]
    mean = math.exp(statistics.mean(a))
    word = "no verdict" if mean < 1.65 else "holds" if gone >= 0.5 and low > 0 else "against" if gone <= 0.2 and high < 0.5 else "undecided"
    old = stored["P5"]
    same = word == old["verdict"] and abs(mean / old["plain"] - 1) < 1e-9 and abs(math.exp(statistics.mean(b)) / old["share"] - 1) < 1e-9 and abs(gone - old["gone"]) < 1e-9
    good &= same
    print(f"{'ok  ' if same else 'FAIL'} P5: plain's mean factor {mean:.4f}, share's {math.exp(statistics.mean(b)):.4f}, gone {gone:.3f} ({low:.2f} to {high:.2f}), {word}; stored {old['plain']:.4f}, {old['share']:.4f}, {old['gone']:.3f} ({old['band'][0]:.2f} to {old['band'][1]:.2f}), {old['verdict']}")
    for k in ALL:
        f = [v for s in seeds() for v in hole[s, k, "practice" if k == "53" else "games"]]
        common[k] = sum(v >= math.log(1.5) for v in f), len(f)
    same = {k: list(v) for k, v in common.items()} == stored["common"]
    good &= same
    print(f"{'ok  ' if same else 'FAIL'} runs with a hole factor of at least 1.5, by cards and raises: {common}; stored {stored['common']}")
    print("everything recounted agrees" if good else "SOMETHING DIFFERS")


def exact_policy(s, k):
    """The exact update's policy after pass 1,000, as t51_learn.py wrote it"""
    return np.fromfile(f"{HOME}exact/{s}-{k[0]}-{k[1]}.f64").tolist()


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("nash", "spreads", "verdicts"):
        sys.exit(__doc__)
    {"nash": nash, "spreads": spreads, "verdicts": verdicts}[sys.argv[1]]()
