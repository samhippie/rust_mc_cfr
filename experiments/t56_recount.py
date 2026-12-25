"""Topic 56, step 1, counted a second time: from the kept policies, with a NashConv of its own. Imports nothing of the lab and shares no code with t56_tables.py

    python experiments/t56_recount.py test        its NashConv against the trainer's readings on the timing runs; prints only the largest difference
    python experiments/t56_recount.py             results/t56-recount.csv: every number beside the one in results/t56-verdicts.json

NASHCONV. A leaf counts with chance's probability times the product of the opponent's own answers on the way, read off the leaf's list. The best answer is worked out place by place, a place before the
place that leads to it. BAND. Not drawn: all 35 x 35 ways to draw four of four games twice over, each with its probability, and the points where 5% and 95% of the probability are reached.
"""

import csv
import ctypes
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

HOME, RESULTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t56"), Path(__file__).resolve().parent.parent / "results"
#          pull passes rate share, 1 for the higher value
DESIGN = {1: (0, 0, 0, 0), 2: (1, 0, 0, 1), 3: (0, 1, 0, 1), 4: (1, 1, 0, 0), 5: (0, 0, 1, 1), 6: (1, 0, 1, 0), 7: (0, 1, 1, 0), 8: (1, 1, 1, 1)}
ALIKE = [{"duel:seed=3035", "duel:seed=8941"}, {"duel:seed=7036", "duel:seed=1938"}, {"signal:seed=9566", "signal:seed=1934"}]       # amendment 16


class Scorer:
    def __init__(self, path):
        g = json.loads(Path(path).read_text())
        self.name, self.kinds, self.legal, self.leads = g["game"], g["actions"], g["legal"], g["before"]
        self.chance, self.pay, places = np.array(g["chance"]), np.array(g["value"]), len(self.legal)
        self.range = self.pay.max() - self.pay.min()
        longest = max(len(o) for both in g["own"] for o in both)
        blank = places * self.kinds                                         # answers with probability 1
        self.way = [np.array([both[p] + [blank] * (longest - len(both[p])) for both in g["own"]]) for p in (0, 1)]
        self.end = [np.array([both[p][-1] if both[p] else blank for both in g["own"]]) for p in (0, 1)]
        self.behind = defaultdict(list)                                     # places by the answer that leads to them; -1 none
        for i, s in enumerate(self.leads):
            self.behind[g["player"][i], s].append(i)

    def best(self, p, answers):
        """What the best answer to these answers earns player p"""
        weight = self.chance * np.append(answers.ravel(), 1.0)[self.way[1 - p]].prod(axis=1)
        earned = np.bincount(self.end[p], weights=weight * (self.pay if p == 0 else -self.pay), minlength=len(self.legal) * self.kinds + 1).tolist()

        def at(i):
            return max(earned[i * self.kinds + a] + sum(at(j) for j in self.behind.get((p, i * self.kinds + a), ())) for a in self.legal[i])
        return earned[-1] + sum(at(i) for i in self.behind.get((p, -1), ()))

    def error(self, answers):
        return (self.best(0, answers) + self.best(1, answers)) / self.range


def kept(stem):
    m = json.loads(Path(f"{stem}.json").read_text())
    x = np.fromfile(f"{stem}.f64").reshape(len(m["index"]), m["infosets"], m["actions"])
    return m, {tuple(k): q for k, q in zip(m["index"], x)}


def test():
    worst, n = 0.0, 0
    for f in sorted((HOME / "timing/150").glob("*.csv")):
        read = {(r["what"], int(r["seed"]), int(r["t"])): float(r["value"]) for r in csv.DictReader(open(f))}
        m, d = kept(f.with_suffix(""))
        s = Scorer(HOME / "games" / (f.stem.rsplit("-r", 1)[0] + ".json"))
        assert s.name == m["game"]
        for k, q in d.items():
            worst, n = max(worst, abs(s.error(q) / read[k] - 1)), n + 1
        even = np.array([[(a in legal) / len(legal) for a in range(s.kinds)] for legal in s.legal])
        worst = max(worst, abs(s.error(even) / read["uniform", 1, 0] - 1))
    print(f"{n} kept policies and uniform play in {len(list((HOME / 'timing/150').glob('*.csv')))} runs: the largest relative difference is {worst:.1e}")
    assert worst < 1e-9


# ---------------------------------------------------------------- the counting


def plus(x):
    return 1 if x > 0 else -1 if x < 0 else 0


class Counted:
    """err[game][recipe] = (seed 1, seed 2)"""

    def __init__(self, err, family):
        self.err, self.family, self.games = err, family, list(err)
        self.pairs = list(itertools.combinations(range(1, 9), 2))
        self.gap = {g: {p: sum(math.log(err[g][p[0]][s]) - math.log(err[g][p[1]][s]) for s in (0, 1)) / 2 for p in self.pairs} for g in err}
        self.clear = {g: [p for p in self.pairs if self.is_clear(g, p)] for g in err}

    def is_clear(self, g, p):
        a, b = (self.err[g][p[0]][s] / self.err[g][p[1]][s] for s in (0, 1))
        return (a > 1) == (b > 1) and a != 1 != b and max(a * b, 1 / (a * b)) >= 1.25 ** 2

    def share_of(self, g, bag, pairs=None):
        """bag: {other game: how often}. Share of right pairs of g"""
        pairs = self.clear[g] if pairs is None else pairs
        if not pairs:
            return None
        score = 0
        for p in pairs:
            guess = plus(math.fsum(n * self.gap[h][p] for h, n in bag.items()))
            score += 1 if guess == plus(self.gap[g][p]) else 0.5 if guess == 0 else 0
        return Fraction(score) / len(pairs)

    def from_others(self, games=None):
        games = games or self.games
        return self.average([self.share_of(g, {h: 1 for h in games if h != g}) for g in games])

    @staticmethod
    def related(g, h):
        return g == h or any({g, h} <= twins for twins in ALIKE)

    def from_strangers(self):
        """Predicted only from games of other shapes"""
        return self.average([self.share_of(g, {h: 1 for h in self.games if not self.related(g, h)}) for g in self.games])

    @staticmethod
    def average(x):
        x = [y for y in x if y is not None]
        return sum(x) / len(x)

    def by_size(self, k):
        out = []
        for g in self.games:
            if self.clear[g]:
                sets = list(itertools.combinations([h for h in self.games if h != g], k))
                out.append(sum(self.share_of(g, dict.fromkeys(s, 1)) for s in sets) / len(sets))
        return self.average(out)

    def ceiling(self, other_seed=True):
        out = []
        for g in self.games:
            n = right = 0
            for a, b in self.pairs:
                for s in (0, 1):
                    r = self.err[g][a][s] / self.err[g][b][s]
                    if max(r, 1 / r) >= 1.25:
                        n += 1
                        guess = self.err[g][a][1 - s] - self.err[g][b][1 - s] if other_seed else math.fsum(self.gap[h][a, b] for h in self.games if h != g)
                        right += plus(guess) == plus(r - 1)
            out.append(Fraction(right, n) if n else None)
        return self.average(out)

    def draws(self):
        """Every way to draw the games, each family from itself: (how often each game, probability)"""
        sides = []
        for f in dict.fromkeys(self.family.values()):
            mine, ways = [g for g in self.games if self.family[g] == f], Counter()
            for c in itertools.product(mine, repeat=len(mine)):
                ways[tuple(sorted(Counter(c).items()))] += 1
            sides.append([(dict(k), Fraction(n, len(mine) ** len(mine))) for k, n in ways.items()])
        for x in itertools.product(*sides):
            yield {g: n for d, _ in x for g, n in d.items()}, math.prod(w for _, w in x)

    def band(self, strangers=False):
        points = []
        for bag, w in self.draws():
            parts = [(self.share_of(g, {h: n for h, n in bag.items() if h != g and not (strangers and self.related(g, h))}), k) for g, k in bag.items()]
            parts = [(x, k) for x, k in parts if x is not None]
            if parts:
                points.append((sum(x * k for x, k in parts) / sum(k for _, k in parts), w))
        points.sort()
        total, so_far, out = sum(w for _, w in points), 0, []
        for x, w in points:
            so_far += w
            if len(out) == 0 and so_far >= total * Fraction(5, 100) or len(out) == 1 and so_far >= total * Fraction(95, 100):
                out.append(x)
        return out, len(points)

    def switch(self, k):
        e = {}
        for g in self.games:
            sides = [[math.log(x) for r in DESIGN if DESIGN[r][k] == v for x in self.err[g][r]] for v in (0, 1)]
            e[g] = math.fsum(sides[1]) / 8 - math.fsum(sides[0]) / 8
        fits = sum(plus(math.fsum(x for h, x in e.items() if h != g)) == plus(e[g]) for g in e)
        return fits, math.exp(math.fsum(e.values()) / len(e))


def main():
    t = list(csv.DictReader(open(RESULTS / "t56-games.csv")))
    family, err, worst = {r["game"]: r["family"] for r in t}, {}, 0.0
    for g in family:
        stem = g.replace(":", "_").replace("=", "_")
        s = Scorer(HOME / "games" / f"{stem}.json")
        assert s.name == g
        for r in DESIGN:
            m, d = kept(HOME / "parts" / f"{stem}-r{r}")
            pull, passes, rate, share = (v[h] for v, h in zip(((0.1, 0.4), (1, 4), (0.001, 0.003), (0, 0.05)), DESIGN[r]))
            assert m["game"] == g and m["settings"] == f"pull:{pull},passes:{passes},rate:{rate},share:{share}", m["settings"]
            read = {(x["what"], int(x["seed"]), int(x["t"])): float(x["value"]) for x in csv.DictReader(open(HOME / "parts" / f"{stem}-r{r}.csv"))}
            for name, who, at in (("decides", "last", 800), ("early", "last", 200), ("averaged", "avg", 800)):
                e = tuple(s.error(d[who, k, at]) for k in (1, 2))
                worst = max(worst, *(abs(x / read[who, k, at] - 1) for x, k in zip(e, (1, 2))))
                err.setdefault(name, {}).setdefault(g, {})[r] = e
    print(f"NashConv of {3 * 2 * 8 * len(family)} kept policies against the trainer's: the largest relative difference is {worst:.1e}")
    said, rows = json.loads((RESULTS / "t56-verdicts.json").read_text()), []
    for name in err:
        c, v = Counted(err[name], family), said[name]
        put = lambda what, here, there: rows.append((name, what, float(here), float(there)))
        x = c.from_others()
        put("share", x, v["share"])
        for k in (1, 2, 4, 7):
            put(f"from {k} other games", c.by_size(k), v["curve"][str(k)])
        far = c.from_strangers()
        put("only from other shapes", far, v["other_shapes"]["share"])
        put("ceiling", c.ceiling(), v["ceiling"])
        put("same pairs from other games", c.ceiling(False), v["same_pairs"])
        for f in dict.fromkeys(family.values()):
            put(f"{f} alone", c.from_others([g for g in family if family[g] == f]), v["families"][f]["own"])
        for g, a in zip(c.games, v["games"]):
            put(f"counting pairs of {g}", len(c.clear[g]), a["counting"])
        for k, w in enumerate(("pull", "passes", "rate", "share")):
            fits, effect = c.switch(k)
            assert v["switches"][k]["switch"] == w
            put(f"switch {w}: games that fit", fits, v["switches"][k]["right"])
            put(f"switch {w}: effect", effect, v["switches"][k]["effect"])
        off = max(abs(a - b) for n, _, a, b in rows if n == name)
        b, n = c.band()
        put("band, 5%", b[0], v["band"][0])
        put("band, 95%", b[1], v["band"][1])
        w, _ = c.band(True)
        put("only from other shapes: band, 5%", w[0], v["other_shapes"]["band"][0])
        put("only from other shapes: band, 95%", w[1], v["other_shapes"]["band"][1])
        verdict, beside = ("step 2" if y >= Fraction(3, 4) else "stop" for y in (x, far))
        assert (verdict != beside) == v["other_side"]
        print(f"{name}: share {float(x):.4f} ({x}), {verdict} ({'the same verdict' if verdict == v['verdict'] else 'ANOTHER VERDICT'}); exact band from {n} ways to draw {float(b[0]):.3f} to {float(b[1]):.3f}, drawn {v['band'][0]:.3f} to {v['band'][1]:.3f}; "
              f"only from other shapes {float(far):.4f}, {beside}, band {float(w[0]):.3f} to {float(w[1]):.3f}, drawn {v['other_shapes']['band'][0]:.3f} to {v['other_shapes']['band'][1]:.3f}; everything but the bands differs by at most {off:.0e}")
    with open(RESULTS / "t56-recount.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("errors", "what", "recounted", "in_the_tables"))
        w.writerows(rows)


if __name__ == "__main__":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << int(os.environ.get("T56_CORES", "22").split(",")[0])))
    test() if sys.argv[1:] == ["test"] else main()
