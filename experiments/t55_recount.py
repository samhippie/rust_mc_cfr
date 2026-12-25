"""Topic 55, second count: hole factors, stage means and verdicts from the kept policies and the game files alone

    python experiments/t55_recount.py        compares with results/t55-verdicts.json and t55-scores.csv.gz; writes nothing

Shares no code with t55_tables.py, t55_learn.py or the lab: its own reading of the files, its own scorer and its own bands. It opens the trainer's readings (HOME/parts/*.csv) only for the course.

SCORER. Leaf by leaf: a player's best answer is built from the bottom of that player's own decision tree up, a plain walk over infosets with dictionaries of children. VISITS. The chance of every leaf is dealt to
the places on its way. SAFE. A place with a fold is safe if the leaves in which the call there was the caller's last move all pay the caller at least 0, and no place of the caller comes after that call.
BANDS. No random numbers: the mean of ten games drawn with replacement has only 92,378 different outcomes; all of them are listed with their probabilities, and the 5% and 95% points read off.
"""
import csv
import ctypes
import gzip
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << 16))
HOME, RESULTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t55"), Path(__file__).resolve().parents[1] / "results"
A, PLAYS = 3, 43 * 1160


class Tree:
    def __init__(self, seed):
        g = json.loads((HOME / f"games/signal_seed_{seed}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json").read_text())
        self.n, self.seat, self.legal = len(g["player"]), g["player"], g["legal"]
        self.p, self.pay = np.array(g["chance"]), np.array(g["value"])
        self.wide = self.pay.max() - self.pay.min()
        self.ways = [[leaf[s] for leaf in g["own"]] for s in (0, 1)]        # each leaf's own moves of one seat, first to last
        self.children, self.roots = {}, ([], [])
        for i, b in enumerate(g["before"]):
            self.children.setdefault(b, []).append(i) if b >= 0 else self.roots[self.seat[i]].append(i)
        deep, todo = [], self.roots[0] + self.roots[1]
        while todo:
            i = todo.pop()
            deep.append(i)
            todo += [j for a in self.legal[i] for j in self.children.get(i * A + a, [])]
        assert sorted(deep) == list(range(self.n))
        self.up = deep[::-1]                                                # every place after those that follow it
        long = max(len(w) for s in (0, 1) for w in self.ways[s])
        self.moves = [np.array([w + [self.n * A] * (long - len(w)) for w in self.ways[s]]) for s in (0, 1)]
        self.last = [np.array([w[-1] if w else -1 for w in self.ways[s]]) for s in (0, 1)]
        self.safe = np.zeros(self.n, bool)
        for i in range(self.n):
            call = i * A + 1
            if 0 in self.legal[i] and call not in self.children:
                ends = self.pay[self.last[self.seat[i]] == call] * (1 if self.seat[i] == 0 else -1)
                self.safe[i] = len(ends) > 0 and ends.min() >= 0

    def chances(self, q):
        flat = np.concatenate([q.reshape(-1), [1.0]])
        return [np.prod(flat[m], axis=1) for m in self.moves]

    def error(self, q):
        """What both players could gain together by a best answer, over the payoff range"""
        reach, gain = self.chances(q), 0.0
        for s in (0, 1):
            worth = (1 if s == 0 else -1) * self.pay * self.p * reach[1 - s]
            at = np.bincount(self.last[s] + 1, worth, self.n * A + 1)       # 0: leaves without a move of this seat
            best = [0.0] * self.n
            at_list = at.tolist()
            for i in self.up:
                if self.seat[i] == s:
                    best[i] = max(at_list[i * A + a + 1] + sum(best[j] for j in self.children.get(i * A + a, ())) for a in self.legal[i])
            gain += at_list[0] + sum(best[i] for i in self.roots[s])
        return gain / self.wide

    def visits(self, q):
        a, b = self.chances(q)
        w = self.p * a * b
        out = np.zeros(self.n + 1)
        for m in self.moves:
            for column in m.T:
                out += np.bincount(column // A, w, self.n + 1)
        return PLAYS * out[:-1]


def kept(stem, n):
    m = json.loads(Path(f"{stem}.json").read_text())
    x = np.frombuffer(Path(f"{stem}.f64").read_bytes()).reshape(len(m["index"]), n, A)
    return {tuple(k): q for k, q in zip(m["index"], x)}


def middle(values):
    v = sorted(values)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


# ---------------------------------------------------------------- bands without random numbers


def outcomes(n):
    """All ways to draw n games with replacement: how often each is drawn, and the chance of that"""
    rows, f = [], [math.factorial(k) for k in range(n + 1)]
    for bars in itertools.combinations(range(2 * n - 1), n - 1):
        cut = (-1, *bars, 2 * n - 1)
        rows.append([cut[k + 1] - cut[k] - 1 for k in range(n)])
    rows = np.array(rows, float)
    chance = f[n] / np.prod(np.array(f, float)[rows.astype(int)], axis=1) / float(n) ** n
    assert abs(chance.sum() - 1) < 1e-9
    return rows / n, chance


def points(values, chance):
    order = np.argsort(values)
    c = np.cumsum(chance[order])
    return [float(values[order][np.searchsorted(c, q)]) for q in (0.05, 0.95)]


def main():
    began, stored = time.time(), json.loads((RESULTS / "t55-verdicts.json").read_text())
    said, arms = stored["verdicts"], sorted(k for k in stored["arms"] if k != "by_pass")
    rows = [r for r in csv.DictReader(open(RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    seeds = [int(r["seed"]) for r in rows]
    assert len(seeds) == 10 and [int(r["place"]) for r in rows] == sorted(int(r["place"]) for r in rows)
    old = {(r["game"], r["arm"], r["who"], r["seed"], r["t"]): r for r in csv.DictReader(gzip.open(RESULTS / "t55-scores.csv.gz", "rt"))}
    mine, worst, places, opened = {}, 0.0, 0, {a: 0 for a in arms}
    for s in seeds:
        g = Tree(s)
        right = np.frombuffer((HOME / f"exact/{s}.f64").read_bytes()).reshape(g.n, A)
        for a in arms:
            q = kept(HOME / f"parts/{s}-{a}", g.n)
            seen = [g.visits(q["net", r, t]) for r in (1, 2) for t in (800, 900, 1000)]
            rare = np.array([middle(v) < 1 for v in zip(*seen)])
            m = rare & g.safe
            for r in (1, 2):
                hole = {}
                for t in (460, 480, 500, 900, 960, 980, 1000):
                    x = q["net", r, t]
                    y = np.where(rare[:, None], right, x)
                    z = x.copy()
                    z[m, 0] = 0
                    z[m] /= z[m].sum(1, keepdims=True)
                    e = [g.error(k) for k in (x, y, z)]
                    b = old[str(s), a, "net", str(r), str(t)]
                    worst = max(worst, *(abs(u / float(b[k]) - 1) for u, k in zip(e, ("as_is", "exact", "nofold"))))
                    places += [int(rare.sum()), int(g.safe.sum()), int(m.sum())] != [int(b[k]) for k in ("rare", "safe", "safe_rare")]
                    mine[s, a, r, t] = e
                    hole[t] = e[0] / e[1]
                opened[a] += hole[900] >= 1.5 and hole[1000] >= 1.5
    print(f"{len(mine)} policies scored again ({time.time() - began:.0f} s): errors, with exact play and without folds, off by at most {worst:.0e}; {places} with other places")

    draws, chance = outcomes(10)
    ln = lambda a: np.array([sum(math.log(mine[s, a, r, 1000][0] / mine[s, a, r, 1000][1]) for r in (1, 2)) / 2 for s in seeds])          # noqa: E731
    level = lambda a, ts, k=0: np.array([sum(math.log(sum(mine[s, a, r, t][k] for t in ts) / 3) for r in (1, 2)) / 2 for s in seeds])     # noqa: E731
    ok = [worst < 1e-9, places == 0, opened == {a: stored["arms"][a]["open_both"] for a in arms}]

    def compare(name, value, two, verdict):
        x = said[name]
        same = abs(value / x["value"] - 1) < 1e-9 and verdict == x["verdict"]
        near = max(abs(u - v) for u, v in zip(two, x["band"]))
        ok.append(same and near < 0.05 * max(1, abs(x["band"][1])))
        print(f"{name}: {value:.4f} ({two[0]:.3f} to {two[1]:.3f}), {verdict}; stored {x['value']:.4f} ({x['band'][0]:.3f} to {x['band'][1]:.3f}), {x['verdict']}: {'agrees' if ok[-1] else 'DIFFERS'}")
    h = {a: ln(a) for a in arms}
    f = math.exp(h["a"].mean())
    compare("P1", f, [math.exp(v) for v in points(draws @ h["a"], chance)], "holds" if f >= 1.5 else "against" if f <= 1.2 else "between")
    if "P2" in said:
        gone, two = 1 - h["b"].mean() / h["c"].mean(), points(1 - (draws @ h["b"]) / (draws @ h["c"]), chance)
        word = "no verdict" if math.exp(h["c"].mean()) < 1.65 else "holds" if gone >= 0.5 and two[0] > 0 else "against" if gone <= 0.2 and two[1] < 0.5 else "between"
        compare("P2", gone, two, word)
    for name, a in (("P3", "d"), ("P4", "e")):
        if name in said:
            for ts in ((960, 980, 1000), (460, 480, 500)):
                x = level(a, ts) - level("a", ts)
                v, two = math.exp(x.mean()), [math.exp(u) for u in points(draws @ x, chance)]
                word = "holds" if v <= 0.67 and two[1] < 1 else "against" if v >= 0.87 and two[0] > 0.67 else "between"
                if ts[-1] == 1000:
                    compare(name, v, two, word)
                else:
                    ok.append(abs(v / said[name]["first"][0] - 1) < 1e-9 and word == said[name]["verdict_first"])
                    print(f"  first stage: {v:.4f} ({two[0]:.3f} to {two[1]:.3f}), {word}: {'agrees' if ok[-1] else 'DIFFERS'}")
    for a in arms:
        x = stored["arms"][a]
        pairs = [(math.exp(h[a].mean()), x["hole"][0])] + [(math.exp(level(a, ts, k).mean()), x[w][n]) for k, w in ((0, "stage"), (2, "nofold")) for n, ts in (("1", (460, 480, 500)), ("2", (960, 980, 1000)))]
        # runs that end high, from the trainer's readings
        high = 0
        for s in seeds:
            lines = [r.split(",") for r in (HOME / f"parts/{s}-{a}.csv").read_text().splitlines()]
            c = {k: lines[0].index(k) for k in ("seed", "t", "level")}
            for r in (1, 2):
                y = [v for _, v in sorted((int(z[c["t"]]), float(z[c["level"]])) for z in lines[1:] if z[c["seed"]] == str(r))]
                best = min(sum(y[k:k + 3]) / 3 for k in range(len(y) - 2))
                high += sum(mine[s, a, r, t][0] for t in (960, 980, 1000)) / 3 > 1.5 * best
        ok.append(all(abs(u / v - 1) < 1e-9 for u, v in pairs) and high == x["ends_high"])
        print(f"arm {a}: hole factor {pairs[0][0]:.3f}, stages {pairs[1][0]:.4f} and {pairs[2][0]:.4f}, without folds {pairs[3][0]:.4f} and {pairs[4][0]:.4f}, {opened[a]} runs open at 900 and 1,000, {high} end high: {'agrees' if ok[-1] else 'DIFFERS'}")
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(ok)} of {len(ok)} comparisons agree; {time.process_time():.0f} core-seconds")
    (HOME / "cpu" / f"{int(began)}-recount.json").write_text(json.dumps(dict(what="recount", cpu=time.process_time())))
    return all(ok)


if __name__ == "__main__":
    sys.exit(not main())
