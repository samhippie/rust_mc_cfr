"""Topic 51, exploring: the holes of small networks are folded hands that can't lose

    python experiments/t51_unbeatable.py      -> results/t51b-unbeatable.csv, and a summary

No training. Reads kept policies: topic 51's largest shape (five cards, three raises; first version without, second with replacement) and topic 46's four hole games.
Own scorer and own reading of the game files (numpy only, none of the lab's code), so its hole factors also check the drivers' (t51_learn.py, t46_learn.py).

UNBEATABLE: in the last round, a hand that wins or ties against every hand the other player can hold, by the showdowns in the game's own leaves (nobody folded).
RARE: median of the visits a pass under 1, over the runs of the arm and passes 800, 900 and 1,000, as in topics 46 and 51.
HOLE FACTOR: NashConv after pass 1,000 over NashConv with exact play (the exact update after pass 1,000) at the rare places.
NEVER FOLDED: the same, but at the rare places with an unbeatable hand only the fold is taken out and the other actions are scaled up. Nothing exact is put in.
"""
import collections
import csv
import ctypes
import glob
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
F = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
RANKS = {"25286": 5, "85726": 5, "45055": 5, "39293": 4}                    # topic 46's games: two rounds, one suit, no replacement (t29_views' first line)


class Game:
    def __init__(self, path):
        g = json.load(open(path))
        self.A, self.n, self.player, self.before, self.legal = g["actions"], len(g["player"]), np.array(g["player"]), g["before"], g["legal"]
        self.chance, self.value, self.x = np.array(g["chance"]), np.array(g["value"]), np.array(g["inputs"])
        depth = [0] * self.n
        for i in range(self.n):
            b = self.before[i]
            while b >= 0:
                depth[i], b = depth[i] + 1, self.before[b // self.A]
        self.order, k = sorted(range(self.n), key=lambda i: -depth[i]), max(len(o) for l in g["own"] for o in l)
        self.slots = [np.array([l[p] + [self.n * self.A] * (k - len(l[p])) for l in g["own"]]) for p in (0, 1)]
        self.end = [np.array([l[p][-1] if l[p] else -1 for l in g["own"]]) for p in (0, 1)]

    def reach(self, q):
        flat = np.append(q.ravel(), 1.0)
        return [flat[s].prod(1) for s in self.slots]

    def nash_conv(self, q):
        """Over the payoff range"""
        r, total = self.reach(q), 0.0
        for p in (0, 1):
            v = [0.0] * (self.n * self.A)
            for e, x in zip(self.end[p], (1 - 2 * p) * self.value * self.chance * r[1 - p]):
                if e < 0:
                    total += x
                else:
                    v[e] += x
            for i in self.order:
                if self.player[i] == p:
                    best = max(v[i * self.A + a] for a in self.legal[i])
                    if self.before[i] < 0:
                        total += best
                    else:
                        v[self.before[i]] += best
        return total / (self.value.max() - self.value.min())

    def visits(self, q, games):
        r, out = self.reach(q), np.zeros(self.n)
        for s in self.slots:
            for c in s.T:
                ok = c < self.n * self.A
                np.add.at(out, c[ok] // self.A, (self.chance * r[0] * r[1])[ok])
        return games * out

    def unbeatable(self, ranks):
        """Two rounds, one public card. Columns: the player, the round (2), the own rank, the public rank, the moves"""
        x, A = self.x, self.A
        own, public = x[:, 3:3 + ranks].argmax(1), np.where(x[:, 2] == 1, x[:, 3 + ranks:3 + 2 * ranks].argmax(1), -1)
        win, worst = {}, np.full(self.n, -1.0)
        for l, (i, j) in enumerate(zip(*self.end)):
            if i < 0 or j < 0 or i % A == 0 or j % A == 0 or min(public[i // A], public[j // A]) < 0:
                continue                                                    # action 0 is the fold: no showdown
            k, s = (own[i // A], own[j // A], public[i // A]), np.sign(self.value[l])
            assert win.setdefault(k, s) == s
        for i in np.nonzero(public >= 0)[0]:
            p = self.player[i]
            worst[i] = min((1 - 2 * p) * s for (a, b, c), s in win.items() if c == public[i] and (a, b)[p] == own[i])
        return (worst >= 0) & np.array([0 in l for l in self.legal])


def look(g, ranks, runs, last, exact, games):
    """runs: (seed, pass) -> policy"""
    rare = np.median([g.visits(q, games) for (s, t), q in runs.items() if t in (800, 900, 1000)], 0) < 1
    sure = g.unbeatable(ranks)
    m, rows = sure & rare, []
    for s in last:
        q = runs[s, 1000]
        h = q.copy()
        h[m, 1:] = q[m, 1:] / np.maximum(q[m, 1:].sum(1, keepdims=True), 1e-12)
        h[m, 0] = 0
        a = g.nash_conv(q)
        rows.append(dict(seed=s, places=g.n, rare=int(rare.sum()), unbeatable=int(sure.sum()), unbeatable_and_rare=int(m.sum()), nash_conv=a, hole_factor=a / g.nash_conv(np.where(rare[:, None], exact, q)),
                         never_folded=a / g.nash_conv(h), folds_rare=q[m, 0].mean() if m.any() else 0.0, folds_most=q[m, 0].max() if m.any() else 0.0, folds_common=q[sure & ~rare, 0].mean()))
    return rows


def main():
    rows = []
    for form, root, equal in (("without replacement", F / "t51", 49880), ("with replacement", F / "t51/v2", 61920)):
        for arm in ("practice", "plain", "share"):
            for f in sorted((root / "parts").glob(f"*-5-3-{arm}.json")):
                draw = f.stem.split("-")[0]
                g, o = Game(glob.glob(str(root / "games" / f"signal_seed_{draw}_ranks_5_cap_3_*.json"))[0]), json.load(open(f))
                order = next(v for v in o.values() if isinstance(v, list) and v and isinstance(v[0], list))
                p = np.fromfile(f.with_suffix(".f64")).reshape(len(order), g.n, g.A)
                runs = {(s, t): q for (who, s, t), q in zip(order, p) if who == "net"}
                rows += [dict(topic=51, form=form, arm=arm, draw=draw) | r for r in look(g, 5, runs, (1, 2), np.fromfile(root / "exact" / f"{draw}-5-3.f64").reshape(g.n, g.A), equal)]
    for draw, ranks in RANKS.items():
        g, P = Game(F / f"t45/games/signal_seed_{draw}.json"), collections.defaultdict(lambda: np.zeros((g.n, g.A)))
        with gzip.open(F / f"t46/stage1/A/signal_seed_{draw}-policies.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                P[r["variant"], int(r["seed"]), int(r["t"])][int(r["infoset"])] = [float(r[c] or 0) for c in ("p0", "p1", "p2")][:g.A]
        runs = {(s, t): q for (v, s, t), q in P.items() if v == "net"}
        rows += [dict(topic=46, form="without replacement", arm=f"game {draw}", draw=draw) | r for r in look(g, ranks, runs, (1, 2, 3, 4), P["exact", 0, 1000], 50000)]
    out = Path(__file__).resolve().parents[1] / "results/t51b-unbeatable.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    geo = lambda x: math.exp(np.mean(np.log(x)))
    for key in dict.fromkeys((r["topic"], r["form"], r["arm"]) for r in rows):
        x = [r for r in rows if (r["topic"], r["form"], r["arm"]) == key]
        col = lambda c: np.array([r[c] for r in x], float)
        print(*key, f"| runs {len(x)}, hole factor {geo(col('hole_factor')):.2f}, never folded {geo(col('never_folded')):.2f} | unbeatable {col('unbeatable').mean():.0f}, rare {col('unbeatable_and_rare').mean():.0f} | "
              f"folds there {col('folds_rare').mean():.3f}, most {col('folds_most').max():.2f}, at the common ones {col('folds_common').mean():.5f}")


main()
