"""T50, seen afterwards: nothing here had a line.

    th50_after.py strengths     from the stored numbers: the power of 1 / (weakest strength)^2 between M = 10 and 100, next to that of the passes
    th50_after.py larger        M = 1,000 on the first 20 draws: UC in stash 1, stash 2 and corner
    th50_after.py larger-half   M = 1,000, half prediction, on the first 10 draws of stash 1 and of free, at most 1,000,000 passes
    th50_after.py landing       from the stored numbers: runs whose strongest rotation is above its edge after 600 passes (the second wait) apart from the others
    th50_after.py eased         split and eased start at M = 10, 100 and 1,000, the first 10 draws of all four cells, at most 10,000 passes
    th50_after.py caches        caches worth 1, W, W^2 with one look: which start helps where the seeker's look at the dear cache is rare, too
"""
import sys
import time

import pandas as pd

import th50_run as R
from th50_games import *
from th50_test import HALF, drawn


def median(v, f="{:.2f}"):
    from scipy.stats import binom
    v = np.sort(np.asarray(v, float))
    n, k = len(v), 0
    while binom.cdf(k, n, 0.5) <= 0.025:
        k += 1
    return "{} [{}, {}] n = {}".format(*(f.format(x) for x in (np.median(v), v[k - 1], v[n - k])), n)


def strengths():
    for b, m in (("stash", 1), ("free", 0), ("stash", 2), ("corner", 3)):
        d = pd.concat([pd.read_csv(f"{R.HOME}/test-{b}-{k}-own.csv") for k in range(4)])
        w = d[(d["m"] == m) & (d["how"] == "chosen")].pivot_table(index="seed", columns="M", values=["top", "low"], aggfunc="first")
        print(b, m, "| power of 1 / weakest strength^2 from M = 10 to 100:", median(2 * np.log10(w["low"][10] / w["low"][100])), "| strongest at M = 100:", median(w["top"][100]))


def larger(half=False):
    for b, ms, rules in (("stash", (1,), ("HALF",)), ("free", (0,), ("HALF",))) if half else (("stash", (1, 2), ("UC",)), ("corner", (3,), ("UC",))):
        games = [(s, m, k, p) for part in ((0,) if half else (0, 1)) for s, m, k, p in drawn("test", b, part) if m in ms]
        todo = {(s, m): twin(*dear(k, p, 1000), "chosen") for s, m, k, p in games}
        old = pd.concat([pd.read_csv(f"{R.HOME}/test-{b}-{k}-run.csv") for k in ((0,) if half else (0, 1))])
        for rule in rules:
            v = {r["key"]: r[1e-6] for r in R.solve(todo, {rule: R.RULES[rule]}, 1000000, dict.fromkeys(todo, 1.0))}
            for m in ms:
                o = old[(old["rule"] == rule) & (old["m"] == m) & (old["how"] == "chosen") & (old["M"] == 100)].set_index("seed")["passes"]
                x = np.array([v[s, m] for s in o.index])
                print(b, m, rule, "| power from M = 100 to 1,000:", median(np.log10(x / o.to_numpy())), "| median passes", np.median(o), np.median(x), "| not done", int(np.isinf(x).sum()), flush=True)


def eased():
    for b, m in (("stash", 1), ("free", 0), ("stash", 2), ("corner", 3)):
        v = np.array([[R.eased(twin(*dear(k, p, M), "split"), dear(k, p, M)[0], HALF, 10000, 1.0) for M in (10, 100, 1000)] for s, i, k, p in drawn("test", b, 0) if i == m])
        print(b, m, "| median passes at M = 10, 100, 1,000:", np.median(v, 0), "| power from 100 to 1,000:", median(np.log10(v[:, 2] / v[:, 1])), "| not done", np.isinf(v).sum(0), flush=True)


def landing():
    for b, m in (("stash", 1), ("free", 0), ("stash", 2), ("corner", 3)):
        d = pd.concat([pd.read_csv(f"{R.HOME}/test-{b}-{k}-own.csv") for k in range(4)])
        r = pd.concat([pd.read_csv(f"{R.HOME}/test-{b}-{k}-{x}.csv") for k in range(4) for x in (("run", "long") if b == "stash" else ("run",))])
        r = r[(r["rule"] == "HALF") & (r["how"] == "chosen") & (r["m"] == m)].pivot_table(index="seed", columns="M", values="passes", aggfunc="first")
        w = d[(d["m"] == m) & (d["how"] == "chosen") & (d["M"] == 100)].set_index("seed").reindex(r.index)
        power, above = np.log10(r[100] / r[10]), w["top"] > 1.02
        print(b, m, "| above the edge:", int(above.sum()), "of", len(above), "| power there", median(power[above]), "| the others", median(power[~above]),
              "| passes x strength^2 at M = 100:", *(round(float(np.median((r[100] * w["low"]**2)[x])), 1) for x in (above, ~above)))


def caches():
    """player p's choice among the places, written as a ladder: the dearest or not, the next one or not, ..."""
    for W in (3, 10, 30):
        worth = np.array([W * W, W, 1.0])
        place = lambda i, j: G.End(-worth[i] if i == j else 0.0)

        def ladder(who, name, kid, split):
            if not split:
                return G.Decision(who, name, {j: kid(j) for j in range(3)})
            return G.Decision(who, (name, 0), {0: kid(0), 1: G.Decision(who, (name, 1), {1: kid(1), 2: kid(2)})})
        row = []
        for what, split, power in (("as it is", (0, 0), None), ("hider split, sum D^2", (1, 0), (2, 0)), ("hider split, sum D", (1, 0), (1, 0)), ("both split, sums D", (1, 1), (1, 1)), ("both split, no start", (1, 1), None)):
            g = G.Game.from_tree(ladder(0, "hide", lambda i: ladder(1, "look", lambda j: place(i, j), split[1]), split[0]))
            sigma, sums = g.uniform(), [np.zeros(side.m) for side in g.side]
            if power:
                for p, side in enumerate(g.side):
                    if split[p]:
                        for k, key in enumerate(side.keys):                   # D = W at both steps, the others' payoffs reach W or 1
                            i = side.start[k]
                            sigma[p][i], sigma[p][i + 1] = 1 / W, 1 - 1 / W
                            sums[p][k] = W ** power[p] * (W if key[1] == 0 else 1)
            hit = []

            def look(t, z):
                if t % 5 == 0 and min(z.errors()) <= 1e-6 * W * W:
                    hit.append(t)
                    return True
            G.run(g, HALF, 20000, look, start=G.State(g, HALF, sigma, sums) if power else None)
            row.append(f"{what}: {hit[0] if hit else 'over 20,000'}")
        print(f"caches 1, {W}, {W * W}. Passes, half prediction |", " | ".join(row), flush=True)


t0 = time.time()
dict(strengths=strengths, larger=larger, caches=caches, landing=landing, eased=eased, **{"larger-half": lambda: larger(True)})[sys.argv[1]]()
print(f"{time.time() - t0:.1f} s")
