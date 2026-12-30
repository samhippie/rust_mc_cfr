"""T50, the test. Each step writes one file per part and skips parts that are there, so everything can go on after a stop.

    th50_test.py draw  SET BUILDER PART     draws the games of a part (ten seeds) and writes the forecasts: counts, spread with the sums of ONE pass. No run
    th50_test.py run   SET BUILDER PART     the lab's rules on them: passes until the error is at most 1e-6 for good
    th50_test.py long  SET stash PART       the slowest cell alone: half prediction, m = 2, chosen, M = 100
    th50_test.py full  SET BUILDER PART     full prediction, M = 10 and 100, parts 0 and 1 of stash only
    th50_test.py ease  SET BUILDER PART     split and eased start (toolkit), the first 24 draws
    th50_test.py own   SET BUILDER PART     strengths with each run's own sums after 600 passes of half prediction
SET: test (seeds from 1,000,000) or trial (from 1,009,000). BUILDER: stash (m = 0, 1, 2, 3), free (bet at ordinary shares, m = 0), corner (bet, m = 3)
"""
import dataclasses
import pickle
import sys
import time

import pandas as pd

import th50_run as R
from th50_games import *

FIRST = {("test", "stash"): 1000000, ("test", "free"): 1001000, ("test", "corner"): 1002000, ("trial", "stash"): 1009000, ("trial", "free"): 1009200, ("trial", "corner"): 1009300}
HALF = dataclasses.replace(G.RULES["pdcfr+"], theta=0.5)
CAP = {"HALF": 2000000, "FULL": 1000000, "UC": 100000}
EASE = 24                                                                     # draws with the eased start


def name(step, kind, builder, part):
    return f"{R.HOME}/{kind}-{builder}-{part}-{step}"


def drawn(kind, builder, part):
    """[(draw, m, kids, p)]: ten draws. bet: seeds go on until ten are found, part k starts 100 k further"""
    path = name("games.pkl", kind, builder, part)
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out, seed = [], FIRST[kind, builder] + (10 if builder == "stash" else 100) * part
    for i in range(10):
        if builder == "stash":
            out += [(seed + i, m, *stash(seed + i, m)[:2]) for m in range(4)]
        else:
            while (f := bet(seed, builder == "corner")) is None:
                print("no game from seed", seed)
                seed += 1
            out.append((seed, 3 * (builder == "corner"), *f[:2]))
            seed += 1
    os.makedirs(R.HOME, exist_ok=True)
    pickle.dump(out, open(path, "wb"))
    return out


def arms(kids, p, Ms=(1, 10, 100)):
    """{(M, how): Game}. Dealt only at M = 1, as M drops out of its run"""
    return {(M, how): twin(*dear(kids, p, M), how) for M in Ms for how in (("dealt", "chosen", "split") if M == 1 else ("chosen", "split"))}


def strengths(g, passes):
    """(strongest, weakest) with the sums of the run after so many passes"""
    if not all(side.m for side in g.side):
        return np.nan, np.nan
    s = G.solve(g, inner=True)
    n = rank(g, s.used)
    if not n:
        return np.nan, np.nan
    r = G.run(g, HALF, passes)
    x = s.x if passes == 1 else g.only(g.plans(r.average()), s.used)
    h = np.linalg.svd(G.coupling(g, x, r.sums()), compute_uv=False)
    return h[0], h[n - 1]


def table(step, kind, builder, part, make):
    path = name(step + ".csv", kind, builder, part)
    if os.path.exists(path):
        print("there already:", path)
        return
    d = pd.DataFrame(make(drawn(kind, builder, part)))
    d.to_csv(path + ".new", index=False)
    os.replace(path + ".new", path)


def forecast(games):
    for seed, m, kids, p in games:
        a, b, k, k2 = counts(kids, p)
        for (M, how), g in arms(kids, p).items():
            top, low = strengths(g, 1)
            yield dict(seed=seed, m=m, M=M, how=how, nodes=len(g.nodes), dealt=a, chosen=b, pinned=k, others=k2, share=dear(kids, p, M)[1][0], top1=top, low1=low)


def runs(rules, Ms, only=lambda m, how, rule, M: True):
    def make(games):
        for rule in rules:
            todo = {(seed, m, M, how): g for seed, m, kids, p in games for (M, how), g in arms(kids, p, Ms).items() if only(m, how, rule, M)}
            for r in R.solve(todo, {rule: R.RULES[rule]}, CAP[rule], dict.fromkeys(todo, 1.0)) if todo else []:
                yield dict(zip(("seed", "m", "M", "how"), r["key"])) | dict(rule=rule, rough=r[1e-2], passes=r[1e-6], fine=r[1e-9], end=r["end"])
    return make


def eased(games):
    for seed, m, kids, p in games:
        for M in (10, 100):
            k, q = dear(kids, p, M)
            yield dict(seed=seed, m=m, M=M, how="eased", rule="HALF", passes=R.eased(twin(k, q, "split"), k, HALF, 10000, 1.0))


def own(games):
    for seed, m, kids, p in games:
        for (M, how), g in arms(kids, p).items():
            top, low = strengths(g, 600)
            yield dict(seed=seed, m=m, M=M, how=how, top=top, low=low)


if __name__ == "__main__":
    t0 = time.time()
    step, kind, builder, part = *sys.argv[1:4], int(sys.argv[4])
    if step == "draw":
        table("forecast", kind, builder, part, forecast)
    elif step == "run":
        # half prediction isn't run on stash with m = 3 and M > 1: known from the trials to need more than a million passes in most draws at M = 100
        table("run", kind, builder, part, runs(("HALF", "UC"), (1, 10, 100), lambda m, how, rule, M: not (
            builder == "stash" and rule == "HALF" and (m == 3 and M > 1 or m == 2 and M == 100 and how == "chosen"))))
    elif step == "long":
        table("long", kind, builder, part, runs(("HALF",), (100,), lambda m, how, rule, M: m == 2 and how == "chosen"))
    elif step == "full":
        table("full", kind, builder, part, runs(("FULL",), (10, 100), lambda m, how, rule, M: m in (1, 2) and how == "chosen"))
    elif step == "ease":
        take = max(0, min(10, EASE - 10 * part))
        table("ease", kind, builder, part, lambda games: eased([g for g in games if g[1] == 2][:take] if builder == "stash" else games[:take]))
    elif step == "own":
        table("own", kind, builder, part, lambda games: own([g for g in games if g[1] in (1, 2)] if builder == "stash" else games))
    print(step, kind, builder, part, f"{time.time() - t0:.1f} s")
