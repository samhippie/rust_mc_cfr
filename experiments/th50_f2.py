"""F2: can the careful start be used without knowing the solution? The question, arms and lines stand in topics/theory/side-1/review-batch.md, section 5, all
choices it left open in topics/theory/side-1/F2.md.

    th50_f2.py check                       known answers (the review's stored games, T50's eased runs, look against a run by hand). No game with a test seed
    th50_f2.py sort   SET BUILDER          the exact solutions: the dear pick's right share (least and most over all solutions). No run
    th50_f2.py plain  SET BUILDER PART     half prediction, the pick as one decision, by the lab's program
    th50_f2.py uc     SET BUILDER PART     UC, the same
    th50_f2.py care   SET BUILDER PART     the careful start (split), and the dear pick's mean share in passes 51 to 100 of the plain run, by the toolkit
SET: test or trial. BUILDER: stash (T50's stash with m = 2) or aside (the recount's `message`). PART: 0 to 5, ten games each. Steps, builders and parts may be lists (plain,uc). Files
that exist are skipped, so everything can go on after a stop
"""
import csv
import dataclasses
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE = os.path.join(HERE, "../../../topics/theory/side-1")
sys.path[:0] = [HERE, os.path.join(SIDE, "T50-recount")]
import numpy as np
import pandas as pd

import th50_run as R
from th50_games import *

HOME = "F:/claude-hdd-scratch/theory/F2"
FIRST = {("test", "stash"): 1004000, ("test", "aside"): 1004100, ("trial", "stash"): 1009500, ("trial", "aside"): 1009560}
SIZE = {"test": 60, "trial": 40}
HALF = dataclasses.replace(G.RULES["pdcfr+"], theta=0.5)
M, LINE, FINE, POINTS = 100, 1e-6, 1e-9, 80
CAP = {"plain": 300000, "uc": 300000, "care": 100000}


def base(builder, seed):
    """the four secrets' trees at M = 1, payoff range 1, every secret worth 0 at the planted solution; p: the planted shares"""
    if builder == "stash":
        return stash(seed, 2)[:2]
    from third import message
    return message(seed, "aside")[:2]


def priced(builder, seed, M=M):
    """-> (kids, price). The price is added to every payoff of the dear secret (above 0: a gift to the hider), then all its payoffs are multiplied by M"""
    kids, p = base(builder, seed)
    c = np.random.default_rng([seed, 98]).uniform(-0.6, 0.6)
    return dear([shifted(kids[0], -c), *kids[1:]], p, M)[0], c


def solved(kids):
    """(least, most, inner) share of the dear pick over all solutions, the inner solution, the value"""
    g = twin(kids, None, "chosen")
    s = G.solve(g, inner=True)
    a = g.side[0].find("pick", 0)
    low, high = G.extent(g, s, 0, np.eye(g.side[0].n)[a])
    return low, high, float(s.sigma[0][a]), s.value, s.nash_conv


def grid(cap, first=1):
    """the lab's own checkpoints (src/lab/runner.rs), 80 to each factor of 10"""
    out, i = [], 0
    while (x := round(first * 10 ** (i / POINTS))) < cap:
        if not out or out[-1] != x:
            out.append(x)
        i += 1
    return out + [cap]


def done(rows, line=LINE):
    """rows: (pass, error). First looked-at pass from which the error stays at most `line`, up to the first look at 1e-9 or the end. inf: never"""
    rows = sorted(rows)
    stop = next((i for i, (_, e) in enumerate(rows) if e <= FINE), len(rows) - 1)
    rows = rows[:stop + 1]
    above = [i for i, (_, e) in enumerate(rows) if e > line]
    return rows[0][0] if not above else rows[above[-1] + 1][0] if above[-1] + 1 < len(rows) else np.inf


def lab(games, rule, cap):
    """{key: [(pass, error)]}: NashConv of the better of the average and the last strategies"""
    os.makedirs(HOME, exist_ok=True)
    files = {}
    for i, (key, g) in enumerate(games.items()):
        path = f"{HOME}/tmp-{os.getpid()}-{i}.tree"
        g.save(path)
        files["file:" + path] = key
    text = G.lab("run", "--games", ",".join(files), "--algos", R.RULES[rule], "--est", "full", "--steps", cap, "--points", POINTS, "--stop", FINE, "--jobs", 1)
    out = {key: [] for key in games}
    for r in csv.DictReader(io.StringIO(text)):
        out[files[r["game"]]].append((int(r["steps"]), min(float(r["nash_conv"]), float(r["nash_conv_last"]))))
    for f in files:
        os.remove(f[5:])
    return out


def careful(kids, cap=CAP["care"], ahead=100):
    """the split twin from the careful start (T50): share 1/D, sums D^2 r at "the dear one or not", all else empty. -> rows by its own passes, rows by all
    passes if `ahead` plain ones went before (looked at where these are on the grid)"""
    game = twin(kids, None, "split")
    r = [R.spread(t) for t in kids]
    D, r = r[0] / max(r[1:]), max(r[1:])
    sigma, sums = game.uniform(), [np.zeros(side.m) for side in game.side]
    side = game.side[0]
    sigma[0][side.find("rare or not", 0)], sigma[0][side.find("rare or not", 1)] = 1 / D, 1 - 1 / D
    sums[0][side.keys.index("rare or not")] = D * D * r
    at, late, rows, total = set(grid(cap)), {t - ahead for t in grid(cap + ahead)}, [], []

    def look(t, z):
        if t in at or t in late:
            e = min(z.errors())
            if t in at:
                rows.append((t, e))
            if t in late:
                total.append((t + ahead, e))
            return bool(rows and total and rows[-1][1] <= FINE and total[-1][1] <= FINE)
    G.run(game, HALF, cap, look, start=G.State(game, HALF, sigma, sums))
    return rows, total


def looked(kids, first=51, last=100):
    """the dear pick's share in the strategies that passes 51 to 100 of the plain run play, plain mean. The run is the lab's, bit for bit"""
    game = twin(kids, None, "chosen")
    a, z, v = game.side[0].find("pick", 0), G.State(game, HALF, exact=True), []
    for t in range(1, last + 1):
        if t >= first:
            v.append(z.current()[0][a])
        z.step()
    return float(np.mean(v))


def write(path, rows):
    os.makedirs(HOME, exist_ok=True)
    pd.DataFrame(rows).to_csv(path + ".new", index=False)
    os.replace(path + ".new", path)


def check():
    # 1. the review's own games (seeds 1,098,000 on, all used before): right shares and passes of its printed table, first hit at every pass there, a grid here
    lines = [x.split() for x in open(os.path.join(SIDE, "review-scripts/price.txt"))]
    want = [(float(x[0]), [float(v) for v in x[1:]]) for x in lines if len(x) == 5 and x[0][0] in "+-" and x[0][1:2].isdigit()]
    games = {seed: priced("stash", seed) for seed in range(1098000, 1098012)}
    plain = lab({s: twin(k, None, "chosen") for s, (k, c) in games.items()}, "HALF", 300000)
    for seed, (kids, c) in games.items():
        low, high, mid, value, conv = solved(kids)
        near = [v for x, v in want if abs(x - c) < 0.00501 and abs(v[0] - mid) < 1e-4]
        a, b = done(plain[seed]), done(careful(kids, 20000)[0])
        ok = any(abs(np.log(min(a, 300000) / v[1])) < 0.35 and abs(np.log(b / v[2])) < 0.35 for v in near)
        print(seed, f"price {c:+.2f} share {mid:.4f} [{low:.4f}, {high:.4f}] error of the solution {conv:.0e} | passes plain {a:.0f}, careful {b:.0f} | the review's", near, "" if ok else "DIFFERENT")
    # 2. without a price the planted share is among the right ones (there they aren't unique), and the careful start gives T50's stored passes (first hit at every tenth pass)
    for b in ("stash", "aside"):
        for seed in range(1009590, 1009594):
            kids, p = base(b, seed)
            k, q = dear(kids, p, M)
            low, high, mid, value, conv = solved(k)
            assert low - 1e-7 < q[0] < high + 1e-7 and abs(value) < 1e-9, (b, seed, low, high, q[0])
            rows, total = careful(k, 20000)
            for t, e in rows[60:200:20]:                                      # T50's `eased` has the same error after the same pass
                assert [R.eased(twin(k, q, "split"), k, HALF, t, 1.0, every=t, line=e * f) for f in (1 + 1e-9, 1 - 1e-6)] == [t, np.inf], (b, seed, t)
            for t in {t for t, _ in rows} & {t - 100 for t, _ in total}:
                assert dict(rows)[t] == dict(total)[t + 100]
            print(b, seed, "careful", done(rows), "with 100 passes before it", done(total))
    print("planted shares are among the right ones, the careful start is T50's")
    # 3. the lab's checkpoints are grid(), and its plain run is the one that `looked` follows
    kids = priced("aside", 1009595)[0]
    g = twin(kids, None, "chosen")
    rows = lab({0: g}, "HALF", 3000)[0]
    assert [t for t, _ in rows] == grid(3000)[:len(rows)]
    z = G.State(g, HALF, exact=True)
    for t in range(1, 101):
        z.step()
        if t in dict(rows):
            assert abs(min(z.errors()) - dict(rows)[t]) < 1e-9 * g.size, t
    print("the lab's checkpoints and its plain run agree with the toolkit's | mean share looked at", looked(kids))
    assert done([(1, 1), (2, 1e-7), (3, 1), (4, 1e-7), (5, 1e-10), (6, 1)]) == 4 and done([(1, 1), (2, 1e-5)]) == np.inf and done([(1, 1e-8), (2, 1e-7)]) == 1


def one(step, kind, builder, part):
    """one file"""
    path = f"{HOME}/{kind}-{builder}-{step}{part}.csv"
    if os.path.exists(path):
        return print("there already:", path)
    seeds = range(FIRST[kind, builder], FIRST[kind, builder] + SIZE[kind])
    games = {seed: priced(builder, seed) for seed in (seeds if step == "sort" else seeds[10 * part:10 * part + 10])}
    if step == "sort":
        write(path, [dict(builder=builder, seed=s, price=c, **dict(zip(("least", "most", "inner", "value", "conv"), solved(k)))) for s, (k, c) in games.items()])
    elif step == "care":
        out = []
        for s, (k, c) in games.items():
            rows, total = careful(k)
            out.append(dict(builder=builder, seed=s, share=looked(k), care=done(rows), look=done(total), end=rows[-1][1], last=rows[-1][0]))
        write(path, out)
    else:
        got = lab({s: twin(k, None, "chosen") for s, (k, c) in games.items()}, dict(plain="HALF", uc="UC")[step], CAP[step])
        write(path, [dict(builder=builder, seed=s, passes=done(v), at100=min(e for t, e in v if t <= 100), end=v[-1][1], last=v[-1][0]) for s, v in got.items()])


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "check":
        check()
        sys.exit(print(f"all good, {time.time() - t0:.1f} s"))
    steps, kind, builders = sys.argv[1].split(","), sys.argv[2], sys.argv[3].split(",")
    for part in map(int, sys.argv[4].split(",")) if len(sys.argv) > 4 else [""]:
        for builder in builders:
            for step in steps:
                assert (step == "sort") == (part == "")
                one(step, kind, builder, part)
                print(step, kind, builder, part, f"{time.time() - t0:.1f} s", flush=True)
