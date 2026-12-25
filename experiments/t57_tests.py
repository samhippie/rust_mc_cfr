"""Topic 57: tests of the program and of the analysis, before any fresh game. `python experiments/t57_tests.py [NAME ...]` runs all or the named ones

    lines      made-up numbers: the verdicts near every line, with narrow and wide bands; effects, bands and groups against plain loops; the whole analysis on made-up readings
    like49     `like49` against stored parts of topic 49: the whole output, every digit
    trunks     `run`: the trunk against topic 49's stored trunks, every digit; one trunk alone against both, one branch alone against three; random states
    passes     a sampled run, followed at one infoset through all its passes: pull, share, step, copies, and both averages, worked out here
    rewrite    exact runs written again from the plan: every reading
    reading    files to medians: the program's output on used draws, read by the analysis and by plain Python

Only used draws (1 to 12, and topic 49's 231 to 310 in like49). Nothing of topic 57's real run is read.
"""
import csv
import json
import math
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t57_pull as P
from chain import moves

TESTS, OLD = P.HOME / "tests", P.HOME.parent / "t49"
CPU = []


def call(*args):
    p = subprocess.Popen([str(P.EXE), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=P.IDLE)
    out, err = p.communicate()
    CPU.append(P.processor(p))
    assert p.returncode == 0, err[-600:]
    return out, err


# ---------------------------------------------------------------- the analysis on made-up numbers


def made_up(ratios, noise, seed):
    """Errors of 80 games of very different size, two seeds. RATIOS: {(pull, read, branch): the wanted ratio of means}, met exactly; NOISE: spread of ln(ratio) between games"""
    r = np.random.default_rng(seed)
    size, cells = np.exp(r.normal(-7, 1, 80)), {}
    for policy in P.POLICIES:
        for pull in P.PULLS:
            for read in P.READ:
                keep = size[:, None] * np.exp(r.normal(0, .1, (80, 2)))
                for b in P.BRANCHES:
                    x = keep if b == "keep" else keep * np.exp(r.normal(0, noise, (80, 1)) + r.normal(0, .05, (80, 2)))
                    x = x * (keep.mean() / x.mean() * ratios.get((pull, read, b), 1))
                    cells[policy, pull, read, b] = pd.DataFrame(x, index=pd.Index(P.FRESH, name="draw"), columns=P.SEEDS)
    return cells


def slow_band(top, bottom):
    """The same redrawings, one after the other"""
    v = []
    for i in np.random.default_rng(57).integers(len(top[0]), size=(10_000, len(top[0]))):
        v.append(math.prod(t[i].sum() for t in top) / math.prod(b[i].sum() for b in bottom))
    v.sort()
    at = lambda q: v[int(q * 9999)] + (q * 9999 % 1) * (v[int(q * 9999) + 1] - v[int(q * 9999)])        # noqa: E731
    return math.prod(math.fsum(t) for t in top) / math.prod(math.fsum(b) for b in bottom), at(.05), at(.95)


def lines():
    for which, b, wanted in (("P1", (1.30, 1.001, 1.6), "holds"), ("P1", (1.299, 1.1, 1.5), "undecided"), ("P1", (1.31, 0.999, 1.7), "undecided"), ("P1", (1.10, 1.0, 1.299), "against"),
                             ("P1", (1.10, 0.9, 1.301), "undecided"), ("P1", (1.101, 1.0, 1.2), "undecided"), ("P1", (0.7, 0.6, 0.8), "against"), ("P1", (2, 1.5, 3), "holds"),
                             ("P2", (0.80, 0.65, 0.999), "holds"), ("P2", (0.80, 0.6, 1.001), "undecided"), ("P2", (0.801, 0.7, 0.9), "undecided"), ("P2", (0.95, 0.801, 1.1), "against"),
                             ("P2", (0.95, 0.799, 1.1), "undecided"), ("P2", (0.949, 0.85, 1.05), "undecided"), ("P2", (1.4, 1.2, 1.6), "against"), ("P2", (0.3, 0.2, 0.4), "holds")):
        assert P.verdict(which, b) == wanted, (which, b, wanted)
    print("  verdicts: 16 cases on both sides of every line and of every band's end")
    assert P.near("P1", (1.28, 1.02, 1.6)) and not P.near("P1", (1.2, 1.1, 1.5)) and P.near("P2", (0.7, 0.5, 0.97)) and not P.near("P2", (0.5, 0.4, 0.6))

    # P1 = the effect at 0.027 over the one at 0.1, P2 = tighten over keep: the ratio is met exactly, the noise makes the band
    n = 0
    for which, target, noise, wanted in (("P1", 1.32, .1, "holds"), ("P1", 1.28, .1, "undecided"), ("P1", 1.32, 1.6, "undecided"), ("P1", 1.08, .1, "against"), ("P1", 1.08, 1.6, "undecided"), ("P1", 1.12, .1, "undecided"),
                                         ("P2", .79, .1, "holds"), ("P2", .81, .1, "undecided"), ("P2", .79, 1.8, "undecided"), ("P2", .96, .1, "against"), ("P2", .96, 1.8, "undecided"), ("P2", .94, .1, "undecided")):
        cells = made_up({(.027, "800", "ease"): target * .9, (.1, "800", "ease"): .9} if which == "P1" else {(.045, "3200", "tighten"): target}, noise, n)
        b = P.band(P.Effects(cells).predictions()[which])
        x = lambda *k: cells["begun", *k].mean(axis=1).to_numpy()            # noqa: E731
        slow = slow_band([x(.027, "800", "ease"), x(.1, "800", "keep")], [x(.027, "800", "keep"), x(.1, "800", "ease")]) if which == "P1" else slow_band([x(.045, "3200", "tighten")], [x(.045, "3200", "keep")])
        assert max(abs(p / q - 1) for p, q in zip(b, slow)) < 1e-9 and abs(b[0] / target - 1) < 1e-9, (b, slow)
        assert P.verdict(which, b) == wanted, (which, target, noise, b, P.verdict(which, b), wanted)
        print(f"  {which} made to be {target}, spread {noise}: {P.f(b, 3)}, {wanted}; the same from plain loops")
        n += 1

    # P3, the other averages and the other measures, once by hand
    cells = made_up({(.045, "3200 early", "ease"): 1.5, (.045, "3200", "ease"): 1.8, (.045, "800", "ease"): 1.2, (.1, "3200", "tighten"): 1.4}, .3, 99)
    e = P.Effects(cells)
    p = e.predictions()
    assert abs(p["P3 early"][0] - 1.25) < 1e-9 and abs(p["P3"][0] - 1.5) < 1e-9
    a, k = (cells["empty", .1, "3200", b].to_numpy() for b in ("tighten", "keep"))
    by_hand = math.exp(sum((math.log(a[i, 0] / k[i, 0]) + math.log(a[i, 1] / k[i, 1])) / 2 for i in range(80)) / 80)
    assert abs(e.effect("empty", .1, "3200", "tighten", "geometric")[0] / by_hand - 1) < 1e-12
    assert abs(e.effect("empty", .1, "3200", "tighten", "added")[0] / ((a.sum() - k.sum()) / 160) - 1) < 1e-9
    # a band that is known: the mean of 80 numbers, spread / sqrt(80) * 1.645 on each side
    some = pd.DataFrame(np.random.default_rng(5).normal(10, 1, (80, 1)).repeat(2, 1), index=P.FRESH, columns=P.SEEDS)
    m, low, high = P.band(P.Effects({("a",): some}).mean("a"))
    wide = 1.645 * some[1].std(ddof=0) / 80 ** .5
    assert abs((high - low) / (2 * wide) - 1) < .04, (high - low, 2 * wide)
    print(f"  P3, geometric and added by hand; the band of a mean is {high - low:.4f} wide, by the formula {2 * wide:.4f}")

    # five huge games in the cells of P2 only
    cells["begun", .045, "3200", "tighten"].loc[[315, 320, 340, 341, 390]] = 1.0       # the others are about 0.001
    left, out = P.without_largest(cells, "P2", P.FRESH)
    assert out == [315, 320, 340, 341, 390] and len(left) == 75 and not set(left) & set(out)
    assert P.largest(cells["begun", .045, "3200", "tighten"].mean(axis=1)) > .9 and abs(P.largest(np.ones(80)) - 5 / 80) < 1e-12
    assert not set(P.without_largest(cells, "P1", P.FRESH)[1]) == set(out)

    # the whole way from readings to tables, on made-up readings. Everything that isn't judged is junk (0.5), except where the curve needs it
    cells = made_up({(.027, "800", "ease"): 1.5, (.1, "800", "ease"): .9, (.045, "3200", "tighten"): .7, (.045, "800", "ease"): 1.2, (.045, "3200 early", "ease"): 1.3, (.045, "3200", "ease"): 1.4}, .3, 7)
    r, rows, five = np.random.default_rng(8), [], np.array([.4, .8, 1, 1.5, 6])
    d, s = np.meshgrid(P.FRESH, P.SEEDS, indexing="ij")

    def add(policy, pull, after, part_, b, t, value):
        rows.append(pd.DataFrame(dict(after=after, part=part_, branch=b, policy=policy, pull=pull, draw=d.ravel(), seed=s.ravel(), value=np.broadcast_to(value, d.shape).ravel()) | {"pass": t}))
    for (policy, pull, read, b), x in cells.items():
        after, passes = P.READ[read]
        times = r.permuted(np.tile(five, (80, 2, 1)), axis=2)
        for j, t in enumerate(passes):
            add(policy, pull, after, "rest", b, t, x.to_numpy() * times[:, :, j])
        if read != "3200 early":
            for t in range(20, 201, 20):
                add(policy, pull, after, "change", b, t, .5)
        if read == "3200":
            for t in range(120, 920, 20):
                add(policy, pull, after, "rest", b, t, .5)
        if b == "keep" and read == "800":
            for t in range(20, 3201, 20):
                if policy != "begun" or t >= 100:
                    add(policy, pull, 0, "trunk", "trunk", t, .5)
    x = pd.concat(rows, ignore_index=True)
    assert len(x) == 1151 * 480 and not x.duplicated(["pull", "draw", "seed", "after", "part", "branch", "pass", "policy"]).any()
    mix = set(P.FRESH[::2])
    a = P.analyse(x, mix)
    for k, y in cells.items():
        assert np.abs(a["cells"][k].to_numpy() / y.to_numpy() - 1).max() < 1e-12
    v = a["verdicts"]
    assert abs(v["P1"]["value"] - 1.5 / .9) < 1e-9 and abs(v["P2"]["value"] - .7) < 1e-9 and v["P1"]["verdict"] == v["P2"]["verdict"] == "holds"
    y = a["effects"]
    y = y[(y.games == "must mix") & (y.policy == "last") & (y.pull == .1) & (y.read == "800") & (y.branch == "tighten") & (y.kind == "means")].iloc[0]
    t, k = (cells["last", .1, "800", b].loc[sorted(mix)].to_numpy() for b in ("tighten", "keep"))
    assert y.draws == 40 and abs(y.value / (t.sum() / k.sum()) - 1) < 1e-12
    c = P.curve(x, mix)
    z = c[(c.policy == "begun") & (c.pull == .045) & (c.after == 3200) & (c.part == "rest") & (c.branch == "ease") & (c["pass"] == 40)].iloc[0]
    want = x[(x.policy == "begun") & (x.pull == .045) & (x.after == 3200) & (x.part == "rest") & (x.branch == "ease") & (x["pass"] == 40)]
    assert len(want) == 160 and abs(z["mean"] / (math.fsum(want.value) / 160) - 1) < 1e-12 and len(c) == 1151 * 3
    TESTS.mkdir(parents=True, exist_ok=True)
    P.picture(c, TESTS / "made-up.png")
    page = P.text(a, c, 0)
    (TESTS / "made-up.md").write_text(page, encoding="utf-8")
    assert f"| {P.f([v['P1'][i] for i in ('value', 'low', 'high')])} | {P.f(v['P1']['geometric'])} | **holds**" in page and "nan" not in page
    assert all(w["same_side"] == (P.side(q, w["value"]) == P.side(q, w["geometric"][0])) for q, w in v.items())
    for q, value, wanted in (("P1", 1.3, "holds"), ("P1", 1.29, "between"), ("P1", 1.1, "against"), ("P2", .8, "holds"), ("P2", .81, "between"), ("P2", .95, "against")):
        assert wanted in P.side(q, value)
    a["verdicts"]["P2"] |= dict(same_side=False, geometric=(1.02, .9, 1.1))
    assert 'different sides of a line:** by the ratio of mean errors at the line of "holds" or beyond, by the geometric mean at the line of "against" or beyond' in P.text(a, c, 0)
    print(f"  the whole analysis on {len(x):,} made-up readings gives back all {len(cells)} cells, the verdicts and the groups; page and picture in {TESTS}")
    print("lines: fine")


# ---------------------------------------------------------------- the program


def like49():
    bases, n = {"A": (1, .1), "B": (3.7, .027)}, 0
    for base, stages, batch, draw, seed in (("B", 2, 100, 240, 1), ("B", 2, 100, 287, 2), ("B", 2, 100, 3, 1), ("A", 2, 100, 301, 2), ("A", 2, 100, 12, 1), ("B", 2, 0, 7, 1), ("A", 2, 0, 250, 1), ("B", 2, 1000, 5, 2), ("B", 6, 100, 263, 1)):
        out, _ = call("like49", f"file:{(OLD / 'trees' / f'chain-{draw}-{stages}.tree').as_posix()}", *bases[base], .05, batch, seed, "keep,pull,share,pull+share,pull+step")
        old = (OLD / "parts" / f"{base}-{stages}-{batch}-all-{draw}-{seed}.csv").read_text().split("\n", 1)[1]
        assert out == old and out.count("\n") == 1 + 2 + 5 * 12 + 1 + stages, (base, stages, batch, draw, seed)
        n += out.count("\n") - 1
        print(f"  base {base}, {stages} stages, {batch or 'exact'}, draw {draw}, seed {seed}: the whole output is the same")
    print(f"like49: {n} values, digit for digit")


def table(out):
    x = [y.split(",") for y in out.splitlines()]
    assert x[0] == ["after", "part", "branch", "pass", "policy", "value"]
    return {(int(a), b, c, int(d), e): v for a, b, c, d, e, v in x[1:]}


def dumped(name):
    b = (TESTS / f"{name}.f64").read_bytes()
    assert len(b) == 8 * 41
    return np.frombuffer(b[:-8], "<f8"), struct.unpack("<Q", b[-8:])[0]


def trunks():
    for draw, seed in ((1, 1), (2, 2), (9, 1)):
        game = P.tree(draw)
        both = table(call("run", game, 3.7, .027, .05, 100, seed, "keep,ease,tighten", f"dump={TESTS.as_posix()}")[0])
        old = [x.split(",") for x in (OLD / "parts" / f"B-2-100-all-{draw}-{seed}.csv").read_text().splitlines()[2:4]]
        assert [x[:4] for x in old] == [["trunk", "trunk", "800", "avg"], ["trunk", "trunk", "800", "last"]]
        assert old[0][4] == both[0, "trunk", "trunk", 800, "empty"] and old[1][4] == both[0, "trunk", "trunk", 800, "last"]
        states = {a: [{dumped(f"{a}-{p}-{b}-{q}")[1] for b in P.BRANCHES for q in P.POLICIES} for p in ("change", "rest")] for a in (800, 3200)}
        assert all(len(x) == 1 for y in states.values() for x in y)          # as many random numbers in every branch
        long, short = (table(call("run", game, 3.7, .027, .05, 100, seed, "tighten", f"trunks={x}")[0]) for x in ("3200:1000", "800:100"))
        assert len(long) == 476 + 3 * (10 + 50) and len(short) == 40 + 40 + 36 + 3 * (10 + 5)
        for some in (long, short):
            assert some.items() <= both.items()
        assert {k for k in both if k[0] == 3200 and k[2] == "tighten"} <= long.keys() and {k for k in both if k[0] == 800 and k[2] == "tighten"} <= short.keys()
        print(f"  draw {draw}, seed {seed}: the trunk after 800 passes is topic 49's ({old[0][4]}); each trunk alone with `tighten` alone gives the same {len(long)} and {len(short)} values; one random state after every branch")
    print("trunks: fine")


def passes():
    pull, draw, seed = .045, 4, 2
    for i in (1, 2):                                                        # the first decision of player 1's second type and of player 2's first
        out, err = call("run", P.tree(draw), P.STEP, pull, P.SHARE, P.BATCH, seed, ",".join(P.BRANCHES), f"dump={TESTS.as_posix()}", f"trace={i}:{','.join(map(str, range(1, 3201)))}")
        parts = {}
        for line in err.splitlines():
            name, rest = line.split(",", 1)
            parts.setdefault(name, []).append(json.loads(f"[{rest}]"))
        assert {k: len(v) for k, v in parts.items()} == {"trunk": 3200} | {f"{a}:{p}:{b}": n for a, rest in ((800, 100), (3200, 1000)) for p, n in (("change", 200), ("rest", rest)) for b in P.BRANCHES}
        put = lambda name: np.log(dumped(name)[0][2 * i:2 * i + 2])          # noqa: E731
        shown = {}
        for name, x in parts.items():
            after, _, more = name.partition(":")
            what, _, b = more.partition(":")
            start = np.log([.5, .5]) if name == "trunk" else put(f"{after}-trunk-trunk-begun") if what == "change" else put(f"{after}-change-{b}-begun")
            end = {"ease": pull / 5, "tighten": pull * 4}.get(b, pull)
            copy, last = start, start
            begun, empty = None if name == "trunk" else np.exp(start), np.zeros(2)
            for t, a, u, e, _, _, c, ref, q, old, new in x:
                want = pull if name == "trunk" else end if what == "rest" else pull + (end - pull) * (t - 1) / 199
                assert abs(a / want - 1) < 1e-12 and u == .05 and e == 3.7, (name, t, a, want)
                assert np.abs(np.array(c) - copy).max() < 1e-12 and np.abs(np.array(old) - last).max() < 1e-12, (name, t)
                assert np.abs(np.exp(ref) - .95 * np.exp(c) - .025).max() < 1e-12
                z = (np.array(old) + e * a * np.array(ref) + e * np.array(q)) / (1 + e * a)
                z = np.maximum(z - np.log(np.exp(z - z.max()).sum()) - z.max(), -700)
                assert np.abs(z - new).max() < 1e-11
                last = np.array(new)
                if t % 100 == 0:
                    copy = last
                now = np.exp(last)
                begun = now if begun is None and t == 100 else None if begun is None else .99 * begun + .01 * now
                empty = .99 * empty + now
                if name == "trunk" and t in (800, 3200):
                    for q_, mine in (("begun", begun), ("empty", empty / empty.sum())):
                        assert np.abs(np.exp(put(f"{t}-trunk-trunk-{q_}")) - mine).max() < 1e-12
            if name != "trunk":
                for q_, mine in (("begun", begun), ("empty", empty / empty.sum()), ("last", now)):
                    assert np.abs(np.exp(put(f"{after}-{what}-{b}-{q_}")) - mine).max() < 1e-12, (name, q_)
            if what == "change" and after == "800":
                shown[b] = [x[k][1] for k in (0, 1, 99, 198, 199)]
        if i == 1:
            for b, x in shown.items():
                print(f"  {b}: pull in passes 1, 2, 100, 199, 200 of the change: " + ", ".join(f"{v:.6f}" for v in x))
        print(f"  infoset {i}: {sum(map(len, parts.values()))} passes of {len(parts)} parts: settings, copies, updates, and at each end the three policies, all as worked out here")
    print(f"  weight of the starting policy in `begun` after 20 passes {.99 ** 20:.2f}, after 100 {.99 ** 100:.2f}")
    print("passes: fine")


class Again:
    """The game and an exact run from the rules, vectors over the 64 plays. Per player 10 places with two actions: 2 types, then type, own and the other's first choice"""

    def __init__(self, draw):
        R = moves(draw)
        t1, t2, a1, b1, a2, b2 = (x.ravel() for x in np.indices((2,) * 6))
        end = np.array([math.erf(s / (.85 * 2)) for s in R[t1, t2, a1, b1] + R[t1, t2, a2, b2]])
        self.width = end.max() - end.min()
        self.u = np.array([end, -end])
        self.first = 2 * t1 + a1, 2 * t2 + b1
        self.second = 4 + 8 * t1 + 4 * a1 + 2 * b1 + a2, 4 + 8 * t2 + 4 * b1 + 2 * a1 + b2
        self.before = np.repeat(np.arange(4), 4)                              # the own first choice that a second place lies behind: 4 + 8 type + 4 own + ...

    def values(self, p, x):
        w = .25 * x[1 - p][self.first[1 - p]] * x[1 - p][self.second[1 - p]]
        v = w * x[p][self.second[p]]
        places = np.concatenate([self.first[p], self.second[p]])
        u = 2 * self.u[p] / self.width
        return np.bincount(places, np.concatenate([v * u, w * u]), 20) / np.bincount(places, np.concatenate([v, w]), 20)

    def plan(self, x):
        return [np.concatenate([y[:4], y[self.before] * y[4:]]) for y in x]

    @staticmethod
    def play(plan):
        return [y / np.repeat(y.reshape(-1, 2).sum(1), 2) for y in plan]

    def nash(self, x):
        total = 0
        for p in (0, 1):
            w = .25 * x[1 - p][self.first[1 - p]] * x[1 - p][self.second[1 - p]] * self.u[p]
            best = np.bincount(self.second[p] - 4, w, 16).reshape(-1, 2).max(1)     # by type, own first choice, the other's
            total += best.reshape(-1, 2).sum(1).reshape(-1, 2).max(1).sum()
        return total / self.width


def rewrite():
    def go(g, x, n, pulls, begun, at):
        """N passes from X, which is also the copy. BEGUN: the average's first plan, or None (the trunk: the policy after pass 100)"""
        copy, empty = x, [np.zeros(20)] * 2
        for t in range(1, n + 1):
            a = pulls(t)
            for p in (0, 1):
                ref = .95 * copy[p] + .025
                z = (np.log(x[p]) + 3.7 * a * np.log(ref) + 3.7 * g.values(p, x)) / (1 + 3.7 * a)
                z = np.exp(z - np.repeat(z.reshape(-1, 2).max(1), 2))
                x = [z / np.repeat(z.reshape(-1, 2).sum(1), 2) if p == q else x[q] for q in (0, 1)]
            if t % 100 == 0:
                copy = x
            now = g.plan(x)
            empty = [.99 * e + y for e, y in zip(empty, now)]
            if begun is not None:
                begun = [.99 * e + .01 * y for e, y in zip(begun, now)]
            elif t == 100:
                begun = now
            if t % 20 == 0:
                at(t, begun, empty, x)
        return begun, x
    for draw, pull in ((8, .045), (9, .1), (11, .027)):
        g, mine = Again(draw), {}
        said = {k: float(v) for k, v in table(call("run", P.tree(draw), 3.7, pull, .05, 0, 1, "keep,ease,tighten")[0]).items()}

        def note(after, part, branch):
            def at(t, begun, empty, x):
                for name, y in (("begun", begun), ("empty", empty), ("last", g.plan(x))):
                    if y is not None:
                        mine[after, part, branch, t, name] = g.nash(g.play(y))
            return at
        kept, trunk = {}, note(0, "trunk", "trunk")

        def look(t, begun, empty, x):
            trunk(t, begun, empty, x)
            if t in (800, 3200):
                kept[t] = begun
        go(g, [np.full(20, .5)] * 2, 3200, lambda t: pull, None, look)
        for after, rest in ((800, 100), (3200, 1000)):
            for b, times in (("keep", 1), ("ease", .2), ("tighten", 4)):
                half, _ = go(g, g.play(kept[after]), 200, lambda t: pull * (1 + (times - 1) * (t - 1) / 199), kept[after], note(after, "change", b))
                go(g, g.play(half), rest, lambda t: pull * times, half, note(after, "rest", b))
        assert mine.keys() == said.keys() and len(mine) == 1151, (len(mine), len(said))
        gap = max(mine, key=lambda k: abs(mine[k] - said[k]))
        k = 3200, "rest", "tighten", 1000, "begun"
        print(f"  draw {draw}, pull {pull}: {len(mine)} values, largest difference {abs(mine[gap] - said[gap]):.0e}; e.g. after 3,200 passes, `tighten`, pass 1,000: program {said[k]:.12f}, here {mine[k]:.12f}")
        assert abs(mine[gap] - said[gap]) < 1e-9, gap
    print("rewrite: fine")


def reading():
    folder = TESTS / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    draws, raw = (5, 6), {}
    for job in P.jobs(draws):
        out, _ = call(*P.command(job)[1:])
        (folder / f"{P.name(job)}.csv").write_text(out, newline="")
        for x in csv.DictReader(out.splitlines()):
            if x["part"] == "rest":
                raw[(*job, int(x["after"]), x["branch"], x["policy"], int(x["pass"]))] = float(x["value"])
    cells = P.medians(P.load(folder, draws))
    assert len(cells) == 81
    for (policy, pull, read, b), x in cells.items():
        after, begin = {"800": (800, 20), "3200 early": (3200, 20), "3200": (3200, 920)}[read]
        for d in draws:
            for s in P.SEEDS:
                assert x.loc[d, s] == sorted(raw[pull, d, s, after, b, policy, begin + 20 * k] for k in range(5))[2]
    print(f"  {len(raw)} readings of 12 parts, {4 * len(cells)} medians the same")
    print("reading: fine")


if __name__ == "__main__":
    P.idle()
    TESTS.mkdir(parents=True, exist_ok=True)
    for f in [lines, like49, trunks, passes, rewrite, reading]:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            begun_ = time.time()
            f()
            print(f"  ({time.time() - begun_:.1f} s)", flush=True)
    P.note("tests", sum(CPU) + time.process_time())
    print(f"{sum(CPU) + time.process_time():.1f} core-seconds, {len(CPU)} calls of the program")
