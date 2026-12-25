"""Topic 49: tests of examples/t49_easing.rs, on used draws only. `python experiments/t49_tests.py [NAME ...]` runs all or the named ones

    same       `plain` without share against t29_rungs (topic 29's pinned binary), exact and sampled, two and six stages: every digit
    trees      the trees against the rules (nodes, infosets, payoffs, who knows what) and against topic 44's stored files and numbers
    share      100% uniform share against t29_rungs without copies, every digit; 5% and one whole update by hand at two infosets
    falls      the settings the program used in passes 1, 2, 100, 199, 200 against numbers worked out here
    restart    `keep`'s second part against a separate run from its dumped policy; branches alone against all five; random states
    nashconv   averaged policies' NashConv against every pure strategy (two stages) and against a walk over the rules (six)
    rewrite    the exact run at two stages, trunk and all branches, written again from the plan: every reading, and the gaps

None of the calculations here uses the program's or the library's code. The numbering of the infosets is chain.py's, written down again in `slot`.
"""
import io
import itertools
import math
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t49_easing as T
from chain import moves

RUNGS = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t29/bin/t29_rungs-75e4b82+t29.exe"
TESTS = T.HOME / "tests"
CPU = []


def call(exe, *args):
    p = subprocess.Popen([str(exe), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=T.IDLE)
    out, err = p.communicate()
    CPU.append(T.processor(p))
    assert p.returncode == 0, err[-600:]
    return out, err


def table(text):
    return pd.read_csv(io.StringIO(text), dtype=str)


def ours(*args):
    out, err = call(T.EXE, *args)
    return table(out), err


# ---------------------------------------------------------------- the game, from its rules


def end(s, N):
    return math.erf(s / (0.85 * math.sqrt(2 * N)))


def slot(player, seen, type_, N):
    """The first action's place: infosets go stage by stage, player 1's before player 2's; a stage's history is a number in base 4, own choice * 2 + the other's"""
    before = sum(2 * 2 * 4 ** j for j in range(len(seen)))
    code = 0
    for a, b in seen:
        own, other = (a, b) if player == 0 else (b, a)
        code = code * 4 + own * 2 + other
    return 2 * (before + (2 * 4 ** len(seen) if player else 0) + code * 2 + type_)


def ends(R, N):
    """Every play: (type 1, type 2, choices, payoff)"""
    for t in itertools.product((0, 1), repeat=2):
        for h in itertools.product(itertools.product((0, 1), repeat=2), repeat=N):
            yield *t, h, end(sum(R[t[0], t[1], a, b] for a, b in h), N)


def policy(name, draw, N):
    b = (TESTS / f"{name}.f64").read_bytes()
    n = 2 * sum(4 * 4 ** j for j in range(N))
    assert len(b) == 8 * n + 8
    return np.frombuffer(b[:-8], "<f8"), struct.unpack("<Q", b[-8:])[0]


def nash_by_all(R, sigma):
    """Two stages: each type's best of all 2^5 pure strategies"""
    N, plays = 2, list(ends(R, 2))
    total = 0
    for p in (0, 1):
        for mine in (0, 1):
            views = [()] + [((a, b),) for a in (0, 1) for b in (0, 1)]
            best = -9
            for pure in itertools.product((0, 1), repeat=5):
                does, v = dict(zip(views, pure)), 0.0
                for t1, t2, h, u in plays:
                    if (t1, t2)[p] != mine or any(h[k][p] != does[h[:k]] for k in range(N)):
                        continue
                    w = .25
                    for k in range(N):
                        w *= sigma[slot(1 - p, h[:k], (t1, t2)[1 - p], N) + h[k][1 - p]]
                    v += w * (u if p == 0 else -u)
                best = max(best, v)
            total += best
    return total


def nash_by_walk(R, sigma, N):
    """Any length: down the choices both have seen, with the other's two types weighted by how likely their play is"""
    def go(p, mine, h, s, w):
        if len(h) == N:
            return sum(w[o] * end(s[o], N) for o in (0, 1)) * (1 - 2 * p)
        his = [sigma[slot(1 - p, h, o, N):][:2] for o in (0, 1)]
        best = -9
        for a in (0, 1):
            v = 0
            for b in (0, 1):
                x, y = (a, b) if p == 0 else (b, a)
                v += go(p, mine, h + ((x, y),), [s[o] + (R[mine, o, x, y] if p == 0 else R[o, mine, x, y]) for o in (0, 1)], [w[o] * his[o][b] for o in (0, 1)])
            best = max(best, v)
        return best
    return sum(go(p, mine, (), [0., 0.], [.25, .25]) for p in (0, 1) for mine in (0, 1))


def spread(R, N):
    u = [x[3] for x in ends(R, N)]
    return max(u) - min(u)


# ---------------------------------------------------------------- tests


def same():
    n = 0
    for stages, (base, (step, pull)), batch, marks in ((2, ("A", T.BASES["A"]), 0, "100,137,800"), (2, ("B", T.BASES["B"]), 0, "100,800"), (2, ("B", T.BASES["B"]), 100, "50,100,137,800"),
                                                       (2, ("A", T.BASES["A"]), 1000, "100,800"), (6, ("B", T.BASES["B"]), 0, "50,150"), (6, ("B", T.BASES["B"]), 100, "50,150,400")):
        game, seed = T.tree(3, stages), 7
        old = table(call(RUNGS, game, step, pull, 100, "hold", "turns", marks.split(",")[-1], batch, seed, marks)[0])
        new = ours("plain", game, step, pull, 0, 100, batch, seed, marks)[0]
        old = {(b, {"last": "last", "recent": "avg"}[p]): x for b, p, x in zip(old.budget, old.policy, old["at"]) if p != "mean"}
        new = {(b, p): x for b, p, x in zip(new["pass"], new.policy, new.value)}
        assert old == new and len(old) == 2 * len(marks.split(",")), (old, new)
        n += len(old)
        print(f"  {stages} stages, base {base}, {batch or 'exact'}: {len(old)} values the same, at 800 or the last {old[marks.split(',')[-1], 'avg']}")
    print(f"same: {n} values, digit for digit")


def trees():
    kinds = np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")])

    def load(path):
        b = open(path, "rb").read()
        k, n, m, i = struct.unpack("<4Q", b[8:40])
        at = 40 + k + n * kinds.itemsize
        return np.frombuffer(b, kinds, n, 40 + k), np.frombuffer(b, "<u4", m, at), np.frombuffer(b, "<f8", m, at + 4 * m), np.frombuffer(b, "u1", i, at + 12 * m)
    for draw in (1, 7, 12):
        for N, nodes in ((2, 125), (6, 32_765)):
            node, child, chance, who = load(T.tree(draw, N)[5:])
            infosets = 2 * sum(2 * 4 ** j for j in range(N))
            assert len(node) == nodes and len(who) == infosets
            first = np.concatenate([[0], np.cumsum(node["e"].astype(np.int64))])
            R, met, worst = moves(draw), 0, 0.0
            for t1, t2, h, u in ends(R, N) if N == 2 else itertools.islice(ends(R, N), 0, None, 7):
                at = child[first[0] + 2 * t1 + t2]                           # walk down the file by the play
                assert node["k"][0] == 1 and chance[first[0] + 2 * t1 + t2] == .25
                for k, (a, b) in enumerate(h):
                    for p, x in ((0, a), (1, b)):
                        assert node["k"][at] == 2 + p and node["e"][at] == 2 and who[node["i"][at]] == p
                        assert 2 * node["i"][at] == slot(p, h[:k], (t1, t2)[p], N)
                        at = child[first[at] + x]
                assert node["k"][at] == 0
                worst, met = max(worst, abs(node["v"][at] - u)), met + 1
            print(f"  draw {draw}, {N} stages: {nodes} nodes, {infosets} infosets, {met} of {4 ** (N + 1)} ends walked to, largest payoff gap {worst:.0e}")
            assert worst < 1e-14
    stored = T.HOME.parent / "t44/follow/trees/chain-101-4.tree"             # topic 44's own files: 4 and 8 stages; draw 101 is used
    from chain import write
    write(TESTS / "again.tree", moves(101), 4)
    assert (TESTS / "again.tree").read_bytes() == stored.read_bytes()
    print("  chain.py writes topic 44's stored tree of draw 101 at 4 stages byte for byte")
    old = pd.read_csv("C:/Users/Sam/repos/rust_mc_cfr-lab/results/t44-length.csv", comment="#")
    for draw in (101, 120):
        write(TESTS / "six.tree", moves(draw), 6)
        u = float(ours("plain", f"file:{(TESTS / 'six.tree').as_posix()}", 0, 0, 0, 100, 0, 1, 1)[0].value[0]) * spread(moves(draw), 6)
        x = old[(old.draw == draw) & (old.stages == 6) & (old.family == "chain")].iloc[0]
        print(f"  draw {draw} at 6 stages: {x.nodes} nodes in topic 44's table; uniform play's NashConv there {x.uniform:.15f}, from our program {u:.15f}")
        assert x.nodes == 32_765 and abs(u - x.uniform) < 1e-12
    print("trees: fine")


def share():
    for stages, batch, marks in ((2, 0, "100,350,800"), (2, 100, "100,350,800"), (6, 100, "100,250")):
        game, (step, pull) = T.tree(5, stages), T.BASES["B"]
        old = table(call(RUNGS, game, step, pull, 0, "hold", "turns", marks.split(",")[-1], batch, 3, marks)[0])
        new = ours("plain", game, step, pull, 1, 100, batch, 3, marks)[0]
        a, b = [x for p, x in zip(old.policy, old["at"]) if p in ("last", "recent")], list(new.value)
        assert a == b, (a, b)
        print(f"  share 100% at {stages} stages, {batch or 'exact'}: the {len(a)} values of t29_rungs with its uniform reference never copied")
    for game, i, batch in ((T.tree(5, 2), 13, 0), (T.tree(5, 2), 4, 100)):
        step, pull = T.BASES["B"]
        _, err = ours("plain", game, step, pull, .05, 100, batch, 3, 230, f"trace={i}:150,230")
        for line in err.splitlines():
            x = eval("[" + line.split(",", 1)[1] + "]")
            t, a, u, eta, _, w, copy, ref, q, old, new = x
            hand = [math.log(.95 * math.exp(c) + .05 / 2) for c in copy]
            z = [(o + eta * a * r + eta * v) / (1 + eta * a) for o, r, v in zip(old, hand, q)]
            total = math.log(sum(map(math.exp, z)))
            z = [v - total for v in z]
            assert u == .05 and max(abs(m - n) for m, n in zip(hand + z, ref + new)) < 1e-13
            print(f"  share 5%, infoset {i}, pass {t}, {batch or 'exact'}: copy {math.exp(copy[0]):.6f} -> reference {math.exp(ref[0]):.6f} (by hand {.95 * math.exp(copy[0]) + .025:.6f}); "
                  f"policy {math.exp(old[0]):.6f} -> {math.exp(new[0]):.6f} (by hand {math.exp(z[0]):.6f})")
    print("share: fine")


def falls():
    print("  pass, pull, share, step as the program used them | worked out here")
    for base, branch in (("B", "keep"), ("B", "pull"), ("B", "share"), ("B", "pull+share"), ("B", "pull+step"), ("A", "pull+share"), ("A", "pull+step")):
        step, pull = T.BASES[base]
        _, err = ours("run", T.tree(2, 2), step, pull, .05, 0, 1, branch, "trace=0:1,2,50,100,199,200")
        lines = [x.split(",")[:5] for x in err.splitlines()]
        assert [x[0] for x in lines] == ["trunk"] * 6 + [f"first:{branch}"] * 6 + [f"second:{branch}"] * 4
        for name, t, *values in lines:
            t, values = int(t), [float(v) for v in values]
            done = 0 if name == "trunk" else 1 if name.startswith("second") else (t - 1) / 199
            hand = [pull * (1 - .8 * done) if "pull" in branch else pull, .05 * .1 ** done if "share" in branch else .05, step * (1 - .8 * done) if "step" in branch else step]
            assert max(abs(v / h - 1) for v, h in zip(values, hand)) < 1e-12, (name, t, values, hand)
            if name.startswith("first") and t != 50 or name.startswith("second") and t == 1:
                print(f"  {base} {name:18} {t:3}  " + "  ".join(f"{v:.7f}" for v in values) + "  |  " + "  ".join(f"{h:.7f}" for h in hand))
    print("falls: fine")


def restart():
    for stages, batch in ((2, 100), (2, 0), (6, 30)):
        game, (step, pull) = T.tree(4, stages), T.BASES["B"]
        whole = ours("run", game, step, pull, .05, batch, 5, ",".join(T.BRANCHES), f"dump={TESTS.as_posix()}")[0]
        states = {b: [policy(f"{p}-{b}", 4, stages)[1] for p in ("first", "second")] for b in T.BRANCHES}
        assert len({tuple(s) for s in states.values()}) == 1                 # as many random numbers in every branch: a traversal's number of draws is fixed here
        for branch, a, u, e in (("keep", pull, .05, step), ("pull", pull / 5, .05, step), ("pull+step", pull / 5, .05, step / 5), ("pull+share", pull / 5, .005, step)):
            alone = ours("second", game, repr(e), repr(a), u, batch, states[branch][0], TESTS / f"first-{branch}.f64")[0]
            part = whole[(whole.what == "second") & (whole.branch == branch)]
            assert list(alone.value) == list(part.value) and len(part) == 10
        last = ours("run", game, step, pull, .05, batch, 5, "pull+step")[0]
        assert list(last.value[2:]) == list(whole[whole.branch == "pull+step"].value) and list(last.value[:2]) == list(whole.value[:2])
        print(f"  {stages} stages, {batch or 'exact'}: the second part alone gives the same 10 readings in 4 branches, pull+step alone the same 12 as after four others; random state after a branch {states['keep']}")
    print("restart: fine")


def nashconv():
    worst = 0
    for draw, stages, batch in ((6, 2, 100), (6, 2, 0), (11, 2, 1000), (4, 6, 100)):
        step, pull = T.BASES["B"]
        d = ours("run", T.tree(draw, stages), step, pull, .05, batch, 2, "keep,pull+share", f"dump={TESTS.as_posix()}")[0]
        R = moves(draw)
        for name, what, branch, t in (("trunk", "trunk", "trunk", "800"), ("second-keep", "second", "keep", "100"), ("second-pull+share", "second", "pull+share", "100")):
            sigma, _ = policy(name, draw, stages)
            said = float(d[(d.what == what) & (d.branch == branch) & (d["pass"] == t) & (d.policy == "avg")].value.iloc[0])
            mine = [nash_by_walk(R, sigma, stages)] + ([nash_by_all(R, sigma)] if stages == 2 else [])
            mine = [m / spread(R, stages) for m in mine]
            worst = max(worst, *(abs(m - said) for m in mine))
            print(f"  draw {draw}, {stages} stages, {batch or 'exact'}, {name}: program {said:.12f}, here " + ", ".join(f"{m:.12f}" for m in mine))
    assert worst < 1e-13
    print(f"nashconv: largest gap {worst:.0e}")


def rewrite():
    """The plan and its amendments as a program: policies as probabilities in dictionaries, values from all 64 plays, geometric averaging written out"""
    N = 2
    keys = [(p, t, h) for k in range(N) for p in (0, 1) for t in (0, 1) for h in itertools.product(itertools.product((0, 1), repeat=2), repeat=k)]
    for draw, base in ((8, "B"), (9, "A")):
        R, (step, pull) = moves(draw), T.BASES[base]
        plays, width = list(ends(R, N)), spread(R, N)

        def values(p, x):
            """Each infoset's two action values given that it was reached, and how often it is reached (all players)"""
            top, reach, real = {k: [0., 0.] for k in keys if k[0] == p}, {k: 0. for k in keys if k[0] == p}, {k: 0. for k in keys if k[0] == p}
            for *t, h, u in plays:
                u = 2 * u / width * (1 - 2 * p)
                his = .25 * math.prod(x[1 - p, t[1 - p], h[:k]][h[k][1 - p]] for k in range(N))
                own = [x[p, t[p], h[:k]][h[k][p]] for k in range(N)]
                for k in range(N):
                    key = p, t[p], h[:k]
                    top[key][h[k][p]] += his * math.prod(own[k + 1:]) * u
                    # each of the 4^(N-k-1) * 2 plays through an action here carries the chance of what follows
                    share = his * math.prod(own[k + 1:])
                    if h[k][p] == 0:
                        reach[key] += share
                        real[key] += share * math.prod(own[:k])
            return {k: [v / reach[k] for v in top[k]] for k in top}, real

        def passes(x, copy, n, settings, copy_at, marks=()):
            total, out = {k: [0., 0.] for k in keys}, {}
            for t in range(1, n + 1):
                a, u, e = settings(t)
                for p in (0, 1):
                    q, _ = values(p, x)
                    new = {}
                    for k in q:
                        z = [(x[k][i] * ((1 - u) * copy[k][i] + u / 2) ** (e * a) * math.exp(e * q[k][i])) ** (1 / (1 + e * a)) for i in (0, 1)]
                        new[k] = [v / sum(z) for v in z]
                    x = {**x, **new}
                if t in copy_at:
                    copy = x
                for p, ty, h in keys:
                    got = math.prod(x[p, ty, h[:j]][h[j][p]] for j in range(len(h)))
                    total[p, ty, h] = [.99 * s + got * v for s, v in zip(total[p, ty, h], x[p, ty, h])]
                if t in marks or t == n:
                    out[t] = {k: [v / sum(s) for v in s] for k, s in total.items()}, x
            return out

        def nash(x):
            sigma = np.zeros(2 * len(keys))
            for (p, ty, h), v in x.items():
                sigma[slot(p, h, ty, N):][:2] = v
            return nash_by_all(R, sigma) / width
        half = {k: [.5, .5] for k in keys}
        d = ours("run", T.tree(draw, 2), step, pull, .05, 0, 1, ",".join(T.BRANCHES))[0]
        d["value"] = d.value.astype(float)
        said = {k: v for k, v in zip(zip(d.what, d.branch, d["pass"].astype(int), d.policy), d.value)}
        mine = {}
        trunk, last = passes(half, half, 800, lambda t: (pull, .05, step), range(100, 801, 100))[800]
        mine["trunk", "trunk", 800, "avg"], mine["trunk", "trunk", 800, "last"] = nash(trunk), nash(last)
        for b in T.BRANCHES:
            to = lambda t: (pull * (1 - .8 * (t - 1) / 199 * ("pull" in b)), .05 * .1 ** ((t - 1) / 199 * ("share" in b)), step * (1 - .8 * (t - 1) / 199 * ("step" in b)))
            mid, last = passes(trunk, trunk, 200, to, (100,))[200]
            mine["first", b, 200, "avg"], mine["first", b, 200, "last"] = nash(mid), nash(last)
            for t, (avg, last) in passes(mid, mid, 100, lambda t: to(200), (), (20, 40, 60, 80, 100)).items():
                mine["second", b, t, "avg"], mine["second", b, t, "last"] = nash(avg), nash(last)
            if b == "keep":
                by = {}
                for p in (0, 1):
                    q, real = values(p, avg)
                    for k in q:
                        by.setdefault(len(k[2]) + 1, []).append((real[k], abs(q[k][0] - q[k][1])))
                for k, v in {0: by[1] + by[2], **by}.items():
                    mine["gap", "keep", k, "avg"] = sum(w * g for w, g in v) / sum(w for w, _ in v)
        assert mine.keys() == said.keys() and len(mine) == 2 + 5 * 12 + 3
        gap = max(abs(mine[k] - said[k]) for k in mine)
        print(f"  draw {draw}, base {base}: {len(mine)} numbers, largest difference {gap:.0e}; e.g. pull+share at 60: {said['second', 'pull+share', 60, 'avg']:.10f} and {mine['second', 'pull+share', 60, 'avg']:.10f}; "
              f"gaps {[round(mine['gap', 'keep', k, 'avg'], 6) for k in (0, 1, 2)]}")
        assert gap < 1e-10
    print("rewrite: fine")


if __name__ == "__main__":
    T.idle()
    for f in [same, trees, share, falls, restart, nashconv, rewrite]:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            begun = time.time()
            f()
            print(f"  ({time.time() - begun:.1f} s)", flush=True)
    used = sum(CPU) + time.process_time()
    with open(T.HOME / "spent.csv", "a") as f:
        f.write(f"tests,{used:.3f},{len(CPU)}\n")
    print(f"{used:.1f} core-seconds, {len(CPU)} calls")
