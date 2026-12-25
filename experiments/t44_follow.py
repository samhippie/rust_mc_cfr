"""Topic 44, follow-ups F1 (length at 100 visits a node) and F3 (the late partner with a new average)

    python experiments/t44_follow.py build     compiles t44_sampled.rs to its own binary, t44_follow.exe on F:                         (2 seconds)
    python experiments/t44_follow.py selftest  the verdicts on made-up numbers
    python experiments/t44_follow.py test      F3's binary before its runs: old commands and arms, the moment at 0 and never, a separate sum      (2 minutes)
    python experiments/t44_follow.py late      F3's runs, draws 191 to 230; only after a test that held                               (6 minutes)
    python experiments/t44_follow.py length    F1's runs, draws 101 to 140 at 4 and 8 stages                                         (10 minutes)
    python experiments/t44_follow.py check     both against the stored rows, bit for bit, and one run of each once more
    python experiments/t44_follow.py tables    results/t44-follow-length.csv, t44-follow-late.csv, t44-follow-tables.md; needs every run and a check that held

Lines and amendments 1, 4 and 5: research_topics_3/review/follow-ups.md in claude-scratch. A stage that is stopped goes on where it was. One process at a time, at idle
priority; nothing starts while the ML session's training runs (a log.jsonl written in the last 3 minutes) or after 42 core-minutes. No stage before `tables` prints a loss.

F1. Topic 44's part 1 (t44_length.py) with more work: the same binary, games, arms and seeds, run on to a work of 100. P1: batch 1,000. P1b: 0.15 traversals a node. The
number is the average strategy's NashConv at eight stages over that at four. VERDICT: the geometric mean over the 40 draws, P1b, seed 1, work 100. At most 2: "about
doubles, up to 100 visits". Above 2: "keeps growing with the work". Beside it whether the 90% band (10,000 redrawings of the draws, as in part 1) contains 2. GROWTH TEST:
that ratio at 100 over the same at 30, on the same draws. It has grown if the whole band is above 1 (set before the runs).

F3. Topic 44's part 4 (t44_part4.py) with two more arms, described in t44_sampled.rs: `late+new` and `25%+new` are `late` and `25%` with the average policies of the two
players with little memory set to nothing before the first pairing-step that begins at or past a work of 1,000. Loss: % of uniform play's NashConv, average policy.
VERDICT: `late+new` over the stored `25%` at 3,000, counts, seed 1, 40 draws. At most 1.1 both in the ratio of means and in the ratio of medians: "it can come in at any
time". At least 1.2 in both: "early training matters". Else undecided. If it is the first, but `late+new` over `25%+new` isn't at most 1.1 in both as well, then "it can
come in at any time" isn't shown (amendment 4). Bands: 90%, 20,000 resamplings of the draws. Differences of 0.01 points or less count as the same.

t44-follow-length.csv, a row a run and checkpoint: draw, stages, nodes, arm, batch, seed, target, steps, touches, work, nash_conv, nash_conv_last, uniform.
t44-follow-late.csv, the same: memory, arm, seed, draw, target, steps_c, steps_x1, steps_x2, touches, average1, average2, last1, last2, uniform.
"""

import csv
import io
import json
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t44_length as L
import t44_part4 as P
import t44_sampled as T
from chain import moves, write
from t37_rare import processor

RESULTS, HOME = T.RESULTS, T.HOME.parent / "follow"
EXE, PARTS, TREES = HOME / "t44_follow.exe", HOME / "parts", HOME / "trees"
T.TREES = TREES                                                             # its payoff files belong here now
MOST = 42 * 60
LENGTHS, ARMS, TARGETS = (8, 4), ("P1", "P1b"), (10, 30, 100)
DRAWS, MARKS = P.DRAWS, P.WORK
NEW = {"25%+new": "25+new", "late+new": "late+new"}
OF = {"25%+new": "25%", "late+new": "late"}                                 # the stored arm with the same learning
GAINS = ("average1", "average2", "last1", "last2")
SEEN = {"length": {(1, 30): 1.71, (2, 30): 1.64}, "pilot": 1.83, "fixed": {(1, 30): 1.00, (2, 30): 0.97}, "late": (1.32, 1.41, 1.29)}                          # seed 1, means and medians; seed 2, means


# ---------------------------------------------------------------- runs


def spent():
    f = HOME / "cost.jsonl"
    return sum(json.loads(x)["cpu"] for x in f.read_text().splitlines()) if f.exists() else 0


def paid(what, cpu, wall=0.0):
    with open(HOME / "cost.jsonl", "a") as f:
        f.write(json.dumps(dict(what=what, at=time.strftime("%H:%M:%S"), wall=round(wall, 3), cpu=round(cpu, 3))) + "\n")


def go(what, *args):
    """One process at idle priority: what it printed"""
    if L.training() < 180:
        raise SystemExit("a training of the ML session is running: nothing started")
    if spent() > MOST:
        raise SystemExit("42 core-minutes are used up")
    start = time.time()
    p = subprocess.Popen([*map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=0x40)
    out, err = p.communicate()
    paid(what, processor(p), time.time() - start)
    if p.returncode:
        raise RuntimeError(f"{what}: {err[-400:]}")
    return out


def part(name, make):
    """A finished part isn't made again"""
    f = PARTS / f"{name}.csv"
    if not f.exists():
        f.with_suffix(".tmp").write_text(make(), newline="\n")
        f.with_suffix(".tmp").replace(f)
    return f.read_text()


def table(text):
    return list(csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#")))


# ---------------------------------------------------------------- F1


def tree(draw, n):
    p = TREES / f"chain-{draw}-{n}.tree"
    if not p.exists():
        write(p.with_suffix(".tmp"), moves(draw), n)
        p.with_suffix(".tmp").replace(p)
    return f"file:{p.as_posix()}"


def lab(what, draws, n, arm, *more, seeds="1-2"):
    nodes = L.size(n, 1)
    return go(what, L.LAB, "run", "--games", ",".join(tree(d, n) for d in draws), "--algos", L.RULE, "--est", L.EST, "--batch", f"{L.batch(arm, nodes)}/hold:10", "--seeds", seeds,
              "--touches", TARGETS[-1] * nodes, "--first", TARGETS[0] * nodes, "--points", 1, *more, "--jobs", 1)


def middle(n):
    """Part 1's last mark as a checkpoint on the way"""
    return "--at", TARGETS[1] * L.size(n, 1)


def length_parts():
    draws = list(L.DRAWS)
    return [(f"length-{arm}-{n}-{draws[i]}", draws[i:i + k], n, arm) for n, k in ((8, 8), (4, 40)) for arm in ARMS for i in range(0, 40, k)]


def length():
    for name, draws, n, arm in length_parts():
        part(name, lambda: lab(name, draws, n, arm, *middle(n)))
        print(f"{name} is there, {spent() / 60:.1f} core-minutes so far", flush=True)


def drawn(row):
    return int(row["game"].split("chain-")[1].split("-")[0])


def length_rows(old=False):
    """{(arm, stages, draw, seed, target): raw row}, from the parts here or from part 1's"""
    out = {}
    for n in LENGTHS:
        for arm in ARMS:
            files = sorted((L.HOME / "parts").glob(f"chain-{arm}-{n}-*.csv")) if old else [PARTS / f"{x[0]}.csv" for x in length_parts() if x[2:] == (n, arm)]
            for r in (r for f in files for r in table(f.read_text())):
                work = int(r["touches"]) / L.size(n, 1)
                target = min(TARGETS, key=lambda w: abs(np.log(work / w)))
                assert (arm, n, drawn(r), int(r["seed"]), target) not in out and 1 <= work / target < 1.01
                out[arm, n, drawn(r), int(r["seed"]), target] = r
    assert len(out) == 2 * 2 * 40 * 2 * (2 if old else 3)
    return out


# ---------------------------------------------------------------- F3


def shares(what, draw, marks, *arms, seed=1, exe=EXE):
    return go(what, exe, "shares", T.leaves(6, draw), 6, seed, ",".join(map(str, marks)), *arms)


def make_late(d):
    return shares(f"late-{d}", d, MARKS, *(f"{m}:{s}" for m in ("counts", "last2") for s in NEW.values()))


def late():
    assert (HOME / "test.txt").read_text() == "holds", "the test comes first"
    for d in DRAWS:
        part(f"late-{d}", lambda: make_late(d))
    print(f"all {len(DRAWS)} parts of F3 are there, {spent() / 60:.1f} core-minutes so far", flush=True)


def stored(d, seed=1):
    """Part 4's raw rows of a draw: {(memory, share, target): row}"""
    return {(r["memory"], r["share"], int(r["target"])): r for r in table((P.PARTS / f"run-{d}-{seed}.csv").read_text())}


def test():
    held = []

    def say(name, ok, more=""):
        held.append(bool(ok))
        print("holds" if ok else "FAILS", name, more, flush=True)

    # part 4's own runs once more, all old arms up to 3,000 (seed 2: last2 and full memory up to 300)
    for d, seed in ((191, 1), (213, 2)):
        text, cpu = "", 0
        for marks, arms in [(MARKS, P.ORDER)] if seed == 1 else [(MARKS, P.ORDER[:3]), (MARKS[:4], P.ORDER[3:])]:
            more = shares("test, old arms", d, marks, *(f"{m}:{P.ARMS[a]}" for m, a in arms), seed=seed)
            text += more.split("\n", 1)[1] if text else more
        say(f"old arms, draw {d}, seed {seed}:", text == (P.PARTS / f"run-{d}-{seed}.csv").read_text(), f"{text.count(chr(10)) - 1} rows, the same text as part 4's")
    # the other commands, against part 4's binary
    r, maps, n = np.random.default_rng(5), T.memory().states("counts", 4), 4
    wide = [T.expand([r.dirichlet((1, 1), (1, x.max() + 1, 2)) for x in m], m) for m in (maps, maps, T.memory().states("all", 4), T.memory().states("all", 4))]
    two, four = TREES / "two.f64", TREES / "four.f64"
    np.concatenate(wide[:2]).astype("<f8").tofile(two)
    np.concatenate(wide).astype("<f8").tofile(four)
    leaf, out, said = T.leaves(n, 12), TREES / "out.f64", {}
    for exe in (P.EXE, EXE):
        x = said[exe] = [go("test, old commands", exe, "run", leaf, n, "1,2", "100,1000", "counts,all", "all,counts", "last2,last2", "all,all"),
                         go("test, old commands", exe, "score", leaf, n, two), go("test, old commands", exe, "apart", leaf, n, 1, "1000,40000", "last2")]
        for c in (("policy", leaf, n, 1, 300, "counts,last2", out), ("probe", leaf, n, 1, 20000, "counts,counts", two, out), ("mixed", leaf, n, 1, 500, "counts:25", four, out)):
            go("test, old commands", exe, *c)
            x.append(out.read_bytes())
            out.unlink()
    for name, a, b in zip(("run", "score", "apart", "policy", "probe", "mixed"), *said.values()):
        say(f"old command {name}, against part 4's binary:", a == b and len(a) > 20)
    # the moment at 0 or never, against part 4's rows
    same = {"late+new@0": "25", "late+new@never": "0", "25+new@0": "25", "25+new@never": "25"}
    for d, marks in ((191, MARKS), (205, MARKS[:5]), (230, MARKS[:5])):
        old, text = stored(d), shares("test, moments", d, marks, *(f"{m}:{s}" for m in ("counts", "last2") for s in same))
        new = table(text)
        # `shares` prints the share without its moment, so the rows are told apart by their order
        names = [(m, s, w) for m in ("counts", "last2") for s in same for w in marks]
        assert len(new) == len(names) == 8 * len(marks)
        bad = [k for k, x in zip(names, new) if not all(x[c] == old[k[0], same[k[1]], k[2]][c] for c in ("steps_c", "steps_x1", "steps_x2", "touches", *GAINS)) or x["memory"] != k[0] or int(x["target"]) != k[2]]
        say(f"moment at 0 and never, draw {d}:", not bad, f"{len(new)} rows equal to 25%'s and the copy's, bit for bit; not: {bad}")
    # the separate sum
    for stages, draw, memory, share, work, moment in ((3, 1, "counts", "late", 200, 90), (3, 2, "last2", "25", 200, 90), (4, 3, "counts", "25", 60, 25), (4, 12, "last2", "late", 60, 25)):
        whole, after, learned = replica(stages, draw, memory, share, work, moment)
        out = TREES / "average.f64"
        off = []
        for s, mine in ((f"{share}@{moment}", whole), (f"{share}+new@{moment}", after)):
            go("test, separate sum", EXE, "average", T.leaves(stages, draw), stages, 1, work, f"{memory}:{s}", out)
            off.append(np.abs(np.fromfile(out, "<f8") - mine).max())
        apart = np.abs(whole - after).max()
        say(f"a separate sum, {stages} stages, draw {draw}, {memory}, {share}, work {work}, moment {moment}:", max(off) < 1e-9 and apart > 0.01 and learned > 2,
            f"off by {off[1]:.1e} for the later part, {off[0]:.1e} for the whole; the two differ by up to {apart:.2f}; {learned} iterations")
    (HOME / "test.txt").write_text("holds" if all(held) else "fails")
    print("TEST", "holds" if all(held) else "FAILS", f"({spent() / 60:.1f} core-minutes so far)")


def replica(n, draw, memory, share, work, moment):
    """The sampled rule written once more, a dictionary a table, for a small game and seed 1. Every addition to an average is written down with the nodes visited before it;
    the averages are summed up afterwards, from all of them and from those since the moment. Both players', in the binary's order.
    One line follows the binary's order of adding: written as a division by s[a], the value at the other player's nodes differs in the last digit, a regret that should be 0
    isn't, and draw 12 at four stages ends elsewhere (seen in the first version, whose other three games agreed)"""
    leaf, mask, golden = np.fromfile(T.leaves(n, draw), "<f8"), 2 ** 64 - 1, 0x9e3779b97f4a7c15

    def generator(x):                                                       # xoshiro256++ after splitmix64
        s = []
        for _ in range(4):
            x = (x + golden) & mask
            z = ((x ^ x >> 30) * 0xbf58476d1ce4e5b9) & mask
            z = ((z ^ z >> 27) * 0x94d049bb133111eb) & mask
            s.append(z ^ z >> 31)
        turn = lambda v, k: (v << k | v >> 64 - k) & mask                   # noqa: E731
        while True:
            yield (turn((s[0] + s[3]) & mask, 23) + s[0]) & mask
            t = s[1] << 17 & mask
            s[2] ^= s[0]
            s[3] ^= s[1]
            s[1] ^= s[2]
            s[0] ^= s[3]
            s[2] ^= t
            s[3] = turn(s[3], 45)

    def starts():
        g, out = generator(1 ^ 0x6576656e64726177), {}
        out["deal", 0], out["deal", 1] = next(g), next(g)

        def below(player, types, h):
            if len(h) < n:
                out[(types, h), player] = next(g)
                for a in (0, 1):
                    out[(types, h, a), player] = next(g)
                    for b in (0, 1):
                        below(player, types, h + ((a, b),))
        for player in (0, 1):
            for types in range(4):
                below(player, types, ())
        return out

    def state(full, h):
        return h if full else h[-2:] if memory == "last2" else tuple(sorted(h))

    nodes = L.size(n, 1)
    later = ["C", "C", "C", "X1", "X2"]
    order, at = ["C"] if share == "late" else later, 0
    seats = {"C": ("S1", "S2"), "X1": ("S1", "F2"), "X2": ("F1", "S2")}
    points, base, count = {c: starts() for c in seats}, {c: {} for c in seats}, dict.fromkeys(seats, 0)
    regrets, seen, log = {}, {}, []                                         # a table's regrets and the iteration they are discounted up to, by (who, stage, type, state)
    visited, clock, changed = 0, 0, share != "late"

    def draw_at(c, node, player, probs):
        x = (points[c][node, player] >> 11) / 2 ** 53
        points[c][node, player] = (points[c][node, player] + golden) & mask
        possible = [i for i, p in enumerate(probs) if p > 0]
        for i in possible[:-1]:
            if x < probs[i]:
                return i
            x -= probs[i]
        return possible[-1]

    def strategy(key, t):
        r = regrets.setdefault(key, [0.0, 0.0])
        for i in range(seen.get(key, t), t):
            r[:] = [v * (i ** 2 / (i ** 2 + 1) if v > 0 else i ** 0.5 / (i ** 0.5 + 1)) for v in r]
        seen[key] = t
        plus = [max(v, 0.0) for v in r]
        return [v / sum(plus) for v in plus] if sum(plus) > 0 else [0.5, 0.5]

    goal, since = np.ceil(work * nodes), np.ceil(moment * nodes)
    renewed = None                                                          # the place in the log where the new average begins
    while visited < goal:
        c = order[at]
        if count[c] % 20 == 0 and visited >= since:
            renewed = len(log) if renewed is None else renewed
            if not changed:
                order, at, changed = later, 0, True
                c = order[0]
        player, held = count[c] // 10 % 2, {} if count[c] % 10 == 0 else held
        t = clock // 2000 + 1
        deal = draw_at(c, "deal", player, [0.25] * 4)
        kinds, h, ratio, path = (deal >> 1, deal & 1), (), 1.0, []
        for k in range(n):
            pair = []
            for p in (0, 1):
                who, node = seats[c][p], (deal, h, *pair)
                key = (who, k, kinds[p], state(who[0] == "F", h))
                s = strategy(key, t)
                if p == player:
                    probs = [0.3 + 0.4 * v for v in s]
                    a = draw_at(c, node, player, probs)
                    path.append((node, key, s, a, ratio, probs[a]))
                    ratio /= probs[a]
                else:
                    log.append((visited, key, [t * ratio * v for v in s]))
                    a = draw_at(c, node, player, s)
                    path.append((node, None, s, a, None, None))
                pair.append(a)
            h += (tuple(pair),)
        value = leaf[sum((2 * a + b) * 4 ** (n - 1 - i) for i, (a, b) in enumerate(h)) * 4 + deal]
        for node, key, s, a, ratio, q in reversed(path):
            b = base[c].setdefault(node, [0.0, 0.0])
            if key:
                q_values = list(b)
                q_values[a] = b[a] + (value - b[a]) / q
                b[a], value = value, s[0] * q_values[0] + s[1] * q_values[1]
                add = held.setdefault(key, [0.0, 0.0])
                for x in (0, 1):
                    add[x] += ratio * (1 - 2 * player) * (q_values[x] - value)
            else:                                                           # in the binary's order of adding, see above
                b[a], value = value, s[0] * b[0] + s[1] * b[1] + value - b[a]
        visited, count[c], clock = visited + 2 * n + 2, count[c] + 1, clock + (seats[c][player][0] == "S")
        if count[c] % 10 == 0:
            for key, add in held.items():
                regrets[key] = [x + y for x, y in zip(regrets[key], add)]
        if count[c] % 20 == 0:
            at = (at + 1) % len(order)

    def average(entries):
        sums = {}
        for _, key, add in entries:
            x = sums.setdefault(key, [0.0, 0.0])
            x[0], x[1] = x[0] + add[0], x[1] + add[1]
        out = []
        for p, who in enumerate(("S1", "S2")):
            for k in range(n):
                for i in range(4 ** k):
                    h = tuple(((i >> 2 * (k - 1 - j) & 3) >> 1, i >> 2 * (k - 1 - j) & 1) for j in range(k))
                    for kind in (0, 1):
                        x = sums.get((who, k, kind, state(False, h)), [0.0, 0.0])
                        out += [v / sum(x) for v in x] if sum(x) > 0 else [0.5, 0.5]
        return np.array(out)

    assert all(x[0] < since + 20 * (2 * n + 2) for x in log[:renewed]) and all(x[0] >= since for x in log[renewed:]) and 0 < renewed < len(log)
    return average(log), average(log[renewed:]), clock // 2000 + 1


# ---------------------------------------------------------------- checks


def check():
    held = []

    def say(name, ok, more=""):
        held.append(bool(ok))
        print("holds" if ok else "FAILS", name, more, flush=True)

    new, old = length_rows(), length_rows(old=True)
    same = ("steps", "touches", "nash_conv", "nash_conv_last", "value", "rule", "estimator", "batch", "nc_mode")
    bad = [k for k, r in old.items() if any(r[c] != new[k][c] for c in same)]
    say("F1: the rows at 10 and 30 against part 1's raw rows:", not bad and len(old) == 640, f"{len(old) - len(bad)} of {len(old)} the same text")
    for arm, d in (("P1b", 140), ("P1", 101)):
        for name, more in (("again, alone", middle(8)), ("without the checkpoint at 30", ())):
            rows, marks = table(lab("check, F1 again", [d], 8, arm, *more)), TARGETS if more else (10, 100)
            assert len(rows) == 2 * len(marks)
            ok = all(r[c] == new[arm, 8, d, int(r["seed"]), w][c] for r, w in zip(rows, marks * 2) for c in same)
            say(f"F1: {arm}, eight stages, draw {d}, both seeds, {name}:", ok, f"{len(rows)} rows")
    work = [int(r["touches"]) / L.size(k[1], 1) / k[4] - 1 for k, r in new.items()]
    say("F1: the work reached:", min(work) >= 0 and max(work) < 0.01, f"up to {100 * max(work):.2f}% past the mark")

    lasts, before, steps, moved, n = [], [], [], [], 0
    for d in DRAWS:
        old = stored(d)
        for r in table((PARTS / f"late-{d}.csv").read_text()):
            k, n = (r["memory"], r["share"].removesuffix("+new"), int(r["target"])), n + 1
            lasts.append(all(r[c] == old[k][c] for c in ("last1", "last2")))
            steps.append(all(r[c] == old[k][c] for c in ("steps_c", "steps_x1", "steps_x2", "touches")))
            (before if k[2] <= 1000 else moved).append(all(r[c] == old[k][c] for c in ("average1", "average2")))
    assert n == 40 * 4 * 6
    say("F3: the last iterates against part 4's:", all(lasts), f"{sum(lasts)} of {n} rows the same text, 160 of them at 3,000")
    say("F3: traversals and nodes against part 4's:", all(steps), f"{sum(steps)} of {n}")
    say("F3: the averages up to 1,000 against part 4's:", all(before) and len(before) == 800, f"{sum(before)} of {len(before)}")
    say("F3: the averages at 3,000 are others:", not any(moved) and len(moved) == 160, f"{sum(not x for x in moved)} of {len(moved)}")
    d = 210
    say(f"F3: draw {d} again:", make_late(d) == (PARTS / f"late-{d}.csv").read_text(), "all four arms, bit for bit")
    (HOME / "check.txt").write_text("holds" if all(held) else "fails")
    print("CHECK", "holds" if all(held) else "FAILS", f"({spent() / 60:.1f} core-minutes so far)")


# ---------------------------------------------------------------- the verdicts


def verdict_length(ratio, low, high):
    said = "about doubles, up to 100 visits" if ratio <= 2 else "keeps growing with the work"
    return said, "the band contains 2" if low <= 2 <= high else "the band doesn't contain 2"


def verdict_growth(low, high):
    return "grown from 30 to 100" if low > 1 else "shrunk from 30 to 100" if high < 1 else "no growth shown from 30 to 100"


def verdict_late(means, medians, control):
    """`control`: the ratios of means and of medians with both averages new"""
    if means <= 1.1 and medians <= 1.1:
        return "it can come in at any time" if max(control) <= 1.1 else "at most 1.1, but the control isn't: \"it can come in at any time\" isn't shown"
    return "early training matters" if means >= 1.2 and medians >= 1.2 else "undecided"


def selftest():
    a, b = "about doubles, up to 100 visits", "keeps growing with the work"
    for x, want in (((2, 1.8, 2.2), (a, "the band contains 2")), ((2.0001, 1.8, 2.2), (b, "the band contains 2")), ((1.7, 1.5, 1.9), (a, "the band doesn't contain 2")), ((2.5, 2.1, 3), (b, "the band doesn't contain 2"))):
        assert verdict_length(*x) == want, x
    assert [verdict_growth(*x) for x in ((1.01, 1.3), (0.99, 1.3), (0.8, 0.99))] == ["grown from 30 to 100", "no growth shown from 30 to 100", "shrunk from 30 to 100"]
    c, e, u = "it can come in at any time", "early training matters", "undecided"
    for x, want in (((1.1, 1.1, (1.1, 1)), c), ((1.0, 1.11, (1, 1)), u), ((1.11, 1.0, (1, 1)), u), ((1.2, 1.2, (1, 1)), e), ((1.2, 1.19, (1, 1)), u), ((1.19, 1.3, (1, 1)), u), ((1.3, 1.0, (1, 1)), u), ((1.15, 1.15, (1, 1)), u),
                    ((0.9, 0.9, (1.0, 1.1)), c)):
        assert verdict_late(*x) == want, x
    assert all("isn't shown" in verdict_late(1.0, 1.0, x) for x in ((1.2, 1.0), (1.0, 1.2)))
    # the numbers they are given: games whose ratio is known
    r = np.random.default_rng(1)
    four30, four100 = np.exp(r.normal(size=(2, 40)))
    t = {(4, 30): four30, (8, 30): 1.5 * four30, (4, 100): four100, (8, 100): 2.4 * four100 * np.exp(np.tile([0.3, -0.3], 20))}
    geo, med, each = growth(t[4, 100], t[8, 100])
    assert abs(geo[0] - 2.4) < 1e-12 and geo[1] < 2.4 < geo[2] and abs(np.exp(np.log(each).mean()) - 2.4) < 1e-12
    assert abs(med[0] - np.median(t[8, 100]) / np.median(four100)) < 1e-12
    more = twice(t)
    assert abs(more[0] - 1.6) < 1e-12 and 1.4 < more[1] < 1.6 < more[2] < 1.8 and verdict_growth(*more[1:]) == "grown from 30 to 100"
    a, b = np.array([1.0, 2, 3, 10]), np.array([1.0, 1, 4, 10.005])
    assert P.ratios(a, b)["means"][0] == a.mean() / b.mean() and P.ratios(a, b)["medians"][0] == 1.0 and pairs(a, b) == (1, 1, 2)
    print("the verdicts say what they should on 18 made-up cases, and the ratios behind them are right on games whose ratio is known")


# ---------------------------------------------------------------- tables


def redraw(n, reps=10_000):
    return np.random.default_rng(44).integers(n, size=(reps, n))            # as t44_length.numbers


def growth(short, long):
    """Long over short: the geometric mean of the draws' ratios and the ratio of medians, each with its band, and every draw's ratio"""
    x, i = np.log(long / short), redraw(len(short))
    geo = np.exp([x.mean(), *np.quantile(x[i].mean(1), (.05, .95))])
    med = np.median(long) / np.median(short), *np.quantile(np.median(long[i], 1) / np.median(short[i], 1), (.05, .95))
    return tuple(geo), med, np.exp(x)


def twice(t):
    """The geometric ratio at 100 over the one at 30, with its band"""
    x = np.log(t[8, 100] / t[4, 100]) - np.log(t[8, 30] / t[4, 30])
    return tuple(np.exp([x.mean(), *np.quantile(x[redraw(len(x))].mean(1), (.05, .95))]))


def pairs(a, b):
    """On how many draws a loses less, more, and the same within 0.01 points"""
    return int((a < b - P.FLOOR).sum()), int((a > b + P.FLOOR).sum()), int((np.abs(a - b) <= P.FLOOR).sum())


def show(v):
    return f"**{v[0]:.3f}** ({v[1]:.3f} to {v[2]:.3f})"


def tables():
    assert (HOME / "check.txt").read_text() == "holds", "the check comes first"
    out = ["# Topic 44, follow-ups F1 and F3: tables", "", "Made by `python experiments/t44_follow.py tables`; the words and the lines are explained in that script. In brackets 90% bands over the draws."]
    row = lambda *c: out.append("| " + " | ".join(str(v) for v in c) + " |")                                                       # noqa: E731
    head = lambda *c: (out.append(""), row(*c), row(*["---"] * len(c)))                                                            # noqa: E731

    # F1
    old = pd.read_csv(RESULTS / "t44-length.csv")
    uniform = old[old.family == "chain"].drop_duplicates(["draw", "stages"]).set_index(["draw", "stages"]).uniform
    d = pd.DataFrame([dict(draw=w, stages=n, nodes=L.size(n, 1), arm=arm, batch=L.batch(arm, L.size(n, 1)), seed=s, target=t, steps=int(r["steps"]), touches=int(r["touches"]),
                           work=int(r["touches"]) / L.size(n, 1), nash_conv=float(r["nash_conv"]), nash_conv_last=float(r["nash_conv_last"]), uniform=uniform[w, n])
                      for (arm, n, w, s, t), r in length_rows().items()]).sort_values(["arm", "stages", "draw", "seed", "target"], ignore_index=True)
    d.to_csv(RESULTS / "t44-follow-length.csv", index=False, lineterminator="\n")
    x = {k: v.sort_values("draw").nash_conv.values for k, v in d.groupby(["arm", "seed", "stages", "target"])}
    assert all(len(v) == 40 for v in x.values())
    whole = np.log(uniform.xs(8, level=1) / uniform.xs(4, level=1)).mean()
    geo, _, _ = growth(x["P1b", 1, 4, 100], x["P1b", 1, 8, 100])
    more = twice({(n, t): x["P1b", 1, n, t] for n in (4, 8) for t in (30, 100)})
    said, contains = verdict_length(*geo)
    out += ["", "## F1: eight stages over four at a work of 100", "",
            f"**Verdict, by rule: \"{said}\"; {contains}.** Growing batch (P1b), seed 1, geometric mean over 40 draws: {show(geo)}.",
            f"The growth test: {verdict_growth(*more[1:])}, {show(more)} times the ratio at 30.",
            f"Seen before the runs: {SEEN['length'][1, 30]} (seed 1) and {SEEN['length'][2, 30]} (seed 2) at 30, {SEEN['pilot']} in the pilot at 100, seven stages over four; "
            f"fixed batch {SEEN['fixed'][1, 30]:.2f} and {SEEN['fixed'][2, 30]:.2f} at 30."]
    head("Arm", "Random seed", "Work", "Geometric mean of the ratio", "Ratio of medians", "Median NashConv, four and eight stages", "Smallest, median, largest ratio", "Draws above 2, above 3", "Geometric mean over uniform play's growth")
    for arm in ("P1b", "P1"):
        for s in (1, 2):
            for t in TARGETS:
                a, b = x[arm, s, 4, t], x[arm, s, 8, t]
                g, m, each = growth(a, b)
                row(f"{arm}, {'growing' if arm == 'P1b' else 'fixed'} batch", f"{s}{', decides' if (arm, s, t) == ('P1b', 1, 100) else ''}", t, show(g), show(m), f"{np.median(a):.4f}, {np.median(b):.4f}",
                    f"{each.min():.2g}, {np.median(each):.2g}, {each.max():.2g}", f"{(each > 2).sum()}, {(each > 3).sum()}", f"{g[0] / np.exp(whole):.3f}")
    head("The ratio at 100 over the ratio at 30", "Random seed", "Geometric mean", "By rule", "Draws whose ratio rose")
    for arm in ("P1b", "P1"):
        for s in (1, 2):
            t = {(n, w): x[arm, s, n, w] for n in (4, 8) for w in (30, 100)}
            m = twice(t)
            row(arm, s, show(m), verdict_growth(*m[1:]), f"{(t[8, 100] / t[4, 100] > t[8, 30] / t[4, 30]).sum()} of 40")
    head("NashConv falls from 30 to 100, geometric mean over the draws", "Random seed", "Four stages", "Eight stages", "Batches by 100, four and eight stages")
    for arm in ("P1b", "P1"):
        for s in (1, 2):
            y = d[(d.arm == arm) & (d.seed == s) & (d.target == 100)]
            row(arm, s, *(f"to {np.exp(np.log(x[arm, s, n, 100] / x[arm, s, n, 30]).mean()):.3f} times" for n in (4, 8)), ", ".join(f"{(y[y.stages == n].steps / y[y.stages == n].batch).median():.0f}" for n in (4, 8)))

    # F3
    raw = pd.concat([pd.read_csv(P.PARTS / f"run-{w}-1.csv", dtype={"share": str}).assign(draw=w) for w in DRAWS] + [pd.read_csv(PARTS / f"late-{w}.csv").assign(draw=w) for w in DRAWS], ignore_index=True)
    names = {v: k for k, v in {**P.ARMS, **NEW}.items()}
    raw["arm"], raw["uniform"] = raw.share.map(names), raw.draw.map(T.uniform(6, DRAWS))
    raw[raw.arm.isin(NEW)].sort_values(["memory", "arm", "draw", "target"])[["memory", "arm", "seed", "draw", "target", "steps_c", "steps_x1", "steps_x2", "touches", *GAINS, "uniform"]].to_csv(
        RESULTS / "t44-follow-late.csv", index=False, lineterminator="\n")
    y = raw.assign(loss=100 * (raw.average1 + raw.average2) / raw.uniform).pivot(index="draw", columns=["memory", "arm", "target"], values="loss")
    assert len(y) == 40 and not y[["counts", "last2"]].isna().any().any()
    end = lambda m, a: y[m, a, 3000].values                                                                                         # noqa: E731
    both = [("late+new", "25%", "the verdict"), ("late+new", "25%+new", "both averages new"), ("25%+new", "25%", "what the new average does for 25%"), ("late+new", "late", "what it does for late"), ("late", "25%", "seen before: P14")]
    r = {(m, a, b): P.ratios(end(m, a), end(m, b)) for m in ("counts", "last2") for a, b, _ in both}
    point = lambda m, a, b: tuple(r[m, a, b][k][0] for k in ("means", "medians"))                                                   # noqa: E731
    say = lambda m: verdict_late(*point(m, "late+new", "25%"), point(m, "late+new", "25%+new"))                                     # noqa: E731
    v = r["counts", "late+new", "25%"]
    out += ["", "## F3: a late partner, with its average started again", "",
            f"**Verdict, by rule: \"{say('counts')}\".** Counts, seed 1, 40 draws, late with a new average over 25% from the start as stored, at 3,000: {show(v['means'])} in means, {show(v['medians'])} in medians.",
            f"Seen before the runs: late over 25%, both with their whole averages, {SEEN['late'][0]} in means and {SEEN['late'][1]} in medians. The {SEEN['late'][2]} that amendment 5 gives for the "
            "medians is the ratio of means with random seed 2 (t44-part4-tables.md)."]
    head("Memory", "At 3,000", "", "Ratio of means", "Ratio of medians", "Ratio of geometric means", "Draws lower, higher, same", "Ratio of means without the four draws with the largest losses")
    for m in ("counts", "last2"):
        for a, b, what in both:
            p, q = y[m, a, 3000], y[m, b, 3000]
            far = ((p + q) / 2).nlargest(4).index
            row(m, f"{a} over {b}", what + (", decides" if (m, what) == ("counts", "the verdict") else ""), *(show(r[m, a, b][k]) for k in P.MIDDLE), "{}, {}, {}".format(*pairs(p.values, q.values)),
                show(P.ratios(p.drop(far), q.drop(far))["means"]))
    out += ["", f"By the same rule for the last two stages, no verdict: \"{say('last2')}\"."]
    head("Loss, %", "Memory", "25%", "25%+new", "late", "late+new", "copy")
    for f in ("mean", "median"):
        for m in ("counts", "last2"):
            row(f"{f}, 3,000", m, *(f"{getattr(y[m, a, 3000], f)():.2f}" for a in ("25%", "25%+new", "late", "late+new", "copy")))
    head("Draw", *(f"{m}: {a}" for m in ("counts", "last2") for a in ("25%", "25%+new", "late", "late+new")))
    for w in DRAWS:
        row(w, *(f"{y[m, a, 3000][w]:.2f}" for m in ("counts", "last2") for a in ("25%", "25%+new", "late", "late+new")))
    out += ["", "## Price", "", f"{spent() / 60:.1f} core-minutes, tests, checks and these scripts included."]
    (RESULTS / "t44-follow-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def main(what):
    T.idle()
    for f in (PARTS, TREES):
        f.mkdir(parents=True, exist_ok=True)
    if what == "build":
        subprocess.run(["rustc", "-O", "--edition", "2024", "experiments/t44_sampled.rs", "-o", str(EXE)], cwd=T.ROOT, check=True)
    else:
        {"selftest": selftest, "test": test, "late": late, "length": length, "check": check, "tables": tables}[what]()
        paid(f"this script, {what}", time.process_time())


if __name__ == "__main__":
    main(*sys.argv[1:])
