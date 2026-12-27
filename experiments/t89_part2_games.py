"""Topic 89, part 2: game T            (C:/Users/Sam/.venvs/cfr-lab; called by t89_part2_runs.py under its lock)

`plain` has t29_views.py write the poker's own file, `build` adds three rank numbers to the inputs and the empty moves. `rules` plays the game a second time from its rules, written out here for three rounds, and `check` holds the file
against it, end by end: chances, payoffs, who acts, what each place shows and may do. `settled` is topics 85 and 86's test (plain CFR's last strategy after 5,000 full passes), `solve` gives exact play for the trainer's readings alone.
"""

import csv
import io
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import t45_games                                                            # noqa: F401  sets JOBS; the lab's modules read it when they are first imported
os.environ["JOBS"] = "1"
import numpy as np
import b12_lib
import t27_noise
import t29_views
import t51_traits as U
import t71_core as M
import t89_part2_core as K

R, A, N, NAMES = 5, 3, 4_820, "fcr"                                         # ranks, moves, the poker's own places; move 0 is the fold, 1 the check or call, 2 the bet
FLAGS = 1 + 3 + R + 2 * R                                                   # inputs: seat, round (3), own card, two public cards, then three slots of (check or call, bet) for each of three rounds, then the three ranks as numbers
LAB = K.F.DATA / "t56/bin/lab-2982ba6+t35.exe"                              # as t61_games.last_errors and t64_games.last_error


def read(path):
    return json.loads(path.read_text())


def plain_file(bet):
    t29_views.HOME = K.HOME / "plain"                                       # where it writes; its program keeps its place
    return t29_views.path(K.lab_name(bet))


def look(x, numbers=True):
    """What a place's inputs say: (seat, round, own rank, public ranks so far, moves of the three rounds)"""
    assert len(x) == 37 + 3 * numbers and set(x[:37]) <= {0, 1} and sum(x[1:4]) == 1 == sum(x[4:4 + R])
    own, public = x[4:4 + R].index(1), []
    for k in (0, 1):
        c = x[4 + R + k * R:4 + 2 * R + k * R]
        assert sum(c) <= 1 and (not sum(c) or len(public) == k)
        public += [c.index(1)] if sum(c) else []
    lines = []
    for r in range(3):
        slots = [tuple(x[FLAGS + 2 * (3 * r + m):FLAGS + 2 * (3 * r + m) + 2]) for m in range(3)]
        lines.append("".join({(1, 0): "c", (0, 1): "r", (0, 0): "."}[s] for s in slots).rstrip("."))
        assert "." not in lines[-1]
    if numbers:
        assert x[37:] == [own / (R - 1), *(c / (R - 1) for c in public), *[0] * (2 - len(public))]
    return x[0], x[1:4].index(1), own, tuple(public), tuple(lines)


def build(bet):
    if not plain_file(bet).exists():
        t29_views.prepare(K.lab_name(bet))
    g = read(plain_file(bet))
    assert len(g["player"]) == N and g["actions"] == A
    says = [look(x, False) for x in g["inputs"]]
    new, ways = {}, []                                                      # empty place -> (that seat's slot before it, that place's inputs); end -> own slots, an empty place as its description
    for own in g["own"]:
        order = sorted((s for o in own for s in o), key=lambda s: (says[s // A][1], len(says[s // A][4][says[s // A][1]])))      # all moves of this game, in the order they were made
        rounds = [[s for s in order if says[s // A][1] == r] for r in range(3)]
        way = [[], []]
        for r, moves in enumerate(rounds):
            for s in moves:
                way[says[s // A][0]].append(s)
            if r < 2 and moves and moves[-1] % A:                           # nobody folded: the round is over and another one follows
                seat, _, _, public, lines = says[moves[-1] // A]
                done = list(lines)
                done[r] += NAMES[moves[-1] % A]
                for p in (0, 1):
                    s = way[p][-1]
                    key = (p, r, says[s // A][2], public, tuple(done))
                    assert new.setdefault(key, s) == s and says[s // A][1] == r
                    way[p].append(key)
        assert [[s for s in w if not isinstance(s, tuple)] for w in way] == own
        ways.append(way)
    number = {key: N + k for k, key in enumerate(sorted(new, key=lambda k: (k[1], k)))}      # those after round 1 first
    for x, s in zip(g["inputs"], says):
        x += [s[2] / (R - 1), *(c / (R - 1) for c in s[3]), *[0.0] * (2 - len(s[3]))]
    for key in number:
        x = list(g["inputs"][new[key] // A])                                # the seat's place before it knows the same cards
        for m in range(3):
            c = key[4][key[1]][m:m + 1]
            x[FLAGS + 2 * (3 * key[1] + m):FLAGS + 2 * (3 * key[1] + m) + 2] = [int(c == "c"), int(c == "r")]
        g["player"].append(key[0]); g["legal"].append([1]); g["inputs"].append(x); g["before"].append(new[key])
    g["own"] = [[[number[s] * A + 1 if isinstance(s, tuple) else s for s in w] for w in way] for way in ways]
    for own in g["own"]:
        for o in own:
            for s, t in zip(o, o[1:]):
                g["before"][t // A] = s
    g["empty_from"] = N
    path = K.game(bet)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(g))
    path.with_suffix(".tmp").replace(path)


def rules(bet):
    """The game from its rules alone -> {(way of seat 0, way of seat 1): (chance, payoff of seat 0 over half the range)}; a way is a list of (what the place shows, move)"""
    bets = [int(b) for b in bet.split("-")]
    top, out = 1 + sum(bets), {}
    how = {"cc": (0, None), "rf": (0, 1), "rc": (1, None), "crf": (0, 0), "crc": (1, None)}      # a round's moves: how many bets both have paid in it, and who folds. Seat 0 begins every round

    def go(r, a, b, public, lines, paid, ways, chance):
        for text, (more, folds) in how.items():
            w = [list(ways[0]), list(ways[1])]
            for k, m in enumerate(text):
                p = k % 2
                w[p].append(((p, r, (a, b)[p], public, (*lines, text[:k], *[""] * (2 - r))), NAMES.index(m)))
            now, pot = (*lines, text), paid + more * bets[r]
            if folds is not None:
                out[tuple(w[0]), tuple(w[1])] = chance, (1 if folds == 1 else -1) * pot / top
            elif r == 2:
                x, y = ((sum(c == q for q in public), c) for c in (a, b))   # who matches more public cards wins, then the higher card
                out[tuple(w[0]), tuple(w[1])] = chance, ((x > y) - (x < y)) * pot / top
            else:
                for p in (0, 1):
                    w[p].append(((p, r, (a, b)[p], public, (*now, *[""] * (2 - r))), 1))
                for c in range(R):
                    go(r + 1, a, b, (*public, c), now, pot, w, chance / R)
    for a, b in itertools.product(range(R), repeat=2):
        go(0, a, b, (), (), 1, ([], []), 1 / R ** 2)
    return out


def check(bet):
    old, g = read(plain_file(bet)), read(K.game(bet))
    n = len(g["player"])
    says = [look(x) for x in g["inputs"]]
    assert n == N + 480 == len(g["legal"]) == len(g["before"]) == len(says) and len({tuple(x) for x in g["inputs"]}) == len({tuple(x[:37]) for x in g["inputs"]}) == len(set(says)) == n, "two places look alike"
    assert all(g[k][:N] == old[k] for k in ("player", "legal")) and [x[:37] for x in g["inputs"][:N]] == old["inputs"] and all(g[k] == old[k] for k in ("game", "actions", "chance", "value"))
    assert [[[s for s in o if s // A < N] for o in own] for own in g["own"]] == old["own"]
    want, mine, others = rules(bet), {}, {}
    for own, c, v in zip(g["own"], g["chance"], g["value"]):
        key = tuple(tuple((says[s // A], s % A) for s in o) for o in own)
        assert key not in mine
        mine[key] = c, v
        for p, o in enumerate(own):
            assert [g["before"][s // A] for s in o] == [-1, *o[:-1]] and all(g["player"][s // A] == p for s in o)
            for s in o:
                others.setdefault(s // A, set()).add(says[own[1 - p][0] // A][2])
    assert mine.keys() == want.keys() and len(mine) == 28_925
    off = max(max(abs(c / want[k][0] - 1), abs(v - want[k][1])) for k, (c, v) in mine.items())
    assert off < 1e-9 and min(g["value"]) == -1 and max(g["value"]) == 1 and all(len(others[i]) == R for i in range(n))      # every place is the same for all five cards of the other seat
    for (seat, r, own, public, lines), legal, player in zip(says, g["legal"], g["player"]):
        assert seat == player and len(public) == r and legal == {"": [1, 2], "c": [1, 2], "r": [0, 1], "cr": [0, 1], "cc": [1], "rc": [1], "crc": [1]}[lines[r]]
    after = [sum(says[i][1] == r for i in range(N, n)) for r in range(3)]
    assert after == [30, 450, 0] and all(len(g["legal"][i]) == 2 for i in range(N)) and sum(b < 0 for b in g["before"]) == 15      # first places: 5 cards at seat 0, and 5 after each of two openings at seat 1
    even = math.fsum(c / math.prod(len(g["legal"][s // A]) for o in own for s in o) for c, own in zip(g["chance"], g["own"]))
    assert abs(even - 1) < 1e-9
    return dict(bets=bet, places=n, choices=N, after_round_1=after[0], after_round_2=after[1], ends=len(mine), folds=sum(any(s % A == 0 for o in own for s in o) for own in g["own"]), inputs=len(g["inputs"][0]), off_rules=off, chances_off=abs(even - 1))


def settled(bet):
    p = subprocess.run([str(LAB), "run", "--games", K.lab_name(bet), "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", "1"], check=True, capture_output=True, text=True, creationflags=M.IDLE)
    d = sorted(csv.DictReader(x for x in io.StringIO(p.stdout) if not x.startswith("#")), key=lambda r: float(r["steps"]))
    assert {r["game"] for r in d} == {K.lab_name(bet)} and float(d[-1]["steps"]) == 5000
    return float(d[-1]["nash_conv_last"]) / (2 * (1 + sum(int(b) for b in bet.split("-")))) <= 1e-12


def solve(bet):
    """As t64_games.solve: UC to 1e-7 of the range, the better of its average and its last strategy. Nothing of a player"""
    out, g, text = K.exact(bet).with_suffix(""), read(plain_file(bet)), K.lab_name(bet)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=K.HOME) as d:
        subprocess.run([str(U.RUN), text, U.UC, "0", "20000", "1e-7", "-", "1", f"{d}/x"], check=True, capture_output=True, creationflags=M.IDLE)
        with open(f"{d}/x.csv") as f:
            c = list(csv.DictReader(f))[-1]
        m, x = int(open(f"{d}/x.info").read().split()[1]), np.fromfile(f"{d}/x.bin")
    x = x[-2 * m:-m] if float(c["nash_conv"]) <= float(c["nash_conv_last"]) else x[-m:]
    t = t27_noise.tree_of(text)
    assert t.NI == N and t.player.tolist() == g["player"] and [int(k) for k in t.nact] == [len(k) for k in g["legal"]] and len(x) == t.NS
    p = np.zeros((N, A))
    for i in range(N):
        p[i, g["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
    tree, file = float(U.nash_conv(t, x)), float(b12_lib.Game(plain_file(bet)).loss(p)[0])
    assert np.isfinite(p).all() and (p >= 0).all() and np.abs(p.sum(1) - 1).max() < 1e-9 and file < 1e-4 and abs(file - tree) < 1e-12
    p.tofile(f"{out}.f64")
    M.write(out.with_suffix(".json"), json.dumps(dict(game=text, passes=int(float(c["iteration"])), tree=tree, file=file)))
    return file


def same_errors(bet):
    """b12_lib's error in the file without and with empty moves: even play, exact play, and ten drawn policies -> the largest difference"""
    old, new = b12_lib.Game(plain_file(bet)), b12_lib.Game(K.game(bet))
    assert new.free[:N].all() and not new.free[N:].any() and old.n == N
    rng, off = np.random.default_rng(89), []
    more = np.zeros((480, A))
    more[:, 1] = 1
    for q in [old.ok / old.ok.sum(1, keepdims=True), np.fromfile(K.exact(bet).with_suffix(".f64")).reshape(N, A)] + [rng.gamma(k, size=(N, A)) * old.ok for k in (.05, .1, .2, .3, .5, .7, 1, 2, 4, 8)]:
        q = q / q.sum(1, keepdims=True)
        off.append(abs(old.loss(q)[0] - new.loss(np.concatenate([q, more]))[0]))
    return len(off), float(max(off))


def chain(bet, stems=()):
    """At lambda 0: how much of the real choices' credit is the result, and how many guesses it is handed over; choices weighed by visits, under even play and for the latest play of the parts at pass 1,000"""
    g, L = read(K.game(bet)), b12_lib.Game(K.game(bet))
    most = max(len(o) for own in g["own"] for o in own)
    way = np.array([[o + [-1] * (most - len(o)) for o in own] for own in g["own"]])
    there, real = way >= 0, (way >= 0) & (way < N * A)
    left, first = there.sum(2, keepdims=True) - 1 - np.arange(most), np.arange(most) == 0
    plays = {"even play": L.ok / L.ok.sum(1, keepdims=True)}
    for stem in stems:
        for (who, s, t), q in b12_lib.plays(stem, L)[1].items():
            if (who, t) == ("net", 1000):
                plays[f"{stem.name} seed {s}"] = q
    out = {}
    for name, q in plays.items():
        come = np.array(g["chance"]) * np.append(q.ravel(), 1.0)[way].prod((1, 2))
        assert abs(come.sum() - 1) < 1e-5
        w = come[:, None, None] * real
        out[name] = dict(result=float((w * (left == 0)).sum() / w.sum()), links=float((w * left).sum() / w.sum()), links_first=float((w * left * first).sum() / (w * first).sum()), choices=float(w.sum() / 2))
    return out
