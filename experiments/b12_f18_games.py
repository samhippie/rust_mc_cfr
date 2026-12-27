"""Follow-up F18 of batch 12: the thin pokers with an empty move at the showdown            (C:/Users/Sam/.venvs/cfr-lab; called by b12_f18_runs.py under its lock)

`build` makes a file, `check` reads it back and holds it against the old file and against the rules written out here, `same_errors` compares the error of stored policies in both files by b12_lib.py, `credit` counts the weight of the
real result from the new file. No error of a player is given back, only differences.
"""

import collections
import json
import math
import sys

sys.dont_write_bytecode = True
import numpy as np
import b12_f18_core as K
import b12_lib

R, A, N, NAMES = 20, 3, K.PLACES, "fcr"                                     # ranks, moves, old places; move 0 is the fold, 1 the check or call, 2 the bet or raise
LINES = {"cc": 0, "rc": 1, "crc": 1}                                        # a finished round without a fold, and how many bets both have paid in it
MOVES = 3 + 2 * R                                                           # inputs: seat, round (2), own card, public card, then three slots of (check or call, bet or raise) a round, then the two ranks as numbers


def read(path):
    return json.loads(path.read_text())


def look(x):
    """What a place's inputs say: (seat, own rank, public rank or None, moves of round 1, of round 2)"""
    assert len(x) == 57 and set(x[:55]) <= {0, 1} and sum(x[1:3]) == 1 and sum(x[3:3 + R]) == 1 and sum(x[3 + R:MOVES]) == x[2]
    own, seen = x[3:3 + R].index(1), x[3 + R:MOVES].index(1) if x[2] else None
    assert x[55:] == [own / (R - 1), 0 if seen is None else seen / (R - 1)]
    lines = []
    for r in (0, 1):
        slots = [x[MOVES + 2 * (3 * r + m):MOVES + 2 * (3 * r + m) + 2] for m in range(3)]
        used = [s != [0, 0] for s in slots]
        assert used == sorted(used, reverse=True) and [1, 1] not in slots
        lines.append("".join("c" if s[0] else "r" for s in slots if s != [0, 0]))
    return x[0], own, seen, *lines


def build(bet):
    g = read(K.old_game(bet))
    assert len(g["player"]) == N and g["actions"] == A
    says = [look(x) for x in g["inputs"]]
    last, ends = {}, []                                                     # new place -> that seat's last own slot; end -> its two new places
    for own in g["own"]:
        if any(s % A == 0 for o in own for s in o):                         # somebody folded
            ends.append(None)
            continue
        end = max((o[-1] for o in own), key=lambda s: len(says[s // A][4]))      # both have moved in round 2: the last move is where more has been said
        first, second = says[end // A][3], says[end // A][4] + NAMES[end % A]
        ends.append([(p, says[o[-1] // A][1], says[o[-1] // A][2], first, second) for p, o in enumerate(own)])
        for key, o in zip(ends[-1], own):
            assert last.setdefault(key, o[-1]) == o[-1]
    number = {key: N + k for k, key in enumerate(sorted(last))}
    for key in sorted(last):
        x = list(g["inputs"][last[key] // A])
        for r in (0, 1):
            for m in range(3):
                c = key[3 + r][m:m + 1]
                x[MOVES + 2 * (3 * r + m):MOVES + 2 * (3 * r + m) + 2] = [int(c == "c"), int(c == "r")]
        g["player"].append(key[0]); g["legal"].append([1]); g["before"].append(last[key]); g["inputs"].append(x)
    for own, new in zip(g["own"], ends):
        for o, key in zip(own, new or ()):
            o.append(number[key] * A + 1)
    g["empty_from"] = N
    path = K.game(bet)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(g))
    path.with_suffix(".tmp").replace(path)


def check(bet):
    """-> what was counted; an assertion ends the program"""
    old, g, sizes = read(K.old_game(bet)), read(K.game(bet)), [int(b) for b in bet.split("-")]
    assert all(g[k][:N] == old[k] for k in ("player", "before", "legal", "inputs")) and all(g[k] == old[k] for k in ("game", "actions", "chance", "value")) and set(g) == set(old) | {"empty_from"}
    n = len(g["player"])
    assert n == N + K.EMPTY == 12_080 == len(g["inputs"]) == len(g["before"]) == len(g["legal"]) and g["legal"][N:] == [[1]] * K.EMPTY and g["player"][N:].count(0) == K.EMPTY // 2
    assert len({tuple(x) for x in g["inputs"]}) == len({tuple(x[:55]) for x in g["inputs"]}) == n, "two places look alike"
    top, folds, off, others, keys = 1 + sum(sizes), 0, 0.0, collections.defaultdict(list), set()
    says = [look(x) for x in g["inputs"]]
    assert [s[0] for s in says] == g["player"]
    for was, own, chance, value in zip(old["own"], g["own"], g["chance"], g["value"]):
        if any(s % A == 0 for o in was for s in o):
            folds += 1
            assert own == was
            continue
        assert [o[:-1] for o in own] == was and all(o[-1] // A >= N and o[-1] % A == 1 for o in own)
        (p, a, seen, *lines), (q, b, seen2, *lines2) = (says[o[-1] // A] for o in own)      # from here on the new places alone say what end this is
        assert (p, q) == (0, 1) and seen is not None and seen == seen2 and lines == lines2
        for o, card, other in zip(own, (a, b), (b, a)):
            assert g["before"][o[-1] // A] == o[-2]
            others[o[-1] // A].append(other)
            for s in o[:-1]:                                                # and every earlier place of that seat agrees with it
                _, c, public, m1, m2 = says[s // A]
                assert c == card and (lines[0].startswith(m1 + NAMES[s % A]) and not m2 if public is None else public == seen and m1 == lines[0] and lines[1].startswith(m2 + NAMES[s % A]))
        x, y = ((c == seen, c) for c in (a, b))                             # a pair beats every high card
        pot = 1 + LINES[lines[0]] * sizes[0] + LINES[lines[1]] * sizes[1]
        off = max(off, abs(value - ((x > y) - (x < y)) * pot / top), abs(chance * R ** 3 - 1))
        keys.add((a, b, seen, *lines))
    showdowns = len(g["own"]) - folds
    assert len(keys) == showdowns == 9 * R ** 3 and off < 1e-9 and sorted(others) == list(range(N, n)) and all(sorted(x) == list(range(R)) for x in others.values())      # a new place is the same for all 20 cards of the other seat
    even = math.fsum(c / math.prod(len(g["legal"][s // A]) for o in own for s in o) for c, own in zip(g["chance"], g["own"]))
    assert abs(even - 1) < 1e-9
    return dict(bets=bet, places=n, new=n - N, ends=len(g["own"]), showdowns=showdowns, folds=folds, inputs=len(g["inputs"][0]), chances_off=abs(even - 1), off_rules=off)


def extended(q):
    """A policy of the old file with 1 on the empty moves"""
    more = np.zeros((K.EMPTY, A))
    more[:, 1] = 1
    return np.concatenate([q, more])


def same_errors(bet, which):
    """b12_lib's error of stored policies in the old and in the new file -> how many, the largest difference"""
    old, new = b12_lib.Game(K.old_game(bet)), b12_lib.Game(K.game(bet))
    assert new.free[:N].all() and not new.free[N:].any()
    off = []
    for recipe, key in which:
        q = b12_lib.plays(K.stored(bet, recipe), old)[1][key]
        off.append(float(abs(old.loss(q)[0] - new.loss(extended(q))[0])))
    return len(off), max(off)


def credit():
    """The weight of the real result in the credit of the real choices: lambda to the power of the own places still to come, choices weighed by how often stored play (latest weights, pass 1,000) comes to them.
    -> {(lambda, recipe): (mean over six games and two seeds, how many)}"""
    out = collections.defaultdict(list)
    for bet in K.BETS:
        g = read(K.game(bet))
        chance = np.array(g["chance"])
        most = max(len(o) for own in g["own"] for o in own)
        way = np.array([[o + [-1] * (most - len(o)) for o in own] for own in g["own"]])      # ends x seats x own slots
        there, real = way >= 0, (way >= 0) & (way < N * A)
        later = there.sum(2, keepdims=True) - 1 - np.arange(most)
        for recipe in ("S", "KS"):
            m = read(K.stored(bet, recipe).with_name(K.stored(bet, recipe).name + ".json"))
            x = np.memmap(f"{K.stored(bet, recipe)}.f64", "<f8", "r").reshape(len(m["index"]), N, A)
            for seed in (1, 2):
                q = np.append(extended(x[m["index"].index(["net", seed, 1000])]).ravel(), 1.0)      # slot -1: no move
                come = chance * q[way].prod((1, 2))
                assert abs(come.sum() - 1) < 1e-5                      # stored play is single precision: a place adds up to 1 within 1e-6
                count = come[:, None, None] * real
                for lam in (0.0, 0.95):
                    out[lam, recipe].append(float((count * np.where(real, lam ** np.maximum(later, 0.0), 0)).sum() / count.sum()))
    return {k: (sum(v) / len(v), len(v)) for k, v in out.items()}
