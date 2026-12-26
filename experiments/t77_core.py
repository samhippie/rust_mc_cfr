"""Topic 77, "The smallest game in which a network can't mix": games, kinds, the moves that are added up, and the solution            (plain numpy or none; both environments)

Plan and amendments: research_topics_10/77-the-smallest-game-a-network-cannot-mix.md in claude-scratch, with the appendix of candidates/f-goofspiel-step-by-step.md.
Runs on logical processor 20 under its lock, so that topic 76's controls can run beside it on 22.

THE DUELS. duel:seed=S:stages=3 (or 1):actions=3:types=1:levels=3:see=0:draw=0:stay=0:edge=0:spread=X. Both choose one of three moves at once; the level goes up (player 1's way) or down. With spread=1000000 a table of signs says which,
the same at every stage. KINDS are the four kinds of tables in which best play must mix and even play isn't perfect (the lab's table of 10:30), found by their form: any order of the moves, the players exchanged or not.
ANSWERS: a player's moves are added up if they do the same against every move that the other one uses in some solution. In all kinds that leaves two answers, half and half, and in some a useless move, which is an answer of its own.
"""

import itertools
import json
import sys

sys.dont_write_bytecode = True
import t71_core as C

C.CORE, C.LOCK = 20, C.DATA / "lock20"
C.BUDGET["t77"] = 0.9 * 3600
C.use("t77")
DUEL = "duel:seed={}:stages={}:actions=3:types=1:levels=3:see=0:draw=0:stay=0:edge=0:spread={}"
NO_LUCK = "1000000"
FORMS = {"A": ((-1, -1, -1), (-1, -1, 1), (1, 1, -1)), "B": ((-1, -1, -1), (-1, 1, 1), (1, -1, 1)), "C": ((-1, -1, 1), (-1, -1, 1), (1, 1, -1)), "D": ((-1, -1, 1), (-1, 1, -1), (1, -1, 1))}
LEFT_OUT = ((-1, -1, 1), (-1, 1, -1), (1, -1, -1))                          # one move of three wins against each: even play is perfect; 12 tables with the order of its moves and its mirror image
GOOF = "goofspiel:4:info=winners+noise:0.2:{}"
EIGHT = (58803, 60007, 32059, 34790, 57825, 98108, 11055, 54930)
TABLE = C.RESULTS / "t77-games.csv"
STAGES = {"S3": 3, "S1": 1}


def lottery(game):
    return f"{game}+lottery:0.2"


def file(game):
    return C.HOME / "games" / f"{C.file_of(game)}.json"


def swapped(a):
    """The same table with the players exchanged"""
    return tuple(tuple(-a[i][j] for i in range(3)) for j in range(3))


def orders(a):
    for t in (a, swapped(a)):
        for p in itertools.permutations(range(3)):
            for q in itertools.permutations(range(3)):
                yield tuple(tuple(t[i][j] for j in q) for i in p)


SETS = {k: set(orders(a)) for k, a in FORMS.items()} | {"even": set(orders(LEFT_OUT))}


def must_mix(a):
    """No pure pair of moves is an equilibrium"""
    return max(min(r) for r in a) < min(max(r[j] for r in a) for j in range(3))


def kind(a):
    """A to D, `even` for the one left out, None if best play can be pure"""
    if not must_mix(a):
        return None
    return next(k for k, s in SETS.items() if a in s)


def best(a):
    """Player 1's solutions of the table: every corner of the set, by supports, and the value"""
    import numpy as np
    m, out = np.array(a, float), []
    for k in (1, 2, 3):
        for rows in itertools.combinations(range(3), k):
            for cols in itertools.combinations(range(3), k):
                b = np.block([[m[np.ix_(rows, cols)].T, -np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
                if abs(np.linalg.det(b)) < 1e-9:
                    continue
                x = np.zeros(3)
                x[list(rows)] = np.linalg.solve(b, np.r_[np.zeros(k), 1])[:k]
                if x.min() > -1e-9:
                    out.append((float((x @ m).min()), tuple(float(v) + 0.0 for v in x.round(9))))
    value = max(v for v, _ in out)
    return value, sorted({x for v, x in out if v > value - 1e-9})


def solution(a):
    """-> (value, both players' mean over the corners, the answers of each: lists of moves that are added up)"""
    import numpy as np
    (v, x), (w, y) = best(a), best(swapped(a))
    assert abs(v + w) < 1e-9
    used = [[i for i in range(3) if any(s[i] > 1e-9 for s in z)] for z in (x, y)]
    groups = []
    for t, other in ((a, used[1]), (swapped(a), used[0])):
        same = {}
        for i in range(3):
            same.setdefault(tuple(t[i][j] for j in other), []).append(i)
        groups.append(sorted(same.values()))
    return v, [np.mean(z, 0).tolist() for z in (x, y)], groups


def rows():
    return C.rows_of(TABLE)


def chosen(arm):
    """[(kind, seed, game)] of an arm: S3, S1, S3L by kind, GL by topic 72's order"""
    return [(r["kind"], int(r["seed"]), r["game"]) for r in rows() if r["arm"] == arm]


def table_of(seed):
    """The signs of a chosen seed's table"""
    r = next(r for r in rows() if r["arm"] == "S1" and int(r["seed"]) == seed)
    return tuple(tuple(1 if c == "+" else -1 for c in line) for line in r["table"].split("/"))


def signs(path):
    """The table from the learner's file of the game with one stage"""
    g = json.loads(path.read_text())
    assert g["actions"] == 3 and g["player"] == [0, 1] and len(g["value"]) == 9 and set(g["chance"]) == {1.0} and set(g["value"]) == {1.0, -1.0}
    a = {(o[0][0], o[1][0] - 3): int(v) for v, o in zip(g["value"], g["own"])}
    return tuple(tuple(a[i, j] for j in range(3)) for i in range(3))
