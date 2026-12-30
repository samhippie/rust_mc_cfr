"""T52: the count again in exact arithmetic (fractions). The floats of a game are taken at their word, so the game solved here is exactly the one th52_run.py solved.

    certificate(game, x, used) -> (rotations from player 0's side, from player 1's side, is it proved?)

x and `used` come from the solver. From the equations a best plan must meet (all actions the other uses are worth the same) this works out the set of solutions on the used
actions, moves x onto it, and checks without rounding that both plans are positive on all used actions, that every unused action loses strictly, and that both guarantee
the same value. Then `used` is the largest support (critique 2, the fact and Theorem 1; reading 2, 3.2), and mixes less loose directions is the count.

    python th52_exact.py BASE OUT arm,arm R,R k,k
"""
import json
import sys
import time
from fractions import Fraction as Fr

import numpy as np

import th52_games as P
import th52_run as T
from th52_games import G


def solve_rows(rows, rhs, start):
    """rows: dicts column -> Fraction. -> (number of independent rows, a solution whose free columns are those of `start`) or None if there is none"""
    rows = [(dict(r), b) for r, b in zip(rows, rhs)]
    done = []
    while rows:
        k = min(range(len(rows)), key=lambda i: len(rows[i][0]) or 10 ** 9)
        r, b = rows.pop(k)
        if not r:
            if b:
                return None
            continue
        c = max(r, key=lambda q: abs(r[q]))
        inv = 1 / r[c]
        r, b = {q: v * inv for q, v in r.items()}, b * inv
        for i, (s, d) in enumerate(rows):
            f = s.pop(c, None)
            if f:
                for q, v in r.items():
                    if q != c:
                        w = s.get(q, 0) - f * v
                        if w:
                            s[q] = w
                        else:
                            s.pop(q, None)
                rows[i] = (s, d - f * b)
        done.append((c, r, b))
    z = dict(start)
    for c, r, b in reversed(done):
        z[c] = b - sum(v * z[q] for q, v in r.items() if q != c)
    return len(done), z


def certificate(game, x, used):
    pay = {}
    for a, b, c, v in zip(*game.end_seq, game.end_chance, game.end_value):
        if c and v:
            pay[int(a), int(b)] = pay.get((int(a), int(b)), 0) + Fr(float(c)) * Fr(float(v))
    counts, plans, proved = [], [], True
    for p in (0, 1):
        own, other = game.side[p], game.side[1 - p]
        sign = 1 if p == 0 else -1
        by = {}                                                                          # what the other's sequence t meets: {own sequence: payoff to p}
        for (a, b), v in pay.items():
            s, t = (a, b) if p == 0 else (b, a)
            by.setdefault(t, {})[s] = sign * v
        rows, rhs = [{0: Fr(1)}], [Fr(1)]
        for k in range(own.m):
            if used[p][own.parent[k]]:
                r = {int(s): Fr(1) for s in range(own.start[k], own.start[k] + own.count[k]) if used[p][s]}
                r[int(own.parent[k])] = Fr(-1)
                rows.append(r), rhs.append(Fr(0))
        after = {}
        for k in range(other.m):
            after.setdefault(int(other.parent[k]), []).append(k)
        for t in range(other.n):                                                         # a used sequence of the other: pays what its set is worth
            if used[1 - p][t]:
                r = {s: v for s, v in by.get(t, {}).items() if used[p][s]}
                for k in after.get(t, []):
                    r["w", k] = Fr(1)
                r["w", int(other.info[t])] = Fr(-1)                                       # set -1: the whole game
                rows.append(r), rhs.append(Fr(0))
        columns = set().union(*rows)
        got = solve_rows(rows, rhs, {c: Fr(float(x[p][c])) if not isinstance(c, tuple) else Fr(0) for c in columns})
        if got is None:
            return None, None, False
        rank, z = got
        dim = len(columns) - rank
        counts.append(int(used[p].sum()) - 1 - sum(bool(used[p][own.start[k]:own.start[k] + own.count[k]].any()) for k in range(own.m)) - dim)
        y = {s: z.get(s, Fr(0)) for s in range(own.n)}
        proved &= all(y[s] > 0 for s in range(own.n) if used[p][s])
        u = [sum((v * y[s] for s, v in by.get(t, {}).items() if used[p][s]), Fr(0)) for t in range(other.n)]
        worth = {}
        for k in reversed(range(other.m)):                                                # sets are sorted by depth. The other wants the least for p
            mine = range(other.start[k], other.start[k] + other.count[k])
            worth[k] = min(u[t] for t in mine)
            if used[1 - p][other.parent[k]]:
                proved &= all((u[t] == worth[k]) == bool(used[1 - p][t]) for t in mine)
            u[other.parent[k]] += worth[k]
        plans.append(sign * u[0])
    return counts[0], counts[1], bool(proved and plans[0] == plans[1])


if __name__ == "__main__":
    base, out = int(sys.argv[1]), sys.argv[2]
    arms, decks, ks = sys.argv[3].split(",") if sys.argv[3] != "-" else T.ARMS, [int(v) for v in sys.argv[4].split(",")], [int(v) for v in sys.argv[5].split(",")]
    n = right = 0
    with open(out, "a", encoding="utf-8") as f:
        for R in decks:
            for arm in arms:
                for bets in (2, 3):
                    for k in ks:
                        t = time.process_time()
                        g, _ = T.make(base, arm, bets, R, k)
                        c = P.count(g)
                        s = c["solution"]
                        a, b, proved = certificate(g, s.x, s.used)
                        ok = proved and a == b == c["rotations"]
                        n, right = n + 1, right + ok
                        f.write(json.dumps(dict(arm=arm, bets=bets, R=R, k=k, solver=c["rotations"], exact=[a, b], proved=proved, seconds=round(time.process_time() - t, 2))) + "\n")
                        f.flush()
                        if not ok:
                            print("DIFFERS", arm, bets, R, k, c["rotations"], a, b, proved, c["why"])
    print(f"{right} of {n} counts proved in fractions and equal to the solver's, {time.process_time():.1f} s")
