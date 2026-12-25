"""Topic 54: the guard who forgets. The games, as files in the trainer's format

    python experiments/t54_games.py            writes the eight files, tests them and stops at the first difference

A visitor (player 1) picks a door, the guard (player 2) sees which one, and opens or refuses. The guard pays the visitor: at a door of kind A s - 1 if it opens and s - 1 + h if it
refuses, at door B 1 and -1. s = 1.2. All payoffs lie between -1 and 1, so the range is 2 and nothing is rescaled.

Actions: 0 open, 1 refuse, 2, 3, ... go to a door, the A doors first, B last. Infosets: 0 the visitor, then the guard at each door in the same order. Inputs: [guard, door, door, ...], the
visitor sees zeros. With v > 0 chance sends the visitor to B with that probability, before it decides anything; the guard can't tell, and the visitor has no decision in such a game.

Plan and amendments: research_topics_6/54-the-guard-who-forgets.md in claude-scratch.
"""

import json
import sys
from pathlib import Path

HOME, S = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t54"), 1.2
GAMES = {                                                                   # name: (h of each A door, v)
    "h020": ((0.2,), 0.0), "h000": ((0.0,), 0.0), "h-020": ((-0.2,), 0.0), "h005": ((0.05,), 0.0), "h070": ((0.7,), 0.0), "h020-v": ((0.2,), 1e-5),
    "three-h020": ((0.1, 0.2, 0.4), 0.0), "three-h020-v": ((0.1, 0.2, 0.4), 1e-5),
}


def path(name):
    return HOME / "games" / f"{name}.json"


def build(name):
    hs, v = GAMES[name]
    doors = len(hs) + 1
    actions = 2 + doors
    slot = lambda infoset, action: infoset * actions + action
    pays = [(round(S - 1, 10), round(S - 1 + h, 10)) for h in hs] + [(1.0, -1.0)]                 # open, refuse
    chance, value, own = [], [], []
    for d, pay in enumerate(pays):
        for answer in (0, 1):
            chance.append(1 - v); value.append(pay[answer]); own.append([[slot(0, 2 + d)], [slot(1 + d, answer)]])
    if v:
        for answer in (0, 1):
            chance.append(v); value.append(pays[-1][answer]); own.append([[], [slot(doors, answer)]])
    return dict(game=f"guard:s={S}:h={'/'.join(map(str, hs))}:v={v:g}", actions=actions, player=[0] + [1] * doors, before=[-1] * (1 + doors),
                legal=[list(range(2, 2 + doors))] + [[0, 1]] * doors, inputs=[[0] * (1 + doors)] + [[1] + [int(i == d) for i in range(doors)] for d in range(doors)],
                chance=chance, value=value, own=own)


# ---------------------------------------------------------------- the solution, from the payoff table alone and from the file


def matrix_from_table(hs, v):
    """The visitor's payoff for every plan of the visitor (a door) against every plan of the guard (one answer a door), written straight from the plan's table"""
    import itertools
    import numpy as np
    pay = [{"open": S - 1, "refuse": S - 1 + h} for h in hs] + [{"open": 1, "refuse": -1}]
    guard = list(itertools.product(("open", "refuse"), repeat=len(pay)))
    return np.array([[(1 - v) * pay[d][g[d]] + v * pay[-1][g[-1]] for g in guard] for d in range(len(pay))]), guard


def matrix_from_file(g):
    """The same matrix by playing every pair of plans through the file's leaves"""
    import itertools
    import numpy as np
    A = g["actions"]
    mine = [i for i, p in enumerate(g["player"]) if p == 0], [i for i, p in enumerate(g["player"]) if p == 1]
    plans = [list(itertools.product(*(g["legal"][i] for i in m))) for m in mine]
    x = np.zeros([len(p) for p in plans])
    for a, first in enumerate(plans[0]):
        for b, second in enumerate(plans[1]):
            does = {i: k for m, plan in zip(mine, (first, second)) for i, k in zip(m, plan)}
            for c, pay, own in zip(g["chance"], g["value"], g["own"]):
                x[a, b] += c * pay * all(does[s // A] == s % A for seat in own for s in seat)
    return x


def solve(m):
    """Value of a matrix game for the row player, and an optimal column plan, by linear programming"""
    import numpy as np
    from scipy.optimize import linprog
    r, c = m.shape
    a = linprog([0] * r + [-1], A_ub=np.c_[-m.T, np.ones(c)], b_ub=np.zeros(c), A_eq=[[1] * r + [0]], b_eq=[1], bounds=[(0, None)] * r + [(None, None)])
    b = linprog([0] * c + [1], A_ub=np.c_[m, -np.ones(r)], b_ub=np.zeros(r), A_eq=[[1] * c + [0]], b_eq=[1], bounds=[(0, None)] * c + [(None, None)])
    return -a.fun, b.fun, a.x[:-1]


def test():
    import numpy as np
    for name, (hs, v) in GAMES.items():
        g = json.loads(path(name).read_text())
        table, guard = matrix_from_table(hs, v)
        found = matrix_from_file(g)
        low, high, visitor = solve(table)
        by_hand = (1 - v) * max(S - 1 + min(h, 0) for h in hs) - v                                 # the guard gives the least at every door, the visitor takes the best of them
        right = tuple("open" if h > 0 else "refuse" for h in hs) + ("refuse",)
        assert np.abs(table - found).max() < 1e-12 and abs(low - by_hand) < 1e-9 and abs(high - by_hand) < 1e-9, name
        assert abs(table[:, guard.index(right)].max() - by_hand) < 1e-12 and visitor[-1] < 1e-9, name
        totals = [sum(c for c, o in zip(g["chance"], g["own"]) if not o[0]), sum(g["chance"])]
        assert abs(totals[0] - 2 * v) < 1e-15 and min(g["value"]) >= -1 and max(g["value"]) <= 1, name
        print(f"{name}: {table.size} cells of the payoff matrix as in the table, value {low:.6f} from both sides, by hand {by_hand:.6f}; the guard's right answers {'/'.join(right)}; B is never the visitor's")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    path("x").parent.mkdir(parents=True, exist_ok=True)
    for name in GAMES:
        path(name).write_text(json.dumps(build(name)))
    test()
