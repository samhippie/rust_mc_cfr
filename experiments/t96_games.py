"""Topic 96's game files (C:/Users/Sam/.venvs/cfr-lab). Functions for t96_runs.py and t96_tests.py; nothing runs by itself

The plain file is topic 64's (t64_games.write and .check with HOME moved to t96: t29_views' file, two more inputs, every end against the rules written out a second time). The three others are that file with `value` changed, and nothing else:
`value` is player 1's payoff, the learner takes its opposite for player 2, so a fee a player 1's raise pays is taken off and one a player 2's raise pays is added. In the old units, where the old game's range is 2; nothing is rescaled.
A fresh bet is only built once HOME/fresh.txt is there, which says who entered it on the used-games page and when.
"""

import json
import os
import sys

sys.dont_write_bytecode = True
import t96_core as K                                                        # before t64_games.py: it moves HOME


def read(path):
    return json.loads(path.read_text())


def save(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(x))
    os.replace(tmp, path)


def allowed(bet):
    if bet != K.OLD and not (bet in K.FRESH and (K.HOME / "fresh.txt").exists()):
        raise SystemExit(f"{bet} must not be built, run or hashed yet")


def changed(g, pay):
    """g with a raise at place i worth pay(i) to who makes it, and minus that to the other"""
    A, seat = g["actions"], g["player"]
    assert A == K.MOVES
    worth = {i: pay(i) * (1 - 2 * seat[i]) for i, legal in enumerate(g["legal"]) if K.RAISE in legal}
    value = [v + sum(worth[s // A] for o in own for s in o if s % A == K.RAISE) for v, own in zip(g["value"], g["own"])]
    return g | dict(value=value)


def marked(bet, g):
    raises = [i for i, legal in enumerate(g["legal"]) if K.RAISE in legal]
    tenth = K.tenth(bet, raises)
    tries = K.tried(bet, tenth)
    return {"raise": raises, "tenth": tenth, "tries": tries, "rest": [i for i in tenth if i not in set(tries)]}


def pays(kind, m, fee, gift):
    tenth = set(m["tenth"])
    return {"fee": lambda i: -fee, "all": lambda i: gift, "scattered": lambda i: gift if i in tenth else -fee}[kind]


def build(bet, fee=K.FEE):
    """-> what t64_games.check says about the plain file, and the sizes of the lists"""
    allowed(bet)
    import t64_games as G
    G.write("thin", bet)
    said = G.check("thin", bet)
    g = read(K.plain(bet))
    m = marked(bet, g)
    save(K.marks(bet), m)
    for kind in K.KINDS:
        if not K.game(bet, kind, fee).exists():
            save(K.game(bet, kind, fee), changed(g, pays(kind, m, fee, K.GIFT)))
    return said | {k: len(x) for k, x in m.items()}


def files(bet, fee=K.FEE):
    return [K.plain(bet), K.marks(bet)] + [K.game(bet, kind, fee) for kind in K.KINDS]


def reader(path):
    """b12_lib's game with the payoffs as the file has them: b12_lib rescales them to a range of 2, which has to be off here"""
    import b12_lib
    import numpy as np
    g = b12_lib.Game(str(path))
    g.pay = np.array(read(path)["value"], float)
    return g


def lead(g, q):
    """(place, lead of the raise over its rival in the game's own payoffs, visits a pass of 2,000 games) at every place with a raise, if both seats go on by q"""
    import numpy as np
    worth, visits = g.worths(q)
    at = np.flatnonzero(g.ok[:, K.RAISE])
    assert (g.ok[at].sum(1) == 2).all() and g.ok[at, 1].all()               # a raise has one rival, the check or call
    return at, worth[at, K.RAISE] - worth[at, 1], 2_000 * visits[at]
