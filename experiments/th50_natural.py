"""T50, the natural check: well-known kinds of games in which a player picks the secret. No price is taken off, except in Kuhn's poker with bought cards.

    th50_natural.py count      exact solutions only: rotations of both twins, pinned mixes, the shares, the spread with the sums of one pass
    th50_natural.py run        both twins, half prediction and UC, passes to 1e-6 of the payoff range
"""
import itertools
import sys

import pandas as pd

import th50_run as R
from th50_games import *
from th50_test import HALF, strengths

end = lambda x: ("end", float(x))


def caches(worth, looks=1, found=-1, saved=0):
    """hide something in one of the places. The seeker looks at `looks` places, one after the other. The hider gets found or saved x the place's worth"""
    n = len(worth)

    def seek(s, seen, left):
        if not left:
            return end(saved * worth[s])
        return (1, seen, [end(found * worth[s]) if j == s else seek(s, (*seen, j), left - 1) for j in range(n) if j not in seen])
    return [seek(s, (), looks) for s in range(n)]


def blotto(troops, fields):
    """split the troops over fields worth something. More troops there: win its worth, as many: nothing"""
    splits = [x for x in itertools.product(range(troops + 1), repeat=len(fields)) if sum(x) == troops]
    return [(1, "split", [end(sum(w * np.sign(a - b) for w, a, b in zip(fields, x, y))) for y in splits]) for x in splits]


def send(table, ante=1.0, bet=2.0):
    """both send one unit face down. table[s][o]: +1 if unit s beats unit o. Then the hider may bet, and the seeker folds or calls"""
    def play(s, o):
        w = table[s][o]
        return (0, (s, "bet?"), [end(ante * w), (1, (o, "bet"), [end(ante), end((ante + bet) * w)])])
    return [(1, "send", [play(s, o) for o in range(len(table[0]))]) for s in range(len(table))]


def kuhn(ranks):
    """Kuhn's poker, the first player's card is the secret. Worths at the solution of the usual game are taken as prices, so it buys as it was dealt"""
    def play(s, o):
        w = 1.0 if s > o else -1.0
        bet = (1, (o, "bet"), [end(1), end(2 * w)])
        check = (1, (o, "check"), [end(w), (0, (s, "check, bet"), [end(-1), end(2 * w)])])
        return (0, (s, "first"), [check, bet])
    kids = [("chance", [(1 / (ranks - 1), play(s, o)) for o in range(ranks) if o != s]) for s in range(ranks)]
    p = np.full(ranks, 1 / ranks)
    c = worths(*(lambda g: (g, G.solve(g, inner=True)))(twin(kids, p, "dealt")), ranks) / p
    return [shifted(t, x) for t, x in zip(kids, c)], p


RPS = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
GAMES = {
    "caches 1 2 4 8": caches([1, 2, 4, 8]),
    "caches 1 3 9 27": caches([1, 3, 9, 27]),
    "caches 1 1 1 1": caches([1, 1, 1, 1]),
    "caches 1 10 100": caches([1, 10, 100]),
    "smuggling 1 2 4 8, two looks": caches([1, 2, 4, 8], 2, 0, 1),
    "smuggling 2 3 4 5, two looks": caches([2, 3, 4, 5], 2, 0, 1),
    "Blotto, 5 troops, fields 2 3 4": blotto(5, [2, 3, 4]),
    "Blotto, 4 troops, fields 1 1 1": blotto(4, [1, 1, 1]),
    "send one of three, even": send(RPS),
    "send one of three, rock wins 8 fold": send([[0, -1, 8], [1, 0, -1], [-1, 1, 0]]),
    "Kuhn, 3 cards, bought": kuhn(3),
    "Kuhn, 5 cards, bought": kuhn(5),
}


def twins():
    """{name: (kids, p, dear)}: only the picks some solution uses, p the shares there, sorted so that pick 0 is the one with the largest payoff range"""
    for name, k in GAMES.items():
        kids, p = k if isinstance(k, tuple) else (k, None)
        if p is None:
            g = twin(kids, None, "chosen")
            s = G.solve(g, inner=True)
            first = g.side[0].keys.index("pick")
            at = g.side[0].start[first] + np.arange(len(kids))
            on = np.flatnonzero(s.used[0][at])
            kids, p = [shifted(kids[i], s.value) for i in on], s.sigma[0][at[on]]
        order = np.argsort([-R.spread(t) for t in kids], kind="stable")
        yield name, [kids[i] for i in order], p[order] / p.sum()


if __name__ == "__main__":
    rows, games, unit = [], {}, {}
    for name, kids, p in twins():
        a, b, m, m2 = counts(kids, p)
        r = [R.spread(t) for t in kids]
        row = dict(game=name, picks=len(p), dealt=a, chosen=b, pinned=m, others=m2, dear=r[0] / max(r[1:]), rarest=p.min(), least=min(r) / max(r))
        for how in ("dealt", "chosen"):
            g = games[name, how] = twin(kids, p, how)
            unit[name, how] = g.range
            top, low = strengths(g, 1)
            row["spread " + how] = top / low if low > 1e-9 * top else np.nan          # no forecast where a place has no regret after one pass
        rows.append(row)
    d = pd.DataFrame(rows)
    if sys.argv[1] == "run":
        for r in R.solve(games, {k: R.RULES[k] for k in ("HALF", "UC")}, 300000, unit):
            d.loc[d["game"] == r["key"][0], f"{r['rule']} {r['key'][1]}"] = r[1e-6]
        for name, kids, p in twins():
            if (row := d[d["game"] == name].iloc[0])["dear"] >= 3:
                d.loc[row.name, "HALF eased"] = R.eased(twin(kids, p, "split"), kids, HALF, 10000, unit[name, "chosen"])
        d.to_csv("results/th50-natural.csv", index=False)
    print(d.round(3).to_string())
