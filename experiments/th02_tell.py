"""Topic T2 of the theory branch: which trees, and what is foretold for them, from their exact solutions alone. No rule runs here, so the closed trees
may be in it. Plan: topics/theory/batch-01/T2.md in the docs repository.

    python experiments/th02_tell.py look             results/th02-told-look.csv.gz, some trees of the look half
    python experiments/th02_tell.py test 0..5        a sixth of the test: the 217 fresh trees of the test half and the 40 larger ones. Kept in HOME
    python experiments/th02_tell.py test             joins the six: results/th02-told-test.csv.gz

A row for each tree, way and call that will be run (th02_run.py reads this table and nothing else):
    part     A  one game written in many ways          B  between games          C  the floor: settled trees as they are, and with bets
             D  negative sums: the recommended call with b = 1/2 and 1, no forecast, only the kind of game
    id, way, call, nodes      the tree of the pool, how it is rewritten (th02_games.ways; in C "bets x" with x times the size at which luck first
                              favours a losing move), a key of CALLS, how many nodes the run may visit
    T                         the traversals a player that this buys, foretold
    pull, free, price, told   the forecast and its parts (th02_games.tell), in payoffs. told = pull - free + price. In C: 2/3 * sum of sqrt(kappa / T)
    spread, count, differ     the three rivals (th02_games.rivals), times 1 / sqrt(T)
    kind                      settles: perfect play never mixes where play gets to. mixes: it does
"""
import sys
import time

import numpy as np
import pandas as pd

import th02_games as W
import th_pool as P

HOME, OUT = "F:/claude-hdd-scratch/theory/T02", P.RESULTS             # what is kept until the end, and the small results
CALLS = dict(plain=("cfr", "es", "1"), today=("dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10"), path=("dcfr:2:0.5:1", "os:0.6+even:all/predict", "1000/hold:10"),
             floor=("plus", "es/predict", "1"), half100=("dcfr:2:0.5:1", "es+even:opp/predict", "100/hold:10"), one100=("dcfr:2:1:1", "es+even:opp/predict", "100/hold:10"),
             one1000=("dcfr:2:1:1", "es+even:opp/predict", "1000/hold:10"))
# the forecast was chosen on these trees of the look half, so they aren't looked at again
SEEN = "signal-048 signal-083 signal-110 signal-120 duel-031 duel-083 duel-085 duel-096 leduc-011 leduc-016 leduc-018 leduc-044 liars-dice-027 liars-dice-030 liars-dice-039 liars-dice-043 goofspiel-023 goofspiel-034 goofspiel-042 goofspiel-058".split()
#           trees a family: A plain, of these also with the other two calls, D settled, D mixing. Nodes a run may visit
MANY = dict(look=(4, 0, 4, 3), test=(12, 6, 10, 6))
NODES = dict(look=dict(A=3e6, C=3e6, D=1e7), test=dict(A=3e6, B=1e7, C=1e7, D=1e7))
PIECES = 6


def by_lot(d, n, seed):
    """n trees of each family of the table d. A family's base trees take turns, in an order drawn by lot"""
    d = d.assign(z=np.random.default_rng(seed).random(len(d))).sort_values("z")
    d = d.assign(turn=d.groupby("base").cumcount()).sort_values(["turn", "z"])
    return [i for f in P.FAMILIES for i in d.index[d.family == f][:n]]


def chosen(half):
    """{part: ids}"""
    d, (a, other, settled, mixing) = P.table(), MANY[half]
    d = d[d.used_twin.isna() & d.pool_twins.isna() & (d.half.isin([half, "large"] if half == "test" else [half])) & ~d.index.isin(SEEN)]
    small = d[d.half != "large"]
    in_a = by_lot(small[small.nodes <= 1200], a, 938_001)
    return dict(A=in_a, other=[i for k, i in enumerate(in_a) if k % a < other], B=list(d.index) if half == "test" else [],
                C=list(small.index[small.mixes == 0]),
                D=by_lot(small[small.mixes == 0], settled, 938_002) + by_lot(small[small.mixes > 0], mixing, 938_003) + list(d.index[d.half == "large"]))


def lot(i):
    """The seed for what is drawn in rewriting the tree i"""
    return 938_000 + P.table().index.get_loc(i)


def row(part, i, way, call, nodes, game, sigma, kind, forecast=None, **more):
    T = nodes / W.visits(game, sigma, CALLS[call][1].startswith("os"))
    return dict(part=part, id=i, way=way, call=call, nodes=int(nodes), T=T, kind=kind) | (forecast(T) if forecast else {}) | more


def told(call, game, sigma, seed, fixed, draws=32):
    """What `row` asks for: the forecast at T"""
    est = dict(plain="es", today="esb", path="osb")[call]

    def at(T):
        pull, free, price = W.tell(game, sigma, est, int(T), draws, np.random.default_rng(seed), fixed)
        return dict(pull=pull, free=free, price=price, told=pull - free + price) | dict(zip(("spread", "count", "differ"), (v / T ** 0.5 for v in W.rivals(game, sigma))))
    return at


def bets(game, sigma, i, times):
    """The tree with bets on the hidden cards, `times` the size at which luck first favours a losing move. None if the tree has no such size"""
    found = W.first_bets(game, sigma, lot(i))
    return found and W.shifted(game, times * found[1] * found[0], f"bets {times}")


def rows(i, parts, half):
    """All rows of one tree"""
    game, s = P.load(i)
    nodes = NODES[half]
    kind, out = "settles" if P.table().mixes[i] == 0 else "mixes", []
    alone = tuple(v == 0 for v in s.free) if s.free else (False, False)                 # the player has one perfect plan only
    if i in parts["A"]:
        for k, (way, (new, sigma)) in enumerate(W.ways(game, s.sigma, lot(i)).items()):
            fixed = alone if way.split()[0] in ("as", "presents", "luck", "bets") else (False, False)
            plain = half == "look" or not way.startswith("presents")                    # which the plain call can't see: proved, and tested
            for call in ["plain"] * plain + ["today", "path"] * (i in parts["other"]):
                out.append(row("A", i, way, call, nodes["A"], new, sigma, kind, told(call, new, sigma, [lot(i), 10 + k], fixed)))
    if i in parts["B"]:
        out.append(row("B", i, "as it is", "plain", nodes["B"], game, s.sigma, kind, told("plain", game, s.sigma, [lot(i), 9], alone, 32 if len(game.nodes) <= 5000 else 16)))
    if i in parts["C"]:
        level = lambda g: lambda T: dict(told=float(2 / 3 * np.sqrt(W.floor_price(g, s.sigma) / T).sum()))
        out.append(row("C", i, "as it is", "floor", nodes["C"], game, s.sigma, kind, level(game)))
        for times in (0.9, 1.5, 4.0):
            if new := bets(game, s.sigma, i, times):
                out.append(row("C", i, f"bets {times}", "floor", nodes["C"], new, s.sigma, kind, level(new)))
    if i in parts["D"]:
        out += [row("D", i, "as it is", call, nodes["D"], game, s.sigma, kind) for call in ("today", "one1000", "half100", "one100")]
    return out


def main(half, piece=None):
    parts, path = chosen(half), f"{HOME}/told-{half}-{{}}.csv"
    ids = [i for i in P.table().index if any(i in v for v in parts.values())]
    if piece is None and half == "test":
        d = pd.concat([pd.read_csv(path.format(k)) for k in range(PIECES)])
    else:
        d = pd.DataFrame([r for i in ids[piece or 0::PIECES if half == "test" else 1] for r in rows(i, parts, half)])
    if piece is not None:
        return d.to_csv(path.format(piece), index=False)
    d = d.sort_values(["part", "id"], kind="stable")
    P.write(OUT / f"th02-told-{half}.csv.gz", d)
    print(d.groupby(["part", "call"], sort=False).agg(trees=("id", "nunique"), rows=("id", "size")).to_string())


if __name__ == "__main__":
    begun = time.process_time()
    main(sys.argv[1], *map(int, sys.argv[2:]))
    print(f"{time.process_time() - begun:.0f} s")
