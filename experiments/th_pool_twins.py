"""Which trees of the pool are a used game, or one another, with the cards renamed? -> results/th-pool-twins.csv

    python experiments/th_slot.py --who pool --most 100 -- PYTHON experiments/th_pool_twins.py

The pool skips a tree that is the same as a used one number by number, as topics 17, 25 and 35 did. That lets through a game that is
the same up to names: a `signal` game draws its table of who wins by lot, and two tables are often one with the cards in another
order. On such twins every rule makes the same errors up to rounding, or, if only the size of the payoffs differs, the same shares.
So they are no fresh evidence. This script finds and labels them, nothing more. It was written after the draw, and no rule runs here.

Two steps. `numbers`: what a renaming can't change, worked out under uniform play and cheap. Trees that agree in all of them are then
compared by `colours`, which describe each node by everything above and below it, blind to the order of chance's outcomes and to the
numbers of information sets. The table has a row for each tree with a twin: id, used_twin (a game in the lists of topics 4, 17, 25, 34
and 35), pool_twins (ids). th_pool.table() shows both columns.
"""

import sys
from collections import defaultdict

sys.dont_write_bytecode = True

import th_games as G
import th_pool as P
import numpy as np
import pandas as pd


def numbers(game):
    """Sizes, and over the payoff range: the value of uniform play, the best answers to it, two moments of the payoffs, and the
    losses of all moves against it, sorted and summed with weights 1, 2, 3, ..."""
    x, r = game.plans(game.uniform()), game.range
    lost = np.sort(np.r_[game.losses(0, x), game.losses(1, x)] / r)
    v = [game.value(x) / r, *(game.side[p].values(game.gradient(p, x[1 - p]))[0][0] / r for p in (0, 1)),
         *((game.end_chance * (game.end_value / r) ** k).sum() for k in (2, 3)), lost @ np.arange(1, len(lost) + 1) / len(lost) ** 2]
    return len(game.nodes), *(side.m for side in game.side), *(f"{a:.8e}" if abs(a) > 1e-12 else "0" for a in v)


def colours(game, rounds=5):
    kind, edges, info, child = (a.tolist() for a in (game.nodes["kind"], game.nodes["edges"], game.nodes["info"], game.child))
    first, prob = (np.cumsum(edges) - edges).tolist(), np.round(game.prob, 12).tolist()
    value, sets = (np.round(game.nodes["value"] / game.range, 9) + 0.0).tolist(), [0] * len(game.owner)
    for _ in range(rounds):                                      # each round knows the sets' colours from the one before
        below, above, there = [0] * len(kind), [0] * len(kind), defaultdict(list)
        for i in reversed(range(len(kind))):
            e = range(first[i], first[i] + edges[i])
            kids = sorted((prob[j], below[child[j]]) for j in e) if kind[i] == 1 else [below[child[j]] for j in e]
            below[i] = hash((kind[i], value[i], sets[info[i]] if kind[i] > 1 else 0, *kids))
        for i in range(len(kind)):
            if kind[i] > 1:
                there[info[i]].append((below[i], above[i]))
            for j in range(first[i], first[i] + edges[i]):
                above[child[j]] = hash((above[i], below[i], prob[j] if kind[i] == 1 else j - first[i]))
        sets = [hash(tuple(sorted(there[k]))) for k in range(len(sets))]
    return hash((below[0], *sorted(sets)))


def main():
    a, b, c = (colours(G.Game.lab(n)) for n in ("signal:seed=9723", "signal:seed=9723+scale:3", "signal:seed=9723+noise:0.0001:920007"))
    assert a == b != c, "colours don't tell games apart"
    known, pool = P.Lines(P.HOME / "trees.jsonl"), P.pool()
    alike, topic = defaultdict(list), {}
    for name in pool.name:
        alike[numbers(G.Game.lab(name))].append(name)
    path = P.HOME / "twin.tree"
    for tree, text in P.used(known).items():
        name, _, n = text.rpartition(" of topic ")
        if name not in topic:                                    # a list's hash and today's may both be there
            topic[name] = n
            G.lab("export", name, path)
            alike[numbers(G.Game.load(path, name))].append(name)
    path.unlink()
    ids, rows = dict(zip(pool.name, pool.id)), []
    for names in alike.values():
        if len(names) > 1 and any(n in ids for n in names):
            groups = defaultdict(list)
            for n in names:
                groups[colours(G.Game.lab(n))].append(n)
            for group in groups.values():
                old = [n for n in group if n in topic]
                rows += [dict(id=ids[n], used_twin=f"{old[0]} of topic {topic[old[0]]}" if old else "",
                              pool_twins=" ".join(ids[m] for m in group if m in ids and m != n))
                         for n in group if n in ids and len(group) > 1]
    P.write(P.RESULTS / "th-pool-twins.csv", sorted(rows, key=lambda r: list(pool.id).index(r["id"])))


if __name__ == "__main__":
    main()
