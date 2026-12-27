"""Topic 81: its fresh games            (C:/Users/Sam/.venvs/cfr-lab)

    python t81_games.py goofspiel       eight Goofspiels, the first four for Part 1, the others to replace one (below); the learner's files -> HOME/games
    python t81_games.py duel            sixteen duels of four stages for Part 2, which was dropped afterwards: they were never scored. Types are looked at before anything is solved
    python t81_games.py weak            after the Goofspiels are trained and the coordinator said go: a game whose PPO networks a perfect answer wins under 0.01 from (mean of both seeds) is dropped, the next one moves up
All -> results/t81-games.csv, every candidate and what became of it. Dice and cards come from topic 79 (its chosen.csv) and aren't drawn here.

NAMES. `goofspiel:4:info=winners+noise:0.2:S` as in topic 72 and `duel:seed=S:stages=4:see=1` as in follow-up F13, 5,000 to 200,000 nodes; S from random.Random("t81 G") and random.Random("t81 duel"), randrange(10000, 100000), in their
order without repeats. PASSED OVER, looked at in this order:
  name       the game, or its seed in this family, is in a result table of the lab, on the wiki's lists or in the notes of batches 10 and 11 (t83_games.used)
  not built, size
  one type   duels: a side with a single type has nothing hidden
  choice     a side has none
  tree       of a game the lab knows
  settled    plain CFR's last strategy after 5,000 full passes (1,000 over 60,000 nodes) is at most 1e-12 of the range
  twin       a used game has as many nodes and the same last error
"""

import math
import sys

sys.dont_write_bytecode = True
import t83_games as G                                                       # first: they set their topics' folders, t81_core then ours
import f13_duels as F
import t75_runs as R
import t81_core as K
from t81_core import C

C.use("t81")
NAMES = {"goofspiel": ("t81 G", "goofspiel:4:info=winners+noise:0.2:{0}", 8), "duel": ("t81 duel", "duel:seed={0}:stages=4:see=1", 16)}
COLUMNS = "kind draw seed game dropped nodes places types1 types2 range tree passes cfr_last".split()


def rows():
    return C.rows_of(K.GAMES) if K.GAMES.exists() else []


def draw(kind):
    label, name, wanted = NAMES[kind]
    table, turn = rows(), C.Turn()
    old = [r for r in table if r["kind"] == kind]
    got = sum(r["dropped"] == "" for r in old)
    if got == wanted:
        return show()
    turn.piece(60)
    have, twins, names, off = G.used()
    print(f"{len(have)} trees and {len(names)} names known, {len(off[kind])} seeds of the family", flush=True)
    for r in table:
        if r["tree"]:
            have.setdefault(r["tree"], r["game"])
        if r["cfr_last"]:
            twins[int(r["nodes"]), float(r["cfr_last"])] = r["game"]
    for n, seed in enumerate(G.draws(label), 1):
        if got == wanted:
            break
        if n <= len(old):                                                   # it can be ended and goes on where it was
            assert int(old[n - 1]["seed"]) == seed
            continue
        turn.piece(8)
        game = name.format(seed)
        r = dict.fromkeys(COLUMNS, "") | dict(kind=kind, draw=n, seed=seed, game=game)
        table.append(r)
        if game in names or game in C.HELD or seed in off[kind]:
            r["dropped"] = "name"
        else:
            h, nodes, places, span, choice = R.look(game)
            r |= dict(nodes=nodes, places=places, tree=h if nodes else "", range=span)
            r["dropped"] = f"not built: {h}" if not nodes else "size" if kind == "duel" and not 5000 <= nodes <= 200_000 else ""
            if not r["dropped"] and kind == "duel":
                r["types1"], r["types2"] = F.types(game)
                r["dropped"] = "one type" if min(r["types1"], r["types2"]) < 2 else ""
            if not r["dropped"]:
                r["dropped"] = "choice" if not choice else f"tree of {have[h]}" if h in have else ""
            if nodes:
                have.setdefault(h, game)
            if not r["dropped"]:
                r["passes"], x = R.plain_cfr(game, span, nodes)
                same = [g for (k, y), g in twins.items() if k == nodes and math.isclose(x, y, rel_tol=1e-6)] if x > R.SETTLED else []
                r |= dict(cfr_last=x, dropped="settled" if not x > R.SETTLED else f"twin of {same[0]}" if same else "")
                twins[nodes, x] = game
            if not r["dropped"] and kind == "goofspiel":
                G.prepare(kind, game, K.HOME)
            print(f"  {kind} draw {n}, {game}: {r['dropped'] or 'COUNTS'}; {nodes} nodes", flush=True)
        got += r["dropped"] == ""
        C.table(K.GAMES, table, COLUMNS)
    turn.end()
    show()


def show():
    for kind in NAMES:
        x = [r for r in rows() if r["kind"] == kind]
        why = {}
        for r in x:
            w = str(r["dropped"]).split(" of ")[0].split(":")[0] or "count"
            why[w] = why.get(w, 0) + 1
        print(kind, why, [int(r["seed"]) for r in x if r["dropped"] == ""])


def weak():
    assert (K.HOME / "GO").exists()
    table = rows()
    for game in K.fresh("goofspiel"):
        with C.lock(3):
            g = K.Game(K.file(game))
            e = [g.perfect(N) for N in K.networks(K.part(game, "P"), g).values()]
        print(game, e)
        if sum(e) / len(e) < 0.01:
            next(r for r in table if r["game"] == game)["dropped"] = "network under 0.01"
    C.table(K.GAMES, table, COLUMNS)
    show()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("goofspiel", "duel", "weak"):
        sys.exit(__doc__)
    K.begin(f"games {what}")
    weak() if what == "weak" else draw(what)
