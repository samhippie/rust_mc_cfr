"""Topic 79: the games' true states for arm W, and the fresh games of the main part            (C:/Users/Sam/.venvs/cfr-lab)

    python t79_games.py trees       a tree file for each used game (tries and gate) -> HOME/trees
    python t79_games.py fresh       four signal games and four dice games -> HOME/chosen.csv (every seed looked at, and why it was passed over), HOME/games. Looks at no network
    python t79_games.py check       the fresh games' files: shape, payoffs, and that no other topic's learner had them

A TREE FILE is the lab's own tree (t71/bin's program), checked against the learner's file: the same endings in the same order, with the same chances, payoffs and moves. By state: kind (0 end, 1 chance, 2 and 3 the seats), first and many
(its edges), infoset, leaf (its number in the learner's file). By edge: child, move (kind of move, -1 for chance), chance. By ending: the states where each seat decided on the way, in the learner's order.

CHOICE. signal: topic 61's own (t61_games.choose) from place 540 of results/t51-seeds.csv on. Dice: seeds from random.Random("t79 D").randrange(10000, 100000) in their order, as topic 72 did for D4. Both: the first four that are new by tree
against every table of the lab, new by name, and unsettled (plain CFR's last strategy after 5,000 full passes over 1e-12 of the payoff range).
"""

import json
import shutil
import sys

sys.dont_write_bytecode = True
import t79_core as K
from t79_core import C

import numpy as np


def write_tree(game):
    import t27_noise
    import t71_views                                                        # noqa: F401, sets t27_noise's program
    assert game not in C.HELD
    t, g = t27_noise.tree_of(game), json.loads(K.file(game).read_text())
    A, leaf, chance, own, at, k = g["actions"], [-1] * t.n, [1.0] * t.n, [((), ())] * t.n, [((), ())] * t.n, 0
    move = [-1 if s < 0 else g["legal"][t.slot_inf[s]][s - t.off[t.slot_inf[s]]] for s in t.slot]
    for u in range(t.n):
        if t.kind[u] == 0:
            leaf[u] = k
            assert [list(x) for x in own[u]] == g["own"][k] and chance[u] == g["chance"][k] and float(t.value[u] * 2 / t.range) == g["value"][k], (game, k)
            k += 1
            continue
        p = t.kind[u] - 2
        for e in range(t.first[u], t.first[u] + t.nedges[u]):
            v = t.echild[e]
            chance[v], own[v], at[v] = chance[u] * (t.cprob[e] if p < 0 else 1.0), own[u], at[u]
            if p >= 0:
                own[v] = tuple(o + (int(t.infoset[u] * A + move[e]),) if q == p else o for q, o in enumerate(own[u]))
                at[v] = tuple(o + (u,) if q == p else o for q, o in enumerate(at[u]))
    assert k == len(g["own"]) and t.player.tolist() == g["player"]
    C.write(K.tree(game), json.dumps(dict(game=game, kind=t.kind.tolist(), first=t.first.tolist(), many=t.nedges.tolist(), infoset=t.infoset.tolist(), leaf=leaf, child=t.echild.tolist(), move=[int(x) for x in move], chance=t.cprob.tolist(),
                                          at=[[list(map(int, x)) for x in at[u]] for u in np.nonzero(t.kind == 0)[0]])))
    print(f"  {game}: {t.n} states, {k} endings as in the learner's file; {int((t.kind == 1).sum())} chance states", flush=True)


def trees():
    C.turns([g for g in [*K.USED.values(), *K.GATE["dice"], *K.GATE["cards"]] if not K.tree(g).exists()], write_tree, 4)


def fresh():
    if K.CHOSEN.exists():
        sys.exit("the games are chosen")
    import pandas as pd
    import t61_core
    import t71_games as G
    # signal: topic 61's choice with this topic's folder; what earlier topics worked out is taken over
    t61_core.HOME, t61_core.TABLE, t61_core.CORE, t61_core.LOCK, t61_core.QUIET = K.HOME, K.HOME / "chosen-signal.csv", C.CORE, C.LOCK, []
    import t61_games as S
    S.C, S.BEFORE, S.WANTED = t61_core, 539, 4
    if not t61_core.TABLE.exists():
        shutil.copyfile(C.DATA / "t69/used-trees.csv", K.HOME / "used-trees.csv")
        old = json.loads((C.DATA / "t69/used-last.json").read_text())
        for r in pd.read_csv(C.RESULTS / "t69-games.csv").dropna(subset=["cfr_last"]).itertuples():
            old[r.game] = r.cfr_last
        (K.HOME / "used-last.json").write_text(json.dumps(old, indent=0))
        S.choose()
    rows = [dict(family="cards", place=r["place"], seed=r["seed"], game=r["game"], nodes=r["nodes"], tree=r["tree"], range=r["range"], cfr_last=r["cfr_last"], dropped=r["dropped"]) for r in C.rows_of(t61_core.TABLE)]
    # dice: topic 72's choice with this topic's label
    known = json.loads((C.DATA / "t71/known.json").read_text())
    trees, names, turn, draw = dict(known["trees"]), set(known["names"]), C.Turn(), G.seeds("t79 D")
    for f in C.RESULTS.glob("*.csv"):
        with open(f, encoding="utf-8") as x:
            head = x.readline().strip().split(",")
        if "tree" in head and "game" in head:
            d = C.rows_of(f)
            trees |= {r["tree"]: r["game"] for r in d if r["tree"]}
            names |= {r["game"] for r in d}
    while sum(r["family"] == "dice" and r["dropped"] == "" for r in rows) < 4:
        turn.piece(5)
        s = next(draw)
        g = K.DICE.format(s)
        h, t = G.tree(g)
        assert t.NI == 1024 and int((t.nact > 1).sum()) == 512
        last = G.last_errors([g])[g] / t.range
        rows.append(dict(family="dice", place="", seed=s, game=g, nodes=t.n, tree=h, range=t.range, cfr_last=last, dropped=f"not new: {trees[h]}" if h in trees else "not new by name" if g in names else "settled" if last <= 1e-12 else ""))
        trees.setdefault(h, g)
        assert len(rows) < 60
    turn.end()
    C.table(K.CHOSEN, rows)
    files()


def files():
    import t29_views
    import t71_views as V

    def make(g):
        out = K.HOME / "games" / f"{C.file_of(g)}.json"
        if out.exists():
            return
        out.parent.mkdir(exist_ok=True)
        if K.family_of(g) == "cards":
            t29_views.HOME = K.HOME                                         # where it writes; its program keeps its place
            t29_views.prepare(g)
        else:
            V.prepare(g, out)
    C.turns(K.fresh(), make, 5)
    check()


def check():
    import t69_games as T

    def shape(g):
        j = json.loads(K.file(g).read_text())
        assert j["game"] == g and abs(max(j["value"]) - min(j["value"]) - 2) < 1e-12
        assert (len(j["player"]), j["actions"], len(j["inputs"][0])) == ((1160, 3, 33) if K.family_of(g) == "cards" else (1024, 9, 13)), g
        return T.content(K.file(g))
    mine = {shape(g): g for g in K.fresh()}
    assert len(mine) == 8
    size = [K.file(g).stat().st_size for g in K.fresh()]
    others = [p for p in C.DATA.glob("*/games*/*.json") if K.HOME not in p.parents and 0.5 * min(size) < p.stat().st_size < 2 * max(size)]
    same = [(mine[h], str(p)) for p in others if (h := T.content(p)) in mine]
    assert not same, same
    print(f"{len(others)} files of about this size in other topics' folders: none holds one of the eight fresh games")
    for r in C.rows_of(K.CHOSEN):
        print("  ", r["family"], r["place"], r["seed"], r["tree"], r["cfr_last"][:8], r["dropped"] or "counts")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(trees=trees, fresh=fresh, check=check)
    if what not in stages:
        sys.exit(__doc__)
    K.begin(f"games {what}")
    stages[what]()
