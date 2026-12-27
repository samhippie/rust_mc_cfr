"""Follow-up F15 of batch 11: its eight fresh games            (C:/Users/Sam/.venvs/cfr-lab)

    python b11_f15_games.py fresh       four signal games and four dice games -> HOME/chosen.csv (every seed looked at, and why it was passed over), HOME/games. Looks at no network
    python b11_f15_games.py check       the files: shape, payoffs, and that no other topic's learner had them

CHOICE. Topic 79's own rule (t79_games.py), going on after the last seed it looked at. signal: topic 61's function (t61_games.choose) from place 547 of results/t51-seeds.csv on. Dice: random.Random("t79 D").randrange(10000, 100000) in their
order after topic 79's four. Both: the first four that are new by tree against every table of the lab, new by name, and unsettled (plain CFR's last strategy after 5,000 full passes over 1e-12 of the payoff range); signal also new by that last error.
Topics 79 to 82 are among the tables (results/t79-games.csv, t81-games.csv; 80 and 82 have no games of these kinds of their own), and so are F14's and F16's. For dice every list of used trees is looked at, too, which topic 79 didn't do.
"""

import json
import shutil
import sys

sys.dont_write_bytecode = True
import b11_f15_core as F
from b11_f15_core import C, K

LAST = 546                                                                  # the last place topic 79 looked at


def fresh():
    if F.CHOSEN.exists():
        sys.exit("the games are chosen")
    old = C.rows_of(K.CHOSEN)
    assert max(int(r["place"]) for r in old if r["family"] == "cards") == LAST
    import t61_core
    import t71_games as G
    F.HOME.mkdir(exist_ok=True)
    t61_core.HOME, t61_core.TABLE, t61_core.CORE, t61_core.LOCK, t61_core.QUIET = F.HOME, F.HOME / "chosen-signal.csv", C.CORE, C.LOCK, []
    import t35_games
    import t61_games as S
    S.C, S.BEFORE, S.WANTED = t61_core, LAST, 4
    for n in ("used-trees.csv", "used-last.json"):                          # what topic 79 worked out is taken over; known() adds every table since
        if not (F.HOME / n).exists():
            shutil.copyfile(K.HOME / n, F.HOME / n)
    seen, search = {}, S.known

    def known():
        seen["all"] = search()
        return seen["all"]
    S.known = known
    if not t61_core.TABLE.exists():
        S.choose()
    else:
        with t61_core.turn(60):
            known()
    names = t35_games.used()                                                # every game named in a result file
    rows = [dict(family="cards", place=r["place"], seed=r["seed"], game=r["game"], nodes=r["nodes"], tree=r["tree"], range=r["range"], cfr_last=r["cfr_last"], dropped=r["dropped"] or ("not new by name" if r["game"] in names else ""))
            for r in C.rows_of(t61_core.TABLE)]
    assert sum(r["dropped"] == "" for r in rows) == 4 and [int(r["place"]) for r in rows] == list(range(LAST + 1, LAST + 1 + len(rows)))
    # dice: topic 79's lines with its own label, after the seeds it looked at
    first = json.loads((C.DATA / "t71/known.json").read_text())
    trees, names, turn, draw = dict(first["trees"]) | seen["all"][0], names | set(first["names"]), C.Turn(), G.seeds("t79 D")
    for f in C.RESULTS.glob("*.csv"):
        with open(f, encoding="utf-8") as x:
            head = x.readline().strip().split(",")
        if "tree" in head and "game" in head:
            d = C.rows_of(f)
            trees |= {r["tree"]: r["game"] for r in d if r["tree"]}
            names |= {r["game"] for r in d}
    before = [r for r in old if r["family"] == "dice"]
    assert [next(draw) for _ in before] == [int(r["seed"]) for r in before]
    assert all(r["tree"] in trees and (r["game"] in names or r["dropped"].startswith("not new")) for r in old), "topic 79's games are missing in the tables"
    while sum(r["family"] == "dice" and r["dropped"] == "" for r in rows) < 4:
        turn.piece(5)
        s = next(draw)
        g = K.DICE.format(s)
        assert g not in C.HELD
        h, t = G.tree(g)
        assert t.NI == 1024 and int((t.nact > 1).sum()) == 512
        last = G.last_errors([g])[g] / t.range
        rows.append(dict(family="dice", place="", seed=s, game=g, nodes=t.n, tree=h, range=t.range, cfr_last=last, dropped=f"not new: {trees[h]}" if h in trees else "not new by name" if g in names else "settled" if last <= 1e-12 else ""))
        trees.setdefault(h, g)
        assert len(rows) < 60
    turn.end()
    print(f"{len(trees)} known trees and {len(names)} names at the dice", flush=True)
    C.table(F.CHOSEN, rows)
    files()


def files():
    import t29_views
    import t71_views as V

    def make(g):
        assert g not in C.HELD
        if F.file(g).exists():
            return
        F.GAMES.mkdir(exist_ok=True)
        if K.family_of(g) == "cards":
            t29_views.HOME = F.HOME                                         # where it writes; its program keeps its place
            t29_views.prepare(g)
        else:
            V.prepare(g, F.file(g))
    C.turns(F.fresh(), make, 5)
    check()


def check():
    import t69_games as T

    def shape(g):
        j = json.loads(F.file(g).read_text())
        assert j["game"] == g and abs(max(j["value"]) - min(j["value"]) - 2) < 1e-12
        assert (len(j["player"]), j["actions"], len(j["inputs"][0])) == ((1160, 3, 33) if K.family_of(g) == "cards" else (1024, 9, 13)), g
        return T.content(F.file(g))
    mine = {shape(g): g for g in F.fresh()}
    assert len(mine) == 8 and [K.family_of(g) for g in F.fresh()] == ["cards"] * 4 + ["dice"] * 4
    size = [F.file(g).stat().st_size for g in F.fresh()]
    others = [p for p in C.DATA.glob("*/games*/*.json") if F.HOME not in p.parents and 0.5 * min(size) < p.stat().st_size < 2 * max(size)]
    same = [(mine[h], str(p)) for p in others if (h := T.content(p)) in mine]
    assert not same, same
    print(f"{len(others)} files of about this size in other topics' folders: none holds one of the eight fresh games")
    for r in C.rows_of(F.CHOSEN):
        print("  ", r["family"], r["place"], r["seed"], r["tree"], r["cfr_last"][:8], r["dropped"] or "counts")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(fresh=fresh, check=check)
    if what not in stages:
        sys.exit(__doc__)
    F.begin(f"games {what}")
    stages[what]()
