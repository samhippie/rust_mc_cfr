"""Topic 76: six fresh Goofspiel games            (C:/Users/Sam/.venvs/cfr-lab)

    python t76_games.py            -> results/t76-games.csv (every seed looked at, and why it was passed over), HOME/games.json (the six) and the learner's files in HOME/games

goofspiel:4:info=winners+noise:0.2:S, chosen as topic 72 did: S from random.Random("t76 G").randrange(10000, 100000) in their order, without repeats; the first six that are new by tree, by name and by number, and unsettled (plain CFR's last
strategy after 5,000 full passes over 1e-12 of the payoff range). By number: no result table, no list of batch 10 and neither page of the wiki on used games names a changed Goofspiel with this seed.
"""

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as C
import t71_games as G
import t72_core as K

C.BUDGET["t76"] = 1.5 * 3600
C.use("t76")
FRESH, NOTES = 6, Path("C:/Users/Sam/repos/claude-scratch")


def numbers():
    """The seed of every changed Goofspiel that anything names"""
    files = [*C.RESULTS.glob("*.csv"), *(NOTES / "wiki/games").glob("*.md"), *(NOTES / "research_topics_10").rglob("*.md"), *(C.DATA / x for x in ("t77/games.json",) if (C.DATA / x).exists())]
    out = set()
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        out |= {int(s) for s in re.findall(r"goofspiel[^\s,;|\"`]*?(?:noise|skew|mistake|drop|dup):[\d.:]*?(\d+)(?![\d.])", text)}
    return out | {int(r["seed"]) for r in C.rows_of(K.TABLE) if r["kind"] in ("G", K.BESIDE)}


def main():
    have, rows, turn = json.loads((C.DATA / "t71/known.json").read_text()), [], C.Turn()
    trees, names = dict(have["trees"]), set(have["names"])
    for f in C.RESULTS.glob("*.csv"):
        with open(f, encoding="utf-8") as x:
            head = x.readline().strip().split(",")
        if "tree" in head and "game" in head:
            trees |= {r["tree"]: r["game"] for r in C.rows_of(f)}
            names |= {r["game"] for r in C.rows_of(f)}
    taken, draw = numbers(), G.seeds("t76 G")
    print(f"{len(trees)} known trees, {len(taken)} seeds of changed Goofspiels: {sorted(taken)}")
    while sum(r["dropped"] == "" for r in rows) < FRESH:
        turn.piece(5)
        s = next(draw)
        g = K.name_of("G", s)
        h, t = G.tree(g)
        assert t.NI == K.KINDS["G"][3] and int((t.nact > 1).sum()) == K.KINDS["G"][4]
        last = G.last_errors([g])[g] / t.range
        why = f"not new: {trees[h]}" if h in trees else "not new by name" if g in names else "not new by number" if s in taken else "settled" if last <= 1e-12 else ""
        rows.append(dict(seed=s, game=g, nodes=t.n, places=t.NI, tree=h, range=t.range, cfr_last=last, dropped=why))
        trees.setdefault(h, g)
        assert len(rows) < 40
    import t71_views as V
    good = [r["game"] for r in rows if r["dropped"] == ""]
    for g in good:
        turn.piece(5)
        V.prepare(g, G.json_of(g))
    turn.end()
    C.table(C.RESULTS / "t76-games.csv", rows)
    C.write(C.HOME / "games.json", json.dumps(dict(seeds=[r["seed"] for r in rows if r["dropped"] == ""], games=good), indent=1))
    print(f"{len(rows)} seeds looked at; " + (C.HOME / "games.json").read_text())


if __name__ == "__main__":
    if (C.HOME / "games.json").exists():
        sys.exit("the games are chosen")
    C.begin("games")
    main()
