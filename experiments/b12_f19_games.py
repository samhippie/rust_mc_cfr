"""F19's eight fresh card games            (called by b12_f19_runs.py games)

CHOICE by topic 85's rules (t85_games.py). signal: topic 61's function (t61_games.choose) from place 558 of results/t51-seeds.csv on; 551 to 554 are topic 85's, 555 to 557 were looked at by topic 86. Leduc: leduc:bets=B+noise:0.1:SEED with B = 2-4, 2-2,
1-3, 1-2 in this order; the seeds are random.Random("t85 L").randrange(10000, 100000) in their order after topic 85's four, each used once. Both: new by tree against every table of the lab and every topic's list of used trees, with F15's, topic 85's
and topic 86's games among them; new by name, also as a file's name; unsettled (plain CFR's last strategy after 5,000 full passes over 1e-12 of the payoff range); signal also new by that last error. A seed that fails is written down with the
reason, and the next one is taken. Files, exact play (for the trainer's readings only) and the look into other topics' folders are t85_games.py's.
"""

import csv
import json
import random
import shutil

import b12_f19_core as K
import t71_core as M
import t85_games as G                                                       # after the core, so that its HOME is ours

HOME, T, LAST = K.HOME, K.T, 557
assert G.HOME == G.K.HOME == HOME
LISTS = {"F15": K.DATA / "b11-f15/chosen.csv", "topic 85": K.T85 / "chosen.csv", "topic 86": K.T86 / "chosen.csv"}


def taken_over():
    """HOME/used-trees.csv and used-last.json, which t61_games.known reads, begin with what topic 86 had (F15's and topic 85's games are in it), and with topic 86's own games"""
    if (HOME / "used-last.json").exists():
        return
    rows = M.rows_of(LISTS["topic 86"])
    assert max(int(r["place"]) for r in rows if r["family"] == "signal") == LAST
    shutil.copyfile(K.T86 / "used-trees.csv", HOME / "used-trees.csv")
    with open(HOME / "used-trees.csv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([r["game"], r["nodes"], r["tree"]] for r in rows)
    M.write(HOME / "used-last.json", json.dumps(json.loads((K.T86 / "used-last.json").read_text()) | {r["game"]: float(r["cfr_last"]) for r in rows if r["cfr_last"]}, indent=0))


def choose():
    import t61_core
    t61_core.HOME, t61_core.TABLE, t61_core.CORE, t61_core.LOCK, t61_core.QUIET = HOME, HOME / "chosen-signal.csv", M.CORE, M.LOCK, []
    import t35_games
    import t61_games as S
    S.C, S.BEFORE, S.WANTED = t61_core, LAST, 4
    taken_over()
    seen, search = {}, S.known

    def known():
        seen["all"] = search()
        return seen["all"]
    S.known = known
    if t61_core.TABLE.exists():
        with t61_core.turn(60):
            known()
    else:
        S.choose()
    trees, names = seen["all"][0], t35_games.used()                         # S.choose has added the seeds it looked at; every game named in a result file
    rows = [dict(family="signal", place=r["place"], seed=r["seed"], game=r["game"], nodes=r["nodes"], tree=r["tree"], range=r["range"], cfr_last=r["cfr_last"], dropped=r["dropped"]) for r in M.rows_of(t61_core.TABLE)]
    assert not any({r["game"], T.file_of(r["game"])} & names for r in rows if not r["dropped"]) and [int(r["place"]) for r in rows] == list(range(LAST + 1, LAST + 1 + len(rows)))
    # are the games of the last rounds found? By the list, and two of them hashed anew
    old = {k: M.rows_of(p) for k, p in LISTS.items()}
    assert all(trees.get(r["tree"]) for x in old.values() for r in x), "used games are missing among the used trees"
    again = [next(r for r in old["topic 85"] if r["family"] == "leduc"), next(r for r in old["topic 86"] if r["family"] == "signal" and not r["dropped"])]
    turn = M.Turn()
    turn.piece(6)
    assert all(t35_games.look(r["game"])[0] == r["tree"] and trees[r["tree"]] == r["game"] for r in again), "a used game isn't found"
    print("found among the used trees: " + ", ".join(f"{len(x)} games of {k}" for k, x in old.items()), flush=True)
    rng, had = random.Random("t85 L"), set()
    before = [int(r["seed"]) for r in old["topic 85"] if r["family"] == "leduc"]
    while len(had) < len(before):
        s = rng.randrange(10_000, 100_000)
        assert s == before[len(had)], "topic 85's seeds aren't the first of the label"
        had.add(s)
    for bet in T.LEDUC:
        while True:
            s = rng.randrange(10_000, 100_000)
            if s in had:
                continue
            had.add(s)
            g = f"leduc:bets={bet}+noise:0.1:{s}"
            assert not t61_core.held(g)
            turn.piece(6)
            h, nodes, _, choice = t35_games.look(g)
            r = dict(family="leduc", place="", seed=s, game=g, nodes=nodes, tree=h, dropped="not new by name" if {g, T.file_of(g)} & names else f"not built: {h}" if not nodes else f"not new: tree of {trees[h]}" if h in trees else "")
            if not r["dropped"]:
                trees[h] = g
                r["cfr_last"], r["range"] = S.last_errors([g])[g]
                r["dropped"] = "" if r["cfr_last"] > 1e-12 else "settled"
                assert choice
            rows.append(r)
            print(f"  Leduc {bet}, seed {s}: {r['dropped'] or 'counts'}", flush=True)
            if not r["dropped"]:
                break
    turn.end()
    print(f"{len(trees)} known trees and {len(names)} names at the end", flush=True)
    M.table(T.CHOSEN, rows, ["family", "place", "seed", "game", "nodes", "tree", "range", "cfr_last", "dropped"])
