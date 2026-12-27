"""Topic 85's eight fresh card games            (called by t85_runs.py games)

CHOICE. signal: topic 79's own rule, topic 61's function (t61_games.choose), from place 551 of results/t51-seeds.csv on, as F15 did before (b11_f15_games.py). Leduc: leduc:bets=B+noise:0.1:SEED with B = 2-4, 2-2, 1-3, 1-2 in this order; the seeds
are random.Random("t85 L").randrange(10000, 100000) in their order, each used once. Both: new by tree against every table of the lab and every topic's list of used trees, new by name, unsettled (plain CFR's last strategy after 5,000 full
passes over 1e-12 of the payoff range); signal also new by that last error. A seed that fails is written down with the reason, and the next one is taken.
F15's four signal games stand in the lab's tables under their files' names only (results/b11-f15.csv), where the search doesn't find them: their trees and last errors are added here.
FILES: t29_views.prepare as it is (topic 68 added the tree for a trainer of its own; F14's doesn't read it). No learner's file in another topic's folder may hold the same game.
EXACT PLAY as for topic 61's games (UC to 1e-12 of the range, 20,000 passes at most), for the trainer's readings only.
"""

import csv
import json
import random
import shutil
import statistics
import subprocess
import types

import t71_core as M
import t85_core as K

HOME, F15 = K.HOME, K.C.DATA / "b11-f15"
LAST = 550                                                                  # F15's last place
USED = {"leduc:bets=2-4+noise:0.1:10001": "de311c58b116a11d", "leduc:bets=1-3+noise:0.1:10006": "24826ecd0ed688d9"}      # topic 68's, to see that a used game is found


def taken_over():
    """HOME/used-trees.csv and used-last.json, which t61_games.known reads, begin with what F15 had, and with F15's own games"""
    if (HOME / "used-last.json").exists():
        return
    rows = M.rows_of(F15 / "chosen.csv")
    assert max(int(r["place"]) for r in rows if r["family"] == "cards") == LAST
    shutil.copyfile(F15 / "used-trees.csv", HOME / "used-trees.csv")
    with open(HOME / "used-trees.csv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([r["game"], r["nodes"], r["tree"]] for r in rows)
    M.write(HOME / "used-last.json", json.dumps(json.loads((F15 / "used-last.json").read_text()) | {r["game"]: float(r["cfr_last"]) for r in rows}, indent=0))


def choose():
    import t61_core
    t61_core.HOME, t61_core.TABLE, t61_core.CORE, t61_core.LOCK, t61_core.QUIET = HOME, HOME / "chosen-signal.csv", M.CORE, M.LOCK, []
    import t35_games
    import t61_games as S
    S.C, S.BEFORE, S.WANTED = t61_core, LAST, 4
    taken_over()
    seen, search = {}, S.known

    def known():
        x = search()
        seen["trees"] = x[0]
        return x
    S.known = known
    if t61_core.TABLE.exists():
        with t61_core.turn(60):
            known()
    else:
        S.choose()
    trees = seen["trees"]                                                   # S.choose has added the seeds it looked at
    names = t35_games.used()                                                # every game named in a result file; a name in a list of used trees is found by its tree
    rows = [dict(family="signal", place=r["place"], seed=r["seed"], game=r["game"], nodes=r["nodes"], tree=r["tree"], range=r["range"], cfr_last=r["cfr_last"], dropped=r["dropped"]) for r in M.rows_of(t61_core.TABLE)]
    assert not any(r["game"] in names for r in rows if not r["dropped"]) and [int(r["place"]) for r in rows] == list(range(LAST + 1, LAST + 1 + len(rows)))
    assert all(trees.get(r["tree"]) for r in M.rows_of(F15 / "chosen.csv")) and all(trees.get(h) and t35_games.look(g)[0] == h for g, h in USED.items()), "used games aren't found"
    rng, had, turn = random.Random("t85 L"), set(), M.Turn()
    for bet in K.LEDUC:
        while True:
            s = rng.randrange(10_000, 100_000)
            if s in had:
                continue
            had.add(s)
            g = f"leduc:bets={bet}+noise:0.1:{s}"
            assert not t61_core.held(g)
            turn.piece(6)
            h, nodes, _, choice = t35_games.look(g)
            r = dict(family="leduc", place="", seed=s, game=g, nodes=nodes, tree=h, dropped="not new by name" if g in names else f"not built: {h}" if not nodes else f"not new: tree of {trees[h]}" if h in trees else "")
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
    M.table(K.CHOSEN, rows, ["family", "place", "seed", "game", "nodes", "tree", "range", "cfr_last", "dropped"])


def make(g):
    """The learner's file and exact play"""
    import t29_views
    import t61_core
    import t61_games as S
    t61_core.HOME = t29_views.HOME = HOME                                   # where they write; the program keeps its place
    if not K.game_file(g).exists():
        t29_views.prepare(g)
    out = K.exact_file(g).with_suffix(".f64")
    if not out.with_suffix(".json").exists():
        S.C = types.SimpleNamespace(HOME=HOME, name_of=lambda g: g, json_of=lambda g, home=None: K.game_file(g))
        S.solve((g, HOME, out))


def median_visits(g, games):
    """Median over places of the visits a pass, expected under even play, from the learner's file alone"""
    A, n = g["actions"], [0.0] * len(g["player"])
    for c, own in zip(g["chance"], g["own"]):
        way = [s // A for o in own for s in o]
        for i in way:
            c /= len(g["legal"][i])
        for i in way:
            n[i] += c * games
    first = sum(x for x, p, b in zip(n, g["player"], g["before"]) if p == 0 and b < 0)
    assert abs(first / games - 1) < 1e-9                                    # player 1 begins every game, once
    return statistics.median(n)


def check():
    """Shape, payoffs, range, visits, and that no other topic's learner had one of them"""
    import t69_games as T
    shapes, rows, mine = {"signal": (1160, 3, 33), "leduc": (288, 3, 25)}, [], {}      # places, moves, inputs, as topics 79 and 68 had them
    chosen = {r["game"]: r for r in M.rows_of(K.CHOSEN)}
    for g in K.fresh():
        j, f = json.loads(K.game_file(g).read_text()), K.family_of(g)
        shape = len(j["player"]), j["actions"], len(j["inputs"][0]), len(j["value"])
        assert j["game"] == g and abs(max(j["value"]) - min(j["value"]) - 2) < 1e-12
        assert len({tuple(x) for x in j["inputs"]}) == shape[0] and shape[:3] == shapes[f], (g, shape)
        mine[T.content(K.game_file(g))] = g
        x = json.loads(K.exact_file(g).with_suffix(".json").read_text())
        rows.append(dict(game=g, places=shape[0], moves=shape[1], inputs=shape[2], ends=shape[3], lowest=min(j["value"]), highest=max(j["value"]), range=float(chosen[g]["range"]), cfr_last=float(chosen[g]["cfr_last"]),
                         thin=K.THIN[f], median_visits_thin=median_visits(j, K.THIN[f]), median_visits_thick=median_visits(j, K.THICK), exact_error=x["file"], exact_passes=x["passes"]))
    assert len(mine) == 8
    size = [K.game_file(g).stat().st_size for g in K.fresh()]
    others = [p for p in K.C.DATA.glob("*/games*/*.json") if HOME not in p.parents and 0.5 * min(size) < p.stat().st_size < 2 * max(size)]
    contents = {p: T.content(p) for p in others}
    same = [(mine[h], str(p)) for p, h in contents.items() if h in mine]
    twice = len(contents) - len(set(contents.values()))
    assert not same, same
    print(f"{len(others)} files of about this size in other topics' folders: none holds one of the eight fresh games ({twice} of them hold a game that another one holds, too, so the look works)")
    M.table(HOME / "games.csv", rows)
    for r in rows:
        print("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
