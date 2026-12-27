"""Topic 86's eight fresh games            (called by t86_runs.py games)

POKER. Topic 64's thin kind with bets 1-3, 2-3, 3-4 and 2-5, by t64_games.py's own functions as b11_f14_runs.games has them: the file, every check, plain CFR's last strategy after 5,000 passes, exact play.
SIGNAL. Topic 79's rule, topic 61's function (t61_games.choose), from place 555 of results/t51-seeds.csv on, as t85_games.py did before.
DICE. Topic 79's kind and its line of seeds, random.Random("t79 D").randrange(10000, 100000), after the ones that topic 79 and F15 looked at, as b11_f15_games.py did before.
Signal and dice: the first two that are new by tree against every table of the lab, every topic's list of used trees, F15's and topic 85's games; new by name; unsettled (plain CFR's last strategy after 5,000 full passes over 1e-12 of the payoff
range); signal also new by that last error. A seed that fails is written down with the reason, and the next one is taken. No learner's file in another topic's folder may hold the same game.
EXACT PLAY as for topic 61's games (UC to 1e-12 of the range, 20,000 passes at most; poker 1e-7), for the trainer's readings only.
"""

import csv
import json
import shutil
import statistics
import types

import t71_core as M
import t86_core as K

HOME, T79, F15, T85 = K.HOME, K.C.DATA / "t79", K.C.DATA / "b11-f15", K.C.DATA / "t85"
LAST, WANTED, FOUND = 554, 2, ("liars-dice:4+skew:0.5:53416+noise:0.02:53416", "2fc7ddc4a2882d7b")      # topic 85's last place; F15's last dice game, to see that a used one is found


def read(path):
    return json.loads(path.read_text())


def poker(bet):
    import t64_games as G
    kept = HOME / "looked" / f"thin_{bet.replace('-', '_')}.json"
    if not kept.exists():
        with M.lock(30):
            G.write("thin", bet)
            r = G.check("thin", bet)
            r["cfr_last"] = G.last_error("thin", bet)
            r["unsettled"] = r["cfr_last"] > 1e-12
            M.write(kept, json.dumps(r, indent=1))
    if not read(kept)["unsettled"]:
        raise SystemExit(f"{bet} is settled: stop and tell the coordinator")
    if not K.exact_file(bet).with_suffix(".json").exists():
        with M.lock(40):
            G.solve("thin", bet)


def taken_over():
    """HOME/used-trees.csv and used-last.json, which t61_games.known reads, begin with what topic 85 had (F15's games are in it), and with topic 85's own games"""
    if (HOME / "used-last.json").exists():
        return
    rows = M.rows_of(T85 / "chosen.csv")
    assert max(int(r["place"]) for r in rows if r["family"] == "signal") == LAST
    shutil.copyfile(T85 / "used-trees.csv", HOME / "used-trees.csv")
    with open(HOME / "used-trees.csv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([r["game"], r["nodes"], r["tree"]] for r in rows)
    M.write(HOME / "used-last.json", json.dumps(read(T85 / "used-last.json") | {r["game"]: float(r["cfr_last"]) for r in rows if r["cfr_last"]}, indent=0))


def choose():
    import t61_core
    t61_core.HOME, t61_core.TABLE, t61_core.CORE, t61_core.LOCK, t61_core.QUIET = HOME, HOME / "chosen-signal.csv", M.CORE, M.LOCK, []
    import t35_games
    import t61_games as S
    S.C, S.BEFORE, S.WANTED = t61_core, LAST, WANTED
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
    assert not any({r["game"], K.file_of(r["game"])} & names for r in rows if not r["dropped"]) and [int(r["place"]) for r in rows] == list(range(LAST + 1, LAST + 1 + len(rows)))
    # dice, as b11_f15_games.fresh
    import t71_games as G
    first = read(K.C.DATA / "t71/known.json")
    trees, names, turn, draw = dict(first["trees"]) | trees, names | set(first["names"]), M.Turn(), G.seeds("t79 D")
    for f in M.RESULTS.glob("*.csv"):
        with open(f, encoding="utf-8") as x:
            head = x.readline().strip().split(",")
        if "tree" in head and "game" in head:
            d = M.rows_of(f)
            trees |= {r["tree"]: r["game"] for r in d if r["tree"]}
            names |= {r["game"] for r in d}
    old = [r for p in (T79, F15, T85) for r in M.rows_of(p / "chosen.csv")]
    before = [r for r in old if r["family"] == "dice"]
    assert [next(draw) for _ in before] == [int(r["seed"]) for r in before] and before[-1]["game"] == K.DICE.format(53416) == FOUND[0]
    assert all(r["tree"] in trees for r in old), "games of topics 79 and 85 or of F15 are missing among the used trees"
    turn.piece(6)
    assert G.tree(FOUND[0])[0] == FOUND[1] and trees[FOUND[1]] == FOUND[0], "a used game isn't found"
    while sum(r["family"] == "dice" and r["dropped"] == "" for r in rows) < WANTED:
        turn.piece(5)
        s = next(draw)
        g = K.DICE.format(s)
        h, t = G.tree(g)                                                    # refuses the held games
        assert t.NI == 1024 and int((t.nact > 1).sum()) == 512
        last = G.last_errors([g])[g] / t.range
        rows.append(dict(family="dice", place="", seed=s, game=g, nodes=t.n, tree=h, range=t.range, cfr_last=last,
                         dropped=f"not new: {trees[h]}" if h in trees else "not new by name" if {g, K.file_of(g)} & names else "settled" if last <= 1e-12 else ""))
        trees.setdefault(h, g)
        print(f"  dice {s}: {rows[-1]['dropped'] or 'counts'}", flush=True)
        assert len(rows) < 60
    turn.end()
    print(f"{len(trees)} known trees and {len(names)} names at the end", flush=True)
    M.table(K.CHOSEN, rows, ["family", "place", "seed", "game", "nodes", "tree", "range", "cfr_last", "dropped"])


def make(g):
    """The learner's file and exact play of a signal or dice game"""
    import t29_views
    import t61_core
    import t61_games as S
    import t71_views as V                                                   # its program knows both kinds of games
    t61_core.HOME = t29_views.HOME = HOME                                   # where they write; the program keeps its place
    if not K.game_file(g).exists():
        t29_views.prepare(g) if K.family_of(g) == "signal" else V.prepare(g, K.game_file(g))
    out = K.exact_file(g).with_suffix(".f64")
    if not out.with_suffix(".json").exists():
        S.C = types.SimpleNamespace(HOME=HOME, name_of=lambda g: g, json_of=lambda g, home=None: K.game_file(g))
        S.solve((g, HOME, out))


def visits(g):
    """Median over the places of the visits a pass of 2,000 games, expected under even play, from the learner's file alone; the first one over all places, the second over those with a choice"""
    A, n = g["actions"], [0.0] * len(g["player"])
    for c, own in zip(g["chance"], g["own"]):
        way = [s // A for o in own for s in o]
        for i in way:
            c /= len(g["legal"][i])
        for i in way:
            n[i] += c * K.GAMES
    assert abs(sum(x for x, p, b in zip(n, g["player"], g["before"]) if p == 0 and b < 0) / K.GAMES - 1) < 1e-9      # player 1 begins every game, once
    return statistics.median(n), statistics.median(x for x, k in zip(n, g["legal"]) if len(k) > 1)


def check():
    """Shape, payoffs, range, visits, and that no other topic's learner had one of them"""
    import t69_games as T
    shapes, rows, mine = {"poker": (4880, 3), "signal": (1160, 3, 33), "dice": (1024, 9, 13)}, [], {}      # places, moves, inputs, as topics 64, 61 and 72 had them
    chosen = {r["game"]: r for r in M.rows_of(K.CHOSEN)}
    for g in K.order():
        f, j = K.family_of(g), read(K.game_file(g))
        shape = len(j["player"]), j["actions"], len(j["inputs"][0]), len(j["value"])
        assert abs(max(j["value"]) - min(j["value"]) - 2) < 1e-12 and len({tuple(x) for x in j["inputs"]}) == shape[0] and shape[:len(shapes[f])] == shapes[f], (g, shape)
        assert j["game"] == (K.C.game_of("thin", g) if f == "poker" else g)
        mine[T.content(K.game_file(g))] = g
        r, x = read(HOME / "looked" / f"thin_{g.replace('-', '_')}.json") if f == "poker" else chosen[g], read(K.exact_file(g).with_suffix(".json"))
        all_, choice = visits(j)
        rows.append(dict(game=g, family=f, file=K.game_file(g).stem, places=shape[0], with_a_choice=sum(len(k) > 1 for k in j["legal"]), moves=shape[1], inputs=shape[2], ends=shape[3], lowest=min(j["value"]), highest=max(j["value"]),
                         range=float(r["range_in_chips"] if f == "poker" else r["range"]), cfr_last=float(r["cfr_last"]), median_visits=all_, median_visits_choice=choice, exact_error=x["file"], exact_passes=x["passes"]))
    assert len(mine) == 8
    looked, same, twice = 0, [], 0
    for f in K.FAMILIES:
        size = [K.game_file(g).stat().st_size for g in K.order() if K.family_of(g) == f]
        others = [p for p in K.C.DATA.glob("*/games*/*.json") if HOME not in p.parents and 0.8 * min(size) < p.stat().st_size < 1.25 * max(size)]
        contents = [T.content(p) for p in others]
        looked, twice = looked + len(others), twice + len(contents) - len(set(contents))
        same += [(mine[h], str(p)) for p, h in zip(others, contents) if h in mine]
    assert not same, same
    print(f"{looked} files of about their sizes in other topics' folders: none holds one of the eight fresh games ({twice} of them hold a game that another one holds, too, so the look works)")
    M.table(HOME / "games.csv", rows)
    M.table(HOME / "parts.csv", [x | dict(seeds="+".join(map(str, x["seeds"])), game_file=K.game_file(x["game"]).name, exact_file=K.exact_file(x["game"]).name) for x in K.parts()])
    for r in rows:
        print("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
