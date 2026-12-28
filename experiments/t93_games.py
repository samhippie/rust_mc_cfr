"""Topic 93's six fresh dice games            (called by t93_runs.py games, and `rules` by its tests)

CHOICE as for topic 86's dice (t86_games.py): liars-dice:4+skew:0.5:S+noise:0.02:S, the seeds S are random.Random("t93 D").randrange(10000, 100000) in their order, each used once; the first six that are
  new by tree       against every table of the lab, every topic's list of used trees (F19's list is taken over and has topics 85 and 86, F15 and F19 in it), and the trees of all used games of this kind, which are hashed anew if they aren't held
  new by name       against every game named in a result file, every dice file in another topic's folder, and every number in a line about dice in the wiki's used-games.md and used-games-history.md
  unsettled         plain CFR's last strategy after 5,000 full passes over 1e-12 of the payoff range
A seed that fails is written down with the reason, and the next one is taken. No learner's file in another topic's folder may hold the same game.
FILES: t71_views.prepare, as for topic 86. EXACT PLAY by t85_games.make (UC to 1e-12 of the range, 20,000 passes at most), for the trainer's readings only.
"""

import collections
import csv
import json
import os
import re
import shutil
import statistics
import sys

import t71_core as M
import t93_core as K
import t85_games as G                                                       # after the core, so that its HOME is ours

HOME, T = K.HOME, K.T
assert G.HOME == G.K.HOME == HOME
WIKI = M.ROOT.parent.parent / "wiki/games"                                   # the top folder, whatever its name
KNOWN = {"liars-dice:4+skew:0.5:53416+noise:0.02:53416": "2fc7ddc4a2882d7b", "liars-dice:4+skew:0.5:57482+noise:0.02:57482": "a63f36a50bbe84e2"}      # the last dice of F15 and of topic 86, to see that used games are found
TWIN = K.T86 / "games/liars_dice_4_skew_0.5_57482_noise_0.02_57482.json"    # topic 86's, for the rules
FORM = re.compile(r"liars_dice_4_skew_0\.5_(\d{5})_noise_0\.02_\1(?!\d)")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def taken_over():
    """HOME/used-trees.csv and used-last.json, which t61_games.known reads, begin with what F19 had, and with F19's own games"""
    if (HOME / "used-last.json").exists():
        return
    rows = M.rows_of(K.F19 / "chosen.csv")
    shutil.copyfile(K.F19 / "used-trees.csv", HOME / "used-trees.csv")
    with open(HOME / "used-trees.csv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([r["game"], r["nodes"], r["tree"]] for r in rows)
    M.write(HOME / "used-last.json", json.dumps(read(K.F19 / "used-last.json") | {r["game"]: float(r["cfr_last"]) for r in rows if r["cfr_last"]}, indent=0))


def dice_files():
    """{topic's folder: names of its files with dice in the name}"""
    out = collections.defaultdict(set)
    for top in sorted(p for p in K.DATA.iterdir() if p.is_dir() and p != HOME):
        for _, _, files in os.walk(top):
            out[top.name] |= {f for f in files if re.search(r"liars.dice", f)}
    return {k: v for k, v in out.items() if v}


def in_the_wiki():
    """Five-digit numbers in lines about dice, both pages"""
    out = {}
    for name in ("used-games.md", "used-games-history.md"):
        lines = [x for x in (WIKI / name).read_text(encoding="utf-8").splitlines() if re.search(r"liar|dice", x)]
        out[name] = {int(n) for x in lines for n in re.findall(r"(?<![\d.])\d{5}(?!\d)", x)}
    return out


def choose():
    import t61_core
    t61_core.HOME, t61_core.TABLE, t61_core.CORE, t61_core.LOCK, t61_core.QUIET = HOME, HOME / "chosen-signal.csv", M.CORE, M.LOCK, []      # no signal games here: that table stays unwritten
    import t35_games
    import t61_games as S
    import t71_games as D
    S.C = t61_core
    turn = M.Turn()
    turn.piece(50)
    taken_over()
    trees, names = S.known()[0], t35_games.used()
    first = read(K.DATA / "t71/known.json")
    trees, names = dict(first["trees"]) | trees, names | set(first["names"])
    for f in M.RESULTS.glob("*.csv"):
        with open(f, encoding="utf-8") as x:
            head = x.readline().strip().split(",")
        if "tree" in head and "game" in head:
            d = M.rows_of(f)
            trees |= {r["tree"]: r["game"] for r in d if r["tree"]}
            names |= {r["game"] for r in d}
    turn.piece(30)
    files, wiki = dice_files(), in_the_wiki()
    seeds = {k: {int(s) for n in v for s in FORM.findall(n)} for k, v in files.items()}
    print("dice files in other topics' folders, and seeds of our kind among them: " + ", ".join(f"{k} {len(v)} ({len(seeds[k])})" for k, v in files.items()), flush=True)
    print(f"five-digit numbers in lines about dice: " + ", ".join(f"{len(v)} in {k}" for k, v in wiki.items()), flush=True)
    # every used game of this kind has to be among the trees; one that isn't is hashed now
    used = set().union(*seeds.values()) | {int(m[1]) for n in names | set(trees.values()) for m in [FORM.fullmatch(T.file_of(n))] if m}
    held, new = set(trees.values()), []
    for s in sorted(used):
        g = K.DICE.format(s)
        if g not in held:
            turn.piece(3)
            h = D.tree(g)[0]
            new.append((s, "tree known by another name" if h in trees else "tree added"))
            trees.setdefault(h, g)
    print(f"{len(used)} used games of our kind in files, tables and lists: {len(used) - len(new)} were among the {len(trees)} used trees, hashed now: {new or 'none'}; in the wiki, too: {len(used & set().union(*wiki.values()))}", flush=True)
    for g, h in KNOWN.items():
        turn.piece(3)
        assert D.tree(g)[0] == h and trees[h] == g and (g in names or T.file_of(g) in names), "a used game isn't found"
    rows, draw, taken = [], D.seeds(K.LABEL), used | set().union(*wiki.values())
    while sum(r["dropped"] == "" for r in rows) < K.WANTED:
        turn.piece(5)
        s = next(draw)
        g = K.DICE.format(s)
        h, t = D.tree(g)                                                    # refuses the held games
        assert t.NI == 1024 and int((t.nact > 1).sum()) == 512
        last = D.last_errors([g])[g] / t.range
        rows.append(dict(family="dice", place="", seed=s, game=g, nodes=t.n, tree=h, range=t.range, cfr_last=last,
                         dropped=f"not new: tree of {trees[h]}" if h in trees else "not new by name" if s in taken or {g, T.file_of(g)} & names else "settled" if not last > 1e-12 else ""))
        trees.setdefault(h, g)
        print(f"  dice {s}: {rows[-1]['dropped'] or 'counts'}", flush=True)
        assert len(rows) < 60
    turn.end()
    print(f"{len(trees)} known trees and {len(names)} names at the end", flush=True)
    M.table(K.CHOSEN, rows, ["family", "place", "seed", "game", "nodes", "tree", "range", "cfr_last", "dropped"])


def make(g):
    import t71_views as V
    if not T.game_file(g).exists():
        V.prepare(g, T.game_file(g))
    G.make(g)                                                               # exact play; the file is there


def visits(j):
    """Median over the places of the visits a pass, expected under even play, from the learner's file alone: over all places, and over those with a choice (t86_games.visits, which would bring topic 86's folders with it)"""
    A, n = j["actions"], [0.0] * len(j["player"])
    for c, own in zip(j["chance"], j["own"]):
        way = [s // A for o in own for s in o]
        for i in way:
            c /= len(j["legal"][i])
        for i in way:
            n[i] += c * K.GAMES
    assert abs(sum(x for x, p, b in zip(n, j["player"], j["before"]) if p == 0 and b < 0) / K.GAMES - 1) < 1e-9      # player 1 begins every game, once
    return statistics.median(n), statistics.median(x for x, k in zip(n, j["legal"]) if len(k) > 1)


def check():
    """Shape, payoffs, visits, and that no other topic's learner had one of them"""
    import t69_games
    rows, mine, chosen = [], {}, {r["game"]: r for r in M.rows_of(K.CHOSEN)}
    for g in K.fresh():
        j, x = read(T.game_file(g)), read(T.exact_file(g).with_suffix(".json"))
        shape = len(j["player"]), j["actions"], len(j["inputs"][0]), len(j["value"]), sum(len(k) > 1 for k in j["legal"])
        assert j["game"] == g and shape == (1024, 9, 13, 4080, 512) and len({tuple(i) for i in j["inputs"]}) == 1024 and abs(max(j["value"]) - min(j["value"]) - 2) < 1e-12, (g, shape)
        mine[t69_games.content(T.game_file(g))] = g
        all_, choice = visits(j)
        rows.append(dict(game=g, places=shape[0], with_a_choice=shape[4], moves=shape[1], inputs=shape[2], ends=shape[3], lowest=min(j["value"]), highest=max(j["value"]), range=float(chosen[g]["range"]), cfr_last=float(chosen[g]["cfr_last"]),
                         median_visits=all_, median_visits_choice=choice, exact_error=x["file"], exact_passes=x["passes"]))
    assert len(mine) == K.WANTED and {p.name for p in (HOME / "games").iterdir()} == {T.game_file(g).name for g in K.fresh()}
    size = [T.game_file(g).stat().st_size for g in K.fresh()]
    others = [p for p in K.DATA.glob("*/games*/*.json") if HOME not in p.parents and 0.8 * min(size) < p.stat().st_size < 1.25 * max(size)]
    contents = [t69_games.content(p) for p in others]
    same = [(mine[h], str(p)) for p, h in zip(others, contents) if h in mine]
    assert not same, same
    # would the look find one? Topic 86's used game, built anew, has to be found once, in topic 86's folder, and its file has to be the stored one
    import t71_views as V
    again = HOME / "tests" / TWIN.name
    V.prepare(read(TWIN)["game"], again)
    found, whole = [str(p) for p, h in zip(others, contents) if h == t69_games.content(again)], again.read_bytes() == TWIN.read_bytes()
    again.unlink()
    assert found == [str(TWIN)] and whole, (found, whole)
    print(f"{len(others)} files of about their size in other topics' folders, {sum('dice' in p.name for p in others)} of them dice: none holds one of the six fresh games. Topic 86's used game 57482, built anew, is byte for byte its stored file, and the look finds it there")
    M.table(HOME / "games.csv", rows)
    for r in rows:
        print("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


def rules():
    """The rules as in topic 86: the lab's own line of rules (it doesn't show skew and noise); the learner's file the same as topic 86's in everything but the name, chance and payoffs; the same winner at every end, a win worth 1 but for the noise;
    16 deals with one chance each, which add up to 1; and nothing hidden shows in the inputs -> all well.
    The first version (tests-first.log) asked that the chances of all 4,080 ends add up to 1; but each deal has 255 of them"""
    import t71_views as V
    twin, good = read(TWIN), []
    bare = lambda g: re.sub(r"\b" + g.split(":")[-1] + r"\b", "S", V.states(g)[0])      # noqa: E731
    want, wide = bare(twin["game"]), next(float(r["range"]) for r in M.rows_of(K.T86 / "chosen.csv") if r["game"] == twin["game"])
    chips = lambda j, wide: [v * wide / 2 for v in j["value"]]              # noqa: E731
    noise = lambda v: (sum((abs(x) - 1) ** 2 for x in v) / len(v)) ** 0.5   # noqa: E731
    luck = lambda j: collections.Counter(j["chance"])                       # noqa: E731
    print("the lab's line: " + want[:600])
    for g in K.fresh():
        j, seen, span = read(T.game_file(g)), V.leaks(g), next(float(r["range"]) for r in M.rows_of(K.CHOSEN) if r["game"] == g)
        mine, its, deals = chips(j, span), chips(twin, wide), luck(j)
        ok = dict(line=bare(g) == want, frame=all(j[k] == twin[k] for k in ("actions", "player", "before", "legal", "inputs", "own")) and set(j) == set(twin), luck=j["chance"] != twin["chance"] and j["value"] != twin["value"],
                  winners=all(a * b > 0 for a, b in zip(mine, its)), noise=0.015 < noise(mine) < 0.025 and 0.015 < noise(its) < 0.025, chances=sorted(deals.values()) == sorted(luck(twin).values()) == [255] * 16 and abs(sum(deals) - 1) < 1e-12 and min(deals) > 0)
        good.append(all(ok.values()))
        print(f"{'ok  ' if good[-1] else 'FAIL'} rules of {g}: {f'as in 57482 of topic 86, place by place and with the same winner at all {len(mine):,} ends; other chances of the 16 deals ({min(deals):.3f} to {max(deals):.3f}; there {min(luck(twin)):.3f} to {max(luck(twin)):.3f}) and another noise on the payoffs ({noise(mine):.4f}; there {noise(its):.4f})' if good[-1] else ok}; {seen:,} states with the other die changed, no input moved", flush=True)
    return all(good)


if __name__ == "__main__":
    sys.exit(__doc__)
