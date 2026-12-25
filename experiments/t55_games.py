"""Topic 55's games: ten fresh draws of `signal` with five cards, three raises and cards without replacement (topic 51's first form, largest shape)

    python experiments/t55_games.py          -> results/t55-games.csv (every seed looked at, and why it was passed over), then the files the learner reads

Plan and amendments: research_topics_6/55-does-the-bots-setting-unlearn.md in claude-scratch. The seeds are those of topic 51's stored list (results/t51-seeds.csv) from place 486 on, in order: the
first ten that are new by their tree's hash and unsettled in this shape: plain CFR's last strategy after 5,000 full passes above 10^-12 of the payoff range (t35_games.settled). New: not a tree with
a hash in any of the lab's tables of games or in the topics' lists of used trees, nor one of a used signal or Leduc game without such a hash (hashed here), nor of a seed looked at before. The list
itself leaves out every seed that could have been used and all held-back ones (t51_games.py).

It also holds what the other scripts of the topic need: folders, names, the count of core-seconds.
"""

import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import t45_games as G                                                       # first: sets how many runs at a time the lab's modules take

import pandas as pd

ROOT, RESULTS, DATA, TORCH = G.ROOT, G.RESULTS, G.HOME.parent, G.TORCH
HOME, OLD = DATA / "t55", DATA / "t51"                                      # OLD, topic 51's folder, is only read
SEEDS, TABLE = RESULTS / "t51-seeds.csv", RESULTS / "t55-games.csv"
BEFORE, WANTED = 485, 10                                                    # places of the list already used; games
INFOSETS, GAMES = 1160, 49_880                                              # and games a pass, 43 an infoset
MOST = 2.5 * 3600                                                           # core-seconds for the topic
CORES, IDLE = tuple(map(int, os.environ.get("T55_CORES", "16,18").split(","))), 0x40       # logical processors, each on a core of its own; T55_CORES=16 for one process


def pin(*cores):
    """This process and all it starts on these logical processors"""
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(sum(1 << c for c in cores)))


class Meter(G.Meter):
    """Core-seconds of this process and everything it starts, in this topic's folder"""

    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def name_of(seed):
    return f"signal:seed={seed}:ranks=5:cap=3:suits=1:rounds=2:independent=0"


def json_of(seed, home=HOME):
    return home / "games" / f"signal_seed_{seed}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"


def draws():
    """The ten seeds, in their order"""
    d = pd.read_csv(TABLE, keep_default_na=False)
    d = d[d.dropped == ""]
    assert len(d) == WANTED
    return d.seed.tolist()


def held(game):
    return any(game == h or game.startswith((h + ":", h + "+")) for h in G.RESERVED)


def known():
    """Hashes of used trees: tree -> game"""
    import t35_games
    have, names = {}, set()
    for p in [*RESULTS.glob("*.csv"), *DATA.glob("*/used-trees.csv"), *DATA.glob("*/v2/used-trees.csv"), G.HOME / "walk.csv"]:
        if p != TABLE and HOME not in p.parents and {"game", "tree"} <= set(pd.read_csv(p, nrows=0, comment="#").columns):
            d = pd.read_csv(p, usecols=["game", "tree"], comment="#", dtype=str).dropna()
            d = d[d.tree.str.fullmatch(r"[0-9a-f]{16,}")]
            have |= {h[:16]: g for g, h in zip(d.game, d.tree)}
            names |= set(d.game)
    file, mine = HOME / "used-trees.csv", set(pd.read_csv(TABLE).game) if TABLE.exists() else set()
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    todo = sorted(n for n in t35_games.used() if re.match(r"signal:|leduc", n) and n not in names | mine | set(d.game) and not held(n))
    if todo:
        looks = [t35_games.look(n) for n in todo]
        d = pd.concat([d, pd.DataFrame([dict(game=n, nodes=x[1], tree=x[0]) for n, x in zip(todo, looks)])])
        d.to_csv(file, index=False)
    ok = d[d.nodes > 0]
    print(f"{len(have)} stored hashes, {len(ok)} used signal and Leduc games hashed here, {len(d) - len(ok)} not built", flush=True)
    return have | dict(zip(ok.tree, ok.game))


def choose():
    import t35_games
    from t29_views import VIEWS
    t35_games.WORK = HOME
    have, seeds, rows = known(), pd.read_csv(SEEDS).seed.tolist()[BEFORE:], []
    while (count := sum(not r["dropped"] for r in rows)) < WANTED:
        batch = seeds[len(rows):len(rows) + WANTED - count]                 # each of them would be looked at one by one as well
        if not batch:
            raise SystemExit(f"STOP: the list is at its end with {count} of {WANTED} games")
        new = []
        for s in batch:
            n = name_of(s)
            assert not held(n)
            h, nodes, sequences, _ = t35_games.look(n)
            assert nodes, h
            new.append(dict(place=BEFORE + len(rows) + len(new) + 1, seed=s, game=n, nodes=nodes, sequences=sequences, tree=h, dropped=f"not new: tree of {have[h]}" if h in have else ""))
            have.setdefault(h, n)
        if fit := [r for r in new if not r["dropped"]]:
            kind = t35_games.settled([r["game"] for r in fit])
            for r in fit:
                r |= dict(range=float(kind.range[r["game"]]), cfr_last=float(kind["last"][r["game"]]))
                if not r["cfr_last"] > 1e-12:
                    r["dropped"] = "settled"
        rows += new
        print(f"{len(rows)} seeds looked at, {sum(not r['dropped'] for r in rows)} count", flush=True)
    for r in rows:
        rules = subprocess.run([VIEWS, r["game"]], check=True, capture_output=True, text=True, creationflags=IDLE).stdout.splitlines()[0]
        assert re.search(r"ranks: 5, suits: 1, rounds: 2.*cap: 3.*independent: false.*hints: \[None, None\]", rules), rules
        r |= dict(table="table: Some" in rules, bets="-".join(re.findall(r"\d+", re.search(r"bets: \[(.*?)\]", rules)[1])))
    pd.DataFrame(rows).to_csv(TABLE, index=False)


def prepare():
    """The files the learner reads (t29_views.py)"""
    import t29_views
    t29_views.HOME = HOME                                                   # where it writes; its program keeps its place
    for s in draws():
        if not json_of(s).exists():
            t29_views.prepare(name_of(s))
        g = json.loads(json_of(s).read_text())
        assert len(g["player"]) == INFOSETS and g["actions"] == 3 and g["game"] == name_of(s) and max(g["value"]) - min(g["value"]) == 2, s


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    G.idle()
    pin(*CORES)
    meter = Meter("games")
    if not TABLE.exists():
        choose()
    prepare()
    d = pd.read_csv(TABLE, keep_default_na=False)
    print(d.drop(columns=["game"]).to_string(index=False))
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s")
