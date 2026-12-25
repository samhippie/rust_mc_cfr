"""Topic 51's games: fresh draws of `signal`, each in four shapes

    python experiments/t51_games.py list [v1]      stores the random list of seeds, results/t51-seeds.csv; refuses if it is there
    python experiments/t51_games.py choose [v1]    walks down the list until enough draws count -> results/t51b-games.csv, results/t51b-draws.csv; then the files the learner reads

TWO VERSIONS, for every script of the topic: the second one (amendments 15 to 24), unless `v1` is among the arguments. The first dealt the cards without replacement (independent=0) and
was stopped after five of its 20 draws: with three cards the public card showed both players everything. The second deals with replacement (independent=1), takes twelve draws from
place 461 of the same list, and writes results/t51b-* and HOME/v2. The seconds of both count towards the limit.

Plan and amendments: research_topics_5/51-what-makes-a-game-hard-for-a-network.md in claude-scratch. A draw is a seed in the four shapes of SHAPES (cards, raises), named as in
amendment 1. It counts if all four trees are new by their hash and all four games are unsettled: plain CFR's last iterate after 5,000 full passes above 10^-12 of the payoff range
(t35_games.settled). New: not a tree of topics 17, 25, 35 or 45, of a used signal or Leduc game whose hash no file has (hashed here), or of a draw already taken.

The list leaves out every seed that could have been used: every number of five digits on the wiki's page of used games, both lists of topic 45's candidates (the held-back numbers
115 to 160 among them), and every signal seed named in the lab's results and scripts or in claude-scratch. The second version also counts the trees of the first one as used, and those of a trial with
independent=1 on the list's first 60 seeds (HOME/pilot).

This file also holds what the other scripts of the topic need: folders, names, the count of core-seconds, and the look at the ML session's training.
"""

import json
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

VERSION = 1 if "v1" in sys.argv[1:] else 2
sys.argv = [x for x in sys.argv if x not in ("v1", "v2")]

import t45_games as G                                                       # first: sets how many runs at a time the lab's modules take

import pandas as pd

ROOT, RESULTS, SCRATCH = G.ROOT, G.RESULTS, Path("C:/Users/Sam/repos/claude-scratch")      # the last one is only read
FIRST_HOME = G.HOME.parent / "t51"
HOME, PREFIX = (FIRST_HOME, "t51") if VERSION == 1 else (FIRST_HOME / "v2", "t51b")
SEEDS, DRAWS, TREES, TRAITS = RESULTS / "t51-seeds.csv", RESULTS / f"{PREFIX}-draws.csv", RESULTS / f"{PREFIX}-games.csv", RESULTS / f"{PREFIX}-traits.csv"
SHAPES = [(3, 1), (5, 1), (3, 3), (5, 3)]                                   # cards, raises
INFOSETS = {(3, 1): 84, (5, 1): 260, (3, 3): 360, (5, 3): 1160} if VERSION == 1 else {(3, 1): 120, (5, 1): 320, (3, 3): 528, (5, 3): 1440}
PRACTICE = {k: 43 * n for k, n in INFOSETS.items()}                         # games a pass at equal practice
EQUAL = 50_000 if VERSION == 1 else PRACTICE[5, 3]                          # and at equal games, on the three smaller shapes
INDEPENDENT, BEFORE = VERSION - 1, 0 if VERSION == 1 else 460               # cards with replacement; places of the list already used
WANTED, LISTED, LABEL = 20 if VERSION == 1 else 12, 600, "t51 signal"
MOST = 4 * 3600                                                             # core-seconds for the topic
IDLE = 0x40


class Meter(G.Meter):
    """Core-seconds of this process and everything it starts, in this topic's folder"""

    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    """Of both versions"""
    return sum(json.loads(p.read_text())["cpu"] for home in (FIRST_HOME, FIRST_HOME / "v2") for p in (home / "cpu").glob("*.json"))


def name_of(seed, shape):
    return f"signal:seed={seed}:ranks={shape[0]}:cap={shape[1]}:suits=1:rounds=2:independent={INDEPENDENT}"


def json_of(seed, shape):
    return HOME / "games" / f"signal_seed_{seed}_ranks_{shape[0]}_cap_{shape[1]}_suits_1_rounds_2_independent_{INDEPENDENT}.json"


def draws():
    """The seeds that count, in their order"""
    d = pd.read_csv(DRAWS, keep_default_na=False)
    d = d[d.dropped == ""]
    assert len(d) == WANTED
    return d.seed.tolist()


# ---------------------------------------------------------------- the list


def taken():
    """Seeds that could have been used, by where they are named"""
    import t35_games
    five = lambda text: {int(x) for x in re.findall(r"(?<![\d.])\d{5}(?![\d.]*\d)", text)}
    named = lambda text: {int(x) for x in re.findall(r"signal[:_]seed[=_](\d+)", text)}
    out = {"the wiki's pages of used games": set().union(*(five(p.read_text(encoding="utf-8")) for p in (SCRATCH / "wiki/games").glob("used-games*.md")))}
    out["topic 45's candidates"] = five(G.LIST.read_text(encoding="utf-8")) | five((G.HOME / "more-candidates.txt").read_text(encoding="utf-8"))
    out["the lab's results"] = named("\n".join(t35_games.used()))
    files = [p for folder in (ROOT / "experiments", ROOT / "examples", ROOT / "src", ROOT / "results") for p in folder.rglob("*") if p.suffix in (".py", ".rs", ".md", ".txt")]
    files += [p for folder in ("wiki", "reports", "research_notes", "research_topics", "research_topics_2", "research_topics_3", "research_topics_4", "research_topics_5") for p in (SCRATCH / folder).rglob("*") if p.suffix in (".py", ".md", ".txt", ".csv", ".json")]
    out["scripts and texts"] = set().union(*(named(p.read_text(encoding="utf-8", errors="replace")) for p in files))
    out["reserved"] = named("\n".join(G.RESERVED))
    return out


def make_list():
    if SEEDS.exists():
        raise SystemExit("the list is there already")
    out = taken()
    gone = set().union(*out.values())
    free = [s for s in range(10_000, 100_000) if s not in gone]
    seeds = random.Random(LABEL).sample(free, LISTED)
    held = G.LIST.read_text(encoding="utf-8").strip().splitlines()[-1].split(",")[114:160]
    assert len(held) == 46 and not {int(s) for s in held} & set(seeds) and not gone & set(seeds)
    pd.DataFrame(dict(place=range(1, LISTED + 1), seed=seeds)).to_csv(SEEDS, index=False)
    print(f"{LISTED} seeds drawn with random.Random({LABEL!r}) from {len(free)} of 90,000; left out:", ", ".join(f"{k} {len({s for s in v if 10_000 <= s < 100_000})}" for k, v in out.items()))


# ---------------------------------------------------------------- the choice


def known():
    """Hashes of used trees: tree -> game"""
    import t35_games
    tables = pd.concat([pd.read_csv(RESULTS / f"{f}-games.csv")[["game", "tree"]] for f in ("t17", "t25", "t35", "t45", *(["t51"] if VERSION == 2 else []))] + [pd.read_csv(G.HOME / "used-trees.csv")[["game", "tree"]]]).dropna()
    have = {h[:16]: g for g, h in zip(tables.game, tables.tree)}
    held = {f"signal:seed={s.strip()}" for s in G.LIST.read_text(encoding="utf-8").strip().splitlines()[-1].split(",")[114:160]} | G.RESERVED
    file = HOME / "used-trees.csv"
    d = next((pd.read_csv(f) for f in (file, FIRST_HOME / "used-trees.csv") if f.exists()), pd.DataFrame(columns=["game", "nodes", "tree"]))
    trial = {name_of(s, k) for s in pd.read_csv(SEEDS).seed[:60] for k in SHAPES} if VERSION == 2 else set()
    todo = sorted(n for n in t35_games.used() | trial if re.match(r"signal:|leduc", n) and n not in set(tables.game) | set(d.game) and not any(n == h or n.startswith((h + ":", h + "+")) for h in held))
    if todo:
        with ThreadPoolExecutor(2) as pool:
            looks = list(pool.map(t35_games.look, todo))
        d = pd.concat([d, pd.DataFrame([dict(game=n, nodes=x[1], tree=x[0]) for n, x in zip(todo, looks)])])
        d.to_csv(file, index=False)
    bad = d[d.nodes == 0]
    print(f"{len(have)} stored hashes, {len(d) - len(bad)} used signal and Leduc games hashed here, {len(bad)} not built: {bad.game.tolist()[:8]}", flush=True)
    return have | dict(zip(d[d.nodes > 0].tree, d[d.nodes > 0].game))


def choose():
    """In batches; every look is kept, so that an ended call goes on"""
    import t35_games
    t35_games.WORK = HOME
    have, seeds = known(), pd.read_csv(SEEDS).seed.tolist()[BEFORE:]
    rows, trees = [], []
    while (count := sum(not r["dropped"] for r in rows)) < WANTED:
        batch = seeds[len(rows):len(rows) + WANTED - count]                 # each of them would be looked at one by one as well
        if not batch:
            raise SystemExit(f"STOP: the list is at its end with {count} of {WANTED} draws")
        with ThreadPoolExecutor(2) as pool:
            looks = dict(zip([(s, k) for s in batch for k in SHAPES], pool.map(t35_games.look, [name_of(s, k) for s in batch for k in SHAPES])))
        new = []
        for s in batch:
            assert all(looks[s, k][1] for k in SHAPES), (s, [looks[s, k][0] for k in SHAPES])
            old = [f"{k[0]} cards, {k[1]} raise{'s' * (k[1] > 1)}: tree of {have[looks[s, k][0]]}" for k in SHAPES if looks[s, k][0] in have]
            new.append(dict(place=BEFORE + len(rows) + len(new) + 1, seed=s, dropped="; ".join(old)))
            if not old:
                have |= {looks[s, k][0]: name_of(s, k) for k in SHAPES}     # a later seed with this tree is no new game, whether this one counts or not
        fit = [r["seed"] for r in new if not r["dropped"]]
        kind = t35_games.settled([name_of(s, k) for s in fit for k in SHAPES]) if fit else None
        for r in new:
            for k in SHAPES:
                n = name_of(r["seed"], k)
                h, nodes, seqs, _ = looks[r["seed"], k]
                trees.append(dict(seed=r["seed"], cards=k[0], raises=k[1], game=n, nodes=nodes, sequences=seqs, tree=h) | (dict(range=float(kind.range[n]), cfr_last=float(kind["last"][n])) if not r["dropped"] else {}))
            if not r["dropped"] and (calm := [f"{x['cards']} cards, {x['raises']} raise{'s' * (x['raises'] > 1)}" for x in trees[-4:] if not x["cfr_last"] > 1e-12]):
                r["dropped"] = "settled: " + "; ".join(calm)
        rows += new
        print(f"{len(rows)} seeds looked at, {sum(not r['dropped'] for r in rows)} count", flush=True)
    d, t = pd.DataFrame(rows), pd.DataFrame(trees)
    from t29_views import VIEWS
    rules = {s: subprocess.run([VIEWS, name_of(s, (3, 1))], check=True, capture_output=True, text=True, creationflags=IDLE).stdout.splitlines()[0] for s in d.seed}
    d["table"] = [("table: Some" in rules[s]) for s in d.seed]
    d["bets"] = ["-".join(re.findall(r"\d+", re.search(r"bets: \[(.*?)\]", rules[s])[1])) for s in d.seed]
    assert all(re.search(r"ranks: 3, suits: 1, rounds: 2.*cap: 1.*independent: " + ("true" if INDEPENDENT else "false") + r".*hints: \[None, None\]", r) for r in rules.values()), next(iter(rules.values()))
    d.to_csv(DRAWS, index=False)
    t["counts"] = t.seed.isin(d[d.dropped == ""].seed)
    t.to_csv(TREES, index=False)
    print(d.assign(why=d.dropped.str.split(":").str[0].where(d.dropped.str.startswith("settled"), d.dropped.where(d.dropped == "", "not new"))).groupby(["why", "table"]).size().to_string())


def prepare():
    """The files the learner reads (t29_views.py)"""
    import t29_views
    t29_views.HOME = HOME
    for s in draws():
        for k in SHAPES:
            if not json_of(s, k).exists():
                t29_views.prepare(name_of(s, k))
            g = json.loads(json_of(s, k).read_text())
            assert len(g["player"]) == INFOSETS[k] and g["actions"] == 3 and g["game"] == name_of(s, k), (s, k, len(g["player"]))
    print(f"{len(list((HOME / 'games').glob('*.json')))} files of games, version {VERSION}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("list", "choose"):
        sys.exit(__doc__)
    G.idle()
    meter = Meter(what)
    if what == "list":
        make_list()
    else:
        if not DRAWS.exists():
            choose()
        prepare()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s")
