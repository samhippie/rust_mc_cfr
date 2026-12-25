"""Topic 52's games: ten fresh `signal` and ten fresh `duel` games whose play mixes, and the folders, the count of core-seconds and the files the trainer reads

    python experiments/t52_games.py list       stores the random lists of seeds, results/t52-seeds.csv; refuses if it is there
    python experiments/t52_games.py choose     walks down the lists until ten of each kind fit -> results/t52-walk.csv (every game looked at, and why not), results/t52-games.csv
    python experiments/t52_games.py first      the files of the first check's two games

Plan and amendments: research_topics_5/52-disguises.md in claude-scratch. Everything here is done before a network has seen any of the twenty.

LISTS. `signal`: first the numbers 115 to 160 of topic 45's candidates, held back for this topic, in their order; then, if they don't give ten, fresh seeds. `duel`: fresh seeds.
Fresh: random.Random("t52 KIND") from 10,000 to 99,999 without any five-digit number on the wiki's pages of used games, any number of topic 45's candidates, the ranges topic 36 used,
topic 44's 44001 to 44020, and every seed of that kind named in the lab's or claude-scratch's results, scripts and texts.

A game is passed over for the first of these reasons that applies:
  not new        its tree's hash is a used game's (topics 17, 25, 35, 45, 51 and every used signal, Leduc or duel game without a stored hash) or that of a game looked at before
  size           not 20 to 100 infosets
  cards show     `signal` only: dealt without replacement, and no more cards than the two private and the public ones together
  settled        plain CFR's last iterate after 5,000 full passes is at most 10^-12 of the payoff range (t35_games.settled)
  not solved     the lab's recommended exact rule (UC) doesn't bring NashConv to 1e-9 of the payoff range in 20,000 passes (it stops at 1e-12)
  doesn't mix    in that solution no place reached in more than 0.1% of the games has every action under 98%. An equilibrium need not be the only one
ORDER. The twenty alternate, signal first, each kind in the order found, so that the first five and the first ten hold both kinds.

The trainer's file is that of t29_views.py plus `tree`: for every node its infoset (-1 chance, -2 leaf), its children, and chance's probabilities.
"""

import json
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

import t45_games as G                                                       # first: sets how many runs at a time the lab's modules take

import numpy as np
import pandas as pd

ROOT, RESULTS, SCRATCH = G.ROOT, G.RESULTS, Path("C:/Users/Sam/repos/claude-scratch")      # the last one is only read
LAB_DATA = G.HOME.parent
HOME = LAB_DATA / "t52"
SEEDS, WALK, TABLE = RESULTS / "t52-seeds.csv", RESULTS / "t52-walk.csv", RESULTS / "t52-games.csv"
FIRST = ["kuhn:3", "leduc:ranks=4:cap=1"]                                   # the first check's, both used before
WANTED, LISTED, SIZE = 10, 600, (20, 100)
MOST = 3.5 * 3600                                                           # core-seconds for the topic
IDLE = 0x40
RUN = LAB_DATA / "t49" / "bin" / "t30_run-20261222.exe"                       # only run, never written
UC = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"


class Meter(G.Meter):
    """Core-seconds of this process and everything it starts, in this topic's folder"""

    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def json_of(game):
    return HOME / "games" / (re.sub(r"[^a-z0-9.]+", "_", game) + ".json")


def games():
    """The twenty in their order"""
    d = pd.read_csv(TABLE)
    assert len(d) == 2 * WANTED
    return d.game.tolist()


# ---------------------------------------------------------------- the lists


def held():
    x = G.LIST.read_text(encoding="utf-8").strip().splitlines()[-1].split(",")[114:160]
    assert len(x) == 46
    return [int(s) for s in x]


def taken(kind):
    five = lambda text: {int(x) for x in re.findall(r"(?<![\d.])\d{5}(?![\d.]*\d)", text)}
    named = lambda text: {int(x) for x in re.findall(kind + r"[:_]seed[=_](\d+)", text)}
    out = set().union(*(five(p.read_text(encoding="utf-8")) for p in (SCRATCH / "wiki/games").glob("used-games*.md")))
    out |= five(G.LIST.read_text(encoding="utf-8")) | five((G.HOME / "more-candidates.txt").read_text(encoding="utf-8")) | set(pd.read_csv(RESULTS / "t51-seeds.csv").seed)
    out |= {*range(20001, 20301), *range(30001, 30101), *range(40001, 40161), *range(44001, 44021)}
    import t35_games
    out |= named("\n".join(t35_games.used()))
    files = [p for folder in (ROOT / "experiments", ROOT / "examples", ROOT / "src", ROOT / "results") for p in folder.rglob("*") if p.suffix in (".py", ".rs", ".md", ".txt")]
    files += [p for folder in ("wiki", "reports", "research_notes", "research_topics", "research_topics_2", "research_topics_3", "research_topics_4", "research_topics_5") for p in (SCRATCH / folder).rglob("*") if p.suffix in (".py", ".md", ".txt", ".csv", ".json")]
    return out.union(*(named(p.read_text(encoding="utf-8", errors="replace")) for p in files)) | named("\n".join(G.RESERVED))


def make_lists():
    if SEEDS.exists():
        raise SystemExit("the lists are there already")
    rows = [dict(kind="signal", source="candidates 115 to 160", seed=s) for s in held()]
    for kind in ("signal", "duel"):
        gone = taken(kind)
        free = [s for s in range(10_000, 100_000) if s not in gone]
        rows += [dict(kind=kind, source=f"fresh, t52 {kind}", seed=s) for s in random.Random(f"t52 {kind}").sample(free, LISTED)]
        print(f"{kind}: {LISTED} fresh seeds from {len(free)} of 90,000")
    d = pd.DataFrame(rows)
    d.insert(1, "place", d.groupby("kind").cumcount() + 1)
    assert not d.duplicated(["kind", "seed"]).any()
    d.to_csv(SEEDS, index=False)


# ---------------------------------------------------------------- the choice


def look(name):
    """The tree's hash, its nodes and infosets"""
    import t25_curve
    raw = t25_curve.t04.export(name)
    h, nodes, _ = t25_curve.tree_id(name)
    return h[:16], nodes, len({i for k, _, _, i, _ in raw[0] if k >= 2})


def known():
    """Hashes of used trees: tree -> game. Used duels without a stored hash are hashed here"""
    import t35_games
    tables = pd.concat([pd.read_csv(RESULTS / f"{f}-games.csv")[["game", "tree"]] for f in ("t17", "t25", "t35", "t45", "t51", "t51b")]
                       + [pd.read_csv(p)[["game", "tree"]] for p in (G.HOME / "used-trees.csv", LAB_DATA / "t51/used-trees.csv", LAB_DATA / "t51/v2/used-trees.csv")]).dropna()
    have = {h[:16]: g for g, h in zip(tables.game, tables.tree)}
    file = HOME / "used-trees.csv"
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    todo = sorted(n for n in t35_games.used() if re.match(r"signal:|leduc|duel:", n) and n not in set(tables.game) | set(d.game) and not any(n == h or n.startswith((h + ":", h + "+")) for h in G.RESERVED))
    if todo:
        with ThreadPoolExecutor(2) as pool:
            looks = list(pool.map(t35_games.look, todo))
        d = pd.concat([d, pd.DataFrame([dict(game=n, nodes=x[1], tree=x[0]) for n, x in zip(todo, looks)])])
        d.to_csv(file, index=False)
    print(f"{len(have)} stored hashes, {int((d.nodes > 0).sum())} used games hashed here, {int((d.nodes == 0).sum())} not built: {d[d.nodes == 0].game.tolist()[:5]}", flush=True)
    return have | dict(zip(d[d.nodes > 0].tree, d[d.nodes > 0].game))


def rules(name):
    from t29_views import VIEWS
    return subprocess.run([VIEWS, name], check=True, capture_output=True, text=True, creationflags=IDLE).stdout.splitlines()[0]


def cards_show(text):
    if "ranks" not in text:
        return False
    n = {k: int(re.search(rf"\b{k}: (\d+)", text)[1]) for k in ("ranks", "suits", "rounds")}
    return "independent: false" in text and n["ranks"] * n["suits"] <= 2 + n["rounds"] - 1


def solve(name):
    """How well it is solved, and what mixes on the path of play"""
    import t27_noise
    import t51_traits
    with tempfile.TemporaryDirectory(dir=HOME) as d:
        subprocess.run([str(RUN), name, UC, "0", "20000", "1e-12", "-", "1", f"{d}/x"], check=True, capture_output=True, creationflags=IDLE)
        c, m = pd.read_csv(f"{d}/x.csv").iloc[-1], int(open(f"{d}/x.info").read().split()[1])
        x = np.fromfile(f"{d}/x.bin")
    x = x[-2 * m:-m] if c.nash_conv <= c.nash_conv_last else x[-m:]
    t = t27_noise.tree_of(name)
    assert len(x) == t.NS
    reach, at = t.down(t.pe(x)), np.nonzero(t.dec)[0]
    r, most = np.bincount(t.infoset[at], reach[at], minlength=t.NI), np.maximum.reduceat(x, t.off[:t.NI])
    return dict(solved=t51_traits.nash_conv(t, x), passes=int(c.iteration), mix_places=int(((most < .98) & (r > 1e-3)).sum()), mix_share=r[most < .98].sum() / r.sum())


def choose():
    import t35_games
    t35_games.WORK = HOME
    have, lists, rows = known(), pd.read_csv(SEEDS), []
    for kind in ("signal", "duel"):
        todo, mine = lists[lists.kind == kind].to_dict("records"), []
        while (count := sum(not r["dropped"] for r in mine)) < WANTED:
            batch = todo[len(mine):len(mine) + WANTED - count]               # each of them would be looked at one by one as well
            if not batch:
                print(f"STOP: {kind} has only {count} of {WANTED} games")
                break
            names = [f"{kind}:seed={r['seed']}" for r in batch]
            assert not set(names) & G.RESERVED
            with ThreadPoolExecutor(2) as pool:
                looks, texts = list(pool.map(look, names)), list(pool.map(rules, names))
            new = []
            for r, n, (h, nodes, infosets), text in zip(batch, names, looks, texts):
                why = f"not new: {have[h]}" if h in have else "size" if not SIZE[0] <= infosets <= SIZE[1] else "cards show" if cards_show(text) else ""
                have.setdefault(h, n)
                new.append(r | dict(game=n, nodes=nodes, infosets=infosets, tree=h, dropped=why, rules=text[2:]))
            if fit := [r["game"] for r in new if not r["dropped"]]:
                k = t35_games.settled(fit)
                for r in new:
                    if not r["dropped"]:
                        r |= dict(range=float(k.range[r["game"]]), cfr_last=float(k["last"][r["game"]]))
                        r["dropped"] = "" if r["cfr_last"] > 1e-12 else "settled"
            left = [r for r in new if not r["dropped"]]
            with ThreadPoolExecutor(2) as pool:
                for r, x in zip(left, pool.map(solve, [r["game"] for r in left])):
                    r |= x
                    r["dropped"] = "not solved" if not x["solved"] <= 1e-9 else "" if x["mix_places"] else "doesn't mix"
            mine += new
            print(f"{kind}: {len(mine)} looked at, {sum(not r['dropped'] for r in mine)} fit", flush=True)
        rows += mine
    d = pd.DataFrame(rows)
    d.to_csv(WALK, index=False)
    fit = [d[(d.kind == k) & (d.dropped == "")].to_dict("records") for k in ("signal", "duel")]
    if min(map(len, fit)) == WANTED:
        t = pd.DataFrame([r for pair in zip(*fit) for r in pair]).drop(columns="dropped")
        t.insert(0, "number", range(1, len(t) + 1))
        t.to_csv(TABLE, index=False)


def summary():
    d = pd.read_csv(WALK, keep_default_na=False)
    print(d.assign(why=d.dropped.str.split(":").str[0].replace("", "fits")).groupby(["kind", "source", "why"]).size().to_string())
    if TABLE.exists():
        print(pd.read_csv(TABLE)[["number", "game", "place", "nodes", "infosets", "cfr_last", "solved", "passes", "mix_places", "mix_share"]].to_string(index=False))


def prepare(names):
    """The files the trainer reads"""
    import t27_noise
    import t29_views
    t29_views.HOME = HOME
    for n in names:
        f = json_of(n)
        if f.exists() and "tree" in json.loads(f.read_text()):
            continue
        t29_views.prepare(n)
        g, t = json.loads(f.read_text()), t27_noise.tree_of(n)
        kids = [t.echild[a:a + k].tolist() for a, k in zip(t.first, t.nedges)]
        where = np.where(t.kind == 0, -2, np.where(t.kind == 1, -1, t.infoset))
        g["tree"] = dict(infoset=where.tolist(), kids=kids, odds=[t.cprob[a:a + k].tolist() if q == 1 else [] for a, k, q in zip(t.first, t.nedges, t.kind)])
        f.write_text(json.dumps(g))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("list", "choose", "first"):
        sys.exit(__doc__)
    G.idle()
    meter = Meter(f"games {what}")
    if what == "list":
        make_lists()
    elif what == "first":
        prepare(FIRST)
    else:
        if not TABLE.exists():
            choose()
        summary()
        if TABLE.exists():
            prepare(games())
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s")
