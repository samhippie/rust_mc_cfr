"""Topic 68's games: six fresh `signal` and six fresh Leduc games, picked before any network has seen them, and their files for the trainer

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t68_games.py       -> results/t68-walk.csv (every game looked at, and why it was dropped), results/t68-games.csv (the twelve), HOME/games

Can be ended and repeated. Plan and amendments 4 and 5: research_topics_8/68-when-nothing-comes-back.md in claude-scratch.

SIGNAL: the seeds of results/t52-seeds.csv from place 51 on, in the order of the list, until six fit. LEDUC: the shapes `leduc`, `leduc:bets=2-2` and `leduc:bets=1-3` in turn, twice, each with `+noise:0.1` and the next seed
from 10,001 on, so that no two games share their noise; if one is dropped, its shape gets the next seed. The learner's reader needs rules after the family's name, so the first shape is written `leduc:bets=2-4`, which is what
`leduc` means; both names are hashed and have to give the same tree.

A game is dropped for the first of these reasons that applies:
  held back        one of the four games nobody may build, or a change of one: not even built
  not new: name    one of the lab's result tables names it
  not built        the lab's program can't make its tree
  size             `signal`: not 20 to 100 places
  not new: tree    its tree's hash is in one of the lab's tables of games or in a topic's list of used trees, or it is that of a used `signal` or Leduc game without a stored hash (hashed here), or of a game looked at before
  raises           fewer than two raises a round (`cap` in the rules)
  settled          plain CFR's last strategy after 5,000 full passes is at most 10^-12 of the payoff range
  can't be read    the learner's format can't hold it (t29_views.prepare)
  no sure hand     `signal`: no place where a fold can't be right (t68_core.sure_places)
"""

import contextlib
import io
import json
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import t68_core as K
from t68_core import C

import t56_games as D                                                       # look, rules_of; it sets the lab's modules to few runs at a time

import numpy as np
import pandas as pd

FIRST, SIZE = 51, (20, 100)
SHAPES, NOISE, SEED = ("leduc:bets=2-4", "leduc:bets=2-2", "leduc:bets=1-3"), 0.1, 10_001


def known():
    """Hash -> game for every used tree, and every name in the lab's tables. Used `signal` and Leduc games whose hash no file has are hashed here"""
    have, names, files = {}, set(), 0
    for p in [*K.RESULTS.rglob("*.csv"), *K.RESULTS.rglob("*.csv.gz"), *K.DATA.glob("*/used-trees.csv"), *K.DATA.glob("*/v2/used-trees.csv"), K.DATA / "t45/walk.csv"]:
        if p.name.startswith("t68-") or K.HOME in p.parents:
            continue
        try:
            there = set(pd.read_csv(p, nrows=0, comment="#").columns)
        except pd.errors.EmptyDataError:
            continue
        if "game" not in there:
            continue
        d = pd.read_csv(p, usecols=[c for c in ("game", "tree") if c in there], comment="#", dtype=str).dropna(subset=["game"])
        names |= set(d.game)
        files += 1
        if "tree" in there:
            x = d[d.tree.fillna("").str.fullmatch(r"[0-9a-f]{16,}")]
            have |= {h[:16]: g for g, h in zip(x.game, x.tree)}
    file, hashed = K.HOME / "used-trees.csv", set(have.values())
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    todo = sorted(n for n in names if re.match(r"signal:|leduc", n) and n not in hashed | set(d.game) and not C.held(n))
    for n in todo:
        x = D.look(n)
        d.loc[len(d)] = [n, x.get("nodes", 0), x.get("tree", x.get("error"))]
    d.to_csv(file, index=False)
    ok = d[d.nodes > 0]
    have |= dict(zip(ok.tree, ok.game))
    print(f"{files} tables with {len(names)} names, {len(have)} trees; {len(todo)} used games hashed now, {len(d) - len(ok)} can't be built: {d[d.nodes == 0].game.tolist()[:4]}", flush=True)
    return have, names


def last_error(name, span):
    """Plain CFR's last strategy after 5,000 full passes, NashConv over the payoff range"""
    p = subprocess.run([str(D.LAB), "run", "--games", name, "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", "1"], check=True, capture_output=True, text=True, creationflags=C.IDLE)
    d = pd.read_csv(io.StringIO(p.stdout), comment="#").sort_values("steps")
    assert set(d.game) == {name}
    return float(d.nash_conv_last.iloc[-1]) / span


def read(name):
    """Writes the learner's file, with the tree to walk down (as t52_games.prepare); why it can't be done, or ''"""
    import t27_noise
    import t29_views
    t29_views.HOME = K.HOME                                                 # where it writes; its program keeps its place
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            t29_views.prepare(name)
    except (AssertionError, subprocess.CalledProcessError) as e:
        return f"can't be read: {str(e)[:100]}"
    f, t = K.json_of(name), t27_noise.tree_of(name)
    g = json.loads(f.read_text())
    g["tree"] = dict(infoset=np.where(t.kind == 0, -2, np.where(t.kind == 1, -1, t.infoset)).tolist(), kids=[t.echild[a:a + k].tolist() for a, k in zip(t.first, t.nedges)],
                     odds=[t.cprob[a:a + k].tolist() if q == 1 else [] for a, k, q in zip(t.first, t.nedges, t.kind)])
    assert abs(max(g["value"]) - min(g["value"]) - 2) < 1e-12, name          # payoffs of range 2, which gives the pull its meaning
    f.write_text(json.dumps(g))
    return ""


def judge(r, have, names):
    n, signal = r["game"], r["family"] == "signal"
    if C.held(n):
        return r | dict(dropped="held back")
    if n in names:
        return r | dict(dropped="not new: name")
    x = D.look(n)
    if "error" in x:
        return r | dict(dropped="not built: " + x["error"])
    r |= {k: x[k] for k in ("nodes", "infosets", "tree", "range")}
    old = have.get(x["tree"])
    have.setdefault(x["tree"], n)
    if n.startswith("leduc:bets=2-4+"):
        assert D.look(n.replace(":bets=2-4", ""))["tree"] == x["tree"], n
    if signal and not SIZE[0] <= x["infosets"] <= SIZE[1]:
        return r | dict(dropped="size")
    if old:
        return r | dict(dropped=f"not new: tree of {old}")
    r["rules"] = D.rules_of(n)
    r["cap"] = int(re.search(r"\bcap: (\d+)", r["rules"])[1])
    if r["cap"] < 2:
        return r | dict(dropped="raises")
    r["cfr_last"] = last_error(n, x["range"])
    if not r["cfr_last"] > 1e-12:
        return r | dict(dropped="settled")
    if why := read(n):
        return r | dict(dropped=why)
    r["sure"] = sum(K.sure_places(json.loads(K.json_of(n).read_text())))
    return r | dict(dropped="no sure hand" if signal and not r["sure"] else "")


def choose():
    turns = C.Turns()                                                       # several games in one turn of the lock
    with turns.piece(45):
        have, names = known()
    d = pd.read_csv(K.SEEDS52)
    d, rows = d[(d.kind == "signal") & (d.place >= FIRST)].sort_values("place"), []
    assert d.place.iloc[0] == FIRST and (d.place.diff().dropna() == 1).all()

    def one(**r):
        with turns.piece(8):
            rows.append(judge(r, have, names))
        print(f"  {rows[-1]['place']} {rows[-1]['game']}: {rows[-1].get('infosets', '')} places, {rows[-1]['dropped'] or 'fits'}", flush=True)
        return not rows[-1]["dropped"]

    found = 0
    for place, seed in zip(d.place, d.seed):
        found += one(family="signal", place=int(place), seed=int(seed), game=f"signal:seed={seed}")
        if found == K.WANTED:
            break
    else:
        raise SystemExit("the list is at its end")
    seed = SEED
    for shape in SHAPES * (K.WANTED // len(SHAPES)):
        while not one(family="leduc", place=seed - SEED + 1, seed=seed, game=f"{shape}+noise:{NOISE}:{seed}"):
            seed += 1
        seed += 1
    turns.end()
    w = pd.DataFrame(rows)
    w = w[["family", "place", "seed", "game", "dropped", *(c for c in w if c not in ("family", "place", "seed", "game", "dropped"))]]
    w.to_csv(K.WALK, index=False)
    fit = [w[(w.family == f) & (w.dropped == "")].to_dict("records") for f in K.FAMILIES]
    t = pd.DataFrame([r for pair in zip(*fit, strict=True) for r in pair]).drop(columns="dropped")
    t.insert(0, "number", range(1, len(t) + 1))
    t.to_csv(K.TABLE, index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter("games")
    if not K.TABLE.exists():
        choose()
    w = pd.read_csv(K.WALK, keep_default_na=False)
    print(w.assign(why=w.dropped.str.replace(r"^(not new: \w+|not built|can't be read).*", r"\1", regex=True).replace("", "fits")).groupby(["family", "why"], sort=False).size().to_string())
    print(pd.read_csv(K.TABLE)[["number", "game", "place", "nodes", "infosets", "range", "cap", "sure", "cfr_last"]].to_string(index=False))
    assert all(K.json_of(g).exists() for g in K.games())
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
