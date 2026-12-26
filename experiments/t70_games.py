"""Topic 70's fresh games                                                                                  (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t70_games.py          -> results/t70-games.csv (every candidate, and why it was passed over). Can be ended and repeated. No sampled run is looked at here.

B: 15 games of 1,000 to 60,000 nodes, the first five of each family that nothing below speaks against. C: eight of 100,000 to 700,000 nodes in two rounds or stages.
  signal   the seeds of topic 52's list (results/t52-seeds.csv) from place 101 on, the first untouched one, for B; from place 301 on, with two rounds and nine ranks, for C (three games)
  duel     the same list from place 175 on for B; from place 401 on for C, one with 5 actions and 5 types and one with 6 actions and 4 types, two stages each
  leduc    the generator of topic 25 with the label "t70 leduc" and all its seeds from 10,000 to 99,999 for B; `leduc:ranks=R:table=T` with R = 7, 8, 9 and T from the label "t70 large leduc" for C
PASSED OVER, in this order:
  name       it is in one of the lab's result tables, or held back
  not built  the lab's program can't make the tree
  size       outside the range above
  choice     a player has no decision with two actions
  tree       its hash (t25_curve.tree_id) is that of a game in one of the lab's tables or a topic's list of used trees, of a used signal, duel or Leduc game without a stored hash (hashed here), or of a candidate before it
  settled    plain CFR's last strategy after 5,000 full passes is at most 1e-12 of the payoff range. For C after 300 passes only, as 5,000 would cost 0.1 core-hours: "not settled by then" is weaker
  twin       a used game with as many nodes has the same last error to six digits (B only; same game, hidden states numbered otherwise)
"""

import json
import math
import random
import re

import t70_core as C

import numpy as np
import pandas as pd

TABLE = C.RESULTS / "t70-games.csv"
SEEDS = C.RESULTS / "t52-seeds.csv"


def known():
    """tree -> game, (nodes, last error) of used games, all used names. Used signal, duel and Leduc games without a stored hash are hashed here"""
    have, last, nodes, names = {}, {}, {}, set()
    for p in [*C.RESULTS.rglob("*.csv"), *C.RESULTS.rglob("*.csv.gz"), *C.DATA.glob("*/used-trees.csv"), *C.DATA.glob("*/v2/used-trees.csv"), C.DATA / "t45/walk.csv"]:
        if p.name.startswith("t70") or C.HOME in p.parents:
            continue
        try:
            there = set(pd.read_csv(p, nrows=0, comment="#").columns)
        except pd.errors.EmptyDataError:
            continue
        if "game" not in there:
            continue
        use = [c for c in ("game", "nodes", "tree") if c in there] + ["cfr_last"] * ({"cfr_last", "tree"} <= there) + ["last"] * (p.name in ("t17-games.csv", "t35-games.csv"))
        d = pd.read_csv(p, usecols=use, comment="#", dtype={"game": str, "tree": str}).dropna(subset=["game"])
        names |= set(d.game)
        if "tree" in use:
            x = d[d.tree.fillna("").str.fullmatch(r"[0-9a-f]{16,}")]
            have |= {h[:16]: g for g, h in zip(x.game, x.tree)}
        if "nodes" in use:
            nodes |= {g: int(n) for g, n in zip(d.game, pd.to_numeric(d.nodes, errors="coerce")) if n > 0}
        if k := [c for c in ("last", "cfr_last") if c in use]:
            last |= {g: float(x) for g, x in zip(d.game, pd.to_numeric(d[k[0]], errors="coerce")) if x == x}
    for t in ("t56", "t61", "f5"):
        f = C.DATA / t / "used-last.json"
        last |= {g: x for g, x in json.loads(f.read_text()).items() if g not in last} if f.exists() else {}
    file, hashed = C.HOME / "used-trees.csv", set(have.values())
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    unsure = {g for p in [*C.DATA.glob("*/used-trees.csv"), *C.DATA.glob("*/v2/used-trees.csv")] if C.HOME not in p.parents for g in pd.read_csv(p).game}      # looked at before; not built, if without a hash
    todo = sorted(n for n in names if re.match(r"(signal|duel|leduc)\b", n) and n not in hashed | unsure | set(d.game) and n not in C.HELD)
    print(f"{len(names)} used names, {len(have)} trees, {len(todo)} games to hash", flush=True)
    new = []
    C.turns(todo, lambda n: new.append(dict(zip(("game", "nodes", "tree"), (n, *look(n)[:2][::-1])))), 2)
    d = pd.concat([d, pd.DataFrame(new)], ignore_index=True) if new else d
    C.HOME.mkdir(parents=True, exist_ok=True)
    d.to_csv(file, index=False)
    ok = d[d.nodes > 0]
    have |= dict(zip(ok.tree, ok.game))
    nodes |= dict(zip(ok.game, ok.nodes.astype(int)))
    return have, {(nodes[g], x): g for g, x in last.items() if g in nodes}, names


def look(name):
    """tree's hash, nodes, infosets, range, whether both players have a choice; or the error"""
    f = C.HOME / "look.tree"
    try:
        C.program("export", name, f, what="games")
    except SystemExit as e:
        return repr(e)[-150:], 0, 0, 0.0, False
    rec, _, _, players = C.tree(f)
    v = rec["v"][rec["k"] == 0]
    out = C.tree_hash(f), len(rec), len(players), float(v.max() - v.min()), all(((rec["k"] == k) & (rec["e"] > 1)).any() for k in (2, 3))
    f.unlink()
    return out


def last_error(name, span, passes):
    r = C.rows_of(C.program("run", "--games", name, "--algos", "cfr", "--est", "full", "--steps", passes, "--first", passes, "--points", 1, "--jobs", 1, what="games"))
    return float(r[-1]["nash_conv_last"]) / span


def candidates():
    """(part, family, how many are wanted, the names in order)"""
    d = pd.read_csv(SEEDS)
    of = lambda kind, place: d[(d.kind == kind) & (d.place >= place)].sort_values("place").seed.tolist()

    class Own(random.Random):                                               # the generator asks for seeds with randint(1000, 9999); ours lie above
        def randint(self, a, b):
            assert (a, b) == (1000, 9999)
            return super().randint(10000, 99999)
    import t25_curve
    small, large = Own("t70 leduc"), Own("t70 large leduc")
    yield "B", "signal", 5, (f"signal:seed={s}" for s in of("signal", 101))
    yield "B", "duel", 5, (f"duel:seed={s}" for s in of("duel", 175))
    yield "B", "leduc", 5, (t25_curve.draw("leduc", small) for _ in range(400))
    yield "C", "signal", 3, (f"signal:seed={s}:rounds=2:ranks=9" for s in of("signal", 301))
    far = of("duel", 401)
    yield "C", "duel", 1, (f"duel:seed={s}:stages=2:actions=5:types=5" for s in far[0::2])
    yield "C", "duel", 1, (f"duel:seed={s}:stages=2:actions=6:types=4" for s in far[1::2])
    for r in (7, 8, 9):
        yield "C", "leduc", 1, (f"leduc:ranks={r}:table={large.randint(1000, 9999)}" for _ in range(50))


def choose():
    have, twins, names = known()
    rows = []
    for part, family, wanted, them in candidates():
        lo, hi, passes = (1000, 60000, 5000) if part == "B" else (100000, 700000, 300)
        got = 0
        while got < wanted:
            n = next(them)
            r = dict(part=part, family=family, game=n, nodes=0, infosets=0, range=0.0, tree="", dropped="", passes=0, cfr_last="")
            if n in names or n in C.HELD:
                r["dropped"] = "name"
            else:
                with C.lock(20):
                    h, nodes, infosets, span, choice = look(n)
                    r.update(nodes=nodes, infosets=infosets, range=span, tree=h if nodes else "")
                    r["dropped"] = f"not built: {h}" if not nodes else "size" if not lo <= nodes <= hi else "choice" if not choice else f"tree of {have[h]}" if h in have else ""
                    if nodes:
                        have.setdefault(h, n)
                    if not r["dropped"]:
                        x = last_error(n, span, passes)
                        r.update(passes=passes, cfr_last=x)
                        same = [g for (k, y), g in twins.items() if k == nodes and math.isclose(x, y, rel_tol=1e-6)] if part == "B" and x > 1e-12 else []
                        r["dropped"] = "settled" if not x > 1e-12 else f"twin of {same[0]}" if same else ""
            rows.append(r)
            got += not r["dropped"]
            print(f"  {part} {n}: {r['dropped'] or 'counts'}, {r['nodes']} nodes", flush=True)
    C.table(TABLE, rows)


def fresh():
    """The 23 games, as the other scripts read them"""
    d = pd.read_csv(TABLE, keep_default_na=False)
    return d[d.dropped == ""].reset_index(drop=True)


if __name__ == "__main__":
    C.begin("games")
    f = C.HOME / "look.tree"
    import t25_curve
    for n in ("signal:seed=63", "leduc:cap=1", "duel:seed=2768"):           # used games: our hash is the lab's
        with C.lock(10):
            C.program("export", n, f, what="games")
            assert C.tree_hash(f) == t25_curve.tree_id(n)[0][:16]
    if not TABLE.exists():
        choose()
    d = fresh()
    assert d.groupby(["part", "family"]).size().to_dict() == {("B", "duel"): 5, ("B", "leduc"): 5, ("B", "signal"): 5, ("C", "duel"): 2, ("C", "leduc"): 3, ("C", "signal"): 3} and d.tree.is_unique
    print(d.drop(columns=["dropped"]).to_string(index=False))
