"""Follow-up F5's games: ten fresh duels from topic 52's list, their files for the learner, and exact play

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f5_games.py          -> results/f5-walk.csv (every place looked at, and why it was passed over), results/f5-games.csv (the ten), HOME/games, HOME/exact

Can be ended and repeated. Nothing here looks at a network.

CHOICE (amendment 13). The duels of results/t52-seeds.csv from place 142 on, in the order of the list, without any other choice: the first ten for which none of these reasons applies
  not new: the name   it is in one of the lab's result tables
  not built      the lab's program can't make the tree
  size           not 1,000 to 20,000 nodes
  not new: tree  the tree's hash is in one of the lab's tables of games or in a topic's list of used trees, or it is that of a used duel without a stored hash (hashed here), or of a place looked at before
  settled        plain CFR's last strategy after 5,000 full passes is at most 10^-12 of the payoff range
  not new: twin  a used duel has as many nodes and the same last error (to 10^-5 of it). Last errors that nobody has written down are worked out here
  can't be read  the learner's format can't hold it (t29_views.prepare)
EXACT PLAY (amendment 14). As in topic 61: UC (t51_traits: --pace-cap 100) until NashConv is at most 1e-12 of the range or 20,000 passes, the better of its average and its last strategy. It counts if its error
is under 0.0001 of the range. A game for which it takes over five minutes keeps its place and gets no hole factor: HOME/exact/SEED.json then says so.
"""

import contextlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C

import t61_games as P                                                       # sets JOBS to 1 before the lab's modules read it; last_errors, error
import t56_games as D                                                       # look, rules_of

import numpy as np
import pandas as pd


def known():
    """tree -> game; last error and nodes by game, for every game named in the lab's tables"""
    have, last, nodes, names = {}, {}, {}, set()
    for p in [*F.RESULTS.rglob("*.csv"), *F.RESULTS.rglob("*.csv.gz"), *F.DATA.glob("*/used-trees.csv"), *F.DATA.glob("*/v2/used-trees.csv"), F.DATA / "t45/walk.csv"]:
        if p.name.startswith("f5-") or F.HOME in p.parents:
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
    for f in (F.DATA / "t56/used-last.json", F.DATA / "t61/used-last.json", F.HOME / "used-last.json"):
        last |= {g: x for g, x in json.loads(f.read_text()).items() if g not in last} if f.exists() else {}
    file, hashed = F.HOME / "used-trees.csv", set(have.values())
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    todo = sorted(n for n in names if n.startswith("duel:") and n not in hashed | set(d.game) and not C.held(n))
    for n in todo:
        x = D.look(n)
        d.loc[len(d)] = [n, x.get("nodes", 0), x.get("tree", x.get("error"))]
    F.HOME.mkdir(parents=True, exist_ok=True)
    d.to_csv(file, index=False)
    ok = d[d.nodes > 0]
    have |= dict(zip(ok.tree, ok.game))
    nodes |= dict(zip(ok.game, ok.nodes.astype(int)))
    mine = [n for n in names if n.startswith("duel:")]
    print(f"{len(names)} names in the lab's tables, {len(mine)} of them duels, {sum(n in nodes for n in mine)} of these with their nodes; {len(have)} trees, {len(todo)} duels hashed now, {len(d) - len(ok)} not built", flush=True)
    return have, last, nodes, names


def twins(k, x, last, nodes):
    """Used duels with as many nodes and the same last error"""
    same, file = [g for g, m in nodes.items() if m == k and g.startswith("duel:") and not C.held(g)], F.HOME / "used-last.json"
    for g in same:
        if g not in last:
            last[g] = P.last_errors([g])[g][0]
            file.write_text(json.dumps((json.loads(file.read_text()) if file.exists() else {}) | {g: last[g]}, indent=0))
    return [g for g in same if math.isclose(last[g], x, rel_tol=1e-5)], len(same)


def read(name):
    """Writes the learner's file; why it can't be done, or ''"""
    import t29_views
    t29_views.HOME = F.HOME                                                 # where it writes; its program keeps its place
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            t29_views.prepare(name)
    except (AssertionError, subprocess.CalledProcessError) as e:
        return f"can't be read: {str(e)[:100]}"
    return ""


def judge(r, have, last, nodes, names):
    n = r["game"]
    assert not C.held(n), n
    if n in names:
        return r | dict(dropped="not new: the name")
    x = D.look(n)
    if "error" in x:
        return r | dict(dropped="not built: " + x["error"])
    r |= {k: x[k] for k in ("nodes", "infosets", "tree", "range")}
    line = D.rules_of(n)
    r |= {k: re.search(rf"\b{k}: ([\w.]+)", line)[1] for k in ("stages", "actions", "types", "levels", "see", "draw", "stay", "spread", "edge")}
    assert int(re.search(r"\bseed: (\d+)", line)[1]) == r["seed"]
    old = have.get(x["tree"])
    have.setdefault(x["tree"], n)
    if not F.NODES[0] <= x["nodes"] <= F.NODES[1]:
        return r | dict(dropped="size")
    if old:
        return r | dict(dropped=f"not new: tree of {old}")
    r["cfr_last"] = P.last_errors([n])[n][0]
    if not r["cfr_last"] > 1e-12:
        return r | dict(dropped="settled")
    same, r["same_nodes"] = twins(x["nodes"], r["cfr_last"], last, nodes)
    last[n], nodes[n] = r["cfr_last"], x["nodes"]
    return r | dict(dropped=f"not new: twin of {same[0]}" if same else read(n))


def choose():
    turns = C.Turns()                                                       # several places in one turn of the lock
    with turns.piece(30):
        have, last, nodes, names = known()
    d = pd.read_csv(F.SEEDS)
    d, rows = d[(d.kind == "duel") & (d.place >= F.FIRST)].sort_values("place"), []
    assert d.place.iloc[0] == F.FIRST and (d.place.diff().dropna() == 1).all()
    for place, seed in zip(d.place, d.seed):
        with turns.piece(10):
            rows.append(judge(dict(place=int(place), seed=int(seed), game=F.name_of(seed)), have, last, nodes, names))
        print(f"  {place} {seed}: {rows[-1].get('nodes', '')} nodes, {rows[-1]['dropped'] or 'counts'}", flush=True)
        if sum(not r["dropped"] for r in rows) == F.WANTED:
            break
    else:
        raise SystemExit("the list is at its end")
    turns.end()
    w = pd.DataFrame(rows)
    w = w[["place", "seed", "game", "dropped", *(c for c in w if c not in ("place", "seed", "game", "dropped"))]]
    w.to_csv(F.WALK, index=False)
    w[w.dropped == ""].drop(columns="dropped").to_csv(F.TABLE, index=False)


def solve(s):
    """Topic 61's way (t61_games.solve, t51_traits.solve), with a limit on the time"""
    import t27_noise
    import t51_traits as U
    out, begun, name = F.EXACT / f"{s}.f64", time.time(), F.name_of(s)
    out.parent.mkdir(parents=True, exist_ok=True)
    t, g = t27_noise.tree_of(name), json.loads(F.json_of(s).read_text())
    A, NI = g["actions"], len(g["player"])
    assert t.NI == NI and t.player.tolist() == g["player"] and [int(n) for n in t.nact] == [len(k) for k in g["legal"]] and max(g["value"]) - min(g["value"]) == 2, s
    r = dict(game=name, good=False)
    with tempfile.TemporaryDirectory(dir=F.HOME) as d:
        try:
            subprocess.run([str(U.RUN), name, U.UC, "0", "20000", "1e-12", "-", "1", f"{d}/x"], check=True, capture_output=True, creationflags=C.IDLE, timeout=F.WHOLE)
            c, m = pd.read_csv(f"{d}/x.csv").iloc[-1], int(open(f"{d}/x.info").read().split()[1])
            x = np.fromfile(f"{d}/x.bin")
            x = x[-2 * m:-m] if c.nash_conv <= c.nash_conv_last else x[-m:]
            assert len(x) == t.NS
            p = np.zeros((NI, A))
            for i in range(NI):
                p[i, g["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
            assert np.isfinite(p).all() and (p >= 0).all() and np.abs(p.sum(1) - 1).max() < 1e-9
            r |= dict(passes=int(c.iteration), tree=float(U.nash_conv(t, x)), file=P.error(g, p))
            assert abs(r["file"] - r["tree"]) < 1e-12, r
            r["good"] = r["file"] < 1e-4
        except subprocess.TimeoutExpired:
            pass
    if not r["good"]:                                                       # the trainer's readings need something to compare with; it says nothing then
        p = np.zeros((NI, A))
        for i in range(NI):
            p[i, g["legal"][i]] = 1 / len(g["legal"][i])
    p.tofile(out)
    out.with_suffix(".json").write_text(json.dumps(r | dict(seconds=time.time() - begun)))
    print(f"  {s}: " + (f"error {r['file']:.1e} of the range from the learner's file, {r['tree']:.1e} from the tree, {r['passes']} passes" if "file" in r else "no exact play in five minutes") + f", {time.time() - begun:.0f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter("games")
    if not F.TABLE.exists():
        choose()
    d = pd.read_csv(F.WALK, keep_default_na=False)
    print(d.dropped.str.replace(r"^(not new: \w+|not built|can't be read).*", r"\1", regex=True).replace("", "counts").value_counts().to_string())
    print(pd.read_csv(F.TABLE).drop(columns=["game", "tree"]).to_string(index=False), flush=True)
    turns = C.Turns()
    for s in F.draws():
        if not (F.EXACT / f"{s}.json").exists():
            with turns.piece(12):
                solve(s)
    turns.end()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
