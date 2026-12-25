"""Topic 61's games: ten fresh draws of `signal` with five cards, three raises and cards without replacement, their files for the learner, and exact play

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/t61_games.py          -> results/t61-games.csv (every seed looked at, and why it was passed over), HOME/games, HOME/exact

Plan and amendments: research_topics_7/61-what-keeps-a-rare-answer.md in claude-scratch. Can be ended and repeated; nothing here looks at a network.

CHOICE. The seeds of topic 51's stored list (results/t51-seeds.csv) from place 500 on, in order: the first ten that are
  new by tree     no tree with a hash in any of the lab's tables of games or in a topic's list of used trees (topics 51 to 56 included), nor that of a used signal or Leduc game without such a hash (hashed
                  here), nor of a seed looked at before
  unsettled       plain CFR's last strategy after 5,000 full passes is above 10^-12 of the payoff range
  new by curve    that last error isn't a used game's to six digits: neither one that is stored, nor one of a used signal game with as many nodes, worked out here if it isn't. This finds the same game with
                  its cards renamed
EXACT PLAY. The lab's recommended exact rule (UC, t51_traits.solve) until NashConv is at most 1e-12 of the range or 20,000 passes: the better of its average and its last strategy. HOME/exact/SEED.f64,
places x actions as in the learner's file, plain doubles; HOME/exact/SEED.json: its error by the lab's program, by t51_traits.nash_conv and from the learner's file, all over the range, and passes.
"""

import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import t61_core as C

import t45_games as G                                                       # sets JOBS; the lab's modules read it when they are first imported
os.environ["JOBS"] = "1"

import numpy as np
import pandas as pd

SEEDS, BEFORE, WANTED = C.RESULTS / "t51-seeds.csv", 499, 10
LAB = C.DATA / "t56/bin/lab-2982ba6+t35.exe"                                # topic 35's program, as t35_games.settled takes it


def tables():
    """The lab's tables with a column `game`, but for this topic's own"""
    for p in [*C.RESULTS.glob("*.csv"), *C.RESULTS.glob("*.csv.gz"), *C.DATA.glob("*/used-trees.csv"), *C.DATA.glob("*/v2/used-trees.csv"), G.HOME / "walk.csv"]:
        if p != C.TABLE and C.HOME not in p.parents:
            try:
                there = set(pd.read_csv(p, nrows=0, comment="#").columns)
            except pd.errors.EmptyDataError:
                continue
            if "game" in there:
                yield p, there


def known():
    """tree -> game, game -> last error of plain CFR, and the used signal games as large as ours"""
    import t35_games
    have, last, nodes = {}, {}, {}
    for p, there in tables():
        use = [c for c in ("game", "nodes", "tree", "cfr_last") if c in there] + ["last"] * (p.name in ("t17-games.csv", "t35-games.csv"))
        if len(use) == 1:
            continue
        d = pd.read_csv(p, usecols=use, comment="#", dtype={"game": str, "tree": str}).dropna(subset=["game"])
        if "tree" in use:
            x = d[d.tree.fillna("").str.fullmatch(r"[0-9a-f]{16,}")]
            have |= {h[:16]: g for g, h in zip(x.game, x.tree)}
        if "nodes" in use:
            nodes |= {g: int(n) for g, n in zip(d.game, pd.to_numeric(d.nodes, errors="coerce")) if n > 0}
        if k := [c for c in ("last", "cfr_last") if c in use]:
            last |= {g: float(x) for g, x in zip(d.game, pd.to_numeric(d[k[0]], errors="coerce")) if x == x}
    for f in (C.DATA / "t56/used-last.json", C.HOME / "used-last.json"):
        last |= {g: x for g, x in json.loads(f.read_text()).items() if g not in last} if f.exists() else {}
    file = C.HOME / "used-trees.csv"
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    names, hashed = t35_games.used(), set(have.values())
    names -= set(pd.read_csv(C.TABLE).game) if C.TABLE.exists() else set()
    todo = sorted(n for n in names if re.match(r"signal:|leduc", n) and n not in hashed | set(d.game) and not C.held(n))
    for n in todo:
        h, k, _, _ = t35_games.look(n)
        d.loc[len(d)] = [n, k, h]
    d.to_csv(file, index=False)
    ok = d[d.nodes > 0]
    have |= dict(zip(ok.tree, ok.game))
    nodes |= dict(zip(ok.game, ok.nodes.astype(int)))
    print(f"{len(names)} names in the lab's tables, {len(have)} trees, {len(todo)} of them hashed now, {len(d) - len(ok)} not built; {len(last)} last errors", flush=True)
    return have, last, nodes


def last_errors(names):
    """Plain CFR's last strategy after 5,000 full passes, NashConv over the payoff range; and the range"""
    import t27_noise
    p = subprocess.run([str(LAB), "run", "--games", ",".join(names), "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", "1"], check=True, capture_output=True, text=True, creationflags=C.IDLE)
    d = pd.read_csv(io.StringIO(p.stdout), comment="#").sort_values("steps").groupby("game").last()
    assert set(d.index) == set(names)
    span = {n: float(np.ptp(t.value[t.kind == 0])) for n, t in ((n, t27_noise.tree_of(n)) for n in names)}
    return {n: (float(d.nash_conv_last[n]) / span[n], span[n]) for n in names}


def work_out(names, last):
    """The last errors of used games that nobody has written down, a few at a time"""
    file = C.HOME / "used-last.json"
    print(f"  last errors of {len(names)} used games to be worked out", flush=True)
    while names:
        with C.turn(45):
            begun = time.time()
            while names and time.time() - begun < 45:
                new = {g: x[0] for g, x in last_errors(names[:5]).items()}
                names, last = names[5:], last | new
                file.write_text(json.dumps((json.loads(file.read_text()) if file.exists() else {}) | new, indent=0))
    return last


def choose():
    import t35_games
    from t29_views import VIEWS
    with C.turn(60):
        have, last, nodes = known()
        size = t35_games.look(C.name_of(pd.read_csv(SEEDS).seed.tolist()[BEFORE]))[1]                     # all games of this shape are equally large
    last = work_out([g for g, m in nodes.items() if m == size and g.startswith("signal:") and g not in last and not C.held(g)], last)
    seeds, rows, close = pd.read_csv(SEEDS).seed.tolist()[BEFORE:], [], lambda a, b: math.isclose(a, b, rel_tol=1e-6)   # noqa: E731
    while sum(not r["dropped"] for r in rows) < WANTED:
        s = seeds[len(rows)]                                                # an IndexError here means that the list is at its end
        n = C.name_of(s)
        assert not C.held(n)
        with C.turn(10):
            h, k, sequences, _ = t35_games.look(n)
            assert k, h
            r = dict(place=BEFORE + len(rows) + 1, seed=s, game=n, nodes=k, sequences=sequences, tree=h, dropped=f"not new: tree of {have[h]}" if h in have else "")
            have.setdefault(h, n)
            if not r["dropped"]:
                r["cfr_last"], r["range"] = last_errors([n])[n]
                assert k == size
                twins = [g for g, x in last.items() if close(x, r["cfr_last"])]
                r["dropped"] = "settled" if not r["cfr_last"] > 1e-12 else f"not new: last error of {twins[0]}" if twins else ""
                last[n] = r["cfr_last"]
            rules = subprocess.run([VIEWS, n], check=True, capture_output=True, text=True, creationflags=C.IDLE).stdout.splitlines()[0]
        assert re.search(r"ranks: 5, suits: 1, rounds: 2.*cap: 3.*independent: false.*hints: \[None, None\]", rules), rules
        r |= dict(table=(re.search(r"table: Some\((\d+)\)", rules) or [0, "none"])[1], bets="-".join(re.findall(r"\d+", re.search(r"bets: \[(.*?)\]", rules)[1])))
        rows.append(r)
        print(f"  {r['place']} {s}: {r['dropped'] or 'counts'}", flush=True)
    pd.DataFrame(rows).to_csv(C.TABLE, index=False)


def prepare():
    """The files the learner reads (t29_views.py)"""
    import t29_views
    t29_views.HOME = C.HOME                                                 # where it writes; its program keeps its place
    C.in_turns([s for s in C.draws() if not C.json_of(s).exists()], lambda s: t29_views.prepare(C.name_of(s)), 8)
    for s in C.draws():
        g = json.loads(C.json_of(s).read_text())
        assert len(g["player"]) == C.INFOSETS and g["actions"] == 3 and g["game"] == C.name_of(s) and max(g["value"]) - min(g["value"]) == 2, s


def error(g, policy):
    """NashConv over the range (2), straight from the learner's file: each player's best answer, last decisions first"""
    A, NI = g["actions"], len(g["player"])
    x, total = policy.reshape(-1).tolist(), 0.0
    depth = [0] * NI
    for i in range(NI):
        b = g["before"][i]
        while b >= 0:
            depth[i], b = depth[i] + 1, g["before"][b // A]
    order = sorted(range(NI), key=lambda i: -depth[i])
    for p in (0, 1):
        q, root = [0.0] * (NI * A), 0.0
        for c, v, own in zip(g["chance"], g["value"], g["own"]):
            for z in own[1 - p]:
                c *= x[z]
            if own[p]:
                q[own[p][-1]] += c * (v if p == 0 else -v)
            else:
                root += c * (v if p == 0 else -v)
        for i in order:
            if g["player"][i] == p:
                best = max(q[i * A + a] for a in g["legal"][i])
                if g["before"][i] >= 0:
                    q[g["before"][i]] += best
                else:
                    root += best
        total += root
    return total / 2


def solve(job):
    import t27_noise
    import t51_traits as U
    s, home, out = job
    out.parent.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    with tempfile.TemporaryDirectory(dir=C.HOME) as d:
        x, passes = U.solve(C.name_of(s), d)
    t, g = t27_noise.tree_of(C.name_of(s)), json.loads(C.json_of(s, home=home).read_text())
    A, NI = g["actions"], len(g["player"])
    assert t.NI == NI and t.player.tolist() == g["player"] and [int(n) for n in t.nact] == [len(k) for k in g["legal"]] and len(x) == t.NS
    p = np.zeros((NI, A))
    for i in range(NI):
        p[i, g["legal"][i]] = x[t.off[i]:t.off[i] + t.nact[i]]
    assert np.isfinite(p).all() and (p >= 0).all() and np.abs(p.sum(1) - 1).max() < 1e-9
    r = dict(game=C.name_of(s), passes=passes, tree=float(U.nash_conv(t, x)), file=error(g, p), seconds=time.time() - begun)
    assert r["file"] < 1e-4 and abs(r["file"] - r["tree"]) < 1e-12, r
    out.with_suffix(".json").write_text(json.dumps(r))
    p.tofile(out)
    print(f"  {s}: error {r['file']:.1e} of the range from the learner's file, {r['tree']:.1e} from the tree, {passes} passes, {r['seconds']:.0f} s", flush=True)


def exact():
    """Topic 55's games too, in HOME/exact55: to see what the other kind of exact play does to its known numbers"""
    jobs = [(s, home, C.HOME / folder / f"{s}.f64") for home, folder, seeds in ((C.HOME, "exact", C.draws()), (C.T55, "exact55", C.draws(C.RESULTS / "t55-games.csv"))) for s in seeds]
    C.in_turns([j for j in jobs if not j[2].exists()], solve, 12)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter("games")
    if not C.TABLE.exists():
        choose()
    prepare()
    print(pd.read_csv(C.TABLE, keep_default_na=False).drop(columns=["game"]).to_string(index=False), flush=True)
    exact()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {C.spent() / 60:.1f} core-minutes in all, {time.time() - C.BEGUN:.0f} s")
