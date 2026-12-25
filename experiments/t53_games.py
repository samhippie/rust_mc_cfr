"""Topic 53: is a game that is hard for a table also hard for a small network? The games

    python experiments/t53_games.py choose     part 2: 20 fresh games each of `signal`, `duel` and `leduc` -> results/t53-walk.csv (every game drawn, and why it was passed over),
                                               results/t53-games.csv (the 60), then UCF's error after 100 passes on them -> HOME/ucf.csv
    python experiments/t53_games.py seeds      part 3: the random list of `signal` seeds -> results/t53-seeds.csv; refuses if it is there
    python experiments/t53_games.py signs      part 3: walks down that list, runs the exact update and works out both signs -> results/t53-signs-walk.csv, results/t53-signs-games.csv

Plan and amendments: research_topics_6/53-hard-for-every-player.md in claude-scratch. All of this is done before any network or table has learned one of these games. Every call can be ended and repeated.

PART 2. Drawn by t25_curve.draw(FAMILY, random.Random("t53 FAMILY")), in the order of FAMILIES. A game is passed over for the first of these reasons that applies:
  held back       one of the games nobody may build (t45_games.RESERVED), or one of them with a change on top: not even built
  not new         its name is in one of the lab's result tables, or its tree's hash is that of a used game or of one drawn before
  not built       the lab's program can't make its tree
  size            not 300 to 20,000 nodes
  settled         plain CFR's last strategy after 5,000 full passes is at most 10^-12 of the payoff range
  no choice       a player never decides, or chance never moves
  can't be read   the learner's format can't hold it (t29_views.prepare): two places would look alike in the inputs, or the tree isn't that of the rules any more
  over the quota  drawn in the last batch, after the family's 20th game
PART 3. Fresh: 10,000 to 99,999 without every seed that could have been used (t52_games.taken, the lists of topics 51 and 52, and the folder of batch 6). The same reasons, but 80 to 1,200
infosets in place of the nodes. The others get an exact run (t53_learn.py), at most 150, until 12 count: habit factor at least 3 and the plain rule says no, or under 1.5 and it says yes.

It also holds what the other scripts of the topic need: folders, names, the count of core-seconds.
"""

import ctypes
import io
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import t45_games as G                                                       # first: sets how many runs at a time the lab's modules take

import numpy as np
import pandas as pd

ROOT, RESULTS, SCRATCH, TORCH = G.ROOT, G.RESULTS, Path("C:/Users/Sam/repos/claude-scratch"), G.TORCH      # SCRATCH is only read
DATA = G.HOME.parent
HOME = DATA / "t53"
BIN, LEARN = HOME / "bin", ROOT / "experiments/t53_learn.py"                # BIN: the trainer of commit c03aba3
LAB = BIN / "lab-2982ba6+t35.exe"                                          # topic 35's program, copied
WALK, TABLE = RESULTS / "t53-walk.csv", RESULTS / "t53-games.csv"
SEEDS, SIGNS, CHOSEN = RESULTS / "t53-seeds.csv", RESULTS / "t53-signs-walk.csv", RESULTS / "t53-signs-games.csv"
FAMILIES, QUOTA, NODES, BATCH = ("signal", "duel", "leduc"), 20, (300, 20_000), 12
LISTED, INFOSETS, WANTED, ENOUGH, EXACT = 2000, (80, 1200), 12, 8, 150      # part 3
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
MOST = 2 * 3600                                                             # core-seconds for parts 2 and 3
CORES = (20, 22)                                                            # logical processors, each on a core of its own
IDLE = 0x40


def pin(*cores):
    """This process and all it starts on these logical processors"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    assert k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(sum(1 << c for c in cores)))


class Meter(G.Meter):
    """Core-seconds of this process and everything it starts, in this topic's folder"""

    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def file_of(game):
    return re.sub(r"[^a-z0-9.]+", "_", game)                                # as t29_views.path


def json_of(game):
    return HOME / "games" / (file_of(game) + ".json")


def held(game):
    return any(game == h or game.startswith((h + ":", h + "+")) for h in G.RESERVED)


# ---------------------------------------------------------------- a game's looks


def look(name):
    """Hash, nodes, infosets, payoff range, and whether both players have a choice and chance moves at all; an error's text in place of the hash if it can't be built"""
    import t25_curve
    try:
        raw = t25_curve.t04.export(name)
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e)[:200])
    import hashlib
    nodes, ch, pr, pl = raw                                                 # the hash as in t25_curve.tree_id
    h = hashlib.sha256(np.array([x[:4] for x in nodes], np.int64).tobytes() + np.array([x[4] for x in nodes]).tobytes() + np.array(ch, np.int64).tobytes() + np.array(pr).tobytes()).hexdigest()
    ends = [x[4] for x in nodes if x[0] == 0]
    return dict(tree=h[:16], nodes=len(nodes), infosets=len({x[3] for x in nodes if x[0] >= 2}), range=float(max(ends) - min(ends)), choice={(1, True), (2, True), (3, True)} <= {(x[0], x[2] > 1) for x in nodes})


def lab_run(games, algo, steps):
    """`lab run` with full passes, one at a time: {game: last row}"""
    if not games:
        return {}
    p = subprocess.run([str(LAB), "run", "--games", ",".join(games), "--algos", algo, "--est", "full", "--steps", str(steps), "--jobs", "1"], check=True, capture_output=True, text=True, creationflags=IDLE)
    d = pd.read_csv(io.StringIO(p.stdout), comment="#").sort_values("steps").groupby("game").last()
    assert set(d.index) == set(games)
    return d.to_dict("index")


def read(name):
    """Writes the learner's file; returns the rules' line and why it can't be done (or '')"""
    import contextlib
    import t29_views
    t29_views.HOME = HOME                                                   # where it writes; its program keeps its place
    p = subprocess.run([t29_views.VIEWS, name], capture_output=True, text=True, creationflags=IDLE)
    rules = p.stdout.splitlines()[0][2:] if p.stdout.startswith("# ") else ""
    if p.returncode:
        text = [x for x in p.stderr.splitlines() if x.strip() and not x.startswith(("thread", "note"))]
        return rules, "can't be read: " + ("the tree isn't that of the rules" if "assertion" in " ".join(text) else " ".join(text)[:100])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            t29_views.prepare(name)
    except AssertionError as e:
        return rules, f"can't be read: {e}"
    return rules, ""


def known():
    """Hashes of used trees: tree -> game. Used signal, Leduc and duel games whose hash no file has are hashed here"""
    import t35_games
    tables = pd.concat([pd.read_csv(RESULTS / f"{f}.csv")[["game", "tree"]] for f in ("t17-games", "t25-games", "t35-games", "t45-games", "t51-games", "t51b-games", "t52-walk")]
                       + [pd.read_csv(DATA / f)[["game", "tree"]] for f in ("t45/used-trees.csv", "t45/walk.csv", "t51/used-trees.csv", "t51/v2/used-trees.csv", "t52/used-trees.csv")]).dropna()
    have = {h[:16]: g for g, h in zip(tables.game, tables.tree) if re.fullmatch(r"[0-9a-f]{16,}", h)}
    names, file = t35_games.used(), HOME / "used-trees.csv"
    d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
    todo = sorted(n for n in names if re.match(r"signal:|leduc|duel:", n) and n not in set(tables.game) | set(d.game) and not held(n) and "t53" not in n)
    if TABLE.exists() or WALK.exists():                                    # this topic's own games are no used ones
        mine = set(pd.read_csv(WALK).game)
        todo, names = [n for n in todo if n not in mine], names - mine
    if todo:
        looks = [look(n) for n in todo]
        d = pd.concat([d, pd.DataFrame([dict(game=n, nodes=x.get("nodes", 0), tree=x.get("tree", x.get("error"))) for n, x in zip(todo, looks)])])
        d.to_csv(file, index=False)
    ok = d[d.nodes > 0]
    print(f"{len(names)} names in the lab's tables, {len(have)} stored hashes, {len(ok)} used games hashed here, {len(d) - len(ok)} not built: {d[d.nodes == 0].game.tolist()[:5]}", flush=True)
    return names, have | dict(zip(ok.tree, ok.game))


def judge(batch, names, have, fits):
    """One row a game, with the first reason to pass it over; `fits` says whether the size is right. NAMES and HAVE grow"""
    rows = []
    for r in batch:
        n = r["game"]
        if held(n):
            rows.append(r | dict(dropped="held back"))
            continue
        if n in names:
            rows.append(r | dict(dropped="not new: the name"))
            continue
        names.add(n)
        x = look(n)
        if "error" in x:
            rows.append(r | dict(dropped="not built: " + x["error"]))
            continue
        r |= x | dict(dropped=f"not new: tree of {have[x['tree']]}" if x["tree"] in have else "" if fits(x) else "size")
        have.setdefault(x["tree"], n)
        rows.append(r)
    kind = lab_run([r["game"] for r in rows if not r["dropped"]], "cfr", 5000)
    for r in rows:
        if r["dropped"]:
            continue
        r["cfr_last"] = kind[r["game"]]["nash_conv_last"] / r["range"]
        if not r["cfr_last"] > 1e-12:
            r["dropped"] = "settled"
        elif not r["choice"]:
            r["dropped"] = "no choice"
        else:
            r["rules"], r["dropped"] = read(r["game"])
    return rows


# ---------------------------------------------------------------- part 2


def choose(meter):
    import t25_curve
    names, have = known()
    rows = []
    for family in FAMILIES:
        rng, mine, begun = random.Random(f"t53 {family}"), [], meter.seconds()
        while (count := sum(not r["dropped"] for r in mine)) < QUOTA:
            batch = [dict(family=family, place=len(mine) + k + 1, game=t25_curve.draw(family, rng)) for k in range(BATCH)]
            new = judge(batch, names, have, lambda x: NODES[0] <= x["nodes"] <= NODES[1])
            for r in new:
                if not r["dropped"]:
                    count += 1
                    if count > QUOTA:
                        r["dropped"] = "over the quota"
            mine += new
        rows += mine
        print(f"{family}: {len(mine)} drawn, {QUOTA} count, {meter.seconds() - begun:.0f} core-seconds", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(WALK, index=False)
    t = d[d.dropped == ""].drop(columns=["dropped", "choice", "error"], errors="ignore")
    t.insert(0, "number", range(1, len(t) + 1))
    t.to_csv(TABLE, index=False)


def ucf():
    """UCF, 100 full passes: its averaged policy's error over the payoff range"""
    d = pd.read_csv(TABLE)
    x = lab_run(d.game.tolist(), UCF, 100)
    assert all(100 <= v["steps"] <= 110 for v in x.values()), {v["steps"] for v in x.values()}       # a restart check counts as a step
    pd.DataFrame([dict(game=g, passes=x[g]["steps"], ucf=x[g]["nash_conv"] / r, ucf_last=x[g]["nash_conv_last"] / r) for g, r in zip(d.game, d.range)]).to_csv(HOME / "ucf.csv", index=False)


def summary(file, by):
    d = pd.read_csv(file, keep_default_na=False)
    why = d.dropped.str.replace(r"^(not new|not built|can't be read).*", r"\1", regex=True).replace("", "counts")
    print(d.assign(why=why).groupby([*by, "why"]).size().to_string() if by else why.value_counts().to_string())


# ---------------------------------------------------------------- part 3


def seeds():
    if SEEDS.exists():
        raise SystemExit("the list is there already")
    import t52_games
    out = t52_games.taken("signal") | set(pd.read_csv(RESULTS / "t52-seeds.csv").seed)
    for p in (SCRATCH / "research_topics_6").rglob("*"):
        if p.suffix in (".py", ".md", ".txt", ".csv", ".json"):
            out |= {int(x) for x in re.findall(r"signal[:_]seed[=_](\d+)", p.read_text(encoding="utf-8", errors="replace"))}
    free = [s for s in range(10_000, 100_000) if s not in out]
    pd.DataFrame(dict(place=range(1, LISTED + 1), seed=random.Random("t53 signs").sample(free, LISTED))).to_csv(SEEDS, index=False)
    print(f"{LISTED} seeds from {len(free)} of 90,000")


def signs(meter):
    """In list order, one game after the other: a look, then the exact update and both signs from a process that stays open"""
    names, have = known()
    d = pd.read_csv(WALK)
    names |= set(d.game)
    have |= dict(zip(d.tree.dropna(), d.game[d.tree.notna()]))
    env = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    (HOME / "exact").mkdir(exist_ok=True)
    p = subprocess.Popen([TORCH, "-B", "-W", "ignore", str(LEARN), "signs"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, creationflags=IDLE, env=env)
    rows, runs, count, todo = [], 0, 0, pd.read_csv(SEEDS).to_dict("records")
    while count < WANTED and runs < EXACT and len(rows) < len(todo):
        batch = [r | dict(game=f"signal:seed={r['seed']}") for r in todo[len(rows):len(rows) + BATCH]]
        for r in judge(batch, names, have, lambda x: INFOSETS[0] <= x["infosets"] <= INFOSETS[1]):
            if count == WANTED or runs == EXACT:                            # the rest of the batch is as if it hadn't been looked at
                break
            if not r["dropped"]:
                n = r["game"]
                card = {k: int(re.search(rf"\b{k}: (\d+)", r["rules"])[1]) for k in ("ranks", "rounds", "cap")}
                p.stdin.write(json.dumps(dict(path=str(json_of(n)), stem=str(HOME / "exact" / file_of(n)), **card)) + "\n")
                p.stdin.flush()
                r |= json.loads(p.stdout.readline())
                runs += 1
                r["rule"] = bool(r["wins"] > 0 and r["cap"] >= 2)
                sign = "yes" if r["factor"] >= 3 else "no" if r["factor"] < 1.5 else "between"
                r |= dict(sign=sign, chosen=(sign == "yes" and not r["rule"]) or (sign == "no" and r["rule"]))
                count += r["chosen"]
            rows.append(r)
        print(f"  {len(rows)} seeds, {runs} exact runs, {count} games where the signs disagree, {meter.seconds():.0f} core-seconds", flush=True)
    p.stdin.close()
    assert p.wait() == 0
    d = pd.DataFrame(rows)
    d.to_csv(SIGNS, index=False)
    d[d.chosen.eq(True)].drop(columns=["dropped", "choice", "error"], errors="ignore").to_csv(CHOSEN, index=False)


def signs_summary():
    summary(SIGNS, [])
    d = pd.read_csv(SIGNS)
    d = d[d.factor.notna()]
    print(pd.crosstab([d.rule], d.sign).to_string())
    c = pd.read_csv(CHOSEN)
    print(c[["place", "game", "nodes", "infosets", "ranks", "cap", "wins", "factor", "rule", "sign", "exact"]].to_string(index=False))
    print(f"{len(c)} games: " + ("part 3 goes on" if len(c) >= ENOUGH else f"fewer than {ENOUGH}, part 3 ends here"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("choose", "seeds", "signs"):
        sys.exit(__doc__)
    G.idle()
    pin(int(os.environ.get("T53_CORE", CORES[0])))
    meter = Meter(f"games {what}")
    if what == "choose":
        if not TABLE.exists():
            choose(meter)
        if not (HOME / "ucf.csv").exists():
            ucf()
        summary(WALK, ["family"])
    elif what == "seeds":
        seeds()
    else:
        if not CHOSEN.exists():
            signs(meter)
        signs_summary()
    meter.write()
    print(f"{meter.seconds():.0f} core-seconds now, {spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s")
