"""Topic 56: if one training recipe beats another on some games, how often does it do so on the next game? The eight games

    python experiments/t56_games.py          -> results/t56-walk.csv (every game drawn, and why it was passed over), results/t56-games.csv (the eight)

Plan and amendments: research_topics_6/56-how-many-games-for-a-verdict.md in claude-scratch. All of this is done before a network has learned one of these games. Can be ended and repeated.

Drawn one after the other by t25_curve.draw(FAMILY, random.Random("t56 FAMILY")), `duel` first, until four of each family count. A game is passed over for the first of these reasons that applies:
  held back       one of the games nobody may build (t45_games.RESERVED), or one of them with a change on top: not even built
  not new         its name is in one of the lab's result tables, or was drawn here before
  not built       the lab's program can't make its tree
  size            not 10,000 to 20,000 nodes
  not new         its tree's hash is a stored one or that of a game drawn here before
  settled         plain CFR's last strategy after 5,000 full passes is at most 10^-12 of the payoff range
  not new: twin   a stored game of the family has as many nodes and the same last error of plain CFR (to 1e-5 of it); this finds games that are the same but numbered in another way
  not new: rules  `signal` only: a stored game has the same rules and the same table of payoffs, whatever change either of them has on top
  no choice       a player never decides, or chance never moves
  can't be read   the learner's format can't hold it (t29_views.prepare)
  wins by calling `signal` only: there is a place where every game that ends right after the call pays the caller more than 0, and the call can't lead on (`nuts` in t51_folds.py)
Stored games: every game named in a result table (topics 53 and 55 included) and every hash in them or in the topics' lists of used trees; games named there without a hash are hashed here.

It also holds what the other scripts of the topic need: folders, names, the count of core-seconds.
"""

import contextlib
import ctypes
import hashlib
import io
import json
import math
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

ROOT, RESULTS, TORCH, DATA = G.ROOT, G.RESULTS, G.TORCH, G.HOME.parent
HOME = DATA / "t56"
BIN = HOME / "bin"                                                         # pinned: the trainer's files, and topic 35's program
LAB = BIN / "lab-2982ba6+t35.exe"
WALK, TABLE = RESULTS / "t56-walk.csv", RESULTS / "t56-games.csv"
FAMILIES, QUOTA, NODES = ("duel", "signal"), 4, (10_000, 20_000)
MOST = 2.5 * 3600                                                           # core-seconds for step 1
IDLE = 0x40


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


def json_of(game):
    return HOME / "games" / (re.sub(r"[^a-z0-9.]+", "_", game) + ".json")   # as t29_views.path


def games():
    """The eight in their order"""
    d = pd.read_csv(TABLE)
    assert len(d) == QUOTA * len(FAMILIES)
    return d.game.tolist()


def held(game):
    return any(game == h or game.startswith((h + ":", h + "+")) for h in G.RESERVED)


# ---------------------------------------------------------------- stored games


def look(name):
    """Hash, nodes, infosets, payoff range, whether both players have a choice and chance moves at all; an error's text in place of these if it can't be built"""
    import t25_curve
    try:
        raw = t25_curve.t04.export(name)
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e)[:200])
    nodes, ch, pr, pl = raw                                                 # the hash as in t25_curve.tree_id
    h = hashlib.sha256(np.array([x[:4] for x in nodes], np.int64).tobytes() + np.array([x[4] for x in nodes]).tobytes() + np.array(ch, np.int64).tobytes() + np.array(pr).tobytes()).hexdigest()
    ends = [x[4] for x in nodes if x[0] == 0]
    return dict(tree=h[:16], nodes=len(nodes), infosets=len({x[3] for x in nodes if x[0] >= 2}), range=float(max(ends) - min(ends)), choice={(1, True), (2, True), (3, True)} <= {(x[0], x[2] > 1) for x in nodes})


def rules_of(name):
    """The first line of the program that writes a game's places: its rules, with the table's number"""
    import t29_views
    p = subprocess.Popen([t29_views.VIEWS, name], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, creationflags=IDLE)
    line = p.stdout.readline()
    p.stdout.close()
    p.kill()
    p.wait()
    return line.strip().removeprefix("# ")


def key(line):
    """The rules of a `signal` game that matter, and its table. The suits don't if cards are dealt independently; a bet for each round, the last one again if the list is short (twins2.py)"""
    get = lambda k, p: re.search(rf"\b{k}: {p}", line)[1]
    apart, rounds, bets = get("independent", r"(\w+)") == "true", int(get("rounds", r"(\d+)")), [int(x) for x in get("bets", r"\[(.*?)\]").split(",")]
    return (int(get("ranks", r"(\d+)")), "any" if apart else int(get("suits", r"(\d+)")), rounds, tuple((bets * rounds)[:rounds]), int(get("cap", r"(\d+)")), int(get("ante", r"(\d+)")), apart, get("hints", r"(\[.*?\])"),
            get("table", r"(None|Some\(\d+\))"))


class Stored:
    def __init__(self):
        import t35_games
        self.hash, self.nodes, self.last = {}, {}, {}
        for p in [*RESULTS.glob("*.csv"), *RESULTS.glob("*.csv.gz"), *DATA.glob("*/used-trees.csv"), *DATA.glob("*/v2/used-trees.csv"), G.HOME / "walk.csv"]:
            if p in (WALK, TABLE) or HOME in p.parents:
                continue
            there = set(pd.read_csv(p, nrows=0, comment="#").columns)
            use = [c for c in ("game", "nodes", "tree", "cfr_last", "range") if c in there] + ["last"] * (p.name in ("t17-games.csv", "t35-games.csv"))
            if "game" not in use or len(use) == 1:
                continue
            d = pd.read_csv(p, usecols=use, comment="#", dtype={"game": str, "tree": str}).dropna(subset=["game"])
            if "tree" in use:
                x = d[d.tree.fillna("").str.fullmatch(r"[0-9a-f]{16,}")]
                self.hash |= {h[:16]: g for g, h in zip(x.game, x.tree)}
            if "nodes" in use:
                self.nodes |= {g: int(n) for g, n in zip(d.game, pd.to_numeric(d.nodes, errors="coerce")) if n > 0}
            if "last" in use or "cfr_last" in use and "tree" in use:        # the tables of games: over the payoff range
                self.last |= {g: float(x) for g, x in zip(d.game, d["last" if "last" in use else "cfr_last"]) if x == x}
        self.names = t35_games.used() | set(self.hash.values())
        file, hashed = HOME / "used-trees.csv", set(self.hash.values())
        d = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["game", "nodes", "tree"])
        todo = sorted(n for n in self.names if n.startswith(tuple(f + ":" for f in FAMILIES)) and n not in hashed | set(d.game) and not held(n))
        looks = [look(n) for n in todo]
        d = pd.concat([d, pd.DataFrame([dict(game=n, nodes=x.get("nodes", 0), tree=x.get("tree", x.get("error"))) for n, x in zip(todo, looks)])]) if todo else d
        d.to_csv(file, index=False)
        ok = d[d.nodes > 0]
        self.hash |= dict(zip(ok.tree, ok.game))
        self.nodes |= dict(zip(ok.game, ok.nodes.astype(int)))
        bases = sorted({n.split("+")[0] for n in self.names if n.startswith("signal:") and not held(n)})
        file = HOME / "used-rules.json"
        rules = json.loads(file.read_text()) if file.exists() else {}
        rules |= {n: rules_of(n) for n in bases if n not in rules}
        file.write_text(json.dumps(rules, indent=0))
        self.rules = {}
        for n, line in rules.items():
            if line:
                self.rules.setdefault(key(line), n)
        mine = [n for n in self.names if n.startswith(tuple(f + ":" for f in FAMILIES))]
        print(f"{len(self.names)} names in the lab's tables, {len(mine)} of the two families, {sum(n in self.nodes for n in mine)} of these with their nodes; {len(self.hash)} hashes, {len(todo)} games hashed now, "
              f"{int((d.nodes == 0).sum())} couldn't be built; rules of {len(bases)} `signal` games, {sum(not x for x in rules.values())} not to be had", flush=True)

    def twins(self, family, nodes, last):
        """Stored games of the family with as many nodes and the same last error; a missing last error is worked out"""
        same = [n for n, k in self.nodes.items() if k == nodes and n.startswith(family + ":") and not held(n)]
        file = HOME / "used-last.json"
        more = json.loads(file.read_text()) if file.exists() else {}
        if todo := [n for n in same if n not in self.last and n not in more]:
            more |= last_errors(todo)
            file.write_text(json.dumps(more, indent=0))
        known = more | self.last
        return [n for n in same if math.isclose(known[n], last, rel_tol=1e-5)], len(same), len(todo)


def last_errors(names):
    """Plain CFR's last strategy after 5,000 full passes, NashConv over the payoff range"""
    p = subprocess.run([str(LAB), "run", "--games", ",".join(names), "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", "1"], check=True, capture_output=True, text=True, creationflags=IDLE)
    d = pd.read_csv(io.StringIO(p.stdout), comment="#").sort_values("steps").groupby("game").last()
    assert set(d.index) == set(names)
    return {n: float(d.nash_conv_last[n] / look(n)["range"]) for n in names}


# ---------------------------------------------------------------- one candidate


def read(name):
    """Writes the learner's file; why it can't be done, or ''"""
    import t29_views
    t29_views.HOME = HOME                                                   # where it writes; its program keeps its place
    p = subprocess.run([t29_views.VIEWS, name], capture_output=True, text=True, creationflags=IDLE)
    if p.returncode:
        text = " ".join(x for x in p.stderr.splitlines() if x.strip() and not x.startswith(("thread", "note")))
        return "can't be read: " + ("the tree isn't that of the rules" if "assertion" in text else text[:100])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            t29_views.prepare(name)
    except AssertionError as e:
        return f"can't be read: {e}"
    return ""


def sure_calls(path):
    """Places where every game that ends right after the call pays the caller more than 0, and the call can't lead to another decision of the caller"""
    g = json.loads(Path(path).read_text())
    A, least, on = g["actions"], {}, set(g["before"])
    for own, v in zip(g["own"], g["value"]):
        for p in (0, 1):
            if own[p]:
                least[own[p][-1]] = min(least.get(own[p][-1], math.inf), v if p == 0 else -v)
    return sum(0 in g["legal"][i] and i * A + 1 not in on and 0 < least.get(i * A + 1, -1) < math.inf for i in range(len(g["player"])))


def judge(r, stored):
    n, family = r["game"], r["family"]
    if held(n):
        return r | dict(dropped="held back")
    if n in stored.names:
        return r | dict(dropped="not new: the name")
    stored.names.add(n)
    x = look(n)
    if "error" in x:
        return r | dict(dropped="not built: " + x["error"])
    r |= x
    if not NODES[0] <= x["nodes"] <= NODES[1]:
        return r | dict(dropped="size")
    if x["tree"] in stored.hash:
        return r | dict(dropped=f"not new: tree of {stored.hash[x['tree']]}")
    stored.hash[x["tree"]] = n
    r["rules"] = rules_of(n)
    r["cfr_last"] = last_errors([n])[n]
    if not r["cfr_last"] > 1e-12:
        return r | dict(dropped="settled")
    twins, r["same_nodes"], r["worked_out"] = stored.twins(family, x["nodes"], r["cfr_last"])
    stored.nodes[n], stored.last[n] = x["nodes"], r["cfr_last"]
    if twins:
        return r | dict(dropped=f"not new: twin of {twins[0]}")
    if family == "signal":
        k = key(r["rules"])
        if k in stored.rules:
            return r | dict(dropped=f"not new: rules and table of {stored.rules[k]}")
        stored.rules[k] = n
    if not x["choice"]:
        return r | dict(dropped="no choice")
    if why := read(n):
        return r | dict(dropped=why)
    if family == "signal":
        r["wins_by_calling"] = sure_calls(json_of(n))
        if r["wins_by_calling"]:
            return r | dict(dropped="wins by calling")
    return r | dict(dropped="")


def choose(meter):
    import t25_curve
    stored, rows = Stored(), []
    print(f"  {meter.seconds():.0f} core-seconds", flush=True)
    for family in FAMILIES:
        rng, mine = random.Random(f"t56 {family}"), []
        while sum(not r["dropped"] for r in mine) < QUOTA:
            mine.append(judge(dict(family=family, place=len(mine) + 1, game=t25_curve.draw(family, rng)), stored))
            assert len(mine) < 3000
        rows += mine
        print(f"{family}: {len(mine)} drawn, {meter.seconds():.0f} core-seconds", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(WALK, index=False)
    t = d[d.dropped == ""].drop(columns=["dropped", "choice", "error"], errors="ignore")
    t.insert(0, "number", range(1, len(t) + 1))
    t.to_csv(TABLE, index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    G.idle()
    pin(int(os.environ.get("T56_CORES", "22").split(",")[0]))
    m = Meter("games")
    if not TABLE.exists():
        choose(m)
    d = pd.read_csv(WALK, keep_default_na=False)
    why = d.dropped.str.replace(r"^(not new: \w+|not built|can't be read).*", r"\1", regex=True).replace("", "counts")
    print(d.assign(why=why).groupby(["family", "why"], sort=False).size().to_string())
    print(pd.read_csv(TABLE).drop(columns=["rules", "tree"]).to_string(index=False))
    m.write()
    print(f"{m.seconds():.0f} core-seconds now, {spent() / 60:.1f} core-minutes in all, {time.time() - G.BEGUN:.0f} s")
