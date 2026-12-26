"""Topic 74, "What makes a shown card dear?": trees, runs, tables                     (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan, amendments and answer: research_topics_10/74-what-makes-a-shown-card-dear.md in claude-scratch.

    python experiments/t74_runs.py run WHERE       everything that is missing: the settled check, the sampled runs, UC, and the three tables
    python experiments/t74_runs.py play WHERE      exact play of the draws -> t74-play.csv (beside, and the plan's "could it have shown?")
    python experiments/t74_runs.py again WHERE     two draws once more, compared bit for bit but for the seconds
    python experiments/t74_runs.py spent           core-seconds so far
WHERE: `fresh` (draws 431 to 590, tables in results/; refuses until t74_tests.py has passed) or `FOLDER:FIRST-LAST` with used draws from 101 to 140, everything in HOME/FOLDER. Stopped at any point, start it again.

GAMES. Topic 44's chain of four stages (chain.py there: two hidden types a player, two moves at once a stage, choices seen, the end pays v between -1 and 1), with one of three equally likely cards shown to both after
stage 2. Five VERSIONS on one tree, which differ in the payoffs only:
    nothing         v
    turn-open       -v on the third card                 turn-hidden     -v on the second and third card if the types differ
    stakes-open     3v on the third card                 stakes-hidden   3v on the second and third card if the types differ
MEAN SIZE and ROOT MEAN SQUARE of a version: of its payoff under even play (all moves and cards equally likely). The verdict divides errors by the mean size; the tables hold them undivided.
RANGE: the largest less the smallest payoff in that version's own tree, as in all topics before. The same rule for the five versions of a draw; so `stakes-open`, whose errors are 5/3 of nothing's, has a range of 3 times
nothing's or a little less, and meets a bound in ranges at 1.8 times the error `nothing` has to reach.
SETTLED: plain CFR's last strategy after 3,000 full passes has a NashConv of at most 1e-12 of the range.
CONTROL: with full passes stakes-open's error is 5/3 of nothing's, up to rounding. It is looked at after 10 passes of every draw's settled check, and the runs stop if it is off by more than 1e-9 of itself.
SAMPLED: every move of the learning player, two seeds, read at the first traversal at or past a WORK of 30 (nodes visited over the tree's nodes) and at or past 10^7 nodes. The average strategy.
UC: passes until the better of the answer and the last strategy is at 1e-9 of the range (topic 71's reading, there 1e-11), read every 2% of the passes from pass 10 on; 10,000 at most, then `passes` stays empty.
"""

import json
import math
import subprocess
import sys
import tempfile
import time
from functools import lru_cache

sys.dont_write_bytecode = True
import t71_core as C

C.BUDGET["t74"] = 0.6 * 3600                                                # core-seconds, the pilot's and the tests' among them
C.use("t74")
C.LAB = C.OLD_LAB                                                           # topic 35's stored program; only called
C.CORE, C.LOCK = 20, C.DATA / "lock20"

import numpy as np

VERSIONS = ("nothing", "turn-open", "turn-hidden", "stakes-open", "stakes-hidden")
STAGES, AFTER, CARDS, NODES, PLACES = 4, 2, 3, 6_077, 980
FRESH, USED = range(431, 591), range(101, 141)
PASSES, SETTLED, CONTROL = 3_000, 1e-12, 1e-9
SEEDS, WORK, BIG = (1, 2), 30, 10_000_000
LIMIT, SOLVED = 10_000, 1e-9
PILOT = 0.09 * 3600                                                         # core-seconds spent before this script, by the coordinator's count
SOLVER = C.DATA / "t49/bin/t30_run-20261222.exe"                            # writes a solution out; only called, as in topics 51 and 71
SECONDS = dict(settled=3, sampled=5, uc=10, play=6)                         # a draw's, with room: what must fit before a quiet time


# ---------------------------------------------------------------- trees


@lru_cache
def shape(card=True):
    """The tree all versions of all draws share, in preorder, and what happened on the way to each end. A place is (player, own type, choices of both so far, the card if it has been shown)"""
    kind, info, kids, chances, ends, places = [], [], [], [], [], {}

    def add(k, place=None):
        kind.append(k)
        info.append(places.setdefault(place, len(places)) if place else 0xFFFFFFFF)
        kids.append([])
        chances.append(0.0)
        return len(kind) - 1

    def go(types, past, shown):
        if len(past) == STAGES:
            n = add(0)
            ends.append((n, *types, *(x for pair in past for x in pair), -1 if shown is None else shown))
            return n
        if card and shown is None and len(past) == AFTER:
            n = add(1)
            chances[n] = 1 / CARDS
            kids[n] = [go(types, past, c) for c in range(CARDS)]
            return n
        n = add(2, (0, types[0], past, shown))
        for a in (0, 1):
            m = add(3, (1, types[1], past, shown))                          # player 2 doesn't see a yet
            kids[n].append(m)
            kids[m] = [go(types, past + ((a, b),), shown) for b in (0, 1)]
        return n

    top = add(1)
    chances[top] = 1 / 4
    kids[top] = [go((t1, t2), (), None) for t1 in (0, 1) for t2 in (0, 1)]
    edges = np.array([len(x) for x in kids])
    e = np.array(ends)
    return dict(kind=np.array(kind), edges=edges, info=np.array(info), children=np.array([c for x in kids for c in x]), chance=np.repeat(chances, edges), player=np.array([p[0] for p in places]), places=list(places),
                at=e[:, 0], t1=e[:, 1], t2=e[:, 2], a=e[:, 3:-1:2], b=e[:, 4:-1:2], card=e[:, -1])


@lru_cache
def pilot():
    """Topic 44's chain.py: moves(draw), and the chain without a card"""
    old, tempfile.tempdir = tempfile.tempdir, str(C.HOME)                   # it makes a folder for temporary files when it is imported
    sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")
    import chain
    tempfile.tempdir = old
    return chain


def factor(version, s):
    hidden = (s["card"] > 0) & (s["t1"] != s["t2"])
    happens = {"nothing": np.zeros(len(s["at"]), bool), "open": s["card"] == 2, "hidden": hidden}[version.split("-")[-1]]
    return np.where(happens, -1.0 if version.startswith("turn") else 3.0, 1.0)


@lru_cache(8)
def base(draw):
    """v at every end"""
    r, s = pilot().moves(draw), shape()
    total = sum(r[s["t1"], s["t2"], s["a"][:, k], s["b"][:, k]] for k in range(STAGES))
    return np.array([math.erf(x) for x in total / (0.85 * math.sqrt(2 * STAGES))])


def payoffs(draw, version):
    return base(draw) * factor(version, shape())


def write_tree(path, draw, version):
    from t31_duel import save
    s = shape()
    value = np.zeros(len(s["kind"]))
    value[s["at"]] = payoffs(draw, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save(tmp, "chain", s["kind"], s["edges"], s["info"], value, s["children"], s["chance"], s["player"])
    tmp.replace(path)


# ---------------------------------------------------------------- where


class Where:
    def __init__(self, text):
        self.fresh = text == "fresh"
        if self.fresh:
            if not (C.HOME / "TESTED").exists():
                sys.exit("STOP: the tests haven't passed (t74_tests.py), so no fresh draw is touched")
            self.home, self.tables, self.draws = C.HOME, C.RESULTS, FRESH
        else:
            folder, draws = text.split(":")
            a, b = map(int, draws.split("-"))
            assert folder.isalnum() and folder not in ("runs", "trees") and a <= b and a in USED and b in USED, text
            self.home = self.tables = C.HOME / folder
            self.draws = range(a, b + 1)

    def tree(self, draw, version):
        assert draw in self.draws
        p = self.home / "trees" / f"chain-{draw}-{STAGES}-card-{version}.tree"
        if not p.exists():
            write_tree(p, draw, version)
        return p

    def games(self, draw):
        return ",".join(f"file:{self.tree(draw, v).as_posix()}" for v in VERSIONS)

    def raw(self, draw, what):
        return self.home / "runs" / f"{draw}_{what}.csv"

    def rows(self, draw, what):
        """{version: rows}"""
        out = {v: [] for v in VERSIONS}
        for r in C.rows_of(self.raw(draw, what)):
            v = r["game"].split("-card-")[1].removesuffix(".tree")
            assert f"chain-{draw}-{STAGES}-card-" in r["game"]
            out[v].append(r)
        return out


def span(draw, version):
    v = payoffs(draw, version)
    return float(v.max() - v.min())


# ---------------------------------------------------------------- runs


def settled(w, draw):
    C.write(w.raw(draw, "settled"), C.program("run", "--games", w.games(draw), "--algos", "cfr", "--est", "full", "--steps", PASSES, "--first", PASSES, "--at", "10,30", "--points", 1, "--jobs", 1).replace("\r\n", "\n"))
    control(w, draw)


def control(w, draw):
    """How far stakes-open's error is from 5/3 of nothing's after 10 and 30 passes, as a share of itself. Off at 10: stop"""
    rows = w.rows(draw, "settled")
    x, y = ({int(r["steps"]): float(r["nash_conv"]) for r in rows[v]} for v in ("stakes-open", "nothing"))
    off = [abs(x[k] / (5 / 3 * y[k]) - 1) for k in (10, 30)]
    if off[0] > CONTROL:
        sys.exit(f"STOP: draw {draw}, stakes-open's error after 10 passes is {x[10] / y[10]:.12f} of nothing's, not 5/3")
    return off


def sampled(w, draw):
    C.write(w.raw(draw, "sampled"), C.program("run", "--games", w.games(draw), "--algos", C.RULE, "--est", C.SAMPLED["every"], "--batch", C.BATCH, "--seeds", ",".join(map(str, SEEDS)), "--touches", BIG, "--first", BIG,
                                              "--at", WORK * NODES, "--points", 1, "--jobs", 1).replace("\r\n", "\n"))


def uc(w, draw):
    out = ""
    for v in VERSIONS:                                                      # one call each, as --stop is in payoffs and the ranges differ
        text = C.program("run", "--games", f"file:{w.tree(draw, v).as_posix()}", "--algos", C.UC, "--est", "full", "--steps", LIMIT, "--first", 10, "--points", 117, "--stop", repr(SOLVED * span(draw, v)), "--jobs", 1)
        lines = text.replace("\r\n", "\n").splitlines(keepends=True)
        out += "".join(lines if not out else lines[1:])
    C.write(w.raw(draw, "uc"), out)


def run(w):
    for d in w.draws:                                                       # a draw that stopped the runs stops them again
        if w.raw(d, "settled").exists():
            control(w, d)
    for what, do in (("settled", settled), ("sampled", sampled), ("uc", uc)):
        print(what, flush=True)
        todo = [d for d in w.draws if not w.raw(d, what).exists()]
        C.turns(todo, lambda d: do(w, d), SECONDS[what])                    # looks at the quiet times before each draw
    tables(w)


def tables(w):
    """From the raw files alone, so a run that was stopped and begun again can neither double nor lose a row"""
    s, games, readings, solved, off = shape(), [], [], [], []
    for d in w.draws:
        off.append(control(w, d))
        a, b, c = (w.rows(d, x) for x in ("settled", "sampled", "uc"))
        for v in VERSIONS:
            p, range_ = payoffs(d, v), span(d, v)
            end = [r for r in a[v] if int(r["steps"]) == PASSES]
            assert len(a[v]) == 3 and len(end) == 1 and int(end[0]["touches"]) == 2 * PASSES * NODES
            last = float(end[0]["nash_conv_last"])
            games.append(dict(draw=d, version=v, nodes=len(s["kind"]), places=len(s["places"]), mean_size=float(np.abs(p).mean()), rms=float(np.sqrt((p ** 2).mean())), range=range_, settled=int(last <= SETTLED * range_), cfr_last=last))
            assert len(b[v]) == 2 * len(SEEDS)
            for seed in SEEDS:
                own = sorted((r for r in b[v] if int(r["seed"]) == seed), key=lambda r: int(r["touches"]))
                for name, target, r in zip(("work30", "n1e7"), (WORK * NODES, BIG), own, strict=True):
                    t = int(r["touches"])
                    assert target <= t < target + 200, (d, v, seed, name, t)
                    readings.append(dict(draw=d, version=v, seed=seed, budget=name, touches=t, work=t / NODES, nash_conv=float(r["nash_conv"])))
            x = sorted({(int(r["steps"]), min(float(r["nash_conv"]), float(r["nash_conv_last"]))) for r in c[v]})
            assert len({k for k, _ in x}) == len(x)
            first = next((k for k, e in x if e <= SOLVED * range_), "")
            assert first == x[-1][0] or (first == "" and x[-1][0] >= LIMIT), (d, v, first, x[-1])
            solved.append(dict(draw=d, version=v, passes=first, nash_conv_end=x[-1][1]))
    C.table(w.tables / "t74-games.csv", games)
    C.table(w.tables / "t74-readings.csv", readings)
    C.table(w.tables / "t74-uc.csv", solved)
    print(f"{len(w.draws)} draws, {len(games)} games, {len(readings)} readings, {len(solved)} runs of UC. The control is off 5/3 by at most {max(o[0] for o in off):.1e} after 10 passes, {max(o[1] for o in off):.1e} after 30")


def again(w):
    keep = lambda text: [{k: v for k, v in r.items() if k != "seconds"} for r in text]      # noqa: E731
    twin = Where.__new__(Where)
    twin.__dict__ = dict(w.__dict__, home=C.HOME / "again" / w.home.name)
    twin.tree = w.tree
    for d in (w.draws[0], w.draws[-1]):
        for what, do in (("settled", settled), ("sampled", sampled), ("uc", uc)):
            with C.lock(SECONDS[what]):
                do(twin, d)
            same = keep(C.rows_of(twin.raw(d, what))) == keep(C.rows_of(w.raw(d, what)))
            print(f"  draw {d} {what}: {'the same bit for bit' if same else 'NOT THE SAME'}")


# ---------------------------------------------------------------- exact play and what a decision is worth (beside)


@lru_cache
def flow():
    """Edges by depth, for passes over the tree in numpy"""
    s = shape()
    parent = np.repeat(np.arange(len(s["kind"])), s["edges"])
    slot = np.where(s["kind"][parent] >= 2, 2 * s["info"][parent] + np.arange(len(parent)) - np.repeat(np.cumsum(s["edges"]) - s["edges"], s["edges"]), -1)
    depth = np.zeros(len(s["kind"]), int)
    for p, c in zip(parent, s["children"]):
        depth[c] = depth[p] + 1
    return parent, s["children"], slot, [np.flatnonzero(depth[parent] == k) for k in range(depth.max())]


def visits(x):
    """How often a place is reached if both play x (by slot: 2 * place + move)"""
    s, (parent, child, slot, levels) = shape(), flow()
    p = np.where(slot >= 0, x[slot], s["chance"])
    r = np.zeros(len(s["kind"]))
    r[0] = 1
    for e in levels:
        r[child[e]] = r[parent[e]] * p[e]
    at = np.flatnonzero(s["kind"] >= 2)
    return np.bincount(s["info"][at], r[at], minlength=len(s["places"]))


def worth(draw, version):
    """How far apart the mean payoffs of a place's two moves are when all else is played evenly, over the mean size: the mean over places before the card and after it"""
    s, (parent, child, slot, levels) = shape(), flow()
    v = np.zeros(len(s["kind"]))
    pay = payoffs(draw, version)
    v[s["at"]] = pay
    p = np.where(slot >= 0, 0.5, s["chance"])
    for e in reversed(levels):
        np.add.at(v, parent[e], p[e] * v[child[e]])
    r = visits(np.full(2 * len(s["places"]), 0.5))
    e = slot >= 0
    mean = np.bincount(slot[e], v[child[e]], minlength=2 * len(s["places"])) / np.repeat(np.bincount(s["info"][s["kind"] >= 2], minlength=len(s["places"])), 2)      # a place's nodes are equally likely
    gap = np.abs(mean[0::2] - mean[1::2]) / np.abs(pay).mean()
    before = np.array([q[3] is None for q in s["places"]])
    return float((gap * r)[before].sum() / r[before].sum()), float((gap * r)[~before].sum() / r[~before].sum())


def play(w):
    """Exact play by UC, the better of its answer and its last strategy at 1e-12 of the range or after 20,000 passes. A game can have several; this is one of them"""
    def solve(draw):
        x = {}
        with tempfile.TemporaryDirectory(dir=C.HOME) as d:
            for v in VERSIONS:
                subprocess.run([str(SOLVER), f"file:{w.tree(draw, v).as_posix()}", C.UC, "0", "20000", "1e-12", "-", "1", f"{d}/x"], check=True, capture_output=True, creationflags=C.IDLE)
                r, m = C.rows_of(f"{d}/x.csv")[-1], int(open(f"{d}/x.info").read().split()[1])
                a, b = float(r["nash_conv"]), float(r["nash_conv_last"])
                f = np.fromfile(f"{d}/x.bin")
                assert m == 2 * PLACES
                x[v] = dict(error=min(a, b), passes=int(r["iteration"]), play=[float(q) for q in (f[-2 * m:-m] if a <= b else f[-m:])])
        C.write(w.home / "plays" / f"{draw}.json", json.dumps(x))
    C.turns([d for d in w.draws if not (w.home / "plays" / f"{d}.json").exists()], solve, SECONDS["play"])
    after, rows = np.array([q[3] is not None for q in shape()["places"]]), []
    for d in w.draws:
        x = json.loads((w.home / "plays" / f"{d}.json").read_text())
        plain = np.array(x["nothing"]["play"])
        for v in VERSIONS:
            y = np.array(x[v]["play"])
            n, k = visits(y), visits(plain)
            apart = np.abs(y - plain).reshape(-1, 2).sum(1) / 2
            most = y.reshape(-1, 2).max(1)
            one, two = worth(d, v)
            rows.append(dict(draw=d, version=v, error=x[v]["error"], differs_after=float((apart * (n + k))[after].sum() / (n + k)[after].sum()), mixed_before=float(n[~after & (most < .98)].sum() / n[~after].sum()),
                             mixed_after=float(n[after & (most < .98)].sum() / n[after].sum()), worth_before=one, worth_after=two))
    C.table(w.tables / "t74-play.csv", rows)
    print(f"{len(rows)} games; largest error of an exact play {max(r['error'] for r in rows):.1e}")


# ----------------------------------------------------------------


def begin(what):
    if not (C.HOME / "cpu.jsonl").exists():
        C.write(C.HOME / "cpu.jsonl", json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), what="the coordinator's pilot, by its own count", cpu=PILOT)) + "\n")
    C.begin(what)


if __name__ == "__main__":
    stages = dict(run=run, play=play, again=again)
    if sys.argv[1:] == ["spent"]:
        sys.exit(print(f"{C.spent():.0f} of {C.MOST:.0f} core-seconds"))
    if len(sys.argv) != 3 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    where = Where(sys.argv[2])
    begin(" ".join(sys.argv[1:]))
    stages[sys.argv[1]](where)
