"""The common pool of theory batch 1: 520 fresh games, their exact solutions and seven standard rules.

The rules by which it was drawn, and what came out: topics/theory/batch-01/POOL.md. Tests: th_pool_tests.py.

    import th_pool as P                               # ~/.venvs/cfr-lab
    P.table()                                         # a row for each tree: id, family, name, nodes, half, ... (COLUMNS)
    game, s = P.load("duel-017")                      # the toolkit's Game, and its Solution with the largest support
    P.runs("look")                                    # id, rule, pass, spent, average, last (RUNS)
    P.run(["duel-017"], {"mine": "pcfr+/guess:cur:1:0.7"}, 1000)        # any rule of the lab's program, the same columns
    P.noisy("duel-017", 0.01, 921_000)                # name of the same tree with normal noise on every payoff
    P.fresh("duel-017", 921_000)                      # name of the same tree with independent normal payoffs
    P.forced(game, s)                                 # each choice that mixes: how large its smallest share can be

    python th_pool.py names                           # draws the names: results/th-pool-draws.csv and results/th-pool.csv
    python th_pool.py solve                           # solutions: HOME/solutions.jsonl, results/th-pool-table.csv.gz
    python th_pool.py run look                        # the seven rules: HOME/runs-look.jsonl. After the opening: test, large

Each of the three goes on where it was stopped, does nothing if it is done, and ends at once if the same one is running. All of
them take longer than ten seconds, so call them through th_slot.py.

THE TEST HALF IS CLOSED until the coordinator has written topics/theory/batch-01/OPEN.md. Until then nobody runs a rule, whichever
and however short, on a tree whose half is `test` or `large`, nor on a changed version of one (noisy, fresh, ...). `run` here
refuses it. Doing it by hand, with th_games.run or the lab's program, is forbidden just the same. Allowed for all trees: `load`,
exact solutions, traits, linear programs.

NOISE. Give each tree a seed of its own, from 921,000 on: the lab's noise depends on the seed and the number of the end in the
tree only, so two trees with one seed get the same numbers. The size of noise in the lab's names is in payoffs, `share` here is
a part of the tree's own payoff range. Fresh payoffs are standard normal, so their range is about 6 to 8.

COLUMNS of `table`. Payoffs are shares of the tree's payoff range. "Here" is at the places (information sets) that perfect play
reaches: those that the solution of `load` reaches, and it reaches every place that some solution reaches. Columns that end in 0
and 1 are those of the two players. (*): if a player is free here, other solutions have other values.
    id, family, name, nodes, half     half: look, test or large
    tree, base            hash of the tree without its name; the name without its changes. Bands for dice and Goofspiel go over base
    places, sequences     both players' together, without the empty sequences
    range                 the largest payoff less the smallest, in payoffs
    reached               number of places that perfect play reaches
    mixes                 number of those at which the solution uses two moves or more
    rotations             number of couplings that aren't 0 (th_games.couplings)
    strongest, weakest    the largest and the smallest of them (*). Regret sums aren't in them
    spread                strongest / weakest (*)
    free_path0, 1         in how many independent directions the player's play can move here and still solve the game
    free_all0, 1          the same with the places that only the player's own plan gets to: Solution.free
    least_loss            the smallest loss of an unused move here, times the chance that luck and the other get there (*)
    least_share           the smallest share of a used move here, at its place (*)
    least_forced          the smallest share that no solution can avoid: the least number of `forced`
    nash_conv             the solution's error: what both players together could still win
    marked                empty (NaN), or what is wrong with the solution: an error above 1e-12, moves not told used or losing
    used_twin             TRAP: a used game that is this tree with the cards renamed (th_pool_twins.py). Such a tree isn't fresh
    pool_twins            ids of other trees of the pool that are. NaN in both: no twin

RUNS. `average` and `last` are the errors (NashConv: both players' gains together) of the average strategy and of the one that the
next pass would play, as shares of the payoff range of the tree that was run. The program works them out with 32 digits. So they go
down to where the run's own rounding ends, about 1e-17, and may lie a hair below 0. `pass`: the pass at which the program was asked
to look, the same for all rules. `spent`: the passes done by then. A rule with restarts looks at several points at once, which
counts as passes, so it may be a few further. Its `average` is the better one of its average and its last restart point. The rules,
as the lab's program calls them (wiki/how-to-run.md):
    CFR+                  plus
    linear CFR            linear
    DCFR                  dcfr
    PCFR+                 pcfr+
    half prediction       pdcfr+/guess:cur:1:0.5
    RSHALF                pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse
    UC                    pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse
"""

import contextlib
import gzip
import hashlib
import io
import json
import math
import msvcrt
import random
import struct
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import th_games as G
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
HOME = Path("F:/claude-hdd-scratch/theory/pool")
OPEN = HERE.parents[2] / "topics" / "theory" / "batch-01" / "OPEN.md"          # the coordinator writes it, nobody else

SEEDS = 910_000                                                  # added to every seed in a name
FAMILIES = {"signal": (120, 14), "duel": (120, 13), "leduc": (120, 13), "liars-dice": (60, 0), "goofspiel": (60, 0)}
SMALL, LARGE = (100, 5000), (5000, 20000)                        # nodes. FAMILIES: how many trees of each size
LISTS = {4: ["t04-games.csv.gz"], 17: ["t17-games.csv"], 25: ["t25-games.csv"], 34: ["t34-kinds.csv", "t34-shares.csv"],
         35: ["t35-games.csv"]}                                  # topic: its lists of games, whose trees aren't fresh

RESTARTS = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {"CFR+": "plus", "linear CFR": "linear", "DCFR": "dcfr", "PCFR+": "pcfr+", "half prediction": "pdcfr+/guess:cur:1:0.5",
         "RSHALF": "pdcfr+/guess:cur:1:0.5" + RESTARTS, "UC": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100" + RESTARTS}
PASSES, POINTS = 10_000, 25                                      # of the standard runs; POINTS a decade
ERROR = 1e-12                                                    # a solution's error, over the range, above which it is marked


# ------------------------------------------------------------------------------------------------ files


class Lines(dict):
    """{key: row}, kept in a file with one line for each row. A line that was cut off by a stop is dropped and done again"""

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        for line in self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []:
            with contextlib.suppress(ValueError):
                key, row = json.loads(line)
                self[key] = row

    def add(self, key, row):
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n" + json.dumps([key, row]))               # numbers in full: they come back bit for bit
        self[key] = row


@contextlib.contextmanager
def alone(what):
    """Ends the program if the same work is going on already"""
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / f"{what}.lock", "a") as f:
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit(f"`{what}` is running already")
        yield


def write(path, rows):
    """A table, with the same bytes for the same rows. One that is there already never changes: the pool is fixed"""
    data = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode()
    data = gzip.compress(data, mtime=0) if path.suffix == ".gz" else data
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f"{path} would change. It is kept as it is, and what differs has to be found first")
        return
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


# ------------------------------------------------------------------------------------------------ names


def draw(family, rng):
    """The next name of a family: t25_curve.draw, from which topics 17, 25 and 35 took theirs, with SEEDS added to every seed.
    Every choice below is drawn each time, also those that aren't used. So nothing here may be put in another order"""
    seed = lambda: SEEDS + rng.randint(1000, 9999)

    def change():
        kind, s = rng.choice(["reveal", "mistake", "noise", "skew", "dup", "drop", "depth"]), seed()
        return {"reveal": f"reveal:{rng.choice([0.1, 0.3, 0.5, 0.7])}",
                "mistake": f"mistake:{rng.choice([15, 30, 100])}:{rng.choice([0.25, 0.5, 1])}:{s}",
                "noise": f"noise:{rng.choice([0.03, 0.1, 0.3])}:{s}",
                "skew": f"skew:{rng.choice([0.5, 1, 2])}:{s}",
                "dup": f"dup:{rng.choice([1, 2])}:{rng.choice([0.25, 0.5])}:{s}",
                "drop": f"drop:{rng.choice([0.25, 0.5])}:{s}",
                "depth": f"depth:{rng.choice([3, 4, 5, 6])}"}[kind]

    changes = rng.choice([1, 1, 2])
    if family in ("signal", "duel"):                             # made at random as they are: three of four stay unchanged
        base, changes = f"{family}:seed={seed()}", rng.choice([0, 0, 0, 1])
    elif family == "leduc":
        base = "leduc" + rng.choice(["", ":cap=1", ":rounds=1", ":bets=2-2", ":suits=3:cap=1", f":table={seed()}",
                                     ":ranks=4:cap=1", ":bets=1-3"])
    elif family == "goofspiel":
        base = rng.choice(["goofspiel:3", "goofspiel:4"])
        base += rng.choice([":info=winners", ":order=random", ":payoff=points", ":info=winners:payoff=points", ""])
    elif family == "liars-dice":
        base = "liars-dice:" + rng.choice(["sides=2:dice=1-1", "sides=3:dice=1-1", "sides=2:dice=1-2", "sides=4:dice=1-1"])
        base += rng.choice([":wild=0", ":wild=1"])
    return base + "".join("+" + change() for _ in range(changes))


def stream(k, family):
    """The random numbers for the names of a family, the k-th in FAMILIES"""
    return random.Random(SEEDS + k)


def tree_id(path):
    """What a tree file holds: nodes, tree (its hash without the name, as in topics 17, 25 and 35) and whether each player has
    a choice somewhere"""
    b = Path(path).read_bytes()
    letters, n, e, m = struct.unpack("<4Q", b[8:40])
    at = 40 + letters
    node = np.frombuffer(b, G.NODE, n, at)
    child = np.frombuffer(b, "<u4", e, at + node.nbytes)
    prob = np.frombuffer(b, "<f8", e, at + node.nbytes + child.nbytes)
    edges = node["edges"].astype(np.int64)
    shape = np.stack([node["kind"], np.cumsum(edges) - edges, edges, node["info"]], axis=1, dtype=np.int64)
    parts = shape, node["value"], child.astype(np.int64), prob
    return dict(nodes=n, tree=hashlib.sha256(b"".join(p.tobytes() for p in parts)).hexdigest()[:16],
                choice=[bool((edges[node["kind"] == 2 + p] > 1).any()) for p in (0, 1)])


def look(name, known):
    """`tree_id` of a game by name, or what the lab's program has against it. known: what was looked up before, a Lines"""
    if name not in known:
        path = HOME / "one.tree"
        try:
            G.lab("export", name, path)
            known.add(name, tree_id(path))
        except RuntimeError as e:
            known.add(name, dict(refused=str(e).rpartition(f"{path}: ")[2].splitlines()[0]))
    return known[name]


def used(known):
    """{tree: "NAME of topic N"} for the trees that aren't fresh. They are built again with today's program, and the hashes in the
    lists count, too, in case an older program wrote the last bit of a payoff in another way"""
    trees = {}
    for topic, files in LISTS.items():
        for file in files:
            d = pd.read_csv(RESULTS / file, comment="#").reindex(columns=["game", "nodes", "tree"])
            for name, nodes, tree in d.itertuples(index=False):
                if not nodes > LARGE[1]:                         # nothing in the pool is that large. Not given: look it up
                    for t in {tree, look(name, known).get("tree")}:
                        if isinstance(t, str):
                            trees.setdefault(t, f"{name} of topic {topic}")
    return trees


def names():
    """Draws the names, in the order of FAMILIES. The rules are those of POOL.md, and nothing else decides"""
    known = Lines(HOME / "trees.jsonl")
    taken, draws, pool = used(known), [], []
    for k, (family, quota) in enumerate(FAMILIES.items()):
        rng, sizes, n = stream(k, family), [[], []], 0
        while (short := [len(have) < want for have, want in zip(sizes, quota)]) != [False, False]:
            name, n = draw(family, rng), n + 1
            if n > 5000:
                raise SystemExit(f"{family}: {n - 1} names drawn, and only {[len(have) for have in sizes]} of {quota} fit")
            t = look(name, known)
            nodes, large = t.get("nodes", 0), t.get("nodes", 0) > SMALL[1]
            if "refused" in t:
                why = f"refused: {t['refused']}"
            elif nodes < SMALL[0]:
                why = f"under {SMALL[0]} nodes"
            elif nodes > LARGE[1] or large and not quota[1]:
                why = f"over {(LARGE if quota[1] else SMALL)[1]} nodes"
            elif not all(t["choice"]):
                why = f"player {t['choice'].index(False) + 1} has no choice"
            elif t["tree"] in taken:
                why = f"same tree as {taken[t['tree']]}"
            elif not short[large]:
                why = f"no room: {quota[large]} {'larger' if large else 'smaller'} ones are there"
            else:
                why, have = "", sizes[large]
                key = f"{family}-L{len(have) + 1:02d}" if large else f"{family}-{len(have) + 1:03d}"
                taken[t["tree"]] = key
                have.append(dict(id=key, family=family, name=name, nodes=nodes, half="large" if large else "", tree=t["tree"],
                                 base=name.split("+")[0]))
            draws.append(dict(family=family, draw=n, name=name, nodes=nodes or "", became="skipped" if why else key, why=why))
        pool += sizes[0] + sizes[1]
    coin = random.Random(SEEDS + 100)
    for family in FAMILIES:                                      # neighbours in size, equal ones in the order drawn
        rows = sorted((r for r in pool if r["family"] == family and not r["half"]), key=lambda r: r["nodes"])
        for i in range(0, len(rows), 2):
            for r, half in zip(rows[i:i + 2], ("look", "test") if coin.random() < 0.5 else ("test", "look")):
                r["half"] = half
    (HOME / "one.tree").unlink(missing_ok=True)
    write(RESULTS / "th-pool-draws.csv", draws)
    write(RESULTS / "th-pool.csv", pool)
    return pool


# ------------------------------------------------------------------------------------------------ the pool


def pool():
    """The trees of the pool, the rows of results/th-pool.csv with their id as index"""
    path = RESULTS / "th-pool.csv"
    return _read(path, path.stat().st_mtime_ns).set_index("id", drop=False).rename_axis(None)


@lru_cache(maxsize=8)
def _read(path, _):
    return pd.read_csv(path)


@lru_cache(maxsize=4)
def _lines(path, _):
    return Lines(path)


def table():
    """The pool with what the solutions say (COLUMNS, at the top), the id as index"""
    out, twins = pool(), RESULTS / "th-pool-twins.csv"
    for path in [RESULTS / "th-pool-table.csv.gz"] + [twins] * twins.exists():
        more = _read(path, path.stat().st_mtime_ns).set_index("id")
        out = out.join(more[[c for c in more if c not in out]])
    return out


def name_of(tree):
    """The name of a tree given by its id. Names stay as they are"""
    d = pool()
    return d.name[tree] if tree in d.index else tree


def load(tree):
    """(Game, Solution) of a tree given by its id or name, as th_games.solve(game, inner=True) returned them, bit for bit.

    For the trees of the closed half, too: for solving and for traits. Running a rule on such a game before the opening, with
    th_games.run or by hand, is forbidden"""
    path = HOME / "solutions.jsonl"
    d = pool()
    key = tree if tree in d.index else dict(zip(d.name, d.id))[tree]
    row, game = _lines(path, path.stat().st_mtime_ns)[key], G.Game.lab(d.name[key])
    x = [np.array(v) for v in row["x"]]
    used = [np.zeros(side.n, bool) for side in game.side]
    for u, on in zip(used, row["used"]):
        u[on] = True
    return game, G.Solution(x, game.strategies(x), row["value"], row["nash_conv"], used, [game.losses(p, x) for p in (0, 1)],
                            row["free"])


def noisy(tree, share, seed):
    """The name of the same tree with noise on every payoff: independent normal numbers, `share` of ITS payoff range in size"""
    name = name_of(tree)
    return f"{name}+noise:{float(share * G.Game.lab(name).range)!r}:{seed}"


def fresh(tree, seed):
    """The name of the same tree with independent standard normal payoffs in place of its own"""
    return f"{name_of(tree)}+scale:0+noise:1:{seed}"


# ------------------------------------------------------------------------------------------------ solutions


def forced(game, s, least=False, free=None):
    """Which small shares are forced? [(player, place, share, forced), ...] for the choices here (COLUMNS) that mix.

    place: the number of the information set in game.side[player]. share: the smallest share of its used moves in the solution s,
    which must have the largest support. forced: the largest value that this smallest share can take, over all solutions that
    get to the place. Where the player isn't free it is the share itself. Elsewhere it takes one linear program a choice, good
    to about 1e-8. A move counts as used if any solution uses it. Others may leave it out: G.extent tells its least weight.
    least=True: only the choice whose forced share is the smallest, a list of one or none, with as few programs as possible.
    free: per player whether its play can move here (free_path in COLUMNS), if that is known already"""
    here, wide = _here(game, s)
    choices = []                                                 # (share, player, place), the smallest share first
    for p, side in enumerate(game.side):
        for k in np.flatnonzero(here[p] & (wide[p] > 1)):
            moves = slice(side.start[k], side.start[k] + side.count[k])
            choices.append((float(s.sigma[p][moves][s.used[p][moves]].min()), p, int(k)))
    choices.sort()
    free, out, best = _free_path(game, s) if free is None else free, [], math.inf
    parts = [None if free[p] == 0 else G._optimal(game, p, s.used) for p in (0, 1)]
    for share, p, k in choices:
        if least and share >= best:                              # the forced share is never below the share
            break
        value = share if free[p] == 0 else max(share, _largest_smallest(game, s, p, k, *parts[p])[0])
        if value < best or not least:
            out, best = out * (not least) + [(p, k, share, value)], min(best, value)
    return out


def _largest_smallest(game, s, p, k, H, M):
    """(m, x): the largest m such that a solution x of player p gives every used move of its place k the share m or more.

    The program is written for y = x / (the weight with which x gets to k), so that shares are linear: y >= 0 solves the game up
    to its size y[0], that is H (y, w) = (y[0], 0, 0, ...) and M (y, w) >= 0 as in th_games._optimal, y is 1 above the place and
    at least m at its used moves"""
    side, rows, N = game.side[p], H.shape[0], H.shape[1]
    moves = side.start[k] + np.flatnonzero(s.used[p][side.start[k]:side.start[k] + side.count[k]])
    size = sp.csr_matrix(([-1.0], ([0], [0])), shape=(rows, N))  # H (y, w) - (y[0], 0, ...) = 0
    above = sp.csr_matrix(([1.0], ([0], [side.parent[k]])), shape=(1, N))
    at = sp.csr_matrix((-np.ones(len(moves)), (range(len(moves)), moves)), shape=(len(moves), N))
    last = lambda column: sp.csr_matrix(np.reshape(column, (-1, 1)))                             # the column of m
    low = np.r_[np.zeros(side.n), np.full(N - side.n, -np.inf), 0.0]
    high = np.r_[np.where(s.used[p], np.inf, 0.0), np.full(N - side.n, np.inf), 1.0]
    r = G._program(-np.eye(1, N + 1, N)[0],
                   sp.vstack([sp.hstack([-M, last(np.zeros(M.shape[0]))]), sp.hstack([at, last(np.ones(len(moves)))])]),
                   np.zeros(M.shape[0] + len(moves)),
                   sp.vstack([sp.hstack([H + size, last(np.zeros(rows))]), sp.hstack([above, last([0.0])])]),
                   np.r_[np.zeros(rows), 1.0], low, high)
    return float(r.x[-1]), r.x[:side.n] / r.x[0]


def _here(game, s):
    """Per player and place: whether perfect play gets there, and how many moves the solution uses"""
    here = [(s.x[p][side.parent] > 0) & (game.reach(p, s.x) > 0) for p, side in enumerate(game.side)]
    return here, [side.sums(u) for side, u in zip(game.side, s.used)]


def _free_path(game, s, t=None):
    """Per player: in how many directions its play can move at the places that perfect play reaches. Each of them leaves (used
    moves - 1) shares to choose, and every rotation ties down one. t: G.traits(game, s), if it is there already"""
    t = t or G.traits(game, s)
    return [None if s.free is None else used - places - t["couplings"] for used, places in zip(t["support"], t["reached"])]


def solved(game, s):
    """The columns of the table for one tree (COLUMNS, at the top)"""
    (here, wide), t = _here(game, s), G.traits(game, s)
    share = lambda v: None if v is None else v / game.range
    row = dict(nodes=t["nodes"], places=sum(t["sets"]), sequences=sum(t["actions"]), range=game.range, reached=sum(t["reached"]),
               mixes=int(sum((h & (w > 1)).sum() for h, w in zip(here, wide))), rotations=t["couplings"],
               strongest=share(t["coupling_max"]), weakest=share(t["coupling_min"]),
               spread=t["coupling_max"] / t["coupling_min"] if t["couplings"] else None)
    free, (all0, all1) = _free_path(game, s, t), s.free or [None, None]
    row |= dict(free_path0=free[0], free_path1=free[1], free_all0=all0, free_all1=all1, least_loss=share(t["least_loss"]),
                least_share=t["least_share"], least_forced=min([1.0] + [f[3] for f in forced(game, s, True, free)]),
                nash_conv=share(s.nash_conv))
    return row


def solve():
    """Solves what isn't solved yet, the smallest trees first, and writes the table once all are"""
    done, trees = Lines(HOME / "solutions.jsonl"), pool()
    for r in trees.sort_values("nodes", kind="stable").itertuples():
        if r.id in done:
            continue
        start, game = time.process_time(), G.Game.lab(r.name)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            s = G.solve(game, inner=True)
        middle, row = time.process_time(), solved(game, s)
        wrong = [f"error above {ERROR:g}"] * (s.nash_conv > ERROR * game.range) + ["too large for couplings"] * (s.free is None)
        row["marked"] = "; ".join(wrong + [str(w.message) for w in said])
        done.add(r.id, dict(x=[v.tolist() for v in s.x], used=[np.flatnonzero(u).tolist() for u in s.used], free=s.free,
                            value=s.value, nash_conv=s.nash_conv, row=row,
                            seconds=[round(middle - start, 2), round(time.process_time() - middle, 2)]))
    write(RESULTS / "th-pool-table.csv.gz", [dict(id=i, **done[i]["row"]) for i in trees.index])


# ------------------------------------------------------------------------------------------------ runs


def half_of(name):
    """The half of the tree that this name or id stands for. A changed version belongs to where its tree belongs, a tree file to the
    tree it holds. None: not from the pool"""
    d = pool()
    if name.startswith("file:"):
        return d.set_index("tree").half.get(tree_id(name[5:].split("+")[0])["tree"])
    half, name = d.set_index("name").half, name_of(name)
    while name not in half.index and "+" in name:
        name = name.rpartition("+")[0]
    return half.get(name)


def check_open(trees):
    """Ends the program if a tree is closed: see THE TEST HALF IS CLOSED, at the top"""
    shut = [] if OPEN.exists() else [t for t in trees if half_of(t) in ("test", "large")]
    if shut:
        raise SystemExit(f"Refused: {', '.join(shut[:3])}{' ...' * (len(shut) > 3)} belong to the test half (or the larger trees), and "
                         f"it is closed. No rule runs on them until the coordinator has written {OPEN}")


def run(trees, rules=RULES, passes=PASSES, points=POINTS):
    """Rules of the lab's program with full passes: a table with a row for each tree, rule and pass (RUNS, at the top).

    trees: ids of the pool or any names, also those of `noisy` and `fresh`. rules: {what to call it: the lab's name}.
    points: at how many passes a decade it looks. Refused before the opening: trees of the test half and the larger ones"""
    check_open(trees)
    return _shares({t: _raw(name_of(t), rules, passes, points) for t in trees})


def _raw(name, rules, passes, points):
    """{pass: [...], rules: {rule: [spent, average, last]}}, errors in payoffs as the program prints them"""
    asked, out = checkpoints(passes, points), {}
    for rule, called in rules.items():
        text = G.lab("run", "--games", name, "--algos", called, "--est", "full", "--steps", passes, "--points", points, "--jobs", 1)
        got = pd.read_csv(io.StringIO(text), comment="#")
        if len(got) != len(asked) or (got.steps.values < asked).any():
            raise RuntimeError(f"{name}, {rule}: {len(got)} rows from the lab's program for {len(asked)} passes")
        out[rule] = [got[c].tolist() for c in ("steps", "nash_conv", "nash_conv_last")]
    return {"range": G.Game.lab(name).range, "pass": asked, "rules": out}


def checkpoints(passes, points):
    """Where the lab's program looks: `checkpoints` in src/lab/runner.rs"""
    out, x = [], 1.0
    while math.floor(x + 0.5) < passes:
        out.append(math.floor(x + 0.5))
        x *= 10 ** (1 / points)
    return sorted({*out, passes})


def _shares(rows):
    parts = [pd.DataFrame({"id": key, "rule": rule, "pass": r["pass"], "spent": spent, "average": np.array(average) / r["range"],
                           "last": np.array(last) / r["range"]})
             for key, r in rows.items() for rule, (spent, average, last) in r["rules"].items()]
    return pd.concat(parts, ignore_index=True)


def standard(half):
    """The seven rules on all trees of a half, as far as they aren't done"""
    trees = pool().query("half == @half").index
    if not len(trees):
        raise SystemExit(f"no half {half!r}")
    check_open(trees)
    done = Lines(HOME / f"runs-{half}.jsonl")
    for tree in trees:
        if tree not in done:
            done.add(tree, _raw(name_of(tree), RULES, PASSES, POINTS))


def runs(half):
    """The standard runs of a half (look, test, large) as one table: RUNS, at the top"""
    path = HOME / f"runs-{half}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path}: `th_pool.py run {half}` hasn't been called")
    done, trees = _lines(path, path.stat().st_mtime_ns), pool().query("half == @half").index
    if missing := [t for t in trees if t not in done]:
        warnings.warn(f"runs({half!r}): {len(missing)} of {len(trees)} trees aren't run yet")
    return _shares({t: done[t] for t in trees if t in done})


if __name__ == "__main__":
    if sys.argv[1:] in (["names"], ["solve"]) or sys.argv[1:2] == ["run"] and len(sys.argv) == 3:
        with alone("-".join(sys.argv[1:])):
            {"names": names, "solve": solve, "run": standard}[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
