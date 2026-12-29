"""Tests of th_pool.py. Each one compares with an answer from elsewhere: stored results, a solution known by hand, a list of all
solutions, or a formula written down a second time. All games were used before (seeds of topics 4, 17, 18, 25), so nothing fresh is seen.

    PY=C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe
    $PY experiments/th_slot.py --who pool --most 100 -- $PY experiments/th_pool_tests.py

Less than a minute. Names behind it: only these tests. Exit code 1 if one fails.
"""

import math
import random
import sys
import tempfile
import time
import traceback
from itertools import count, islice
from pathlib import Path

sys.dont_write_bytecode = True

import th_games as G
import th_games_tests as T
import th_pool as P
import numpy as np
import pandas as pd

TESTS, close = [], T.close
BEFORE = {"signal": "t17", "duel": "t17", "leduc": "t17", "liars-dice": "t25", "goofspiel": "t25"}      # who drew the family


def test(f):
    TESTS.append(f)
    return f


def stored(file, **columns):
    d = pd.read_csv(P.RESULTS / file, comment="#")
    for c, v in columns.items():
        d = d[d[c].isin(v) if isinstance(v, (list, dict)) else d[c] == v]
    return d


def ends(program, words):
    try:
        program()
    except SystemExit as e:
        assert words in str(e), f"another reason than {words!r}: {e}"
        return
    raise AssertionError(f"nothing refused, expected: {words}")


class Elsewhere:
    """Within `with`, th_pool works in a folder of its own on the names that topics 17 and 25 drew: their streams, their seeds"""

    def __init__(self, quota):
        self.new = dict(SEEDS=0, FAMILIES=quota, LISTS={}, stream=lambda k, f: random.Random(f"{BEFORE[f]} {f}"))

    def __enter__(self):
        P.HOME.mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(dir=P.HOME, prefix="test-")
        home = Path(self.folder.name)
        self.new |= dict(HOME=home, RESULTS=home, OPEN=home / "OPEN.md")
        self.old = {k: getattr(P, k) for k in [*self.new, "PASSES", "POINTS"]}
        vars(P).update(self.new)
        return home

    def __exit__(self, *_):
        vars(P).update(self.old)
        self.folder.cleanup()


# ------------------------------------------------------------------------------------------------ names


@test
def same_generator():
    """The copy of `draw` gives the names that topics 17 and 25 stored, in their order, and the trees their sizes and hashes"""
    out = []
    with Elsewhere({}) as home:
        known = P.Lines(home / "trees.jsonl")
        for family, topic in BEFORE.items():
            d = pd.read_csv(P.HERE.parent / "results" / f"{topic}-games.csv").query("family == @family")
            rng, n = P.stream(0, family), 0
            for name in d.game:
                while P.draw(family, rng) != name:
                    n += 1
                    assert n < 1000, f"{name} never comes"
            for r in d.head(12).itertuples():
                t = P.look(r.game, known)
                assert (t["nodes"], t["tree"]) == (r.nodes, r.tree), (r.game, t)
            out.append(f"{len(d)} {family}")
    return ", ".join(out) + " names; 60 trees have the stored hash"


@test
def twice_from_nothing():
    """Names, halves and table come out the same, whether in one go or with stops. The rules of POOL.md hold for the lists"""
    quota = {"signal": (12, 1), "duel": (12, 1), "leduc": (8, 1), "liars-dice": (4, 0), "goofspiel": (4, 0)}
    files, text = ["th-pool-draws.csv", "th-pool.csv", "th-pool-table.csv.gz"], []
    for stop in (False, True):
        with Elsewhere(quota) as home:
            pd.DataFrame(dict(game=["signal:seed=9831"], nodes=[9745], tree=["?"])).to_csv(home / "list.csv")      # its 2nd name
            P.LISTS = {17: ["list.csv"]}
            P.names()
            if stop:                                             # cut off in the middle of a line, and lines lost
                lines = (home / "trees.jsonl").read_text().splitlines()
                (home / "trees.jsonl").write_text("\n".join(lines[:50]) + lines[50][:30])
                P.names()
            P.solve()
            if stop:
                (home / "th-pool-table.csv.gz").unlink()
                lines = (home / "solutions.jsonl").read_text().splitlines()
                (home / "solutions.jsonl").write_text("\n".join(lines[:20]) + lines[20][:5000])
                P.solve()
            before = {f: (home / f).stat().st_mtime_ns for f in files}
            P.names(), P.solve()                                 # started again when done
            assert before == {f: (home / f).stat().st_mtime_ns for f in files}
            text.append([(home / f).read_bytes() for f in files])
            draws, pool, table = pd.read_csv(home / files[0], keep_default_na=False), P.pool(), P.table()
    assert text[0] == text[1], "two runs differ"
    assert table.marked.isna().all() and len(table) == len(pool) == sum(map(sum, quota.values())), table.marked
    fit, why = draws.became != "skipped", draws.why
    kept = draws[fit]
    assert pool.tree.is_unique and dict(zip(kept.became, kept.name)) == pool.name.to_dict()
    assert kept.groupby([kept.family, kept.nodes > 5000]).became.apply(lambda v: v.is_monotonic_increasing).all()
    for family, (small, large) in quota.items():
        d = pool[pool.family == family]
        a, b = (d[d.half == h].nodes.sort_values().values for h in ("look", "test"))
        assert (len(a), len(b), (d.half == "large").sum()) == (small // 2, small // 2, large), family
        assert (np.maximum(a, b)[:-1] <= np.minimum(a, b)[1:]).all(), f"{family}: not pairs of neighbours"
        assert d[d.half != "large"].nodes.between(100, 5000).all() and d[d.half == "large"].nodes.between(5001, 20000).all()
    assert (why[fit] == "").all() and why[draws.name == "signal:seed=9831"].iloc[0] == "same tree as signal:seed=9831 of topic 17"
    for said, wrong in (("under 100", ~(draws.nodes < 100)), ("over 20000", ~(draws.nodes > 20000)), ("over 5000", ~(draws.nodes > 5000))):
        assert why.str.startswith(said).any() and not (why.str.startswith(said) & wrong).any(), said
    return f"{len(draws)} draws, {len(pool)} trees, three files with the same bytes. Skipped: " + ", ".join(
        f"{n} {w}" for w, n in why[~fit].str.replace(r"same tree as .*", "seen before", regex=True).value_counts().items())


# ------------------------------------------------------------------------------------------------ solutions


@test
def ten_values():
    """The solver against ten values of topic 17's games that results/t22-stuck.csv.gz holds as shares of the payoff range"""
    d = stored("t22-stuck.csv.gz").groupby("game").value.agg(["min", "max"])
    names = [n for f in ("signal", "leduc", "duel") for n in d.index if n.startswith(f)][:10]
    off = 0.0
    for name in names:
        game = G.Game.lab(name)
        s = G.solve(game, inner=True)
        close(s.nash_conv / game.range, 0, 1e-15, name)
        off = max(off, close(s.value / game.range, d.loc[name], 2e-13, name))
    assert len(names) == 10
    return f"{', '.join(names)}: largest difference {off:.0e}"


def shadows(game, s):
    """Per player the free directions in all and where play gets to, without couplings: the directions in which the plan keeps all
    equations of `th_games._optimal`, and what is left of them if one looks only at the places that both players reach"""
    out = []
    for p, side in enumerate(game.side):
        H = G._optimal(game, p, s.used)[0].toarray()
        on = np.r_[s.used[p], np.ones(H.shape[1] - side.n, bool)]
        H = H[:, on] / np.maximum(abs(H).max(1, keepdims=True), 1e-300)
        size, turned = np.linalg.svd(H)[1:]
        ways = np.zeros((len(turned) - int((size > 1e-11).sum()), len(on)))
        ways[:, on] = turned[len(turned) - len(ways):]
        path = np.r_[False, np.repeat((s.x[p][side.parent] > 0) & (game.reach(p, s.x) > 0), side.count)]
        out.append(tuple(int((np.linalg.svd(w, compute_uv=False) > 1e-7).sum()) if w.size else 0
                         for w in (ways[:, :side.n], ways[:, :side.n][:, path])))
    return out


@test
def rotations():
    """The table's rotations against the ranks that topic 18 found for five duels, and Leduc's 46"""
    a, b = stored("t18-p1.csv.gz").groupby("game")["rank"].first(), stored("t18-flat.csv.gz").groupby("game").modes.first()
    want = {f"duel:seed={k}": int((a if f"duel:seed={k}" in a else b)[f"duel:seed={k}"]) for k in (10, 55, 56, 9, 64)} | {"leduc": 46}
    for name, n in want.items():
        game = G.Game.lab(name)
        s = G.solve(game, inner=True)
        row = P.solved(game, s)
        assert row["rotations"] == n, (name, row["rotations"], n)
        assert shadows(game, s) == [(row[f"free_all{p}"], row[f"free_path{p}"]) for p in (0, 1)], (name, shadows(game, s), row)
    assert (row["free_all0"], row["free_all1"]) == (14, 43), row
    return f"{want}; free directions as in a second count, for Leduc {row['free_path0']} and {row['free_path1']} where play gets to"


@test
def kuhn_by_hand():
    """Kuhn poker: player 0 bets the jack with t, 0 <= t <= 1/3, the king with 3t, and calls with the queen with t + 1/3. So the
    smallest shares there can be 1/3 (t = 1/3), 1/2 (t = 1/6) and 1/2 (t = 1/6). Player 1 isn't free: 1/3 and 1/3"""
    game = G.Game.from_tree(T.kuhn())
    s = G.solve(game, inner=True)
    got = {(p, game.side[p].keys[k]): (share, value) for p, k, share, value in P.forced(game, s)}
    want = {(0, "J"): 1 / 3, (0, "K"): 1 / 2, (0, "Q, bet into"): 1 / 2, (1, "Q, bet into"): 1 / 3, (1, "J, checked to"): 1 / 3}
    assert got.keys() == want.keys(), got
    off = close([got[k][1] for k in want], list(want.values()), 1e-9, "forced shares")
    t = s.sigma[0][game.side[0].find("J", "bet")]
    close(got[0, "J"][0], min(t, 1 - t), 1e-15, "share in the solution")
    row = P.solved(game, s)
    assert [row[c] for c in ("reached", "mixes", "free_path0", "free_path1")] == [12, 5, 1, 0], row
    close(row["least_forced"], 1 / 3, 1e-9, "smallest forced share")
    return f"five choices mix, forced shares right to {off:.0e}, one free direction for player 0"


@test
def all_solutions():
    """Forced shares and free directions where play gets to, against lists of all corners of the sets of solutions. From the corners
    x1, x2, ...: any solution is y = sum of c x with c >= 0, up to its size, so the forced share takes another linear program"""
    rng, off, free, moved, away = np.random.default_rng(920_000), 0.0, 0, 0, 0
    few = lambda game: math.comb(sum(n := [len(T.pure_plans(side)) for side in game.side]), n[0]) < 5000
    trees = islice(filter(few, (G.Game.from_tree(T.small_tree(rng)) for _ in count())), 60)
    games = [(G.Game.matrix(rng.integers(-2, 3, rng.integers(2, 6, 2))), 1) for _ in range(40)] + [(g, 2) for g in trees]
    for game, cards in games:
        s, pure = G.solve(game, inner=True), [T.pure_plans(side) for side in game.side]
        B = np.rint(pure[0] @ (game.A @ pure[1].T) * cards)
        corners = [T.corners(B)[1] @ pure[0], T.corners(-B.T)[1] @ pure[1]]
        row, found = P.solved(game, s), {(p, k): v for p, k, _, v in P.forced(game, s)}
        least = 1.0
        for p, side in enumerate(game.side):
            other = [game.reach(p, [y, corners[1][0]] if p else [corners[0][0], y]) for y in corners[1 - p]]
            reached = [k for k in range(side.m) if (corners[p][:, side.parent[k]] > 1e-9).any() and np.max(other, 0)[k] > 1e-9]
            on = np.r_[0, [t for k in reached for t in range(side.start[k], side.start[k] + side.count[k])]].astype(int)
            here = np.linalg.matrix_rank((corners[p] - corners[p][0])[:, on], 1e-9)
            assert here == row[f"free_path{p}"], (game, p, here, row)
            free, away = free + (here > 0), away + (row[f"free_all{p}"] > here)
            for k in reached:
                moves = [t for t in range(side.start[k], side.start[k] + side.count[k]) if (corners[p][:, t] > 1e-9).any()]
                if len(moves) > 1:
                    n, x = len(corners[p]), corners[p]
                    r = G._program(np.r_[np.zeros(n), -1.0], np.c_[-x[:, moves].T, np.ones(len(moves))], np.zeros(len(moves)),
                                   np.r_[x[:, side.parent[k]], 0.0][None], np.ones(1), np.zeros(n + 1), np.full(n + 1, np.inf))
                    off = max(off, close(found.pop((p, k)), -r.fun, 1e-8, f"{game}, {p}, {k}"))
                    moved, least = moved + (here > 0), min(least, -r.fun)
        assert not found, found
        close(row["least_forced"], least, 1e-8, "smallest forced share")
    assert free > 30 and away > 3 and moved > 30, (free, away, moved)
    return (f"{len(games)} games, {free} players free where play gets to, {away} with more freedom elsewhere, {moved} forced shares "
            f"of theirs; largest difference {off:.0e}")


@test
def attained():
    """Forced shares on larger trees. The plan in which each was found solves the game and has it, and no other solution at hand, nor
    any of 300 mixes of them, has a larger one"""
    rng, worst, seen = np.random.default_rng(920_006), 0.0, 0
    for name in ("signal:seed=5433", "leduc:cap=1+skew:2:6666", "duel:seed=9178+drop:0.25:9502"):
        game = G.Game.lab(name)
        s, side = G.solve(game, inner=True), game.side
        for p in (0, 1):
            parts = G._optimal(game, p, s.used)
            mine = [(k, value) for q, k, _, value in P.forced(game, s) if q == p]
            plans = np.array([P._largest_smallest(game, s, p, k, *parts)[1] for k, _ in mine])
            errors = [game.nash_conv([x, s.x[1]] if p == 0 else [s.x[0], x]) / game.range for x in plans]
            assert max(errors) < 1e-9, (name, p, max(errors))
            all_plans = np.vstack([plans, s.x[p], rng.dirichlet(np.full(len(plans), 0.1), 300) @ plans])
            for i, (k, value) in enumerate(mine):
                moves = side[p].start[k] + np.flatnonzero(s.used[p][side[p].start[k]:side[p].start[k] + side[p].count[k]])
                above = all_plans[:, side[p].parent[k]]
                least = np.divide(all_plans[:, moves].min(1), above, out=np.zeros(len(above)), where=above > 1e-6)
                worst, seen = max(worst, close(least[i], value, 1e-6, f"{name}, {p}, {k}"), least.max() - value), seen + 1
                assert least.max() < value + 1e-6, (name, p, k, least.max(), value)
    return f"{seen} choices in three trees, right to {worst:.0e}"


# ------------------------------------------------------------------------------------------------ payoffs


def gaussian(words):
    """src/lab/transform.rs once more: a normal number from whole ones"""
    full = (1 << 64) - 1

    def mix(ws):
        h = 0x243f6a8885a308d3
        for w in ws:
            h = ((h ^ w) + 0x9e3779b97f4a7c15) & full
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9 & full
            h = (h ^ (h >> 27)) * 0x94d049bb133111eb & full
            h ^= h >> 31
        return h

    h = mix(words)
    return math.sqrt(-2 * math.log(((h >> 11) + 0.5) / 2 ** 53)) * math.cos(math.tau * ((mix([h]) >> 11) / 2 ** 53))


@test
def noise():
    """`noisy`: each payoff plus share x the tree's own range x a normal number. `fresh`: that number alone. The tree stays"""
    name = "leduc:cap=1"
    game, off = G.Game.lab(name), 0.0
    end = game.nodes["kind"] == 0
    own = game.nodes["value"][end]
    assert game.range == own.max() - own.min() == 14, game.range
    with Elsewhere({}) as home:                                  # no pool yet: names are taken as they are
        P.write(home / "th-pool.csv", [dict(id="x-001", family="x", name=name, nodes=3511, half="look", tree="", base=name)])
        made = [(P.noisy("x-001", 0.01, 920_001), 1, 0.14), (P.noisy(name, 1e-7, 920_002), 1, 1.4e-6), (P.fresh("x-001", 920_003), 0, 1)]
    for new, keeps, size in made:
        path = Path(G.TREES, f"test-{time.time_ns()}.tree")
        G.lab("export", new, path)
        other = G.Game.load(path)
        path.unlink()
        for field in ("kind", "edges", "info"):
            assert (other.nodes[field] == game.nodes[field]).all()
        assert (other.child == game.child).all() and (other.prob == game.prob).all()
        drawn = np.array([gaussian([int(new.rpartition(":")[2]), int(i)]) for i in np.flatnonzero(end)])
        off = max(off, close(other.nodes["value"][end], keeps * own + size * drawn, 1e-14 * max(own.max() * keeps, 5), new))
        close([drawn.mean(), drawn.std()], [0, 1], 4 / math.sqrt(len(drawn)), "normal numbers")
    return f"{', '.join(m[0] for m in made)}: {len(own)} payoffs each, largest difference {off:.0e}"


# ------------------------------------------------------------------------------------------------ runs


@test
def seven_rules():
    """The seven rules against the runs that E4, E12 and E18 stored, 16 points each to 5,000 passes. These runs were scored in plain
    double numbers, today's are more exact: so equal means to a relative 1e-9 or 1e-14 of the range"""
    names = ["signal:seed=12", "duel:seed=14", "leduc:cap=1", "liars-dice:sides=4:dice=1-1:wild=1", "goofspiel:4:info=winners+noise:0.1:858"]
    old = pd.concat([stored(f, game=names, rule=list(P.RULES.values())) for f in ("e4-full.csv.gz", "e12-halfpredict.csv.gz", "e18-uc-mixed.csv.gz")])
    off, seen = 0.0, 0
    for name in names:
        got = P._raw(name, P.RULES, 5000, 4)
        for rule, called in P.RULES.items():
            was, now = old[(old.game == name) & (old.rule == called)], np.array(got["rules"][rule])
            assert len(was) == 16 and (was.steps.values == now[0]).all(), (name, rule, was.steps.values, now[0])
            for column, new in (("nash_conv", now[1]), ("nash_conv_last", now[2])):
                gap = np.maximum(abs(was[column].values - new) - 1e-14 * got["range"], 0) / np.maximum(abs(new), 1e-300)
                assert gap.max() < 1e-9, (name, rule, column, was[column].values, new)
                off, seen = max(off, gap.max()), seen + 16
    return f"{', '.join(names)}: {seen} errors, beyond the rounding of the old ones the largest relative difference is {off:.0e}"


@test
def small_pool():
    """The whole way on a few used trees: `load` gives the solution bit for bit, `runs` the errors that the toolkit's own CFR+ and
    PCFR+ have, over the payoff range; a stopped run goes on; the closed half is refused under every name"""
    with Elsewhere({"signal": (4, 1), "duel": (4, 1)}) as home:
        P.PASSES, P.POINTS = 200, 25
        P.names(), P.solve()
        d = P.pool()
        for tree in d.index:
            (game, a), b = P.load(tree), G.solve(G.Game.lab(d.name[tree]), inner=True)
            for x, y in zip((a.x, a.sigma, a.used, a.loss), (b.x, b.sigma, b.used, b.loss)):
                assert all((v == w).all() and v.dtype == w.dtype for v, w in zip(x, y)), tree
            assert (a.value, a.nash_conv, a.free) == (b.value, b.nash_conv, b.free)
        look, shut = d.index[d.half == "look"], d.index[d.half != "look"]
        P.standard("look")
        lines = (home / "runs-look.jsonl").read_text().splitlines()
        whole = P.runs("look")
        (home / "runs-look.jsonl").write_text("\n".join(lines[:2]) + lines[2][:1000])
        P.standard("look")
        assert P.runs("look").equals(whole) and list(whole.id.unique()) == list(look)
        assert (whole.groupby(["id", "rule"])["pass"].apply(tuple) == tuple(P.checkpoints(200, 25))).all()
        off = 0.0
        for tree in look:
            game = G.Game.lab(d.name[tree])
            for rule, own in (("CFR+", "plus"), ("PCFR+", "pcfr+")):
                r, mine = whole[(whole.id == tree) & (whole.rule == rule)], {}
                G.run(game, G.RULES[own], 200, lambda t, state: mine.update({t: state.errors()}), exact=True)
                assert (r["pass"] == r.spent).all()
                off = max(off, close(np.array([mine[t] for t in r["pass"]]) / game.range, r[["average", "last"]], 1e-12, tree))
        again = P.run([look[0], P.fresh(look[0], 920_004)], {"mine": "plus"}, 200)
        assert (again.average[:len(P.checkpoints(200, 25))].values == whole[(whole.id == look[0]) & (whole.rule == "CFR+")].average).all()
        saved = "file:" + G.Game.lab(d.name[shut[0]]).save(home / "saved.tree").as_posix()
        for tree in [*shut, *d.name[shut], saved, *(f(t, 920_005) for t in shut for f in (P.fresh, lambda t, k: P.noisy(t, 0.1, k)))]:
            ends(lambda: P.run([look[0], tree], {"mine": "plus"}, 10), "test half")
        for half in ("test", "large"):
            ends(lambda: P.standard(half), "test half")
            assert not (home / f"runs-{half}.jsonl").exists()
        with P.alone("solve"):
            ends(lambda: P.alone("solve").__enter__(), "running already")
        P.OPEN.write_text("open")
        assert len(P.run([shut[0]], {"mine": "plus"}, 10)) == len(P.checkpoints(10, 25))
    return f"{len(d)} trees, errors of two rules as in the toolkit to {off:.0e} of the range, {len(shut)} closed trees refused under 5 names each"


@test
def points():
    """The passes at which the program looks, for the standard runs of 10,000"""
    got = G.lab("run", "--games", "matrix:seed=3", "--algos", "plus", "--est", "full", "--steps", P.PASSES, "--points", P.POINTS)
    steps = [int(line.split(",")[7]) for line in got.splitlines()[1:]]
    assert steps == P.checkpoints(P.PASSES, P.POINTS), steps
    return f"{len(steps)} points: {steps[:12]} ... {steps[-3:]}"


if __name__ == "__main__":
    failed, start = 0, time.perf_counter()
    for f in TESTS:
        if sys.argv[1:] and f.__name__ not in sys.argv[1:]:
            continue
        t = time.perf_counter()
        try:
            word, said = "ok    ", f()
        except (Exception, SystemExit) as e:
            failed += 1
            word, said = "FAILED", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        print(f"{word} {f.__name__:18} {time.perf_counter() - t:5.1f} s   {said}", flush=True)
    print(f"{failed} failed, {time.perf_counter() - start:.0f} s")
    sys.exit(bool(failed))
