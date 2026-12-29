"""Topic 6, part 1: does the number of rotations in the solution tell which rules solve a game? Plan and lines: topics/theory/batch-01/T6.md.

    python experiments/th06_sort.py forecast         count and rivals for the 480 trees of both halves -> results/th06-forecasts.csv
    python experiments/th06_sort.py read look|test   reads the standard runs of a half by the lines -> printed, results/th06-read-HALF.csv
    python experiments/th06_sort.py older SECONDS    the same question to some 660 used games with stored runs of plain CFR -> results/th06-older.csv

`forecast` and `older` only solve games, no rule runs. `read test` needs the opening and the standard runs (`th_pool.py run test`).

Solved by pass T: the last strategy's error (NashConv) is at most 1e-10 of the payoff range at every stored pass from T to 10,000.
Kind: none, one or several rotations, as the pool's table counts them (rank of the coupling at the largest supports).
Must mix: at least one player has no best plan without random choices. Decided by an integer program, so it can't miss one.

WRITTEN BEFORE `older` WAS RUN FIRST (29 December 2026): plain CFR's last strategy settles (at most 1e-12 of the range after 5,000 passes)
in at least 95% of the games without a rotation and in at most 2% of those with one or more.
"""
import sys
sys.dont_write_bytecode = True
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import beta
import th_games as G
import th_pool as P

RESULTS, SOLVED = P.RESULTS, 1e-10
RULES = ["CFR+", "linear CFR", "DCFR", "PCFR+", "half prediction", "RSHALF", "UC"]
KINDS = ["none", "one", "several"]
# The best cut of each rival trait for "CFR+ solves the tree within 100 passes", all from the look half: yes, if ...
RIVALS = {"needn't mix": lambda t: t.must_mix == 0, "never mixes": lambda t: t.mixes == 0, "mixes at 2 places or fewer": lambda t: t.mixes <= 2,
          "at most 397 nodes": lambda t: t.nodes <= 397, "at most 14 places": lambda t: t.places <= 14,
          "no forced share under 0.49": lambda t: ~(t.least_forced < 0.49), "its family (Goofspiel and dice yes)": lambda t: t.family.isin(["goofspiel", "liars-dice"])}


def band(k, n, level=0.98):
    """Clopper and Pearson's band for a share"""
    a = (1 - level) / 2
    return (beta.ppf(a, k, n - k + 1) if k else 0.0), (beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0)


def pure(game, s, p, seconds=20):
    """Has player p a best plan without random choices? None: not told in time"""
    a, b = game.side[p], game.side[1 - p]
    pay, worth, k = (game.AT if p == 0 else -game.A) / game.size, (1 - 2 * p) * s.value / game.size, 1 + b.m
    low, high = np.r_[np.zeros(a.n), np.full(k, -np.inf)], np.r_[s.used[p].astype(float), np.full(k, np.inf)]
    high[0] = low[0] = 1.0                                       # x: the plan, 0 or 1 a sequence. w: the worst the other can do, place by place
    low[a.n] = worth - 1e-9
    r = milp(np.zeros(a.n + k), integrality=np.r_[np.ones(a.n), np.zeros(k)], bounds=Bounds(low, high), options=dict(time_limit=seconds),
             constraints=[LinearConstraint(sp.hstack([a.flow(), sp.csr_matrix((1 + a.m, k))]).tocsr(), *[np.eye(1, 1 + a.m)[0]] * 2),
                          LinearConstraint(sp.hstack([pay, -b.flow().T]).tocsr(), 0, np.inf)])
    return {0: True, 2: False}.get(r.status)


def must_mix(game, s):
    if sum(G._shares(game, s.used)) == 0:
        return 0
    can = [pure(game, s, p) for p in (0, 1)]
    return 1 if False in can else -1 if None in can else 0


def forecast():
    t = P.table()
    t = t[t.half != "large"].copy()
    half, twins = t.half.to_dict(), t.pool_twins.fillna("").astype(str)
    t["fresh"] = t.used_twin.isna() & ((t.half == "look") | ~twins.map(lambda s: any(half.get(x) == "look" for x in s.split())))
    t["kind"] = np.where(t.rotations == 0, "none", np.where(t.rotations == 1, "one", "several"))
    t["must_mix"] = [must_mix(*P.load(i)) for i in t.index]
    t["maybe_slow"] = (t.rotations == 0) & (t.least_loss < 1e-4)
    keep = ["half", "fresh", "family", "base", "rotations", "kind", "must_mix", "mixes", "nodes", "places", "least_loss", "least_forced", "maybe_slow"]
    t[keep].rename_axis("id").to_csv(RESULTS / "th06-forecasts.csv", lineterminator="\n")
    print(t.groupby(["half", "fresh", "kind", "must_mix"]).size().to_string())


def first_solved(runs):
    """The stored pass from which on the last strategy stays solved, inf if it never does"""
    runs = runs.sort_values("pass")
    bad = np.flatnonzero(~(runs["last"].values <= SOLVED))
    return np.inf if bad.size and bad[-1] == len(runs) - 1 else float(runs["pass"].values[bad[-1] + 1 if bad.size else 0])


def first_below(runs, error):
    """The same for the better one of average and last strategy and any error"""
    runs = runs.sort_values("pass")
    bad = np.flatnonzero(~(np.minimum(runs.average.values, runs["last"].values) <= error))
    return np.inf if bad.size and bad[-1] == len(runs) - 1 else float(runs["pass"].values[bad[-1] + 1 if bad.size else 0])


def verdict(parts):
    """parts: (solved, trees, line, at least?). Yes: all on their side of the line. No: the whole 98% band of one lies on the other side"""
    good = all(k >= line * n if up else k <= line * n for k, n, line, up in parts)
    bad = any(band(k, n)[1] < line if up else band(k, n)[0] > line for k, n, line, up in parts)
    return "YES" if good else "NO" if bad else "UNDECIDED"


def read(half):
    t = pd.read_csv(RESULTS / "th06-forecasts.csv", index_col="id")
    t = t[t.half == half]
    runs = P.runs(half)
    assert set(runs.id) == set(t.index), "the standard runs of this half aren't complete"
    solved = {r: g.groupby("id")[["pass", "average", "last"]].apply(first_solved).reindex(t.index) for r, g in runs.groupby("rule")}
    say = lambda k, n: f"{k:3d} of {n:3d} = {100 * k / max(n, 1):5.1f}% (98% band {100 * band(k, n)[0]:.1f} to {100 * band(k, n)[1]:.1f})"
    lines = [("i", "none", "CFR+", 100, 0.90, True), ("i", "none", "DCFR", 100, 0.90, True), ("ii", "with", "CFR+", 10000, 0.05, False),
             ("ii", "with", "DCFR", 10000, 0.05, False), ("iii", "one", "PCFR+", 10000, 0.80, True)]
    for name, trees in ((f"fresh trees of the {half} half", t.index[t.fresh]), ("all of them", t.index)):
        parts = []
        print(f"\nMAIN LINE, {name}, {len(trees)}")
        for part, kind, rule, by, line, up in lines:
            q = [i for i in trees if (t.kind[i] != "none" if kind == "with" else t.kind[i] == kind)]
            k = int((solved[rule][q] <= by).sum())
            parts.append((k, len(q), line, up))
            print(f"  ({part}) rotations: {kind:5s} {rule:6s} solves by pass {by:6d}: {say(k, len(q))}; line: at {'least' if up else 'most'} {100 * line:.0f}%")
        print("  ->", verdict(parts))
    q = t[t.fresh]
    print("\nBy family, fresh trees: solved / trees (none: CFR+ by 100. one, several: CFR+ and PCFR+ by 10,000)")
    for f, g in q.groupby("family"):
        cell = lambda kind, rule, by: f"{int((solved[rule][g.index[g.kind == kind]] <= by).sum())}/{int((g.kind == kind).sum())}"
        print(f"  {f:11s} none {cell('none', 'CFR+', 100):6s} one {cell('one', 'CFR+', 1e4):5s} {cell('one', 'PCFR+', 1e4):6s} several {cell('several', 'CFR+', 1e4):5s} {cell('several', 'PCFR+', 1e4)}")
    right = lambda guess, g: int((guess == (solved["CFR+"][g.index] <= 100)).sum())
    bases = q.assign(ok=(q.kind == "none") == (solved["CFR+"][q.index] <= 100)).groupby("base").ok.all()
    print(f"\n'No rotation' as a forecast of 'CFR+ solves it by pass 100', fresh trees: right in {right(q.kind == 'none', q)} of {len(q)}."
          f" Counted by base game: all right in {int(bases.sum())} of {len(bases)}")
    print("Rivals: how many right, and who is right where the two differ")
    for name, rule in RIVALS.items():
        guess = rule(q).astype(bool)
        other = q[guess != (q.kind == "none")]
        print(f"  {name:40s} {right(guess, q):3d} of {len(q)}; they differ on {len(other):3d}, there the count is right in {right(other.kind == 'none', other)}")
    print("Wrongly foretold by the count:", *[f"{i} ({t.kind[i]}, solved from pass {solved['CFR+'][i]:.0f}, smallest loss {t.least_loss[i]:.1e})"
                                              for i in q.index if (t.kind[i] == "none") != (solved["CFR+"][i] <= 100)])
    print("\nSECOND LINE: a first look of 100 passes of CFR+ (is the last strategy's error at most 1e-10 of the range?) names 'no rotation' or 'some'")
    at = runs[(runs.rule == "CFR+") & (runs["pass"] == 100)].set_index("id")["last"].reindex(q.index) <= SOLVED
    k = int((at == (q.kind == "none")).sum())
    print(f"  rightly in {say(k, len(q))}; line: at least 97% ->", "YES" if k >= 0.97 * len(q) else "NO" if band(k, len(q))[1] < 0.97 else "UNDECIDED")
    out = pd.DataFrame({r: solved[r] for r in RULES})
    out.insert(0, "kind", t.kind)
    out.insert(1, "fresh", t.fresh)
    print("\nWHICH RULE: median passes until the better one of average and last strategy stays below an error (share of trees that get there by 10,000)")
    for kind in KINDS:
        ids = t.index[t.fresh & (t.kind == kind)]
        for error in (1e-3, 1e-4, 1e-6, 1e-10):
            row = []
            for r in RULES:
                g = runs[(runs.rule == r) & runs.id.isin(ids)].groupby("id")[["pass", "average", "last"]].apply(first_below, error=error)
                row.append(f"{r} {np.median(g) if np.isfinite(np.median(g)) else float('inf'):.0f} ({100 * np.isfinite(g).mean():.0f}%)")
            print(f"  {kind:8s} {error:.0e}: " + ", ".join(row))
    out.to_csv(RESULTS / f"th06-read-{half}.csv", lineterminator="\n")


def older(seconds):
    """Used games with a stored run of plain CFR over 5,000 passes: is the last strategy settled exactly where the count is 0?"""
    a = pd.read_csv(RESULTS / "t34-kinds.csv")[["game", "last"]].assign(source="t34")
    b = pd.read_csv(RESULTS / "t35-games.csv")[["game", "last"]].assign(source="t35")
    c = pd.read_csv(RESULTS / "f06-cfr.csv.gz")
    c = c[(c.steps == 5000) & ~c.game.str.contains(r"\+scale:(?:0\.9999|1\.0000)")]        # without its rounding copies
    span = pd.read_csv(RESULTS / "features.csv").set_index("game").range
    c = pd.DataFrame(dict(game=c.game, last=c.nash_conv_last / c.game.map(span), source="E4"))
    games = pd.concat([a, b, c]).drop_duplicates("game").reset_index(drop=True)
    begun, rows = time.time(), []
    for g in games.itertuples():
        if time.time() - begun > seconds:
            print("out of time, left out:", len(games) - len(rows))
            break
        try:
            game = G.Game.lab(g.game)
            if len(game.nodes) > 10000:
                rows.append((g.game, g.source, len(game.nodes), g.last, None, None))
                continue
            s = G.solve(game, inner=True)
            count = None if s.free is None else G._shares(game, s.used)[0] - s.free[0]
            rows.append((g.game, g.source, len(game.nodes), g.last, count, must_mix(game, s)))
        except (RuntimeError, ValueError, AssertionError) as e:
            print("left out:", g.game, str(e)[:100])
            rows.append((g.game, g.source, 0, g.last, None, None))
    d = pd.DataFrame(rows, columns=["game", "source", "nodes", "last", "rotations", "must_mix"])
    d.to_csv(RESULTS / "th06-older.csv", index=False, lineterminator="\n")
    d = d[d.rotations.notna()].assign(settled=lambda z: z["last"] <= 1e-12)
    for name, ok in (("no rotation", d.rotations == 0), ("one or more", d.rotations > 0)):
        k, n = int(d.settled[ok].sum()), int(ok.sum())
        print(f"{name}: settled {k} of {n} = {100 * k / n:.1f}% (98% band {100 * band(k, n)[0]:.1f} to {100 * band(k, n)[1]:.1f})")
    print(d.groupby(["source", d.rotations > 0, "must_mix", "settled"]).size().to_string())
    odd = d[d.settled != (d.rotations == 0)]
    print("Exceptions:\n" + odd.to_string())
    print("'needn't mix' would be wrong in", int((d.settled != (d.must_mix == 0)).sum()), "of", len(d), "; the count in", len(odd))


if __name__ == "__main__":
    what = sys.argv[1:] or [""]
    if what[0] == "forecast":
        forecast()
    elif what[0] == "read" and what[1:] in (["look"], ["test"]):
        if what[1] == "test" and not P.OPEN.exists():
            sys.exit("The test half is closed: no topics/theory/batch-01/OPEN.md")
        read(what[1])
    elif what[0] == "older":
        older(float(what[1]))
    else:
        sys.exit(__doc__)
