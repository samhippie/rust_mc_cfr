"""The test of follow-up F6: which small change makes an easy game a long one (topics/theory/side-2/F6.md).

    f6_test.py draw                     60 easy trees by lot -> results/f6-draws.csv
    f6_test.py told  PART PARTS         what the theory says about every change, before any run of a changed game -> HOME/told-PART.jsonl
    f6_test.py trees PART PARTS         the runs on trees  -> HOME/trees-PART.jsonl
    f6_test.py tables PART PARTS        the runs on tables -> HOME/tables-PART.jsonl
    f6_test.py twist PART PARTS         side line S3, long runs -> HOME/twist-PART.jsonl
    f6_test.py stop                     how far from the exact play is a run that stops at an error as large as the change -> HOME/stop.jsonl
    f6_test.py read                     -> results/f6-read.md, results/f6-cases.csv
Parts go on after a stop. With `trial` as a last word the trial's names and numbers are used."""
import csv
import json
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import binom

import f6_games as F
import f6_run as R
import f6_theory as T
import f6_trees as X

RESULTS = F.Path(__file__).resolve().parent.parent / "results"
TRIAL = sys.argv[-1] == "trial"
KIND = "trial" if TRIAL else "test"
EACH, SEEDS = (2, range(1_058_910, 1_058_912)) if TRIAL else (12, range(1_057_900, 1_057_910))       # trees a family. Generator seeds of the tables
TREE_SEED = 1_058_980 if TRIAL else 1_058_100                                                       # and of the changes of trees, one a tree
TREE_SIZES, TABLE_SIZES = (1e-2, 1e-3, 1e-4, 1e-5), (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
TWIST_SIZES = (10 ** -1.5, 1e-2, 10 ** -2.5)
TREE_MOST, TABLE_MOST, TWIST_MOST = 10_000, 30_000, 600_000
CELLS = [(k, on) for k in F.KINDS for on in F.KINDS[k]]
NOTHING = {("noise", "none"), ("unused", "both"), ("unused", "one"), ("seen-1", "one"), ("seen-both", "both"), ("apart", "both")}
MARKS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)
DRAWS = RESULTS / f"f6-draws{'-trial' if TRIAL else ''}.csv"
short = lambda v: [float(f"{x:.3g}") for x in v]


def file(what, part):
    return F.HOME / f"{what}{'-trial' if TRIAL else ''}-{part}.jsonl"


def rows(what):
    return [json.loads(x) for p in sorted(F.HOME.glob(f"{what}{'-trial' if TRIAL else ''}-[0-9]*.jsonl")) for x in open(p, encoding="utf-8")]


def names():
    with open(DRAWS, encoding="utf-8") as f:
        return [r["name"] for r in csv.DictReader(f) if r["became"] == "kept"]


def jobs():
    """(id, kind of change, change(size))"""
    for i, name in enumerate(names()):
        for kind in X.KINDS:
            f = lambda size, name=name, kind=kind, i=i: X.changed(name, kind, size, TREE_SEED + i)
            if f(0) is not None:
                yield name, kind, f
    for seed in SEEDS:
        for kind, on in CELLS:
            yield f"{on}:{seed}", kind, lambda size, e=F.easy(on, seed), kind=kind: F.changed(e, kind, size)


def add(path, r):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")


def curves(out):
    return {a: [c[0], short(c[1]), short(c[2])] for a, c in out.items()}


def band(v):
    """(median, low, high): exact, from order statistics, at least 95%"""
    v, n = np.sort(np.asarray(v, float)), len(v)
    k = int(binom.ppf(0.025, n, 0.5))                                       # the largest k with P(X < k) <= 0.025
    while k > 0 and binom.cdf(k - 1, n, 0.5) > 0.025:
        k -= 1
    return (float(np.median(v)), float(v[k - 1]), float(v[n - k])) if k > 0 else (float(np.median(v)), -np.inf, np.inf)


def show(b):
    return f"{b[0]:.3g} [{b[1]:.3g}, {b[2]:.3g}]"


# ------------------------------------------------------------------------------------------------ reading


def cases():
    told = {(r["game"], r["kind"]): r for r in rows("told")}
    out = []
    for r in rows("trees") + rows("tables"):
        base = r["runs"]["0"]
        for size, arms in r["runs"].items():
            for a, c in arms.items():
                for read in ("best", "last", "average"):
                    p, p0, most = R.passes(c, MARKS, read), R.passes(base[a], MARKS, read), TABLE_MOST if ":" in r["game"] and r["game"].split(":")[0] in F.USED else TREE_MOST
                    for e, n, n0 in zip(MARKS, p, p0):
                        out.append(dict(game=r["game"], kind=r["kind"], size=float(size), arm=a, read=read, error=e, easy=n0, passes=n or most + 1, capped=n is None, told=told[r["game"], r["kind"]]))
    return out


class Again:                                                                # a Told read back from its row
    def __init__(self, r):
        self.width, self.weak = r["width"], r["weak"]
    h = T.Told.h


def called(c):
    return T.long(T.wait(Again(c["told"]), c["arm"], c["size"], c["error"]), c["easy"])


def two(g, L):
    return g[L].mean(), (~g[~L]).mean()


def read():
    say, out = [], cases()
    tell = lambda *a: (say.append(" ".join(map(str, a))), print(*a))
    table = lambda c: c["game"].split(":")[0] in F.USED
    for c in out:
        c["long"] = c["easy"] is not None and T.long(c["passes"] - c["easy"], c["easy"])
        c["called"] = c["easy"] is not None and called(c)
    with open(RESULTS / f"f6-cases{'-trial' if TRIAL else ''}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["game", "kind", "size", "rule", "error", "easy_passes", "passes", "never", "width", "called"])
        w.writerows([c["game"], c["kind"], f"{c['size']:g}", c["arm"], f"{c['error']:g}", c["easy"] or "", c["passes"], int(c["capped"]), f"{c['told']['width']:.3g}", int(c["called"])]
                    for c in out if c["read"] == "best" and c["size"] > 0 and c["error"] in (1e-3, 1e-6, 1e-8))
    rng = np.random.default_rng(1_058_200)

    def score(S, title):
        L, g = np.array([c["long"] for c in S]), np.array([c["called"] for c in S])
        size = np.array([c["size"] for c in S])
        marks = {"any change": np.ones(len(S), bool), "ties": np.array([max(c["told"]["free"]) > 0 for c in S]), "play can move": np.array([any(c["told"]["moves"]) for c in S])}
        sizes = sorted(set(size))
        rivals = {f"{k}, sizes {lo:g} to {hi:g}": m & (size >= lo) & (size <= hi) for k, m in marks.items() for i, lo in enumerate(sizes) for hi in sizes[i:]}
        games = sorted({c["game"] for c in S})
        of = np.array([games.index(c["game"]) for c in S])
        count = lambda v: np.bincount(of, v, len(games))                    # by game: the four numbers each share is made of
        nL, nS = count(L), count(~L)
        a, b = count(g & L), count(~g & ~L)
        ra, rb = np.array([count(r & L) for r in rivals.values()]), np.array([count(~r & ~L) for r in rivals.values()])
        W = rng.multinomial(len(games), np.ones(len(games)) / len(games), 4000)
        ok = (W @ nL > 0) & (W @ nS > 0)
        W = W[ok]
        A, B = W @ a / (W @ nL), W @ b / (W @ nS)
        rival = (((W @ ra.T) / (W @ nL)[:, None] + (W @ rb.T) / (W @ nS)[:, None]) / 2).max(1)         # chosen anew in every redraw
        q = lambda v: tuple(np.quantile(v, (0.025, 0.975)))
        whole = (ra.sum(1) / nL.sum() + rb.sum(1) / nS.sum()) / 2
        best = int(np.argmax(whole))
        name = list(rivals)[best]
        lead = (a.sum() / nL.sum() + b.sum() / nS.sum()) / 2 - whole[best]
        tell(f"\n{title}: {len(S)} cases of {len(games)} games, {L.sum()} long, in {int((nL > 0).sum())} games")
        tell(f"  theory: long ones called {a.sum() / nL.sum():.2f} [{q(A)[0]:.2f}, {q(A)[1]:.2f}], short ones called short {b.sum() / nS.sum():.2f} [{q(B)[0]:.2f}, {q(B)[1]:.2f}]; called ones that are long {L[g].mean() if g.any() else 0:.2f}; right {(g == L).mean():.2f} (always 'short' would be {(~L).mean():.2f})")
        tell(f"  best rival, chosen on these cases: {name}: {ra[best].sum() / nL.sum():.2f} and {rb[best].sum() / nS.sum():.2f}. Lead of the theory in the mean of both {lead:.2f} [{q((A + B) / 2 - rival)[0]:.2f}, {q((A + B) / 2 - rival)[1]:.2f}]")
        for k in marks:
            i = max((i for i, n in enumerate(rivals) if n.startswith(k + ",")), key=lambda i: whole[i])
            tell(f"    best with '{list(rivals)[i]}': {ra[i].sum() / nL.sum():.2f} and {rb[i].sum() / nS.sum():.2f}")
        per = [np.mean((g == L)[of == i]) - np.mean((rivals[name] == L)[of == i]) for i in range(len(games))]
        tell(f"  game by game, share right, theory less rival: median {show(band(per))}")
        return q(A), q(B), q((A + B) / 2 - rival), int(L.sum()), int((nL > 0).sum())
    pick = lambda **k: [c for c in out if c["size"] > 0 and c["easy"] is not None and all(c[a] == b for a, b in k.items())]
    trees = [c for c in pick(read="best", error=1e-6) if not table(c)]
    a, b, lead, n, m = score(trees, "MAIN LINE, trees to 1e-6")
    yes, no = min(a[0], b[0]) > 0.7 and lead[0] > 0, min(a[1], b[1]) < 0.7 or lead[1] < 0
    tell("  ANSWER:", "UNDECIDED (too few long ones)" if n < 100 or m < 12 else "YES" if yes else "NO" if no else "UNDECIDED")
    for arm in R.ARMS:
        score([c for c in trees if c["arm"] == arm], f"no line, trees to 1e-6, {arm}")
    for kind in X.KINDS:
        S = [c for c in trees if c["kind"] == kind]
        tell(f"  {kind}: {len(S)} cases, long {sum(c['long'] for c in S)}, called {sum(c['called'] for c in S)}, both {sum(c['long'] and c['called'] for c in S)}; width above 0 in {len({c['game'] for c in S if c['told']['width'] > 0})} of {len({c['game'] for c in S})} trees")
    zero = [c for c in trees if c["told"]["width"] == 0]
    tell(f"  width 0: {len(zero)} cases, long {sum(c['long'] for c in zero)}: {sorted({(c['game'], c['kind'], c['size']) for c in zero if c['long']})[:8]}")
    for e in (1e-3, 1e-8):
        score([c for c in pick(read="best", error=e) if not table(c)], f"no line, trees to {e:g}")
    score([c for c in pick(read="best", error=1e-6) if table(c)], "no line, tables to 1e-6")

    tell("\nMAP, tables to 1e-6 (better of last and average): median over tables of passes over the easy game's, by size; > means that a run of the middle one or more never came")
    for kind, on in CELLS:
        for arm in R.ARMS:
            S = [c for c in pick(read="best", error=1e-6, kind=kind, arm=arm) if c["game"].startswith(on + ":")]
            tell(f"  {kind:10s}{on:5s}{arm:5s}", " ".join(f"{'>' if np.median([c['capped'] for c in S if c['size'] == z]) >= .5 else ''}{np.median([c['passes'] / c['easy'] for c in S if c['size'] == z]):7.3g}" for z in TABLE_SIZES))
    tell("MAP, trees to 1e-6: changes with width above 0, median and share of long ones, by size")
    for kind in X.KINDS:
        for arm in R.ARMS:
            S = [c for c in trees if c["kind"] == kind and c["arm"] == arm and c["told"]["width"] > 0]
            tell(f"  {kind:10s}{arm:5s}", " ".join(f"{np.median([c['passes'] / c['easy'] for c in S if c['size'] == z]):7.3g} ({np.mean([c['long'] for c in S if c['size'] == z]):.2f})" for z in TREE_SIZES) if S else "none")

    S = [c for c in pick(read="best", error=1e-6) if table(c) and (c["kind"], c["game"].split(":")[0]) in NOTHING and c["size"] < 0.05]
    share = np.mean([c["long"] for c in S])
    b = band([c["passes"] / c["easy"] for c in S])
    tell(f"\nS1, kinds that should do nothing, sizes up to 1e-2: long {share:.3f} of {len(S)}, passes over the easy game's {show(b)}: {'HOLDS' if share <= 0.05 and b[1] > 0.9 and b[2] < 1.1 else 'FAILS' if share > 0.1 else 'UNDECIDED'}")
    tell("S2, a tenth of the size: extra passes at 1e-4 over those at 1e-3, tables whose change should cost, without twist; by table and kind")
    for arm in R.ARMS:
        P = {(c["game"], c["kind"], c["size"]): c for c in pick(read="best", error=1e-6, arm=arm) if table(c) and (c["kind"], c["game"].split(":")[0]) not in NOTHING and c["kind"] != "twist"}
        v = []
        for g, k in sorted({(g, k) for g, k, _ in P}):
            x, y = P[g, k, 1e-3], P[g, k, 1e-4]
            if x["passes"] - x["easy"] >= 50 and not x["capped"]:
                v.append((y["passes"] - y["easy"]) / (x["passes"] - x["easy"]))
        b = band(v)
        tell(f"  {arm}: {show(b)}, {len(v)} pairs: {'HOLDS' if b[1] > 5 and b[2] < 15 else 'FAILS' if b[2] < 5 or b[1] > 15 else 'UNDECIDED'}")
    tell("S3, twist: power of 1 / size in the passes to 1e-5, from size 1e-2 to 10^-2.5. A run that ended before counts with its last look, which makes the power too small")
    T3 = rows("twist")
    for arm, read_by, low, high in (("half", "last", 1.6, 2.4), ("pull", "last", 0.8, 1.2), ("uc", "last", -9, 1.2), ("half", "average", None, None), ("half", "best", None, None)):
        v, never = [], 0
        for r in T3:
            c = [r["runs"][repr(z)][arm] for z in TWIST_SIZES[1:]]
            n = [R.passes(x, (1e-5,), read_by)[0] for x in c]
            never += None in n
            v.append(2 * np.log10((n[1] or c[1][0][-1]) / (n[0] or c[0][0][-1])))
        b = band(v)
        tell(f"  {arm}, {read_by}: {show(b)}, {never} of {len(v)} not to the end" + ("" if low is None else f": {'HOLDS' if b[1] > low and b[2] < high else 'FAILS' if b[2] < low or b[1] > high else 'UNDECIDED'}"))
    tell("S4, content with an error as large as the change: passes to error = size, over the easy game's to the same error, where the run to 1e-6 is long; trees")
    P = {(c["game"], c["kind"], c["size"], c["arm"], c["error"]): c for c in out if c["read"] == "best" and not table(c)}
    S = [P[g, k, z, arm, z] for (g, k, z, arm, e), c in P.items() if e == 1e-6 and c["long"] and z in (1e-3, 1e-4, 1e-5) and P[g, k, z, arm, z]["easy"]]
    b, share = band([c["passes"] / c["easy"] for c in S]), np.mean([c["long"] for c in S])
    tell(f"  {show(b)}, long {share:.2f} of {len(S)}: {'HOLDS' if b[2] < 1.5 and share <= 0.15 else 'FAILS' if b[1] > 1.5 or share > 0.3 else 'UNDECIDED'}; medians by size", {z: float(f"{np.median([c['passes'] / c['easy'] for c in S if c['size'] == z]):.3g}") for z in (1e-3, 1e-4, 1e-5)})
    tell("no line: the longest run over all sizes, by error asked (UC, trees and tables with width above 0): median extra passes, and over width / error")
    for e in (1e-3, 1e-4, 1e-5, 1e-6):
        by = {}
        for c in pick(read="best", error=e, arm="uc"):
            if c["told"]["width"] > 0:
                by.setdefault((c["game"], c["kind"]), []).append((c["passes"] - c["easy"], c["told"]["width"]))
        v = [(max(x for x, _ in w), w[0][1]) for w in by.values()]
        tell(f"  {e:g}: {np.median([x for x, _ in v]):.0f}, {np.median([x / (w / e) for x, w in v]):.2g}")
    tell("no line: extra passes over 1 / size, long and called runs that came, to 1e-6: median, typical miss from it, 9 of 10 within")
    for where, S in (("trees", trees), ("tables", [c for c in pick(read="best", error=1e-6) if table(c)])):
        for arm in R.ARMS:
            l = np.log10([(c["passes"] - c["easy"]) * c["size"] for c in S if c["arm"] == arm and c["long"] and c["called"] and not c["capped"]])
            tell(f"  {where} {arm}: x{10 ** np.median(l):.2f}, x{10 ** np.median(abs(l - np.median(l))):.1f}, x{10 ** np.quantile(abs(l - np.median(l)), .9):.0f} ({len(l)})")
    stop = F.HOME / f"stop{'-trial' if TRIAL else ''}.jsonl"
    if stop.exists():
        D = [json.loads(x) for x in open(stop, encoding="utf-8")]
        tell(f"no line: half prediction stopped at an error of 1e-4 with a change of 1e-4, tables whose change should cost: passes {show(band([d['passes'] for d in D]))}, share of play in another place than the exact solution's (the player further off) {show(band([d['far'] for d in D]))}, {len(D)} runs")
    (RESULTS / f"f6-read{'-trial' if TRIAL else ''}.md").write_text("```\n" + "\n".join(say) + "\n```\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    what = sys.argv[1]
    part, parts = map(int, sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1)
    if what == "draw":
        old = [] if TRIAL else [X.mark(T.G.Game.lab(r["name"])) for r in X.draw("trial", 3) if r["became"] == "kept"]      # no tree of the trial
        R_ = X.draw(KIND, EACH, old)
        with open(DRAWS, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["family", "draw", "name", "nodes", "half", "became"], lineterminator="\n")
            w.writeheader()
            w.writerows(R_)
        print({f: sum(r["became"] == "kept" for r in R_ if r["family"] == f) for f in X.FAMILIES}, len(R_), "draws")
    elif what == "told":
        done = {(r["game"], r["kind"]) for r in rows("told")}
        for i, (name, kind, f) in enumerate(jobs()):
            if i % parts == part and (name, kind) not in done:
                t0 = time.perf_counter()
                t = T.Told(f)
                add(file("told", part), dict(game=name, kind=kind, nodes=t.nodes, free=t.free, moves=t.moves, width=t.width, weak=t.weak, slide=t.slide, counts=t.counts, seconds=round(time.perf_counter() - t0, 3)))
    elif what in ("trees", "tables"):
        done, sizes, most = {(r["game"], r["kind"]) for r in rows(what)}, TREE_SIZES if what == "trees" else TABLE_SIZES, TREE_MOST if what == "trees" else TABLE_MOST
        todo = [j for j in jobs() if (j[0].split(":")[0] in F.USED) == (what == "tables")]
        for i, (name, kind, f) in enumerate(todo):
            if i % parts == part and (name, kind) not in done:
                got = R.runs([f(z) for z in (0, *sizes)], most)
                add(file(what, part), dict(game=name, kind=kind, runs={repr(z): curves(o) for z, o in zip((0, *sizes), got)}))
    elif what == "twist":
        done = {r["game"] for r in rows(what)}
        for i, seed in enumerate(SEEDS):
            if i % parts == part and f"both:{seed}" not in done:
                e = F.easy("both", seed)
                got = R.runs([F.changed(e, "twist", z) for z in (0, *TWIST_SIZES)], TWIST_MOST, stop=1e-9)
                add(file(what, part), dict(game=f"both:{seed}", runs={repr(z): curves(o) for z, o in zip((0, *TWIST_SIZES), got)}))
    elif what == "stop":
        path = F.HOME / f"stop{'-trial' if TRIAL else ''}.jsonl"
        for seed in list(SEEDS)[part::parts]:                               # the test ran `stop 0 2`, half of the tables, as the budget was nearly spent
            for kind, on in [c for c in CELLS if c not in NOTHING]:
                name, g = f"{on}:{seed}", F.changed(F.easy(on, seed), kind, 1e-4)
                s, exact = T.G.State(g, T.HALF), T.G.solve(g, inner=True)
                while s.t < 2000:
                    s.step()
                    x = g.plans(s.current())
                    if g.nash_conv(x) <= 1e-4 * g.range:
                        break
                usual = [slice(1, 1 + side.count[0]) for side in g.side]
                add(path, dict(game=name, kind=kind, passes=s.t, far=max(float(abs(x[p][u] - exact.x[p][u]).sum() / 2) for p, u in enumerate(usual))))
    elif what == "read":
        read()
