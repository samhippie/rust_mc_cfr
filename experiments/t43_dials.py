"""Topic 43, part 1 (part 2 is t43_part2.py): UC with a pooled gain of memory 100 (P100) on built games with two dials, flatness and the smallest share

    python experiments/t43_dials.py explore   draws 1 to 18: gain and memory, fixed weights, their swing, the raw ratio
                                              -> results/t43-explore.csv, t43-weights.csv, t43-moves.csv
    python experiments/t43_dials.py fresh     draws 101 to 120, 16 cells, four arms, a million iterations              -> results/t43-fresh.csv
    python experiments/t43_dials.py tables    both, and part 2 if it is there                                          -> results/t43-tables.md

Plan and amendments: research_topics_3/43-two-dials.md in claude-scratch. The games are the pilot's own (43-pilot/dials.py, imported). Trees, curves and restart
logs are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t43; a stopped stage goes on where it was. At most two lab processes at a time, at idle priority; `fresh` goes
down to one if the ML session's training slows by more than 5% beside it, and stops if it still does.

THE WORDS. Solved: the better of the answer's and the last iterate's NashConv is below 1e-11 (the payoffs' range is 1) at a checkpoint; `at` is the iterations at
the first such one, restart checks counted. Checkpoints: 60 a factor of ten in `fresh`, so neighbours are 3.9% apart; 40 in `explore`, 5.9%. In a ratio an unsolved
run counts as three times the budget. Checks (amendment 4): the restart checks from iteration 100 until the game is solved that have a projected point. Best: the
part of them where the projected point's error is below the average's and the last iterate's; one number a draw, then the mean over the draws.

t43-explore.csv and t43-fresh.csv, a row a run: rule, draw, flat, share (0: ordinary), copy (0: the tree as built; 1 and 2: G.nudge), at (empty if unsolved), end
(the error at the last checkpoint), checks and best (as above; best is empty without a check). `explore` has also part (alone: the gain without the pace, 100,000
iterations; paced: in UC, 300,000; fixed: weights set by hand, 300,000) and all_checks (from iteration 100, with or without a projected point).
t43-weights.csv, a row a rule and draw: over the first 2,000 passes without the first 100, the mean weight, the part of the weights
that are exactly 0, the median swing within 100 passes, and g.
t43-moves.csv, a row a class of move: the raw ratio of one pass over the infoset's median one, by the size of the pass's move over the usual one nearby.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/43-pilot")

import numpy as np
import pandas as pd

import t36_games as G
from dials import B, RSHALF, RULES, game, tree
from t34_runs import RESULTS
from t37_rare import processor

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t43")
LOGS = Path("D:/claud-ssd-scratch/randbats9/learn/runs")                    # read only: the ML session's
MOST, SLOWER = 2, 1.05                                                      # lab processes at a time; the training's seconds an iteration may grow by this
SOLVED = 1e-11

PACE = "/pace:0.1:undo/pacecap:100"
UC, P100 = RULES["UC"], f"pdcfr+/gainp:100:0.6:pooled{PACE}{B}"
assert UC == f"pdcfr+/gainp:10:0.6{PACE}{B}" and P100 == "pdcfr+/gainp:100:0.6:pooled/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"

FLATS, SHARES, FRESH = (1, .1, .01, .001), (0, .03, .003, .0003), range(101, 121)
ARMS = {"UC": (UC, 1), "P100": (P100, 1), "RSHALF": (RSHALF, 1), "UC, copy 2": (UC, 2)}
BUDGET = 1_000_000

DRAWS, FLATTEST = range(1, 19), (.001, 0)
CELLS = [(1, 0), (.1, 0), (.01, 0), (.001, 0), (1, .003), (1, .0003)]
ALONE = {"RSHALF": RSHALF, "UC": UC, **{f"gain {m}": f"pdcfr+/gainp:{m}:0.6{B}" for m in (10, 100, 1000)}, **{f"pooled {m}": f"pdcfr+/gainp:{m}:0.6:pooled{B}" for m in (10, 30, 100, 1000)}}
PACED = {"UC": UC, **{f"UC pooled {m}": f"pdcfr+/gainp:{m}:0.6:pooled{PACE}{B}" for m in (10, 30, 100, 300)}, "UC 100": f"pdcfr+/gainp:100:0.6{PACE}{B}",
         "UC fitskip": f"pdcfr+/gainp:10:0.6/fitskip{PACE}{B}", "UC 100 fitskip": f"pdcfr+/gainp:100:0.6/fitskip{PACE}{B}", "RSHALF": RSHALF}
WATCHED = ["gain 10", "pooled 10", "pooled 100", "gain 100"]                # the rules whose weights are logged


# ---------------------------------------------------------------- runs


def trees(kind, draws, cells, copy):
    """{the lab's name of the game: (draw, flat, share)}; the files are written if they aren't there. Copy 0 is the tree as built"""
    out = {}
    for f, s in cells:
        for n in draws:
            p = HOME / "trees" / f"{kind}-{n}-{f:g}-{s:g}-{copy}.tree"
            if not p.exists():
                raw = tree(game(n, f, s)[0])
                (G.nudge(raw, copy) if copy else raw).save(p.with_suffix(".tmp"))
                p.with_suffix(".tmp").replace(p)
            out[f"file:{p.as_posix()}"] = (n, f, s)
    return out


def lab(part, rule, games, steps, points, *more):
    """One lab process, one job. Its files are parts/PART.csv, .events and .json (when it ran and its processor seconds); a finished part isn't run again"""
    out, events, said = (HOME / "parts" / f"{part}.{x}" for x in ("csv", "events", "json"))
    if not out.exists():
        tmp, etmp = out.with_suffix(".csv-tmp"), out.with_suffix(".events-tmp")
        for f in (tmp, etmp):
            f.unlink(missing_ok=True)
        start = time.time()
        p = subprocess.Popen([G.LAB, "run", "--games", ",".join(games), "--algos", rule, "--est", "full", "--steps", str(steps), "--points", str(points), "--jobs", "1",
                              "--events", str(etmp), "--out", str(tmp), *more], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=G.IDLE)
        err = p.communicate()[1]
        if p.returncode:
            raise RuntimeError(f"{part}: {err[-400:]}")
        said.write_text(json.dumps(dict(start=start, end=time.time(), cpu=processor(p), runs=len(games))))
        etmp.replace(events)
        tmp.replace(out)                                                    # last: its being there means the part is whole
    return out, events


def checks(e):
    """A run's log: the checks from iteration 100, those with a projected point, and the part of these where that point is the best (amendment 4)"""
    e = e[e.step >= 100]
    assert e.iterate.notna().all()                                          # so the comparison is with both
    there, best = e.extrapolated.notna(), e.extrapolated < e[["average", "iterate"]].min(axis=1)
    return len(e), int(there.sum()), best.sum() / there.sum() if there.any() else np.nan


def measure(part, games):
    """A row a run of a finished part"""
    d, e = pd.read_csv(HOME / "parts" / f"{part}.csv"), pd.read_csv(HOME / "parts" / f"{part}.events")
    assert set(d.game) == set(games), part
    d["error"] = d[["nash_conv", "nash_conv_last"]].min(axis=1)
    rows = []
    for g, x in d.groupby("game", sort=False):
        at = x.steps[x.error < SOLVED].min()
        assert pd.isna(at) or at == x.steps.max()                           # --stop ended it there, and its log too
        rows.append((*games[g], at, x.error.iloc[-1], *checks(e[e.game == g])))
    return pd.DataFrame(rows, columns=["draw", "flat", "share", "at", "end", "all_checks", "checks", "best"])


# ---------------------------------------------------------------- the ML session's training


def training():
    """The newest log's iterations: when each ended (counted back from the file's last change) and its seconds; empty if nothing was logged in the last 5 minutes"""
    p = max(LOGS.glob("*/log.jsonl"), key=lambda x: x.stat().st_mtime)
    end, d = p.stat().st_mtime, pd.DataFrame([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.endswith("}")])
    if time.time() - end > 300 or d.empty:
        return pd.DataFrame(columns=["run", "iter", "ended", "iter_s"])
    gap = d.secs.diff().where(d.secs.diff() > 0, d.iter_s)                  # a run taken up again starts its clock at 0
    d["ended"] = end - (gap.sum() - gap.cumsum())
    return d.assign(run=p.parent.name)[["run", "iter", "ended", "iter_s"]]


def beside(start, end=None):
    """The training's iterations that lay wholly between two times"""
    t = training()
    return t[(t.ended - t.iter_s >= start) & (t.ended <= (end or time.time()))]


# ---------------------------------------------------------------- draws 1 to 18


def watch(name):
    """The state of every infoset after each of the first 2,000 passes, on the flattest cell"""
    f, games = HOME / "parts" / f"watch-{WATCHED.index(name)}.diag", trees("e", DRAWS, [FLATTEST], 0)
    if not (HOME / "parts" / f"watch-{WATCHED.index(name)}.csv").exists():
        f.unlink(missing_ok=True)                                           # the lab adds to it
    lab(f"watch-{WATCHED.index(name)}", ALONE[name], games, 2000, 2, "--diag", str(f), "--diag-every", "1")
    d = pd.read_csv(f)
    assert set(d.game) == set(games) and not d.duplicated(["game", "step", "infoset"]).any()
    return d.assign(draw=d.game.map(lambda g: games[g][0]))


def weights(logs):
    """How the weights and g move after the first 100 passes; and each infoset's mean weight"""
    rows, means = [], {}
    for name, d in logs.items():
        for n, w in d[d.step > 100].groupby("draw"):
            s, g = (w.pivot(index="step", columns="infoset", values=x) for x in ("scale", "g"))
            swing = (s.rolling(100).max() - s.rolling(100).min()).median().mean()
            rows.append((name, n, s.mean().mean(), (s == 0).mean().mean(), swing, (g.quantile(.95) / g.quantile(.05).clip(lower=1e-12)).median(), g.median().median()))
            means[name, n] = s.mean()
    return pd.DataFrame(rows, columns=["rule", "draw", "weight", "zero", "swing", "g_spread", "g"]), means


def moves(d):
    """The gain's running mean of memory 10 taken apart again: one pass's ratio of the regrets' to the strategy's move, by the size of the strategy's move.
    r: over the infoset's median ratio (of those above 0). u: the move over the median of the 61 passes around it"""
    out = []
    for _, q in d.groupby(["draw", "infoset"]):
        q = q.sort_values("step")
        k, x, st = q.k.values, q.sigma.astype(str).str.split(";").str[-1].astype(float).values, q.step.values
        j = np.arange(3, len(k))
        j = j[st[j] > 200]
        raw, dx = 10 * k[j] - 9 * k[j - 1], np.abs(x[j - 1] - x[j - 2])
        near = np.array([np.median(dx[max(0, a - 30):a + 31]) for a in range(len(dx))])
        ok = (near > 0) & (dx > 0)
        out.append(pd.DataFrame({"u": dx[ok] / near[ok], "r": raw[ok] / np.median(raw[raw > 1e-12])}))
    a = pd.concat(out)
    edges = [0, .05, .1, .2, .5, 1, 2, np.inf]
    t = a.groupby(pd.cut(a.u, edges), observed=True).r.agg(passes="size", cut=lambda v: (v <= 1e-9).mean(), median=lambda v: v[v > 1e-9].median(), q90=lambda v: v.quantile(.9))
    small = a.u <= a.u.quantile(.1)
    r = a.r.clip(lower=0)
    t = t.reset_index(names="move").astype({"move": str})
    t["part_of_sum"] = r.groupby(pd.cut(a.u, edges), observed=True).sum().values / r.sum()
    return pd.concat([t, pd.DataFrame([dict(move="smallest 10%", passes=small.sum(), cut=(a.r[small] <= 1e-9).mean(), median=a.r[small & (a.r > 1e-9)].median(),
                                            q90=a.r[small].quantile(.9), part_of_sum=r[small].sum() / r.sum())])], ignore_index=True)


def signal(name, values):
    """The file /guessat reads: {draw: a weight an infoset}, under the lab's names of the games"""
    p, names = HOME / "signal" / f"{name}.tsv", {n: g for g, (n, _, _) in trees("e", DRAWS, [FLATTEST], 0).items()}
    p.write_text("".join(f"{names[n]}\t{i}\t{float(v)}\n" for n, w in values.items() for i, v in w.items()))
    return p


def explore():
    trees("e", DRAWS, CELLS + [(.001, .003)], 0)                            # here, so that no two threads write one
    with ThreadPoolExecutor(MOST) as pool:
        logs = dict(zip(WATCHED, pool.map(watch, WATCHED)))
        t, means = weights(logs)
        t.to_csv(RESULTS / "t43-weights.csv", index=False)
        moves(logs["gain 10"]).to_csv(RESULTS / "t43-moves.csv", index=False)
        del logs

        ten = {n: means["gain 10", n] for n in DRAWS}
        FIXED = {**{f"fixed at {a}'s mean": {n: means[a, n] for n in DRAWS} for a in ("gain 10", "pooled 100", "gain 100")},
                 "fixed, one weight: gain 10's mean": {n: m * 0 + m.mean() for n, m in ten.items()},
                 "fixed, random 0 to 1": {n: m * 0 + np.random.default_rng(n).uniform(0, 1, len(m)) for n, m in ten.items()}}
        jobs = [("alone", a, r, CELLS, 100_000, ()) for a, r in ALONE.items()] + [("paced", a, r, CELLS + [(.001, .003)], 300_000, ()) for a, r in PACED.items()]
        jobs += [("fixed", a, ALONE[a], [FLATTEST], 300_000, ()) for a in ("gain 10", "pooled 100", "RSHALF")]
        jobs += [("fixed", a, "pdcfr+/guessat" + B, [FLATTEST], 300_000, ("--pace-signal", str(signal(f"fixed-{i}", v)))) for i, (a, v) in enumerate(FIXED.items())]

        def one(j):
            i, (part, name, rule, cells, steps, more) = j
            games = trees("e", DRAWS, cells, 0)
            lab(f"explore-{part}-{i}", rule, games, steps, 40, "--stop", f"{SOLVED:g}", *more)
            return measure(f"explore-{part}-{i}", games).assign(part=part, rule=name, copy=0)
        d = pd.concat(pool.map(one, enumerate(jobs)), ignore_index=True)
    d[["part", "rule", "draw", "flat", "share", "copy", "at", "end", "all_checks", "checks", "best"]].to_csv(RESULTS / "t43-explore.csv", index=False)
    print(f"explore: {len(d)} runs, {spent('explore-') + spent('watch-'):.0f} core-seconds")


# ---------------------------------------------------------------- draws 101 to 120


def parts():
    """{part: (arm, cell)}, a part being 20 games"""
    return {f"fresh-{list(ARMS).index(a)}-{f:g}-{s:g}": (a, (f, s)) for f in FLATS for s in SHARES for a in ARMS}


def spent(what):
    return sum(json.loads(f.read_text())["cpu"] for f in (HOME / "parts").glob(f"{what}*.json"))


def fresh():
    todo, limit, going, start = [p for p in parts() if not (HOME / "parts" / f"{p}.csv").exists()], MOST, {}, time.time()
    before = training()
    before = before[before.ended <= start].tail(8)
    usual, since, now, looked = before.iter_s.median(), start, [], start
    for k in {k for _, k in ARMS.values()}:
        trees("f", FRESH, [(f, s) for f in FLATS for s in SHARES], k)       # here, so that no two threads write one
    print(f"fresh: {len(todo)} of {len(parts())} parts to run; the training: " + (f"{before.run.iloc[-1]}, {usual:.2f} s an iteration (the last {len(before)})" if len(before) else "none"), flush=True)

    def one(part):
        arm, cell = parts()[part]
        rule, copy = ARMS[arm]
        lab(part, rule, trees("f", FRESH, [cell], copy), BUDGET, 60, "--stop", f"{SOLVED:g}")

    with ThreadPoolExecutor(MOST) as pool:
        while todo or going:
            for f in [f for f in going if f.done()]:
                print(f"  {going.pop(f)} done, {time.time() - start:.0f} s", flush=True)
                f.result()
            if time.time() - looked > 10:
                now, looked = beside(since), time.time()
            if len(now) and (not len(before) or now.run.iloc[0] != before.run.iloc[-1]) and todo:
                print(f"  stopping before {len(todo)} parts: a new training, {now.run.iloc[0]}, and nothing to compare its speed with yet", flush=True)
                todo, limit = [], None
            elif len(before) and len(now) >= 2 and now.iter_s.median() > SLOWER * usual and limit:
                limit, since = limit - 1, time.time()
                print(f"  training at {now.iter_s.median():.2f} s an iteration: {limit} at a time from here", flush=True)
            if limit == 0 and not going:
                sys.exit(f"stopped before {len(todo)} parts: the training is slower even beside one process")
            while todo and len(going) < limit:
                part = todo.pop(0)
                going[pool.submit(one, part)] = part
            time.sleep(.2)
    end, during = time.time(), beside(start)
    if limit is None:
        sys.exit("not complete: call again")
    if len(during):
        print(f"the training beside the stage: {during.iter_s.median():.2f} s an iteration, {len(during)} whole ones: {during.iter_s.round(1).tolist()}")
    d = []
    for part, (arm, cell) in parts().items():
        rule, copy = ARMS[arm]
        d.append(measure(part, trees("f", FRESH, [cell], copy)).assign(rule=arm.split(",")[0], copy=copy))
    d = pd.concat(d, ignore_index=True)
    assert len(d) == len(ARMS) * len(FLATS) * len(SHARES) * len(FRESH)
    d[["rule", "draw", "flat", "share", "copy", "at", "end", "checks", "best"]].to_csv(RESULTS / "t43-fresh.csv", index=False)
    print(f"fresh: {len(d)} runs, {end - start:.0f} s, {spent('fresh-'):.0f} core-seconds")


# ---------------------------------------------------------------- tables


def grid(head, lines):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, x)) + " |" for x in lines), ""]


def checkpoint(at, points=60):
    """The checkpoint a run's row belongs to: a row is up to a few iterations past it, because restart checks count too"""
    all_ = np.unique(np.round(10 ** (np.arange(0, 7 * points) / points)))
    return all_[np.searchsorted(all_, at, side="right") - 1]


def band(x, how=np.median, times=10_000):
    """5% and 95% of `how` over resamplings of the draws; x: a row a draw (and a column a cell, which stay together)"""
    x = np.asarray(x, float)
    pick = np.random.default_rng(43).integers(0, len(x), (times, len(x)))
    return np.quantile(how(x[pick].reshape(times, -1), axis=1), [.05, .95])


def number(x):
    return "" if pd.isna(x) else f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def iterations(x):
    """A median; where it falls among the unsolved runs it isn't a number of iterations"""
    return number(x) if x <= BUDGET else "over 1,000,000"


def cell_name(f, s):
    return [f"{f:g}", f"{s:g}" if s else "ordinary"]


def against(t, arm, cells):
    """The ratio to UC, copy 1, in the same game: the median, its band, and the draws faster, at the same checkpoint and slower, and those neither solves"""
    a, b = (np.stack([t[x][c].values for c in cells], axis=1) for x in (arm, "UC"))
    r, i, j = a / b, checkpoint(a), checkpoint(b)
    lo, hi = band(r)
    open_ = ((a > BUDGET) & (b > BUDGET)).sum()
    return np.median(r), f"{number(lo)} to {number(hi)}", f"{(i < j).sum()} / {(i == j).sum()} / {(i > j).sum()}", open_


def best(d, arm, cells):
    """Amendment 4: the mean over the draws of the part of the checks where the projected point is the best, with its band"""
    x = pd.concat([d[(d.arm == arm) & (d.flat == f) & (d["share"] == s)] for f, s in cells])
    y = x.best.dropna()
    if y.empty:
        return "no check", "", f"0 of {len(x)}", "0"
    lo, hi = band(y, np.mean)
    return f"{y.mean():.1%}", f"{lo:.1%} to {hi:.1%}", f"{len(y)} of {len(x)}", number(x.checks.median())


def fresh_tables():
    d = pd.read_csv(RESULTS / "t43-fresh.csv")
    d["arm"] = d.rule.where(d["copy"] == 1, d.rule + ", copy " + d["copy"].astype(str))
    d["t"] = d["at"].fillna(3 * BUDGET)
    t = {(a): {c: x.set_index("draw").t.reindex(FRESH) for c, x in y.groupby(["flat", "share"])} for a, y in d.groupby("arm")}
    cells, others = [(f, s) for f in FLATS for s in SHARES], [a for a in ARMS if a != "UC"]
    assert all(x.notna().all() for y in t.values() for x in y.values())

    out = ["## Fresh draws 101 to 120", "", "Median iterations to 1e-11, and in brackets how many of the 20 games are solved within a million.", ""]
    out += grid(["Flatness", "Share", *ARMS], [[*cell_name(*c), *(f"{iterations(t[a][c].median())} ({(t[a][c] <= BUDGET).sum()})" for a in ARMS)] for c in cells])
    out += ["The ratio to UC's iterations (copy 1) in the same game: the median over the 20 draws, 5% to 95% of 10,000 resamplings of the draws, and how many draws are faster / at the same "
            "checkpoint / slower than UC. An unsolved run counts as 3,000,000. Neither: games that both leave unsolved, whose ratio is 1 by that rule.", ""]
    lines = []
    for c in cells:
        row = cell_name(*c)
        for a in others:
            m, b, n, neither = against(t, a, [c])
            row += [f"**{number(m)}** ({b})", n + (f"; neither {neither}" if neither else "")]
        lines.append(row)
    out += grid(["Flatness", "Share", *(x for a in others for x in (a, "faster / same / slower"))], lines)

    out += ["### P1, the cause", "", "Flatness 0.001, ordinary shares, the median ratio to UC. The plan's lines: at most 0.2; against it: more than 0.5.", ""]
    out += grid(["", "Median ratio", "90% band", "Faster / same / slower"], [[a, number(m), b, n] for a in others for m, b, n, _ in [against(t, a, [(.001, 0)])]])
    out += ["### P2, the price", "", "Flatness 1, shares 0.003 and 0.0003. The plan's lines: a median ratio of at most 2; against it: more than 5, or two more unsolved games than UC over the two cells "
            "together.", ""]
    two, lines = [(1, .003), (1, .0003)], []
    for name, cs in (("0.003", two[:1]), ("0.0003", two[1:]), ("both", two)):
        unsolved = {a: sum((t[a][c] > BUDGET).sum() for c in cs) for a in ARMS}
        lines += [[name, a, number(m), b, n, neither, f"{unsolved[a]} of {20 * len(cs)}", f"{unsolved['UC']}", f"{unsolved[a] - unsolved['UC']:+d}"] for a in others for m, b, n, neither in [against(t, a, cs)]]
    out += grid(["Share", "", "Median ratio", "90% band", "Faster / same / slower", "Neither solves", "Unsolved", "UC's", "More than UC"], lines)
    out += ["**Looked at afterwards, not in the plan:** the spread behind the median ratios. In brackets the draws of 20 that are more than twice and more than five times as slow as UC; then the games "
            "solved within 300,000, the budget of the exploring runs.", ""]
    lines = []
    for c in cells:
        x = {a: t[a][c] / t["UC"][c] for a in ("P100", "UC, copy 2")}
        lines.append([*cell_name(*c), *(f"{number(y.quantile(.25))} to {number(y.quantile(.75))}, at most {number(y.max())} ({(y > 2).sum()}, {(y > 5).sum()})" for y in x.values()),
                      " / ".join(str((t[a][c] <= 300_000).sum()) for a in ("UC", "P100", "UC, copy 2"))])
    out += grid(["Flatness", "Share", "P100: quartiles", "UC, copy 2: quartiles", "Solved within 300,000: UC / P100 / UC, copy 2"], lines)
    out += ["### P3, the way it works", "", "Flatness 0.001: the part of the checks where the projected point is the best, the mean over the draws that have such a check. The plan's lines: P100 at "
            "least 25% and UC under 10%; against it: P100 under 10%. It doesn't name the shares; the pilot's numbers behind the lines came from ordinary ones.", ""]
    flat = [(.001, s) for s in SHARES]
    out += grid(["Share", "", "Projected point best", "90% band", "Draws with a check", "Checks a draw, median"],
                [[cell_name(*cs[0])[1] if len(cs) == 1 else "all four", a, *best(d, a, cs)] for cs in [[c] for c in flat] + [flat] for a in ARMS])
    out += ["The same in every cell, the means only.", ""]
    out += grid(["Flatness", "Share", *ARMS], [[*cell_name(*c), *(best(d, a, [c])[0] for a in ARMS)] for c in cells])
    out += ["### The control", "", "UC on rounding copy 2 against copy 1 is the row or column `UC, copy 2` above. By the three measures: "
            f"P1's cell {number(against(t, 'UC, copy 2', [(.001, 0)])[0])}; P2's cells {number(against(t, 'UC, copy 2', two[:1])[0])} and {number(against(t, 'UC, copy 2', two[1:])[0])}, "
            f"{sum((t['UC, copy 2'][c] > BUDGET).sum() for c in two) - sum((t['UC'][c] > BUDGET).sum() for c in two):+d} unsolved; P3 {best(d, 'UC, copy 2', [(.001, 0)])[0]} on ordinary shares, "
            f"{best(d, 'UC, copy 2', flat)[0]} on all four.", ""]
    return out


def explore_tables():
    d = pd.read_csv(RESULTS / "t43-explore.csv")
    out = ["## Exploring: draws 1 to 18", "", "**Exploring only.** P100 was chosen from these tables, so they say nothing about how good it is. The trees as built, without a rounding copy.", ""]
    x = d[(d.part == "fixed")].assign(t=lambda y: y["at"].fillna(9e5)).groupby("rule", sort=False)
    out += ["**Weights that stand still** (`/guessat`), flatness 0.001, ordinary shares, budget 300,000. `gain 10` is UC's gain without its pace.", ""]
    out += grid(["Weights", "Median iterations", "Slowest draw", "Projected point best"], [[a, number(y.t.median()), number(y.t.max()), f"{y.best.mean():.1%}"] for a, y in x])
    w = pd.read_csv(RESULTS / "t43-weights.csv").groupby("rule", sort=False)[["weight", "zero", "swing", "g_spread", "g"]].median()
    out += ["**How the weights move**, the same games, passes 101 to 2,000, the median over the draws. Swing: the largest minus the smallest weight within 100 passes, the median over the passes, the mean "
            "over the infosets.", ""]
    out += grid(["Rule", "Mean weight", "Part that is exactly 0", "Swing within 100 passes", "g, 95% over 5%", "g, median"], [[a, *(f"{v:.3f}" for v in r)] for a, r in w.iterrows()])
    m = pd.read_csv(RESULTS / "t43-moves.csv")
    out += ["**One pass's ratio** of the regrets' move to the strategy's, over the infoset's median, by the size of the strategy's move over the usual one nearby. `gain 10`, the same games, from pass 200.", ""]
    out += grid(["Move", "Passes", "Cut to 0", "Median of those above 0", "90% quantile", "Part of the sum of all ratios"],
                [[r.move, f"{r.passes:,}", f"{r.cut:.1%}", f"{r['median']:.2f}", f"{r.q90:.2f}", f"{r.part_of_sum:.1%}"] for _, r in m.iterrows()])
    for part, budget, title in (("paced", 300_000, "**Pooling and memory in UC**, budget 300,000."), ("alone", 100_000, "**Pooling and memory without the pace**, budget 100,000 (UC and RSHALF beside it).")):
        x = d[d.part == part].assign(t=lambda y: y["at"].fillna(3 * budget))                                     # noqa: B023
        cells, rules = list(dict.fromkeys(zip(x.flat, x["share"]))), list(dict.fromkeys(x.rule))
        p, head = x.set_index(["rule", "flat", "share", "draw"]).sort_index(), ["Rule", *(", ".join(cell_name(*c)) for c in cells)]
        out += [title + " Flatness, share: the median iterations, and in brackets how many of 18 are solved.", ""]
        out += grid(head, [[a, *(f"{number(p.t[a, f, s].median()) if p.t[a, f, s].median() <= budget else 'over ' + number(budget)} ({p['at'][a, f, s].notna().sum()})" for f, s in cells)] for a in rules])
        out += [f"The median ratio to UC in the same game, an unsolved run counting as {3 * budget:,}.", ""]
        out += grid(head, [[a, *(f"{(p.t[a, f, s] / p.t['UC', f, s]).median():.2f}" for f, s in cells)] for a in rules])
        out += ["The projected point is the best, the mean over the draws.", ""]
        out += grid(head, [[a, *(f"{p.best[a, f, s].mean():.0%}" if p.best[a, f, s].notna().any() else "" for f, s in cells)] for a in rules])
    return out


def tables():
    out = ["# Topic 43, part 1: tables", "", "Made by `python experiments/t43_dials.py tables`; the words are explained in that script. The plan's lines stand beside the numbers; nothing here is judged.", "",
           "The clock is the first checkpoint below 1e-11. Checkpoints are 60 a factor of ten, the same for every rule: neighbours are 3.9% apart, so one ratio is known to about 4%.", ""]
    out += fresh_tables() + explore_tables()
    if (RESULTS / "t43-b.csv.gz").exists():
        import t43_part2
        out += t43_part2.section()
    (RESULTS / "t43-tables.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    for x in ("trees", "parts", "signal"):
        (HOME / x).mkdir(parents=True, exist_ok=True)
    G.idle()
    dict(explore=explore, fresh=fresh, tables=tables)[sys.argv[1]]()
