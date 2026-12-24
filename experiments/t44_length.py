"""Topic 44, part 1: does the error of sampled learning grow with a game's length when the work per tree node is held equal?

    python experiments/t44_length.py seeds     20 unused duel seeds from 44001 on (names, topic 31's seeds, the wiki's lists, trees)
    python experiments/t44_length.py cost      one duel seed at 2 to 5 stages, all of its runs: sizes, speed, what all 20 will take
    python experiments/t44_length.py chain     P1, P1b, P2 and the control: draws 101 to 140 at 4 to 8 stages
    python experiments/t44_length.py duel      P3, P3b and the control: the 20 duels at 2 to 5 stages
    python experiments/t44_length.py beside    added after the results: arm P1c, see below
    python experiments/t44_length.py check     nodes counted from the files, the work reached, uniform play against a second calculation, reruns bit for bit
    python experiments/t44_length.py tables    results/t44-length.csv, t44-length-tables.md

Plan and amendments 3 to 5: research_topics_3/44-length-and-memory.md in claude-scratch. The chain games are the pilot's own (44-pilot/chain.py, imported): choices
seen, twist 1, win or loss. The duels are the lab's, named as in t31_length.py. `chain`, `duel` and `beside` start no new part after 50 seconds: call them again until
they say "all done". Parts and trees are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t44/length. Two lab processes of one job at a time, at idle priority; nothing starts while
the ML session's training runs (a log.jsonl written in the last 3 minutes), or after 40 core-minutes.

THE WORDS. Work: nodes visited over the tree's nodes. A traversal (`steps`) is one player's. Batch B: B traversals a player are one iteration of the discount clock, so
an iteration is 2B steps. `batches` = steps / B, as the plan counts them; the clock has made half as many iterations. A checkpoint is the first traversal at or past the
target, so a run can end inside a batch.

ARMS. P1: the lab's recommended sampled rule, batch 1,000. P1b: the same with batch 0.15 traversals a node, rounded to tens, at least 10. DCFR: full passes, 15 of them
are work 30. On the duels P1 and P1b are what the plan calls P3 and P3b.
P1c, no part of the plan and added after its results were seen: a traversal of a longer game visits more nodes, so at equal work P1b makes fewer batches in longer games
(20 at four stages, 11 at eight). P1c is run at the longest length only, with the batch that gives as many batches as P1b has at the shortest. It has no verdict.

SET BEFORE THE RUNS. The verdict is on random seed 1; seed 2 is the control and is shown beside it. The number: the average strategy's NashConv (`nash_conv`), median
over the games at the longest length over the median at the shortest, at work 30. Band: 5% to 95% of 10,000 redrawings of the games, the same games at both lengths.

t44-length.csv, a row a run and checkpoint: game, family, draw (the duel's seed), stages, nodes, arm, seed (0: DCFR), batch, target, steps, touches, work, batches,
nash_conv, nash_conv_last, uniform (uniform play's NashConv, exact: the average after one full pass of CFR), seconds.
"""
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")

import numpy as np
import pandas as pd

import t36_games as G
from chain import LAB, SAMPLED, moves, write
from t31_length import name as duel_name
from t37_rare import processor

ROOT = Path(__file__).resolve().parent.parent
RESULTS, HOME = ROOT / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t44/length")
RUNS = Path("D:/claud-ssd-scratch/randbats9/learn/runs")                    # read only: the ML session's
WIKI = Path("C:/Users/Sam/repos/claude-scratch/wiki/games")
DRAWS, LENGTHS, STAGES, SEEDS = range(101, 141), (4, 5, 6, 7, 8), (2, 3, 4, 5), "1-2"
ARMS, WORK, MOST = ("P1", "P1b", "DCFR"), (10, 30), 40 * 60
RULE, EST, BATCH = SAMPLED
assert (RULE, EST, BATCH) == ("dcfr:2:0.5:1", "os:0.6+even:all/predict", "1000/hold:10")
BEGUN = time.time()


# ---------------------------------------------------------------- runs


def training():
    """Seconds since the ML session's newest log line"""
    return time.time() - max(p.stat().st_mtime for p in RUNS.glob("*/log.jsonl"))


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "parts").glob("*.json"))


def lab(part, games, *more):
    """One lab process, one job; a finished part isn't run again. {part}.csv is there only when the part is whole"""
    out = HOME / "parts" / f"{part}.csv"
    if not out.exists():
        if training() < 180:
            raise SystemExit("a training is running: nothing started")
        if spent() > MOST:
            raise SystemExit("40 core-minutes are used up")
        tmp = out.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        start = time.time()
        p = subprocess.Popen([LAB, "run", "--games", ",".join(games), *map(str, more), "--jobs", "1", "--out", str(tmp)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True, creationflags=G.IDLE)
        err = p.communicate()[1]
        if p.returncode:
            raise RuntimeError(f"{part}: {err[-400:]}")
        out.with_suffix(".json").write_text(json.dumps(dict(start=start, wall=time.time() - start, cpu=processor(p))))
        tmp.replace(out)
    return pd.read_csv(out, comment="#")


def batch(arm, nodes):
    if arm == "P1c":                                                        # nodes and nodes a traversal at the shortest length, nodes a traversal here
        short, before, here = {524285: (2045, 10, 18), 1628717: (941, 8, 17)}[nodes]
        return 10 * round(batch("P1b", short) * (nodes / here) / (short / before) / 10)
    return 1000 if arm == "P1" else max(10, 10 * round(0.15 * nodes / 10))


def options(arm, nodes):
    if arm == "uniform":
        return "--algos", "cfr", "--est", "full", "--steps", 1
    if arm == "DCFR":
        return "--algos", "dcfr", "--est", "full", "--steps", WORK[1] // 2, "--first", WORK[0] // 2, "--points", 1
    return ("--algos", RULE, "--est", EST, "--batch", f"{batch(arm, nodes)}/hold:10", "--seeds", SEEDS, "--touches", WORK[1] * nodes, "--first", WORK[0] * nodes, "--points", 1)


def together(parts):
    """Two at a time, the largest first; no new one after 50 seconds. Says whether all are there"""
    def go(p):
        if time.time() - BEGUN < 50 or (HOME / "parts" / f"{p[0]}.csv").exists():
            lab(*p)
            return True
        return False
    with ThreadPoolExecutor(2) as pool:
        done = list(pool.map(go, parts))
    print(f"{sum(done)} of {len(done)} parts there, {spent() / 60:.1f} core-minutes so far, {time.time() - BEGUN:.0f} s" + (": all done" if all(done) else ""), flush=True)
    return all(done)


# ---------------------------------------------------------------- the games


def header(path):
    with open(path, "rb") as f:
        b = f.read(40)
    assert b[:8] == b"CFRTREE1"
    return np.frombuffer(b[8:], "<u8")                                      # the name's length, nodes, links, infosets


def chain_files(build=True):
    """{(draw, stages): (the lab's name of the game, nodes)}; writes the trees that aren't there (0.7 GB, deleted after the runs)"""
    out = {}
    (HOME / "trees").mkdir(parents=True, exist_ok=True)
    for n in LENGTHS:
        for d in DRAWS:
            p = HOME / "trees" / f"chain-{d}-{n}.tree"
            if build and not p.exists():
                write(p.with_suffix(".tmp"), moves(d), n)
                p.with_suffix(".tmp").replace(p)
            out[d, n] = f"file:{p.as_posix()}", size(n, 1)
    return out


def chosen():
    return json.loads((HOME / "seeds.json").read_text())


def duel_files(seeds):
    """{(seed, stages): (name, nodes)}, nodes from `lab info`"""
    names = {(s, n): duel_name(s, n) for n in STAGES for s in seeds}
    f = HOME / "duel-nodes.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    if missing := [x for x in names.values() if x not in have]:
        for line in subprocess.run([LAB, "info", *missing], capture_output=True, text=True, check=True, creationflags=G.IDLE).stdout.splitlines()[1:]:
            x = line.split(", ")
            have[x[0]] = int(x[1])
        f.write_text(json.dumps(have))
    return {k: (x, have[x]) for k, x in names.items()}


def tree_hash(name):
    import t25_curve
    return t25_curve.tree_id(name)[0][:16]


def seeds():
    """The first 20 seeds from 44001 whose duels aren't named in a result file, in topic 31's tables or in the wiki, and whose trees at 2 to 4 stages aren't used"""
    import t35_games
    names, trees, stored = t35_games.used(), set(), set()
    for p in [*RESULTS.rglob("*.csv"), *RESULTS.rglob("*.csv.gz")]:
        if p.name.startswith("t44"):
            continue
        c = pd.read_csv(p, nrows=0, comment="#").columns
        if "tree" in c:
            trees |= {str(x)[:16] for x in pd.read_csv(p, usecols=["tree"], comment="#").tree.dropna()}
        if p.name.startswith("t31") and "seed" in c:
            stored |= set(pd.read_csv(p, usecols=["seed"], comment="#").seed.dropna().astype(int))
        if p.name.startswith("t35") and "game" in c:                        # used() leaves these out
            names |= set(pd.read_csv(p, usecols=["game"], comment="#", dtype=str).game.dropna())
    ranges, singles = [], set()
    for t in (re.sub(r"(?<=\d),(?=\d{3}\b)", "", p.read_text(encoding="utf-8")) for p in WIKI.glob("used-games*.md")):
        t = re.sub(r"\b10*00 to 9{4,5}\b", "", t)                              # the ranges the generators draw from, 1,000 or 10,000 up: not lists of used seeds
        ranges += [(int(a), int(b)) for a, b in re.findall(r"\b(\d{4,5}) to (\d{4,5})\b", t)]
        singles |= {int(x) for x in re.findall(r"\b\d{4,5}\b", t)}
    drawn = {int(m) for g in names for m in re.findall(r"duel:seed=(\d+)\b", g)}
    bad = {s for s in range(44001, 44201) if s in drawn or s in stored or s in singles or any(a <= s <= b for a, b in ranges)}
    print(f"{len(names)} used names with {len(drawn)} duel seeds, {len(stored)} seeds of topic 31, {len(trees)} trees, {len(ranges)} ranges and {len(singles)} numbers in the wiki; "
          f"used among 44001 to 44200: {sorted(bad) or 'none'}")
    take = [s for s in range(44001, 44201) if s not in bad][:20]
    with ProcessPoolExecutor(2, initializer=G.idle) as pool:
        h = list(pool.map(tree_hash, [duel_name(s, n) for s in take for n in (2, 3, 4)], chunksize=3))
    print(f"seeds {take[0]} to {take[-1]}, {len(set(h))} different trees at 2 to 4 stages, {len(set(h) & trees)} of them used")
    assert len(set(h)) == 60 and not set(h) & trees and len(trees) > 100
    (HOME / "seeds.json").write_text(json.dumps(take))


# ---------------------------------------------------------------- the stages


def parts(family, games, lengths, who, arms=None):
    """(part, games, options), split so that one takes about a minute at most"""
    out = []
    for n in sorted(lengths, reverse=True):
        nodes = {games[w, n][1] for w in who}
        assert len(nodes) == 1                                              # so one budget and one batch fit all
        nodes = nodes.pop()
        for arm in arms or (*ARMS[:3 if family == "chain" else 2], "uniform"):
            size = max(1, min(len(who), int(3e8 / (2 * WORK[1] * nodes)))) if arm in ("P1", "P1b", "P1c") else len(who)
            for i in range(0, len(who), size):
                w = who[i:i + size]
                out.append((f"{family}-{arm}-{n}-{w[0]}-{w[-1]}", [games[x, n][0] for x in w], *options(arm, nodes)))
    return out


def cost():
    s = chosen()[:1]
    games = duel_files(chosen())
    for p in parts("cost", games, STAGES, s):
        d = lab(*p).sort_values("touches")
        j = json.loads((HOME / "parts" / f"{p[0]}.json").read_text())
        k, last = int(p[0].split("-")[2]), d.groupby("seed").last()
        n = games[s[0], k][1]
        print(f"{p[0]:28} nodes {n:>9,}  {last.touches.sum() / max(last.seconds.sum(), 1e-9) / 1e6:6.1f} million nodes/s, {j['cpu']:6.2f} s of processor for {len(last)} runs; "
              f"all {len(chosen())} seeds {j['cpu'] * len(chosen()) / 60:5.1f} core-minutes")


def gather():
    """Every run as a row"""
    out = []
    lists = [("chain", chain_files(build=False), LENGTHS, list(DRAWS)), ("duel", duel_files(chosen()), STAGES, chosen())]
    for family, games, lengths, who in lists:
        key = {g: (w, n, nodes) for (w, n), (g, nodes) in games.items()}
        for p in parts(family, games, lengths, who) + parts(family, games, lengths[-1:], who, ["P1c"]):
            if (HOME / "parts" / f"{p[0]}.csv").exists():
                d = lab(*p)
                arm = p[0].split("-")[1]
                d["draw"], d["stages"], d["nodes"] = zip(*d.game.map(key))
                out.append(d.assign(family=family, arm=arm))
    d = pd.concat(out, ignore_index=True)
    d["work"] = d.touches / d.nodes
    u = d[d.arm == "uniform"].set_index(["family", "draw", "stages"]).nash_conv
    d = d[d.arm != "uniform"].copy()
    d["uniform"] = u.loc[list(zip(d.family, d.draw, d.stages))].values
    d["target"] = [min(WORK, key=lambda c: abs(math.log(w / c))) for w in d.work]
    d["batch"] = [batch(a, n) if a != "DCFR" else 0 for a, n in zip(d.arm, d.nodes)]
    d["batches"] = np.where(d.batch > 0, d.steps / d.batch.clip(lower=1), np.nan)
    d.loc[d.arm == "DCFR", "seed"] = 0
    d["game"] = [g if f == "duel" else f"t44 chain {w} at {n}" for f, g, w, n in zip(d.family, d.game, d.draw, d.stages)]
    cols = "game family draw stages nodes arm seed batch target steps touches work batches nash_conv nash_conv_last uniform seconds".split()
    return d[cols].sort_values(["family", "arm", "stages", "draw", "seed", "target"], ignore_index=True)


# ---------------------------------------------------------------- checks


def reached(path):
    """Nodes, counted by walking down from the root over the file's links; and that each is met once"""
    b = Path(path).read_bytes()
    k, n, m, _ = map(int, header(path))
    rec = np.frombuffer(b, G.NODE, n, 40 + k)
    child = np.frombuffer(b, "<u4", m, 40 + k + n * G.NODE.itemsize).astype(np.int64)
    first = np.concatenate([[0], np.cumsum(rec["e"], dtype=np.int64)])
    seen, front = np.zeros(n, int), np.zeros(1, np.int64)
    while len(front):
        np.add.at(seen, front, 1)
        e = rec["e"][front].astype(np.int64)
        at = np.repeat(first[front] - np.concatenate([[0], np.cumsum(e)[:-1]]), e) + np.arange(e.sum())
        front = child[at]
    assert (seen == 1).all() and first[-1] == m == n - 1
    return int(seen.sum())


def check():
    chain, duel = chain_files(), duel_files(chosen())
    for n in LENGTHS:
        c = {reached(chain[d, n][0][5:]) for d in DRAWS}
        assert c == {size(n, 1)}, (n, c)
        print(f"chain at {n}: {c} nodes in all {len(DRAWS)} files, walked from the root")
    for n in STAGES:
        p = HOME / "trees" / f"duel-{n}.tree"
        subprocess.run([LAB, "export", duel[chosen()[0], n][0], str(p)], check=True, capture_output=True, creationflags=G.IDLE)
        c = reached(p)
        assert {c} == {duel[s, n][1] for s in chosen()} == {size(n, 3)}
        print(f"duel at {n}: {c} nodes in the exported tree of {chosen()[0]}; `lab info` gives the same for all {len(chosen())}")
        p.unlink()
    d = gather()
    off = d.work / d.target - 1
    print(f"work: {len(d)} readings, from {100 * off.min():+.3f}% to {100 * off.max():+.3f}% of the target; more than 3% off: {(off.abs() > .03).sum()}")
    u = d.drop_duplicates(["family", "draw", "stages"]).query("family == 'chain'").set_index(["draw", "stages"]).uniform
    gap = max(abs(u[w, n] - uniform(moves(w), n)) for w in (101, 120, 140) for n in (4, 5, 6))
    print(f"uniform play's NashConv on 9 chain games against a recursion written from the rules: largest gap {gap:.1e}")
    assert gap < 1e-9
    # again in other company: alone or with other games in the process, and the games in another order
    todo = [("chain", chain, w, n, a) for w, n in ((101, 4), (117, 6), (140, 8)) for a in ARMS + ("P1c",) * (n == 8)]
    todo += [("duel", duel, chosen()[i], n, a) for i, n in ((0, 2), (7, 4), (19, 5)) for a in ("P1", "P1b") + ("P1c",) * (n == 5)]
    jobs = [(f"again-{f}-{a}-{n}-{w}", [g[w, n][0]], *options(a, g[w, n][1])) for f, g, w, n, a in todo]
    if together(jobs):
        same = 0
        for (part, *_), (f, _, w, n, a) in zip(jobs, todo):
            x = pd.read_csv(HOME / "parts" / f"{part}.csv").sort_values(["seed", "steps"])
            y = d[(d.family == f) & (d.arm == a) & (d.draw == w) & (d.stages == n)].sort_values(["seed", "steps"])
            assert len(x) == len(y) == (2 if a == "DCFR" else 4)
            for c in ("steps", "touches", "nash_conv", "nash_conv_last"):
                assert (x[c].values == y[c].values).all(), (part, c)
            same += len(x)
        print(f"reruns: {len(jobs)} parts with {same} readings, the same bit for bit")


def size(n, outcomes):
    """A tree's nodes by the rules: the types, then at each stage player 1, player 2, and chance if a stage has more than one outcome"""
    s = 1
    for _ in range(n):
        s = 1 + 2 * (1 + 2 * (s if outcomes == 1 else 1 + outcomes * s))
    return 1 + 4 * s


def uniform(R, N):
    """Uniform play's NashConv in a chain game: each player's best reply, history by history, against both types of the other"""
    def best(p, mine, s, k):                                                # s: the sum so far against each type of the other
        if k == N:
            return (1 - 2 * p) * sum(math.erf(x / (0.85 * math.sqrt(2 * N))) for x in s) / 2 ** (N + 2)
        go = lambda a, b: best(p, mine, [x + (R[mine, o, a, b] if p == 0 else R[o, mine, b, a]) for o, x in enumerate(s)], k + 1)
        return max(go(a, 0) + go(a, 1) for a in (0, 1))
    return sum(best(p, mine, [0, 0], 0) for p in (0, 1) for mine in (0, 1))


# ---------------------------------------------------------------- tables


def numbers(d, long, short, column, reps=10_000):
    """Ratio of medians and of geometric means at two lengths, each with its 90% band from redrawing the games (paired)"""
    t = d.pivot(index="draw", columns="stages", values=column)[[short, long]].values
    i = np.random.default_rng(44).integers(len(t), size=(reps, len(t)))
    med = lambda x: np.median(x[..., 1], axis=-1) / np.median(x[..., 0], axis=-1)
    geo = lambda x: np.exp(np.log(x[..., 1]).mean(-1) - np.log(x[..., 0]).mean(-1))
    return [(f(t), *np.quantile(f(t[i]), (.05, .95))) for f in (med, geo)], t[:, 1] / t[:, 0]


def verdict(x, yes, no, above):
    if above:
        return "confirmed" if x >= yes else "against" if x < no else "undecided"
    return "confirmed" if x <= yes else "against" if x > no else "undecided"


def tables():
    d = gather()
    d.to_csv(RESULTS / "t44-length.csv", index=False)
    d["share"] = d.nash_conv / d.uniform
    f3, band = lambda x: f"{x:.3g}", lambda r: f"**{r[0]:.2f}** ({r[1]:.2f} to {r[2]:.2f})"
    out = ["# Topic 44, part 1: tables", "", "Made by `python experiments/t44_length.py tables`; the words are explained in that script. Verdicts use random seed 1; seed 2 is the control.", ""]
    plan = [("P1", "chain", "P1", 2, 3, False), ("P1b", "chain", "P1b", 2, 3, False), ("P2", "chain", "DCFR", 2.5, 1.5, True), ("P3", "duel", "P1", 2, 3, False), ("P3b", "duel", "P1b", 2, 3, False)]
    out += ["## Longest over shortest at work 30", "", "Chain: 8 over 4 stages, 40 draws. Duels: 5 over 2 stages, 20 seeds. In brackets the 90% band.", "",
            "| | Random seed | Ratio of medians | Verdict | Ratio of geometric means | Over uniform play: medians | Over uniform play: geometric means | Games that grow by more than 3 | Smallest, median, largest growth |", "|" + "---|" * 9]
    for p, family, arm, yes, no, above in plan:
        x = d[(d.family == family) & (d.arm == arm) & (d.target == 30)]
        short, long = (4, 8) if family == "chain" else (2, 5)
        for s in sorted(x.seed.unique()):
            y = x[x.seed == s]
            (m, g), each = numbers(y, long, short, "nash_conv")
            (um, ug), _ = numbers(y, long, short, "share")
            v = verdict(m[0], yes, no, above)
            out.append(f"| {p} | {s or '-'} | {band(m)} | {v if s < 2 else f'(control: {v})'} | {band(g)} | {band(um)} | {band(ug)} | {(each > 3).sum()} of {len(each)} | {each.min():.2g}, {np.median(each):.2g}, {each.max():.2g} |")
    if (d.arm == "P1c").any():
        out += ["", "## Added after the results: as many batches in the longest games as in the shortest", "", "P1c at the longest length over P1b at the shortest, work 30; beside it P1b over P1b, as above. No verdict.", "",
                "| | Random seed | Batches, shortest and longest | Median NashConv, shortest and longest | Ratio of medians | Ratio of geometric means | Over uniform play: medians | Over uniform play: geometric means |", "|" + "---|" * 8]
        for family, short, long in (("chain", 4, 8), ("duel", 2, 5)):
            for arm in ("P1b", "P1c"):
                for s in (1, 2):
                    x = d[(d.family == family) & (d.target == 30) & (d.seed == s)]
                    a, b = x[(x.arm == "P1b") & (x.stages == short)], x[(x.arm == arm) & (x.stages == long)]
                    y = pd.concat([a, b])
                    out.append(f"| {family}, {arm} | {s} | {a.batches.median():.1f}, {b.batches.median():.1f} | {f3(a.nash_conv.median())}, {f3(b.nash_conv.median())} | "
                               + " | ".join(band(v) for c in ("nash_conv", "share") for v in numbers(y, long, short, c)[0]) + " |")
    planned = d[d.arm != "P1c"]
    for family, lengths, title in (("chain", LENGTHS, "Chain games, draws 101 to 140"), ("duel", STAGES, "Duels with chance moves, 20 seeds")):
        x = planned[planned.family == family]
        out += ["", f"## {title}", "", "Median NashConv of the average strategy.", "", "| Arm | Work | Random seed | " + " | ".join(f"{n} stages" for n in lengths) + " |", "|" + "---|" * (3 + len(lengths))]
        for (arm, t, s), y in x.groupby(["arm", "target", "seed"]):
            out.append(f"| {arm} | {t} | {s or '-'} | " + " | ".join(f3(y[y.stages == n].nash_conv.median()) for n in lengths) + " |")
        y = x.drop_duplicates(["draw", "stages"])
        out.append("| *Uniform play* | | | " + " | ".join(f3(y[y.stages == n].uniform.median()) for n in lengths) + " |")
        out += ["", "The same as a share of the game's own uniform play (median over the games).", "", "| Arm | Work | Random seed | " + " | ".join(f"{n} stages" for n in lengths) + " |", "|" + "---|" * (3 + len(lengths))]
        for (arm, t, s), y in x.groupby(["arm", "target", "seed"]):
            out.append(f"| {arm} | {t} | {s or '-'} | " + " | ".join(f"{100 * y[y.stages == n].share.median():.1f}%" for n in lengths) + " |")
        out += ["", "How long the runs are. Batches as the plan counts them (steps / batch); the discount clock has made half as many iterations.", "",
                "| | " + " | ".join(f"{n} stages" for n in lengths) + " |", "|" + "---|" * (1 + len(lengths))]
        one = lambda arm, t, n, c: x[(x.arm == arm) & (x.target == t) & (x.stages == n)][c]
        out.append("| Nodes | " + " | ".join(f"{one('P1', 30, n, 'nodes').iloc[0]:,}" for n in lengths) + " |")
        out.append("| Nodes a traversal | " + " | ".join(f"{(one('P1', 30, n, 'touches') / one('P1', 30, n, 'steps')).median():.1f}" for n in lengths) + " |")
        for arm in ("P1", "P1b"):
            out.append(f"| {arm}: batch | " + " | ".join(f"{one(arm, 30, n, 'batch').iloc[0]:,}" for n in lengths) + " |")
            for t in WORK:
                out.append(f"| {arm}: batches at work {t} | " + " | ".join(f"{one(arm, t, n, 'batches').median():.1f}" for n in lengths) + " |")
        out += ["", "From one random seed to the other: the median and the 90th percentile over the games of the larger over the smaller NashConv, at work 30.", "",
                "| Arm | " + " | ".join(f"{n} stages" for n in lengths) + " |", "|" + "---|" * (1 + len(lengths))]
        for arm in ("P1", "P1b"):
            z = {n: np.exp(np.log(x[(x.arm == arm) & (x.target == 30) & (x.stages == n)].pivot(index="draw", columns="seed", values="nash_conv")).diff(axis=1).iloc[:, 1].abs()) for n in lengths}
            out.append(f"| {arm} | " + " | ".join(f"{z[n].median():.2f}, {z[n].quantile(.9):.2f}" for n in lengths) + " |")
    off = d.work / d.target - 1
    out += ["", "## Work and price", "", f"Work reached: from {100 * off.min():+.3f}% to {100 * off.max():+.3f}% of the target over {len(d):,} readings. {spent() / 60:.1f} core-minutes of the lab's processes, checks included."]
    (RESULTS / "t44-length-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    G.idle()
    (HOME / "parts").mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["seeds"]:
        seeds()
    elif sys.argv[1:] == ["cost"]:
        cost()
    elif sys.argv[1:] == ["chain"]:
        together(parts("chain", chain_files(), LENGTHS, list(DRAWS)))
    elif sys.argv[1:] == ["duel"]:
        together(parts("duel", duel_files(chosen()), STAGES, chosen()))
    elif sys.argv[1:] == ["beside"]:
        together(parts("duel", duel_files(chosen()), STAGES[-1:], chosen(), ["P1c"]) + parts("chain", chain_files(), LENGTHS[-1:], list(DRAWS), ["P1c"]))
    elif sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["tables"]:
        tables()
    else:
        raise SystemExit(__doc__)
