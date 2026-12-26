"""Follow-up F9 of topic 70, "Long games, or dear passes?": games, prices, runs, lines                     (Python: C:/Users/Sam/.venvs/cfr-lab)

Plan, amendments and answer: research_topics_9/follow-ups.md in claude-scratch.

    python experiments/f9_runs.py test             the trees with choices hidden, the marks, and every outcome with what is printed for it, on made-up numbers
    python experiments/f9_runs.py games [used]     -> results/f9-games.csv: every candidate looked at, and why it was passed over
    python experiments/f9_runs.py ns [used]        ns a node of each way on each tree -> results/f9-speed.csv
    python experiments/f9_runs.py prices [used]    does the test count (the price condition), what will the runs cost, how many passes fit
    python experiments/f9_runs.py run [used]       -> results/f9-readings.csv. Refuses if the price condition fails
    python experiments/f9_runs.py verdict [used]   -> results/f9-verdicts.json, and the tables on the screen
    python experiments/f9_runs.py same [used]      two runs again, bit for bit apart from the seconds
    python experiments/f9_runs.py beside           added after the lines were read (long and cheap came to 0.798, its line is 0.8): how much that number hangs on the clock -> results/f9-beside.json. No line
`used`: the same way through on used games (chain draws from 101 on, two Leduc games with table 77001), everything in HOME/used, for testing.

REUSED. t70_core.py as it is (processor, locks, quiet times, count of core-seconds, options, readings), with HOME, budget and data of our own; its messages still say "0.8 core-hours", but the bound is MOST = 0.2.
t70_runs.py: the short timing, job, go, read, safe. t70_games.py: look, last_error. t70_count.py: logs, gaps, ratio, band. Topic 44's chain.py writes the trees, here with see=0. New here: the choice of games,
the long timing on two games, the readings at the other group's price, the table of outcomes.

GROUPS. long: ten chain games of eight stages with choices hidden, 524,285 nodes, 1,020 places. short: leduc:ranks=7 and 8, two each, with a random payoff table and reveal:0.3.
SETTLED (amendment 1): plain CFR's last strategy after 300 full passes is at most 1e-12 of the payoff range. Such games are passed over, so what is said is said of unsettled games.
TIME. As in topic 70, amendment 13: short runs first, then runs as long as the real ones, five in each of two rounds that alternate between the ways, on processor 20 with lock20 and lock22 held. T3 and T10 have a median each.
The ten chains share the times of two used draws, a round each; each Leduc game has its own two rounds.
MARKS. T3, T10: the seconds in which one path reaches work 3 and 10. X3, X10 (amendment 3), full passes only: as many as would fit in T3 and T10 if a node cost what it costs in the other group (geometric mean of its four
Leduc games, or the chains' one price). They are more checkpoints of the same run.
"""

import gzip
import itertools
import json
import math
import random
import re
import statistics
import sys
import tempfile

import t70_core as C

C.HOME, C.MOST = C.DATA / "f9", 0.2 * 3600                                  # before the others are imported: they take them from there
import t70_count as K
import t70_games as G
import t70_runs as R

import numpy as np
import pandas as pd

WAYS, TIMES = ("one", "every", "half"), (3, 10)
STAGES, PASSES, SEEDS = 8, 300, "1-4"
CHEAP, DEAR = 8.0, 11.0                                                     # ns a node of a full pass: under, over
LOW, HIGH = 0.8, 1.25
USED = sys.argv[2:] == ["used"]
WHERE = C.HOME / "used" if USED else C.RESULTS                              # the small files
RUNS, TIME = ("used/runs", "used-") if USED else ("runs", "")
FIRST, WANTED = (101, 2) if USED else (411, 10)
TIMING = 101                                                                # the chains' times: the first two unsettled used draws from here on


# ---------------------------------------------------------------- the outcomes, written before any run


ADVICE = "The advice names nodes a place"
BEYOND = "Said of unsettled games only"
SAYS = {                                                                    # (long and cheap, short and dear) -> row of the plan's table, what it says; row 1 has two sentences, see outcome
    ("full", "sampling"): ("1", None),
    ("sampling", "full"): ("2", "Length"),
    ("sampling", "sampling"): ("3", "Either is enough"),
    ("full", "full"): ("4", "It takes both"),
    ("between", "sampling"): ("5", "Sizes only"),
    ("between", "full"): ("5", "Sizes only"),
    ("between", "between"): ("5", "Sizes only"),
    ("sampling", "between"): ("5", "Sizes only"),
    ("full", "between"): ("5", "Sizes only"),
}


def side(x):
    """Every move over half prediction, a ratio of errors"""
    return "sampling" if x <= LOW else "full" if x >= HIGH else "between"


def outcome(long, short, long_at_dear):
    """(row, sentence). `long_at_dear`: the long chains with full passes at the Leduc games' price; only row 1 hangs on it"""
    if not all(map(math.isfinite, (long, short, long_at_dear))):
        return "none", "No verdict: a group has no reading that counts"
    row, says = SAYS[side(long), side(short)]
    if says is None:
        says = f"The price. {ADVICE}" if long_at_dear <= LOW else f"Nodes a place, by price and by ease together. {ADVICE}"
    return row, f"{says}. {BEYOND}"


# ---------------------------------------------------------------- games


def hidden(draw, stages=STAGES):
    """The lab's name of a chain game whose choices stay hidden; writes its tree if it isn't there"""
    p = C.HOME / "trees" / f"hidden-{draw}-{stages}.tree"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tempfile.tempdir = str(C.HOME)                                      # the pilot makes a folder for temporary files when it is imported
        sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")
        import chain as pilot
        pilot.write(p.with_suffix(".tmp"), pilot.moves(draw), stages, see=0)
        p.with_suffix(".tmp").replace(p)
    return f"file:{p.as_posix()}"


def shape(path):
    """nodes, places, payoff range, and whether each player remembers their own choices: all nodes of a place have the same last place and choice of its owner, and so, step by step, the same past"""
    rec, ch, _, players = C.tree(path)
    e, kind, place = rec["e"].astype(np.int64), rec["k"].astype(np.int64), rec["i"].astype(np.int64)
    first = np.concatenate([[0], np.cumsum(e)[:-1]])
    ch, last, at, seen, ok = ch.astype(np.int64), np.full((len(rec), 2), -1), np.zeros(1, np.int64), 1, True
    while len(at):                                                          # level by level from the root
        n = e[at]
        up, slot = np.repeat(at, n), np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        down = ch[first[up] + slot]
        last[down] = last[up]
        for p in (0, 1):
            mine = kind[up] == 2 + p
            last[down[mine], p] = place[up[mine]] * 64 + slot[mine]
        at, seen = down, seen + len(down)
    assert seen == len(rec)
    for p in (0, 1):
        d = pd.DataFrame(dict(place=place[kind == 2 + p], last=last[kind == 2 + p, p], n=e[kind == 2 + p])).groupby("place").agg(["min", "max"])
        ok &= bool((d["last"]["min"] == d["last"]["max"]).all() and (d.n["min"] == d.n["max"]).all() and (players[d.index] == p).all())
    v = rec["v"][kind == 0]
    return len(rec), len(players), float(v.max() - v.min()), ok


def seen(needles):
    """Those of the strings that stand anywhere in the lab's tables and lists of used trees (ours left out)"""
    left, found = {n: re.compile(re.escape(n.encode()) + rb"(?![0-9a-zA-Z])") for n in needles}, set()
    for p in [*C.RESULTS.rglob("*.csv"), *C.RESULTS.rglob("*.csv.gz"), *C.RESULTS.rglob("*.json"), *C.DATA.glob("*/used-trees.csv"), *C.DATA.glob("*/v2/used-trees.csv")]:
        if p.name.startswith("f9-") or C.HOME in p.parents:
            continue
        b = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        found |= {n for n, r in left.items() if n not in found and n.encode() in b and r.search(b)}
    return found


def tables():
    """The payoff tables' numbers in the order in which they are looked at"""
    r = random.Random("f9 leduc")
    return [77001, 77001] if USED else [r.randint(10000, 99999) for _ in range(12)]


def games():
    rows = []

    def look(group, name, game, h, nodes, places, span, dropped):
        x = None
        if not dropped:
            x = G.last_error(game, span, PASSES)
            dropped = "" if x > C.FLOOR else "settled"
        rows.append(dict(group=group, key=R.safe(name), game=game, nodes=nodes, places=places, range=span, tree=h, passes=PASSES if x is not None else 0, cfr_last="" if x is None else x, dropped=dropped))
        print(f"  {name}: {dropped or 'counts'}, {nodes} nodes, {places} places, last error of plain CFR {x}", flush=True)
        return not dropped

    def chains(group, first, wanted):
        d, got = first, 0
        while got < wanted:
            with C.lock(20):
                g = hidden(d)
                f = g.removeprefix("file:")
                nodes, places, span, ok = shape(f)
                assert (nodes, places, ok) == (524_285, 1_020, True), (d, nodes, places, ok)
                got += look(group, f"hidden-{d}-{STAGES}", g, C.tree_hash(f), nodes, places, span, "")
            d += 1
    chains("timing", TIMING, 2)
    chains("long", FIRST, WANTED)
    numbers = iter(tables())
    with C.lock(20):
        old = set() if USED else seen([f"table={x}" for x in tables()])
    for ranks in (7, 8):
        got = 0
        while got < (1 if USED else 2):
            x = next(numbers)
            n = f"leduc:ranks={ranks}:table={x}+reveal:0.3"
            if f"table={x}" in old or n in C.HELD:
                got += look("short", n, n, "", 0, 0, 0.0, "name")
                continue
            with C.lock(30):
                h, nodes, places, span, choice = G.look(n)
                assert nodes, (n, h)
                got += look("short", n, n, h, nodes, places, span, "" if choice else "choice")
    new = [r["tree"] for r in rows if r["group"] != "timing" and r["tree"]]
    with C.lock(20):
        known = set() if USED else seen(new)
    assert len(set(new)) == len(new) and not known, known
    C.table(WHERE / "f9-games.csv", rows)
    d = pd.DataFrame(rows)
    for g, x in d.groupby("group", sort=False):
        print(f"{g}: {len(x)} looked at, {(x.dropped == 'settled').sum()} passed over as settled, {(~x.dropped.isin(['', 'settled'])).sum()} for other reasons, {(x.dropped == '').sum()} taken")


def chosen(group):
    d = pd.read_csv(WHERE / "f9-games.csv", keep_default_na=False)
    return list(d[(d.group == group) & (d.dropped == "")].itertuples())


# ---------------------------------------------------------------- ns a node


def trees():
    """(key, its games in the two rounds, nodes)"""
    t = chosen("timing")
    return [(TIME + "hidden-8", [x.game for x in t], t[0].nodes)] + [(TIME + x.key, [x.game] * 2, x.nodes) for x in chosen("short")]


def ns():
    """HOME/time/KEY_WAY_a0, a1: topic 70's short runs. KEY_WAY_l0, l1: five runs each, [[nodes visited, steps, seconds] at T3 and T10 by the short ones]. The errors are thrown away unread"""
    if not USED and not (C.DATA / "f8/TRAINED").exists():
        sys.exit("F8 still trains: its word (f8/TRAINED) is missing, and nothing may run beside the timing")
    alone = C.lock if USED else C.alone                                     # used: only a rehearsal, F8 may train beside it
    C.turns(trees(), lambda t: R.timed(t[0], t[1], t[2], WAYS, "a"), 40, lock=alone)

    def long(job):
        (key, games, nodes), part, way = job
        f = C.HOME / "time" / f"{key}_{way}_l{part}.json"
        if f.exists():
            return
        m = C.marks_of(way, nodes, (), TIMES, {w: R.speed(key, w, "a")["median"][30] for w in WAYS})
        g = games[part] if way in C.SAMPLED else ",".join([games[part]] * 5)
        r = [[int(x["touches"]), int(x["steps"]), float(x["seconds"])] for x in C.rows_of(C.program("run", "--games", g, *C.options(way, m.values(), seeds="1-5", scoring="plain"), what="ns-long"))]
        assert len(r) == 10 and len(set(m.values())) == 2
        r = [r[k:k + 2] for k in range(0, 10, 2)]
        assert all(a[0] < b[0] and a[2] >= R.SHORTEST for a, b in r)
        C.write(f, json.dumps(r))
    C.turns([(t, part, way) for t in trees() for part in (0, 1) for way in WAYS], long, 5, lock=alone)
    if not USED:
        (C.HOME / "TIMED").touch()                                          # F8's scoring waits for it
    rows = [dict(tree=k, nodes=n, way=w, T=t, runs=v["runs"], median=round(v["median"][t], 3), smallest=round(v["smallest"][t], 3), short_runs=round(R.speed(k, w, "a")["median"][30], 3), nodes_a_step=round(v["per_step"], 2))
            for k, _, n in trees() for w in WAYS for v in [speed(k, w)] for t in TIMES]
    C.table(WHERE / "f9-speed.csv", rows)


def speed(key, way):
    v = [x for p in (0, 1) for x in json.loads((C.HOME / "time" / f"{key}_{way}_l{p}.json").read_text())]
    at = {t: [x[k][2] / x[k][0] * 1e9 for x in v] for k, t in enumerate(TIMES)}
    return dict(runs=len(v), median={t: statistics.median(x) for t, x in at.items()}, smallest={t: min(x) for t, x in at.items()}, per_step=sum(x[1][0] for x in v) / sum(x[1][1] for x in v))


def clock():
    """{game's key: {way: {T: ns a node}}}, and each group's price of a full pass {T: ns a node}"""
    own = {x.key: TIME + x.key for x in chosen("short")} | {x.key: TIME + "hidden-8" for x in chosen("long")}
    sp = {t: {w: speed(t, w)["median"] for w in WAYS} for t in dict.fromkeys(own.values())}
    of = {g: {t: math.exp(statistics.fmean(math.log(sp[k]["half"][t]) for k in dict.fromkeys(own[x.key] for x in chosen(g)))) for t in TIMES} for g in ("long", "short")}
    return {g: sp[k] for g, k in own.items()}, of


def counts_as_test():
    """The plan's condition: every tree, at T3 and at T10"""
    sp, _ = clock()
    return all(sp[x.key]["half"][t] < CHEAP for x in chosen("long") for t in TIMES) and all(sp[x.key]["half"][t] > DEAR for x in chosen("short") for t in TIMES)


# ---------------------------------------------------------------- runs


def with_other_price(j, one, other):
    """Full passes also at the works that belong to T3 and T10 if a node cost `other` {T: ns}"""
    x = C.marks_of("half", j["nodes"], (), TIMES, {"one": one, "half": other})
    j["marks"] |= {f"X{m[1:]}": v for m, v in x.items()}
    return j


def jobs():
    sp, price = clock()
    out = []
    for group, other in (("long", "short"), ("short", "long")):
        for x in chosen(group):
            for w in WAYS:
                j = R.job(group, x.key, x.game, int(x.nodes), float(x.range), w, {"one": sp[x.key]["one"], w: sp[x.key][w]}, works=(), times=TIMES, seeds=SEEDS)
                out.append(with_other_price(j, sp[x.key]["one"], price[other]) if w == "half" else j)
    return out


def cost(j):
    """Core-seconds, roughly: the steps, reading and scoring, building"""
    top, n = max(j["marks"].values()), 4 if j["way"] in C.SAMPLED else 1
    return top * (n if n > 1 else 2 * j["nodes"]) * j["speed"][j["way"]][10] * 1e-9 + 1e-7 * j["nodes"] * (3 + len(j["marks"]) * n)


def prices():
    for r in pd.read_csv(WHERE / "f9-speed.csv").itertuples():
        print(f"  {r.tree:40} {r.way:6} T{r.T:<3} {r.median:6.2f} ns a node, smallest {r.smallest:6.2f}{' MORE THAN 15% APART' if r.median > 1.15 * r.smallest else ''}; short runs {r.short_runs:6.2f}; {r.nodes_a_step:.0f} nodes a step")
    _, price = clock()
    print("price of a full pass, ns a node:", "; ".join(f"{g} " + ", ".join(f"T{t} {x:.2f}" for t, x in p.items()) for g, p in price.items()))
    ok = counts_as_test()
    print(f"condition (chains under {CHEAP:g}, each Leduc game over {DEAR:g}, at T3 and T10): {'MET' if ok else 'NOT MET, the test does not count'}")
    js = jobs()
    left = sum(cost(j) for j in js if not R.file(j, RUNS).exists())
    print(f"{len(js)} runs, about {left:.0f} core-seconds to come; spent {C.spent():.0f} of {C.MOST:.0f}")
    for j in js:
        if j["way"] == "half" and (j["part"] == "short" or j["key"] == chosen("long")[0].key):
            print(f"  {j['key']}: full passes for each player that fit:", ", ".join(f"{m} {v}" for m, v in j["marks"].items()))
    return ok


def run():
    if not prices():
        sys.exit("STOP: the price condition fails")
    js = jobs()
    C.turns([j for j in js if not R.file(j, RUNS).exists()], lambda j: R.go(j, RUNS), cost)
    rows = [r for j in js for r in R.read(j, RUNS)]
    C.table(WHERE / "f9-readings.csv", rows)
    print(f"{len(js)} runs, {len(rows)} readings, {sum(not r['counts'] for r in rows)} of them don't count; {C.spent():.0f} core-seconds in all")


def same():
    """Fixed before the runs: the first chain with every move, the last Leduc game with half prediction"""
    js = {(j["key"], j["way"]): j for j in jobs()}
    for j in (js[chosen("long")[0].key, "every"], js[chosen("short")[-1].key, "half"]):
        again = RUNS.replace("runs", "again")
        with C.lock(2 * cost(j)):
            R.go(json.loads(R.file(j, RUNS).with_suffix(".json").read_text()), again)
        a, b = ([{k: v for k, v in r.items() if k != "seconds"} for r in C.rows_of(R.file(j, f).read_text())] for f in (RUNS, again))
        print(f"  {j['key']} {j['way']}: {len(a)} readings again, all columns but the seconds {'the same bit for bit' if a == b else 'NOT THE SAME'}")


# ---------------------------------------------------------------- the count


def judge(d):
    """`d`: the readings, the column `part` says long or short. Numbers, row and sentence"""
    d = d.copy()
    x = d.mark.str.startswith("X")
    d.loc[x, "way"], d.loc[x, "mark"] = "half, other price", "T" + d.mark[x].str[1:]
    out = {}
    for g in ("long", "short"):
        for name, a, b in (("every over half", "every", "half"), ("every over half at the other price", "every", "half, other price"), ("one over half", "one", "half"), ("every over one", "every", "one")):
            y, each = K.gaps(d[d.part == g], a, b, [f"T{t}" for t in TIMES])
            out[f"{g}: {name}"] = dict(number=K.ratio(y) if len(y) else math.nan, games=len(y), first_ahead=int((y < 0).sum()), marks_left_out=int(each.isna().sum().sum()), band=K.band(y) if len(y) > 1 else None,
                                       **{m: dict(number=math.exp(each[m].mean()), first_ahead=int((each[m] < 0).sum()), games=int(each[m].notna().sum())) for m in each},
                                       by_game={k: {"both": math.exp(v)} | {m: math.exp(each.loc[k, m]) for m in each if each.loc[k, m] == each.loc[k, m]} for k, v in y.items()})
    n = {k: v["number"] for k, v in out.items()}
    row, says = outcome(n["long: every over half"], n["short: every over half"], n["long: every over half at the other price"])
    return dict(row=row, says=says, long=side(n["long: every over half"]), short=side(n["short: every over half"]), numbers=out)


def verdict():
    d = pd.read_csv(WHERE / "f9-readings.csv")
    j = judge(d)
    looked = pd.read_csv(WHERE / "f9-games.csv", keep_default_na=False)
    for g in ("long", "short"):
        x = looked[looked.group == g]
        j[f"{g}: looked at, settled, passed over for other reasons"] = [len(x), int((x.dropped == "settled").sum()), int((~x.dropped.isin(["", "settled"])).sum())]
    _, j["price of a full pass, ns a node"] = clock()
    assert counts_as_test()
    C.write(WHERE / "f9-verdicts.json", json.dumps(j, indent=1))
    print(f"ROW {j['row']}: {j['says']}\n(long and cheap: {j['long']}; short and dear: {j['short']})")
    for g in ("long", "short"):
        print(g, dict(zip(("looked at", "settled", "passed over for other reasons"), j[f"{g}: looked at, settled, passed over for other reasons"])))
    for k, v in j["numbers"].items():
        print(f"  {k:46} {v['number']:.3f}" + (f" ({v['band'][0]:.2f} to {v['band'][1]:.2f})" if v["band"] else "") + f", first way ahead in {v['first_ahead']} of {v['games']}; "
              + "; ".join(f"T{t} {v[f'T{t}']['number']:.3f}, {v[f'T{t}']['first_ahead']} of {v[f'T{t}']['games']}" for t in TIMES) + f"; {v['marks_left_out']} marks left out")
    print("error in percent of the payoff range (geometric mean over seeds); passes = for each player; holds a player, fewest over the seeds")
    e = np.log(np.maximum(d.nash_conv, C.FLOOR * d.range) / d.range).groupby([d.part, d.game, d.way, d.mark], sort=False).mean()
    s = d.groupby(["part", "game", "way", "mark"]).agg(steps=("steps", "min"), holds=("holds", "min"), counts=("counts", "min"))
    for (part, game), x in d.groupby(["part", "game"], sort=False):
        f = []
        for w, m in [(w, f"T{t}") for t in TIMES for w in WAYS] + [("half", f"X{t}") for t in TIMES]:
            if (part, game, w, m) not in e.index:
                f.append(f"{w} {m} no reading")
                continue
            y = s.loc[(part, game, w, m)]
            f.append(f"{w} {m} {100 * math.exp(e[part, game, w, m]):.3g} ({f'{y.steps:.0f} passes' if w == 'half' else f'{y.holds:.0f} holds'}{'' if y.counts else ', DOES NOT COUNT'})")
        r = [j["numbers"][f"{part}: {k}"]["by_game"].get(game, {}).get("both", math.nan) for k in ("every over half", "every over half at the other price")]
        print(f"  {part} {game}: every over half {r[0]:.3f}, at the other price {r[1]:.3f}\n     " + "; ".join(f))


def beside():
    """Seen afterwards, no line. Every move over half prediction with one full pass less or more than fitted, with every way's smallest ns a node in place of the median, and without one game at a time"""
    sp, _ = clock()
    d = pd.read_csv(WHERE / "f9-readings.csv")
    js = []
    for group in ("long", "short"):
        for x in chosen(group):
            least = {w: speed("hidden-8" if group == "long" else x.key, w)["smallest"] for w in WAYS}
            for w in ("every", "half"):
                j = R.job(group, x.key, x.game, int(x.nodes), float(x.range), w, {"one": sp[x.key]["one"], w: sp[x.key][w]}, works=(), times=TIMES, seeds=SEEDS)
                fits = {m[1:]: v for m, v in j["marks"].items()}
                s = C.marks_of(w, int(x.nodes), (), TIMES, least)
                j["marks"] = {f"S{m[1:]}": v for m, v in s.items()} | ({f"{sign}{t}": v + k for t, v in fits.items() for sign, k in (("L", -1), ("M", 1))} if w == "half" else {})
                js.append(j)
    folder = RUNS.replace("runs", "beside")
    C.turns([j for j in js if not R.file(j, folder).exists()], lambda j: R.go(j, folder), cost)
    e = pd.DataFrame([r for j in js for r in R.read(j, folder)])
    out = {}
    for g in ("long", "short"):
        a, b = d[(d.part == g) & d.mark.isin(["T3", "T10"])], e[e.part == g]
        mark = lambda x, m: x[x.mark.isin([f"{m}3", f"{m}10"])].assign(mark=lambda y: "T" + y.mark.str[1:])      # noqa: E731
        every, half = a[a.way == "every"], a[a.way == "half"]
        base = K.gaps(pd.concat([every, half]), "every", "half", ["T3", "T10"])[0]
        out[g] = {"as in the lines": K.ratio(base)} | {name: K.ratio(K.gaps(pd.concat([p, q]), "every", "half", ["T3", "T10"])[0]) for name, p, q in (
            ("one full pass less", every, mark(b, "L")), ("one full pass more", every, mark(b, "M")), ("smallest ns a node", mark(b[b.way == "every"], "S"), mark(b[b.way == "half"], "S")))}
        out[g]["without one game"] = sorted(K.ratio(base.drop(k)) for k in base.index)
        out[g]["passes that fit before rounding down"] = {x.key: [t * sp[x.key]["one"][t] / sp[x.key]["half"][t] / 2 for t in TIMES] for x in chosen(g)}
        out[g]["passes by the smallest ns"] = {j["key"]: [j["marks"]["S3"], j["marks"]["S10"]] for j in js if j["part"] == g and j["way"] == "half"}
    C.write(WHERE / "f9-beside.json", json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- tests


def test():
    # every outcome, and what is printed for it
    size, e = {"sampling": 0.5, "between": 1.0, "full": 2.0}, 1e-12
    assert set(SAYS) == set(itertools.product(size, repeat=2)) and len(SAYS) == 9
    print("every pair of outcomes (long and cheap, short and dear, the chains at the dear price):")
    for (a, b), x in itertools.product(SAYS, size):
        row, says = outcome(size[a], size[b], size[x])
        print(f"  {a:9} {b:9} {x:9} -> row {row}: {says}")
        assert row == {("full", "sampling"): "1", ("sampling", "full"): "2", ("sampling", "sampling"): "3", ("full", "full"): "4"}.get((a, b), "5") and says.endswith("unsettled games only")
        assert says.startswith({"1": "The price." if x == "sampling" else "Nodes a place, by price and by ease together.", "2": "Length", "3": "Either is enough", "4": "It takes both", "5": "Sizes only"}[row])
    assert [side(v) for v in (LOW, LOW + e, HIGH - e, HIGH)] == ["sampling", "between", "between", "full"]
    assert [outcome(1.25, 0.8, v)[1].split(".")[0] for v in (0.8, 0.8 + e, 1.0, 1.25, 3)] == ["The price"] + ["Nodes a place, by price and by ease together"] * 4
    assert all(outcome(*v)[0] == "none" for v in ((math.nan, 1, 1), (1, math.nan, 1), (1, 1, math.nan)))
    # made-up readings all the way through judge: every way at 1, half prediction at 1 / x, times what game, mark and seed do to all alike
    for a, b, c in itertools.product((0.8, 0.81, 1.24, 1.25), repeat=3):
        r = []
        for part, n, x, at_other in (("long", 10, a, c), ("short", 4, b, 1.0)):
            for g, t in itertools.product(range(n), TIMES):
                for w, m, y, seeds in (("one", "T", 3, (1, 2, 3, 4)), ("every", "T", 1, (1, 2, 3, 4)), ("half", "T", 1 / x, (0,)), ("half", "X", 1 / at_other, (0,))):
                    r += [dict(part=part, game=f"{part}{g}", way=w, seed=s, mark=f"{m}{t}", range=2.0, counts=1, nash_conv=y * 1e-3 * (1 + g) / t * (3.0 ** (s % 2 * 2 - 1) if s else 1) * (1.5 if t == 3 else 1) ** (-1 if w == "half" else 1))
                          for s in seeds]
        d = pd.DataFrame(r)
        j = judge(d)
        n = {k: v["number"] for k, v in j["numbers"].items()}
        want = (a * 1.5, b * 1.5, c * 1.5)                                  # T3 is 1.5 squared higher, T10 not: 1.5 on the mean of logs
        assert np.allclose([n["long: every over half"], n["short: every over half"], n["long: every over half at the other price"]], want)
        assert (j["row"], j["says"]) == outcome(*want) and abs(j["numbers"]["long: every over half"]["T3"]["number"] / (2.25 * a) - 1) < 1e-9
        for q, v in enumerate((a, b, c)):                                   # and with the tilt taken out the bounds themselves
            d.loc[d.way.eq("half") & d.mark.str[1:].eq("3") & (d.part.eq("short") if q == 1 else d.part.eq("long") & d.mark.str[0].eq("X" if q else "T")), "nash_conv"] *= 2.25
        d.loc[d.way != "half", "nash_conv"] *= 1 + 1e-9                     # clear of rounding, to the side of 1.25
        d.loc[d.way != "half", "nash_conv"] *= 1 - 2e-9 * (a == 0.8 or b == 0.8 or c == 0.8)
        j = judge(d)
        if not {0.8, 1.25} <= {a, b, c}:                                    # both bounds at once can't be cleared by one factor
            assert (j["row"], j["says"]) == outcome(a, b, c), (a, b, c, j["row"], j["says"])
    d.loc[(d.way == "every") & (d.game == "long0") & (d.seed == 2) & (d.mark == "T3"), "counts"] = 0           # one seed under ten holds: its mark is left out, not its game
    j = judge(d)["numbers"]["long: every over half"]
    assert (j["games"], j["marks_left_out"]) == (10, 1)
    d.loc[(d.way == "every") & (d.part == "long"), "counts"] = 0
    assert judge(d)["row"] == "none"
    # marks: one path 40 ns, a pass 5 or 17 ns a node. T3 is 120 ns a node of the tree, so 24 or 7 nodes a node, so 12 or 3 passes for each player
    j = with_other_price(dict(nodes=1000, marks=C.marks_of("half", 1000, (), TIMES, {"one": 40, "half": {3: 5, 10: 5}})), 40, {3: 17, 10: 17})
    assert j["marks"] == {"T3": 12, "T10": 40, "X3": 3, "X10": 11}, j["marks"]
    # the trees: two stages against a generator of its own, then eight
    for draw in (101, 137):
        little(draw)
        got = shape(hidden(draw).removeprefix("file:"))
        assert got[:2] == (524_285, 1_020) and got[3], got
        print(f"  draw {draw}: two stages node by node as an independent generator has them; eight stages {got[0]} nodes, {got[1]} places, each place's nodes with one own past, payoff range {got[2]:.4f}")
    p = C.HOME / "trees" / "seen-101-2.tree"                                # shape can say no: a tree in which player 1's later places are thrown together
    C.program("export", hidden(101, 2), p, what="test")
    b = bytearray(p.read_bytes())
    k = int.from_bytes(b[8:16], "little")
    nodes = [40 + k + 17 * i for i in range(int.from_bytes(b[16:24], "little"))]
    mine = [i for i in nodes if b[i] == 2]
    later = sorted({int.from_bytes(b[i + 5:i + 9], "little") for i in mine})[2:]
    for i in mine:
        if int.from_bytes(b[i + 5:i + 9], "little") in later:
            b[i + 5:i + 9] = later[0].to_bytes(4, "little")
    p.write_bytes(b)
    assert not shape(p)[3]
    p.unlink()
    print("outcomes, lines, readings, marks and trees: as they should be")


def little(draw):
    """The two-stage game written down again from its description, by recursion, and walked beside the file"""
    r = np.random.default_rng([44000, draw])
    g, d = r.normal(size=(2, 2)), r.normal(size=(2, 2, 2, 2))
    rec, ch, pr, players = C.tree(hidden(draw, 2).removeprefix("file:"))
    first, places, count = np.concatenate([[0], np.cumsum(rec["e"])[:-1]]).astype(int), {}, 0

    def check(node, kind, edges, name=None):
        nonlocal count
        count += 1
        assert (rec["k"][node], rec["e"][node]) == (kind, edges)
        if name:
            assert places.setdefault(name, int(rec["i"][node])) == rec["i"][node] and players[rec["i"][node]] == name[0]
        return [int(c) for c in ch[first[node]:first[node] + edges]]

    def stage(node, types, mine, theirs, total):
        if len(mine) == 2:
            check(node, 0, 0)
            assert abs(rec["v"][node] - math.erf(total / (0.85 * math.sqrt(4)))) < 1e-15
            return
        for a, x in enumerate(check(node, 2, 2, (0, types[0], mine))):
            for b, y in enumerate(check(x, 3, 2, (1, types[1], theirs))):   # b doesn't know a
                move = 0.8 * math.tanh((g[a, b] + 0.5 * (types[0] - types[1]) + d[types[0], types[1], a, b]) / 2)
                stage(y, types, mine + (a,), theirs + (b,), total + move)
    top = check(0, 1, 4)
    assert list(pr[first[0]:4]) == [0.25] * 4
    for k, x in enumerate(top):
        stage(x, (k // 2, k % 2), (), (), 0.0)
    assert count == len(rec) == C.size(2) and len(places) == len(set(places.values())) == len(players) == 12


if __name__ == "__main__":
    stages = dict(test=test, games=games, ns=ns, prices=prices, run=run, verdict=verdict, same=same, beside=beside)
    if len(sys.argv) < 2 or sys.argv[1] not in stages or sys.argv[2:] not in ([], ["used"]):
        sys.exit(__doc__)
    C.begin(" ".join(sys.argv[1:]))
    if sys.argv[1] in ("test", "verdict", "prices"):
        with C.lock(20):
            stages[sys.argv[1]]()
    else:
        stages[sys.argv[1]]()
