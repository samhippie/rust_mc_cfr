"""Topic 70: ns a node, the full-pass rule for each kind of game, and the runs                             (Python: C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t70_runs.py ns-used [b]    ns a node on used games: chains of eight stages, and E4's 75 unsettled `signal`, duel and Leduc games of 1,000 to 60,000 nodes. b: measured again, counts instead
    python experiments/t70_runs.py rule           DCFR, PDCFR+ and half prediction on the same games at T3, T10 and T30, and both sampled ways on the used chains -> results/t70-rule.csv, t70-rule.json
    python experiments/t70_runs.py ns [b]         ns a node for every length and every fresh game, by the ways that will run -> results/t70-speed.csv. The errors of these runs are thrown away unread
    python experiments/t70_runs.py ns-long        ns a node once more on the same trees, in runs as long as the real ones, read at T3, T10 and T30; counts instead of `ns` where it is there
    python experiments/t70_runs.py price          what the runs will take, which readings will not count, and the works that belong to T3, T10 and T30
    python experiments/t70_runs.py run            what is missing -> results/t70-readings.csv
    python experiments/t70_runs.py same           a few runs once more, whole and with other checkpoints, compared bit for bit

MORE MARKS. K3, K10, K30: the works that belong to T3, T10 and T30 by the short timing, at eight and nine stages and on part C (amendment 17: P3 is read by both timings). T1: with T3, T10 and T30 for the table by
the number of full passes that fit; it takes T3's ns a node. S3, S10, S30: where the median ns a node of a way at eight or nine stages is over 15% above the smallest, the works by the smallest ones. T1 and S stand beside the lines and
aren't in them.
NS A NODE (amendment 4): ten runs of their own for each way and tree, in two rounds that alternate between the ways, one process at a time; work 10 or half a million nodes for the sampled ways, work 10 or a
million for full passes, whichever is more. The median counts. The 75 used games of the families: five runs, as only the choice of a full rule hangs on them.
NS-LONG. Added 2026-12-26, 06:05, before any run of a fresh game was looked at: at eight stages the passes after the first six cost 16.6 ns a node and not 14.5, one path's later nodes 46 and not 50 (results/t70-rule.csv,
`seconds`), so short runs would hand full passes about a fifth too many passes at T30. Five runs a way at nine stages and on part C, ten elsewhere; each T has its own median. The program
prints its seconds to 0.1 ms, so a long run counts only where T3 takes 10 ms or more: chains of eight and nine stages and part C, all that P3 needs. Elsewhere the short runs count; on part B they are about as long as T30.
RULE (amendment 5): the lowest mean log error over the games of the kind and T3, T10, T30, each rule with its own ns a node. C takes its family's.
SCORING. Trees of more than 100,000 nodes are scored `plain` (error about 1e-15 of the range), as precise scoring of nine stages would take longer than some runs.
"""

import json
import math
import re
import statistics
import sys

import t70_core as C

import numpy as np
import pandas as pd

STAGES, DRAWS, SEEDS, WORKS, TIMES = (2, 4, 6, 8, 9), range(391, 411), "1-4", (0.3, 1, 3, 10, 30, 100), (3, 10, 30)
USED, OLD = range(101, 141), C.HOME / "trees-used"
SHORTEST = 0.01                                                             # seconds
LONG = 9                                                                    # to work 30 only
FEW = DRAWS[:5]                                                             # at eight stages only these to work 100 (amendment 16)


def safe(name):
    return re.sub(r"[^A-Za-z0-9.=]+", "-", name)


def scoring(nodes):
    return "plain" if nodes > 100_000 else "precise"


# ---------------------------------------------------------------- ns a node


def timed(key, games, nodes, ways, round_, runs=10, long=None):
    """`games`: one name or two, which share the runs. HOME/time/KEY_WAY_ROUND.json: [[nodes visited, steps, seconds], ...]. Nothing else of the output is kept or shown"""
    half = runs // 2
    for part in (0, 1):
        for way in ways:
            f = C.HOME / "time" / f"{key}_{way}_{round_}{part}.json"
            if f.exists():
                continue
            g = games[part % len(games)]
            if way in C.SAMPLED:
                o = C.options(way, [max(10 * nodes, 500_000)], seeds=f"{part * half + 1}-{(part + 1) * half}", scoring="plain")
            else:
                g, o = ",".join([g] * half), C.options(way, [max(5, math.ceil(500_000 / nodes))], scoring="plain")
            r = [[int(x["touches"]), int(x["steps"]), float(x["seconds"])] for x in C.rows_of(C.program("run", "--games", g, *o, what="ns"))]
            assert len(r) == half
            C.write(f, json.dumps(r))


def timed_long(key, games, nodes, ways, runs):
    """HOME/time/KEY_WAY_l0.json: a list of runs, each [[nodes visited, steps, seconds] at T3, T10 and T30 by the short runs' ns a node]"""
    short = {w: speed(key, w, "a")["median"][30] for w in ways}
    for way in ways:
        f = C.HOME / "time" / f"{key}_{way}_l0.json"
        if f.exists():
            continue
        m = C.marks_of(way, nodes, (), TIMES, short)
        g = games[0] if way in C.SAMPLED else ",".join([games[0]] * runs)
        text = C.program("run", "--games", g, *C.options(way, m.values(), seeds=f"1-{runs}", scoring="plain"), what="ns-long")
        r = [[int(x["touches"]), int(x["steps"]), float(x["seconds"])] for x in C.rows_of(text)]
        assert len(r) == 3 * runs and len(set(m.values())) == 3
        r = [r[k:k + 3] for k in range(0, len(r), 3)]
        assert all(a[0] < b[0] < c[0] for a, b, c in r)
        C.write(f, json.dumps(r))


def speed(key, way, only=None):
    """The latest there is, long runs before short ones: median and smallest ns a node for each T, nodes a step"""
    f = C.HOME / "time" / f"{key}_{way}_l0.json"
    v = json.loads(f.read_text()) if f.exists() and not only else None
    if v and min(x[0][2] for x in v) >= SHORTEST:
        ns = {t: [s / n * 1e9 for n, _, s in (x[k] for x in v)] for k, t in enumerate(TIMES)}
        return dict(round="long", runs=len(v), median={t: statistics.median(x) for t, x in ns.items()}, smallest={t: min(x) for t, x in ns.items()}, per_step=sum(x[2][0] for x in v) / sum(x[2][1] for x in v))
    for r in only or "ba":
        f = [C.HOME / "time" / f"{key}_{way}_{r}{p}.json" for p in (0, 1)]
        if all(x.exists() for x in f):
            v = [x for p in f for x in json.loads(p.read_text())]
            ns = [s / t * 1e9 for t, _, s in v]
            return dict(round=r, runs=len(v), median=dict.fromkeys(TIMES, statistics.median(ns)), smallest=dict.fromkeys(TIMES, min(ns)), per_step=sum(t for t, _, _ in v) / sum(s for _, s, _ in v))
    raise SystemExit(f"no ns a node for {key}, {way}")


def families():
    """E4's unsettled games of the three families, 1,000 to 60,000 nodes: name -> family, nodes, range"""
    f = pd.read_csv(C.RESULTS / "features.csv").set_index("game")
    f = f[(f.cfr_last_end / f.range > 1e-12) & f.nodes.between(1000, 60000)]
    f = f.assign(family=f.index.str.extract(r"^(signal|duel|leduc)\b")[0].values).dropna(subset=["family"])[["family", "nodes", "range"]]
    assert len(f) == 75 and not C.HELD & set(f.index)
    return f


def ns_used(round_="a"):
    with C.lock(60):
        timed("chain-8", [C.chain(101, 8, OLD), C.chain(102, 8, OLD)], C.size(8), [*C.SAMPLED, *C.FULL], round_)
    f = families()
    f["group"] = np.floor(np.log2(f.nodes)).astype(int)
    jobs = [("one", f.index.tolist(), 0)] + [(w, list(x.index), int(x.nodes.min())) for w in C.FULL for _, x in f.groupby("group")]

    def do(job):
        way, games, least = job
        o = C.options("one", [500_000], seeds="1-5", scoring="plain") if way == "one" else C.options(way, [math.ceil(250_000 / least)], scoring="plain")
        if all((C.HOME / "time" / f"{safe(g)}_{way}_{round_}0.json").exists() for g in games):
            return
        r = C.rows_of(C.program("run", "--games", ",".join(g for g in games for _ in range(1 if way == "one" else 5)), *o, what="ns"))
        for g in games:
            v = [[int(x["touches"]), int(x["steps"]), float(x["seconds"])] for x in r if x["game"] == g]
            assert len(v) == 5, (g, len(v))
            C.write(C.HOME / "time" / f"{safe(g)}_{way}_{round_}0.json", json.dumps(v))
            C.write(C.HOME / "time" / f"{safe(g)}_{way}_{round_}1.json", "[]")
    C.turns(jobs, do, 25)
    show([("chain-8", w) for w in (*C.SAMPLED, *C.FULL)])
    for w in ("one", *C.FULL):
        v = [speed(safe(g), w) for g in f.index]
        m = [x["median"][30] for x in v]
        print(f"  75 used games, {w:6}: median of the medians {statistics.median(m):.1f} ns a node, from {min(m):.1f} to {max(m):.1f}; median over smallest up to {max(a / x['smallest'][30] for a, x in zip(m, v)):.2f}")


def show(keys):
    for k, w in keys:
        v = speed(k, w)
        each = TIMES if v["round"] == "long" else TIMES[-1:]
        print(f"  {k:46} {w:6}", "; ".join(f"{f'T{t} ' if len(each) > 1 else ''}{v['median'][t]:.1f} ns a node, smallest {v['smallest'][t]:.1f}{' MORE THAN 15% APART' if v['median'][t] > 1.15 * v['smallest'][t] else ''}" for t in each),
              f"; {v['per_step']:.1f} nodes a step ({v['round']})")


# ---------------------------------------------------------------- runs


def job(part, key, game, nodes, span, way, sp, works=WORKS, times=TIMES, seeds=SEEDS, batch=C.BATCH, build=None):
    """`sp`: {way: ns a node}, with `one`"""
    return dict(part=part, key=key, game=game, nodes=nodes, range=span, way=way, marks=C.marks_of(way, nodes, works, times, sp), seeds=seeds, batch=list(batch), scoring=scoring(nodes), speed=sp, build=build)


def file(j, folder="runs"):
    return C.HOME / folder / j["part"] / f"{j['key']}_{j['way']}.csv"


def go(j, folder="runs", options=None):
    f = file(j, folder)
    if f.exists():
        return
    if j["build"]:
        draw, stages, where = j["build"]
        C.chain(draw, stages, C.HOME / where)
    text = C.program("run", "--games", j["game"], *(options or C.options(j["way"], j["marks"].values(), j["batch"], j["seeds"], j["scoring"])), what=f"{folder} {j['part']} {j['key']} {j['way']}")
    C.write(f.with_suffix(".json"), json.dumps(j | dict(cpu=C.program.cpu, memory=C.program.memory)))
    C.write(f, text)


def read(j, folder="runs"):
    f = file(j, folder)
    j = json.loads(f.with_suffix(".json").read_text())                      # the marks it was run with
    out = []
    for r in C.readings(C.rows_of(f.read_text()), j["way"], j["marks"], j["nodes"], j["batch"][1]):
        out.append(dict(part=j["part"], game=j["key"], nodes=j["nodes"], range=j["range"], batch=f"{j['batch'][0]}/hold:{j['batch'][1]}" if r["holds"] is not None else "") | r)
    return out


def cost(j):
    """Core-seconds, roughly: the steps, reading and scoring, building"""
    top, seeds = max(j["marks"].values()), 4 if j["seeds"] == "1-4" else 1
    sampled = j["way"] in C.SAMPLED or j["way"] == "control"
    return (top * seeds if sampled else top * 2 * j["nodes"]) * j["speed"][j["way"]][30] * 1e-9 + 5e-8 * j["nodes"] * (3 + len(set(j["marks"].values())) * (seeds if sampled else 1))


def rule_jobs():
    sp = {w: speed("chain-8", w, "ba")["median"] for w in (*C.SAMPLED, *C.FULL)}        # the short runs: the rule was chosen before there were long ones
    chains = [job("used-chains", f"chain-{d}-8", f"file:{(OLD / f'chain-{d}-8.tree').as_posix()}", C.size(8), 2.0, w, {"one": sp["one"], w: sp[w]}, works=(), seeds="1", build=(d, 8, "trees-used"))
              for d in USED for w in (*C.SAMPLED, *C.FULL)]
    small = []
    for g, x in families().iterrows():
        one = speed(safe(g), "one")["median"]
        small += [job(f"used-{x.family}", safe(g), g, int(x.nodes), float(x.range), w, {"one": one, w: speed(safe(g), w)["median"]}, works=()) for w in C.FULL]
    return chains, small


def rule():
    from t70_count import logs
    chains, small = rule_jobs()
    C.turns([j for j in small + chains if not file(j).exists()], go, cost)
    d = pd.DataFrame([r for j in chains + small for r in read(j)])
    C.table(C.RESULTS / "t70-rule.csv", d.to_dict("records"))
    out = {}
    for part, x in d.groupby("part", sort=False):
        y = logs(x)
        full = y[list(C.FULL)]
        assert full.notna().all().all()
        m = full.mean()
        out[part.removeprefix("used-")] = dict(rule=m.idxmin(), games=int(x.game.nunique()), error={k: float(np.exp(v)) for k, v in m.items()})
        by = np.exp(full.groupby("mark").mean())
        print(f"{part}, {x.game.nunique()} games: {m.idxmin()}. Mean error at T3, T10, T30 together:", ", ".join(f"{k} {np.exp(v):.4g}" for k, v in m.items()))
        print(by.loc[["T3", "T10", "T30"]].map(lambda v: f"{v:.4g}").to_string())
        if part == "used-chains":
            s, r = y[list(C.SAMPLED)], y[m.idxmin()]
            for w in C.SAMPLED:
                g = (s[w] - r)
                print(f"  {w} over {m.idxmin()} at equal time, one seed: {np.exp(g.mean()):.3f};", ", ".join(f"{k} {np.exp(v):.3f}" for k, v in g.groupby('mark').mean().loc[["T3", "T10", "T30"]].items()))
            out["chains"]["better"] = s.mean().idxmin()
            out["chains"]["over_full"] = {w: float(np.exp((s[w] - r).mean())) for w in C.SAMPLED}
            old = pd.read_csv(C.RESULTS / "t44-length.csv")                 # the same runs with two checkpoints in place of three: equal to the last bit?
            old = old[(old.family == "chain") & (old.arm == "P1") & (old.stages == 8) & (old.seed == 1)].set_index(["draw", "target"])
            mine = x[x.way == "one"].set_index(["game", "mark"])
            n = 0
            for q in USED:
                for t in (10, 30):
                    a, b = old.loc[(q, t)], mine.loc[(f"chain-{q}-8", f"T{t}")]
                    assert (a.touches, a.steps, a.nash_conv_last) == (b.touches, b.steps, b.nash_conv_last) or abs(a.nash_conv - b.nash_conv) < 1e-13, (q, t)
                    n += a.nash_conv == b.nash_conv
            print(f"  one path, seed 1, at work 10 and 30: {n} of 80 readings are topic 44's bit for bit (scored `plain` here, `precise` there), the others within 1e-13")
    C.write(C.RESULTS / "t70-rule.json", json.dumps(out, indent=1))


def rules():
    r = json.loads((C.RESULTS / "t70-rule.json").read_text())
    return {k: v["rule"] for k, v in r.items()}


def fresh():
    import t70_games
    return t70_games.fresh()


def trees():
    """(key, names that share the timing, nodes, ways)"""
    full = rules()
    out = [(f"chain-{n}", [(d, n) for d in (101, 102)], C.size(n), [*C.SAMPLED, full["chains"]]) for n in STAGES]
    return out + [(safe(r.game), [r.game], r.nodes, [*C.SAMPLED, full[r.family]]) for r in fresh().itertuples()]


def ns(round_="a"):
    def do(t):
        key, games, nodes, ways = t
        timed(key, [C.chain(*g, OLD) if isinstance(g, tuple) else g for g in games], nodes, ways, round_)
    C.turns(trees(), do, lambda t: 1e-9 * 10 * (10 * t[2] + 5e5) * 200)
    speeds()


def speeds():
    rows = []
    for k, _, n, ways in trees():
        for w in ways:
            for r in ("a", "b", None):                                      # short, short again, and what counts
                if r != "b" or (C.HOME / "time" / f"{k}_{w}_b0.json").exists():
                    v = speed(k, w, r)
                    if r or v["round"] == "long":
                        rows += [dict(tree=k, nodes=n, way=w, round=v["round"], runs=v["runs"], T=t, median=round(v["median"][t], 3), smallest=round(v["smallest"][t], 3), nodes_a_step=round(v["per_step"], 2)) for t in TIMES]
    C.table(C.RESULTS / "t70-speed.csv", rows)
    show([(k, w) for k, _, _, ways in trees() for w in ways])


def ns_long():
    small = {C.size(9), *(r.nodes for r in fresh().itertuples() if r.part == "C")}

    def do(t):
        key, games, nodes, ways = t
        timed_long(key, [C.chain(*g, OLD) if isinstance(g, tuple) else g for g in games], nodes, ways, 5 if nodes in small else 10)
    C.turns(trees(), do, lambda t: 3 * (5 if t[2] in small else 10) * 30 * t[2] * 8e-8 + 1, lock=C.alone)
    speeds()


def jobs():
    """Every run of the plan, B and C first, then the chains from short to long"""
    full, out = rules(), []
    for r in fresh().itertuples():
        k = safe(r.game)
        v = {w: speed(k, w) for w in (*C.SAMPLED, full[r.family])}
        sp = {w: x["median"] for w, x in v.items()}
        works = WORKS if r.part == "B" else WORKS[:-1]
        new = [job(r.part, k, r.game, r.nodes, r.range, w, sp, works, (1, *TIMES)) for w in v]
        out += beside(new, k, sp, {}) if r.part == "C" else new
        if r.part == "B":                                                   # amendment 9: a clock that ticks as often a node as one path's
            share = v["one"]["per_step"] / v["every"]["per_step"]
            hold = max(1, round(C.BATCH[1] * share))
            out.append(job("B", k, r.game, r.nodes, r.range, "control", sp | {"control": sp["every"]}, works, (1, *TIMES), batch=(hold * max(1, round(C.BATCH[0] * share / hold)), hold)))
    for n in STAGES:
        v = {w: speed(f"chain-{n}", w) for w in (*C.SAMPLED, full["chains"])}
        sp, least = ({w: x[k] for w, x in v.items()} for k in ("median", "smallest"))
        works = WORKS[:-1] if n == LONG else WORKS
        new = [job("A", f"chain-{d}-{n}", f"file:{(C.HOME / 'trees' / f'chain-{d}-{n}.tree').as_posix()}", C.size(n), 2.0, w, sp, works[:-1] if n == 8 and d not in FEW else works, (1, *TIMES), build=(d, n, "trees"))
               for d in DRAWS for w in sp]
        out += beside(new, f"chain-{n}", sp, least) if n in (8, 9) else new
    return out


def beside(js, key, sp, least):
    """The same runs with the marks K and S"""
    short = {w: speed(key, w, "a")["median"] for w in sp}
    for j in js:
        j["marks"] |= {f"K{m[1:]}": x for m, x in C.marks_of(j["way"], j["nodes"], (), TIMES, short).items()}
        if least and any(sp[w][t] > 1.15 * least[w][t] for w in sp for t in TIMES):
            j["marks"] |= {f"S{m[1:]}": x for m, x in C.marks_of(j["way"], j["nodes"], (), TIMES, least).items()}
    return js


def price():
    js, total = jobs(), 0.0
    seen = {}
    for j in js:
        k = (j["part"], j["key"].split("-")[-1] if j["part"] == "A" else "")
        seen.setdefault(k, [0, 0.0])
        seen[k][0] += 1
        seen[k][1] += cost(j)
        total += cost(j)
    for (p, n), (c, s) in seen.items():
        print(f"  {p} {n + ' stages' if n else '':9} {c:4} runs, {s:6.0f} core-seconds")
    left = sum(cost(j) for j in js if not file(j).exists())
    print(f"all runs {total:.0f} core-seconds = {total / 3600:.3f} core-hours, {left:.0f} of them to come; spent {C.spent():.0f} = {C.spent() / 3600:.3f}; together {(left + C.spent()) / 3600:.3f}")
    print("works that belong to T3, T10, T30, and holds a player there and at work 3, 10, 30 (under 10: doesn't count):")
    for j in js:
        if j["way"] in ("one", "every", "control") and (j["part"] != "A" or j["key"].startswith(f"chain-{DRAWS[0]}-")):
            v = speed(j["key"] if j["part"] != "A" else "chain-" + j["key"].split("-")[-1], "every" if j["way"] == "control" else j["way"])["per_step"]
            h = {m: t / v / 2 / j["batch"][1] for m, t in j["marks"].items() if m not in ("w0.3", "w1", "w100")}
            print(f"  {j['part']} {j['key']:44} {j['nodes']:8} {j['way']:8} {v:7.1f} nodes a traversal, batch {j['batch'][0]}/{j['batch'][1]}; works", ", ".join(f"{j['marks'][f'T{t}'] / j['nodes']:.1f}" for t in TIMES),
                  "; holds", ", ".join(f"{m} {x:.0f}{'!' if x < 10 else ''}" for m, x in h.items()))


def run():
    if (C.HOME / "WAIT").exists():
        sys.exit("HOME/WAIT is there: the coordinator's word is missing")
    js = jobs()
    C.turns([j for j in js if not file(j).exists()], go, cost)
    rows = [r for j in js for r in read(j)]
    C.table(C.RESULTS / "t70-readings.csv", rows)
    print(f"{len(js)} runs, {len(rows)} readings, {sum(not r['counts'] for r in rows)} of them don't count; largest memory {max(json.loads(file(j).with_suffix('.json').read_text())['memory'] for j in js) / 1e9:.2f} GB; "
          f"{C.spent():.0f} core-seconds in all")


def same():
    """Whole runs again, and runs with one checkpoint only: the same numbers at the same place?"""
    js = [j for j in jobs() if (j["key"], j["way"]) in {("chain-391-4", "one"), ("chain-400-6", "every"), ("chain-405-8", rules()["chains"]), ("chain-410-8", "every")}]
    b = [j for j in jobs() if j["part"] == "B"]
    js += [b[0], b[len(b) // 2 // 4 * 4 + 3]]
    for j in js:
        with C.lock(cost(j)):
            go(j, "again")
            m, t = max(j["marks"].items(), key=lambda x: x[1])
            go(j, "bare", C.options(j["way"], [t], j["batch"], j["seeds"], j["scoring"]))
        a, b, c = (sorted(([r["seed"], int(r["touches"]), r["steps"], r["nash_conv"], r["nash_conv_last"], r["value"]] for r in C.rows_of(file(j, f).read_text()))) for f in ("runs", "again", "bare"))
        print(f"  {j['key']} {j['way']}: {len(a)} readings again {'the same bit for bit' if a == b else 'NOT THE SAME'}; with one checkpoint only, {len(c)} last readings {'the same' if all(x in a for x in c) else 'NOT THE SAME'}")


if __name__ == "__main__":
    stages = {"ns-used": ns_used, "rule": rule, "ns": ns, "ns-long": ns_long, "price": price, "run": run, "same": same}
    if len(sys.argv) < 2 or sys.argv[1] not in stages or sys.argv[2:] not in ([], ["b"]):
        sys.exit(__doc__)
    if sys.argv[1] != "price":
        C.begin(sys.argv[1])
    stages[sys.argv[1]](*sys.argv[2:])
