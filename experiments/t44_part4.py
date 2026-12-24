"""Topic 44, part 4: when does a stronger opponent in a quarter of the games start to pay?

    python experiments/t44_part4.py build     compiles t44_sampled.rs to its own binary on F:                                      (2 seconds)
    python experiments/t44_part4.py gate      the plan's gate on used draws; again until "all done"
    python experiments/t44_part4.py run       the arms and the full passes on draws 191 to 230, only after a gate that held; again until "all done"
    python experiments/t44_part4.py again D.. draws D once more, bit for bit against the parts
    python experiments/t44_part4.py tables    results/t44-part4.csv, results/t44-part4-tables.md
    python experiments/t44_part4.py level     stores the seconds an iteration of the ML session's training while nothing of ours runs

Plan and amendments 11 to 13 and 15 to 20: research_topics_3/44-length-and-memory.md in claude-scratch. Six stages, twist 1, win or loss; the rule, the shares and the
clock are described in t44_sampled.rs, the loss is t44_memory.py's (as committed in f8fb57b, by way of t44_sampled.py).

ARMS. `copy`: both players have the memory (share 0). `25%`: a quarter of each one's traversals against an opponent who remembers everything. `late`: a copy up to the
first pairing-step at or past a work of 1,000, then 25%. `full`: both remember everything. The loss is always the little-memory players' average policy, in % of
uniform play's NashConv. Work is the TOTAL: all nodes visited over the tree's, the strong opponents' traversals included.

GATE (amendment 17), used draws 151 to 190, seed 1: share 0 gives P10's copy (six-*.csv), share 100 its two trainings with a strong partner at equal traversals of the
pairing, `late` the copy up to 1,000, the old commands their old rows, all bit for bit. And with fixed policies what a traversal adds goes to 0.75 of the exact regrets
against the copy plus 0.25 of those against the strong opponent (off by at most 0.001 after a million traversals, 10 times less than after 10,000 or better).

VERDICTS (amendment 18), counts, ratio of MEAN losses over the 40 draws, seed 1. P12, 25% over copy at 10, 30 and 100: confirmed if at least 1 at all three, against if
0.9 or less at two. P13, the same at 3,000: confirmed at 0.7 or less, against above 0.9. P14, late over 25% at 3,000: confirmed at 1.1 or less, against at 1.5 or
more. Else undecided. *Narrow*: the 90% band (20,000 resamplings of the draws) crosses the line that decided. Geometric means take a loss below 0.01 as 0.01, and
differences of 0.01 points or less count as the same.
"""

import csv
import io
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t44_sampled as T

ROOT, RESULTS = T.ROOT, T.RESULTS
HOME, OLD = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t44/part4"), T.PARTS
EXE, PARTS, TREES = T.HOME / "bin/t44_part4.exe", HOME / "parts", HOME / "trees"
T.TREES = TREES                                                             # its payoff files belong here now
USED, DRAWS, WORK, MOST = range(151, 191), range(191, 231), (10, 30, 100, 300, 1000, 3000), 52 * 60
ARMS = {"copy": "0", "25%": "25", "late": "late"}
ORDER = [(m, a) for m in ("counts", "last2") for a in ARMS] + [("all", "copy")]
FLOOR, BEGUN, LOCK = 0.01, time.time(), threading.Lock()


# ---------------------------------------------------------------- runs


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in PARTS.glob("*.json"))


def held_up():
    """Why nothing new may start, or None"""
    if spent() > MOST:
        return "52 core-minutes are used up"
    logs = [p for p in T.RUNS.glob("*/log.jsonl") if time.time() - p.stat().st_mtime < 180]
    if logs:
        log, levels = max(logs, key=lambda p: p.stat().st_mtime), HOME / "levels.json"
        level = (json.loads(levels.read_text()) if levels.exists() else {}).get(log.parent.name)
        last = [json.loads(x)["iter_s"] for x in log.read_text().splitlines()[-3:]]
        if level is None:
            return f"the training {log.parent.name} is running and has no level yet (`level`)"
        if np.median(last) > 1.05 * level:
            return f"the training {log.parent.name} is slow: {last} s an iteration, without us {level}"


def level():
    log = max(T.RUNS.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime)
    x = [json.loads(v)["iter_s"] for v in log.read_text().splitlines()][1:][-8:]
    print(f"{log.parent.name}, written {time.time() - log.stat().st_mtime:.0f} s ago: {x}")
    if len(x) >= 4 and time.time() - log.stat().st_mtime < 180:
        f = HOME / "levels.json"
        f.write_text(json.dumps((json.loads(f.read_text()) if f.exists() else {}) | {log.parent.name: float(np.median(x))}))
        print("stored:", f.read_text())


def solver(*args, exe=EXE):
    return T.solver(*args, exe=exe)


def leaves(n, draw):
    with LOCK:
        return T.leaves(n, draw)


def together(jobs):
    """Two at a time; nothing new after 45 seconds or if the ML session's training slows down"""
    said = set()

    def go(job):
        name, make = job
        out = PARTS / f"{name}.csv"
        if out.exists():
            return True
        why = held_up() if time.time() - BEGUN < 45 else "45 seconds"
        if why:
            said.add(why)
            return False
        start = time.time()
        text, cpu = make()
        out.with_suffix(".json").write_text(json.dumps(dict(start=start, wall=time.time() - start, cpu=cpu)))
        out.with_suffix(".tmp").write_text(text)
        out.with_suffix(".tmp").replace(out)
        return True
    with ThreadPoolExecutor(2) as pool:
        done = list(pool.map(go, jobs))
    print(f"{sum(done)} of {len(done)} parts there, {spent() / 60:.1f} core-minutes so far, {time.time() - BEGUN:.0f} s" + (": all done" if all(done) else f"; stopped: {'; '.join(said)}"), flush=True)
    return all(done)


def make_run(draw, seed):
    works = [(WORK, ORDER)] if seed == 1 else [(WORK, ORDER[:3]), (WORK[:4], ORDER[3:])]
    text, cpu = "", 0
    for marks, arms in works:
        more, c = solver("shares", leaves(6, draw), 6, seed, ",".join(map(str, marks)), *(f"{m}:{ARMS[a]}" for m, a in arms))
        text, cpu = text + (more.split("\n", 1)[1] if text else more), cpu + c
    return text, cpu


def make_passes(draws):
    """Way A of t44_memory.py after 1,000 full passes"""
    m, start, rows = T.memory(), time.thread_time(), []
    U = [np.concatenate(x) for x in zip(*(m.payoffs(T.moves(d), 6) for d in draws))]
    for name in ("counts", "last2"):
        for _, p, average, last in m.learn(U, (name, name), every=1000):
            rows += [(name, d, p + 1, x, y) for d, x, y in zip(draws, average, last)]
    return pd.DataFrame(rows, columns=["memory", "draw", "player", "average", "last"]).to_csv(index=False), time.thread_time() - start


# ---------------------------------------------------------------- the gate


def table(text):
    return list(csv.DictReader(io.StringIO(text)))


GAINS = ("average1", "average2", "last1", "last2")


def make_shares(draw):
    """Shares 0, late and 100 against P10's raw rows, as text. A row a comparison: what, compared, same"""
    old = [r for r in table((OLD / f"six-{draw}.csv").read_text())]
    pick = lambda first, second: [r for r in old if (r["first"], r["second"]) == (first, second)]
    new, cpu = solver("shares", leaves(6, draw), 6, 1, "100,300,1000", "counts:0", "counts:late")
    rows = []
    for share in ("0", "late"):
        a, b = [r for r in table(new) if r["share"] == share], pick("counts", "counts")
        rows.append((f"share {share}", len(b), len(a) == len(b) and all(x["steps_c"] == y["steps"] and all(x[k] == y[k] for k in ("target", "touches") + GAINS) for x, y in zip(a, b))))
    steps = ",".join(r["steps"] for r in pick("counts", "all"))
    text, more = solver("apart", leaves(6, draw), 6, 1, steps, "counts")
    for pair in (("counts", "all"), ("all", "counts")):
        a, b = [r for r in table(text) if (r["first"], r["second"]) == pair], pick(*pair)
        rows.append((f"share 100, {pair[0]} and {pair[1]}", len(b), len(a) == len(b) and all(all(x[k] == y[k] for k in ("steps",) + GAINS) for x, y in zip(a, b))))
    return listing(rows), cpu + more


def listing(rows):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([("what", "compared", "same"), *rows])
    return out.getvalue()


def make_old():
    """The old commands: P10's raw parts once more, and the rest against the old binary"""
    rows, cpu = [], 0
    for d in (151, 158, 175):
        text, c = solver("run", leaves(6, d), 6, "1", "100,300,1000", "counts,all", "all,counts", "counts,counts")
        rows, cpu = rows + [(f"run, six stages, draw {d}", text.count("\n") - 1, text == (OLD / f"six-{d}.csv").read_text())], cpu + c
    text, c = solver("run", leaves(4, 12), 4, "1,2", ",".join(map(str, T.FOUR)), "counts,all", "all,counts", "counts,counts")
    rows, cpu = rows + [("run, four stages, draw 12", text.count("\n") - 1, text == (OLD / "four-12.csv").read_text())], cpu + c
    pairs = list(dict.fromkeys(t for a in T.ARMS.values() for t in a))
    text, c = solver("run", leaves(8, 160), 8, "1,2", ",".join(map(str, T.WORK[:6])), *pairs)
    old = [r for r in table((OLD / "run-160.csv").read_text()) if r["seed"] != "3" and float(r["target"]) <= T.WORK[5]]
    rows, cpu = rows + [("run, eight stages, draw 160, up to 30", len(old), table(text) == old)], cpu + c
    for d in (151, 175):                                                    # last2 and full memory, which P10 didn't run at six stages
        text, c = solver("run", leaves(6, d), 6, "1", "30,300", "last2,last2", "last2,all", "all,last2", "all,all", exe=T.EXE)
        old, cpu = table(text), cpu + c
        text, c = solver("shares", leaves(6, d), 6, 1, "30,300", "last2:0", "all:0")
        new, cpu = table(text), cpu + c
        same = [all(x[k] == y[k] for k in ("target", "touches") + GAINS) for x, y in zip(new, old[:2] + old[6:])]
        rows.append((f"share 0, last2 and all, draw {d}", len(same), all(same)))
        text, c = solver("apart", leaves(6, d), 6, 1, ",".join(r["steps"] for r in old[2:4]), "last2")
        new, cpu = sorted(table(text), key=lambda r: r["first"] == "all"), cpu + c
        same = [all(x[k] == y[k] for k in ("first", "steps") + GAINS) for x, y in zip(new, old[2:6])]
        rows.append((f"share 100, last2, draw {d}", len(same), len(new) == 4 and all(same)))
    policy, r = TREES / "old-policy.f64", np.random.default_rng(3)
    out = []
    for exe in (T.EXE, EXE):
        solver("policy", leaves(6, 151), 6, 1, 30, "counts,last2", TREES / f"{exe.stem}-policy.f64", exe=exe)
        maps = [T.memory().states(m, 6) for m in ("counts", "last2")]
        if exe == T.EXE:
            np.concatenate([T.expand([r.dirichlet((1, 1), (1, x.max() + 1, 2)) for x in m], m) for m in maps]).astype("<f8").tofile(policy)
        solver("probe", leaves(6, 151), 6, 1, 10 ** 5, "counts,last2", policy, TREES / f"{exe.stem}-probe.f64", exe=exe)
        out.append([solver("score", leaves(6, 151), 6, policy, exe=exe)[0], *((TREES / f"{exe.stem}-{k}.f64").read_bytes() for k in ("policy", "probe"))])
    rows += [(f"{k}, old binary against new", 1, a == b) for k, a, b in zip(("score", "policy", "probe"), *out)]
    return listing(rows), cpu


def make_mixed(n, draw, name):
    """Fixed random policies for all four players: what a traversal of each little-memory player adds, against exact numbers"""
    m, r, rows, cpu = T.memory(), np.random.default_rng(draw), [], 0
    U, maps = m.payoffs(T.moves(draw), n), {k: m.states(k, n) for k in (name, "all")}
    who = [(0, name), (1, name), (0, "all"), (1, "all")]                    # S1, S2, F1, F2: seat and memory
    policy = [[r.dirichlet((1, 1), (1, x.max() + 1, 2)) for x in maps[k]] for _, k in who]
    wide = [[x[:, i] for x, i in zip(s, maps[k])] for s, (_, k) in zip(policy, who)]
    G = m.gather(maps[name])

    def regrets(p, other):
        v, out = m.ends(U[p], m.reaches(wide[other], 1 - p)[-1]), []
        for k in reversed(range(n)):
            q = m.pull(v, p)
            v = (q * wide[p][k]).sum(-1)
            out.insert(0, (G[k] @ (q - v[..., None]).reshape(1, -1, 4)).reshape(1, -1, 2, 2))
        return T.expand(out, maps[name])

    # the average: chance's 1/4 for the other's two types; player 2's node stands once for each hidden action of player 1's
    weights = np.concatenate([T.expand([(G[k] @ m.reaches(wide[p], p)[k])[..., None] * policy[p][k] * (1 + p) / 2 for k in range(n)], maps[name]) for p in (0, 1)])
    copy, strong = (np.concatenate([regrets(0, a), regrets(1, b)]) for a, b in ((1, 0), (3, 2)))
    file, out = TREES / f"mixed-{draw}.f64", TREES / f"mixed-{draw}-out.f64"
    np.concatenate([T.expand(s, maps[k]) for s, (_, k) in zip(policy, who)]).astype("<f8").tofile(file)
    for share, part in (("0", 0.0), ("25", 0.25), ("100", 1.0)):
        exact = (1 - part) * copy + part * strong
        for size in (10 ** 4, 10 ** 5, 10 ** 6):                            # traversals of each little-memory player
            cycles = size // {"0": 10, "25": 40, "100": 10}[share]
            cpu += solver("mixed", leaves(n, draw), n, 1, cycles, f"{name}:{share}", file, out)[1]
            x = np.fromfile(out, "<f8")
            half = len(x) // 2
            rows.append((n, draw, name, share, size, np.abs(x[:half] - exact).max(), np.abs(x[half:] - weights).max(), np.abs(copy - strong).max()))
    return pd.DataFrame(rows, columns=["stages", "draw", "memory", "share", "traversals", "regrets", "weights", "apart"]).to_csv(index=False), cpu


MIXED = ((3, 1, "counts"), (4, 2, "last2"), (4, 3, "counts"), (4, 5, "counts"))


def gate():
    held = []
    say = lambda name, ok, more="": (held.append(bool(ok)), print("holds" if ok else "FAILS", name, more))
    rows = [r | dict(draw=d) for d in USED for r in table((PARTS / f"gate-{d}.csv").read_text())]
    for what in dict.fromkeys(r["what"] for r in rows):
        x = [r for r in rows if r["what"] == what]
        say(what, len(x) == len(USED) and all(r["same"] == "True" and int(r["compared"]) == 3 for r in x), f"{len(x)} draws, {sum(int(r['compared']) for r in x)} rows bit for bit against P10's; not the same: {[r['draw'] for r in x if r['same'] != 'True']}")
    for r in table((PARTS / "gate-old.csv").read_text()):
        say(r["what"], r["same"] == "True" and int(r["compared"]) > 0, f"{r['compared']} compared")
    for n, d, name in MIXED:
        t = pd.read_csv(PARTS / f"gate-mixed-{d}.csv")
        for share, x in t.groupby("share"):
            a, b = x.iloc[0], x.iloc[-1]
            ok = all(b[c] <= 0.001 and b[c] <= a[c] / 10 for c in ("regrets", "weights"))
            say(f"fixed policies, share {share}, {n} stages, draw {d}, {name}:", ok, "largest error of regrets " + ", ".join(f"{v:.1e}" for v in x.regrets) + "; of the average's weights "
                + ", ".join(f"{v:.1e}" for v in x.weights) + f"; the two opponents' regrets differ by up to {a['apart']:.3f}")
    print("GATE", "holds" if all(held) else "FAILS")
    return all(held)


# ---------------------------------------------------------------- tables


def read():
    """The runs [(memory, arm), seed, target] x draw and the full passes [memory, policy] x draw, in % of uniform play's NashConv; the raw rows"""
    whole, name = pd.Series(T.uniform(6, DRAWS)), {v: k for k, v in ARMS.items()}
    raw = pd.concat([pd.read_csv(PARTS / f"run-{d}-{s}.csv", dtype={"share": str}).assign(draw=d) for d in DRAWS for s in (1, 2)], ignore_index=True)
    raw["arm"] = raw.share.map(name)
    raw["uniform"] = raw.draw.map(whole)
    x = raw.assign(loss=100 * (raw.average1 + raw.average2) / raw.uniform).pivot(index="draw", columns=["memory", "arm", "seed", "target"], values="loss").sort_index(axis=1)
    passes = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob("passes-*.csv"))], ignore_index=True)
    passes["better"] = passes[["average", "last"]].min(axis=1)
    y = passes.groupby(["draw", "memory"])[["average", "better"]].sum().mul(100 / whole, level="draw", axis=0).unstack("memory")
    assert x.shape[0] == y.shape[0] == len(DRAWS) and not y.isna().any().any()
    wide = passes.pivot(index=["memory", "draw"], columns="player", values=["average", "last"])
    wide.columns = [f"{a}{b}" for a, b in wide.columns]
    more = wide.reset_index().assign(arm="full passes", seed=0, target=1000)
    return x, y, pd.concat([raw.drop(columns="share"), more.assign(uniform=more.draw.map(whole))])


GEO = lambda v: np.exp(np.log(np.maximum(v, FLOOR)).mean(-1))
MIDDLE = {"means": lambda v: v.mean(-1), "medians": lambda v: np.median(v, -1), "geometric means": GEO}


def ratios(a, b):
    a, b = np.asarray(a), np.asarray(b)
    i = np.random.default_rng(44).integers(len(a), size=(20000, len(a)))
    return {k: (f(a) / f(b), *np.quantile(f(a[i]) / f(b[i]), (0.05, 0.95))) for k, f in MIDDLE.items()}


def verdict(name, found):
    """`found`: ratio, low, high at each mark"""
    r = [f[0] for f in found]
    crosses = lambda line, which: any(low < line < high for (_, low, high), w in zip(found, which) if w)
    if name == "P12":
        said, line, which = ("confirmed", 1, [True] * 3) if min(r) >= 1 else ("against", 0.9, [v <= 0.9 for v in r]) if sum(v <= 0.9 for v in r) >= 2 else ("undecided", None, [])
    elif name == "P13":
        said, line = ("confirmed", 0.7) if r[0] <= 0.7 else ("against", 0.9) if r[0] > 0.9 else ("undecided", None)
        which = [True]
    else:
        said, line = ("confirmed", 1.1) if r[0] <= 1.1 else ("against", 1.5) if r[0] >= 1.5 else ("undecided", None)
        which = [True]
    return said + (", narrow" if line and crosses(line, which) else "")


CLAIMS = {"P12": ("25%", "copy", (10, 30, 100)), "P13": ("25%", "copy", (3000,)), "P14": ("late", "25%", (3000,))}


def overtaking(x, memory, seed, goal):
    a, b = (x[memory, arm, seed].mean() for arm in ("25%", "copy"))
    marks = list(a.index)
    first = next((i for i in range(len(marks)) if all(a[w] < b[w] for w in marks[i:])), None)
    if first is None:
        return f"not by {marks[-1]:,} (ratio there {a[marks[-1]] / b[marks[-1]]:.3f})"
    if first == 0:
        return f"ahead from the first mark, {marks[0]}"
    w0, w1 = marks[first - 1], marks[first]
    r0, r1 = (math.log(a[w] / b[w]) for w in (w0, w1))
    f = r0 / (r0 - r1)
    at, there = w0 * (w1 / w0) ** f, b[w0] * (b[w1] / b[w0]) ** f
    text = f"from the mark {w1:,} on; read off in between: {at:,.0f}. The copy's mean loss is {there:.2f} there and {b[w1]:.2f} at {w1:,}, which is {there / goal:.2f} and {b[w1] / goal:.2f} times its {goal:.2f} after 1,000 full passes"
    return text + f"; at {marks[-1]:,} it is {b[marks[-1]]:.2f}"


def tables():
    x, y, raw = read()
    raw.sort_values(["memory", "arm", "seed", "draw", "target"])[["memory", "arm", "seed", "draw", "target", "steps_c", "steps_x1", "steps_x2", "touches", *GAINS, "uniform"]].to_csv(
        RESULTS / "t44-part4.csv", index=False)
    out = ["# Topic 44, part 4: a stronger opponent in a quarter of the games", "", "Made by `python experiments/t44_part4.py tables`; the words are explained in that script. Six stages, "
           f"draws {DRAWS[0]} to {DRAWS[-1]}, twist 1, win or loss. Losses in % of uniform play's NashConv, average policy, by total work.", ""]
    row = lambda *c: out.append("| " + " | ".join(str(v) for v in c) + " |")
    head = lambda *c: (row(*c), row(*["---"] * len(c)))
    show = lambda v: f"**{v[0]:.3f}** ({v[1]:.3f} to {v[2]:.3f})"
    out += ["## Verdicts, by rule: ratio of mean losses, counts", ""]
    head("", "Random seed", "Work", "Ratio of means (90% band)", "By rule", "Without the four draws with the largest losses", "By rule", "Those draws")
    for name, (a, b, marks) in CLAIMS.items():
        for seed in (1, 2):
            whole, less, gone = [], [], []
            for w in marks:
                p, q = x["counts", a, seed, w], x["counts", b, seed, w]
                far = ((p + q) / 2).nlargest(4).index
                whole.append(ratios(p, q)["means"])
                less.append(ratios(p.drop(far), q.drop(far))["means"])
                gone.append(", ".join(map(str, sorted(far))))
            row(f"**{name}** {a} over {b}", "1, decides" if seed == 1 else "2, beside", ", ".join(f"{w:,}" for w in marks), "; ".join(map(show, whole)), f"**{verdict(name, whole)}**",
                "; ".join(map(show, less)), verdict(name, less), "; ".join(gone))
    out += ["", "## Overtaking: the first mark from which 25%'s mean loss stays below the copy's", ""]
    for memory in ("counts", "last2"):
        for seed in (1, 2):
            out.append(f"- {memory}, seed {seed}{' (marks up to 300 only)' if memory == 'last2' and seed == 2 else ''}: {overtaking(x, memory, seed, y['average'][memory].mean())}.")
    marks = [f"{w:,}" for w in WORK]
    for title, f in (("Mean", "mean"), ("Median", "median")):
        out += ["", f"## {title} loss", ""]
        head("Memory", "Arm", "Random seed", *marks)
        for memory, arm in ORDER:
            for seed in (1, 2):
                v = getattr(x[memory, arm, seed], f)()
                row(memory, "both remember everything" if memory == "all" else arm, seed, *(f"{v[w]:.2f}" if w in v.index and not np.isnan(v[w]) else "" for w in WORK))
        out += ["", "The copy after 1,000 full passes, average policy (better of average and last): " + "; ".join(f"{m} {getattr(y['average'][m], f)():.2f} ({getattr(y['better'][m], f)():.2f})" for m in ("counts", "last2")) + "."]
    for a, b, some in (("25%", "copy", WORK), ("late", "25%", (3000,))):
        out += ["", f"## {a} over {b}", "", "Lower, higher, same: on how many draws the first loses less, more, or within 0.01 points.", ""]
        head("Memory", "Random seed", "Work", "Ratio of means", "Ratio of medians", "Ratio of geometric means", "Lower, higher, same")
        for memory in ("counts", "last2"):
            for seed in (1, 2):
                for w in some:
                    if (memory, a, seed, w) in x and not x[memory, a, seed, w].isna().any():
                        p, q = x[memory, a, seed, w], x[memory, b, seed, w]
                        r = ratios(p, q)
                        row(memory, seed, f"{w:,}", *(show(r[k]) for k in MIDDLE), f"{(p < q - FLOOR).sum()}, {(p > q + FLOOR).sum()}, {((p - q).abs() <= FLOOR).sum()}")
    out += ["", "## Per draw, counts, random seed 1", ""]
    cols = [("copy", 100), ("25%", 100), ("copy", 1000), ("25%", 1000), ("copy", 3000), ("25%", 3000), ("late", 3000)]
    head("Draw", *(f"{a} {w:,}" for a, w in cols), "copy, full passes", "full memory 3,000")
    for d in DRAWS:
        row(d, *(f"{x['counts', a, 1, w][d]:.2f}" for a, w in cols), f"{y['average']['counts'][d]:.2f}", f"{x['all', 'copy', 1, 3000][d]:.2f}")
    (RESULTS / "t44-part4-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def again(draws):
    for d in draws:
        for seed in (1, 2):
            text, cpu = make_run(d, seed)
            print(f"draw {d}, seed {seed}: {text.count(chr(10)) - 1} rows, bit for bit the same: {text == (PARTS / f'run-{d}-{seed}.csv').read_text()}, {cpu:.0f} s of processor time", flush=True)


def main(what, *more):
    T.idle()
    for d in (PARTS, TREES):
        d.mkdir(parents=True, exist_ok=True)
    if what == "build":
        subprocess.run(["rustc", "-O", "--edition", "2024", "experiments/t44_sampled.rs", "-o", str(EXE)], cwd=ROOT, check=True)
    elif what == "gate":
        jobs = [("gate-old", make_old)] + [(f"gate-mixed-{d}", lambda n=n, d=d, m=m: make_mixed(n, d, m)) for n, d, m in MIXED] + [(f"gate-{d}", lambda d=d: make_shares(d)) for d in USED]
        if together(jobs):
            (HOME / "gate.txt").write_text("holds" if gate() else "fails")
    elif what == "run":
        assert (HOME / "gate.txt").read_text() == "holds", "the gate comes first"
        jobs = [(f"passes-{d}", lambda d=d: make_passes(range(d, d + 5))) for d in DRAWS[::5]]
        together(jobs + [(f"run-{d}-{s}", lambda d=d, s=s: make_run(d, s)) for d in DRAWS for s in (1, 2)])
    elif what == "again":
        again(map(int, more))
    elif what == "tables":
        tables()
    elif what == "level":
        level()


if __name__ == "__main__":
    main(*sys.argv[1:])
