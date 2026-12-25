"""Topic 49: does easing off the pull, the uniform share or the step at the end of training help or hurt? Runs and analysis

    python experiments/t49_easing.py level      the training run's seconds an iteration while nothing of ours computes; needed once for every new run
    python experiments/t49_easing.py gauge      draws 1 to 12 at two stages, base B, `keep` only, 30 to 1,000 traversals: chooses K (t49/k.json)
    python experiments/t49_easing.py explore    draws 1 to 12 at two stages, bases A and B, all branches, K, 1,000 and exact
    python experiments/t49_easing.py six-time   draw 1 at six stages, base B, K, 16 K and exact: what a game costs
    python experiments/t49_easing.py six        draws 1 to 6 at six stages, the same
    python experiments/t49_easing.py effects    effects, bands, spreads and gauges of all parts there are; readings.csv
    python experiments/t49_easing.py price      what the real run (draws 231 to 310) will take, from the parts' processor time
    python experiments/t49_easing.py real-first --fresh   draw 231 in every cell of the real run: times and whether the parts are whole, no values
    python experiments/t49_easing.py real --fresh         the real run, draws 231 to 310, two seeds. Two stages: bases A and B, K, 10,000 and exact; six: base B, K,
                                                          16 K and exact

Plan and amendments: research_topics_5/49-easing-off-noise-and-length.md in claude-scratch. The program is examples/t49_easing.rs, the games are topic 44's
(44-pilot/chain.py, imported). A run starts no new part after 50 seconds: call it again until it says "all done". Two processes at most, idle priority, everything in
F:/claude-hdd-scratch/rust_mc_cfr-lab/t49. Nothing new starts while the ML session's training is more than 5% slower than its level, or above LIMIT core-seconds.
Draws outside 1 to 12 are refused without --fresh.

GAUGE: NashConv of the last policy over that of the averaged one in `keep`, geometric mean over draws, seeds and the five readings. K is the number of traversals whose
gauge is nearest to 2.6 by the ratio. SCORE: median of the averaged policy's five readings. EFFECT: score of a branch over that of `keep`; seeds are averaged in
logarithms first, then the geometric mean over the draws. BAND: 5% to 95% of 10,000 redrawings of the draws. SPREAD: standard deviation between draws of ln(effect).
"""
import ctypes
import io
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")

import numpy as np
import pandas as pd

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t49")
EXE = HOME / "bin" / "t49_easing-3f36e4e+t49.exe"
RUNS = Path("D:/claud-ssd-scratch/randbats9/learn/runs")                    # read only: the ML session's
IDLE = 0x40
BASES, SHARE = {"A": (1, 0.1), "B": (3.7, 0.027)}, 0.05                     # step, pull
BRANCHES = ("keep", "pull", "share", "pull+share", "pull+step")
TARGET, CHOICES = 2.6, (30, 100, 300, 1000)
USED, FRESH = range(1, 13), range(231, 311)
LIMIT = 119 + 3600                                                          # core-seconds of this driver, its parts and the tests: 119 before the fresh draws, then 1.0 core-hours
BEGUN = time.time()
STOPPED = []                                                                # why nothing more was started, if it wasn't the clock


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes, k.GetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32], [ctypes.c_void_p]
    k.SetPriorityClass(k.GetCurrentProcess(), IDLE)
    assert k.GetPriorityClass(k.GetCurrentProcess()) == IDLE


def processor(p):
    """The processor time of a finished process, in seconds"""
    a = [wintypes.FILETIME() for _ in range(4)]
    assert ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(p._handle)), *map(ctypes.byref, a))
    return sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in a[2:]) / 1e7


# ---------------------------------------------------------------- the training beside us


def training():
    """(run, seconds of its last iterations) of the newest log, or None if it wasn't written to in the last 3 minutes"""
    p = max(RUNS.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime)
    if time.time() - p.stat().st_mtime > 180:
        return None
    seconds = []
    for line in p.read_text().splitlines():
        try:
            seconds.append(json.loads(line)["iter_s"])
        except (json.JSONDecodeError, KeyError):
            pass
    return p.parent.name, seconds


def levels():
    f = HOME / "level.json"
    return json.loads(f.read_text()) if f.exists() else {}


def slow():
    """Why nothing may start now, or None"""
    now = training()
    if now is None:
        return None
    run, seconds = now
    if run not in levels():
        return f"no level for the training run {run}: call `level` first"
    here = float(np.median(seconds[-3:]))
    if here > 1.05 * levels()[run]:
        return f"{run} takes {here:.2f} s an iteration, its level is {levels()[run]:.2f}: stopped"


# ---------------------------------------------------------------- runs


def tree(draw, stages, fresh=False):
    """The game's file, written if it isn't there"""
    if draw not in USED and not fresh:
        raise SystemExit(f"draw {draw} isn't one of 1 to 12: refused without --fresh")
    from chain import moves, write
    p = HOME / "trees" / f"chain-{draw}-{stages}.tree"
    if not p.exists():
        write(p.with_suffix(".tmp"), moves(draw), stages)
        p.with_suffix(".tmp").replace(p)
    return f"file:{p.as_posix()}"


def spent():
    """Core-seconds of all parts and of this script's earlier calls"""
    f = HOME / "spent.csv"
    return sum(float(x.split(",")[1]) for x in f.read_text().splitlines()) if f.exists() else 0.0


def part(job):
    base, stages, batch, branches, draw, seed = job
    return HOME / "parts" / f"{base}-{stages}-{batch}-{'all' if branches == BRANCHES else '_'.join(branches)}-{draw}-{seed}.csv"


def run(job, fresh=False):
    base, stages, batch, branches, draw, seed = job
    game = tree(draw, stages, fresh)
    p = subprocess.Popen([str(EXE), "run", game, *map(str, BASES[base]), str(SHARE), str(batch), str(seed), ",".join(branches)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=IDLE)
    out, err = p.communicate()
    if p.returncode:
        raise RuntimeError(f"{job}: {err[-400:]}")
    cpu = processor(p)
    f = part(job)
    f.with_suffix(".tmp").write_text(f"# {cpu}\n{out}")
    f.with_suffix(".tmp").replace(f)
    return cpu


def together(jobs, fresh=False):
    """Two at a time, in the given order, no new one after 50 seconds. Says whether all are there"""
    todo = [j for j in jobs if not part(j).exists()]
    used, stop = [], []

    def go(job):
        if stop or time.time() - BEGUN > 50:
            return
        if why := slow():
            stop.append(why)
        elif before + sum(used) > LIMIT:
            stop.append(f"{LIMIT} core-seconds are used up")
        else:
            used.append(run(job, fresh))
    before = spent()
    for draw, stages in sorted({(j[4], j[1]) for j in todo}):               # here, so that two threads don't write the same file
        tree(draw, stages, fresh)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(go, todo))
    with open(HOME / "spent.csv", "a") as f:
        f.write(f"parts,{sum(used):.3f},{len(used)}\n")
    left = sum(not part(j).exists() for j in jobs)
    STOPPED.extend(stop)
    now = training()
    print(f"{len(jobs) - left} of {len(jobs)} parts there, {sum(used):.1f} core-seconds now, {before + sum(used):.0f} in all, {time.time() - BEGUN:.0f} s; "
          + (f"training {now[0]}: {np.mean(now[1][-5:]):.2f} s an iteration" if now else "no training") + (": all done" if not left else ""), *stop, sep="\n", flush=True)
    return not left


def chosen():
    return json.loads((HOME / "k.json").read_text())["K"]


def gauge_jobs():
    return [("B", 2, k, ("keep",), d, s) for k in CHOICES for d in USED for s in (1, 2)]


def cells(stages, bases, draws, seeds, noises):
    """All branches; exact values have no seed. The dearest first"""
    order = sorted(set(noises), key=lambda k: -k if k else 0)
    return [(b, stages, k, BRANCHES, d, s) for k in order for b in bases for d in draws for s in (seeds if k else (1,))]


def explore_jobs():
    return cells(2, "AB", USED, (1, 2), (chosen(), 1000, 0))


def six_jobs(draws):
    return cells(6, "B", draws, (1,), (chosen(), 16 * chosen(), 0))


def real_jobs(draws=FRESH, seeds=(1, 2)):
    """Amendments 16 and 17: 10,000 in place of 1,000, and all 80 draws at six stages too"""
    jobs = cells(6, "B", draws, seeds, (chosen(), 16 * chosen(), 0)) + cells(2, "BA", draws, seeds, (chosen(), 10_000, 0))
    return sorted(jobs, key=lambda j: (j[2] == 10_000, j[2] == 10_000 and j[0] == "A", j[2] > 1000))    # what has no line comes last, in case the limit is reached


def whole(job):
    """Whether a part has every row: the trunk's 2, 2 + 10 a branch, the gaps of `keep`, all finite numbers"""
    rows = [x.split(",") for x in part(job).read_text().splitlines()[2:]]
    return len(rows) == 2 + 12 * len(job[3]) + 1 + job[1] and all(len(x) == 5 and 0 <= float(x[4]) < 2 for x in rows)


# ---------------------------------------------------------------- analysis


def read(jobs):
    """The parts of `jobs` that are there, a row a reading"""
    out = []
    for job in jobs:
        if part(job).exists():
            d = pd.read_csv(part(job), comment="#")
            for name, v in zip(("base", "stages", "batch", "set", "draw", "seed"), job):
                d[name] = "all" if v == BRANCHES else "+".join(v) if name == "set" else v
            d["cpu"] = float(part(job).read_text().split(maxsplit=2)[1])
            out.append(d)
    return pd.concat(out, ignore_index=True)


def by_draw(x):
    """A draw's mean over its seeds and a 90% band over the draws of the mean of a series indexed by draw"""
    x = np.asarray(x, float)
    i = np.random.default_rng(49).integers(len(x), size=(10_000, len(x)))
    return x.mean(), *np.quantile(x[i].mean(1), (.05, .95)), x.std(ddof=1)


def gauge(d):
    """ln(last / average) in `keep`: the means of the draws (index)"""
    k = d[(d.what == "second") & (d.branch == "keep")].pivot_table(index=["draw", "seed", "pass"], columns="policy", values="value")
    return np.log(k["last"] / k["avg"]).groupby(level=["draw", "seed"]).mean().groupby(level="draw").mean()


def logs(d, policy="avg"):
    """ln(effect) of each branch: rows draws, columns branches"""
    x = d[(d.what == "second") & (d.policy == policy)].groupby(["draw", "seed", "branch"]).value.median()
    x = np.log(x).unstack("branch")
    return x.sub(x["keep"], axis=0).groupby(level="draw").mean()[list(BRANCHES[1:])]


def show(name, x, f=math.exp):
    m, low, high, sd = by_draw(x)
    print(f"  {name:34} {f(m):6.2f}  ({f(low):5.2f} to {f(high):5.2f})   spread {sd:.2f}   " + " ".join(f"{f(v):.2f}" for v in x))


def show_gauge():
    d = read(gauge_jobs())
    print("GAUGE, base B, two stages: NashConv(last) / NashConv(average) in keep; the draws' own values behind it")
    out = {}
    for k in CHOICES:
        x = gauge(d[d.batch == k])
        out[k] = math.exp(x.mean())
        show(f"K = {k}", x)
        r = d[(d.batch == k) & (d.what == "second")].groupby("policy").value.apply(lambda v: math.exp(np.log(v).mean()))
        print(f"  {'':34} NashConv over the range, geometric means: average {r['avg']:.4f}, last {r['last']:.4f}")
    return out


def effects():
    lists = [("two stages", explore_jobs()), ("six stages", six_jobs(range(1, 7)))]
    d = {n: read(j) for n, j in lists if any(part(x).exists() for x in j)}
    pd.concat(d.values()).to_csv(HOME / "readings.csv", index=False)
    have = {}
    for where, x in d.items():
        for (base, batch), y in x.groupby(["base", "batch"]):
            have[base, y.stages.iloc[0], batch] = logs(y)
            draws, seeds = y.draw.nunique(), y.seed.nunique()
            print(f"\n{where}, base {base}, {f'{batch} traversals' if batch else 'exact'}, {draws} draws, {seeds} seed{'s' * (seeds > 1)}. Effect over keep (90% band), spread of ln, each draw")
            for policy in ("avg", "last"):
                e = logs(y, policy)
                for b in e:
                    show(f"{b}" + (", last policy" if policy == "last" else ""), e[b])
            show("gauge of keep", gauge(y))
            g = y[y.what == "gap"].groupby("pass").value.mean()
            r = y[(y.what == "second") & (y.branch == "keep") & (y.policy == "avg")].groupby(["draw", "seed"]).value.median()
            print(f"  NashConv of keep {math.exp(np.log(r).mean()):.4f} (geometric mean); gap between the actions, all and by stage: " + " ".join(f"{v:.3f}" for v in g))
            if seeds > 1:
                s = y[(y.what == "second") & (y.policy == "avg")].groupby(["draw", "seed", "branch"]).value.median()
                s = np.log(s).unstack("branch")
                s = s.sub(s["keep"], axis=0)[list(BRANCHES[1:])].unstack("seed")
                print("  spread between the two seeds of one draw, ln(effect): " + ", ".join(f"{b} {np.sqrt(((s[b][1] - s[b][2]) ** 2 / 2).mean()):.2f}" for b in BRANCHES[1:]))
    print("\nDIFFERENCES of ln(effect) by draw, shown as ratios of effects")
    k = chosen()
    for base in "AB":
        for other in (1000, 0):
            if (base, 2, k) in have and (base, 2, other) in have and other != k:
                show(f"P2, base {base}: pull+share, {k} / {other or 'exact'}", have[base, 2, k]["pull+share"] - have[base, 2, other]["pull+share"])
        for batch in (k, 1000, 0):
            if (base, 2, batch) in have:
                e = have[base, 2, batch]
                show(f"P4, base {base}, {batch or 'exact'}: pull / share", e["pull"] - e["share"])
                m = e.mean()
                print(f"  {'':34} shares of ln(pull+share): pull {m['pull'] / m['pull+share']:.2f}, share {m['share'] / m['pull+share']:.2f}")
    for batch in (k, 16 * k, 0):
        if ("B", 6, batch) in have:
            six = have["B", 6, batch]
            two = have["B", 2, k if batch else 0].loc[six.index]
            show(f"P3: two stages {k if batch else 'exact'} / six {batch or 'exact'}", two["pull+share"] - six["pull+share"])


def price():
    k = chosen()
    d = pd.concat([read(explore_jobs()), read(six_jobs(range(1, 7)))]).drop_duplicates(["base", "stages", "batch", "draw", "seed"])
    one = d.groupby(["stages", "batch"]).cpu.agg(["mean", "max", "count"])
    print("Processor seconds of one part (trunk, five branches), from the parts there are\n", one.round(2))
    for seeds in ((1,), (1, 2)):
        jobs = pd.DataFrame([(j[1], j[2]) for j in real_jobs(seeds)], columns=["stages", "batch"]).value_counts()
        cost = {c: n * one["mean"][c] / 3600 for c, n in jobs.items()}
        print(f"six stages with {len(seeds)} seed{'s' * (len(seeds) > 1)}: {sum(cost.values()):.2f} core-hours: " + ", ".join(f"{c[0]} stages {c[1] or 'exact'}: {v:.3f} ({jobs[c]} parts)" for c, v in sorted(cost.items())))


def main():
    what, fresh = sys.argv[1] if len(sys.argv) > 1 else "", "--fresh" in sys.argv[2:]
    if what == "level":
        now = training()
        if now is None:
            raise SystemExit("no training")
        v = levels()
        v[now[0]] = float(np.mean(now[1][-20:]))
        (HOME / "level.json").write_text(json.dumps(v))
        print(f"{now[0]}: {v[now[0]]:.3f} s over its last {min(20, len(now[1]))} iterations of {len(now[1])}")
    elif what == "gauge":
        if together(gauge_jobs()):
            g = show_gauge()
            k = min(CHOICES, key=lambda k: abs(math.log(g[k] / TARGET)))
            off = math.exp(abs(math.log(g[k] / TARGET)))
            print(f"nearest to {TARGET}: K = {k}, off by a factor of {off:.2f}" + ("" if off <= 1.5 else ": MORE THAN 1.5, STOP"))
            if off <= 1.5 and not (HOME / "k.json").exists():
                (HOME / "k.json").write_text(json.dumps(dict(K=k, gauge=g[k], when=time.strftime("%Y-%m-%d %H:%M:%S"))))
    elif what == "explore":
        together(explore_jobs())
    elif what == "six-time":
        jobs = six_jobs([1])
        together(jobs)
        for j in jobs:
            if part(j).exists():
                print(j[2], part(j).read_text().split(maxsplit=2)[1], "core-seconds")
    elif what == "six":
        together(six_jobs(range(1, 7)))
    elif what == "effects":
        effects()
    elif what == "price":
        price()
    elif what == "real-first" and fresh:
        together(real_jobs(FRESH[:1]), fresh=True)
        for j in real_jobs(FRESH[:1]):
            if part(j).exists():
                print(f"base {j[0]}, {j[1]} stages, {j[2] or 'exact'}, seed {j[5]}: {part(j).read_text().split(maxsplit=2)[1]} core-seconds, {'whole' if whole(j) else 'NOT WHOLE'}")
    elif what == "real" and fresh:
        done = together(real_jobs(), fresh=True)
        if done:
            assert all(map(whole, real_jobs()))
            print("every part is whole")
    else:
        raise SystemExit(__doc__)
    with open(HOME / "spent.csv", "a") as f:
        f.write(f"driver {what},{time.process_time():.3f},\n")


if __name__ == "__main__":
    idle()
    main()
    sys.exit(4 if STOPPED else 0)
