"""Topic 43, part 2: P100 (UC with a pooled gain of memory 100) against UC's stored runs on the ordinary games of topics 17 and 42

    python experiments/t43_part2.py check    UC again on 4 of its stored runs, bit for bit; P100 on 2 games with and without --stop
    python experiments/t43_part2.py log      60 of the 596 games, UC, P100 and RSHALF with the restart checks' log               -> results/t43-log.csv
    python experiments/t43_part2.py a        P100 on the 596 games of topic 17's screen, copy 1, 5,000 iterations                -> results/t43-a.csv.gz
    python experiments/t43_part2.py b        P100 on its 127 confirmed games, copies 2 and 3, 50,000 iterations                  -> results/t43-b.csv.gz
    python experiments/t43_dials.py tables   parts 1 and 2                                                      -> results/t43-tables.md, t43-pairs.csv

Definitions: research_topics_3/43-two-dials.md in claude-scratch, amendments 8 to 13. Games, copies, checkpoints and the scores are t42_uc's own, and so are UC's
runs (results/t42-a.csv.gz, t42-b.csv.gz). The four held-back games are in no list. Parts are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t43/runs, so a stopped
stage goes on where it was.

THE WORDS. Level: log10 of the better of the answer's and the last iterate's NashConv over the payoff range, not below -13. Solved: a level of -11 or less. P100
ends at the first checkpoint below that line (--stop at 1e-11 times the range, which looks at the same two numbers); UC's stored runs go on to the budget, and none
of them is solved at a checkpoint and not at the budget. Iterations: the first checkpoint where a run is solved. The checkpoints are a factor of 1.78 apart or
less (POINTS), the same for both rules.

t43-a, b.csv.gz are laid out as t42-a and b. t43-log.csv, a row a run: game, family, nodes, rule, at (the iterations when it was solved, empty if it wasn't), level (at
its last checkpoint), all_checks, checks and best as in t43_dials (amendment 4), cpu (processor seconds). t43-pairs.csv, a row a run of P100: part, game, family,
nodes, seed (the copy), uc and p100 (levels at the end), uc_at and p100_at (the checkpoint where solved), uc_cpu and p100_cpu.

THE MACHINE. Up to MOST lab processes, idle priority, one job each. Every LOOK seconds: is a process of the ML session there (WHOSE), or a log it has just written
to? Then all but one of ours are suspended. If it is a training, ours is paused and let go in turn, BLOCK iterations a block, and everything of ours is stopped if
the training's iterations take more than 5% longer beside it; the same if something that can't be measured stays for PATIENCE seconds. At most 3 processes while the
rest of the PC uses more than 60% of the processor. No run is started once part 2 has used HOURS core-hours.
"""

import ctypes
import hashlib
import io
import json
import re
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import t42_uc as U
import t43_dials as D
from t36_games import idle
from t37_rare import processor

T, RESULTS, HOME = U.T, D.RESULTS, D.HOME
RULES = {"UC": D.UC, "P100": D.P100, "RSHALF": D.RSHALF}
assert T.RULES["UC"] == D.UC and T.RULES["RSHALF"] == D.RSHALF
MOST, LOOK, HOURS, PATIENCE, BLOCK, MUCH = 6, 15, 2.5, 600, 5, 1.05
WHOSE = re.compile(r"pokelearn|randbats9|rblearn|pokesim|foul-?play", re.I)
NOT = {"bash.exe", "sh.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "conhost.exe", "claude.exe", "git.exe", "explorer.exe", "rg.exe", "lab-2982ba6+t35.exe"}
FRESH = [("D:/claud-ssd-scratch/randbats9/learn/runs", "*/log.jsonl"), ("C:/Users/Sam/repos", "pokesim-learner*/learn/runs/*/log.jsonl"), ("C:/Users/Sam/repos", "pokesim-learner*/learn/*.txt")]
NT, KERNEL = ctypes.WinDLL("ntdll"), ctypes.WinDLL("kernel32")
LINES = {"P4": (445, 435), "P5": (192, 185)}                                 # amendment 9: confirmed at or above, against at or below


# ---------------------------------------------------------------- the machine


class Stopped(Exception):
    pass


class Gate:
    """Every lab process of ours goes through `run`, which stands in for subprocess.run: at most `limit` are going, and the others are suspended or wait"""

    def __init__(s):
        s.limit, s.going, s.asleep, s.cond, s.over, s.done, s.mine = MOST, [], set(), threading.Condition(), "", 0.0, threading.local()

    def run(s, args, check=False, **_):
        with s.cond:
            s.cond.wait_for(lambda: s.over or len(s.going) < s.limit)
            if s.over:
                raise Stopped(s.over)
            p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=0x40)
            s.going.append(p)
        out, err = p.communicate()
        with s.cond:
            s.going.remove(p)
            s.asleep.discard(p)
            s.mine.cpu = processor(p)                                       # the thread's last process
            s.done += s.mine.cpu
            s.settle()
            s.cond.notify_all()
        if s.over:
            raise Stopped(s.over)
        if check and p.returncode:
            raise RuntimeError(f"{args[:3]}: {err[-400:]}")
        return SimpleNamespace(args=args, returncode=p.returncode, stdout=out, stderr=err)

    def settle(s):
        """The first `limit` going, the rest suspended"""
        for i, p in enumerate(s.going):
            if (i >= s.limit) != (p in s.asleep) and p.poll() is None:
                (NT.NtSuspendProcess if i >= s.limit else NT.NtResumeProcess)(wintypes.HANDLE(int(p._handle)))
                (s.asleep.add if i >= s.limit else s.asleep.discard)(p)

    def set(s, n):
        with s.cond:
            s.limit = n
            s.settle()
            s.cond.notify_all()

    def stop(s, why):
        """Ends our processes; the runs they were on start again next time"""
        with s.cond:
            s.over = s.over or why
            for p in s.going:
                p.kill()
            s.cond.notify_all()

    def used(s):
        with s.cond:
            return s.done + sum(processor(p) for p in s.going)


GATE = Gate()
T.t21_half.subprocess = SimpleNamespace(run=GATE.run)                       # the trees' export too


def others():
    """The ML session's processes and the logs it wrote to in the last minute"""
    p = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | % { \"$($_.ProcessId)`t$($_.Name)`t$($_.ExecutablePath) $($_.CommandLine)\" }"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=0x40)
    assert p.returncode == 0 and "\t" in p.stdout, p.stderr[-300:]
    out = []
    for x in p.stdout.splitlines():
        if len(x := x.split("\t", 2)) == 3 and x[1].lower() not in NOT and WHOSE.search(x[2]):
            out.append(f"{x[1]} {x[0]}: ...{x[2][-90:]}")
    return out + [str(f) for root, what in FRESH for f in Path(root).glob(what) if time.time() - f.stat().st_mtime < 60]


def busy():
    """The processor's idle and total seconds since the start, all cores together"""
    a = [wintypes.FILETIME() for _ in range(3)]
    assert KERNEL.GetSystemTimes(*map(ctypes.byref, a))
    i, k, u = (((x.dwHighDateTime << 32) + x.dwLowDateTime) / 1e7 for x in a)
    return i, k + u                                                         # the kernel's time has the idle time in it


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def measure_training():
    """Ours paused and going in turn beside a training, at least 10 iterations of each: going over paused, None if it can't be told. The iterations -> HOME/beside.csv"""
    got, start, none = {0: [], 1: []}, time.time(), 0
    for n in (0, 1, 1, 0):
        GATE.set(n)
        a = time.time()
        while len(x := D.beside(a)) < BLOCK:
            time.sleep(2)
            none = 0 if GATE.going or not n else none + 1
            if D.training().empty or time.time() - start > 3600 or none > 5:
                return None
        got[n] += x.iter_s.tolist()
        x.assign(ours=n).to_csv(HOME / "beside.csv", mode="a", index=False, header=not (HOME / "beside.csv").exists())
        say(f"  {'beside one of ours' if n else 'ours paused'}: {x.iter_s.round(1).tolist()} s an iteration")
    say(f"  the training: paused {np.median(got[0]):.2f} s an iteration, beside one of ours {np.median(got[1]):.2f} ({len(got[0])} and {len(got[1])})")
    return np.median(got[1]) / np.median(got[0])


def stage(what, todo, short=False):
    """Runs the jobs that aren't done, with a look at the machine every LOOK seconds. short: a minute or so, too little to measure beside; one process then"""
    for x in ("runs", "trees2"):
        (HOME / x).mkdir(parents=True, exist_ok=True)
    start, before, total, seen, clear, fine = time.time(), spent(), len(todo), None, 0, short
    last, ours, told = busy(), 0.0, 0.0
    left = [j for j in todo if not where(j).exists()]
    if now := others():
        GATE.set(int(short))                                                # none until it is known what one of ours costs
    say(f"{what}: {len(left)} of {total} runs to do; part 2 has used {before / 3600:.2f} core-hours; the ML session: {now or 'nothing'}")
    pool = ThreadPoolExecutor(MOST)
    going = [pool.submit(one, j) for j in left]
    try:
        while not all(f.done() for f in going):
            for f in going:
                if f.done() and f.exception() and not isinstance(f.exception(), Stopped):
                    raise f.exception()
            now = others()
            here, used = busy(), GATE.used()
            total_s = here[1] - last[1]
            rest = 1 - (here[0] - last[0]) / total_s - (used - ours) / total_s if total_s > 1 else 0.0
            last, ours = here, used
            if before + used > 3600 * HOURS:
                GATE.stop(f"{HOURS} core-hours")
            elif now:
                clear = 0
                if seen is None:
                    seen = time.time()
                    GATE.set(min(1, GATE.limit))
                    say(f"  the ML session: {now}; {GATE.limit} of ours going")
                t = D.training()
                if not fine and len(t) >= 3:                                # not a training's first iterations
                    old = HOME / "fine.json"
                    if old.exists() and json.loads(old.read_text())["run"] == t.run.iloc[0]:
                        r = json.loads(old.read_text())["ratio"]
                        say(f"  beside / paused was {r:.3f} for this training")
                    else:
                        r = measure_training()
                        say(f"  beside / paused: {r}")
                        if r and r <= MUCH:
                            old.write_text(json.dumps(dict(run=t.run.iloc[0], ratio=r)))
                    if r is None or r > MUCH:
                        GATE.stop(f"beside a training, going / paused {r}")
                    fine = True
                    GATE.set(1)
                elif not fine and time.time() - seen > PATIENCE:
                    GATE.stop(f"can't tell what one process costs {now}")
            else:
                clear += 1
                if seen is None or clear >= 2:
                    if seen is not None:
                        say("  the ML session is gone")
                    seen, fine = None, False
                    GATE.set(3 if rest > .6 else MOST)
            if time.time() - told > 60:
                told = time.time()
                say(f"  {sum(f.done() for f in going)} of {len(going)}, {used / 3600:.2f} core-hours, {GATE.limit} at a time, the rest of the PC at {rest:.0%}")
            for _ in range(LOOK * 2):
                if all(f.done() for f in going):
                    break
                time.sleep(.5)
    except BaseException:
        GATE.stop("an error")
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    if GATE.over:
        sys.exit(f"{what}: STOPPED, {GATE.over}; {sum(where(j).exists() for j in todo)} of {total} runs are done")
    say(f"{what}: done, {time.time() - start:.0f} s, {GATE.used():.0f} core-seconds")
    return pd.concat([pd.read_csv(where(j)) for j in todo], ignore_index=True)


# ---------------------------------------------------------------- runs


def where(job):
    return HOME / "runs" / f"{hashlib.sha256(repr(job).encode()).hexdigest()[:20]}.csv"


def info(job):
    return json.loads(where(job).with_suffix(".json").read_text())


def spent():
    return sum(x["cpu"] + x["cpu_tree"] for x in (json.loads(f.read_text()) for f in (HOME / "runs").glob("*.json")))


def one(job):
    """T.one with --stop, and the log if it is wanted. The numbers are read and written as there, so equal runs stay equal bit for bit"""
    game, k, rule, steps, at, stop, log = job
    assert game not in U.HELD
    part, start = where(job), time.time()
    tree = HOME / "trees2" / f"{part.stem}.tree"
    events = part.with_suffix(".events")
    events.unlink(missing_ok=True)
    span = T.t21_half.copy(game, k, tree)
    exported = GATE.mine.cpu
    p = GATE.run([T.LAB, "run", "--jobs", "1", "--games", f"file:{tree}", "--algos", RULES[rule], "--est", "full", "--steps", str(steps), "--at", at,
                  *(["--stop", repr(10.0 ** T.SOLVED * span)] if stop else []), *(["--events", str(events)] if log else [])], creationflags=0x40)
    tree.unlink()
    if p.returncode:
        raise RuntimeError(f"{job}: {p.stderr[-400:]}")
    d = pd.read_csv(io.StringIO(p.stdout), comment="#")
    assert set(d.rule) == {RULES[rule]} and d.steps.max() <= steps + 5
    d = d.assign(game=game, seed=k, rule=rule, range=span, wall=time.time() - start)
    d[["game", "seed", "rule", "steps", "nash_conv", "nash_conv_last", "range", "wall"]].to_csv(part.with_suffix(".tmp"), index=False)
    part.with_suffix(".json").write_text(json.dumps(dict(job=job, cpu=GATE.mine.cpu, cpu_tree=exported, start=start, end=time.time())))
    part.with_suffix(".tmp").replace(part)
    return part


def jobs(what):
    """(game, copy, rule, steps, extra checkpoints, with --stop, with the log)"""
    if what in "ab":
        return [(g, k, "P100", steps, at, True, False) for g, k, _, steps, at in U.jobs(what)]
    if what == "log":
        names = [g for g in T.games().game if g not in U.HELD]
        assert len(names) == 596
        pick = np.random.default_rng(zlib.crc32(b"t43 projected point")).choice(names, 60, replace=False)
        return [(str(g), 1, r, *U.SCREEN, True, True) for g in pick for r in RULES]
    uc = [(*j[:2], "UC", *j[3:], False, False) for w in "ab" for j in pd.Series(U.jobs(w)).sample(2, random_state=43)]
    p100 = [(*j[:2], "P100", *j[3:], s, False) for w in "ab" for j in pd.Series(U.jobs(w)).sample(1, random_state=43) for s in (False, True)]
    return uc + p100


def same(d, k, upto=False):
    """Is every row of run k the stored one? upto: the stored run may go on"""
    old = pd.concat([pd.read_csv(RESULTS / f"t42-{w}.csv.gz") for w in "ab"])
    key = ["steps", "nash_conv", "nash_conv_last", "range"]
    game, copy = k
    b = old[(old.game == game) & (old.seed == copy)]
    b = b[: len(d)] if upto else b
    return len(b) == len(d) and (d[key].values == b[key].values).all()


def check():
    todo, bad = jobs("check"), 0
    d = stage("check", todo, short=True)
    d.to_csv(HOME / "check.csv", index=False)                               # read twice, as the stored rows were
    d, n = pd.read_csv(HOME / "check.csv"), 0
    runs = {}
    for j in todo:
        size = len(pd.read_csv(where(j)))
        runs[j], n = d[n:n + size], n + size
    print(f"{T.LAB}, sha256 {hashlib.sha256(Path(T.LAB).read_bytes()).hexdigest()[:16]}, changed {time.ctime(Path(T.LAB).stat().st_mtime)}; t42-a.csv.gz written {time.ctime((RESULTS / 't42-a.csv.gz').stat().st_mtime)}")
    for j in todo[:4]:
        ok = same(runs[j], j[:2])
        bad += not ok
        print(f"{'same' if ok else 'DIFFERENT'}: UC {j[0]} copy {j[1]}, {len(runs[j])} checkpoints, level {T.level(runs[j]).iloc[-1]:.2f}, {info(j)['cpu']:.1f} s")
    for full, stop in zip(todo[4::2], todo[5::2]):
        a, b, key = runs[full], runs[stop], ["steps", "nash_conv", "nash_conv_last", "range"]
        ok = (a[key].values[:len(b)] == b[key].values).all() and (T.level(b)[:-1] > T.SOLVED).all() and (len(a) == len(b) or T.level(b).iloc[-1] <= T.SOLVED)
        bad += not ok
        print(f"{'same up to the stop' if ok else 'DIFFERENT'}: P100 {full[0]} copy {full[1]}, {len(a)} checkpoints, {len(b)} with --stop, level there {T.level(b).iloc[-1]:.2f}, at the budget {T.level(a).iloc[-1]:.2f}")
    sys.exit(bool(bad))


def log():
    todo, size = jobs("log"), T.games().set_index("game")
    d = stage("log", todo)
    d.to_csv(HOME / "log.csv", index=False)
    rows, bad = [], 0
    for (g, r), x in pd.read_csv(HOME / "log.csv").groupby(["game", "rule"], sort=False):
        j = (g, 1, r, *U.SCREEN, True, True)
        level = T.level(x)
        e = pd.read_csv(where(j).with_suffix(".events"))
        rows.append((g, size.family[g], size.nodes[g], r, x.steps.iloc[-1] if level.iloc[-1] <= T.SOLVED else np.nan, level.iloc[-1], *D.checks(e), info(j)["cpu"]))
        bad += r == "UC" and not same(x, (g, 1), upto=True)
    d = pd.DataFrame(rows, columns=["game", "family", "nodes", "rule", "at", "level", "all_checks", "checks", "best", "cpu"])
    assert len(d) == 180
    d.to_csv(RESULTS / "t43-log.csv", index=False)
    print(f"log: UC's rows are the stored ones in {60 - bad} of 60 runs, as far as they go")


# ---------------------------------------------------------------- tables


def levels(d, what):
    """A run a row: the level at the end, and the first checkpoint where it is solved. A run that isn't solved has to be whole"""
    points = np.array(U.POINTS[what])
    d = d.assign(level=T.level(d), i=d.groupby(["game", "seed"]).cumcount())
    d["point"] = points[d.i]
    assert ((d.steps >= d.point) & (d.steps < d.point + 6)).all()
    g = d.groupby(["game", "seed"])
    out = pd.DataFrame({"level": g["level"].last(), "at": d[d.level <= T.SOLVED].groupby(["game", "seed"]).point.min().astype(float), "rows": g.size()}).reindex(g.size().index)
    assert (out["level"].le(T.SOLVED) == out["at"].notna()).all() and (out.rows[out["at"].isna()] == len(points)).all()
    return out


def pairs(what):
    new, old = (levels(pd.read_csv(RESULTS / f"{t}-{what}.csv.gz"), what) for t in ("t43", "t42"))
    todo = [j[:2] for j in jobs(what)]
    assert set(new.index) == set(old.index) == set(todo) and len(new) == len(todo) == {"a": 596, "b": 254}[what]
    g, how = T.games().set_index("game"), U.SCREEN if what == "a" else T.LONG
    d = pd.DataFrame({"uc": old.level, "p100": new.level, "uc_at": old["at"], "p100_at": new["at"]}).reset_index()
    d.insert(0, "part", what)
    d.insert(2, "family", g.family.reindex(d.game).values)
    d.insert(3, "nodes", g.nodes.reindex(d.game).values)
    d["uc_cpu"] = [U.cpu((x, int(k), ["UC"], *how)) for x, k in zip(d.game, d.seed)]
    d["p100_cpu"] = [info((x, int(k), "P100", *how, True, False))["cpu"] for x, k in zip(d.game, d.seed)]
    return d


def geometric(new, old, games):
    """The geometric mean of new / old over the runs both solve, 5% to 95% of 10,000 resamplings of the games (a game's copies together), and faster / same / slower"""
    r = np.log(new / old)
    x = pd.DataFrame({"game": games, "r": r, "n": r.notna()}).groupby("game").agg(r=("r", "sum"), n=("n", "sum")).values.astype(float)
    if not x[:, 1].sum():
        return ["", "", ""]
    pick = x[np.random.default_rng(43).integers(0, len(x), (10_000, len(x)))].sum(axis=1)
    lo, hi = np.quantile(np.exp(pick[:, 0] / np.maximum(pick[:, 1], 1)), [.05, .95])
    return [f"**{np.exp(r.mean()):.3f}** of {r.notna().sum()}", f"{lo:.3f} to {hi:.3f}", f"{(r < 0).sum()} / {(r == 0).sum()} / {(r > 0).sum()}"]


def groups(d):
    q = pd.qcut(d.nodes, 4, labels=["smallest quarter", "second quarter", "third quarter", "largest quarter"])
    return [("all", d)] + [(f, d[d.family == f]) for f in U.FAMILIES] + [(f"{c}, {int(d.nodes[q == c].min()):,} to {int(d.nodes[q == c].max()):,} nodes", d[q == c]) for c in q.cat.categories]


def compare(d, new, old, names):
    """The measures of amendments 9 to 11: solved, one rule only, iterations where both solve, levels where neither does"""
    a, b = f"{new}_at", f"{old}_at"
    head = ["", "Runs", f"{names[1]} solves", f"{names[0]} solves", "Difference", "Both", f"Only {names[0]}", f"Only {names[1]}", "Neither", "Sign test p"]
    out = U.grid(head, [[n, len(x), x[b].notna().sum(), x[a].notna().sum(), f"{x[a].notna().sum() - x[b].notna().sum():+d}", *U.four(x[a].notna(), x[b].notna())] for n, x in groups(d)])
    out += U.grid(["", f"Iterations {names[0]} / {names[1]}, geometric mean, runs both solve", "90% band", "Faster / same checkpoint / slower", "Neither solves", f"Level {names[0]} - {names[1]}, median", "Quartiles", "Range",
                   "Below / above 0"], [[n, *geometric(x[a], x[b], x.game), *U.spread((x[new] - x[old])[x[a].isna() & x[b].isna()])] for n, x in groups(d)])
    return out


def section():
    parts = {w: pairs(w) for w in "ab"}
    d = pd.concat(parts.values())
    d.astype({"uc_at": "Int64", "p100_at": "Int64"}).round(6).to_csv(RESULTS / "t43-pairs.csv", index=False)
    out = ["# Part 2: P100 against UC on ordinary games", "", "Made by the same command (`t43_part2.py` holds the code and the words). UC's runs are topic 42's stored ones. Solved: a level of -11 or less. The plan's lines stand "
           "beside the numbers; nothing here is judged.", ""]
    out += ["## P4 and P5", ""]
    n = {w: (int(x.p100_at.notna().sum()), int(x.uc_at.notna().sum()), len(x)) for w, x in parts.items()}
    out += U.grid(["", "P100 solves", "UC solves", "Runs", "Difference", "The line", "Against"],
                  [[f"{p}, ({w})", *n[w], f"{n[w][0] - n[w][1]:+d} ({100 * (n[w][0] - n[w][1]) / n[w][2]:+.1f} points)", f"{LINES[p][0]} or more", f"{LINES[p][1]} or fewer"] for p, w in (("P4", "a"), ("P5", "b"))])
    out += ["## Amendment 10", "", "The geometric mean of P100's iterations over UC's on the runs both solve. The line: at most 0.8, with the band below 1, in (a) and in (b).", ""]
    b = parts["b"]
    x = b.pivot(index="game", columns="seed", values=["uc", "uc_at", "p100", "p100_at"])
    control = pd.DataFrame({"two": x["uc"][2], "three": x["uc"][3], "two_at": x["uc_at"][2], "three_at": x["uc_at"][3]}).reset_index()
    g = T.games().set_index("game")
    control["family"], control["nodes"] = g.family.reindex(control.game).values, g.nodes.reindex(control.game).values
    out += U.grid(["", "Geometric mean", "90% band", "Faster / same checkpoint / slower"],
                  [[f"({w})", *geometric(y.p100_at, y.uc_at, y.game)] for w, y in parts.items()] + [["control: UC copy 3 / copy 2, (b)", *geometric(control.three_at, control.two_at, control.game)]])
    for w, y in parts.items():
        out += [f"## ({w}): {len(y)} runs, {y.game.nunique()} games, {U.POINTS[w][-1]:,} iterations", ""] + compare(y, "p100", "uc", ("P100", "UC"))
        place = {p: i for i, p in enumerate(U.POINTS[w])}
        late = (y.p100_at.map(place) - y.uc_at.map(place)).dropna()
        out += [f"Checkpoints P100 is later than UC, where both solve: {', '.join(f'{int(k):+d}: {c}' for k, c in late.value_counts().sort_index().items())}.", ""]
        z = y[y.p100_at.isna() != y.uc_at.isna()].sort_values(["family", "nodes", "seed"])
        out += [f"Solved by one rule only: {len(z)}.", ""]
        out += U.grid(["Game", "Copy", "Family", "Nodes", "UC", "P100", "UC solved at", "P100 solved at"],
                      [[f"`{r.game}`", r.seed, r.family, f"{r.nodes:,}", f"{r.uc:.2f}", f"{r.p100:.2f}", *("" if pd.isna(v) else f"{int(v):,}" for v in (r.uc_at, r.p100_at))] for r in z.itertuples()])
    m = b.assign(uc=b.uc_at.notna(), p100=b.p100_at.notna()).groupby("game")[["uc", "p100"]].sum()
    out += [f"By game in (b): P100 solves more of the two copies in {(m.p100 > m.uc).sum()} games, fewer in {(m.p100 < m.uc).sum()}, sign test {U.sign((m.p100 > m.uc).sum(), (m.p100 < m.uc).sum()):.2g}.", ""]
    out += ["## The control: UC's copy 3 against its copy 2 in (b)", ""] + compare(control, "three", "two", ("copy 3", "copy 2"))
    out += section_log() + section_cost(parts)
    return out


def section_log():
    d = pd.read_csv(RESULTS / "t43-log.csv")
    out = ["## The projected point on 60 of the games", "", "Copy 1, 5,000 iterations, ended when solved. Best: the part of the checks from iteration 100 with a projected point where that point is better than the average and the "
           "last iterate; the mean over the games that have such a check (amendment 4), 5% to 95% of 10,000 resamplings of the games.", ""]
    lines = []
    for f in ["all", *U.FAMILIES]:
        for r in RULES:
            x = d[(d.rule == r) & ((d.family == f) | (f == "all"))]
            y = x.best.dropna()
            if y.empty:
                lines.append([f, r, "no check", "", f"0 of {len(x)}", 0, 0, "", x["at"].notna().sum()])
                continue
            lo, hi = D.band(y, np.mean)
            lines.append([f, r, f"{y.mean():.1%}", f"{lo:.1%} to {hi:.1%}", f"{len(y)} of {len(x)}", f"{x.checks.median():.0f}", f"{x.checks.sum():,}", f"{(x.best * x.checks).sum() / x.checks.sum():.1%}", x["at"].notna().sum()])
    out += U.grid(["Family", "Rule", "Projected point best", "90% band", "Games with a check", "Checks a game, median", "Checks in all", "Best, over all checks together", "Solved"], lines)
    p = d.pivot(index="game", columns="rule", values="best").dropna()
    out += [f"In the {len(p)} games where all three have such a check: " + ", ".join(f"{r} {p[r].mean():.1%}" for r in RULES) + f". P100's part is above UC's in {(p.P100 > p.UC).sum()}, equal in {(p.P100 == p.UC).sum()} and below in "
            f"{(p.P100 < p.UC).sum()}.", ""]
    return out


def section_cost(parts):
    d = pd.read_csv(RESULTS / "t43-log.csv")
    p, lines = d.pivot(index="game", columns="rule", values=["at", "cpu"]), []
    x = p[p["at"][["UC", "P100"]].isna().all(axis=1)]["cpu"]
    x = x[(x.UC > 0) & (x.P100 > 0)]
    ratio = lambda a, b: f"{np.exp(np.log(a / b).mean()):.3f}"              # noqa: E731
    lines.append(["the log's games, both timed today", len(x), f"{x.UC.median():.2f}", f"{x.P100.median():.2f}", ratio(x.P100, x.UC), f"{x.P100.sum() / x.UC.sum():.3f}"])
    for w, y in parts.items():
        y = y[y.p100_at.isna()]
        y = y[(y.uc_cpu > 0) & (y.p100_cpu > 0)]
        lines.append([f"({w}), UC timed in topic 42", len(y), f"{y.uc_cpu.median():.2f}", f"{y.p100_cpu.median():.2f}", ratio(y.p100_cpu, y.uc_cpu), f"{y.p100_cpu.sum() / y.uc_cpu.sum():.3f}"])
    out = ["## Cost", "", "Processor seconds a run, over the runs that neither rule ended early: the full number of iterations in both. UC's stored runs were made on another day beside another load. The clock ticks in 0.016 s; runs under one tick are left out.", ""]
    out += U.grid(["", "Runs", "UC, median", "P100, median", "P100 / UC, geometric mean", "P100 / UC, sums"], lines)
    return out + [f"Part 2 took {spent() / 3600:.2f} core-hours in lab runs, the check included.", ""]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    idle()
    if what in ("check", "log"):
        dict(check=check, log=log)[what]()
    elif what in ("a", "b"):
        U.save(stage(what, jobs(what)), f"t43-{what}.csv.gz")
    else:
        sys.exit(__doc__)
