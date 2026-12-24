"""Topic 42, step 2 beside a training of the ML session: one run at a time, and what it costs the training is measured first

    python experiments/t42_beside.py          the runs of `t42_uc.py large` that are missing, the most important game first; then `t42_uc.py gather` puts them together
    python experiments/t42_beside.py pairs PID   the second measurement, on our run PID, which is paused before and after -> results/t42-beside.csv
    python experiments/t42_beside.py rest CORE   the 12 runs that were left on 2026-12-24, which the user agreed to although they slow the training: pinned to CORE
    python experiments/t42_beside.py cycles   what `rest` cost the trainings, a row a cycle                              -> results/t42-cycles.csv
    python experiments/t42_beside.py again    UC once more on AGAIN, a run that was stopped and started again, into its own folder; compared bit for bit

A training is a log.jsonl under C:/Users/Sam/repos/pokesim-learner*/learn/runs written to within the last 5 minutes; it is only read. A block is the time from one
iteration after an exact evaluation (every `exact_every` iterations, args.json) to the same place in the next cycle, at least MIN seconds; blocks with the rarer
evaluation battles (`eval_every`) don't count. With a training that is new, its first cycle (or all up to `ema_from`) is left out and our run is then paused and let go in turn (ORDER). If the
training's blocks beside our run are more than LIMIT longer, ours is held until a file HOME/go is there. After that every block is looked at: above LIMIT over the
paused blocks ours is paused for one; if the training stays slow it isn't us, and that block is the new baseline; if it doesn't, that is a strike, and three hold our run.
THE SECOND MEASUREMENT (rule fixed by the coordinator before it ran). Our run is pinned to one logical core, CORE, and switched between paused and going; a pair is one
block of each, in an order drawn with SEED. A block lasts at least 30 s and until TEN ordinary iterations of the training lie wholly inside it. An iteration's time is
its collect_s + update_s, which the log gives to 0.01 s (`secs` only to 0.1); its place in time is `secs` plus the clock of the log's writes. Iterations with an exact
evaluation are left out. A pair counts if the ML session's processes are the same at its start, middle and end and it stays with one training; PAIRS of them, MOST pairs
at most. Decision: the median over the pairs of going / paused, of the blocks' medians; at 1.05 or below our runs go on.
t42-beside.csv, a row a pair: pair, first (the state it began with), training, start, counts (1 or 0), paused, going: the medians in seconds, n_paused, n_going:
the iterations, ratio, processes. It ended after 7 pairs, 6 of which count, because the run it was switching (leduc:ranks=9+mistake:10:0.5 copy 15) had finished.

THE REST. No measurement first and no 5% line. The baseline is the median time of the training's ordinary iterations before our first run, its first cycle left out;
for a training that starts later, that of a minute with ours paused, once its first cycle is over. Ours is held if the last RECENT iterations beside it have a median more
than MUCH times the baseline, and still do over a baseline taken afresh with ours paused, or when WALL seconds have passed since the first run began. When ours was
going is kept in HOME/rest-events.csv: time (seconds, epoch), run (empty: none going).
t42-cycles.csv, a row a cycle (from an iteration after an exact evaluation to the next such one): training, first (its first iteration), seconds, ordinary (the median of
its ordinary iterations' collect_s + update_s), exact (the seconds its evaluation took), beside (the share of the cycle in which ours was going), battles (1 if the
rarer evaluation battles are in it), ema (1 if the evaluation is done twice, from `ema_from` on).

Everything is printed with the time, the seconds an ordinary iteration and an exact evaluation took, and the ML session's other processes.
"""

import collections
import ctypes
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pandas as pd

import t33_large
import t42_uc as U
from t36_games import idle

RUNS = Path("C:/Users/Sam/repos")
ORDER, MIN, LIMIT, HOURS = "PRRPPRRP", 60, 0.05, 2                          # P: ours paused, R: running
GAMES = ["leduc:ranks=9+mistake:10:0.5", "leduc:ranks=6:suits=4", "leduc:ranks=10:table=7", "leduc:ranks=10:independent=1"]
AGAIN = ("leduc:ranks=9+mistake:10:0.5", 12, "UC")
NT, KERNEL = ctypes.WinDLL("ntdll"), ctypes.WinDLL("kernel32")
CORE, SEED, PAIRS, MOST, TEN = 10, 42, 12, 16, 10                           # CORE: see pin
MUCH, RECENT, WALL = 1.35, 30, 3600
REST = [(GAMES[3], k, "UC") for k in (14, 15)] + [(g, k, "UC") for g in GAMES[1:3] for k in range(11, 16)]


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def trainings():
    return [p for p in RUNS.glob("pokesim-learner*/learn/runs/*/log.jsonl") if time.time() - p.stat().st_mtime < 300]


def others():
    """The ML session's processes, by module"""
    p = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | % CommandLine"], capture_output=True, text=True, creationflags=0x40)
    return dict(collections.Counter(re.findall(r'Python311\\python.exe" +-m pokelearn\.(\w+)', p.stdout)))


def pin(handle):
    """Keeps a process of ours on CORE. With ours paused, 25 s at 01:16: cores 10 and 11, one physical core, were busy 0.9% and 1.0%, within half a point of the least
    used, and the training's main thread was on the other half of the chip, which has its own cache"""
    handle, mask, all_ = wintypes.HANDLE(handle), ctypes.c_size_t(), ctypes.c_size_t()
    assert KERNEL.SetProcessAffinityMask(handle, ctypes.c_size_t(1 << CORE))
    assert KERNEL.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(all_)) and mask.value == 1 << CORE
    assert KERNEL.GetPriorityClass(handle) == 0x40                           # idle


def look(log, clock):
    """The training's finished ordinary iterations (number, `secs` at its end, its time), and `clock`: what to add to `secs`, the least seen"""
    before, text, after = log.stat().st_mtime, log.read_text(encoding="utf-8"), log.stat().st_mtime
    d = [json.loads(x) for x in text.split("\n")[:-1]]
    n = every(log)[0]
    if d and before == after and d[-1]["iter"] % n:
        clock = min(clock, before - d[-1]["secs"])
    return [(x["iter"], x["secs"], x["collect_s"] + x["update_s"]) for x in d if x["iter"] % n], clock


def every(log):
    args = json.loads((log.parent / "args.json").read_text())
    return args.get("exact_every") or 10 ** 9, args.get("eval_every") or 10 ** 9, args.get("ema_from") or 0


def newest():
    return max(trainings(), key=lambda p: p.stat().st_mtime, default=None)


def pairs(pid):
    KERNEL.OpenProcess.restype = ctypes.c_void_p
    ours = wintypes.HANDLE(KERNEL.OpenProcess(0x0800 | 0x0200 | 0x0400, False, pid))      # suspend and resume, set and query information
    assert ours.value
    pin(ours.value)
    going, rng, out = False, np.random.default_rng(SEED), []

    def switch(want):
        nonlocal going
        if want != going:
            assert (NT.NtResumeProcess if want else NT.NtSuspendProcess)(ours) == 0
            going = want

    try:
        while sum(x["counts"] for x in out) < PAIRS and len(out) < MOST:
            log, clock = newest(), np.inf
            while log is None or len(look(log, np.inf)[0]) < 2 * TEN:          # none, or one that is only starting
                time.sleep(2)
                log = newest()
            for _ in range(40):
                clock = look(log, clock)[1]
                time.sleep(0.25)
            seen, blocks, start, good = [others()], {}, time.strftime("%H:%M:%S"), True
            order = [bool(x) for x in rng.permutation(2)]
            for want in order:
                switch(want)
                a = time.time()
                while True:
                    time.sleep(0.5)
                    d, clock = look(log, clock)
                    b = time.time()
                    x = [t for i, secs, t in d if secs + clock - t > a + 0.1 and secs + clock < b]
                    if b - a >= 30 and len(x) >= TEN:
                        break
                    if b - a > 150 or newest() != log:
                        good = False
                        break
                blocks[want] = x
                seen.append(others())
                if not good:
                    break
            switch(False)
            good = good and seen[0] == seen[1] == seen[2]
            m = {w: np.median(blocks[w]) if blocks.get(w) else np.nan for w in (False, True)}
            out.append(dict(pair=len(out) + 1, first="going" if order[0] else "paused", training=log.parent.name, start=start, counts=int(good), paused=m[False], going=m[True],
                            n_paused=len(blocks.get(False, [])), n_going=len(blocks.get(True, [])), ratio=m[True] / m[False], processes=" / ".join(map(str, seen))))
            say(out[-1])
            pd.DataFrame(out).to_csv(U.RESULTS / "t42-beside.csv", index=False)
    finally:
        switch(False)
    r = np.array([x["ratio"] for x in out if x["counts"]])
    many = np.median(np.random.default_rng(SEED).choice(r, (10_000, len(r))), axis=1)
    say(f"PAIRS: {len(r)} of {len(out)} count; median ratio {np.median(r):.4f}, 95% of the resamples {np.quantile(many, .025):.4f} to {np.quantile(many, .975):.4f}, at 1.05 or below in "
        f"{(many <= 1.05).mean():.0%}; {'too few pairs' if len(r) < PAIRS else 'go on' if np.median(r) <= 1.05 else 'stop'}")
    say("ratios:", *(f"{x:.3f}" for x in r))


class Runner:
    def __init__(s, todo):
        s.todo, s.want, s.job, s.now, s.used, s.pool, s.base, s.strikes, s.last = todo, True, None, None, 0.0, ThreadPoolExecutor(1), {}, 0, ""

    def tick(s):
        """Keeps one run going, or none while `want` is false"""
        if s.job and s.job.done():
            s.job.result()
            s.job = None
            s.used = sum(float(f.read_text()) for f in (U.HOME / "large").glob("*.cpu")) - s.first
            say(f"  done: {s.now}; {s.used / 3600:.2f} core-hours since the start, {len(s.todo)} runs left")
        if s.want and not s.job and s.todo and s.used < 3600 * HOURS:
            s.now = s.todo.pop(0)
            say(f"  start: {s.now}")
            s.job = s.pool.submit(U.one, s.now)
        for p in list(U.GOING):
            if not hasattr(p, "paused"):
                pin(int(p._handle))
                p.paused = False
                say(f"  pinned to core {CORE}, idle priority")
            if p.paused == s.want:
                (NT.NtResumeProcess if s.want else NT.NtSuspendProcess)(wintypes.HANDLE(int(p._handle)))
                p.paused = not s.want
        now = s.now[0] + f" {s.now[1]}" if any(not p.paused for p in list(U.GOING) if hasattr(p, "paused")) else ""
        if now != s.last:
            with open(U.HOME / "rest-events.csv", "a", encoding="utf-8") as f:
                f.write(f"{time.time():.1f},{now}\n")
            s.last = now
        time.sleep(1)

    def over(s):
        return not s.job and (not s.todo or s.used >= 3600 * HOURS)

    def hold(s, why):
        s.want = False
        say(f"HELD: {why}")
        while not (U.HOME / "go").exists():
            s.tick()
        (U.HOME / "go").unlink()
        s.want, s.strikes = True, 0
        say("going on")

    def block(s, log, want):
        """One block with our run going or paused: seconds a cycle, an ordinary iteration, an exact evaluation. None if the training or our runs end"""
        args = json.loads((log.parent / "args.json").read_text())
        n, rare = args.get("exact_every") or 10, args.get("eval_every") or 10 ** 9
        warm = max(n, args.get("ema_from") or 0)                             # from ema_from on an exact evaluation is two
        a = None
        while True:
            s.tick()
            if time.time() - log.stat().st_mtime > 300 or s.over():
                return None
            at = {x["iter"]: x["secs"] for x in map(json.loads, log.read_text(encoding="utf-8").split("\n")[:-1])}
            last = max(at, default=0)
            edge = (last - 1) // n * n + 1                                   # the newest iteration right after an exact evaluation
            if edge <= warm or edge not in at:
                continue
            if a is None:
                if last - edge <= 4:                                         # a block begins at an edge that has just been passed
                    a, s.want = edge, want
            elif edge > a and at[edge] - at[a] >= MIN:
                steps = {i: at[i + 1] - at[i] for i in range(a, edge)}
                if any(i % rare == 0 for i in steps):
                    a = edge
                    continue
                out = (at[edge] - at[a]) / ((edge - a) / n), np.mean([v for i, v in steps.items() if i % n]), np.mean([v for i, v in steps.items() if i % n == 0])
                say(f"  {log.parent.name} {a} to {edge}, ours {'going' if want else 'paused'}: {out[0]:.1f} s a cycle, {out[1]:.3f} an iteration, {out[2]:.1f} an exact evaluation; {others()}")
                return out

    def measure(s, log):
        say(f"new training: {log.parent}")
        got = {"P": [], "R": []}
        for w in ORDER:
            if (x := s.block(log, w == "R")) is None:
                s.want = True
                return
            got[w].append(x)
        p, r = (np.mean(got[w], axis=0) for w in "PR")
        cost = r / p - 1
        s.base[log] = p[0]
        say(f"MEASURED {log.parent.name}: beside our run a cycle takes {cost[0]:+.1%}, an iteration {cost[1]:+.1%}, an exact evaluation {cost[2]:+.1%}; paused {p[0]:.1f} s a cycle "
            f"({', '.join(f'{x[0]:.1f}' for x in got['P'])}), going {r[0]:.1f} ({', '.join(f'{x[0]:.1f}' for x in got['R'])})")
        if cost[0] > LIMIT:
            s.hold("our run costs more than 5%")

    def watch(s, log):
        x = s.block(log, True)
        if x and x[0] > s.base[log] * (1 + LIMIT):
            y = s.block(log, False)
            s.want = True
            if y and y[0] > s.base[log] * (1 + LIMIT):
                say(f"  slow without us too: the baseline goes from {s.base[log]:.1f} to {y[0]:.1f}")
                s.base[log] = y[0]
            elif y:
                s.strikes += 1
                say(f"  slower beside us, strike {s.strikes}")
                if s.strikes == 3:
                    s.hold("three strikes")
        elif x:
            s.base[log] = min(s.base[log], x[0])

    def go(s):
        s.first = sum(float(f.read_text()) for f in (U.HOME / "large").glob("*.cpu"))
        while not s.over():
            for log in trainings():
                (s.watch if log in s.base else s.measure)(log)
            s.tick()
        say("all done" if not s.todo else f"stopped at {HOURS} core-hours with {len(s.todo)} runs left")


def rest():
    s = Runner([j for j in REST if not (U.HOME / "large" / f"{j[2]}-{list(t33_large.BIG4).index(j[0])}-{j[1]}.csv").exists()])
    s.first = sum(float(f.read_text()) for f in (U.HOME / "large").glob("*.cpu"))
    clock, base, told, held = {}, {}, (0.0, None), False
    if log := newest():
        d, clock[log] = look(log, np.inf)
        x = [t for i, _, t in d if i > every(log)[0]]
        if len(x) >= RECENT:
            base[log] = np.median(x)
            say(f"{log.parent.name}: {base[log]:.3f} s an iteration before our first run ({len(x)} iterations)")
    start = since = time.time()

    def alone(log):
        """The median with ours paused, over a minute and at least 20 iterations"""
        nonlocal since
        s.want = False
        s.tick()
        a = time.time()
        while newest() == log:
            s.tick()
            d, clock[log] = look(log, clock.get(log, np.inf))
            x = [t for _, secs, t in d if secs + clock[log] - t > a + 0.1]
            if time.time() - a >= 60 and len(x) >= 20:
                break
        s.want, since = True, time.time()
        say(f"{log.parent.name}: {np.median(x):.3f} s an iteration with ours paused ({len(x)} iterations)")
        return np.median(x)

    while not s.over():
        s.tick()
        if time.time() - start > WALL and not held:
            held = True
            s.hold(f"{WALL / 60:.0f} minutes are over, {len(s.todo)} runs not started")
        if time.time() - told[0] > 120 and (told := (time.time(), told[1])) and (now := others()) != told[1]:
            told = time.time(), now
            say(f"  the ML session's processes: {now}")
        if (log := newest()) is None:
            continue
        d, clock[log] = look(log, clock.get(log, np.inf))
        if log not in base:
            if d and d[-1][0] > every(log)[0] + 1:
                base[log] = alone(log)
            continue
        x = [t for _, secs, t in d if secs + clock[log] - t > since + 0.1][-RECENT:]
        if len(x) == RECENT and np.median(x) > MUCH * base[log]:
            slow = np.median(x)
            say(f"{log.parent.name}: {slow:.3f} s an iteration beside ours, {slow / base[log]:.2f} times the baseline: a fresh one")
            base[log] = alone(log)
            if slow > MUCH * base[log]:
                s.hold(f"{slow / base[log]:.2f} times as slow beside ours")
                since = time.time()
    say(f"{'all done' if not s.todo else 'not all done'}, {(time.time() - start) / 60:.1f} minutes, {s.used / 3600:.2f} core-hours")


def cycles():
    e = pd.read_csv(U.HOME / "rest-events.csv", names=["time", "run"], keep_default_na=False)
    going = [(a, b) for a, b, r in zip(e.time, [*e.time[1:], time.time()], e.run) if r]
    out = []
    for log in sorted(RUNS.glob("pokesim-learner*/learn/runs/*/log.jsonl"), key=lambda p: p.stat().st_mtime):
        if log.stat().st_mtime < e.time.min():
            continue
        (n, rare, ema), lines = every(log), [json.loads(x) for x in log.read_text(encoding="utf-8").split("\n")[:-1]]
        if len(lines) < 2 * n or (log.parent / "args.json").stat().st_mtime > e.time.max():        # began after our last run
            continue
        at, took = {x["iter"]: x["secs"] for x in lines}, {x["iter"]: x["collect_s"] + x["update_s"] for x in lines}
        clock = log.stat().st_mtime - lines[-1]["secs"]                      # the last line is written when its iteration ends, or after its evaluation if it has one
        if lines[-1]["iter"] % n == 0:
            clock -= at[lines[-1]["iter"] - n + 1] - at[lines[-1]["iter"] - n] - took[lines[-1]["iter"] - n + 1]
        for a in range(1, max(at) - n + 1, n):
            b = a + n
            beside = sum(max(0, min(at[b] + clock, y) - max(at[a] + clock, x)) for x, y in going) / (at[b] - at[a])
            out.append(dict(training=log.parent.name, first=a, seconds=at[b] - at[a], ordinary=np.median([took[i] for i in range(a + 1, b - 1)]), exact=at[b] - at[b - 1] - took[b],
                            beside=beside, battles=int((b - 1) % rare == 0), ema=int(b - 1 >= ema)))
    d = pd.DataFrame(out).round(4)
    d.to_csv(U.RESULTS / "t42-cycles.csv", index=False)
    print(d.to_string())


if __name__ == "__main__":
    idle()
    if sys.argv[1:2] == ["pairs"]:
        pairs(int(sys.argv[2]))
        sys.exit()
    if sys.argv[1:2] == ["rest"]:
        CORE = int(sys.argv[2])
        rest()
        sys.exit()
    if sys.argv[1:] == ["cycles"]:
        cycles()
        sys.exit()
    again, home = sys.argv[1:] == ["again"], U.HOME
    if again:
        U.HOME = home / "again"
    (U.HOME / "large").mkdir(parents=True, exist_ok=True)
    todo = [AGAIN] if again else sorted(U.jobs("large"), key=lambda j: (GAMES.index(j[0]), j[1]))
    assert again or set(GAMES) == set(t33_large.BIG4)
    name = lambda g, k, rule: f"{rule}-{list(t33_large.BIG4).index(g)}-{k}.csv"  # noqa: E731
    Runner([j for j in todo if not (U.HOME / "large" / name(*j)).exists()]).go()
    if again:
        drop = lambda f: [",".join(x for i, x in enumerate(line.split(",")) if i != 9) for line in f.read_text().split("\n")]  # noqa: E731  (without the seconds)
        a, b = (drop(h / "large" / name(*AGAIN)) for h in (U.HOME, home))
        say(f"{AGAIN}: {'same' if a == b else 'DIFFERENT'}, {len(a)} lines")
