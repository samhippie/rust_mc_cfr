"""Topic 63, "Where one path stalls": what every script of the topic shares

Rule dcfr:2:0.5:1, batch 1000/hold:10, the stored program of topic 35. OS follows one path, ES tries every move of one player.
Everything runs on logical processor 22 at idle priority, one process at a time. Anything over 5 seconds holds the lock file `lock22`, which
topic 60's scripts take as well, and lets it go after about a minute. Nothing starts between STOP and AGAIN (the user's own time).
"""

import contextlib
import csv
import ctypes
import datetime
import hashlib
import itertools
import math
import msvcrt
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BIG = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME = BIG / "t63"
LAB = BIG / "t35/bin/lab-2982ba6+t35.exe"
RULE, BATCH = "dcfr:2:0.5:1", "1000/hold:10"
OS, ES = "os:0.6+even:all/predict", "es+even:opp/predict"
EIGHT = ["duel:seed=39", "duel:seed=776+reveal:0.1+mistake:30:1:668", "liars-dice:4+mistake:100:0.5:258", "duel:seed=976+reveal:0.1", "duel:seed=73",
         "liars-dice:4+reveal:0.1+skew:2:998", "signal:seed=600+depth:4+reveal:0.1", "liars-dice:4+mistake:30:1:896"]      # in the order of the plan's table
HELD_BACK = {"leduc:bets=2-2+noise:0.03:8029", "signal:seed=4448", "leduc:bets=2-2+mistake:30:0.25:6046", "signal:seed=3402"}    # never built, run or hashed
BUDGETS, SEEDS = (10**6, 10**7, 10**8), (1, 2, 3, 4)
STOP, AGAIN = datetime.time(15, 11), datetime.time(16, 46)
PART = 55                                                                  # seconds after which the lock is let go


def settle():
    """This process and what it starts: idle priority, logical processor 22"""
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert k.SetPriorityClass(k.GetCurrentProcess(), 0x40) and k.SetProcessAffinityMask(k.GetCurrentProcess(), 1 << 22)


def quiet():
    return STOP <= datetime.datetime.now().time() < AGAIN


def leave_if_quiet():
    if quiet():
        print(f"{datetime.datetime.now():%H:%M:%S} quiet hours: stopping here, start me again after {AGAIN:%H:%M}", flush=True)
        sys.exit(3)


@contextlib.contextmanager
def lock():
    """The exclusive lock on byte 0 of lock22; waits for it, but not into the quiet hours"""
    with open(BIG / "lock22", "a+b") as f:
        while True:
            leave_if_quiet()
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.5)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def in_parts(jobs, work, seconds=PART):
    """work(job) for every job, the lock held for about `seconds` at a time"""
    jobs = list(jobs)
    while jobs:
        with lock():
            start = time.time()
            while jobs and time.time() - start < seconds:
                leave_if_quiet()
                work(jobs.pop(0))
        time.sleep(3)                                                      # so that the other script, which looks every second or so, gets its turn


def run(game, est, seed, first=BUDGETS[0], last=BUDGETS[-1], rule=RULE, batch=BATCH, lab=LAB, folder="runs", points=1):
    """One run, read at first, 10 x first, ... last nodes; kept in HOME/folder and not run twice. `points` readings per factor of ten (not in the key: a folder has one kind)"""
    assert game not in HELD_BACK, game
    key = hashlib.md5(" ".join(map(str, (game, rule, est, batch, first, last, seed))).encode()).hexdigest()[:16]
    out = HOME / folder / f"{key}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        part.unlink(missing_ok=True)
        subprocess.run([str(lab), "run", "--games", game, "--algos", rule, "--est", est, "--batch", batch, "--touches", str(last), "--first", str(first),
                        "--points", str(points), "--seeds", str(seed), "--jobs", "1", "--out", str(part)], check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
        part.replace(out)
    return list(csv.DictReader(open(out, newline="")))


def geo(x):
    x = list(x)
    if not x or any(not (v > 0 and math.isfinite(v)) for v in x):
        raise ValueError(f"no geometric mean of {x}")
    return math.exp(sum(map(math.log, x)) / len(x))


def errors(rows, budget, seeds=SEEDS):
    """rows of one game and one way of sampling: NashConv by seed at the first reading at or past `budget` nodes. Refuses gaps, doubles and late readings"""
    out = {}
    for s in seeds:
        mine = sorted((int(r["touches"]), float(r["nash_conv"])) for r in rows if int(r["seed"]) == s and int(r["touches"]) >= budget)
        if not mine or mine[0][0] > budget * 1.01:
            raise ValueError(f"seed {s} has no reading at {budget}")
        if len(mine) > 1 and mine[1][0] == mine[0][0]:
            raise ValueError(f"seed {s} twice")
        out[s] = mine[0][1]
    return out


def ratio(one, every):
    """One path's error over every move's: the difference of the mean ln errors"""
    return geo(one.values()) / geo(every.values())


def band(one, every, low=.05, high=.95):
    """The ratio with the seeds of each side redrawn in every possible way (4^4 x 4^4)"""
    a, b = ([sum(map(math.log, c)) / len(x) for c in itertools.product(x.values(), repeat=len(x))] for x in (one, every))
    z = sorted(p - q for p in a for q in b)
    return tuple(math.exp(z[round(q * (len(z) - 1))]) for q in (low, high))
