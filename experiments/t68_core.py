"""Topic 68, "When nothing comes back": what its scripts share. Plain Python, so that both environments can import it

Plan and amendments 1 to 10: research_topics_8/68-when-nothing-comes-back.md in claude-scratch.

The question: do small networks lose more good moves when no position ever comes back, and does a stronger pull help there, too? Twelve card games, three disguises (`one`; `64`, drawn once, each comes back;
`new` every game), pull 0.045 and 0.1 in payoffs of range 2, seeds 1 and 2; a table beside `one`. A PART is one game, one disguise (or the table) and one pull, both seeds one after the other in one process.

It takes over from topic 61 (t61_core.py): idle priority, one thread, the count of core-seconds. Two things are replaced here, for this topic only:
  quiet times   those of quiet_6v6.py (the 6v6 run's own files, and clock times beside them), instead of the hours of the evening before. A file HOME/stop also ends a script before its next piece of work
  turn          takes the lock of logical processor 20 or 22, whichever is free first, and pins this process and what it starts to that one. T68_CORE=20 or 22 keeps it to one of them
Order: t68_games.py; t68_runs.py freeze, tests, old, time, all (once for each processor), scores; t68_tables.py; t68_recount.py; t68_runs.py again.
"""

import contextlib
import csv
import ctypes
import datetime
import json
import math
import msvcrt
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
CORES = tuple(int(c) for c in os.environ.get("T68_CORE", "20,22").split(","))
assert CORES and set(CORES) <= {20, 22}
os.environ["T61_CORE"] = str(CORES[0])                                      # t61_core reads it when it is imported
import t61_core as C
from quiet_6v6 import busy

C.HOME, C.BIN = C.DATA / "t68", C.DATA / "t68/bin"                          # t61_core's functions look these up when they are called
HOME, BIN, RESULTS, DATA, T52 = C.HOME, C.BIN, C.RESULTS, C.DATA, C.DATA / "t52"
C.MOST = MOST = 1.5 * 3600                                                  # core-seconds for the topic; planned are 0.9 core-hours
SEEDS52, WALK, TABLE = RESULTS / "t52-seeds.csv", RESULTS / "t68-walk.csv", RESULTS / "t68-games.csv"
SCORES, VERDICTS = RESULTS / "t68-scores.csv", RESULTS / "t68-verdicts.json"
PARTS, AGAIN, TIMES, TESTS = (HOME / x for x in ("parts", "again", "times", "tests"))

WEARS = {"one": "one:1", "64": "many:64", "new": "one:0", "table": "one:1,kind:table,rate:0.003333"}      # the table's rate as in topic 55
PULLS = {"045": 0.045, "100": 0.1}
SEEDS, ROUNDS, EACH = "1,2", 800, 100                                       # policies are kept every 100th round
FAMILIES, WANTED = ("signal", "leduc"), 6
LOW, OFTEN = 1e-3, 0.9                                                      # a move is given up under 0.1%; by the stricter count under 0.1% in nine disguises of ten


def pin(core):
    """This process, and through T52_CORE the trainer, on one logical processor"""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    assert k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << core))
    C.ENVIRON.update(T51_CORE=str(core), T52_CORE=str(core))               # t52_learn.py pins itself to it


def leave_if_quiet(seconds):
    why = "the file HOME/stop is there" if (HOME / "stop").exists() else busy(seconds)
    if why:
        raise SystemExit(f"{datetime.datetime.now():%H:%M:%S} {why}: stopping here, start me again afterwards")


@contextlib.contextmanager
def turn(seconds=60):
    """One of the two locks, for work that takes about `seconds`"""
    held = None
    while held is None:
        for core in CORES:
            leave_if_quiet(seconds)
            f = open(DATA / f"lock{core}", "a+b")
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                held = f
                break
            except OSError:
                f.close()
        else:
            time.sleep(0.5)
    try:
        pin(core)
        yield core
    finally:
        held.seek(0)
        msvcrt.locking(held.fileno(), msvcrt.LK_UNLCK, 1)
        held.close()
    time.sleep(2)                                                           # so that the other topics, which look every half second, get their turn


_spent = C.spent


def spent():
    """t61_core's sum of all core-seconds; another driver may be writing one of the files just now"""
    for _ in range(40):
        try:
            return _spent()
        except ValueError:
            time.sleep(0.05)
    return _spent()


C.turn, C.leave_if_quiet, C.spent = turn, leave_if_quiet, spent             # t61_core.Turns looks the first two up when it is called
pin(CORES[0])


def settings(wear, pull):
    """Topic 52's trunk with one pass over each batch, the pull divided by the spread like the advantages (old:1), so that it is in payoffs"""
    return f"games:4000,width:64,passes:1,share:0.05,every:100,avg:0.99,avg_from:200,old:1,alpha:{PULLS[pull]},{WEARS[wear]}"


def file_of(game):
    return re.sub(r"[^a-z0-9.]+", "_", game)                                # as t29_views.path


def json_of(game):
    return HOME / "games" / (file_of(game) + ".json")


def games():
    """The twelve in their order: signal and Leduc take turns"""
    d = [r["game"] for r in csv.DictReader(open(TABLE))]
    assert len(d) == len(set(d)) == WANTED * len(FAMILIES)
    return d


def family(game):
    return game.split(":")[0]


def stem(game, wear, pull, folder=PARTS):
    return folder / f"{file_of(game)}-{wear}-{pull}"


def networks():
    """The 72 parts with networks (144 runs), game by game, so that a stop leaves whole games"""
    return [(g, w, p) for g in games() for w in WEARS if w != "table" for p in PULLS]


def tables():
    """The 24 parts with tables, which come last and only as far as the core-hours reach (the coordinator's word of 2026-12-26, before any run)"""
    return [(g, "table", p) for g in games() for p in PULLS]


def parts():
    return networks() + tables()


def there(g, w, p, folder=None):
    return os.path.exists(f"{stem(g, w, p, folder or PARTS)}.csv")


def tabled():
    """The games that have a table at both pulls, in their order"""
    return [g for g in games() if all(there(g, "table", p) for p in PULLS)]


def sure_places(g):
    """Places where a fold can't be right, by the payoffs alone (topic 52's rule, written again without PyTorch): the fold is legal, no call leads on to an own decision, and every game that ends straight after the call
    pays the caller at least 0"""
    A, least, on = g["actions"], {}, set(g["before"])
    for own, v in zip(g["own"], g["value"]):
        for p in (0, 1):
            if own[p]:
                k = own[p][-1]
                least[k] = min(least.get(k, math.inf), v if p == 0 else -v)
    return [g["game"].split(":")[0] in ("signal", "kuhn", "leduc") and 0 in g["legal"][i] and i * A + 1 not in on and least.get(i * A + 1, -1) >= 0 for i in range(len(g["player"]))]


def need(count, often=OFTEN):
    """Under how many of COUNT disguises a move has to be under 0.1% to count as given up by the stricter count: 58 of 64, 1 of 1"""
    return math.ceil(often * count - 1e-9)


def said(name):
    f = HOME / f"{name}.json"
    return f.exists() and json.loads(f.read_text())["go"]


def say(name, good):
    (HOME / f"{name}.json").write_text(json.dumps(dict(go=bool(good))))
