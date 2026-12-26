"""Follow-up F4 to batch 7, "The thin table at a higher rate": what its scripts share. On top of topic 64's t64_core.py, t64_learn.py and t64/bin, which stay as they are

Logical processor 22 at idle priority, one thread, one process at a time, everything over 5 seconds under the exclusive lock on byte 0 of lock22, which follow-up F5 uses as well. QUIET: nothing runs in these hours and
ten minutes before and after them. `turn(seconds)` ends the program if twice the time that the work should take, and half a minute, don't fit in before the next one.
Plan and amendments: research_topics_7/follow-ups.md in claude-scratch, F4 and amendments 1, 2, 11 and 12.
"""

import contextlib
import datetime
import json
import msvcrt
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t64_core as T64

HOME, RESULTS = T64.DATA / "f4", T64.RESULTS
AT = datetime.datetime
QUIET = ((AT(2026, 12, 25, 20, 15), AT(2026, 12, 25, 21, 15)), (AT(2026, 12, 26, 1, 50), AT(2026, 12, 26, 2, 45)), (AT(2026, 12, 26, 7, 0), AT(2026, 12, 26, 8, 0)))
MARGIN = datetime.timedelta(minutes=10)
MOST = 0.5 * 3600                                                           # core-seconds for everything of F4, tests and checks included
BETS, PULLS, SEEDS, PASSES = ("1-1", "1-2", "2-4"), T64.PULLS, T64.SEEDS, T64.PASSES
# arm: (kind of player, rate, where its parts are). The first three are topic 64's
ARMS = {"net": ("net", 0.001, T64.HOME), "slow": ("table", 0.001, T64.HOME), "table": ("table", 0.003333, T64.HOME), "t2": ("table", 0.006667, HOME), "t4": ("table", 0.013333, HOME), "t8": ("table", 0.026667, HOME), "n2": ("net", 0.002, HOME)}
TIMES = {"slow": "0.3", "table": "1", "t2": "2", "t4": "4", "t8": "8", "net": "1", "n2": "2"}
FIRST = ("t2", "t4")                                                        # what runs whatever comes out; t8 and n2 only if f4_verdict.py asks for them
settle = T64.settle


def blocked(now, seconds):
    """The quiet window that work begun now would touch, or None"""
    end = now + datetime.timedelta(seconds=2 * seconds + 30)
    return next((w for w in QUIET if now < w[1] + MARGIN and end > w[0] - MARGIN), None)


def leave_if_quiet(seconds):
    now = datetime.datetime.now()
    if w := blocked(now, seconds):
        raise SystemExit(f"{now:%H:%M:%S} quiet from {w[0]:%H:%M} to {w[1]:%H:%M}, ten minutes on either side: stopping here, start me again afterwards")


@contextlib.contextmanager
def turn(seconds):
    """The lock, for work that takes about `seconds`"""
    with open(T64.LOCK, "a+b") as f:
        while True:
            leave_if_quiet(seconds)
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.5)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    time.sleep(1.5)                                                         # so that F5, which waits for it, gets its turn


class Meter(T64.Meter):
    def __init__(self, what):
        super().__init__(what)
        self.file = HOME / "cpu" / self.file.name
        self.file.parent.mkdir(parents=True, exist_ok=True)


def spent():
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "cpu").glob("*.json"))


def variant(arm, pull):
    kind, rate, _ = ARMS[arm]
    return f"{arm}=" + ("kind:table," if kind == "table" else "") + f"rate:{rate},alpha:{pull},share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"


def stem(arm, bets, pull, folder="parts"):
    """Without its ending; also the name in scores/"""
    return ARMS[arm][2] / folder / f"thin-{bets.replace('-', '_')}-{arm}-{str(pull).replace('.', 'p')}"


def there(arm):
    return all(stem(arm, b, a, "scores").with_suffix(".csv").exists() for b in BETS for a in PULLS)


if __name__ == "__main__":                                                  # the clock, on made-up times: (when, seconds of work, may it begin)
    day, bad = [AT(2026, 12, 25), AT(2026, 12, 26)], 0
    for d, h, m, seconds, free in ((0, 15, 30, 40, True), (0, 18, 10, 40, True), (0, 20, 3, 40, True), (0, 20, 4, 40, False), (0, 20, 5, 1, False), (0, 20, 20, 1, False), (0, 21, 14, 1, False), (0, 21, 24, 1, False), (0, 21, 25, 1, True),
                                   (0, 23, 0, 40, True), (0, 23, 59, 40, True), (1, 1, 38, 40, True), (1, 1, 39, 40, False), (1, 2, 0, 1, False), (1, 2, 54, 1, False), (1, 2, 55, 40, True), (1, 6, 48, 40, True), (1, 6, 50, 1, False), (1, 8, 9, 1, False),
                                   (1, 8, 10, 40, True), (0, 19, 30, 1100, False), (0, 19, 30, 1000, True)):
        when = day[d].replace(hour=h, minute=m)
        ok = (blocked(when, seconds) is None) == free
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {when:%d %H:%M}, {seconds} s of work: {'may begin' if free else 'waits'}")
    sys.exit(bad > 0)
