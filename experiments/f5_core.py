"""Follow-up F5 of batch 7, "The stronger pull in duels": what its scripts share. Plain Python, so that both environments can import it

Plan and amendments: research_topics_7/follow-ups.md in claude-scratch, section F5 and amendments 1, 2, 13 to 15.

The question: does a pull of 0.1 instead of 0.045 (in payoffs, range 2) help small networks in `duel` games, too? Four arms, always with a 5% uniform share in the reference, 49,880 games a pass,
1,000 passes, seeds 1 and 2 side by side: networks a (0.045) and b (0.1), tables ta and tb.

It takes over from topic 61 (t61_core.py): the lock of logical processor 22 (`turn`), idle priority, one thread, the quiet hours with ten minutes on either side, the count of core-seconds. Only the folder is
another one. Order: f5_games.py, f5_runs.py prepare, same, checks, time, f5_tables.py test, f5_runs.py all, f5_tables.py all, f5_recount.py, f5_runs.py again, f5_picture.py.
"""

import csv
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["T61_CORE"] = "22"                                               # t61_core reads it when it is imported
import t61_core as C

assert C.CORE == 22 and C.LOCK.name == "lock22"
C.HOME, C.BIN = C.DATA / "f5", C.DATA / "f5/bin"                            # t61_core's functions look these up when they are called
HOME, BIN, RESULTS, DATA = C.HOME, C.BIN, C.RESULTS, C.DATA
C.MOST = MOST = 1.0 * 3600                                                  # core-seconds for the follow-up
WALK, TABLE, SEEDS = RESULTS / "f5-walk.csv", RESULTS / "f5-games.csv", RESULTS / "t52-seeds.csv"
FIRST, WANTED, NODES = 142, 10, (1_000, 20_000)
GAMES, PASSES, KEPT, STAGE, JUDGED = C.GAMES, C.PASSES, C.KEPT, C.STAGE, C.JUDGED
ARMS = {"a": "alpha:0.045,share:0.05", "b": "alpha:0.1,share:0.05", "ta": "kind:table,alpha:0.045,share:0.05", "tb": "kind:table,alpha:0.1,share:0.05"}
SAYS = dict(a="network, pull 0.045", b="network, pull 0.1", ta="table, pull 0.045", tb="table, pull 0.1")
PARTS, SCORES, EXACT, AGAIN = (HOME / x for x in ("parts", "scores", "exact", "again"))
WHOLE = 300                                                                 # seconds that exact play may take for one game (amendment 14)


def variant(arm):
    """As t61_runs.variant"""
    return f"{arm}={ARMS[arm]},games:{GAMES},avg:0.99,avg_from:200"


def name_of(seed):
    return f"duel:seed={seed}"


def json_of(seed):
    return HOME / f"games/duel_seed_{seed}.json"                            # as t29_views.path


def draws():
    """The ten seeds, in the order of the list"""
    s = [int(r["seed"]) for r in csv.DictReader(open(TABLE))]
    assert len(s) == len(set(s)) == WANTED
    return s
