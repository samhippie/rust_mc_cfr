"""Topic 82, "A network built like the bot's": names, places of files and the machine part that its scripts share            (plain Python, both environments)

Plan and the lab's amendments: research_topics_11/82-a-network-built-like-the-bots.md in claude-scratch. The runs are topic 79's arm P with another network (t82_net.py); games, seeds, the plain networks and the tables are topic 79's.
The machine part (idle priority, one logical processor, its lock file, the count of core-seconds in HOME/cpu.jsonl) is t71_core.py's.

FOLDERS in HOME: bin (pinned files), tests, fits, parts. A part is GAME-ATT (pull 0.045) or GAME-ATT-0.25: .f64 with .json, .pt, .moved.csv and .csv, written last; the formats are t79_learn.py's.
"""

import msvcrt
import os
import re
import sys
import time

sys.dont_write_bytecode = True
import t71_core as C
import t79_core as K                                                        # its folders stay topic 79's

C.BUDGET["t82"] = 1.2 * 3600                                                # core-seconds, tests and timing among them
C.use("t82")
HOME, DATA = C.HOME, C.DATA
BIN, TESTS, FITS, PARTS = (HOME / x for x in ("bin", "tests", "fits", "parts"))
USED = K.USED["dice"]                                                       # tests and timing
SEEDS, PASSES = K.SEEDS, K.PASSES
ARMS = {"ATT": "", "ATT-0.25": "alpha:0.25"}                                # an arm's name -> topic 79's trainer's text
BUILDS = {"2x16": dict(layers=2, width=16), "1x20": dict(layers=1, width=20)}
WEIGHTS = {"2x16": 6019, "1x20": 5703, "plain": 5706}
BUILT = HOME / "build.txt"                                                  # which of BUILDS the topic runs with, by the plan's rule after the timing


def build():
    return BUILT.read_text().strip()


def number(game):
    return int(re.search(r"\d{5}", game)[0])


def fresh():
    """Topic 79's fresh dice games by number"""
    return sorted(K.fresh("dice"), key=number)


def take(core):
    C.CORE, C.LOCK = core, DATA / f"lock{core}"
    os.environ["T51_CORE"] = str(core)                                      # the older trainers pin themselves to it


def begin(what):
    """Every computing script's first call"""
    C.use("t82")
    take(free_core() or 22)
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {C.CORE}; {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)


class Turn(C.Turn):
    """As t71_core.py's, but each time on whichever of the two processors is free, so that nobody waits beside an idle one"""

    def piece(self, seconds):
        if self.held and time.time() - self.begun + seconds > max(self.most, seconds):
            self.end()
        if not self.held:
            while not (core := free_core()):
                C.leave_if_quiet(1.5 * seconds)
                time.sleep(0.5)
            take(core)
            C.settle()
        super().piece(seconds)


def free_core():
    """22 or 20, whichever nobody holds at the moment, or None"""
    for core in (22, 20):
        with open(DATA / f"lock{core}", "a+b") as f:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                return core
            except OSError:
                continue
    return None
