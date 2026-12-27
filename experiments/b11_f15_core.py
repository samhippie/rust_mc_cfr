"""Follow-up F15 of batch 11, "Is it the brake or its rate, and does it add to a stronger pull?": what its scripts share. Plain Python, so that both environments can import it

Plan, lines and amendment 2: research_topics_11/follow-ups.md in claude-scratch. The trainer is topic 79's of the split, unchanged (t79/bin-split, pinned again in b11-f15/bin). The machine part is t71_core.py's: idle priority, one logical processor
under its lock file, core-seconds of everything started in b11-f15/cpu.jsonl, b11-f15/STOP.

ARMS, everything else as in topic 79's main part (network, share 0.05, 49,880 games a pass, 1,000 passes, rate falling to a tenth, copies every 100 passes, averaged weights from pass 200). Values on the shared network in every arm.
  P, S     pull 0.045 and 0.1, rate 0.001, clip 0.2
  R, RS    P and S with rate 0.003
  K, KS    R and RS without the clip and with the brake, 4 x KL(policy || play at the pass's start)
Seed 1; S, RS and KS seeds 1 and 2. So nine runs a game, trained side by side.

TWO WAYS to train them, both with the pinned files as they are. WAY names the one that is used: `two`, by the coordinator's word, before any run.
  one   all nine in t79_split_learn.py, as the task first said. Every run carries the values' own network there, though none uses it: about 610 to 710 core-seconds a piece, 1.6 core-hours in all, over the limit
  two   the six with the clip (P, R, S, RS) side by side in t79_learn.py, which trained topic 79's P and S and has one network a run; the three with the brake (K, KS) side by side in t79_split_learn.py, which trained topic 79's K. About 480 a piece
A run comes out the same to the last digit either way (30 passes on both used games, HOME/tests/time-three-ways-*.json), but for one thing. AT THE CLIP'S EDGE the two trainers part: when a move's chance ratio is exactly 1.2 or 0.8 in single precision, PyTorch's gradient through a clip
given as a plain number is 0 (or 1), through one given as a tensor, as t79_split_learn.py has it, 0.5. That is rare and favours nobody, but from then on the run is another one: S seed 2 on the used dice game parts from t79/parts at step 29 of pass 27.

FOLDERS in HOME: bin (pinned files), games (the eight fresh games for the learner), tests, parts. A part is GAME-ARM.f64 with .json, .pt, .moved.csv and .csv (written last), as t79/parts and t79/split.
chosen.csv: every seed looked at and why it was passed over.
"""

import os
import sys
import time

sys.dont_write_bytecode = True
import t79_core as K                                                        # the used games and topic 79's folders, only read
from t79_core import C

ASK, MOST = 4_800, 5_040                                                    # core-seconds: over the first the coordinator is told before the runs start (4,680 at first; raised by the coordinator on 2026-12-27, after the price of 4,695 and before any run), the second ends everything
C.BUDGET["b11-f15"] = MOST
C.use("b11-f15")
HOME, DATA = C.HOME, C.DATA
BIN, GAMES, TESTS, PARTS, CHOSEN = HOME / "bin", HOME / "games", HOME / "tests", HOME / "parts", HOME / "chosen.csv"
FAMILIES, CORES, PASSES = ("dice", "cards"), {"dice": 22, "cards": 20}, K.PASSES
ARMS = {"P": ("", (1,)), "R": ("rate:0.003", (1,)), "K": ("rate:0.003,brake:4,clip:0", (1,)),
        "S": ("alpha:0.1", (1, 2)), "RS": ("alpha:0.1,rate:0.003", (1, 2)), "KS": ("alpha:0.1,rate:0.003,brake:4,clip:0", (1, 2))}
WAY = "two"                                                                 # the coordinator's word of 2026-12-27, before any run
WAYS = {"one": [("t79_split_learn", list(ARMS))], "two": [("t79_learn", ["P", "R", "S", "RS"]), ("t79_split_learn", ["K", "KS"])]}      # the companies of a game: trainer, arms
WANT = {"P": dict(alpha=0.045, rate=0.001, clip=0.2, brake=None), "R": dict(alpha=0.045, rate=0.003, clip=0.2, brake=None), "K": dict(alpha=0.045, rate=0.003, clip=0, brake=4),
        "S": dict(alpha=0.1, rate=0.001, clip=0.2, brake=None), "RS": dict(alpha=0.1, rate=0.003, clip=0.2, brake=None), "KS": dict(alpha=0.1, rate=0.003, clip=0, brake=4)}      # the plan's numbers, written apart from the trainer's texts
SAME = dict(end=0.1, share=0.05, games=49880, noise=1, every=100, avg=0.99, avg_from=200, table=0, turned=None, tries=None, part=0.1, exact=0, turns=0, own=0)
INDEX = [("net", t) for t in range(100, 1001, 100)] + [("avg", t) for t in range(200, 1001, 100)]      # the policies of a run in its file; the trainer keeps no others
OLD = {"P": (K.PARTS, "P"), "S": (K.PARTS, "S1"), "K": (K.HOME / "split", "K")}      # where topic 79 has the same settings


def companies():
    assert WAY in WAYS, "one company of nine or two: the coordinator's word is missing (b11_f15_core.WAY)"
    return WAYS[WAY]


def runs_of(arms):
    """[(arm, seed)] as they lie side by side"""
    return [(a, s) for a in arms for s in ARMS[a][1]]


def wanted(trainer, arm):
    """All settings as the trainer writes them. t79_learn.py has no word for the clip and the values' own network: 0.2 and no, whenever there is no brake"""
    x = WANT[arm] | SAME
    if trainer == "t79_learn":
        assert (x.pop("clip"), x.pop("own"), x["brake"]) == (0.2, 0, None), arm
    return x


def used(family):
    """The used game of the tests and the timing: topic 79's first of the family"""
    return K.fresh(family)[0]


def fresh(family=None):
    """The eight games in their order"""
    return [r["game"] for r in C.rows_of(CHOSEN) if r["dropped"] == "" and family in (None, r["family"])]


def file(game):
    """The learner's file of a fresh game"""
    return GAMES / f"{C.file_of(game)}.json"


def stem(game, arm):
    return PARTS / f"{C.file_of(game)}-{arm}"


def begin(what, core=22):
    """Every computing script's first call"""
    C.CORE, C.LOCK = core, DATA / f"lock{core}"
    os.environ["T51_CORE"] = os.environ["T61_CORE"] = str(core)
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {core}; {C.spent():.0f} core-seconds of {MOST} so far", flush=True)
