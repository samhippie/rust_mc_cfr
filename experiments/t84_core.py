"""Topic 84, "Creep and repair: one start, many branches": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_12/84-creep-and-repair.md in claude-scratch. The games are the six thin pokers of follow-up F14 (t64/games and b11-f14/games), seeds 1 and 2 side by side in one part.

TRUNKS, 1,000 passes: P (pull 0.045, rate 0.001, clip 0.2) and KS (pull 0.1, rate 0.003, brake 4, no clip), both with the rate falling to a tenth, as in b11_f14_core.py. Every branch starts from a trunk's LATEST weights.
  P    made again in t84/trunks with Adam's memories, each compared with its stored part (t64/parts for 1-1, 1-2, 2-4; b11-f14/parts for 1-4, 3-3, 2-2)
  KS   b11-f14/parts for all six games. 1-4 is made again as a test
BRANCHES: 300 passes at a constant rate (end:1), empty optimizer, a new copy of the reference every 100 passes, share 0.05, averaged weights with 0.99 a pass begun anew from the start's (avg_from:0). The first copy is the start's
own play; arm N has no start and begins as every new network does: weights of its seed, and even play as the first copy. The seeds choose the games, so that all sampled arms of a seed draw with the same random numbers, and so did its trunk.

FOLDERS in HOME: bin (pinned files), trunks, tests, timing-20, parts. A part is one arm on one bet size, NAME = thin-BETS-ARM:
  NAME.f64, .json     kept policies and their index [who, seed, pass]; who is `net` (latest weights) or `avg` (averaged ones), pass 0 the start itself. Also the settings and where the start came from
  NAME-seen.i64       kept passes x seeds x places: visits since the part's own beginning, in the games that were played. Not there for N0, which plays none
  NAME.pt             `weights` and `avg` after the last pass, as in b11-f14/parts, and `at`: {pass: weights, avg, m, v, steps}, with Adam's two memories, after passes 100, 200, 300 (trunks: 1,000)
  NAME.steps.csv      pass, seed, rms, mean_abs: the length of Adam's step without the rate (t84_trainer.py)
  NAME.csv            the trainer's readings, written last, so that it marks a finished part
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, T64, F14 = DATA / "t84", DATA / "t64", DATA / "b11-f14"
BETS = ("1-1", "1-2", "2-4", "1-4", "3-3", "2-2")
OLD = BETS[:3]                                                              # games, exact play and P's stored parts are topic 64's; the other three are F14's
SEEDS = (1, 2)
FULL, LONG = 1000, 300                                                      # passes of a trunk and of a branch
KEPT = sorted({*range(100, 1001, 100), 460, 480, 960, 980})                 # as t64_core.KEPT
KEPT_BRANCH, SAVED_BRANCH = (0, 100, 200, 260, 280, 290, 300), (100, 200, 300)

HARD = ",clip:0,brake:4"
#        trunk, pull, rate, games a pass, what else
ARMS = {"slow": ("P", 0.045, "0.00001", 2_000, ""), "goes": ("P", 0.045, "0.0001", 2_000, ""), "P1": ("P", 0.045, "0.001", 2_000, ""), "R": ("P", 0.045, "0.002", 2_000, ""),
        "G": ("P", 0.045, "0.001", 8_000, ""), "GR": ("P", 0.045, "0.002", 8_000, ""), "N0": ("P", 0.045, "0.001", 2_000, ",noise:0"),
        "S1": ("P", 0.1, "0.001", 2_000, ""), "KS1": ("P", 0.1, "0.003", 2_000, HARD),
        "stays": ("KS", 0.1, "0.003", 2_000, HARD), "eased": ("KS", 0.045, "0.003", 2_000, HARD),
        "N": (None, 0.1, "0.003", 2_000, HARD)}
FIRST, THEN = ("P1", "G", "N0", "KS1", "stays", "goes"), ("slow", "R", "GR", "S1", "eased", "N")      # the order of the runs: a stop leaves whole questions answered
FEWER = ("1-1", "2-4", "3-3")                                               # N0 only here if a run of it takes over 120 core-seconds
TRUNKS = {"P": "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1", "KS": "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1,rate:0.003,clip:0,brake:4"}      # letter by letter the stored parts' settings


def text(arm, touch=None):
    """The trainer's settings of a branch. N0 looks at the whole game (`touch` needs drawn games); its `games` has no effect"""
    _, pull, rate, games, more = ARMS[arm]
    touch = "noise:0" not in more if touch is None else touch
    return f"net=alpha:{pull},share:0.05,games:{games},avg:0.99,avg_from:0,rate:{rate},end:1,touch:{int(touch)}{more}"


def name(bet, arm):
    return f"thin-{bet.replace('-', '_')}-{arm}"


def game(bet):
    return (T64 if bet in OLD else F14) / "games" / f"thin_{bet.replace('-', '_')}.json"


def exact(bet):
    return (T64 if bet in OLD else F14) / "exact" / f"thin_{bet.replace('-', '_')}.pt"


def stored(bet, trunk):
    """The part of topic 64 or F14 that a trunk repeats"""
    return T64 / "parts" / f"thin-{bet.replace('-', '_')}-net-0p045" if trunk == "P" and bet in OLD else F14 / "parts" / name(bet, trunk)


def trunk(bet, which):
    """The part whose last weights the branches start from"""
    return HOME / "trunks" / name(bet, "P") if which == "P" else stored(bet, "KS")
