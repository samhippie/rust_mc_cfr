"""Follow-up F17 of batch 12, "How late may the three begin?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_12/follow-ups.md in claude-scratch. Trainer: topic 84's (t84/bin/t45_learn.py = t84_trainer.py), unchanged. Seeds 1 and 2 side by side in one part, 1,000 passes.

GAMES: thin poker of topic 64's kind (20 ranks, 2,000 games a pass) with bets 3-2, 2-1, 3-1 and 4-1, made by t64_games.py's own functions with their HOME moved here.
TRUNK P: topic 84's recipe to the letter (pull 0.045, rate 0.001 falling to a tenth, clip 0.2, averaged weights from pass 200). Its weights and Adam's memories are saved after passes 100, 300 and 1,000.
BRANCHES, topic 84's KS1 to the letter (pull 0.1, constant rate 0.003, no clip, brake 4, averaged weights begun anew from the start's), empty optimizer, 1,000 new passes:
  from100, from300, from1000   from the trunk's LATEST weights after that pass; the first copy of the reference is the start's own play
  new                          from new weights (topic 84's N): those of the seed, and even play as the first copy

FOLDERS in HOME (b12-f17): bin (pinned files), games, plain, looked, exact, tests, trunks/thin-3_2-P, parts/thin-3_2-from100 and so on. A part's files are topic 84's (t84_core.py): .f64 and .json (policies [who, seed, pass], pass 0 the
start), -seen.i64, .pt (`weights`, `avg`, `at`: {pass: weights, avg, m, v, steps}), .steps.csv, .csv written last. In the .json, `start` is the trunk's stem, `start_pass` the pass and `start_off` the largest difference of a probability at pass 0.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, T84, F14 = DATA / "b12-f17", DATA / "t84", DATA / "b11-f14"
BETS, SEEDS, PASSES = ("3-2", "2-1", "3-1", "4-1"), (1, 2), 1000
TESTED = "1-4"                                                              # a used game of F14, for the tests against topic 84's parts
TRUNK = "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"
THREE = "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:0,rate:0.003,end:1,touch:1,clip:0,brake:4"
BRANCHES = {"from100": 100, "from300": 300, "from1000": 1000, "new": None}
SAVED_TRUNK, SAVED = (100, 300, 1000), (300, 1000)
KEPT_TRUNK = sorted({*range(100, 1001, 100), 460, 480, 960, 980})           # as t64_core.KEPT
KEPT = sorted({0, *range(100, 1001, 100), 260, 280, 290, 960, 980, 990})    # as t84/long


def name(bet, what):
    return f"thin-{bet.replace('-', '_')}-{what}"


def game(bet):
    """The learner's file"""
    return (F14 if bet == TESTED else HOME) / "games" / f"thin_{bet.replace('-', '_')}.json"


def exact(bet):
    return (F14 if bet == TESTED else HOME) / "exact" / f"thin_{bet.replace('-', '_')}.pt"


def trunk(bet):
    return HOME / "trunks" / name(bet, "P")


def part(bet, what):
    return HOME / "parts" / name(bet, what)
