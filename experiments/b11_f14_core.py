"""Follow-up F14 of batch 11, "Which remedy survives thin practice?": what its scripts share. Plain Python, so that both environments can import it

Plan, lines and amendment 1: research_topics_11/follow-ups.md in claude-scratch. The games, the measure and all other settings are topic 64's (t64_core.py, which this file uses with HOME and BIN moved to b11-f14).

ARMS, everything else as in topic 64's thin networks (20 ranks, 2,000 games a pass, 1,000 passes, share 0.05, averaged weights from pass 200, only what was drawn is touched):
  P, S    pull 0.045 and 0.1, rate 0.001. Stored in t64/parts for the three old bet sizes
  F       P and the turned pull, 0.045 x KL(reference with its share || policy)
  R, RS   P and S with rate 0.003, clip as usual
  K, KS   R and RS without the clip and with the brake, 4 x KL(policy || play at the pass's start)

FOLDERS in HOME: bin (pinned files), games, plain, exact (the fresh bet sizes), tests, timing-60, parts, scores. A part is one arm on one bet size, seeds 1 and 2 side by side: parts/thin-BETS-ARM.csv (the trainer's readings, written last),
.f64 and .json (kept policies), -seen.i64 (visits), .pt (`weights` and `avg`: the latest and the averaged weights at the end, one tensor a parameter with the seed as its first dimension); scores/thin-BETS-ARM.csv has t64_learn.py's columns.
"""

import sys

sys.dont_write_bytecode = True
import t64_core as C

OLDER = C.DATA / "t64"
HOME = C.DATA / "b11-f14"
C.HOME, C.BIN = HOME, HOME / "bin"                                          # every path t64_core.py, t64_games.py and t64_learn.py make from here on lies in HOME
PULL = {"P": 0.045, "S": 0.1, "F": 0.045, "R": 0.045, "RS": 0.1, "K": 0.045, "KS": 0.1}
MORE = {"P": "", "S": "", "F": ",turned:0.045", "R": ",rate:0.003", "RS": ",rate:0.003", "K": ",rate:0.003,clip:0,brake:4", "KS": ",rate:0.003,clip:0,brake:4"}
OLD, LIST, FRESH = ("1-1", "1-2", "2-4"), ("1-4", "3-3", "2-2", "1-3", "2-3"), 3      # of LIST the first FRESH that are unsettled
NEW = ("R", "RS", "K", "KS")                                                # the arms whose training could break: looked at on LOOK before anything else is trained
LOOK = "1-2"


def text(arm, touch=True):
    """The trainer's settings"""
    return C.variant("thin", "net", PULL[arm], touch) + MORE[arm]


def game(bet):
    """The learner's file"""
    return (OLDER if bet in OLD else HOME) / "games" / f"thin_{bet.replace('-', '_')}.json"


def exact(bet):
    return (OLDER if bet in OLD else HOME) / "exact" / f"thin_{bet.replace('-', '_')}.pt"


def name(bet, arm):
    return f"thin-{bet.replace('-', '_')}-{arm}"


def older(bet, arm):
    """Topic 64's name of P or S"""
    return f"thin-{bet.replace('-', '_')}-net-{str(PULL[arm]).replace('.', 'p')}"
