"""Follow-up F19 of batch 12, "What keeps thin cards from going bad?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_12/follow-ups.md in claude-scratch. Trainer: F14's (b11-f14/bin), unchanged, as in topic 85, whose scripts are used with their HOME, list of games and logical processor (22) moved.

PARTS: eight fresh card games (chosen.csv), signal at 2,000 games a pass and Leduc at 400, seeds 1 and 2 side by side, 1,000 passes: parts/GAME-ARM, files and kept passes as t85/parts. Everything else as topic 85's thin parts: pull 0.1, share 0.05,
copies every 100, rate falling to a tenth, averaged weights from pass 200, touch:1.
  S     rate 0.001, clip 0.2          topic 85's thin-S
  RS    rate 0.003, clip 0.2
  KS    rate 0.003, no clip, brake 4  topic 85's thin-KS
  RSB   rate 0.003, clip 0.2 and brake 4

FOLDERS in HOME (b12-f19): bin (pinned files), games and exact (the fresh games, nothing else), tests, parts. chosen.csv: every seed looked at and why it was passed over; games.csv: the eight games' numbers.
"""

import sys

sys.dont_write_bytecode = True
import t85_core as T

DATA, Q = T.C.DATA, T.Q
HOME, T85, T86, F14, F17, CORE = DATA / "b12-f19", DATA / "t85", DATA / "t86", DATA / "b11-f14", DATA / "b12-f17", 22
T.HOME = Q.HOME = HOME                                                      # t85_core.py's and t87_core.py's functions look these up when they are called
T.CHOSEN, T.CORE, Q.CORE = HOME / "chosen.csv", CORE, CORE
Q.here()                                                                    # and so do t64_core.py's callers
assert T.C.HOME == HOME and T.C.LOCK.name == "lock22" and T.C.ENVIRON["T51_CORE"] == "22"

ARMS = {"S": "", "RS": ",rate:0.003", "KS": T.ARMS["KS"], "RSB": ",rate:0.003,brake:4"}


def text(arm, games):
    """The trainer's settings, in F14's words"""
    return T.text("S", games, 1) + ARMS[arm]


def plan(arm, games):
    """What the trainer has to have understood, setting by setting, written out here and not taken from anywhere"""
    return dict(kind="net", rate={"S": 0.001, "RS": 0.003, "KS": 0.003, "RSB": 0.003}[arm], end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=games, scale="each", norm=1.0,
                clip={"S": 0.2, "RS": 0.2, "KS": 0.0, "RSB": 0.2}[arm], ref="own", decay=0.99, window=50, double=0, alpha=0.1, every=100, share=0.05, alpha_end=0.1, share_end=0.05, fall=0, avg=0.99, avg_from=200, last_copy=0, width=64,
                odd=0.0, touch=1, turned=0.0, brake={"S": 0.0, "RS": 0.0, "KS": 4.0, "RSB": 4.0}[arm])


def parts():
    """All 32 in their order: game by game, signal and Leduc in turn"""
    return [dict(name=f"{T.file_of(g)}-{a}", kind=f"{T.family_of(g)}-{a}", game=g, arm=a, games=T.THIN[T.family_of(g)]) for g in T.fresh() for a in ARMS]
