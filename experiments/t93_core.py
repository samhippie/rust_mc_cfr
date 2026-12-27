"""Topic 93, "Do the three remedies work in dice with little practice?": what its scripts share. Plain Python, so that both environments can import it

Plan and lines: research_topics_13/93-the-three-in-thin-dice.md in claude-scratch. Trainer: F14's (b11-f14/bin), unchanged, as in follow-up F19 of batch 12, whose scripts are used with their HOME moved to t93.

PARTS: six fresh dice games (chosen.csv), 2,000 games a pass, seeds 1 and 2 side by side, 1,000 passes: parts/GAME-ARM. Files and kept passes as b12-f19/parts; new is only `at` in the .pt: the weights after passes 300 and 1,000.
Pull 0.1, share 0.05, copies every 100, rate falling to a tenth, credit at lambda 0.95, averaged weights from pass 200, touch:1.
  S     rate 0.001, clip 0.2
  RS    rate 0.003, clip 0.2
  KS    rate 0.003, no clip, brake 4

TABLES (raw/GAME-ARM.csv, the lab program's own rows, seeds 1 to 4, average strategy): `dcfr:2:0.5:1`, --batch 1000/hold:10, as in follow-up F20
  one-plain     os:0.6/predict, read after 2 and 4 million traversals
  every-even    es+even:opp/predict, our own rule, read at the nodes that one-plain had after 2 million (mean over its seeds)
Their errors are in the game's payoffs: divide by `range` in games.csv for the networks' scale.

FOLDERS in HOME (t93): bin (pinned files), games and exact (the fresh games, nothing else), tests, parts, raw. chosen.csv: every seed looked at and why it was passed over; games.csv: the six games' numbers; calls.txt: the tables' command lines.
"""

import csv
import sys

sys.dont_write_bytecode = True
import b12_f19_core as F

T, Q, DATA, F19 = F.T, F.Q, F.DATA, F.HOME                                  # F19: its folder, only read
HOME, CORE, F14, T85, T86 = DATA / "t93", 22, F.F14, F.T85, F.T86
F.HOME = T.HOME = Q.HOME = HOME                                             # their functions look these up when they are called
CHOSEN = T.CHOSEN = HOME / "chosen.csv"
Q.here()                                                                    # and so do t64_core.py's callers
assert T.C.HOME == HOME and T.C.BIN == HOME / "bin" and T.C.LOCK.name == "lock22" and T.C.ENVIRON["T51_CORE"] == "22" and F19.name == "b12-f19"

DICE, LABEL, WANTED, GAMES, SAVED = "liars-dice:4+skew:0.5:{0}+noise:0.02:{0}", "t93 D", 6, 2_000, (300, 1000)
ARMS = {a: F.ARMS[a] for a in ("S", "RS", "KS")}
LAB, RULE, BATCH, READ = "lab-2982ba6+t35.exe", "dcfr:2:0.5:1", "1000/hold:10", (2_000_000, 4_000_000)
TABLES = {"one-plain": "os:0.6/predict", "every-even": "es+even:opp/predict"}


def text(arm):
    """The trainer's settings, in F19's words"""
    return F.text(arm, GAMES)


def plan(arm, games=GAMES):
    """What the trainer has to have understood, setting by setting, written out here and not taken from anywhere"""
    own = {"S": dict(rate=0.001, clip=0.2, brake=0.0), "RS": dict(rate=0.003, clip=0.2, brake=0.0), "KS": dict(rate=0.003, clip=0.0, brake=4.0)}[arm]
    return own | dict(kind="net", alpha=0.1, alpha_end=0.1, share=0.05, share_end=0.05, every=100, ref="own", last_copy=0, decay=0.99, window=50, fall=0, end=0.1, games=games, noise=1, noisy="all", touch=1, odd=0.0,
                      value="shared", layers="shared", width=64, scale="each", norm=1.0, double=0, avg=0.99, avg_from=200, turned=0.0)


def fresh():
    """The six games in the order they were drawn, which is that of their runs"""
    with open(CHOSEN, encoding="utf-8", newline="") as f:
        games = [r["game"] for r in csv.DictReader(f) if r["dropped"] == ""]
    assert len(games) == len(set(games)) == WANTED
    return games


def parts():
    """All 18 in their order, game by game"""
    return [dict(name=f"{T.file_of(g)}-{a}", kind=f"dice-{a}", game=g, arm=a, games=GAMES) for g in fresh() for a in ARMS]


def raw(game, arm):
    return HOME / "raw" / f"{T.file_of(game)}-{arm}.csv"
