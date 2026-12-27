"""Topic 85, "Thin practice or the kind of game?": what its scripts share. Plain Python, so that both environments can import it

Plan, lines and amendments 1 and 2: research_topics_12/85-thin-practice-or-the-kind-of-game.md in claude-scratch. The trainer is F14's (b11-f14/bin), unchanged; topic 87's scripts are used with their HOME moved to t85.

ARMS, everything else as in topic 64's network parts (network, clip 0.2, share 0.05, copies every 100, rate falling to a tenth, averaged weights from pass 200, seeds 1 and 2, 1,000 passes); both with pull 0.1
  S    rate 0.001
  KS   rate 0.003, no clip, brake 4

PARTS
  few-BET-KS, many-BET-KS                                   poker with 5 ranks, F14's six bets, 2,000 games a pass (touch:1) and 50,000 (touch:0). S is stored: t87/parts/few-BET-S, t87/parts/many-BET-S and t64/parts/thick-BET-net-0p1
  GAME-thin-S, GAME-thin-KS, GAME-thick-S, GAME-thick-KS    eight fresh card games (chosen.csv). thin: signal 2,000 games a pass, Leduc 400, touch:1. thick: 49,880, touch:0

FOLDERS in HOME (t85): bin (pinned files), games and exact (the fresh games), timing-40, tests, parts (files as t87/parts). chosen.csv: every seed looked at and why it was passed over; games.csv: the eight games' numbers.
"""

import csv
import re
import sys

sys.dont_write_bytecode = True
import t87_core as Q

C, T87 = Q.C, Q.HOME                                                        # topic 87's folder, only read
Q.HOME = HOME = C.DATA / "t85"
Q.here()                                                                    # t64_core.py, and with it t64_learn.py and t87_learn.py, from here on in t85
CORE = Q.CORE

BETS, NEW = Q.OLD + Q.NEW, Q.NEW                                            # NEW: the three bet sizes whose files topic 87 made
LEDUC = ("2-4", "2-2", "1-3", "1-2")
CHOSEN = HOME / "chosen.csv"
THIN, THICK = {"signal": 2_000, "leduc": 400}, 49_880
ARMS = {"S": "", "KS": ",rate:0.003,clip:0,brake:4"}


def text(arm, games, touch):
    """The trainer's settings, in F14's words"""
    return C.variant("thick", "net", 0.1, touch).replace(f"games:{C.KINDS['thick'][2]}", f"games:{games}") + ARMS[arm]


def plan(arm, games, touch):
    """What the trainer has to have understood, setting by setting, written out here and not taken from anywhere"""
    return dict(kind="net", rate={"S": 0.001, "KS": 0.003}[arm], end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=games, scale="each", norm=1.0, clip={"S": 0.2, "KS": 0.0}[arm], ref="own", decay=0.99, window=50,
                double=0, alpha=0.1, every=100, share=0.05, alpha_end=0.1, share_end=0.05, fall=0, avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch=int(touch), turned=0.0, brake={"S": 0.0, "KS": 4.0}[arm])


def file_of(game):
    return re.sub(r"[^a-z0-9.]+", "_", game)                                # as t29_views.path


def family_of(game):
    return re.split("[:_]", game)[0]


def fresh():
    """The eight games in the order of their runs: signal and Leduc in turn"""
    with open(CHOSEN, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dropped"] == ""]
    each = [[r["game"] for r in rows if r["family"] == k] for k in THIN]
    assert [len(x) for x in each] == [4, 4]
    return [g for pair in zip(*each) for g in pair]


def game_file(game):
    """The learner's file: of a fresh game by its name, of poker by its bet size"""
    return (Q.OLDER if game in Q.OLD else T87) / "games" / f"thick_{game.replace('-', '_')}.json" if game in BETS else HOME / "games" / f"{file_of(game)}.json"


def exact_file(game):
    return (Q.OLDER if game in Q.OLD else T87) / "exact" / f"thick_{game.replace('-', '_')}.pt" if game in BETS else HOME / "exact" / f"{file_of(game)}.pt"


def parts():
    """All 44 in their order: name, kind (for the price), game, arm, games a pass, touch"""
    out = [dict(name=f"{k}-{b.replace('-', '_')}-KS", kind=f"{k}-KS", game=b, arm="KS", games=n, touch=t) for b in BETS for k, n, t in (("few", 2_000, 1), ("many", 50_000, 0))]
    for g in fresh():
        f = family_of(g)
        out += [dict(name=f"{file_of(g)}-{k}-{a}", kind=f"{f}-{k}-{a}", game=g, arm=a, games=n, touch=t) for k, n, t in (("thin", THIN[f], 1), ("thick", THICK, 0)) for a in ARMS]
    assert len(out) == len({x["name"] for x in out}) == 44
    return out
