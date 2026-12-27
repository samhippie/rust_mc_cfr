"""Topic 86, "Pull times hold: are they one dial?": what its scripts share. Plain Python, so that both environments can import it

Plan, lines and amendment 1: research_topics_12/86-pull-times-hold.md in claude-scratch. The trainer is F14's (b11-f14/bin), unchanged; topic 87's scripts are used with their HOME moved to t86.

ARMS, everything else the same: network, 2,000 games a pass, touch:1, rate 0.002 falling to a tenth, clip 0.2, no brake, no turned pull, averaged weights 0.99 from pass 200, 1,000 passes
  E    pull 0.045, a renewal every 100 passes, even share 0.05
  A    pull 0.09,  every 100, share 0.05
  B    pull 0.045, every 200, share 0.05
  B2   pull 0.045, every 200, share 0.0975 = 1 - 0.95 x 0.95, the true twin of A

GAMES, eight: thin poker of topic 64's kind (20 ranks) with bets 1-3, 2-3, 3-4 and 2-5; two signal and two dice games by topic 79's rule (chosen.csv, t86_games.py).
PARTS: GAME-ARM (seeds 1 and 2 side by side) for every game and arm; GAME-ARM-more (seeds 3 and 4) for A and B2 in the dice games. GAME is thin-1_3 and so on, else the learner's file's name.

FOLDERS in HOME (t86): bin (pinned files), games, plain, exact, looked, timing-40, tests, parts (files as F14's: STEM.csv written last, .f64 and .json, -seen.i64, .pt). chosen.csv: every seed looked at and why it was passed over;
games.csv: the eight games' numbers; parts.csv: every part with its game, arm, seeds and files, in the order of the runs. No scores are made.
"""

import csv
import re
import sys

sys.dont_write_bytecode = True
import t87_core as Q

C = Q.C
Q.HOME, Q.CORE = C.DATA / "t86", 22
Q.here()                                                                    # t64_core.py, and with it t64_games.py, t64_learn.py and t87_learn.py, from here on in t86, on 22 under lock22
HOME, CORE, F14, PASSES = Q.HOME, Q.CORE, Q.F14, C.PASSES
KEPT = C.KEPT = sorted({*range(100, 1001, 100), 920, 960, 980})             # t64_learn.train reads it from t64_core when it is called

BETS, FAMILIES, GAMES = ("1-3", "2-3", "3-4", "2-5"), ("poker", "signal", "dice"), 2_000
CHOSEN = HOME / "chosen.csv"
DICE = "liars-dice:4+skew:0.5:{0}+noise:0.02:{0}"
ARMS = {"E": (0.045, 100, 0.05), "A": (0.09, 100, 0.05), "B": (0.045, 200, 0.05), "B2": (0.045, 200, 0.0975)}      # pull, every, share


def text(arm, touch=1):
    """The trainer's settings"""
    pull, every, share = ARMS[arm]
    return f"net=alpha:{pull},every:{every},share:{share},games:{GAMES},rate:0.002,avg:0.99,avg_from:200,touch:{touch}"


def plan(arm):
    """What the trainer has to have understood, setting by setting, written out here and not taken from anywhere"""
    same = dict(kind="net", rate=0.002, end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=2000, scale="each", norm=1.0, clip=0.2, ref="own", decay=0.99, window=50, double=0,
                fall=0, avg=0.99, avg_from=200, last_copy=0, width=64, odd=0.0, touch=1, turned=0.0, brake=0.0)
    return same | {"E": dict(alpha=0.045, alpha_end=0.045, every=100, share=0.05, share_end=0.05),
                   "A": dict(alpha=0.09, alpha_end=0.09, every=100, share=0.05, share_end=0.05),
                   "B": dict(alpha=0.045, alpha_end=0.045, every=200, share=0.05, share_end=0.05),
                   "B2": dict(alpha=0.045, alpha_end=0.045, every=200, share=0.0975, share_end=0.0975)}[arm]


def file_of(game):
    return f"thin-{game.replace('-', '_')}" if game in BETS else re.sub(r"[^a-z0-9.]+", "_", game)      # as F14 and t29_views.path


def family_of(game):
    return "poker" if game in BETS else "signal" if game.startswith("signal") else "dice"


def fresh(family=None):
    """The signal and dice games that count, from chosen.csv"""
    with open(CHOSEN, encoding="utf-8", newline="") as f:
        return [r["game"] for r in csv.DictReader(f) if r["dropped"] == "" and family in (None, r["family"])]


def order():
    """The eight games in the order of their runs: families in turn"""
    s, d = fresh("signal"), fresh("dice")
    assert len(s) == len(d) == 2
    return [BETS[0], s[0], d[0], BETS[1], s[1], d[1], BETS[2], BETS[3]]


def game_file(game):
    """The learner's file"""
    return C.json_of("thin", game) if game in BETS else HOME / "games" / f"{file_of(game)}.json"


def exact_file(game):
    return C.exact_of("thin", game).with_suffix(".pt") if game in BETS else HOME / "exact" / f"{file_of(game)}.pt"


def parts():
    """All 36 in their order: name, family, game, arm, seeds"""
    out = [dict(name=f"{file_of(g)}-{a}", family=family_of(g), game=g, arm=a, seeds=(1, 2)) for g in order() for a in ARMS]
    out += [dict(name=f"{file_of(g)}-{a}-more", family="dice", game=g, arm=a, seeds=(3, 4)) for g in fresh("dice") for a in ("A", "B2")]
    assert len(out) == len({x["name"] for x in out}) == 36
    return out
