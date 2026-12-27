"""Topic 88, "Step 3 in small", step A: what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_13/88-step-3-in-small.md in claude-scratch. Games, trainer, way to train and a part's files are follow-up F18's (b12_f18_core.py, b12_f18_learn.py, with HOME moved to t88).
The one arm: P-l0, the usual recipe at lambda 0 in F18's game with the empty moves (b12-f18/games), seeds 1 and 2 side by side, 1,000 passes. It is F18's S with the pull 0.045 in place of 0.1; F18's S-l0 and KS-l0 are its neighbours.
New in a part: STEM.pt has `at` for passes 300 and 1,000 (F18: 1,000 alone).
"""

import sys

sys.dont_write_bytecode = True
import b12_f18_core as F

TOPIC, F18, HOME, MOST = "t88", F.DATA / "b12-f18", F.DATA / "t88", 600     # core-seconds: the end of everything
F.HOME = HOME                                                               # from here on b12_f18_learn.py takes its trainer from t88/bin, and makes sure of it
SAVED = [300, 1000]
SETTINGS = {"P": "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"}      # letter by letter the stored parts'
ARMS = {"P-l0": ("P", 0.0, [1, 2])}
PARTS = [(b, a) for b in F.BETS for a in ARMS]


def game(bet):
    return F18 / "games" / f"{F.file(bet)}.json"


def stored(bet, recipe="P"):
    """The usual recipe's part in the plain game, topic 64's or F14's"""
    return F.T64 / "parts" / f"thin-{bet.replace('-', '_')}-net-0p045" if bet in F.OLD else F.F14 / "parts" / F.name(bet, "P")


def job(bet, arm):
    recipe, lam, seeds = ARMS[arm]
    return {"game": str(game(bet)).replace("\\", "/"), "exact": str(F.exact(bet)).replace("\\", "/"), "variant": SETTINGS[recipe], "lambda": lam, "seeds": seeds, "passes": F.PASSES, "keep": F.KEPT, "save": SAVED}
