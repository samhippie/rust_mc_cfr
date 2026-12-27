"""Topic 89, "How long should credit wait for the result?", part 1: what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_13/89-how-long-should-credit-wait.md in claude-scratch. Trainer, way to train and a part's files are follow-up F18's (b12_f18_core.py, b12_f18_learn.py, with HOME moved to t89).
S-l0 and KS-l0: F14's S and KS at lambda 0 in the PLAIN thin poker, 4,880 places, no empty moves (t64/games, b11-f14/games), seeds 1 and 2 side by side, 1,000 passes. Lambda is the only difference from the stored parts.
Not to be mixed up with F18's parts of the same names in b12-f18/parts, which have 12,080 places. New in a part: STEM.pt has `at` for passes 300 and 1,000 (F18: 1,000 alone).
"""

import sys

sys.dont_write_bytecode = True
import b12_f18_core as F

TOPIC, F18, HOME, MOST = "t89", F.DATA / "b12-f18", F.DATA / "t89", 1000    # core-seconds: the end of everything
F.HOME = HOME                                                               # from here on b12_f18_learn.py takes its trainer from t89/bin, and makes sure of it
SAVED = [300, 1000]
SETTINGS = F.SETTINGS
ARMS = {"S-l0": ("S", 0.0, [1, 2]), "KS-l0": ("KS", 0.0, [1, 2])}
PARTS = [(b, a) for b in F.BETS for a in ARMS]                              # game by game
game, stored = F.old_game, F.stored


def job(bet, arm):
    recipe, lam, seeds = ARMS[arm]
    return {"game": str(game(bet)).replace("\\", "/"), "exact": str(F.exact(bet)).replace("\\", "/"), "variant": SETTINGS[recipe], "lambda": lam, "seeds": seeds, "passes": F.PASSES, "keep": F.KEPT, "save": SAVED}
