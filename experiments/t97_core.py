"""Topic 97, "Must an attacker have our network?": what its scripts share. Plain Python, so that both environments can import it

Plan: research_topics_14/97-must-an-attacker-have-our-network.md in claude-scratch. Seeds 3 and 4, side by side, of two stored recipes in follow-up F18's games with the empty moves; everything else is the stored part's, saved passes included:
  P-s34   topic 88's P-l0 (t88/parts), pull 0.045, lambda 0, weights saved at 300 and 1,000
  S-s34   F18's S-l0 (b12-f18/parts), pull 0.1, lambda 0, weights saved at 1,000
HOME is t97: bin (pinned files), tests, parts/thin-1_2-P-s34 and so on, cpu.jsonl. A part's files: b12_f18_core.py.
"""

import sys

sys.dont_write_bytecode = True
import t88_core as T88

F = T88.F
TOPIC, F18, HOME, MOST = "t97", T88.F18, F.DATA / "t97", 1300               # core-seconds: the end of everything
F.HOME = HOME                                                               # from here on b12_f18_learn.py takes its trainer from t97/bin, and makes sure of it
SEEDS, FIRST, REST = [3, 4], "1-2", ("1-1", "1-4", "2-2", "2-4", "3-3")
ARMS = {"P-s34": T88.HOME / "parts", "S-s34": F18 / "parts"}
PARTS = [(b, a) for b in (FIRST, *REST) for a in ARMS]
game = T88.game


def stored(bet, arm):
    """The part with seeds 1 and 2"""
    return ARMS[arm] / F.name(bet, arm.replace("s34", "l0"))


def job(bet, arm, seeds=SEEDS):
    theirs = T88.job(bet, "P-l0") if arm == "P-s34" else F.job(bet, "S-l0") | {"game": str(game(bet)).replace("\\", "/")}      # F18's own HOME has been moved
    return theirs | {"seeds": seeds}
