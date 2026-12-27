"""Follow-ups F21 and F22 of batch 13: what their scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_13/follow-ups.md in claude-scratch. Game T, its eight bets, exact play and the trainer with its two lambdas are topic 89's (t89_part2_core.py, t89_part2_learn.py), unchanged. Seeds 1 and 2 side by side.

F21, "Can credit be changed late?": 500 more passes from the latest weights of topic 89's A at pass 1,000. Empty optimizer, first reference = the play of these weights, rate from 0.003 to a tenth again over the 500 passes, averaged weights from pass 100.
  A-then-A  lambda 0, 2,000 games a pass        A-then-C  0.5 for credit and aim, 1,200 games        A-then-D  0.95 for both, 2,000 games
F22, "Which clock counts?": topic 89's A and D from new weights, 1,000 passes, a new reference every 350 passes in place of 100.   A350   D350

FOLDERS: HOME is b13-f21 or b13-f22, with bin (pinned files), tests, parts/T-1_1_1-A-then-C and so on, cpu.jsonl, after.json, gates.jsonl. A part's files are topic 89's. In F21's .json `start`, `start_pass` and `start_off` (largest difference between pass 0
and the play A had kept); in its .pt `at` has pass 0 as well: the start, with empty memories.
"""

import sys

sys.dont_write_bytecode = True
import t89_part2_core as K

F, BETS = K.F, ("1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2")
A = K.ARMS["A"][0]
LATE = A.replace("avg_from:200", "avg_from:100")
ARMS = {"b13-f21": {"A-then-A": (LATE, 0.0, 0.0), "A-then-C": (LATE.replace("games:2000", "games:1200"), 0.5, 0.5), "A-then-D": (LATE, 0.95, 0.95)},
        "b13-f22": {"A350": (A + ",every:350", 0.0, 0.0), "D350": (A + ",every:350", 0.95, 0.95)}}
PASSES = {"b13-f21": 500, "b13-f22": 1000}
KEPT = {"b13-f21": sorted({*range(0, 501, 100), 260, 280, 360, 380, 460, 480}), "b13-f22": sorted({*K.KEPT, 350, 700})}
SAVED = {"b13-f21": [0, 300, 500], "b13-f22": [300, 350, 700, 1000]}
MOST = {"b13-f21": 1_100, "b13-f22": 1_400}                                 # core-seconds, everything
PART = {"b13-f21": 39, "b13-f22": 77}                                       # what a part should take; a first one a third dearer goes to the coordinator
WHICH = HOME = None


def use(which):
    """Before b12_f18_learn.py is imported: it takes its trainer from HOME/bin"""
    global WHICH, HOME
    WHICH, HOME = which, F.DATA / which
    F.HOME = HOME
    assert which in ARMS


def parts():
    return [(b, a) for b in BETS for a in ARMS[WHICH]]


def start(bet):
    return K.PARTS / K.name(bet, "A")


def job(bet, arm):
    variant, lam, aim = ARMS[WHICH][arm]
    begin = dict(start=str(start(bet)).replace("\\", "/"), start_pass=1000) if WHICH == "b13-f21" else dict(start=None, start_pass=None)
    return {"game": str(K.game(bet)).replace("\\", "/"), "exact": str(K.exact(bet)).replace("\\", "/"), "variant": variant, "lambda": lam, "lambda_value": aim, "seeds": [1, 2], "passes": PASSES[WHICH], "keep": KEPT[WHICH], "save": SAVED[WHICH]} | begin
