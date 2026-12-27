"""Topic 89, "How long should credit wait for the result?", part 2: what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_13/89-how-long-should-credit-wait.md in claude-scratch; details in candidates/a-credit-and-the-result.md there. Trainer: topic 84's, unchanged, called by follow-up F18's b12_f18_learn.py.

GAME T: leduc:ranks=5:suits=1:rounds=3:cap=1:independent=1:ante=1:bets=B with one empty move (a place with one legal move, move 1) for each seat after rounds 1 and 2, when the round ends without a fold. It shows the own card,
the public cards so far and all bets so far, not the next card. Places 0 to 4,819 are the poker's own, 4,820 to 5,299 the empty ones; they lie between choices. A hand's last choice gets the result.
ARMS (1,000 passes, 2,000 games a pass, new weights, seeds 1 and 2 side by side); credit and aim are the lambdas of the moves' credit and of the value's target:
  P-short 0, 0    P-long 0.95, 0.95    usual recipe (pull 0.045, rate 0.001, clip)
  A 0, 0    D 0.95, 0.95    B 0, 0.95    all three (pull 0.1, rate 0.003, brake 4, no clip)

FOLDERS: HOME is t89/part2 (bin, plain, games, exact, tests, look, cpu.jsonl); the 40 parts go to t89/parts2/T-1_1_1-A and so on. A part's files are F18's (b12_f18_core.py); in the .json `lambda` is the moves', `lambda_value` the
value's target; .pt has `at` for passes 300 and 1,000. Bet 2-2-3 is for the look alone.
"""

import json
import sys

sys.dont_write_bytecode = True
import b12_f18_core as F

TOP = F.DATA / "t89"
HOME, PARTS, F18 = TOP / "part2", TOP / "parts2", F.DATA / "b12-f18"
F.HOME, F.PLACES, F.EMPTY = HOME, 4_820, 480                                # b12_f18_learn.py takes its trainer from HOME/bin, and adds that many empty moves to exact play
LOOK, ORDER, SPARE = "2-2-3", ("1-1-1", "1-2-4", "2-2-2", "2-1-2", "1-2-2", "1-3-3", "2-3-4", "1-1-2"), ("1-1-3",)
KEPT, SAVED, PASSES = sorted({0, *range(100, 1001, 100), 280, 290, 960, 980}), [300, 1000], 1000
P = "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"
ARMS = {"P-short": (P, 0.0, 0.0), "P-long": (P, 0.95, 0.95), "A": (F.SETTINGS["KS"], 0.0, 0.0), "D": (F.SETTINGS["KS"], 0.95, 0.95), "B": (F.SETTINGS["KS"], 0.0, 0.95)}


def lab_name(bet):
    return f"leduc:ranks=5:suits=1:rounds=3:cap=1:independent=1:ante=1:bets={bet}"


def file(bet):
    return f"T_{bet.replace('-', '_')}"


def name(bet, arm):
    return f"T-{bet.replace('-', '_')}-{arm}"


def game(bet):
    return HOME / "games" / f"{file(bet)}.json"


def exact(bet):
    """The game's without empty moves, as the trainer reads it; b12_f18_learn.py adds them"""
    return HOME / "exact" / f"{file(bet)}.pt"


def bets():
    """The eight that count, once t89_part2_games.py has looked at them"""
    return json.loads((HOME / "chosen.json").read_text())["bets"]


def parts():
    return [(b, a) for b in bets() for a in ARMS]


def job(bet, arm):
    variant, lam, aim = ARMS[arm]
    return {"game": str(game(bet)).replace("\\", "/"), "exact": str(exact(bet)).replace("\\", "/"), "variant": variant, "lambda": lam, "lambda_value": aim, "seeds": [1, 2], "passes": PASSES, "keep": KEPT, "save": SAVED}
