"""Follow-up F18 of batch 12, "Do the three hold when credit is the network's own guess?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendments 1 to 3: research_topics_12/follow-ups.md in claude-scratch. Trainer: topic 84's (t84/bin/t45_learn.py = t84_trainer.py), unchanged; b12_f18_learn.py sets t29_learn's LAMBDA from the job.

GAMES: F14's six thin pokers with an EMPTY MOVE. At every end that is a showdown each seat has one more place with one legal move (move 1, the check or call), so that its last real choice is credited by the value of that
place. A new place says the own card, the public card and all moves of both rounds. Places 0 to 4,879 are the old file's with their numbers, inputs and slots; 4,880 to 12,079 are the new ones (`empty_from` in the file).
ARMS, new weights, 1,000 passes, 2,000 games a pass, everything else to the letter as F14's stored parts:
  S-l0, KS-l0   F14's S and KS with lambda 0, seeds 1 and 2 side by side
  S-l95         S with lambda 0.95, seed 1 alone (the control). Left out if a run costs more than 60 core-seconds

FOLDERS in HOME (b12-f18): bin (pinned files), games, tests, timing-40, parts/thin-1_4-S-l0 and so on. A part's files:
  .f64, .json     kept policies (12,080 places x 3 moves, doubles) and their index [who, seed, pass], `net` (latest weights) from pass 0, `avg` (averaged ones) from pass 200. Also the settings and "lambda"
  -seen.i64       kept passes x seeds x places: visits so far
  .pt             `weights` and `avg` after the last pass, `at`: {1000: weights, avg, m, v, steps}
  .csv            the trainer's readings, written last, so that it marks a finished part
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, T64, F14, T84 = DATA / "b12-f18", DATA / "t64", DATA / "b11-f14", DATA / "t84"
BETS, OLD = ("1-1", "1-2", "2-4", "1-4", "3-3", "2-2"), ("1-1", "1-2", "2-4")      # OLD: games, exact play and S's stored parts are topic 64's; the rest is F14's
PLACES, EMPTY, PASSES = 4_880, 7_200, 1000
KEPT = sorted({0, *range(100, 1001, 100), 460, 480, 960, 980})
SETTINGS = {"S": "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1", "KS": "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1,rate:0.003,clip:0,brake:4"}      # letter by letter the stored parts'
ARMS = {"S-l0": ("S", 0.0, [1, 2]), "KS-l0": ("KS", 0.0, [1, 2]), "S-l95": ("S", 0.95, [1])}
PARTS = [(b, a) for b in BETS for a in ARMS]                                # the order of the runs: game by game


def file(bet):
    return f"thin_{bet.replace('-', '_')}"


def name(bet, arm):
    return f"thin-{bet.replace('-', '_')}-{arm}"


def old_game(bet):
    return (T64 if bet in OLD else F14) / "games" / f"{file(bet)}.json"


def game(bet):
    return HOME / "games" / f"{file(bet)}.json"


def exact(bet):
    """The old game's, as the trainer reads it. b12_f18_learn.py adds the empty moves"""
    return (T64 if bet in OLD else F14) / "exact" / f"{file(bet)}.pt"


def stored(bet, recipe):
    """F14's or topic 64's part in the plain game"""
    return T64 / "parts" / f"thin-{bet.replace('-', '_')}-net-0p1" if recipe == "S" and bet in OLD else F14 / "parts" / name(bet, recipe)


def job(bet, arm, plain=False):
    """What b12_f18_learn.py is given. plain: the game without empty moves, for the test against the stored parts"""
    recipe, lam, seeds = ARMS[arm]
    return {"game": str(old_game(bet) if plain else game(bet)).replace("\\", "/"), "exact": str(exact(bet)).replace("\\", "/"), "variant": SETTINGS[recipe], "lambda": lam, "seeds": seeds, "passes": PASSES, "keep": KEPT, "save": [PASSES]}
