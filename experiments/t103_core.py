"""Topic 103, "A small player that sees less at rare moves": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_15/103-a-small-player-that-sees-less-at-rare-moves.md in claude-scratch. The reading is the coordinator's (t103_recount.py). One arm, F18's S (b12_f18_core.py) at another lambda: thin poker with 20 ranks, two rounds and an empty move for each seat at the showdown, so that the last real
choice is judged by the player's own guess; pull 0.1, share 5%, rate 0.001 falling to a tenth, clip 0.2, 2,000 games a pass, 1,000 passes, new weights, seeds 1 and 2 side by side, no coin.
  S-l60   lambda 0.6 for the moves' credit and the value's aims          S-l50   0.5, the second try, only if the coordinator asks for it (its own GO-t103-05; the budget would have to be raised for it)
TRAINER: topic 94's, through F25's b14_learn.py; without a coin and with two rounds it is F18's (tested at lambda 0 and 0.95 against F18's stored parts).
GAMES: 1-3, 2-3, 3-4, 2-5 are topic 86's and 3-2, 2-1, 3-1, 4-1 follow-up F17's; both used them with other recipes. b12_f18_games.py adds the empty moves and checks the files; exact play, for the trainer's readings alone, is theirs.

FOLDERS in HOME (t103): bin/T/bin (topic 94's pinned files, b14_learn.py, t103_learn.py; hashes in bin/sha256.txt), games, games.json, tests, parts, work-20 and work-22, cpu.jsonl, GO-t103 (made by the coordinator alone), STOP.
A PART'S FILES, parts/thin-1_3-S-l60 and so on, are topic 94's: .f64 and .json (kept policies and their index: F18's passes 0, 100, ..., 1000, 460, 480, 960, 980; averaged weights from 200 on), -seen.i64, .csv, .pt with `at` {300 and 1000: weights, avg, m, v, steps}. The .json is moved to its place last and marks a finished part.
F18's parts have weights after pass 1,000 alone and no guesses kept beside them; the guesses follow from the weights.
"""

import sys

sys.dont_write_bytecode = True
import b14_core as B14

M, C94, text, with_end, read = B14.M, B14.C94, B14.text, B14.with_end, B14.read
F = C94.F                                                                   # b12_f18_core.py
HOME, MOST, TESTS = M.DATA / "t103", 900, 150                               # core-seconds: everything; games, tests and checks
M.BUDGET["t103"] = MOST
M.use("t103")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
F18, T86, F17 = M.DATA / "b12-f18", M.DATA / "t86", M.DATA / "b12-f17"
F.PLACES, F.EMPTY = C94.REAL, C94.EMPTY = 4_880, 7_200                      # F18's own numbers again; topics 89 and 94 had set them to game T's
BETS, OLD, SAVED = {"1-3": T86, "2-3": T86, "3-4": T86, "2-5": T86, "3-2": F17, "2-1": F17, "3-1": F17, "4-1": F17}, "1-4", [300, 1000]      # where a bet's plain game is; F18's game for the tests
KEPT = sorted({0, *range(100, 1001, 100), 460, 480, 960, 980})
LAMBDA = {"S-l60": 0.6, "S-l50": 0.5}
FAMILY, ARMS, PRICE = {"t103": "T", "t103-05": "T"}, {"t103": ("S-l60",), "t103-05": ("S-l50",)}, 76      # F18's parts of two runs took 72 to 75 core-seconds
SOURCES = {"T": (B14.T94 / "bin", None, ("t103_learn.py", "b14_learn.py"))}


def bin_of(family):
    return HOME / "bin" / family / "bin"


def file(bet):
    return f"thin_{bet.replace('-', '_')}"


def plain(bet):
    """The game without empty moves, and exact play in it without an ending"""
    return BETS[bet] / "games" / f"{file(bet)}.json", BETS[bet] / "exact" / file(bet)


def job(bet, arm):
    lam = LAMBDA[arm]
    return {"arm": arm, "game": text(HOME / "games" / f"{file(bet)}.json"), "exact": text(plain(bet)[1]) + ".pt", "variant": F.SETTINGS["S"], "lambda": lam, "lambda_value": lam, "seeds": [1, 2], "passes": 1000, "keep": KEPT, "save": SAVED, "extra": None, "step": None,
            "rival": None, "differs": f"F18's S with lambda {lam:g}"}


def parts(what="t103"):
    return [dict(stem=HOME / "parts" / f"thin-{b.replace('-', '_')}-{a}", job=job(b, a), price=PRICE) for b in BETS for a in ARMS[what]]


def last_file(family):
    return ".json"


def there(stem, family="T"):
    return with_end(stem, ".json").exists()
