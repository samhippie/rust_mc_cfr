"""Topic 96, "Its own tries, or its neighbours?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendments: research_topics_14/96-own-tries-or-neighbours.md in claude-scratch. Games are topic 64's thin poker (t64_core.py, t64_games.py, used with HOME and BIN moved to t96), the recipe is follow-up F14's arm S with credit by results
(lambda 0.95), a constant rate and only the latest weights.

FEES. Every raise on the way of an end changes the raiser's payoff, and the other seat's by the opposite, in the old units (the old game's range is 2) and never rescaled: a fee of 0.2 is taken, a gift of 0.1 given.
  fee        every raise pays the fee                                        phase 1
  all        every raise earns the gift                                      phase 2
  scattered  raises at the places of the tenth earn the gift, others pay     phase 2
THE TENTH: places with a raise where SHA-256 of "t96 B i" (B the bet with a hyphen, i the place's number), the whole digest as one number, divides by ten. THE HALF WITH TRIES: those of them where the digest of "t96 try B i" is even.

ARMS: see ARMS. Phase 1 is trained once and shared. FORCED TRIES: t96_trainer.py.

FOLDERS in HOME: bin (pinned files), plain, games, tests, parts, cpu.jsonl, tested.json, gates.json. Files of a part: t96_learn.py.
"""

import hashlib
import sys

sys.dont_write_bytecode = True
import t64_core as C

OLDER = C.DATA / "t64"
HOME = C.DATA / "t96"
C.HOME, C.BIN = HOME, HOME / "bin"                                          # every path t64_core.py and t64_games.py make from here on lies in HOME
OLD, FRESH = "1-2", ("1-5", "2-6", "3-5", "4-2", "4-3", "5-2")
RANKS, PLACES, MOVES, RAISE = 20, 4_880, 3, 2
FEE, GIFT, SEEDS, PASSES, KEPT = 0.2, 0.1, (1, 2), 300, tuple(range(0, 301, 50))
KINDS = ("fee", "all", "scattered")
NET, NONE, TABLE = ("x=" + x + "alpha:0.1,share:" + s + ",games:2000,end:1,touch:1" for x, s in (("", "0.05"), ("", "0"), ("kind:table,", "0.05")))
ARMS = {"One": (NET, "fee", None, None), "One-0": (NONE, "fee", None, None), "One-T": (TABLE, "fee", None, None),      # settings, game, phase 1's arm, chance of a forced try
        "All": (NET, "all", "One", None), "Scattered": (NET, "scattered", "One", None), "Tries": (NET, "scattered", "One", 0.02), "Tries-20": (NET, "scattered", "One", 0.2),
        "All-0": (NONE, "all", "One-0", None), "Scattered-0": (NONE, "scattered", "One-0", None), "All-T": (TABLE, "all", "One-T", None), "Scattered-T": (TABLE, "scattered", "One-T", None)}


def _(bet):
    return bet.replace("-", "_")


def tag(fee):
    return "f" + f"{fee:g}".replace(".", "p")


def plain(bet):
    return HOME / "games" / f"thin_{_(bet)}.json"


def game(bet, kind, fee=FEE):
    return HOME / "games" / f"thin_{_(bet)}-{tag(fee)}-{kind}.json"


def marks(bet):
    return HOME / "games" / f"thin_{_(bet)}-marks.json"


def name(bet, arm, fee=FEE):
    return f"thin-{_(bet)}-{tag(fee)}-{arm}"


def number(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def tenth(bet, raises):
    return [i for i in raises if number(f"t96 {bet} {i}") % 10 == 0]


def tried(bet, places):
    return [i for i in places if number(f"t96 try {bet} {i}") % 2 == 0]


def job(bet, arm, fee=FEE, folder="parts"):
    variant, kind, start, chance = ARMS[arm]
    at = lambda p: str(p).replace("\\", "/")                                # noqa: E731
    return dict(arm=arm, game=at(game(bet, kind, fee)), marks=at(marks(bet)), variant=variant + (f",tries:{chance}" if chance is not None else ""), forced=chance is not None, seeds=list(SEEDS), passes=PASSES, keep=list(KEPT),
                start=at(HOME / folder / name(bet, start, fee)) if start else None)
