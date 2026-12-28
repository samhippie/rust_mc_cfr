"""Follow-up F31 of batch 15, "Is it the pull or its even share that helps?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_15/follow-ups.md in claude-scratch. The reading is the coordinator's (b15_f31_recount.py). Each arm is a stored rival with one thing changed; games, seeds, schedule and kept passes stay the rival's.
  A   pull 0.1 without the even share     beside S, pull 0.1 with 5%
  B   pull 0.045 with a share of 20%      beside P, pull 0.045 with 5%
f31s  topic 98's seven high games, seeds 3 and 4, rivals t98/parts/GAME-S and -P, trainer t71/bin
f31t  thin poker, six bets, seeds 1 and 2, rivals t64/parts/thin-1_1-net-0p1 and -0p045 (1-1, 1-2, 2-4) and b11-f14/parts/thin-1_4-S and -P (1-4, 2-2, 3-3), trainer b11-f14/bin. Its three old rivals come from t64/bin, the trainer before `turned` and `brake` were added; that this one repeats them is tested
UP TO PASS 100 an arm is its rival but for rounding, as the pull goes to even play until the first copy, whatever the share.

FOLDERS in HOME (b15-f31): bin/98/bin and bin/thin/bin (the rivals' pinned trainer files as they are, and b15_f31_learn.py in both; hashes in bin/sha256.txt), tests, parts-98, parts-thin, work-20 and work-22, cpu.jsonl, GO-f31 (made by the coordinator alone), STOP.
The machine part is batch 14's (b14_core.py and b14_run.py with HOME and the lists moved here, in this process alone).
A PART'S FILES are the rival's: .f64 and .json (kept plays of the latest weights, `net`, and of the averaged ones, `avg`), .pt (`weights` and `avg` after pass 1,000, one tensor a parameter with the seed first), in thin poker -seen.i64 (visits), .csv (the trainer's readings, last). No error is worked out: .csv says nan
where one would stand, and in thin poker `off_others` is the distance from even play, not from exact play. In .json also `arm`, `rival` (its files without the ending), `differs` and `file` (the game's).
"""

import json
import sys

sys.dont_write_bytecode = True
import b14_core as K                                                        # its machine part; everything of batch 14's own is replaced below

M = K.M
HOME = M.DATA / "b15-f31"
HIGH, S98 = K.HIGH, "games:49880,avg:0.99,avg_from:200"
THIN, THICKNESS = ("1-1", "1-2", "2-4", "1-4", "2-2", "3-3"), "games:2000,avg:0.99,avg_from:200,touch:1"
T64, F14 = M.DATA / "t64", M.DATA / "b11-f14"
K.HOME, K.MOST, K.TESTS = HOME, 1_900, 400                                  # core-seconds: everything; tests and checks
M.BUDGET["b15-f31"] = K.MOST
M.use("b15-f31")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
#       rival, pull and share of the arm, what differs
ARMS = {"A": ("S", "alpha:0.1,share:0", "no even share in the pull's reference instead of 5%"), "B": ("P", "alpha:0.045,share:0.2", "an even share of 20% in the pull's reference instead of 5%")}
RIVALS = {"S": "alpha:0.1,share:0.05", "P": "alpha:0.045,share:0.05"}
text, with_end, read = K.text, K.with_end, K.read


def older(bet):
    """Is the bet one of topic 64's?"""
    return bet in THIN[:3]


def rival(what, game, arm):
    if what == "f31s":
        return K.T98 / "parts" / f"{K.file_98(*game)}-{arm}"
    b = game.replace("-", "_")
    return T64 / "parts" / f"thin-{b}-net-{dict(S='0p1', P='0p045')[arm]}" if older(game) else F14 / "parts" / f"thin-{b}-{arm}"


def file(what, game):
    """The game's file"""
    return M.DATA / "t72/games" / f"{K.file_98(*game)}.json" if what == "f31s" else (T64 if older(game) else F14) / "games" / f"thin_{game.replace('-', '_')}.json"


def stem(what, game, arm):
    return HOME / "parts-98" / f"{K.file_98(*game)}-{arm}" if what == "f31s" else HOME / "parts-thin" / f"thin-{game.replace('-', '_')}-{arm}"


def job(what, game, arm):
    of, setting, differs = ARMS[arm]
    return dict(arm=arm, file=text(file(what, game)), variant=f"{arm}={setting},{S98 if what == 'f31s' else THICKNESS}", seeds=[3, 4] if what == "f31s" else [1, 2], passes=1000, rival=text(rival(what, game, of)), differs=differs)


def price(what, game):
    """The rivals' dearest parts, core-seconds"""
    return 64 if what == "f31t" else {"K3": 37, "D3": 46}[game[0]]


def parts(what):
    return [dict(stem=stem(what, g, a), job=job(what, g, a), price=price(what, g)) for g in dict(f31s=HIGH, f31t=THIN)[what] for a in ARMS]


def ends(family):
    """A part's files; the last one marks it as finished"""
    return [".f64", ".json", ".pt", *(["-seen.i64"] if family == "thin" else []), ".csv"]


K.parts, K.FAMILY, K.ARMS = parts, {"f31t": "thin", "f31s": "98"}, {"f31t": tuple(ARMS), "f31s": tuple(ARMS)}
K.SOURCES = {"98": (M.DATA / "t71/bin", ("t29_learn.py", "t45_learn.py", "t69_learn.py"), ("b15_f31_learn.py",)), "thin": (F14 / "bin", None, ("b15_f31_learn.py",))}
