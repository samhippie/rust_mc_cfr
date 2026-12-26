"""Follow-up F12 of batch 10, "What in topic 76's cure does the work: the floor, or the turns?": what its scripts share            (both environments)

Plan and amendments 11 to 15: research_topics_10/follow-ups.md in claude-scratch. Topic 76's arm V, its twelve games, rate 0.01 and 1,000 passes, two seeds, with one thing changed at a time:
  V-nofloor   the floor under the play that goes into the aim is 1e-12 instead of 1e-4, only so that the logs exist
  V-once      both seats' aims come from the same play, instead of seat 2's from seat 1's aim
Two cells run first: V-nofloor on the six card games and V-once on the six Goofspiels. The other two run only if one of these comes out against amendment 15's row.
Policies go to F:/claude-hdd-scratch/rust_mc_cfr-lab/b10-f12/parts, named GAME-ARM-RATE as in t76/parts, whose files are only read. (The folder f12 beside it belongs to an older F12, as does f12_endgames.py here.)
"""

import json
import sys

sys.dont_write_bytecode = True
import t71_core as C
import t76_run as R

C.CORE, C.LOCK = 20, C.DATA / "lock20"
C.BUDGET["b10-f12"] = 0.45 * 3600
C.use("b10-f12")
T76 = C.DATA / "t76"
SETTINGS = {"V": (1e-4, True), "V-nofloor": (1e-12, True), "V-once": (1e-4, False)}      # floor, in turn
FIRST = {"cards": "V-nofloor", "goofspiel": "V-once"}                       # the two cells that are still open
RATE, SEEDS, READ = 0.01, (1, 2), (800, 900, 1000)
BEST_P = {"goofspiel": 0.01, "cards": 0.001}                                # PPO's best rate; on cards the only one that has run on these games (amendment 13)


def games(family):
    return [R.SIGNAL.format(s) for s in R.CARDS] if family == "cards" else json.loads((T76 / "games.json").read_text())["games"]


def file(game):
    return next(p for p in (C.DATA / folder / "games" / f"{C.file_of(game)}.json" for folder in ("t69", "t72", "t76")) if p.exists())


def part(game, arm, folder="parts"):
    """V's stored runs are topic 76's"""
    return (T76 / "parts" if arm == "V" and folder == "parts" else C.HOME / folder) / f"{C.file_of(game)}-{arm}-{RATE:g}"


def family_of(game):
    return "cards" if game.startswith("signal") else "goofspiel"
