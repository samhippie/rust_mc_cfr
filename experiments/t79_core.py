"""Topic 79, "Calm, or a way back?": games, arms and places of files that its scripts share            (plain Python, both environments)

Plan, the lab's amendments and the answers: research_topics_11/79-calm-or-a-way-back.md in claude-scratch. The machine part (idle priority, one logical processor, its lock file, the count of core-seconds in HOME/cpu.jsonl) is t71_core.py's.

ARMS, everything else as in topics 61, 69 and 72 (pull 0.045, share 0.05, 49,880 games a pass, 1,000 passes, rate 0.001 falling to a tenth, copies every 100 passes, averaged weights from pass 200):
  P         PPO
  S1, S2    pull 0.1 and 0.25; `S` is S1 in cards and S2 in dice: the one of the gate and of the tables
  F-SIZE    PPO and the turned pull, SIZE x KL(reference || policy), inside PPO's fraction as the usual pull
  B-RATE-W  no clip but a brake, W x KL(policy || play at the pass's start), inside the fraction; and a value network of its own (64-64-1). The gradient limit holds for each of the two networks alone
  W-SIZE    PPO and SIZE x arm M's loss of topic 76 on a tenth of the decisions, every move of which is tried once from the game's true state. Stands outside the fraction and the gradient limit
  X-SIZE    W* of the plan: as W with the same decisions, but with exact worths
A name with `t` in front (tP, tS1, tF-0.045) is the same as a table, rate 0.003333.

FOLDERS in HOME: bin (pinned files), trees (the games' true states, for W), games (fresh games), tests, tries, gates, parts. A part is GAME-ARM.f64 with .json, .pt, .moved.csv and .csv, written last.
"""

import os
import re
import sys
import time

sys.dont_write_bytecode = True
import t71_core as C

C.BUDGET["t79"] = 3.0 * 3600                                               # the coordinator's word of 2026-12-26, 19:41: F and the second stronger pull stay
C.use("t79")
HOME, DATA, BIN = C.HOME, C.DATA, C.HOME / "bin"
PARTS, TRIES, GATES, TESTS, TREES = (HOME / x for x in ("parts", "tries", "gates", "tests", "trees"))
SIGNAL = "signal:seed={}:ranks=5:cap=3:suits=1:rounds=2:independent=0"
DICE = "liars-dice:4+skew:0.5:{0}+noise:0.02:{0}"
USED = {"cards": SIGNAL.format(68386), "dice": DICE.format(66294)}          # the tries and B's gate
GATE = {"dice": [DICE.format(s) for s in (33221, 37692, 39663, 44630)], "cards": [SIGNAL.format(s) for s in (25566, 38385, 63022, 83384)]}      # F's gate: the first four by number of t72's and t69's without the two above
STRONG = {"cards": "S1", "dice": "S2"}                                      # `S`: the stronger pull of the gate and of the tables. The main part's networks have both in both families (amendment 14)
SEEDS, PASSES = (1, 2), 1000
CHOSEN = HOME / "chosen.csv"                                                # every seed looked at for the main part, by t79_games.py


def family_of(game):
    return "cards" if game.startswith("signal") else "dice"


def fresh(family=None):
    """The main part's games in their order"""
    return [r["game"] for r in C.rows_of(CHOSEN) if r["dropped"] == "" and family in (None, r["family"])]


def file(game):
    """The learner's file, wherever it was made"""
    name = f"{C.file_of(game)}.json"
    return next(p for p in (DATA / x / "games" / name for x in ("t69", "t72", "t61", "t79")) if p.exists())


def tree(game):
    return TREES / f"{C.file_of(game)}.json"


def named(arm, family):
    """`S`, `tS` -> the arm's own name in this family"""
    table, x = arm.startswith("t"), arm.removeprefix("t")
    return ("t" if table else "") + {"S": STRONG[family]}.get(x, x)


def setting(arm):
    """An arm's name -> the trainer's text"""
    name, *x = arm.removeprefix("t").split("-")
    text = {"P": "", "S1": "alpha:0.1", "S2": "alpha:0.25", "F": "turned:{}", "B": "rate:{},brake:{}", "W": "tries:{}", "X": "tries:{},exact:1"}[name].format(*x)
    return ",".join(filter(None, ["table:1" if arm.startswith("t") else "", text]))


def pull_of(arm):
    return {"S1": 0.1, "S2": 0.25}.get(arm.removeprefix("t"), 0.045)


def stem(folder, game, arm):
    return folder / f"{C.file_of(game)}-{arm}"


def there(s):
    return s.with_name(s.name + ".csv").exists()                            # written last


def stored(game, arm):
    """The run of an earlier topic with the same setting, or None"""
    seed = re.search(r"\d{5}", game)[0]
    if family_of(game) == "cards":
        options = {"P": ("t69/parts/{}-a", "t61/parts/{}-a"), "S1": ("t61/parts/{}-b",), "tP": ("t69/parts/{}-ta", "t61/parts/{}-ta"), "tS1": ("t61/parts/{}-tb",), "P0": ("t69/parts/{}-exact",)}
        found = [DATA / x.format(seed) for x in options.get(arm, ())]
    else:
        n = C.file_of(game)
        found = [DATA / {"P": f"t72/parts/{n}-net", "tP": f"t72/parts/{n}-table", "S2": f"f8/parts/{n}-S-net", "tS2": f"f8/parts/{n}-S-table"}[arm]] if arm in ("P", "tP", "S2", "tS2") else []
    return next((s for s in found if there(s)), None)


def begin(what):
    """Every computing script's first call"""
    C.CORE = 22                                                             # topic 83's helper works on 20
    C.LOCK = DATA / f"lock{C.CORE}"
    os.environ["T51_CORE"] = str(C.CORE)
    C.begin(what)
    print(f"{time.strftime('%H:%M:%S')} {what}, logical processor {C.CORE}; {C.spent():.0f} core-seconds of {C.MOST:.0f} so far", flush=True)
