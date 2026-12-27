"""Topic 95, "What sets the highest rate a network bears?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendments: research_topics_14/95-what-sets-the-highest-rate.md in claude-scratch. Game T is topic 89's (t89_part2_games.py), credit and the value's aim have lambda 0, the trainer is topic 84's with t95_trainer.py's few lines more.
SETTINGS, all with the stronger pull alone (S): pull 0.1, clip 0.2, share 5%, a copy every 100 passes, rate falling to a tenth over 1,000 passes, seeds 1 and 2
  base  width 64, rate 0.001, 2,000 games a pass, 16 minibatches of 125, two rounds: 32 steps
  wide  width 256, rate 0.00025, else as base
  calm  8,000 games a pass, 16 minibatches of 500: 32 steps         few  500 games a pass, 4 minibatches of 125: 8 steps         both start from base's players
PHASES
  players    base and wide, new weights, passes 1 to 300 of the 1,000: seeds 1 and 2 side by side, and their whole state after pass 300
  branches   from that state passes 301 to 320 at 1, 2, 4, 8, 16, 32 times the setting's own rate in pass 301, calm at 64 and 128 times as well, held; twelve runs side by side, calm sixteen (1x seed 1, 1x seed 2, 2x seed 1 ...), each with its own copies of everything and one rate for policy and value
  long       base, seed 1, passes 301 to 1,000 with the usual fall: times BORDER / 2 over the usual rate in pass 301 (half), times 1 (own), times BORDER x 2 over it (twice); three runs side by side, a copy every 100 passes

FOLDERS in HOME (t95): bin (pinned files), tests, games, players, branches, long, and look with the same four for 2-2-3; cpu.jsonl. Files:
  players/T-2_2_4-base     .f64 and .json as a part's: [who, seed, t], net at 0, 100, 200, 300 and avg at 200, 300; .pt the state; .csv game,setting,seed,who,t,error,even
  branches/T-2_2_4-calm    .f64 [12 or 16 runs, passes 300 to 320, places, 3], -first.f64 [the same runs, passes 301 to 320, places, 3] after the first step of a pass; .json; .csv a row for each run and pass
  long/T-2_2_4-half        .f64 and .json as a part's: net and avg at 300, 960, 980, 1000; .csv game,setting,seed,who,t,rate,error
A .csv is written last and marks a finished part. Counts in it: t95_learn.py.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
TOPIC, DATA = "t95", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, T89, MOST = DATA / TOPIC, DATA / "t89/part2", 2_160                    # core-seconds: 0.6 core-hours, tests included
LOOK, BETS, SPARE = "2-2-3", ("2-2-4", "2-3-3", "1-4-4", "2-4-4"), ("3-1-2", "3-2-2")
S = "net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1"      # letter by letter F18's S
VARIANTS = {"base": S, "wide": S + ",width:256,rate:0.00025", "calm": S.replace("games:2000", "games:8000"), "few": S.replace("games:2000", "games:500") + ",batches:4"}
PLAYERS, PLAYER_OF = ("base", "wide"), {"base": "base", "wide": "wide", "calm": "base", "few": "base"}
SEEDS, SCHEDULE, START, END = [1, 2], 1000, 300, 320
MULTIPLES = {k: [1, 2, 4, 8, 16, 32] + ([64, 128] if k == "calm" else []) for k in VARIANTS}
PAD, PAD_HIGH = {"base": 768, "wide": 768, "calm": 1536, "few": 768}, 2560   # places a minibatch is filled up to in branches and long check, so that runs side by side don't change each other's rounding (and by it, some passes on, the games drawn); 580 and 1,337 were the most on 2-2-3 up to 32 times. Calm's runs at 64 and 128 times are a group
# of their own at PAD_HIGH: they visit more. A group with a longer minibatch starts again from pass 300 at half as much more; a run's "pad" in the .json says at which length it was made
KEPT, KEPT_AVG, LONG = [0, 100, 200, 300], [200, 300], [300, 960, 980, 1000]
LONGS = {"half": 0.5, "own": None, "twice": 2.0}                            # times the border


def file(bet):
    return f"T_{bet.replace('-', '_')}"


def top(bet):
    return HOME / "look" if bet == LOOK else HOME


def game(bet):
    return top(bet) / "games" / f"{file(bet)}.json"


def stem(phase, bet, setting):
    return top(bet) / phase / f"T-{bet.replace('-', '_')}-{setting}"


def usual(setting, t):
    """The rate the trainer has in pass t of the schedule"""
    rate = 0.00025 if setting == "wide" else 0.001
    return rate * (1 - (1 - 0.1) * (t - 1) / (SCHEDULE - 1))


def text(path):
    return str(path).replace("\\", "/")


def job(phase, bet, setting, border=None):
    j = {"phase": phase, "bet": bet, "setting": setting, "game": text(game(bet)), "variant": VARIANTS[setting if phase != "long" else "base"], "lambda": 0.0, "seeds": SEEDS if phase != "long" else [1]}
    if phase == "players":
        return j | {"passes": START, "pad": None}
    j |= {"state": text(stem("players", bet, PLAYER_OF[setting] if phase == "branches" else "base")) + ".pt", "pad": PAD[setting if phase == "branches" else "base"]}
    return j | ({"passes": END, "groups": [[[k for k in MULTIPLES[setting] if k <= 32], PAD[setting]], *([[[64, 128], PAD_HIGH]] if setting == "calm" else [])]} if phase == "branches" else {"passes": SCHEDULE, "border": border})
