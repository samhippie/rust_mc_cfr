"""Topic 94, "Does better credit still pay under a battle's luck?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendments: research_topics_14/94-does-better-credit-pay-under-luck.md in claude-scratch. Game T is topic 89's (t89_part2_games.py), the way to train topic 89's and follow-up F23's (t89_part2_learn.py, b13_f23_learn.py), the trainer F23's with t94_trainer.py's few lines more.

THE COIN: whenever a hand goes on to the next round, one seat wins 0.6 from the other at random (payoffs from -1 to 1). It is paid at the empty places, where each seat has one move: both seats have as many of them in a hand (0, 1 or 2), and the j-th of seat 0 and the j-th of
seat 1 hold the same toss, +c and -c. In the credit's recursion it is a reward at that step: a = coin + later - v + LAMBDA x after. So at lambda 0 no choice's credit holds it, only the value's aim at the empty place. The game file, exact play and the error measured know nothing of it.
Every run has a generator for it (94,000 + seed), 2 signs a game and pass, drawn in every arm, used or not, with a coin of 0, too.
ROUNDS: R makes six ordinary rounds a pass instead of two. The shuffles of rounds 3 to 6 have a generator of their own (24,000 + seed), so the one that draws the games goes on as with two. Play, spread, credit and aims stay the pass's own; the fall of the rate counts passes.
ARMS (1,000 passes, 2,000 games a pass, new weights, seeds 1 and 2 side by side, clip 0.2, rate 0.001 falling to a tenth, a copy every 100 passes, share 5%; one lambda for the moves' credit and the value's aim):
  L0 0    L60 0.6    L75 0.75    L95 0.95    V 0, with F23's `ten` (four rounds for the value over ten passes' games, own memory, KL 0.1)    R 0, six rounds    L0-n 0 and L95-n 0.95 without a coin
THE PULL is one for the whole topic, 0.1 (topic 95's `base`) or 0.045 (topic 89's P). Timing and look are at 0.1; the fresh bets take what HOME/PULL says.

FOLDERS in HOME (t94): bin (pinned files), tests, timing-40, look (T-2_2_3-L0, -L75, -V), plain, games, exact (the fresh bets), parts (T-BET-ARM), cpu.jsonl. A part's files:
  .f64, .json     kept policies (places x 3, doubles) and their `index` [who, seed, pass]: `net` at 0, 100, ..., 1000, 280, 290, 960, 980, 995, `avg` at those from 200 on. In the .json `file`, `settings` (with `alpha`, `coin`, `rounds`), `lambda`, `lambda_value`, `arm`, `pull`, `coin`,
                  `extra` (V alone: kind, rounds, steps), `states` (hashes of the three generators' states at the saved passes). It is written last: a .json with `arm` marks a finished part
  -seen.i64       kept passes x seeds x places: visits so far           .csv    the trainer's readings
  .pt             `weights`, `avg` after the last pass; `at` {300, 995, 1000: weights, avg, m, v, steps, V also `extra`: m, v, steps of the second memory}; `first`: places and tosses of pass 1's games by run
  -extra.csv      V alone, F23's: a row for each time extra rounds were done
"""

import json
import sys

sys.dont_write_bytecode = True
import b13_f23_core as E                                                    # moves the HOME of b12_f18_core.py, so ours has to come after it

K, F = E.K, E.F
TOPIC, HOME = "t94", F.DATA / "t94"
E.HOME = F.HOME = HOME                                                      # b12_f18_learn.py takes its trainer from HOME/bin, and b13_f23_learn.py makes sure of it
LOOK, USED = K.LOOK, (K.LOOK, *K.ORDER)                                     # topic 89's nine: their files are used where they lie
FRESH, SPARE = ("1-1-3", "1-2-3", "1-3-2", "2-1-1", "2-1-3", "2-2-1", "1-1-4", "1-3-4"), ("2-3-2", "3-1-1")
KEPT, SAVED, PASSES, SEEDS = E.KEPT, E.SAVED, K.PASSES, [1, 2]
SIZE, REAL, EMPTY = 0.6, F.PLACES, F.EMPTY                                  # the coin; places 0 to 4,819 are choices, 4,820 to 5,299 the empty ones
TOSSES, LATER = 94_000, 24_000                                              # t94_trainer.py has the same two numbers
RECIPES = {0.1: F.SETTINGS["S"], 0.045: K.P}
TEN = {"kind": "ten", "rounds": E.ROUNDS}
#               lambda, coin, rounds, extra rounds
ARMS = {"L0": (0.0, SIZE, 2, None), "L60": (0.6, SIZE, 2, None), "L75": (0.75, SIZE, 2, None), "L95": (0.95, SIZE, 2, None), "V": (0.0, SIZE, 2, TEN), "R": (0.0, SIZE, 6, None), "L0-n": (0.0, 0.0, 2, None), "L95-n": (0.95, 0.0, 2, None)}
LOOKED = ("L0", "L75", "V")
file, name, lab_name = K.file, K.name, K.lab_name


def text(path):
    return str(path).replace("\\", "/")


def top(bet):
    """Where a bet's game and exact play are"""
    assert bet in (*USED, *FRESH, *SPARE)
    return K.F.DATA / "t89/part2" if bet in USED else HOME


def game(bet):
    return top(bet) / "games" / f"{file(bet)}.json"


def exact(bet):
    """Without the empty moves; b12_f18_learn.py adds them"""
    return top(bet) / "exact" / f"{file(bet)}.pt"


def stem(bet, arm):
    return HOME / ("look" if bet == LOOK else "parts") / name(bet, arm)


def bets():
    """The eight that count, once `games` has looked at them"""
    return json.loads((HOME / "chosen.json").read_text())["bets"]


def variant(arm, pull):
    _, coin, rounds, _ = ARMS[arm]
    return RECIPES[pull] + (f",coin:{coin:g}" if coin else "") + (f",rounds:{rounds}" if rounds != 2 else "")


def job(bet, arm, pull):
    lam, _, _, extra = ARMS[arm]
    return {"arm": arm, "game": text(game(bet)), "exact": text(exact(bet)), "variant": variant(arm, pull), "lambda": lam, "lambda_value": lam, "seeds": SEEDS, "passes": PASSES, "keep": KEPT, "save": SAVED, "extra": extra}
