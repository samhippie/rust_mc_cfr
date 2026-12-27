"""Topic 92, "Which build of a value guesses right where play hardly goes?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_13/92-which-value-guesses-right.md in claude-scratch. Games and players are follow-up F18's (b12-f18), only read. A player stands still (its latest weights after pass 1,000); a value learns from its games, aim = the
game's real result for the seat, at every own place of the game, the empty ones too, as the trainer counts them.

PLAYERS: 24, not 12: six bets x arms S-l0 and KS-l0 x seeds 1 and 2. Name thin-1_1-S-s1.        VALUES: 7 a player, so 84 for seed 1 alone and 168 in all. Name thin-1_1-S-s1-apart.
BUILDS
  on      the player's network with its weights, the value's loss alone
  held    the same plus size x KL(moves' output || still play) over the visited places. size = 0.1 / spread, against 0.5 x the squared error, as in the trainer with pull 0.1. spread: the mean of the trainer's own column `spread` over its readings after
          pass 900 (15 of them), of this player. A fixed number for the whole teaching
  apart   a network of its own, same shape (four outputs, of which only the value is taught) and inputs, fresh start
  odd     as apart, 5% of the real moves random (even over the legal ones), both seats. See ODD
  facts   as apart, two more inputs: pair with the public card (0 or 1), chance to beat an even hand of the foe (ties half; both 0 before the public card)
  wide    as apart, 256 units a layer
  both    as apart, told the foe's card the way the own card is told: 20 noughts and ones and the rank / 19. Learns from the foe's real card of each game. Its guess at a place: mean over the 20 cards by their exact chance given the still play

ODD. Topic 81 takes a lesson only if no random move came after it, and lets it count 1/0.95 for each such move. That is right for a state, where all hands are known. A place hides the foe's card, and a random move of the FOE BEFORE the place shifts what
card he has there. So here a lesson of a seat counts only if none of the foe's moves in the whole game was random, nor an own one at or after the place; own ones before it may be, they are what brings the seat to rare places. It counts
1/0.95 for each move that had to be the player's own. Forced moves (the empty places) are never random. t92_tests.py `odd` has the exact sums of both ways.

FOLDERS in HOME (t92): bin (pinned files, sha256.txt), packs (what the torch side reads), truth, own, fresh, values, tests, rate.json, price.json, cpu.jsonl. Formats: README.txt there, written by t92_runs.py
"""

import csv
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import t71_core as M

MOST, TURN = 2_160, 100                                                     # core-seconds, everything counted; seconds the lock is held at a time, about
M.BUDGET["t92"], M.CORE, M.LOCK = MOST, 22, M.DATA / "lock22"
M.use("t92")
DATA, HOME = M.DATA, M.HOME
F18 = DATA / "b12-f18"
assert HOME == DATA / "t92" and M.LOCK.name == "lock22" and M.CORE == 22

BETS, ARMS, SEEDS = ("1-1", "1-2", "2-4", "1-4", "3-3", "2-2"), ("S", "KS"), (1, 2)
PLACES, REAL, MOVES, CARDS, INPUTS = 12_080, 4_880, 3, 20, 57
BUILDS = ("on", "held", "apart", "odd", "facts", "wide", "both")
PASSES, GAMES, MINIBATCHES, ROUNDS, FROM = 400, 2_000, 16, 2, 80            # FROM: the pass after which the average begins: a fifth of all, as in the trainer (200 of 1,000) and in topic 81 (40 of 200)
FRESH, PULL, ODD, RATES = 200_000, 0.1, 0.05, (0.003, 0.01)

PLAYERS = [dict(name=f"thin-{b.replace('-', '_')}-{a}-s{s}", bet=b, arm=a, seed=s) for s in SEEDS for b in BETS for a in ARMS]      # the order of the runs
for _i, _p in enumerate(PLAYERS):                                           # seeds of the draws and starts
    _p.update(lessons=920_000 + _i, odd=921_000 + _i, start=922_000 + _i, fresh=923_000 + _i, choice=924_000 + _i)


def player(name):
    return next(p for p in PLAYERS if p["name"] == name)


def game(bet):
    return F18 / "games" / f"thin_{bet.replace('-', '_')}.json"


def stored(p):
    return F18 / "parts" / f"thin-{p['bet'].replace('-', '_')}-{p['arm']}-l0"


def spread(p):
    """Mean of the trainer's readings after pass 900"""
    with open(f"{stored(p)}.csv", encoding="utf-8", newline="") as f:
        x = [float(r["spread"]) for r in csv.DictReader(f) if int(r["seed"]) == p["seed"] and int(r["t"]) > 900]
    assert len(x) == 15
    return sum(x) / len(x)


def settings(p, build, rate, **other):
    """Everything a teaching consists of"""
    own = build in ("on", "held")
    o = dict(player=p["name"], build=build, rate=rate, end=0.1, passes=PASSES, games=GAMES, minibatches=MINIBATCHES, rounds=ROUNDS, value=0.5, kl=PULL / spread(p) if build == "held" else 0.0, norm=1.0, avg=0.99, avg_from=FROM,
             width=256 if build == "wide" else 64, inputs=INPUTS + dict(facts=2, both=CARDS + 1).get(build, 0), begin="player" if own else p["start"], draws=p["odd"] if build == "odd" else p["lessons"], odd=ODD if build == "odd" else 0.0)
    assert set(other) <= set(o)
    return o | other


# ---------------------------------------------------------------- files


def pack(path, **arrays):
    """numpy arrays for PyTorch's environment, which has none: a header, then plain doubles or whole numbers one after the other"""
    import numpy as np
    where, body, at = {}, [], 0
    for k, x in arrays.items():
        x = np.asarray(x)
        x = np.ascontiguousarray(x, "<i8" if x.dtype.kind in "bi" else "<f8")
        where[k] = (x.dtype.kind, x.shape, at)
        body.append(x.tobytes())
        at += len(body[-1])
    head = json.dumps(where).encode()
    head += b" " * (-len(head) % 8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(len(head).to_bytes(8, "little") + head + b"".join(body))
    os.replace(tmp, path)


def opened(path):
    """-> {name: (type, shape, first byte)}, the bytes"""
    b = Path(path).read_bytes()
    n = int.from_bytes(b[:8], "little")
    return json.loads(b[8:8 + n]), memoryview(b)[8 + n:]


def rows(stem):
    """FILE.json's `rows` and FILE.f64 -> {row: numpy array of doubles}, for the numpy side"""
    import numpy as np
    h = json.loads(Path(f"{stem}.json").read_text())
    return h, dict(zip(h["rows"], np.fromfile(f"{stem}.f64", "<f8").reshape(len(h["rows"]), -1)))
