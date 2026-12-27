"""Follow-up F23 of batch 13, "More lessons for the value": what its scripts share. Plain Python, so that both environments can import it

Plan, amendment 1 and the coordinator's order: research_topics_13/follow-ups.md in claude-scratch. The player is topic 89's A in game T (lambda 0 for credit and aim, all three remedies, 2,000 games a pass, 1,000 passes, seeds 1 and 2 side by side), and nothing
of A's own training is changed. Extra steps are added after a pass's two ordinary rounds, 64 a pass on average with either kind:
  own   after each pass four more rounds over that pass's games, 16 minibatches of 125 games
  ten   after every tenth pass four rounds over the games of the last ten passes, 160 minibatches of 125 games
AN EXTRA STEP: 0.5 x (value - aim)^2 + (0.1 / spread) x KL(play || play just before these extra rounds), both as means over the visits of the minibatch, over all own places there, empty ones too, as the trainer counts. No part for the moves' credit, no pull,
no brake. The aim is the one stored in the game's own pass. Rate and spread are those of the pass after which the rounds come. The gradient's norm is limited to 1 as in the trainer. An Adam memory of its own that goes on through the training; the player's
isn't touched. The rounds are shuffled by a generator of their own (23,000 + seed), so the one that draws the games goes on as in A.

PASS 995 is kept and its weights are saved beside topic 89's passes (amendment 2): 300 and 1,000 lie right after extra rounds of `ten`, 995 midway between two of them. The stored A has no 995.

FOLDERS in HOME (b13-f23): bin (pinned files), tests, timing-40, look/T-2_2_3-own and -ten, parts/T-BET-KIND for the eight bets with the one kind that goes on, cpu.jsonl. A part's files are topic 89's. Beside them STEM-extra.csv, a row for each time extra rounds were done: pass, seed, steps so far, and the mean KL from the play
before to the play after, weighted by visits, over the real choices (`kl_choices`) and over all visited places (`kl_places`); `kl_pass_*` the same for what the ordinary rounds of that one pass did. In .json `extra` (kind, rounds, steps); in .pt `at` has `extra`
beside each saved pass (m, v, steps of the second memory), and `first` holds the places of pass 1's games for both seeds.
"""

import sys

sys.dont_write_bytecode = True
import t89_part2_core as K

F = K.F
HOME, LOOK = F.DATA / "b13-f23", K.LOOK
F.HOME = HOME                                                               # b12_f18_learn.py takes its trainer from there
KINDS, ROUNDS, HOLD, EACH, DICE = {"own": 1, "ten": 10}, 4, 0.1, 125, 23_000      # passes between extra rounds; rounds; size of the KL in payoffs; games in a minibatch; seeds of the shuffles
KEPT, SAVED = sorted({*K.KEPT, 995}), [300, 995, 1000]
STORED = K.HOME / "look" / K.name(LOOK, "A")


def name(kind, bet=LOOK):
    return K.name(bet, kind)


def stem(kind, bet=LOOK):
    return HOME / ("look" if bet == LOOK else "parts") / name(kind, bet)


def stored(bet):
    """Topic 89's A in that bet"""
    return STORED if bet == LOOK else K.PARTS / K.name(bet, "A")


def job(kind, bet=LOOK, rounds=ROUNDS):
    return K.job(bet, "A") | {"keep": KEPT, "save": SAVED, "extra": {"kind": kind, "rounds": rounds}}
