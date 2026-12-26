"""Follow-up F3 of batch 7, "Which attacker finds the faults of a network that stands still?": what its scripts share. Plain Python on top of topic 61's t61_core.py (clock, lock, processor, meter), with a
folder of its own. Plan and amendments: research_topics_7/follow-ups.md in claude-scratch"""

import os
import sys

sys.dont_write_bytecode = True
import t61_core as C

T61 = C.HOME                                                                # topic 61's data: the games, exact play and stored runs. Only read
C.HOME = HOME = C.DATA / "f3"                                               # the meter and the count of what is spent look here
C.MOST = MOST = 1.0 * 3600                                                  # core-seconds: stop and tell the lab
TARGETS, PARTS, SCORES, AGAIN = (HOME / x for x in ("targets", "parts", "scores", "again"))
ARMS = {"copy": ("target", 0.0), "copy+odd": ("target", 0.2), "fresh": ("new", 0.0), "fresh+odd": ("new", 0.2), "early": ("early", 0.0)}            # starts as; even play
KEPT, PASSES, GAMES, SEEDS = (10, 25, 50, 100, 200), 200, 6235, (1, 2)      # GAMES: on each seat
A = "a=alpha:0.045,share:0.05,games:49880,avg:0.99,avg_from:200"            # topic 61's arm a
STARTS, PAIRS = HOME / "starts", ("3,4", "5,6")                              # amendment 16: two more starts of `fresh`; the first of a pair is for target 1, the second for target 2


def settings(even):
    """The attacker's settings in topic 61's words. `foe` only switches it on: here every game is one against the target"""
    return f"foe=games:49880,foe:0.25,foe_even:{even:g},foe_rate:0.0003,foe_rounds:4,foe_ent:0.003,foe_every:200"
