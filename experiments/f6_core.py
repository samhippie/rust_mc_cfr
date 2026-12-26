"""Follow-up F6, "Does the step scale protect the table?": what its scripts share. Plain Python, so that both environments can import it

Plan, amendments 1 to 7, the table of readings and points 8 to 12: research_topics_8/follow-ups.md in claude-scratch (as of 2026-12-26, 04:42).

THE QUESTION. A table loses no good move at the bot's setting, a network does. But Adam gives each entry of the table a step scale of its own, which makes up for the fading push on a rare move. Does a table lose good moves, too, if all its
chances share one scale? Topic 69's table (kind:table and the bot's settings), its games, its trainer (t69/bin, frozen), its counts (t69_core.py) and its scorer (t69_score.py).

ARMS (seeds 1 and 2 side by side, 1,000 passes, policies after every 100th)
  common-R   the table with scale:common at rate R: Adam's second moment is the mean over all legal chances of all places. The table of values keeps a scale for each place
  each-R     the control: scale:each at the rate chosen. Only if the common scale holds
  a, ta      topic 69's network and plain table, stored: results/t69-scores.csv, t69/parts
RATE (amendment 2). 0.01, 0.0333333 and 0.1 on 68386; the lowest OPEN error at pass 1,000 (last weights, mean of two seeds) decides. At an edge one more rate outwards, at most two. The lines are read on the five fresh games alone.
  Only the MOVES get this rate (point 11). The trainer has one rate for moves and values; with VALUES = ",value:table" (f6_learn.py) the values keep the plain table's 0.003333, in the arm and in the control. At scale:each and the
  plain rate this repeats topic 69's stored table bit for bit.
gone at pass 1,000 (amendment 3): legal moves under 0.1% at places with 10 visits or more, mean of the ten runs; t69_score.py's column `gone`.

Core-seconds of both follow-ups count together: at most 0.4 core-hours, a forecast above 0.3 goes back to the coordinator. HOME/stop ends the driver before its next piece, and so do the quiet times of quiet_6v6.py.
"""

import json
import os
import sys

sys.dont_write_bytecode = True
os.environ["T69_CORE"] = "20"
import t69_core as K

P, C = K.P, K.C
HOME, F7, MOST, AIM = C.DATA / "f6", C.DATA / "f7", 0.4 * 3600, 0.3 * 3600
PARTS, AGAIN, SCORES, TESTS = (HOME / x for x in ("parts", "again", "scores", "tests"))
ALL, VERDICTS, PAGE, VISITS = (C.RESULTS / x for x in ("f6-scores.csv", "f6-verdicts.json", "f6-tables.md", "f6-by-visits.csv"))
RATES = ("0.001", "0.00333333", "0.01", "0.0333333", "0.1", "0.316", "1.0")
FIRST = RATES[2:5]
VALUES = ",value:table"
for m in (P, C):                                                            # their functions look these up when they are called; K.HOME stays topic 69's (games, trainer, stored parts)
    m.HOME, m.MOST = HOME, MOST
for kind in ("common", "each"):
    K.ARMS |= {f"{kind}-{r}": f"kind:table,scale:{kind},rate:{r}{VALUES},{K.BOT}" for r in RATES}
_own = K.spent


def spent():
    """Core-seconds of both follow-ups"""
    f = F7 / "cpu.jsonl"
    return (_own() if (HOME / "cpu").exists() else 0.0) + (sum(json.loads(x)["cpu"] for x in f.read_text().splitlines()) if f.exists() else 0.0)


K.spent, K.MOST = spent, MOST


def chosen():
    """The rate as text, or None before it is chosen"""
    f = HOME / "rate.json"
    return json.loads(f.read_text())["rate"] if f.exists() else None
