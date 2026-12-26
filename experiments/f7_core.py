"""Follow-up F7, "Networks in the game that a table solves": topic 67's core (t67_core.py) with a home of its own. Import it before any other t67 file

Plan, amendments 5 to 7, the table of readings and points 8 and 9: research_topics_8/follow-ups.md in claude-scratch (as of 2026-12-26, 04:34); lines and game: 67-smallest-games-that-fail.md there.
Core-seconds of F6 and F7 count together (f6_core.py), F7's own are in HOME/cpu.jsonl. HOME/STOP ends a run, and so do the quiet times of quiet_6v6.py."""

import sys

sys.dont_write_bytecode = True
import f6_core as F
import t67_core as C

C.HOME, C.MOST, C.spent = F.F7, F.MOST, F.spent                             # its functions look these up when they are called; t67_games, t67_learn, t67_verdict and t67_recount take HOME from here
OLD = C.DATA / "t67"
