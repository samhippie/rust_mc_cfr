"""Topic 100, "Why do extra lessons for the value help?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_15/100-why-do-lessons-help.md in claude-scratch. The reading is the coordinator's (t100_recount.py). Every arm is topic 94's L75 (game T, lambda 0.75, coin 0.6, pull 0.1, seeds 1 and 2 side by side) with one or two things changed.

ARMS                 credit   beside the two ordinary rounds
  L75                own      nothing. Stored for eight bets (t94/parts), new for the four fresh ones
  V75                own      topic 94's lessons: after every tenth pass four rounds over these passes' games, value's loss and a hold on the moves. Stored as L75-V (b14/parts-T), new for the fresh bets
  X                  exact    nothing
  XV                 exact    V75's lessons
  V1                 own      the first of V75's four rounds. The shuffles of the other three are drawn and thrown away, so that every lesson has the shuffle of V75's first round, not only the one after pass 10
  R75                own      four more ordinary rounds in every pass (topic 94's `rounds`)
EXACT CREDIT: the credit's recursion is topic 94's, a = coin + next - here + 0.75 x a of the next own place, but `next` and `here` are the places' exact worths: what the play of both seats at the start of the pass brings from there on, over all hidden cards, for the seat that moves there,
payoffs from -1 to 1. The coin is in no worth: a toss still to come has a mean of 0, one already paid isn't part of what comes. It is paid as ever at its empty place and so reaches the credit of the choices before it, times 0.75 a step. The value's aims (ordinary rounds and lessons) come from the
player's own guesses as in L75. The spread that divides gain, pull and the lessons' hold on the moves is that of the credit in use.
SCHEDULE: 1,000 passes, of which the first 300 are made. Kept passes KEPT; averaged weights from pass 200 on.

FOLDERS in HOME (t100): bin/T/bin (topic 94's pinned files, b14_learn.py as follow-up F25 pinned it, and t100_learn.py; hashes in bin/sha256.txt), games, exact, plain, games.json (the four fresh bets, made and checked by topic 94's program), tests, parts, work-20 and work-22 (a part while it is made), cpu.jsonl,
GO-t100 (made by the coordinator alone), STOP.
A PART'S FILES, parts/T-2_3_2-X and so on: topic 94's (.f64, .json, .csv, .pt with `at` {300: weights, avg, m, v, steps, with lessons `extra`}, -seen.i64, with lessons -extra.csv), and -credit.csv: a row for each pass and seed, `spread` of the credit in use in that pass. X and XV have `gap` beside it, empty but at
kept passes: root mean square of own guess less exact worth after that pass, over the own places that follow a real choice (empty ones too), weighted by how often a game of the player's play then comes by. In .json also `credit` (own or exact), `stop` (300; `passes` is the schedule's 1,000), `step` (null),
`rival`, `differs`. The .json is moved to its place last and marks a finished part.
"""

import sys

sys.dont_write_bytecode = True
import b14_core as B14

M, C94, text, with_end, read = B14.M, B14.C94, B14.text, B14.with_end, B14.read
HOME, MOST, TESTS = M.DATA / "t100", 3_240, 500                             # core-seconds: everything; games, tests and checks
M.BUDGET["t100"] = MOST
M.use("t100")                                                               # b14_core.py has set it to b14
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
T94, F25, STOP = B14.T94, B14.HOME, 300
STORED, FRESH, LOOK = B14.BETS, ("2-3-2", "3-1-1", "3-1-2", "3-2-2"), C94.LOOK
KEPT, SAVED = [0, 50, 100, 150, 200, 250, 280, 290, 300], [STOP]
ONE = C94.TEN | {"rounds": 1}
#       credit, more settings, lessons, what differs from L75
ARM = {"L75": ("own", "", None, "nothing, topic 94's L75 up to pass 300"), "V75": ("own", "", C94.TEN, "lessons (topic 94's V's, follow-up F25's L75-V)"), "X": ("exact", "", None, "exact worths in the credit"), "XV": ("exact", "", C94.TEN, "exact worths in the credit, and lessons"),
       "V1": ("own", "", ONE, "lessons of one round, the first of the four"), "R75": ("own", ",rounds:6", None, "six ordinary rounds a pass")}
NEW = ("X", "XV", "V1", "R75")
FAMILY, ARMS = {"t100": "T"}, {"t100": tuple(ARM)}
PRICE = {"L75": 24, "V75": 57, "X": 28, "XV": 61, "V1": 34, "R75": 57}      # core-seconds of a part, before one has been made; `tests` measures them on 2-2-3
SOURCES = {"T": (T94 / "bin", None, ("b14_learn.py", "t100_learn.py"))}     # where the old files come from, all of them, ours


def bin_of(family):
    return HOME / "bin" / family / "bin"


def top(bet):
    """Where a bet's game and exact play are"""
    return HOME if bet in FRESH else M.DATA / "t89/part2" if bet == LOOK else T94


def rival(bet):
    """L75's files without the ending"""
    return HOME / "parts" / C94.name(bet, "L75") if bet in FRESH else T94 / ("look" if bet == LOOK else "parts") / C94.name(bet, "L75")


def job(bet, arm):
    credit, more, extra, differs = ARM[arm]
    f = C94.file(bet)
    return {"arm": arm, "game": text(top(bet) / "games" / f"{f}.json"), "exact": text(top(bet) / "exact" / f"{f}.pt"), "variant": C94.variant("L75", 0.1) + more, "lambda": 0.75, "lambda_value": 0.75, "seeds": C94.SEEDS, "passes": C94.PASSES, "stop": STOP, "keep": KEPT, "save": SAVED,
            "extra": extra, "credit": credit, "step": None, "rival": text(rival(bet)), "differs": differs}


def arms_of(bet):
    return tuple(ARM) if bet in FRESH else NEW


def parts(what="t100"):
    """In their order: [dict(stem, job, price)]"""
    return [dict(stem=HOME / "parts" / C94.name(b, a), job=job(b, a), price=PRICE[a]) for b in (*STORED, *FRESH) for a in arms_of(b)]


def last_file(family):
    return ".json"


def there(stem, family="T"):
    return with_end(stem, ".json").exists()
