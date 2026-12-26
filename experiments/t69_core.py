"""Topic 69, "Luck or shared inputs?": what its scripts share. Plain Python, so that both environments can import it

Plan, addition, amendments 1 to 9 and the table of outcomes: research_topics_8/69-luck-or-shared-inputs.md in claude-scratch.

THE QUESTION. Good moves that a small network has dropped don't come back. Because it learns only from the games it happened to play, because similar places share its inputs, or both? Six games of topic 61's shape: its first
one, signal 68386, and five fresh ones. Seeds 1 and 2 side by side, 1,000 passes, last and averaged weights' policies kept after every 100th pass (the average begins at pass 200).

ARMS. All have topic 61's arm a's settings: pull 0.045, share 0.05, 49,880 games a pass, average 0.99 from pass 200.
  a      nothing changed: a network on 33 inputs that similar places share, sampled games
  exact  noise:0: every pass learns from the expected batch. No luck of the deal; all 32 steps of a pass see the same whole batch, and a rare move its small share in every pass (amendment 5). The trainer weighs it as 50,000
         games and takes no notice of `games`; the loss is divided by the visits, so the weight must not matter (t69_tests.py weight)
  own    kind:own: one input for each of the 1,160 places. The INPUTS are no longer shared, the two later layers still are (amendment 1)
  ta     topic 61's table: nothing is shared. For the five fresh games; for 68386 topic 61's stored run is read

WHAT EACH COUNT MEANS (fixed on 2026-12-26 before any training). A policy is one arm, game, seed, pass and kind of weights. VISITS of a place: its expected number in 49,880 games of the policy against itself. WORTH of a move:
what its player gets on average after it, in payoffs of range 2, given that play is at the place, while both go on as the policy plays (dropped_moves.py); a move that the opponent never lets happen has none.
  lead        a place with 10 visits or more where one move is worth at least 0.1 more than every other one that has a worth, and at least two moves have one
  drop        a lead whose move has a chance under 0.1%. The STOP (amendment 8): over the first three fresh games, both seeds, last weights, pass 1,000, the sum of drop is under 5% of the sum of lead
  gone        (move at a place) legal, chance under 0.1% at pass 300, and the place has 10 visits or more at pass 300. Whether the move was any good then doesn't matter. No line: each arm over a
  turned      a gone move that at one reading or more of passes 400 to 900 is the move of a lead (its place has 10 visits or more THEN, and it is worth 0.1 more than every other one THEN). It counts once, however many
              readings say so, and it needn't be under 0.1% any more. Beside it: with pass 1,000 as one more reading
  back        a turned move with a chance of 10% or more at pass 1,000, whatever its place's visits or its worth are then
  P1, P2      back / turned, both summed over all six games and both seeds, last weights, arms exact and own. Under 20 turned: no verdict. Holds at 1/2 or more, against at 1/10 or less
  error, open, hidden   what perfect answers win from the policy, both seats together, payoffs of range 2; what they win with moves only that the policy plays at 0.1% or more; the difference (t68_score.py)
  P3, P4      THE OUTCOME IS READ FROM THESE TWO. Hidden error at pass 1,000, last weights, mean over the six games (a game is the mean of its seeds): exact, and own, over arm a. A ratio of means. Holds at 0.25 or less, against at 0.6 or more. No verdict if arm a has
              under 0.02. P4 is "learned too slowly to tell" if own's mean open error at pass 1,000 is more than twice arm a's
  clean       the table's hidden error, the same way over the five fresh games, is at most a quarter of arm a's on the same five; it `has the fault` at 0.6 or more. Between them, or if arm a has under 0.02 there, it settles nothing
              (points 10 and 11)
The words for each pair of outcomes stand at the top of t69_verdict.py. Averaged weights and the results without 68386 stand beside these and decide nothing. Bands: 90%, 10,000 redrawings of the games.

It takes over from topics 61 and 68 (t61_core.py, t68_core.py): idle priority, one thread, the count of core-seconds, the quiet times of quiet_6v6.py, the locks of logical processors 20 and 22. HOME/stop ends a driver before its
next piece. T69_CORE=20 or 22 keeps a driver to one processor.
"""

import csv
import os
import sys

sys.dont_write_bytecode = True
os.environ["T68_CORE"] = os.environ.get("T69_CORE", "20,22")                # t68_core reads it when it is imported
import t68_core as P

C = P.C
HOME = C.DATA / "t69"
for m in (P, C):                                                            # their functions look these up when they are called: the stop file, notes and core-seconds are this topic's
    m.HOME, m.BIN, m.MOST = HOME, HOME / "bin", 0.8 * 3600
C.TABLE = TABLE = C.RESULTS / "t69-games.csv"
BIN, RESULTS, T61, MOST = HOME / "bin", C.RESULTS, C.DATA / "t61", C.MOST
AIM = 0.7 * 3600                                                            # a forecast above this goes back to the coordinator first
PARTS, AGAIN, TIMES, TESTS, SCORES, TOOK, CLAIMS = (HOME / x for x in ("parts", "again", "times", "tests", "scores", "took", "claims"))
ALL, MOVES, VERDICTS = RESULTS / "t69-scores.csv", RESULTS / "t69-moves.csv.gz", RESULTS / "t69-verdicts.json"

OLD, FRESH = 68386, 5
BOT = f"alpha:0.045,share:0.05,games:{C.GAMES},avg:0.99,avg_from:200"
ARMS = {"a": BOT, "exact": f"noise:0,{BOT}", "own": f"kind:own,{BOT}", "ta": f"kind:table,{BOT}"}
NETS = ("a", "exact", "own")
SEEDS, PASSES, KEPT = "1,2", 1000, tuple(range(100, 1001, 100))
GONE_AT, LATER, LAST = 300, tuple(range(400, 901, 100)), 1000
LOW, BACK, VISITS, LEAD = 1e-3, 0.1, 10, 0.1
said, say, turn, Meter, spent = P.said, P.say, C.turn, C.Meter, C.spent


def fresh():
    """The five new games in their order"""
    s = [int(r["seed"]) for r in csv.DictReader(open(TABLE)) if r["dropped"] == ""]
    assert len(s) == FRESH and OLD not in s
    return s


def games():
    return [OLD, *fresh()]


def json_of(seed):
    return C.json_of(seed, home=HOME)


def stem(seed, arm, folder=PARTS):
    return folder / f"{seed}-{arm}"


def source(seed, arm):
    """Where a part's policies lie: the table on 68386 is topic 61's"""
    return stem(seed, arm, T61 / "parts") if (seed, arm) == (OLD, "ta") else stem(seed, arm)


def there(seed, arm, folder=PARTS):
    return os.path.exists(f"{stem(seed, arm, folder)}.csv")


def variant(arm):
    return f"{arm}={ARMS[arm]}"


def networks():
    """Every network part, game by game"""
    return [(s, arm) for s in games() for arm in NETS]


def tables():
    return [(s, "ta") for s in fresh()]
