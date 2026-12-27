"""Topic 90, "Is a wrong guess enough to open the hole?": what its scripts share. Plain Python, so that both environments can import it

Plan: research_topics_13/90-is-a-wrong-guess-enough.md with amendment 1, in claude-scratch. Games and stored players are F18's (b12-f18), the exact update and `values` topic 84's (t84_trainer.py), both unchanged.

WHAT A RUN IS: the exact update from even play, pull 0.1, a new copy every 100 passes, reference 0.95 x copy + 0.05 x even play, 2,000 passes, both seats in turn. To each move's worth is added what fixed errors of the guesses
do to its credit under the play of that moment (t90_exact.misjudgment). ARMS:
  arm0   no errors                                               thin-1_1-arm0
  arm1   e, lambda 0;     e from S-l0, seeds 1 and 2             thin-1_1-arm1-s1, -s2
  arm2   e, lambda 0.5
  arm4   e shuffled among places of like seat, step, kind (fold legal, not legal, empty) and visits, lambda 0

FOLDERS in HOME (t90): bin (pinned files, sha256.txt), errors, tests, parts, cpu.jsonl. Everything is little-endian doubles (.f64) with a .json beside it, written last, so that it marks a finished file.
  errors/thin-1_1    seeds (1, 2) x ROWS x 12,080 places
  parts/...          40 kept policies x 12,080 places x 3 moves; `index` has ["exact", seed of the errors or 0, pass], as b12_lib.plays reads it
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, F18 = DATA / "t90", DATA / "b12-f18"
BETS, SEEDS, PLACES, REAL, MOVES = ("1-1", "1-2", "2-4", "1-4", "3-3", "2-2"), (1, 2), 12_080, 4_880, 3
ALPHA, EVERY, SHARE, PASSES = 0.1, 100, 0.05, 2000
KEPT = sorted({*range(EVERY, PASSES + 1, EVERY), *(h + k for h in range(PASSES - 5 * EVERY, PASSES, EVERY) for k in (20, 40, 60, 80))})
ARMS = {"arm0": (None, 0.0), "arm1": ("e", 0.0), "arm2": ("e", 0.5), "arm4": ("shuffled", 0.0)}      # which errors, lambda
ROWS = ("guess", "worth", "e", "visits", "shuffled", "source")              # e = guess - worth; shuffled[i] = e[source[i]]; visits: how often a game of the stored player comes by


def file(bet):
    return f"thin_{bet.replace('-', '_')}"


def game(bet):
    return F18 / "games" / f"{file(bet)}.json"


def stored(bet):
    return F18 / "parts" / f"thin-{bet.replace('-', '_')}-S-l0"


def errors(bet):
    return HOME / "errors" / f"thin-{bet.replace('-', '_')}"


def shuffle_seed(bet, seed):
    return 90_000 + 10 * BETS.index(bet) + seed


def runs(bet):
    """(name, arm, seed of the errors or 0)"""
    stem = f"thin-{bet.replace('-', '_')}"
    return [(f"{stem}-{a}" + (f"-s{s}" if s else ""), a, s) for a, (which, _) in ARMS.items() for s in (SEEDS if which else (0,))]


assert len(KEPT) == 40 and sum(len(runs(b)) for b in BETS) == 42
