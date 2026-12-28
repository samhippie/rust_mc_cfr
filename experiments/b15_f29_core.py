"""Follow-up F29 of batch 15, "Does a higher rate save rare moves when credit is dim, too?": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_15/follow-ups.md in claude-scratch. The reading is the coordinator's. The player is topic 103's S-l60 (t103_core.py: thin poker with an empty move at the showdown, 20 ranks, lambda 0.6, pull 0.1, share 5%, no coin, 1,000 passes, seeds 1 and 2 side by side) on its eight bets, on its game files where they lie.
  R60   rate 0.003 falling to a tenth, instead of 0.001; clip 0.2 as there
  K60   the same rate, no clip, and a brake of 4: 4 x KL(play || play at the pass's start), divided by the credit's spread. F18's KS-l0 but for lambda
FOLDERS in HOME (b15-f29): bin/T/bin (t103's pinned files and b15_f29_learn.py; hashes in bin/sha256.txt), tests, parts, work-20 and work-22, cpu.jsonl, GO-f29 (made by the coordinator alone), STOP.
A PART'S FILES, parts/thin-1_3-R60 and so on, are t103's with the same kept passes; `at` in .pt holds weights after 300, 500 and 1,000. In .json `rival` is t103's part without the ending. The .json is moved to its place last and marks a finished part.
"""

import sys

sys.dont_write_bytecode = True
import t103_core as K103

M, C94, F, text, with_end, read = K103.M, K103.C94, K103.F, K103.text, K103.with_end, K103.read
HOME, MOST, TESTS = M.DATA / "b15-f29", 1_700, 150                          # core-seconds: everything; tests and checks
M.BUDGET["b15-f29"] = MOST
M.use("b15-f29")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
BETS, SAVED = tuple(K103.BETS), [300, 500, 1000]
MORE = {"R60": ",rate:0.003", "K60": ",rate:0.003,clip:0,brake:4"}
DIFFERS = {"R60": "rate 0.003 instead of 0.001", "K60": "rate 0.003 instead of 0.001, no clip, brake 4"}
FAMILY, ARMS, PRICE = {"f29": "T"}, {"f29": ("R60", "K60")}, 82             # t103's parts took 75 to 85 core-seconds
SOURCES = {"T": (K103.HOME / "bin/T/bin", None, ("b15_f29_learn.py",))}


def bin_of(family):
    return HOME / "bin" / family / "bin"


def rival(bet):
    return K103.HOME / "parts" / f"thin-{bet.replace('-', '_')}-S-l60"


def job(bet, arm):
    j = K103.job(bet, "S-l60")
    return j | {"arm": arm, "variant": j["variant"] + MORE[arm], "save": SAVED, "rival": text(rival(bet)), "differs": DIFFERS[arm]}


def parts(what="f29"):
    return [dict(stem=HOME / "parts" / f"thin-{b.replace('-', '_')}-{a}", job=job(b, a), price=PRICE) for b in BETS for a in ARMS[what]]


def last_file(family):
    return ".json"


def there(stem, family="T"):
    return with_end(stem, ".json").exists()
