"""Topic 108, "Train with a strong pull, play sharper": what its scripts share. Plain Python, so that both environments can import it

Plan and amendment 1: research_topics_16/108-train-with-a-strong-pull-play-sharper.md in claude-scratch. The reading (exponents, curves, lines) is the coordinator's. One new arm, P-l60: topic 103's S-l60 (t103_core.py: thin poker with an empty move at the showdown, 20 ranks, lambda 0.6, share 5%, rate 0.001 falling to a tenth, clip 0.2,
no coin, 1,000 passes, seeds 1 and 2 side by side) with a pull of 0.045 instead of 0.1, on its eight bets, on its game files where they lie. The exact play a job names is t103's; it serves the trainer's readings alone.
FOLDERS in HOME (t108): bin/T/bin (t103's pinned files and t108_learn.py; hashes in bin/sha256.txt), tests, parts, work-20 and work-22, cpu.jsonl, GO-t108 (made by the coordinator alone), STOP.
A PART'S FILES, parts/thin-1_3-P-l60 and so on, are t103's with the same kept passes, latest (`net`) and averaged (`avg`, from 200 on); `at` in .pt holds weights after 300, 500 and 1,000. In .json `rival` is t103's part without the ending. The .json is moved to its place last and marks a finished part.
"""

import sys

sys.dont_write_bytecode = True
import t103_core as K103

M, C94, F, text, with_end, read = K103.M, K103.C94, K103.F, K103.text, K103.with_end, K103.read
HOME, MOST, TESTS = M.DATA / "t108", 1_080, 130                             # core-seconds: everything; tests and checks
M.BUDGET["t108"] = MOST
M.use("t108")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None
BETS, SAVED = tuple(K103.BETS), [300, 500, 1000]
VARIANT, DIFFERS = "net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1", "pull 0.045 instead of 0.1"
FAMILY, ARMS, PRICE = {"t108": "T"}, {"t108": ("P-l60",)}, 82               # t103's parts took 75 to 85 core-seconds
SOURCES = {"T": (K103.HOME / "bin/T/bin", None, ("t108_learn.py",))}


def bin_of(family):
    return HOME / "bin" / family / "bin"


def rival(bet):
    return K103.HOME / "parts" / f"thin-{bet.replace('-', '_')}-S-l60"


def job(bet, arm="P-l60"):
    assert arm == "P-l60"
    return K103.job(bet, "S-l60") | {"arm": arm, "variant": VARIANT, "save": SAVED, "rival": text(rival(bet)), "differs": DIFFERS}


def parts(what="t108"):
    return [dict(stem=HOME / "parts" / f"thin-{b.replace('-', '_')}-{a}", job=job(b, a), price=PRICE) for b in BETS for a in ARMS[what]]


def last_file(family):
    return ".json"


def there(stem, family="T"):
    return with_end(stem, ".json").exists()
