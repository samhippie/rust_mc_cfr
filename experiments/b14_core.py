"""Follow-ups F25 to F28 of batch 14: what their scripts share. Plain Python, so that both environments can import it

Plan: research_topics_14/follow-ups.md in claude-scratch. The reading is the coordinator's (b14_sum.py, b14_recount.py). Every arm is a stored rival with one thing changed; games, seeds, schedule and kept passes stay the rival's.

ARMS
  f26t  L75-E   topic 94's L75 (lambda 0.75, coin 0.6, pull 0.1) on its eight fresh bets: the pull is 0.1 in passes 1 to 500 and 0.045 from pass 501 on, a STEP. The reference is copied after pass 500 as ever, so pass 501 has the new pull and a new reference
  f26s  SE      topic 98's S (pull 0.1, seeds 3 and 4) in its seven high games, with the same step
  f25   L75-V   L75 with V's extra lessons (four rounds every ten passes over these passes' games); the aims are those of lambda 0.75
  f27   L75-H, L0-H   L75 and L0 with rate 0.003 instead of 0.001, falling to a tenth as before
THE STEP is written `alpha:0.1,fall:501,alpha_end:0.045`. In the old trainers that is a sliding change; b14_learn.py and b14_learn98.py replace `eased` in their process. In the .json `step`: 500 says so, the last pass with the first pull.

FOLDERS in HOME (b14): bin, tests, parts-T, parts-98, work-20 and work-22 (a part while it is made), cpu.jsonl, GO-f26t and so on (made by the coordinator alone), STOP.
bin/T/bin is topic 94's bin and b14_learn.py; bin/98/bin holds topic 98's three trainer files (t71/bin) and b14_learn98.py; bin/sha256.txt has the hashes of all. The names inside clash (three different t45_learn.py), and the old files want their folder to be called bin.
A PART'S FILES are the rival's: parts-T/T-1_1_3-L75-E with .f64, .json, .csv, .pt, -seen.i64 (t94_core.py; -extra.csv for L75-V), parts-98/GAME-SE with .f64, .json, .pt, .csv (t69_learn.py). In each .json also `arm`, `step` (null without one), `rival` (its files without the ending) and `differs`.
"""

import json
import sys

sys.dont_write_bytecode = True
import t71_core as M
import t72_core as K72
import t94_core as C94

HOME, MOST, TESTS = M.DATA / "b14", 5_400, 400                              # core-seconds: everything; tests and checks
M.BUDGET["b14"] = MOST
M.use("b14")
M.quiet = lambda seconds=0.0: "STOP is there" if (HOME / "STOP").exists() else None      # the quiet times of 26 December are over, and quiet_6v6.py would look into the bot's folder
T94, T98, STEP = M.DATA / "t94", M.DATA / "t98", 500
BETS = ("1-1-3", "1-2-3", "1-3-2", "2-1-1", "2-1-3", "2-2-1", "1-1-4", "1-3-4")
HIGH = (("K3", 67190), ("D3", 71988), ("K3", 89593), ("D3", 96749), ("K3", 93884), ("D3", 98223), ("K3", 98152))
S98 = "alpha:0.1,share:0.05,games:49880,avg:0.99,avg_from:200"
EASED = f",fall:{STEP + 1},alpha_end:0.045"
#            arm of f25 to f27 in game T: rival, more settings, extra lessons, step, what differs
IN_T = {"L75-E": ("L75", EASED, None, STEP, "pull 0.1 up to pass 500, 0.045 from pass 501 on, a step"), "L75-V": ("L75", "", C94.TEN, None, "topic 94's extra lessons for the value (V's), aims at lambda 0.75"),
        "L75-H": ("L75", ",rate:0.003", None, None, "rate 0.003 instead of 0.001"), "L0-H": ("L0", ",rate:0.003", None, None, "rate 0.003 instead of 0.001")}
FAMILY = {"f26t": "T", "f26s": "98", "f25": "T", "f27": "T"}                # which bin
ARMS = {"f26t": ("L75-E",), "f26s": ("SE",), "f25": ("L75-V",), "f27": ("L75-H", "L0-H")}
PRICE = {"L75-E": 74, "L75-V": 180, "L75-H": 74, "L0-H": 74, "K3": 37, "D3": 47}      # the rivals' dearest parts, core-seconds
SOURCES = {"T": (T94 / "bin", None, ("b14_learn.py",)), "98": (M.DATA / "t71/bin", ("t29_learn.py", "t45_learn.py", "t69_learn.py"), ("b14_learn98.py",))}      # where the old files come from, which (None: all), ours


def text(path):
    return str(path).replace("\\", "/")


def bin_of(family):
    return HOME / "bin" / family / "bin"


def with_end(stem, end):
    return stem.with_name(stem.name + end)


def rival_t(bet, arm):
    return T94 / ("look" if bet == C94.LOOK else "parts") / C94.name(bet, IN_T[arm][0])


def job_t(bet, arm):
    rival, more, extra, step, differs = IN_T[arm]
    lam = C94.ARMS[rival][0]
    home = M.DATA / "t89/part2" if bet in C94.USED else T94                 # not by t94_core's `top`: b14_learn.py moves its HOME
    return {"arm": arm, "game": text(home / "games" / f"{C94.file(bet)}.json"), "exact": text(home / "exact" / f"{C94.file(bet)}.pt"), "variant": C94.variant(rival, 0.1) + more, "lambda": lam, "lambda_value": lam, "seeds": C94.SEEDS,
            "passes": C94.PASSES, "keep": C94.KEPT, "save": C94.SAVED, "extra": extra, "step": step, "rival": text(rival_t(bet, arm)), "differs": differs}


def file_98(kind, seed):
    return M.file_of(K72.name_of(kind, seed))


def job_98(kind, seed):
    n = file_98(kind, seed)
    return {"arm": "SE", "game": text(M.DATA / "t72/games" / f"{n}.json"), "variant": f"SE={S98}{EASED}", "seeds": [3, 4], "passes": 1000, "step": STEP, "rival": text(T98 / "parts" / f"{n}-S"), "differs": IN_T["L75-E"][4]}


def parts(what):
    """The parts of a follow-up in their order: [dict(stem, job, price)]"""
    if what == "f26s":
        return [dict(stem=HOME / "parts-98" / f"{file_98(*g)}-SE", job=job_98(*g), price=PRICE[g[0]]) for g in HIGH]
    return [dict(stem=HOME / "parts-T" / C94.name(b, a), job=job_t(b, a), price=PRICE[a]) for b in BETS for a in ARMS[what]]


def last_file(family):
    """The one that is moved to its place last and so marks a finished part"""
    return ".json" if family == "T" else ".csv"


def there(stem, family):
    return with_end(stem, last_file(family)).exists()


def read(path):
    return json.loads(path.read_text())
