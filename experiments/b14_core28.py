"""Follow-up F28 of batch 14: its arms, added to b14_core.py's in memory. Plain Python, so that both environments can import it. A file of its own, because F25 to F27 were training from b14_core.py and b14_run.py when it was written

Plan and amendments 2, 7 and 8: research_topics_14/follow-ups.md in claude-scratch. Rival: topic 96's Scattered (fee 0.3, gift 0.1, phase 2 alone, 300 passes, seeds 1 and 2, from phase 1's last weights), on its six fresh bets.
  Hush      Quiet, but the cap on the gradient's length comes from the full gradient, the one Scattered would have with the same weights and minibatch, and Adam's divider is the larger, weight by weight, of two second memories, the full gradient's and the silenced one's, both after that cap;
            the first memory takes the silenced one. (With the full one's memory alone, as amendment 7 had it, single weights went 1,363 and 3,148 rates far in the first step on 1-2.) It decides
  Quiet     Scattered's game file. At every place that has a raise and lies outside the tenth, gain and pull are switched off in every minibatch (b14_learn96.py); the value's loss there, the divisor (all visits), spread, draws and reference stay
  Neutral   Scattered's learner on another game file: a raise at a place of the tenth earns 0.1 as there, a raise at any other place neither pays nor earns
  Scattered topic 96's part once more, ended after pass 100, for the length of its steps, which its stored files haven't. It must be the stored one bit for bit at passes 0, 50 and 100
Files: parts-96/thin-1_5-f0p3-Hush, -Quiet and -Neutral as t96_learn.py writes them (.f64 .json .pt -seen.i64, .csv last) and -steps.csv (t,seed,rms,longest: how far a step moves the weights, in units of the rate: root mean square over all weights and the pass's 32 steps, and the longest at any
single weight); steps-96/thin-1_5-f0p3-Scattered-steps.csv, the only file of a Scattered; in .json also `step` (null), `rival`, `differs`, `silent` (how many places Hush and Quiet silence). games/thin_1_5-f0p3-neutral.json and their hashes in games/sha256.txt.
"""

import json
import sys

sys.dont_write_bytecode = True
import b14_core as K

T96, OLD, BETS = K.M.DATA / "t96", "1-2", ("1-5", "2-6", "3-5", "4-2", "4-3", "5-2")      # 1-2: used before, for the tests
S96, FEE, GIFT = "x=alpha:0.1,share:0.05,games:2000,end:1,touch:1", 0.3, 0.1
DIFFERS = {"Scattered": "nothing: the stored part once more, up to pass 100", "Hush": "no gain and no pull at the places with a raise outside the tenth; the cap on the gradient's length from the full gradient, Adam's divider the larger of the full and the silenced gradient's second memories, weight by weight", "Quiet": "no gain and no pull at the places with a raise outside the tenth", "Neutral": "a raise outside the tenth neither pays nor earns"}
GAMES = K.HOME / "games"


def _(bet):
    return bet.replace("-", "_")


def game(bet, kind):
    """Topic 96's files where they lie; ours for `neutral`"""
    return (GAMES if kind == "neutral" else T96 / "games") / f"thin_{_(bet)}-f0p3-{kind}.json"


def plain(bet):
    return T96 / "games" / f"thin_{_(bet)}.json"


def marks(bet):
    return T96 / "games" / f"thin_{_(bet)}-marks.json"


def hashes(bet):
    """{name: hash} of the bet's files, as topic 96 noted them when it built them, and of ours"""
    row = next(r for r in map(json.loads, (T96 / "games.jsonl").read_text().splitlines()) if (r["bet"], r["fee"]) == (bet, FEE))
    ours = GAMES / "sha256.txt"
    return row["sha"] | ({x[66:]: x[:64] for x in ours.read_text().splitlines()} if ours.exists() else {})


def stored(bet, arm):
    return T96 / "parts" / f"thin-{_(bet)}-f0p3-{arm}"


def job(bet, arm):
    last = 100 if arm == "Scattered" else 300
    g, sha = game(bet, "neutral" if arm == "Neutral" else "scattered"), hashes(bet)
    return {"arm": arm, "game": K.text(g), "marks": K.text(marks(bet)), "variant": S96, "forced": False, "seeds": [1, 2], "passes": last, "keep": list(range(0, last + 1, 50)), "start": K.text(stored(bet, "One")),
            "silent": "outside" if arm in ("Hush", "Quiet") else None, "larger_divider": arm == "Hush", "log": True, "sha": {n: sha.get(n) for n in (g.name, marks(bet).name)}, "step": None, "rival": K.text(stored(bet, "Scattered")), "differs": DIFFERS[arm]}


def stem(bet, arm):
    n = f"thin-{_(bet)}-f0p3-{arm}"
    return K.HOME / "steps-96" / f"{n}-steps" if arm == "Scattered" else K.HOME / "parts-96" / n


others = K.parts


def parts(what):
    if what != "f28":
        return others(what)
    return [dict(stem=stem(b, a), job=job(b, a), price=K.PRICE[a]) for b in BETS for a in K.ARMS["f28"]]


K.parts = parts
K.FAMILY["f28"], K.ARMS["f28"] = "96", ("Scattered", "Hush", "Quiet", "Neutral")
K.PRICE |= {"Scattered": 10, "Hush": 34, "Quiet": 25, "Neutral": 25}        # the dearest stored Scattered took 21 core-seconds for its 300 passes; Hush goes back through the network twice; the log is in it
K.TESTS = 450                                                               # core-seconds of tests and checks of the whole batch, in this process alone: the coordinator's word of 04:37
K.SOURCES["96"] = (T96 / "bin", None, ("b14_learn96.py",))
