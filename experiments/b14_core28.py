"""Follow-up F28 of batch 14: its arms, added to b14_core.py's in memory. Plain Python, so that both environments can import it. A file of its own, because F25 to F27 were training from b14_core.py and b14_run.py when it was written

Plan and amendment 2: research_topics_14/follow-ups.md in claude-scratch. Rival: topic 96's Scattered (fee 0.3, gift 0.1, phase 2 alone, 300 passes, seeds 1 and 2, from phase 1's last weights), on its six fresh bets.
  Quiet     Scattered's game file. At every place that has a raise and lies outside the tenth, gain and pull are switched off in every minibatch (b14_learn96.py); the value's loss there, the divisor (all visits), spread, draws and reference stay. It decides
  Neutral   Scattered's learner on another game file: a raise at a place of the tenth earns 0.1 as there, a raise at any other place neither pays nor earns
Files: parts-96/thin-1_5-f0p3-Quiet and -Neutral as t96_learn.py writes them (.f64 .json .pt -seen.i64, .csv last), in .json also `step` (null), `rival`, `differs`, `silent` (how many places Quiet silences). games/thin_1_5-f0p3-neutral.json and their hashes in games/sha256.txt.
"""

import json
import sys

sys.dont_write_bytecode = True
import b14_core as K

T96, OLD, BETS = K.M.DATA / "t96", "1-2", ("1-5", "2-6", "3-5", "4-2", "4-3", "5-2")      # 1-2: used before, for the tests
S96, FEE, GIFT = "x=alpha:0.1,share:0.05,games:2000,end:1,touch:1", 0.3, 0.1
DIFFERS = {"Quiet": "no gain and no pull at the places with a raise outside the tenth", "Neutral": "a raise outside the tenth neither pays nor earns"}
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
    g, sha = game(bet, "neutral" if arm == "Neutral" else "scattered"), hashes(bet)
    return {"arm": arm, "game": K.text(g), "marks": K.text(marks(bet)), "variant": S96, "forced": False, "seeds": [1, 2], "passes": 300, "keep": list(range(0, 301, 50)), "start": K.text(stored(bet, "One")),
            "silent": "outside" if arm == "Quiet" else None, "sha": {n: sha.get(n) for n in (g.name, marks(bet).name)}, "step": None, "rival": K.text(stored(bet, "Scattered")), "differs": DIFFERS[arm]}


others = K.parts


def parts(what):
    if what != "f28":
        return others(what)
    return [dict(stem=K.HOME / "parts-96" / f"thin-{_(b)}-f0p3-{a}", job=job(b, a), price=K.PRICE[a]) for b in BETS for a in K.ARMS["f28"]]


K.parts = parts
K.FAMILY["f28"], K.ARMS["f28"] = "96", ("Quiet", "Neutral")
K.PRICE |= {"Quiet": 23, "Neutral": 23}                                     # the dearest Scattered took 21 core-seconds
K.SOURCES["96"] = (T96 / "bin", None, ("b14_learn96.py",))
