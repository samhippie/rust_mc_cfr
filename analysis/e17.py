"""E17: a step size per infoset (`/pace`)

    python analysis/e17.py      (writes results/e17-tables.md)

screen      `/pace` on R/sparse with `/gainp:10:0.6`, on the 192 mixed games at 5,000
            iterations: half A picks the pace, half B checks it.
sets        The chosen pace on the 14 hard games (100,000) and E11's 69 stalled games
            (50,000), and on the 18 fresh big games at their budgets.
Ratios are geometric means of NashConv (log10 of the better of the average or restart point
and the last iterate, floored at -15), below 1 in the rule's favour. A run counts at 5,000
iterations if its last point is at most 5 past it (E15 and E16's tables dropped those). pokesim's endgames are
in results/e17-endgames.md (analysis/e14_endgames.py).
"""

import gzip
import importlib.util
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e15_analysis", HERE / "e15.py")
e15a = importlib.util.module_from_spec(spec)
sys.modules["e15_analysis"] = e15a
spec.loader.exec_module(e15a)

RESULTS = e15a.RESULTS
T = e15a.T
GP = f"pdcfr+/gainp:10:0.6{T}"
e15a.NAMES[GP] = "gainp, 0.6"
PACKED = ["e17-mixed.csv", "e17-hard.csv", "e17-long.csv", "e17-fresh.csv", "e17-fresh-events.csv", "e17-fresh-undo.csv", "e17-fresh-undo-events.csv"]


def csv(name):
    """A results CSV, or its gzipped copy (None if neither)"""
    raw = RESULTS / name
    for path in (raw, Path(f"{raw}.gz")):
        if path.exists():
            return pd.read_csv(path)
    return None


def paces(*names):
    """The pace rules in these results, named by their pace"""
    found = []
    for name in names:
        d = csv(name)
        if d is None:
            continue
        for rule in dict.fromkeys(d.rule):
            m = re.search(r"/pace:([^/]+)", rule)
            if m and rule not in found:
                found.append(rule)
                e15a.NAMES[rule] = f"pace {m.group(1)}"
    return found


def screen(out):
    out += ["## Pace on the 192 mixed games", ""]
    rules = [e15a.CHOSEN, e15a.QUARTER, e15a.GAIN, GP] + paces("e17-mixed.csv")
    against = (e15a.CHOSEN, e15a.GAIN, GP)
    (a, b), q = e15a.mixed_halves(["e13-mixed.csv", "e15-mixed.csv", "e16-mixed.csv", "e17-mixed.csv"], rules, over=5)
    e15a.table(out, q.loc[list(a)], "**At 5,000 iterations, half A** (the screen)", against)
    e15a.table(out, q.loc[list(b)], "**Half B**", against)


def sets(out):
    out += ["## The chosen pace on the hard, stalled and fresh big games", ""]
    chosen = paces("e17-hard.csv", "e17-long.csv", "e17-fresh.csv", "e17-fresh-undo.csv")
    small = [e15a.CHOSEN, e15a.QUARTER, e15a.SWITCH, e15a.GAIN, GP] + chosen
    against = (e15a.CHOSEN, e15a.GAIN, GP)
    hard = e15a.scored(["e12-long.csv", "e12-quarter-hard.csv", "e13-hard.csv", "e15-hard.csv", "e16-hard.csv", "e17-hard.csv"])
    e15a.table(out, e15a.at_budget(hard, {g: 100_000 for g in dict.fromkeys(e15a.e12a.e12.HARD)}, small),
               "**The 14 hard games at 100,000 iterations**", against)
    long = e15a.scored(["e11-long.csv", "e12-quarterlong.csv", "e13-long.csv", "e15-long.csv", "e16-long.csv", "e17-long.csv"])
    e15a.table(out, e15a.at_budget(long, {g: 50_000 for g in sorted(set(e15a.read("e13-long.csv").game))}, small),
               "**E11's 69 stalled games at 50,000 iterations**", against)
    if csv("e17-fresh.csv") is not None:
        d = e15a.scored(["e14-fresh.csv", "e15-fresh2.csv", "e15-gainfresh.csv", "e16-fresh.csv", "e17-fresh.csv", "e17-fresh-undo.csv"])
        q = pd.concat([e15a.at_budget(d, e15a.e14a.FRESH, small), e15a.at_budget(d, e15a.FRESH2, small)])
        e15a.table(out, q, "**The 18 fresh big games at their budgets**", against)
        e15a.per_game(out, q, {**e15a.e14a.FRESH, **e15a.FRESH2})


def main():
    out = ["# E17 tables", "", "Written by `analysis/e17.py`. " + __doc__.split("\n\n", 2)[2].replace("\n", " ").strip(), ""]
    screen(out)
    if csv("e17-hard.csv") is not None:
        sets(out)
    (RESULTS / "e17-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in PACKED:
        raw = RESULTS / name
        if raw.exists():
            with open(raw, "rb") as src, gzip.open(f"{raw}.gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("\n".join(out))


if __name__ == "__main__":
    main()
