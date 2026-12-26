"""Topic 83: the plan's lines, read from results/t83-drift.csv and results/t83-even*.csv -> results/t83-verdicts.json            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t83_read.py [FOLDER]       FOLDER: read drift.csv and even.csv there instead (the rehearsal) and write nothing
    python experiments/t83_read.py test           the words and sentences on made-up numbers

Written before any run on a fresh game, changed for amendments 9 and 10 and the rule on dice before run 1, not since (its sha256 at the start of run 1 is in HOME/reader-before-run-1.txt).
RUN 1: ratios of the averaged play's whole errors, geometric mean over the games, band of 90% by t on the logs (n - 1 degrees). Much: at most 0.7 and the band below 1. A little: the band below 1. Not shown: the rest. A bad case: over 1.5 times
worse. A game says nothing where both arms are within a tenth of the floor; it is marked and stays in.
RUNS 2 AND 3: end over start of the drift, over three starts the geometric mean (the largest beside it); a cell holds if at least 8 of 9 games (5%: all) meet all of its lines, counted line by line, too.
THE NINE DECIDE, with one exception: if "turns, 4 b" has another word without the three dice, the word WITHOUT dice picks the row of the plan's last table, and the sentence says so.
Beside them: the eleven games that weren't at rest (if a word for turns differs, the sentence holds "in games that settle fast"); the three dice with the step from the chase at all places, without a word.
"As well as turns" (which way comes first) has no line in the plan: the ratios stand under `beside_turns`, without a word.
"""

import json
import sys

sys.dont_write_bytecode = True
import t71_core as C

import numpy as np
import pandas as pd
from scipy import stats

HOLD = {"at once": [(0.4, "above", 2), (1.6, "below", 1)], "in turn": [(0.15, "at most", 1.1), (0.4, "at most", 1.1)], "mean": [(0.4, "above", 2), (0.8, "below", 1)]}
FIVE = {0.0: ("above", 1), 0.05: ("below", 0.9)}
RATIOS = {"turns, 0.4 b": (("in turn", 0.4), ("at once", 0.4)), "turns, 4 b": (("in turn", 4), ("at once", 4)), "mean, 0.4 b": (("mean", 0.4), ("at once", 0.4)), "at once, 1.6 b over 0.4 b": (("at once", 1.6), ("at once", 0.4))}
BESIDE = {"at once, 1.6 b, over turns, 0.4 b": (("at once", 1.6), ("in turn", 0.4)), "mean, 0.4 b, over turns, 0.4 b": (("mean", 0.4), ("in turn", 0.4)), "turns, 4 b, over turns, 0.4 b": (("in turn", 4), ("in turn", 0.4))}
THEN = {(1, 0): "Turns help when copies come about as often as b. Beyond, averaging nearly suffices", (1, 1): "Turns help at any hold. Propose a small test", (0, 1): "Not through this border. Sizes, no advice", (0, 0): "Turns calm the last play only"}
TURNS = ("turns, 0.4 b", "turns, 4 b")


def meets(x, word, line):
    return {"above": x > line, "below": x < line, "at most": x <= line}[word]


def geometric(x):
    return float(np.exp(np.mean(np.log(x))))


def band(ratios):
    d = np.log(ratios)
    half = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(np.exp(d.mean() - half)), float(np.exp(d.mean() + half))


def word(mean, high):
    return "much" if mean <= 0.7 and high < 1 else "a little" if high < 1 else "not shown"


def checks(d):
    out = {}
    for run, group in d.groupby("run"):
        for way in HOLD if run == 2 else ("5%",):
            x = group[group.way == way] if run == 2 else group
            by = x.groupby(["game", "planned" if run == 2 else "even"]).ratio.agg([geometric, "max"])
            lines = HOLD[way] if run == 2 else [(even, *line) for even, line in FIVE.items()]
            games = sorted(x.game.unique())
            good = {f"{what:g}{' b' if run == 2 else ' even play'}, {w} {line:g}": [g for g in games if meets(by.loc[(g, what), "geometric"], w, line)] for what, w, line in lines}
            all_ = [g for g in games if all(g in v for v in good.values())]
            need = len(games) - 1 if run == 2 else len(games)
            out[way] = dict(holds=len(all_) >= need, games=len(all_), of=len(games), needed=need, by_line={k: len(v) for k, v in good.items()}, missed=[g for g in games if g not in all_],
                            range={f"{what:g}": [round(float(f(by.xs(what, level=1)["geometric"])), 4) for f in (np.min, np.max)] for what in sorted(x["planned" if run == 2 else "even"].unique())},
                            largest_start={f"{what:g}": round(float(by.xs(what, level=1)["max"].max()), 4) for what, _, _ in lines})
    return out


def one(e, pair, worded):
    a, b = (e[(e.way == w) & (e.planned == f)].set_index("game").sort_index() for w, f in pair)
    assert list(a.index) == list(b.index) and a.index.is_unique
    r, last, floor = a.average / b.average, a["last"] / b["last"], a.at_floor.astype(bool) & b.at_floor.astype(bool)
    low, high = band(r)
    x = dict(word=word(geometric(r), high)) if worded else {}
    return x | dict(geometric_mean=geometric(r), band=[low, high], last_play=geometric(last), last_band=list(band(last)), bad_cases=[g for g in r.index if r[g] > 1.5], name_bad_cases=bool((r > 1.5).sum() >= 2), at_the_floor=[g for g in r.index if floor[g]],
                    games={g: float(r[g]) for g in r.index})


def ratios(e, worded=True):
    return {k: one(e, pair, worded) for k, pair in RATIOS.items()}


def sentence(nine, six, slow=None):
    """What the plan, its amendments 9 and 10 and the rule on dice have us write. six: `turns, 4 b` without the dice"""
    all_, rest = nine[TURNS[1]]["word"], six["word"]                        # equal words give the nine's row; else the one without dice picks it
    text = THEN[int(nine[TURNS[0]]["word"] == "much"), int(rest == "much")]
    if all_ != rest:
        text += ". " + ("Much at 4 b in dice only, where a fixed reference doesn't settle either" if all_ == "much" else "Much at 4 b outside dice only" if rest == "much" else f"At 4 b '{all_}' in all nine and '{rest}' without the dice, where a fixed reference doesn't settle either")
    if slow and (differ := [k for k in TURNS if nine[k]["word"] != slow[k]["word"]]):
        text += ". This holds in games that settle fast (" + "; ".join(f"{k}: '{nine[k]['word']}' there, '{slow[k]['word']}' in the slow ones" for k in differ) + ")"
    return text


def show(title, x):
    print(title)
    for name, r in x.items():
        print(f"  {name:32} {r.get('word', ''):9} {r['geometric_mean']:.2f}, band {r['band'][0]:.2f} to {r['band'][1]:.2f}; last play {r['last_play']:.2f}; games {[round(v, 2) for v in r['games'].values()]}; over 1.5: {len(r['bad_cases'])}; at the floor: {len(r['at_the_floor'])}")


def main(folder=None):
    file = lambda name: C.Path(folder) / f"{name}.csv" if folder else C.RESULTS / f"t83-{name}.csv"      # noqa: E731
    e = pd.read_csv(file("even"))
    nine, out = ratios(e), dict(checks=checks(pd.read_csv(file("drift"))))
    six = one(e[e.kind != "dice"], RATIOS["turns, 4 b"], True)
    slow, dice = (pd.read_csv(file(f"even-{k}")) if file(f"even-{k}").exists() else None for k in ("slow", "dice"))
    out |= dict(run1=nine, turns_4b_without_dice=six, beside_turns={k: one(e, pair, False) for k, pair in BESIDE.items()})
    if slow is not None:
        out["slow"] = ratios(slow)
    if dice is not None:
        out["dice_step_from_all_places"] = ratios(dice, False)
        out["dice_as_planned"] = ratios(e[e.kind == "dice"], False)
    out["we_write"] = sentence(nine, six, out.get("slow"))
    for way, x in out["checks"].items():
        print(f"{way:8} {'holds' if x['holds'] else 'MISSED'}: {x['games']} of {x['of']} games (needed {x['needed']}), by line {x['by_line']}, from least to most {x['range']}, largest single start {x['largest_start']}" + (f", missed in {x['missed']}" if x["missed"] else ""))
    show("The games that decide", nine)
    show("Without the dice", {"turns, 4 b": six})
    show("Beside turns, no line", out["beside_turns"])
    for k in ("slow", "dice_step_from_all_places", "dice_as_planned"):
        if k in out:
            show(k, out[k])
    print("We write:", out["we_write"])
    if not folder:
        C.write(C.RESULTS / "t83-verdicts.json", json.dumps(out | dict(reader=C.sha(__file__)), indent=1))


def test():
    w = lambda a, b: {TURNS[0]: dict(word=a), TURNS[1]: dict(word=b)}      # noqa: E731
    assert [word(*x) for x in ((0.7, 0.99), (0.69, 1.0), (0.71, 0.99), (0.9, 1.1), (1.2, 1.4))] == ["much", "not shown", "a little", "not shown", "not shown"]
    low, high = band(np.exp([0.0, 1.0, 2.0]))
    assert np.allclose(np.log([low, high]), 1 + np.array([-1, 1]) * 2.919986 / 3 ** 0.5, atol=1e-5)      # t, 2 degrees, 95% on one side
    for row, *args in (((1, 0), w("much", "a little"), dict(word="a little")), ((1, 0), w("much", "much"), dict(word="a little"), w("much", "much")), ((1, 1), w("much", "a little"), dict(word="much"), w("much", "a little")),
                       ((1, 0), w("much", "a little"), dict(word="not shown"), w("a little", "not shown")), ((0, 1), w("a little", "much"), dict(word="much"), w("a little", "much")), ((0, 0), w("a little", "much"), dict(word="not shown")),
                       ((0, 0), w("not shown", "not shown"), dict(word="not shown"), w("much", "not shown"))):
        text = sentence(*args)
        assert text.startswith(THEN[row])
        print([[v["word"] for v in x.values()] if TURNS[0] in x else x["word"] for x in args], "->", text)
    e = pd.DataFrame([dict(game=g, kind="dice" if g == "c" else "duel", way=way, planned=f, average=v * (1 + i / 10), last=1.0, at_floor=0) for i, g in enumerate("abc") for (way, f), v in {("at once", 0.4): 4, ("at once", 1.6): 2, ("at once", 4): 1, ("in turn", 0.4): 1, ("in turn", 4): 0.9, ("mean", 0.4): 8}.items()])
    r = ratios(e)
    assert [round(x["geometric_mean"], 6) for x in r.values()] == [0.25, 0.9, 2, 0.5] and len(r["mean, 0.4 b"]["bad_cases"]) == 3 and r["mean, 0.4 b"]["name_bad_cases"]
    print("ok")


if __name__ == "__main__":
    test() if sys.argv[1:] == ["test"] else main(*sys.argv[1:2])
