"""Topic 83: the plan's lines, read from results/t83-drift.csv and results/t83-even.csv -> results/t83-verdicts.json            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t83_read.py [FOLDER]       FOLDER: read drift.csv and even.csv there instead (the rehearsal) and write nothing

Written before any run on a fresh game. RUN 1: ratios of the averaged play's whole errors, geometric mean over the games, band of 90% by t on the logs (n - 1 degrees). Much: at most 0.7 and the band below 1. A little: the band below 1. Not shown:
the rest. A bad case: over 1.5 times worse. A game says nothing where both arms are within a tenth of the floor; it is marked and stays in. RUNS 2 AND 3: end over start of the drift, over three starts the geometric mean (the largest beside it);
a cell holds if at least 8 of 9 games (5%: all) meet all of its lines, counted line by line, too.
"As well as turns" (which way comes first) has no line in the plan: the two ratios stand under `beside_turns`, without a word.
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


def meets(x, word, line):
    return {"above": x > line, "below": x < line, "at most": x <= line}[word]


def geometric(x):
    return float(np.exp(np.mean(np.log(x))))


def band(ratios):
    d = np.log(ratios)
    half = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(np.exp(d.mean() - half)), float(np.exp(d.mean() + half))


def checks(d):
    out = {}
    for run, group in d.groupby("run"):
        for way in HOLD if run == 2 else ("5%",):
            x = group[group.way == way] if run == 2 else group
            by = x.groupby(["game", "planned" if run == 2 else "even"]).ratio.agg([geometric, "max"])
            lines = HOLD[way] if run == 2 else [(even, *line) for even, line in FIVE.items()]
            games = sorted(x.game.unique())
            good = {f"{what:g}{' b' if run == 2 else ' even play'}, {word} {line:g}": [g for g in games if meets(by.loc[(g, what), "geometric"], word, line)] for what, word, line in lines}
            all_ = [g for g in games if all(g in v for v in good.values())]
            need = len(games) - 1 if run == 2 else len(games)
            out[way] = dict(holds=len(all_) >= need, games=len(all_), of=len(games), needed=need, by_line={k: len(v) for k, v in good.items()}, missed=[g for g in games if g not in all_],
                            range={f"{what:g}": [round(float(f(by.xs(what, level=1)["geometric"])), 4) for f in (np.min, np.max)] for what in sorted(x["planned" if run == 2 else "even"].unique())},
                            largest_start={f"{what:g}": round(float(by.xs(what, level=1)["max"].max()), 4) for what, _, _ in lines})
    return out


def ratio(e, above, below, column):
    a, b = (e[(e.way == w) & (e.planned == f)].set_index("game") for w, f in (above, below))
    return (a[column] / b[column]).sort_index(), (a.at_floor.astype(bool) & b.at_floor.astype(bool)).sort_index()


def deciding(e):
    out = {"ratios": {}, "beside_turns": {}}
    for part, pairs in (("ratios", RATIOS), ("beside_turns", BESIDE)):
        for name, (above, below) in pairs.items():
            r, floor = ratio(e, above, below, "average")
            last, _ = ratio(e, above, below, "last")
            low, high = band(r)
            mean = geometric(r)
            x = dict(geometric_mean=mean, band=[low, high], last_play=geometric(last), last_band=list(band(last)), bad_cases=[g for g in r.index if r[g] > 1.5], at_the_floor=[g for g in r.index if floor[g]], games={g: float(r[g]) for g in r.index})
            if part == "ratios":
                x = dict(word="much" if mean <= 0.7 and high < 1 else "a little" if high < 1 else "not shown") | x
                x["says_nothing_in"], x["name_bad_cases"] = int(floor.sum()), len(x["bad_cases"]) >= 2
            out[part][name] = x
    much = tuple(int(out["ratios"][k]["word"] == "much") for k in ("turns, 0.4 b", "turns, 4 b"))
    out["we_write"] = THEN[much]
    return out


def main(folder=None):
    names = ("drift.csv", "even.csv")
    drift, even = (pd.read_csv(C.Path(folder) / n if folder else C.RESULTS / f"t83-{n}") for n in names)
    out = dict(checks=checks(drift), run1=deciding(even))
    for way, x in out["checks"].items():
        print(f"{way:8} {'holds' if x['holds'] else 'MISSED'}: {x['games']} of {x['of']} games (needed {x['needed']}), by line {x['by_line']}, from least to most {x['range']}, largest single start {x['largest_start']}" + (f", missed in {x['missed']}" if x["missed"] else ""))
    for part in ("ratios", "beside_turns"):
        for name, x in out["run1"][part].items():
            print(f"{name:32} {x.get('word', ''):9} {x['geometric_mean']:.2f}, band {x['band'][0]:.2f} to {x['band'][1]:.2f}; last play {x['last_play']:.2f}; games {[round(v, 2) for v in x['games'].values()]}; over 1.5: {len(x['bad_cases'])}; at the floor: {len(x['at_the_floor'])}")
    print("We write:", out["run1"]["we_write"])
    if not folder:
        C.write(C.RESULTS / "t83-verdicts.json", json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
