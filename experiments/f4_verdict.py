"""Follow-up F4: does the thin network's lead stand if the table may choose its rate?            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f4_verdict.py test       every line and every way through the steps on made-up numbers
    python experiments/f4_verdict.py step       the state of things with the runs that are there: ratio, verdict, what has to run next. Used by f4_runs.py
    python experiments/f4_verdict.py verdict    results/f4-verdict.json, f4-scores.csv, f4-by-pass.csv, f4-tables.md; refuses while something still has to run

STAGE ERROR of a run: NashConv over the payoff range, last policy, mean over passes 960, 980 and 1,000. Of a setting (arm, pull) in one game: the geometric mean over seeds 1 and 2.
RATIO: in each of the three thin games the lower error of the network's settings over the lowest of the table's (rates 0.3, 1, 2, 4 times and 8 if it ran, both pulls); geometric mean over the games.
STEPS (the plan's table and amendment 11):
  ratio 1 or more                `withdrawn`, the end
  ratio 0.67 or less             if the best table is the one at 4 times in two of the three games or all, and 8 times hasn't run: run it and look again. Else `stands`, the end
  between                        if the network at 2 times its rate hasn't run: run it and look again. Else `size only`, the end: no full design
Beside it, without a line. BAND: 5% to 95% of 10,000 redrawings, default_rng(64): the three games drawn again, and in every cell the two seeds; the best settings are chosen anew each time. With three games and two seeds
it can only be rough.
"""

import itertools
import json
import math
import sys

sys.dont_write_bytecode = True
import f4_core as C

C.settle()
import numpy as np
import pandas as pd

TABLES, NETS, STAGE = ("slow", "table", "t2", "t4", "t8"), ("net", "n2"), (960, 980, 1000)
SAYS = {"stands": "The lead stands. The full design goes into batch 8's candidates.", "withdrawn": "The pilot's \"go on\" is withdrawn.", "size only": "Size and band. No full design."}


# ---------------------------------------------------------------- the lines, from numbers alone


def word(x):
    return "holds" if x <= 0.67 else "against" if x >= 1 else "between"


def geo(x):
    x = list(x)
    return math.exp(sum(map(math.log, x)) / len(x))


def cells(runs):
    """runs: (arm, bets, pull, seed) -> stage error. The geometric mean over both seeds"""
    out = {}
    for arm, b, a, _ in runs:
        out[arm, b, a] = geo(runs[arm, b, a, s] for s in C.SEEDS)
    return out


def best(cell, arms, b):
    """The lowest error of these arms in one game, and its setting"""
    return min((cell[arm, b, a], arm, a) for arm in arms if (arm, b, C.PULLS[0]) in cell for a in C.PULLS)


def ratio(cell):
    by = {b: best(cell, NETS, b)[0] / best(cell, TABLES, b)[0] for b in C.BETS}
    return geo(by.values()), by


def step(cell):
    have = {arm for arm, _, _ in cell}
    assert {"slow", "table", "t2", "t4", "net"} <= have and len(cell) == 6 * len(have), "the base runs aren't complete"
    x, by = ratio(cell)
    chosen = {b: dict(table=best(cell, TABLES, b)[1:], net=best(cell, NETS, b)[1:]) for b in C.BETS}
    edge = sum(chosen[b]["table"][0] == "t4" for b in C.BETS) >= 2
    w, then, result = word(x), None, None
    if w == "against":
        result = "withdrawn"
    elif w == "holds":
        then = "t8" if edge and "t8" not in have else None
        result = None if then else "stands"
    else:
        then = "n2" if "n2" not in have else None
        result = None if then else "size only"
    return dict(ratio=x, by_bets=by, best=chosen, word=w, arms=sorted(have), next=then, result=result)


def band(runs, draws=10_000):
    rng = np.random.default_rng(64)
    keys = sorted({k[:3] for k in runs})
    ln = {}
    for k in keys:
        pair = np.log([runs[(*k, s)] for s in C.SEEDS])
        ln[k] = pair[rng.integers(2, size=(draws, 2))].mean(1)
    low = lambda arms, b: np.min([ln[k] for k in keys if k[0] in arms and k[1] == b], axis=0)      # noqa: E731
    each = np.stack([low(NETS, b) - low(TABLES, b) for b in C.BETS], 1)
    pick = rng.integers(3, size=(draws, 3))
    return [float(x) for x in np.exp(np.quantile(np.take_along_axis(each, pick, 1).mean(1), (0.05, 0.95)))]


# ---------------------------------------------------------------- the files


def present():
    return [arm for arm in C.ARMS if C.there(arm)]


def load(arms):
    scores, course = [], []
    for arm, b, a in itertools.product(arms, C.BETS, C.PULLS):
        x, y = pd.read_csv(C.stem(arm, b, a, "scores").with_suffix(".csv")), pd.read_csv(C.stem(arm, b, a).with_suffix(".csv"))
        for d in (x, y):
            d["arm"], d["bets"], d["pull"] = arm, b, a
        assert len(x) == 54 and not x.duplicated(["who", "seed", "t"]).any()
        both = x.merge(y, on=["arm", "seed", "t"])
        assert len(both) == 42 and (both.error == np.where(both.who == "net", both.level, both.average)).all(), "the scores aren't the trainer's own readings"
        scores.append(x)
        course.append(y[["arm", "bets", "pull", "seed", "t", "level", "average", "norm_bites", "moved20", "spread"]])
    return pd.concat(scores, ignore_index=True), pd.concat(course, ignore_index=True)


def stage(scores, who="net", passes=STAGE):
    d = scores[(scores.who == who) & scores.t.isin(passes)].groupby(["arm", "bets", "pull", "seed"]).error.agg(["mean", "size"])
    assert (d["size"] == len(passes)).all()
    return {k: float(v) for k, v in d["mean"].items()}


def now():
    scores, _ = load(present())
    return step(cells(stage(scores)))


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"


def verdict():
    arms = present()
    scores, course = load(arms)
    runs, smooth = stage(scores), stage(scores, "avg")
    cell, soft = cells(runs), cells(smooth)
    v = step(cell)
    if v["next"]:
        sys.exit(f"{v['next']} still has to run")
    v["band"] = band(runs)
    v["seed_alone"] = {s: ratio({k[:3]: x for k, x in runs.items() if k[3] == s})[0] for s in C.SEEDS}
    v["averaged"] = dict(zip(("ratio", "by_bets"), ratio(soft)))
    v["steps"] = json.loads((C.HOME / "steps.json").read_text())
    v["at_one_rate"] = {arm: geo(best(cell, ("net",), b)[0] / best(cell, (arm,), b)[0] for b in C.BETS) for arm in TABLES if arm in arms}
    v["over_own_rate"] = {arm: {b: best(cell, (arm,), b)[0] / best(cell, ("table" if arm in TABLES else "net",), b)[0] for b in C.BETS} for arm in arms}
    v["seeds_apart"] = {" ".join(map(str, k)): max(runs[(*k, s)] for s in C.SEEDS) / min(runs[(*k, s)] for s in C.SEEDS) for k in cell}
    pct = lambda x: f"{100 * x:.2f}%"                                       # noqa: E731
    name = lambda arm: f"{'table' if arm in TABLES else 'network'}, {C.TIMES[arm]} times"      # noqa: E731
    order = [a for a in (*TABLES, *NETS) if a in arms]
    text = "\n".join([
        f"Network over table, the best of all rates and both pulls for each: **{v['ratio']:.3f}** ({', '.join(f'{b}: {x:.2f}' for b, x in v['by_bets'].items())}), band {v['band'][0]:.2f} to {v['band'][1]:.2f}. **{v['result']}**: {SAYS[v['result']]}",
        f"Seed 1 alone {v['seed_alone'][1]:.3f}, seed 2 alone {v['seed_alone'][2]:.3f}. Averaged weights {v['averaged']['ratio']:.3f}. Two seeds of a cell differ by at most {max(v['seeds_apart'].values()):.2f} times.",
        "Best settings: " + "; ".join(f"{b}: " + ", ".join(f"{name(x[0])}, pull {x[1]}" for x in (d["table"], d["net"])) for b, d in v["best"].items()) + ".\n",
        table(["Player, rate", *(f"{b}, pull {a}" for b in C.BETS for a in C.PULLS), "Better pull, over 1 times", "Network over it"],
              [[name(arm), *(pct(cell[arm, b, a]) for b in C.BETS for a in C.PULLS), f"{geo(v['over_own_rate'][arm].values()):.2f}", f"{v['at_one_rate'][arm]:.2f}" if arm in TABLES else ""] for arm in order]),
        "The same with averaged weights:\n", table(["Player, rate", *(f"{b}, pull {a}" for b in C.BETS for a in C.PULLS)], [[name(arm), *(pct(soft[arm, b, a]) for b in C.BETS for a in C.PULLS)] for arm in order])])
    scores.to_csv(C.RESULTS / "f4-scores.csv", index=False)
    course.to_csv(C.RESULTS / "f4-by-pass.csv", index=False)
    (C.RESULTS / "f4-verdict.json").write_text(json.dumps(v, indent=1))
    (C.RESULTS / "f4-tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


# ---------------------------------------------------------------- tests


def test():
    ok = []

    def say(name, good, text):
        ok.append(bool(good))
        print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

    say("the lines", [word(x) for x in (0.3, 0.67, 0.6701, 0.9999, 1, 1.4)] == ["holds", "holds", "between", "between", "against", "against"], "0.67 holds, 0.6701 and 0.9999 are between, 1 is against")
    scale = {"1-1": 0.01, "1-2": 0.03, "2-4": 0.002}

    def made(**level):
        """arm -> error in units of the game's own, a number or one for each game. The better pull is 0.1 for the arms named in `turn`, else 0.045; the other one is 1.3 times worse. Seeds stand 1.25 times apart"""
        turn, out = level.pop("turn", ()), {}
        for arm, x in level.items():
            for (b, u), y in zip(scale.items(), x if isinstance(x, tuple) else (x,) * 3):
                for a, s in itertools.product(C.PULLS, C.SEEDS):
                    out[arm, b, a, s] = u * y * (1 if (a == 0.1) == (arm in turn) else 1.3) * {1: 0.8, 2: 1.25}[s]
        return out

    base = dict(slow=2.0, table=1.5, t2=1.2, t4=1.1)
    d = step(cells(made(net=0.55, turn=("net", "t2"), **base)))
    say("the ratio", abs(d["ratio"] - 0.5) < 1e-12 and d["best"]["1-2"] == dict(table=("t4", 0.045), net=("net", 0.1)), "0.55 over the best table's 1.1 is 0.5; best settings and pulls found")
    d = step(cells(made(net=(0.4, 0.5, 0.6), slow=1.0, table=(1.0, 0.5, 2.0), t2=(0.8, 1.0, 2.0), t4=(2.0, 2.0, 1.2))))
    say("a different best table in each game", abs(d["ratio"] - (0.4 / 0.8 * 0.5 / 0.5 * 0.6 / 1.0) ** (1 / 3)) < 1e-12 and [d["best"][b]["table"][0] for b in C.BETS] == ["t2", "table", "slow"], "t2, the table's own rate and the slow one")

    # one step: which arms are there, what comes out, what has to run
    good, bad_, mid = 0.5, 1.2, 0.8                                         # network's error where the best table has 1
    t4 = dict(slow=2.0, table=1.6, t2=1.3, t4=1.0)                          # best at the edge in all games
    t2 = dict(slow=2.0, table=1.6, t2=1.0, t4=1.3)
    two = dict(slow=2.0, table=1.6, t2=(1.3, 1.0, 1.3), t4=(1.0, 1.3, 1.0))
    one = dict(slow=2.0, table=1.6, t2=(1.0, 1.0, 1.3), t4=(1.3, 1.3, 1.0))
    cases = [("holds, best table inside", dict(net=good, **t2), None, "stands"), ("holds, 4 times best in one game", dict(net=good, **one), None, "stands"), ("holds, 4 times best in two games", dict(net=good, **two), "t8", None),
             ("holds, 4 times best in all", dict(net=good, **t4), "t8", None), ("just holds, edge", dict(net=0.6699, **t4), "t8", None), ("just over, edge", dict(net=0.671, **t4), "n2", None),
             ("between, best table inside", dict(net=mid, **t2), "n2", None), ("between, edge", dict(net=mid, **t4), "n2", None), ("against", dict(net=bad_, **t2), None, "withdrawn"), ("exactly 1, edge", dict(net=1.0, **t4), None, "withdrawn"),
             ("after 8 times: still holds, table no better", dict(net=good, t8=1.1, **t4), None, "stands"), ("after 8 times: still holds though 8 is the best", dict(net=good, t8=0.9, **t4), None, "stands"),
             ("after 8 times: between", dict(net=good, t8=0.6, **t4), "n2", None), ("after 8 times: against", dict(net=good, t8=0.4, **t4), None, "withdrawn"),
             ("after the network's step: holds, table inside", dict(net=mid, n2=0.6, **t2), None, "stands"), ("after the network's step: holds, edge", dict(net=mid, n2=0.6, **t4), "t8", None),
             ("after the network's step: still between", dict(net=mid, n2=0.7, **t4), None, "size only"), ("after the network's step: no better", dict(net=mid, n2=2.0, **t2), None, "size only"),
             ("after both: holds", dict(net=mid, n2=0.6, t8=1.1, **t4), None, "stands"), ("after both: between", dict(net=mid, n2=0.6, t8=0.8, **t4), None, "size only"), ("after both: against", dict(net=mid, n2=0.6, t8=0.5, **t4), None, "withdrawn")]
    for name, level, then, result in cases:
        d = step(cells(made(**level)))
        say(name, d["next"] == then and d["result"] == result, f"ratio {d['ratio']:.3f}: " + (f"run {d['next']}" if d["next"] else d["result"]))

    # whole ways: the arms appear only when they are asked for, and every way ends
    ways = set()
    for net, n2, e2, e4, e8 in itertools.product((0.3, 0.6, 0.8, 1.1), (0.4, 0.6, 1.0), (0.7, 1.0, 1.3), (0.6, 0.9, 1.2), (0.5, 0.8, 1.5)):
        hidden, have, way = dict(t8=e8, n2=n2), dict(net=net, slow=2.0, table=1.5, t2=e2, t4=e4), []
        while (d := step(cells(made(**have))))["next"]:
            assert d["next"] not in have and len(way) < 3
            way.append(d["next"])
            have[d["next"]] = hidden[d["next"]]
        x = min(have["net"], have.get("n2", 9)) / min(have[k] for k in have if k not in ("net", "n2"))
        assert abs(d["ratio"] / x - 1) < 1e-12 and d["result"] == {"holds": "stands", "against": "withdrawn", "between": "size only"}[word(x)] and (d["result"] != "size only" or "n2" in have) and not (d["result"] == "stands" and e4 < e2 and "t8" not in have)
        ways.add((*way, d["result"]))
    say("all ways through", len(ways) >= 8, f"324 made-up worlds, {len(ways)} different ways, all of them end and with the right word: " + "; ".join(" > ".join(w) for w in sorted(ways)))

    x = made(net=0.55, **base)
    lo, hi = band(x)
    alike = band({k: x[(*k[:3], 1)] for k in x})
    say("the band", lo < 0.5 < hi and band(x) == [lo, hi] and max(abs(y - 0.5) for y in alike) < 1e-12,
        f"{lo:.2f} to {hi:.2f} around 0.5 for seeds 1.56 times apart; no width if games and seeds are alike")
    try:
        step(cells(made(net=0.5, slow=1, table=1, t2=1)))
        refused = False
    except AssertionError:
        refused = True
    say("incomplete", refused, "no verdict while an arm of the base is missing")
    print(f"{sum(ok)} of {len(ok)} hold")
    sys.exit(not all(ok))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("test", "step", "verdict"):
        sys.exit(__doc__)
    if sys.argv[1] == "step":
        print(json.dumps(now()))
    else:
        dict(test=test, verdict=verdict)[sys.argv[1]]()
