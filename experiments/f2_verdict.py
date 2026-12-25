"""Follow-up F2, step 2: does a second training program, written from the topic files alone, give topic 55's results? Verdicts, tables and the picture

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f2_verdict.py test      made-up numbers on both sides of every line, amendment 6's case included
    ... f2_verdict.py check     topic 55's own runs in the place of the new ones: topic 55's numbers and those of amendment 7 have to come out
    ... f2_verdict.py verdict   results/f2-tables.md, f2-scores.csv.gz, f2-by-pass.csv, f2-verdicts.json, f2-course.png; needs all 30 new parts scored (f2_score.py new) and both checks passed

Plan: research_topics_6/follow-ups.md in claude-scratch, "Step 2" and amendments 5 to 8 to F2. ERROR: NashConv over the payoff range. LAST STAGE: a run's mean error after passes 960, 980 and 1,000. MEAN: both
seeds' logs first, then the ten games. BAND: 5% to 95% of 10,000 redrawings of the games, numpy's default_rng(202); for new over old each game has one ratio, and that is redrawn.

  1    hole factor of arm a in the new runs, after pass 1,000, rare places from the new runs: agrees from 1.5, doesn't up to 1.2 (no band, as P1 in topic 55)
  2, 3 error of d over a, and of b over a, new runs: agrees up to 0.67 with a band below 1, doesn't from 0.87 with a band above 0.67 (topic 55's rule for P3; the plan says "judged like topic 55")
  4    each arm's error, new over old: agrees if the band contains 1; doesn't if it leaves out 1 and the ratio is over 1.25 or under 0.8
  Anything else is `between`.
  ALL: every line agrees -> written twice. If arm a's fourth line is the only one that says `doesn't` -> amendment 6: seeds 3 and 4 in both programs, the four together decide. Any other `doesn't` -> stop.
       No `doesn't`, but something between -> open: the plan has no action for it
"""

import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import f1_tables as T                                                       # first: idle priority, processor 20; pooled means, table cells, made-up numbers' idea
import numpy as np
import pandas as pd

RESULTS, HOME = T.RESULTS, Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f2/verdict")
ARMS, STAGE, HUNDREDS, KEPT = "abd", (960, 980, 1000), range(100, 1001, 100), T.KEPT
SAYS = {"a": "pull 0.045, share 5% (the bot)", "b": "pull 0.1, share 5%", "d": "as a, with odd opponents"}
TITLES = {"1": "Hole factor of arm a", "2": "Error of d over a", "3": "Error of b over a", "4a": "Arm a's error, new over old", "4b": "Arm b's error, new over old", "4d": "Arm d's error, new over old"}
LINES = {"1": ("at least 1.5", "at most 1.2"), "2": ("at most 0.67", "at least 0.87"), "3": ("at most 0.67", "at least 0.87"), "4": ("band contains 1", "band leaves out 1 and ratio over 1.25 or under 0.8")}
ALL = {"twice": "All lines agree: the topic files may say \"training written twice\".", "seeds": "Only arm a's fourth line misses: by amendment 6 it gets seeds 3 and 4 in both programs, and the four together decide.",
       "stop": "At least one line says \"doesn't\": stop.", "open": "No line says \"doesn't\", but not all agree. The plan has no action for that."}


# ---------------------------------------------------------------- the analysis, from one frame: run (old, new), arm, game, seed, t and the columns of f1_learn.score


def redrawn(n):
    return np.random.default_rng(202).integers(n, size=(10_000, n))


def spread(logs):
    """logs by game -> e to the mean, and the band"""
    x = np.asarray(logs, float)
    return math.exp(x.mean()), *(math.exp(q) for q in np.quantile(x[redrawn(len(x))].mean(1), (0.05, 0.95)))


def runs(scores, run, arm):
    return scores[(scores.run == run) & (scores.arm == arm)]


def level(scores, run, arm, column="as_is", passes=STAGE):
    """ln of the mean error over `passes`, by game and seed"""
    d = runs(scores, run, arm)
    d = d[d.t.isin(passes)].groupby(["game", "seed"])[column].agg(["mean", "size"]).sort_index()
    assert len(d) and (d["size"] == len(passes)).all()
    return np.log(d["mean"])


def holes(scores, run, arm, t=1000):
    d = runs(scores, run, arm)
    d = d[d.t == t].set_index(["game", "seed"]).sort_index()
    return np.log(d.as_is / d.exact)


def by_game(x):
    return x.groupby("game").mean()


def judge_hole(v):
    return "agrees" if v >= 1.5 else "doesn't" if v <= 1.2 else "between"


def judge_ratio(v, low, high):
    return "agrees" if v <= 0.67 and high < 1 else "doesn't" if v >= 0.87 and low > 0.67 else "between"


def judge_same(v, low, high):
    return "agrees" if low <= 1 <= high else "doesn't" if v > 1.25 or v < 0.8 else "between"


def lines(scores):
    out = {}

    def put(name, logs, judge):
        v = spread(logs)
        out[name] = dict(value=v[0], band=list(v[1:]), verdict=judge(v[0]) if judge is judge_hole else judge(*v))
    e = {(run, arm): by_game(level(scores, run, arm)) for run in ("old", "new") for arm in ARMS}
    assert all(list(x.index) == list(e["new", "a"].index) for x in e.values())
    put("1", by_game(holes(scores, "new", "a")), judge_hole)
    put("2", e["new", "d"] - e["new", "a"], judge_ratio)
    put("3", e["new", "b"] - e["new", "a"], judge_ratio)
    for arm in ARMS:
        put(f"4{arm}", e["new", arm] - e["old", arm], judge_same)
    return out


def decide(v):
    words = {k: x["verdict"] for k, x in v.items()}
    if (no := [k for k, w in words.items() if w == "doesn't"]):
        return "seeds" if no == ["4a"] else "stop"
    return "twice" if set(words.values()) == {"agrees"} else "open"


def between_seeds(x):
    """x: a quantity's ln by game and seed -> the root of the mean squared difference of a game's two seeds, and the mean difference regardless of sign"""
    d = x.unstack("seed")
    d = d[1] - d[2]
    return math.sqrt((d ** 2).mean()), d.abs().mean()


# ---------------------------------------------------------------- made-up numbers


def made(rng, hole=math.log(3), d_a=math.log(0.38), b_a=math.log(0.3), a=0.0, b=0.0, d=0.0, noise=0.0, per_game=None):
    """hole: ln of the new arm a's factor. d_a, b_a: old arms over old a. a, b, d: ln new over old. per_game: ten numbers added to the new a's ln error"""
    rows = []
    for g in range(10):
        base = rng.normal(-4, 0.5)
        for run in ("old", "new"):
            for arm in ARMS:
                x0 = base + dict(a=0, b=b_a, d=d_a)[arm] + (run == "new") * (dict(a=a, b=b, d=d)[arm] + (per_game[g] if per_game is not None and arm == "a" else 0))
                for s in (1, 2):
                    for t in KEPT:
                        x = math.exp(x0 + noise * rng.normal())
                        h = (hole if run == "new" else math.log(3.21)) if arm == "a" else 0.02
                        rows.append(dict(run=run, arm=arm, game=g, who="net", seed=s, t=t, as_is=x, exact=x / math.exp(h), nofold=x / 1.02, exact_low=x, rare=500, safe=100, safe_rare=60, late_low=0.1, late_high=0.01, n_late_low=40, n_late_high=60, now_low=0.1, now_high=0.01, n_now_low=40, n_now_high=60,
                                         even_low=0.4, even_high=0.3))
    return pd.DataFrame(rows)


def test():
    ok, ln = [], math.log
    near = lambda x, y, by=1e-9: abs(x - y) < by                            # noqa: E731
    rng = np.random.default_rng(8)
    # every line alone, from both sides
    ok += [judge_hole(x) == w for x, w in ((1.5, "agrees"), (1.4999, "between"), (1.2001, "between"), (1.2, "doesn't"), (3.21, "agrees"), (0.9, "doesn't"))]
    ok += [judge_ratio(*x) == w for x, w in (((0.67, 0.5, 0.99), "agrees"), ((0.6701, 0.5, 0.99), "between"), ((0.67, 0.5, 1.0), "between"), ((0.87, 0.68, 1.2), "doesn't"), ((0.8699, 0.68, 1.2), "between"), ((0.87, 0.67, 1.2), "between"), ((0.3, 0.2, 0.4), "agrees"), ((1.5, 1, 2), "doesn't"))]
    ok += [judge_same(*x) == w for x, w in (((1.4, 1.0, 2), "agrees"), ((1.4, 1.0001, 2), "doesn't"), ((1.25, 1.1, 1.4), "between"), ((1.2501, 1.1, 1.4), "doesn't"), ((0.7, 0.4, 1.0), "agrees"), ((0.7, 0.4, 0.9999), "doesn't"), ((0.8, 0.7, 0.9), "between"), ((0.7999, 0.7, 0.9), "doesn't"),
                                            ((1.0, 1.0, 1.0), "agrees"), ((1.05, 1.01, 1.1), "between"))]
    # through the whole analysis: name, what is made up, the line's word, the word for all
    e = 1e-6
    cases = [("1", dict(hole=ln(1.5) + e), "agrees", "twice"), ("1", dict(hole=ln(1.5) - e), "between", "open"), ("1", dict(hole=ln(1.2) + e), "between", "open"), ("1", dict(hole=ln(1.2) - e), "doesn't", "stop"),
             ("2", dict(d_a=ln(0.67) - e), "agrees", "twice"), ("2", dict(d_a=ln(0.67) + e), "between", "open"), ("2", dict(d_a=ln(0.87) - e), "between", "open"), ("2", dict(d_a=ln(0.87) + e), "doesn't", "stop"),
             ("3", dict(b_a=ln(0.67) - e), "agrees", "twice"), ("3", dict(b_a=ln(0.67) + e), "between", "open"), ("3", dict(b_a=ln(0.87) - e), "between", "open"), ("3", dict(b_a=ln(0.87) + e), "doesn't", "stop"),
             ("4a", dict(a=ln(1.25) + e), "doesn't", "seeds"), ("4a", dict(a=ln(1.25) - e), "between", "open"), ("4a", dict(a=ln(0.8) - e), "doesn't", "seeds"), ("4a", dict(a=ln(0.8) + e), "between", "open"),
             ("4b", dict(b=ln(1.25) + e), "doesn't", "stop"), ("4b", dict(b=ln(1.25) - e), "between", "open"), ("4b", dict(b=ln(0.8) - e), "doesn't", "stop"), ("4b", dict(b=ln(0.8) + e), "between", "open"),
             ("4d", dict(d=ln(1.25) + e), "doesn't", "stop"), ("4d", dict(d=ln(1.25) - e), "between", "open"), ("4d", dict(d=ln(0.8) - e), "doesn't", "stop"), ("4d", dict(d=ln(0.8) + e), "between", "open")]
    for name, what, word, whole in cases:
        v = lines(made(rng, **what))
        ok += [v[name]["verdict"] == word, decide(v) == whole, all(x["verdict"] == "agrees" for k, x in v.items() if k != name)]
    # amendment 6's case and its neighbours: a and b both off is no case for seeds 3 and 4, nor is a's fourth line with a's hole gone
    ok += [decide(lines(made(rng, a=ln(1.4), b=ln(1.4)))) == "stop", decide(lines(made(rng, a=ln(1.4), hole=ln(1.1)))) == "stop", decide(lines(made(rng, a=ln(0.5)))) == "seeds", lines(made(rng, a=ln(0.5)))["2"]["verdict"] == "between"]
    # a's fourth line: the same mean ratio, once the same in every game, once from a few games
    v = lines(made(rng, per_game=[ln(1.4)] * 10)), lines(made(rng, per_game=[2, -1.2, 1.5, -1, 0.9, -0.4, 1, -0.8, 1.6, 10 * ln(1.4) - 3.6]))
    ok += [near(v[0]["4a"]["value"], 1.4), near(v[1]["4a"]["value"], 1.4), decide(v[0]) == "seeds", v[1]["4a"]["verdict"] == "agrees"]
    # values, and seeds and passes by hand
    z = made(rng, a=ln(1.1), b=ln(0.9), d=ln(1.05))
    v = lines(z)
    ok += [near(v["1"]["value"], 3), near(v["2"]["value"], 0.38 * 1.05 / 1.1), near(v["3"]["value"], 0.3 * 0.9 / 1.1), near(v["4a"]["value"], 1.1), near(v["4b"]["value"], 0.9), near(v["4d"]["value"], 1.05)]
    here = (z.run == "new") & (z.arm == "d") & (z.game == 2) & (z.seed == 1)
    y = z.copy()
    y.loc[here & (z.t == 960), "as_is"] *= 4                                # doubles one run's stage
    ok += [near(ln(lines(y)["4d"]["value"]), ln(1.05) + ln(2) / 20), near(ln(lines(y)["2"]["value"]), ln(0.38 * 1.05 / 1.1) + ln(2) / 20), near(lines(y)["4a"]["value"], 1.1)]
    y = z.copy()
    y.loc[~z.t.isin(STAGE), "as_is"] *= 5
    y.loc[(z.run == "old"), "exact"] *= 9                                   # the old runs' holes don't count in line 1
    ok += [all(near(lines(y)[k]["value"], v[k]["value"]) for k in v)]
    # the spread between seeds, by hand; and noise: two faithful programs agree in most cases
    i = pd.MultiIndex.from_product([(0, 1), (1, 2)], names=["game", "seed"])
    ok += [near(between_seeds(pd.Series([0.0, 3, 5, 1], i))[0], math.sqrt(12.5)), near(between_seeds(pd.Series([0.0, 3, 5, 1], i))[1], 3.5)]
    miss = sum(lines(made(np.random.default_rng(k), noise=0.4))["4a"]["verdict"] == "doesn't" for k in range(40))
    ok.append(miss <= 4)
    # the page
    out, stored = build(made(rng, a=ln(1.4)))
    row = lambda start: [c.strip() for c in [x for x in out if x.startswith(start)][0].split("|")[1:-1]]             # noqa: E731
    ok += [row("| **1.**")[2].startswith("**3.00**"), row("| **4a.**")[2].startswith("**1.40**"), row("| **4a.**")[5] == "**doesn't**", any(ALL["seeds"] in x for x in out), stored["all"] == "seeds", row("| **2.**")[1] == "0.38 (0.38 to 0.38)", row("| 4a | 1.40")[2] == "1.40 to 1.40"]
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers" + ("" if all(ok) else f"; not: {[i for i, x in enumerate(ok) if not x]}"))
    return all(map(bool, ok))


# ---------------------------------------------------------------- the page


def geo(x):
    return math.exp(np.log(x).mean())


def build(scores):
    games, v = list(dict.fromkeys(scores.game)), lines(scores)
    swap = lines(scores.assign(run=scores.run.map(dict(old="new", new="old"))))                                      # the old runs by lines 1 to 3
    text = lambda x: f"{x['value']:.2f} ({x['band'][0]:.2f} to {x['band'][1]:.2f})"                                    # noqa: E731
    span = lambda x: f"{x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})"                                                          # noqa: E731
    out = ["# Follow-up F2, step 2: whole runs of a second training program", "", "Written by `experiments/f2_verdict.py verdict`; how every number is made is described there. *Old:* topic 55's stored runs. *New:* runs of a program that somebody else wrote from the topic files, with its own random numbers. "
           "Ten games, seeds 1 and 2, 1,000 passes. *Error:* NashConv over the payoff range. *Last stage:* mean error after passes 960, 980 and 1,000. *Mean:* geometric. *Band:* 90%, by redrawing the games. *Arms:* " + "; ".join(f"**{a}** {s}" for a, s in SAYS.items()) + ".",
           "", "## Verdicts", "", f"**{ALL[decide(v)]}**", ""]
    out += T.grid(["", "Old, with its band", "New (band)", "Agrees", "Doesn't", "Verdict"], [[f"**{k}.** {TITLES[k]}", text(swap[k]) if k in "123" else "", f"**{x['value']:.2f}** ({x['band'][0]:.2f} to {x['band'][1]:.2f})", *LINES[k[0]], f"**{x['verdict']}**"] for k, x in v.items()])
    less = {g: lines(scores[scores.game != g]) for g in games}
    rows = []
    for k, x in v.items():
        y = {g: z[k] for g, z in less.items()}
        words = [z["verdict"] for z in y.values()]
        rows.append([k, f"{x['value']:.2f}", f"{min(z['value'] for z in y.values()):.2f} to {max(z['value'] for z in y.values()):.2f}", ", ".join(f"{w} {words.count(w)} times" for w in dict.fromkeys(words)), ", ".join(str(g) for g, z in y.items() if z["verdict"] != x["verdict"]) or "none"])
    out += ["### With one game left out", ""] + T.grid(["", "All games", "Range of the ten values", "Verdicts", "Games without which it changes"], rows)
    seeds = {s: lines(scores[scores.seed == s]) for s in (1, 2)}
    out += ["### The seeds apart", "", "New seed 1 against old seed 1, and 2 against 2. The numbers of the seeds mean nothing across the programs. Rare places are those of both seeds.", ""] + T.grid(["", "Seed 1", "Seed 2"], [[k, *(f"{text(seeds[s][k])}, {seeds[s][k]['verdict']}" for s in (1, 2))] for k in v])

    # new against old, more of it
    rows = []
    for arm in ARMS:
        r = {c: by_game(level(scores, "new", arm, c)) - by_game(level(scores, "old", arm, c)) for c in ("as_is", "exact", "nofold")}
        h = {run: by_game(holes(scores, run, arm)) for run in ("old", "new")}
        open_ = lambda run, t: holes(scores, run, arm, t) >= math.log(1.5)  # noqa: E731
        rows.append([f"**{arm}**", *(f"{math.exp(level(scores, run, arm).mean()):.4f}" for run in ("old", "new")), *(span(spread(r[c])) for c in ("as_is", "exact", "nofold")), f"{int((r['as_is'] < 0).sum())} of {len(games)}", *(span(spread(h[run])) for run in ("old", "new")),
                     *(f"{int(open_(run, 1000).sum())}, {int((open_(run, 900) & open_(run, 1000)).sum())}" for run in ("old", "new"))])
    out += ["## Old and new side by side", "", "*Exact play at rare places:* the exact update's answers, at each arm's and each program's own rare places. *Without folds:* safe hands at those places don't fold.", ""]
    out += T.grid(["Arm", "Error, last stage: old", "new", "New over old", "The same with exact play at rare places", "The same without folds there", "Games in which new is lower", "Hole factor: old", "new", "Runs of 20 at 1.5 or more after pass 1,000, after 900 and 1,000: old", "new"], rows)
    rows = []
    for arm in ARMS:
        for say, f in (("ln error, last stage", lambda run: level(scores, run, arm)), ("ln hole factor", lambda run: holes(scores, run, arm))):          # noqa: B023
            rows.append([arm, say, *(f"{between_seeds(f(run))[n]:.2f}" for n in (0, 1) for run in ("old", "new"))])
    out += ["### How far two seeds of a game are apart", ""] + T.grid(["Arm", "", "Root mean square: old", "new", "Mean without sign: old", "new"], rows)

    # by pass
    long = []
    for (run, arm, t), d in scores.groupby(["run", "arm", "t"]):
        long.append(dict(run=run, arm=arm, t=t, error=geo(d.as_is), hole_factor=geo(d.as_is / d.exact), runs_open=int((d.as_is / d.exact >= 1.5).sum()), fold_under_0_1=T.pooled(d, "late_low", "n_late_low"), fold_from_0_1=T.pooled(d, "late_high", "n_late_high"),
                         places_under_0_1=int(d.n_late_low.sum()), places_from_0_1=int(d.n_late_high.sum()), fold_now_under_0_1=T.pooled(d, "now_low", "n_now_low"), fold_now_from_0_1=T.pooled(d, "now_high", "n_now_high")))
    long = pd.DataFrame(long)
    at = long.set_index(["run", "arm", "t"]).sort_index()
    ratios = {(arm, t): spread(by_game(level(scores, "new", arm, passes=(t,))) - by_game(level(scores, "old", arm, passes=(t,)))) for arm in ARMS for t in KEPT}
    build.long = long.assign(new_over_old=[ratios[r.arm, r.t][0] if r.run == "new" else math.nan for r in long.itertuples()])
    out += ["## By pass", "", "### Error, old and new (picture: `f2-course.png`)", ""]
    out += T.grid(["Pass", *(f"{a}: {w}" for a in ARMS for w in ("old", "new", "new over old"))], [[f"{t:,}", *(c for a in ARMS for c in (f"{at.loc[('old', a, t), 'error']:.4f}", f"{at.loc[('new', a, t), 'error']:.4f}", span(ratios[a, t])))] for t in KEPT])
    out += ["### Hole factor, and in brackets the runs of 20 at 1.5 or more", ""]
    out += T.grid(["Pass", *(f"{a}: {w}" for a in ARMS for w in ("old", "new"))], [[f"{t:,}", *(f"{at.loc[(w, a, t), 'hole_factor']:.2f} ({at.loc[(w, a, t), 'runs_open']})" for a in ARMS for w in ("old", "new"))] for t in HUNDREDS])
    pc = lambda x: "" if math.isnan(x) else f"{100 * x:.1f}%" if x >= 0.0995 else f"{100 * x:.2f}%"                 # noqa: E731
    out += ["### Folded hands that can't lose", "", "Mean probability of the fold over the safe places of all runs. *Under 0.1:* the geometric mean of the run's visits at passes 300 to 1,000 is under 0.1 a pass, if both players play the run's own policy (in arm d the odd games aren't counted as visits).", ""]
    cells = [(w, a, x) for a in ARMS for w in ("old", "new") for x in ("under", "from")]
    out += T.grid(["Pass", *(f"{a}, {w}, {x} 0.1" for w, a, x in cells)], [["places a run", *(f"{at.loc[(w, a, 1000), f'places_{x}_0_1'] / (2 * len(games)):.0f}" for w, a, x in cells)]] + [[f"{t:,}", *(pc(at.loc[(w, a, t), f"fold_{x}_0_1"]) for w, a, x in cells)] for t in HUNDREDS])

    e = {(w, a): np.exp(by_game(level(scores, w, a))) for a in ARMS for w in ("old", "new")}
    h = {(w, a): np.exp(by_game(holes(scores, w, a))) for a in ARMS for w in ("old", "new")}
    out += ["## Game by game", "", "Both seeds' mean: error of the last stage, hole factor after pass 1,000.", ""]
    out += T.grid(["Game", *(f"error {a}, {w}" for a in ARMS for w in ("old", "new")), *(f"factor {a}, {w}" for a in ARMS for w in ("old", "new"))], [[g, *(f"{e[w, a][g]:.4f}" for a in ARMS for w in ("old", "new")), *(f"{h[w, a][g]:.2f}" for a in ARMS for w in ("old", "new"))] for g in games])
    stored = dict(all=decide(v), lines=v, old=dict(list(swap.items())[:3]), less={k: {str(g): z[k]["value"] for g, z in less.items()} for k in v}, seeds={str(s): seeds[s] for s in seeds}, holes={f"{w} {a}": list(spread(np.log(h[w, a]))) for w, a in h}, stage={f"{w} {a}": geo(e[w, a]) for w, a in e},
                  apart={f"{w} {a}": [*between_seeds(level(scores, w, a)), *between_seeds(holes(scores, w, a))] for a in ARMS for w in ("old", "new")}, open={f"{w} {a}": int(at.loc[(w, a, 1000), "runs_open"]) for a in ARMS for w in ("old", "new")})
    return out, stored


def picture(scores, path):
    """Three panels, one an arm: mean error by pass at the kept passes, old and new"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    colours, marks, names, ink, soft = dict(old="#257de0", new="#f47230"), dict(old="o", new="s"), dict(old="First program (topic 55)", new="Second program"), "#191919", "#666666"
    d = np.exp(np.log(scores.as_is).groupby([scores.run, scores.arm, scores.t]).mean())
    low, high = d.min() / 1.3, d.max() * 1.25
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), dpi=160, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.13, wspace=0.08)
    for ax, arm in zip(axes, ARMS):
        for run in ("old", "new"):
            x = d[run, arm]
            ax.plot(x.index, x, color=colours[run], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3, marker=marks[run], ms=8 if run == "old" else 7, mec="white", mew=1.5, markevery=[i for i, t in enumerate(x.index) if t % 100 == 0], clip_on=False)
        ax.set_yscale("log")
        ax.set_ylim(low, high)
        ax.set_xlim(60, 1040)
        ax.xaxis.set_major_locator(FixedLocator([100, 400, 700, 1000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.yaxis.set_major_locator(FixedLocator([y for y in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1) if low < y < high]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
        ax.grid(axis="y", color="#e4e4e4", lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=soft, length=0, labelsize=10)
        ax.set_title(f"Arm {arm}: {SAYS[arm].replace(' (the bot)', '')}", loc="left", color=ink, fontsize=10.5)
        ax.set_xlabel("Training pass", color=soft, fontsize=10)
    axes[0].set_ylabel("Error (NashConv, share of the payoff range)", color=soft, fontsize=10)
    fig.text(0.07, 0.935, "Error by training pass: two training programs", color=ink, fontsize=13.5, weight="bold")
    fig.text(0.07, 0.885, "Geometric mean of ten games and two seeds each, at the kept passes. Lower is better.", color=soft, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=colours[r], marker=marks[r], ms=8, mec="white", lw=2, label=names[r]) for r in ("old", "new")], loc="upper left", bbox_to_anchor=(0.062, 0.875), ncol=2, frameon=False, fontsize=10, labelcolor=ink)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- the real runs


def read(new):
    import csv
    seeds = [int(r["seed"]) for r in csv.DictReader(open(RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    out = []
    for run, folder in (("old", "old"), ("new", new)):
        if missing := [f"{s}-{a}" for s in seeds for a in ARMS if not (HOME / folder / f"{s}-{a}.csv").exists()]:
            raise SystemExit(f"{len(missing)} scores are missing in {folder}, nothing is opened: {missing[:4]}")
        out += [pd.read_csv(HOME / folder / f"{s}-{a}.csv").assign(run=run, arm=a, game=s) for s in seeds for a in ARMS]
    d = pd.concat(out, ignore_index=True)
    d = d[d.who == "net"]
    assert len(d) == 2 * 30 * 28 and (d.groupby(["run", "arm", "game", "seed"]).size() == 14).all()
    return d


def check():
    """Topic 55's runs in the place of the new ones"""
    d, t55 = read("old"), json.loads((RESULTS / "t55-verdicts.json").read_text())
    v = lines(d)
    known = {"1": t55["verdicts"]["P1"], "2": t55["verdicts"]["P3"]}
    ok = [abs(v[k]["value"] / x["value"] - 1) < 1e-12 and max(abs(p - q) for p, q in zip(v[k]["band"], x["band"])) < 0.03 and v[k]["verdict"] == "agrees" and x["verdict"] == "holds" for k, x in known.items()]
    ok += [round(v["3"]["value"], 2) == 0.30, all(v[f"4{a}"]["value"] == 1 and v[f"4{a}"]["band"] == [1, 1] for a in ARMS), decide(v) == "twice"]
    ok += [abs(math.exp(level(d, "new", a).mean()) / t55["arms"][a]["stage"]["2"] - 1) < 1e-12 and abs(math.exp(holes(d, "new", a).mean()) / t55["arms"][a]["hole"][0] - 1) < 1e-12 for a in ARMS]
    print("topic 55's runs by these lines: " + "; ".join(f"{k} {x['value']:.2f} ({x['band'][0]:.2f} to {x['band'][1]:.2f}) {x['verdict']}" for k, x in v.items()))
    one = {s: lines(d[d.seed == s]) for s in (1, 2)}
    got = {k: [round(one[s][k]["value"], 2) for s in (1, 2)] for k in "123"}
    ok.append(got == {"1": [3.21, 3.21], "2": [0.36, 0.40], "3": [0.28, 0.32]} and all(one[s][k]["verdict"] == "agrees" for s in (1, 2) for k in one[s]))
    print(f"one seed at a time: {got} (amendment 7: 3.21 and 3.21, 0.36 and 0.40, 0.28 and 0.32)")
    print(f"arm a's two seeds are {between_seeds(level(d, 'old', 'a'))[0]:.2f} apart (root mean square) or {between_seeds(level(d, 'old', 'a'))[1]:.2f} (mean without sign) in ln error (amendment 5: 0.53)")
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} comparisons")
    return all(map(bool, ok))


def verdict():
    for f in ("test-ok", "check-ok"):
        if not (HOME / f"{f}.json").exists() or not json.loads((HOME / f"{f}.json").read_text()):
            raise SystemExit(f"{f} is missing")
    d = read("new")
    out, stored = build(d)
    here = RESULTS / "f2"
    d.to_csv(f"{here}-scores.csv.gz", index=False)
    build.long.to_csv(f"{here}-by-pass.csv", index=False)
    Path(f"{here}-verdicts.json").write_text(json.dumps(stored, indent=1))
    picture(d, f"{here}-course.png")
    Path(f"{here}-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return True


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "check", "verdict"):
        sys.exit(__doc__)
    began = time.time()
    ok = dict(test=test, check=check, verdict=verdict)[what]()
    if what != "verdict":
        (HOME / f"{what}-ok.json").write_text(json.dumps(bool(ok)))
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    (HOME / "cpu" / f"{int(began)}-{what}.json").write_text(json.dumps(dict(what=what, cpu=time.process_time())))
    sys.exit(not ok)
