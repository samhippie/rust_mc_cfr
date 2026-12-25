"""Follow-up F1 to topic 55: verdicts, tables and the picture from the finished table runs (f1_learn.py)

    C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/f1_tables.py test      the analysis on made-up numbers, on both sides of every line
    ... f1_tables.py tables    results/f1-tables.md, f1-scores.csv.gz, f1-course.csv.gz, f1-by-pass.csv, f1-verdicts.json, f1-course.png, and f1-look.csv from f1_look.py; refuses unless every part is there and `test` holds

Plan and amendments: research_topics_6/follow-ups.md in claude-scratch. ERROR: NashConv over the payoff range. LAST STAGE: the mean error after passes 960, 980 and 1,000 of a run. MEAN: e to the mean of the
logs, both seeds of a game first, then the ten games. BAND: 5% to 95% of 10,000 redrawings of the ten games, numpy's default_rng(101).

  T1   error of arm b over arm a, tables, last policy, last stage. At most 0.8 with a band below 1: tables prefer the stronger pull here, too. At least 1 with a band above 0.8: tables and networks
       disagree. Else between
  T2   mean hole factor of arm a in tables, last policy, after pass 1,000: the error over that with exact play at the arm's rare places (median under 1 visit a pass over both seeds and passes 800, 900 and
       1,000). At most 1.2: the fault belongs to networks. At least 1.5: tables have it, too. Else between
  A factor of 1.5 or more is called *never learned* and not forgetting (amendment 4) if it is at least 1.5 after pass 100 already and no later one of every 100th pass is over 1.1 times that. Fixed before any
       result was seen
POLICIES   last: the table or network itself. own average: the trainer's, its numbers averaged. reach average: as in topic 57 (tables only; nobody stored the networks' policies of all passes)
"""

import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import ctypes

ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << 20))
import numpy as np
import pandas as pd

RESULTS, HOME = Path(__file__).resolve().parents[1] / "results", Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f1")
STAGE, HUNDREDS, KEPT = (960, 980, 1000), range(100, 1001, 100), sorted({*range(100, 1001, 100), 460, 480, 960, 980})
DRAWN, ARMS, WHO = 10_000, "abc", {"last": "last policy", "own": "the trainer's own average", "reach": "reach-weighted average (topic 57)"}
SETTING = {"a": "0.045, share 5%", "b": "0.1, share 5%", "c": "0.1, no share"}
WORDS = {"T1": {"holds": "Judged by the last policy, tables prefer the stronger pull here, too.", "against": "On the last policy tables and networks disagree about the pull.", "between": "Between the lines: size and band."},
         "T2": {"networks": "At the bot's setting this fault belongs to networks.", "tables": "Tables have it, too.", "between": "Between the lines: size and band."}}


# ---------------------------------------------------------------- the analysis, from frames alone
# scores: kind (table, network), arm, game, who, seed, t and the columns of f1_learn.py. course: kind, arm, game, who, seed, t, level


def redrawn(n):
    return np.random.default_rng(101).integers(n, size=(DRAWN, n))


def mean_and_band(logs):
    """logs by game -> (e to the mean, 5%, 95%)"""
    x = np.asarray(logs, float)
    return math.exp(x.mean()), *(float(math.exp(q)) for q in np.quantile(x[redrawn(len(x))].mean(1), (0.05, 0.95)))


def pick(scores, kind, arm, who="last"):
    return scores[(scores.kind == kind) & (scores.arm == arm) & (scores.who == who)]


def stage(scores, kind, arm, who="last", column="as_is"):
    """The last stage's mean error by game and seed"""
    d = pick(scores, kind, arm, who)
    d = d[d.t.isin(STAGE)].groupby(["game", "seed"])[column].agg(["mean", "size"])
    assert len(d) and (d["size"] == 3).all()
    return d["mean"].sort_index()


def by_game(x):
    return x.groupby("game").mean()


def ratio(top, bottom):
    """Two series of errors by game and seed -> ln of their ratio by game"""
    assert list(top.index) == list(bottom.index)
    return by_game(np.log(top) - np.log(bottom))


def of_means(top, bottom):
    """Ratio of the mean errors over games and seeds, its band, and in how many games the first is lower"""
    a, b = by_game(top).to_numpy(), by_game(bottom).to_numpy()
    i = redrawn(len(a))
    return (a.mean() / b.mean(), *map(float, np.quantile(a[i].mean(1) / b[i].mean(1), (0.05, 0.95)))), int((a < b).sum())


def ln_holes(scores, kind, arm, who="last", t=1000, column="exact"):
    d = pick(scores, kind, arm, who)
    d = d[d.t == t].set_index(["game", "seed"]).sort_index()
    return np.log(d.as_is / d[column])


def judge_t1(value, low, high):
    return "holds" if value <= 0.8 and high < 1 else "against" if value >= 1 and low > 0.8 else "between"


def judge_t2(value):
    return "networks" if value <= 1.2 else "tables" if value >= 1.5 else "between"


def t1(scores, who="last", kind="table"):
    a, b = (stage(scores, kind, x, who) for x in "ab")
    v = mean_and_band(ratio(b, a))
    return dict(value=v[0], band=v[1:], verdict=judge_t1(*v), means=of_means(b, a))


def t2(scores, who="last", kind="table", arm="a"):
    h = ln_holes(scores, kind, arm, who)
    v = mean_and_band(by_game(h))
    return dict(value=v[0], band=v[1:], verdict=judge_t2(v[0]), games=int((by_game(h) >= math.log(1.5)).sum()), runs=int((h >= math.log(1.5)).sum()))


def never_learned(factors):
    """Hole factors after every 100th pass"""
    return factors[0] >= 1.5 and max(factors[1:]) <= 1.1 * factors[0]


def factors(scores, kind, arm, who="last", column="exact"):
    return [math.exp(by_game(ln_holes(scores, kind, arm, who, t, column)).mean()) for t in HUNDREDS if len(pick(scores, kind, arm, who).query("t == @t"))]


def pooled(d, column, count):
    """Mean over all places of all runs from the runs' means"""
    n = d[count].sum()
    return float((d[column].fillna(0) * d[count]).sum() / n) if n else math.nan


# ---------------------------------------------------------------- made-up numbers


def made(rng, t1_=0.0, t2_=0.0, noise=0.0, spread=0.0, games=10):
    """Ten games and two seeds with known ln(b over a) and ln(hole factor of arm a); `spread`: how the first differs between games"""
    rows = []
    for g in range(games):
        base, own = rng.normal(-4, 0.6), spread * rng.normal()
        for kind in ("table", "network"):
            for arm in ARMS:
                for who in WHO:
                    for s in (1, 2):
                        for t in KEPT:
                            x = math.exp(base + (arm == "b") * (t1_ + own) + noise * rng.normal())
                            h = t2_ if arm == "a" else 0.1
                            rows.append(dict(kind=kind, arm=arm, game=g, who=who, seed=s, t=t, as_is=x, exact=x / math.exp(h), nofold=x / 1.05, exact_low=x / math.exp(h * 0.75), exact_high=x / math.exp(h * 0.25), exact_now=x, rare=500, safe=100, safe_rare=60, rare_now=500,
                                             rare_low=300, fold_rare=0.2, fold_common=0.01, now_low=0.3, now_high=0.01, n_now_low=40, n_now_high=60, late_low=0.25, late_high=0.02, n_late_low=40, n_late_high=60, even_low=0.4, even_high=0.35))
    return pd.DataFrame(rows)


def test():
    ok, ln = [], math.log
    near = lambda a, b, by=1e-9: abs(a - b) < by                            # noqa: E731
    rng = np.random.default_rng(5)
    # the lines alone, from both sides
    ok += [judge_t1(*x) == w for x, w in (((0.8, 0.7, 0.99), "holds"), ((0.8001, 0.7, 0.99), "between"), ((0.8, 0.7, 1.0), "between"), ((0.3, 0.1, 1.01), "between"), ((1.0, 0.81, 1.3), "against"), ((0.9999, 0.81, 1.3), "between"), ((1.0, 0.8, 1.3), "between"),
                                          ((2.0, 0.79, 4), "between"), ((0.3, 0.2, 0.5), "holds"), ((3, 2, 4), "against"), ((0.9, 0.85, 0.95), "between"))]
    ok += [judge_t2(x) == w for x, w in ((1.2, "networks"), (1.2001, "between"), (1.5, "tables"), (1.4999, "between"), (0.9, "networks"), (3.2, "tables"))]
    # the lines through the whole analysis
    for e, w in ((ln(0.8) - 1e-6, "holds"), (ln(0.8) + 1e-6, "between"), (-1e-6, "between"), (1e-6, "against"), (ln(0.3), "holds"), (ln(2), "against")):
        x = t1(made(rng, e))
        ok += [x["verdict"] == w, near(x["value"], math.exp(e)), near(x["means"][0][0], math.exp(e)), x["means"][1] == (10 if e < 0 else 0)]
    for h, w in ((ln(1.2) - 1e-6, "networks"), (ln(1.2) + 1e-6, "between"), (ln(1.5) - 1e-6, "between"), (ln(1.5) + 1e-6, "tables"), (ln(3.21), "tables"), (0.0, "networks")):
        x = t2(made(rng, 0, h))
        ok += [x["verdict"] == w, near(x["value"], math.exp(h)), x["games"] == (10 if h >= ln(1.5) else 0), x["runs"] == 2 * x["games"]]
    # bands that decide: a clear mean, but games that differ so much that the band crosses the other line
    wide = made(rng, 0)
    for direction, w in ((-1, "between"), (1, "between")):
        d = wide.copy()
        hit = (d.arm == "b") & (d.kind == "table")
        d.loc[hit, "as_is"] = d[hit].as_is * np.exp(direction * np.where(d[hit].game < 5, 2.0, -1.5))
        x = t1(d)
        ok += [x["verdict"] == w, near(ln(x["value"]), 0.25 * direction), x["band"][0] < 0.8 and x["band"][1] > 1]
    # seeds, passes, kinds and policies by hand
    d = made(rng, ln(0.7), ln(1.3))
    z = d.copy()
    here = (z.kind == "table") & (z.who == "last") & (z.game == 3) & (z.seed == 2)
    z.loc[here & (z.arm == "b") & (z.t == 980), "as_is"] *= 4               # the stage's mean doubles in one of 20 runs
    ok += [near(ln(t1(z)["value"]), ln(0.7) + ln(2) / 20), near(t1(z, "own")["value"], 0.7), near(t1(z, kind="network")["value"], 0.7)]
    z = d.copy()
    z.loc[here & (z.arm == "a") & (z.t == 1000), "exact"] *= math.exp(-1)
    ok += [near(ln(t2(z)["value"]), ln(1.3) + 1 / 20), t2(z)["games"] == 1, t2(z)["runs"] == 1, near(t2(z, "reach")["value"], 1.3), near(t2(z, kind="network")["value"], 1.3), near(t2(z, arm="b")["value"], math.exp(0.1))]
    z = d.copy()
    z.loc[~z.t.isin(STAGE), "as_is"] *= 7                                   # nothing else counts
    ok += [near(t1(z)["value"], 0.7), near(t2(z)["value"], 1.3)]
    # ratio of the means against the mean ratio, by hand
    a, b = (pd.Series(x, index=pd.MultiIndex.from_tuples([(g, s) for g in (0, 1) for s in (1, 2)], names=["game", "seed"])) for x in ((0.1, 0.1, 0.4, 0.4), (0.2, 0.2, 0.1, 0.1)))
    ok += [near(of_means(b, a)[0][0], 0.6), of_means(b, a)[1] == 1, near(ratio(b, a).mean(), (ln(2) + ln(0.25)) / 2)]
    # bands: as wide as they should be, the same every time, over the truth about as often as with ten games
    x = rng.normal(size=400)
    v = mean_and_band(x)
    ok += [near((ln(v[2]) - ln(v[1])) / 2 / (x.std() / 20), 1.645, 0.06), mean_and_band(x) == v]
    hit = sum(x["band"][0] < 0.7 < x["band"][1] for x in (t1(made(np.random.default_rng(k), ln(0.7), noise=0.15, spread=0.3)) for k in range(60)))
    ok.append(42 <= hit <= 59)
    # never learned or forgotten
    ok += [never_learned([1.5, 1.6, 1.65]), not never_learned([1.5, 1.4, 1.66]), not never_learned([1.49, 1.5, 1.6]), never_learned([4, 3, 2]), not never_learned([1.0, 2, 3])]
    # the page: what goes in has to come out in the right cell
    d = made(rng, ln(0.7), ln(1.6))
    out, stored = build(d)
    row = lambda start, k=0: [c.strip() for c in [x for x in out if x.startswith(start)][k].split("|")[1:-1]]      # noqa: E731
    ok += [row("| **T1.**")[1].startswith("**0.70**"), row("| **T1.**")[3] == WORDS["T1"]["holds"], row("| **T2.**")[1].startswith("**1.60**"), row("| **T2.**")[3] == WORDS["T2"]["tables"], any("never learned" in x for x in out), stored["T2"]["verdict"] == "tables",
           row("| T1 |")[2] == "0.70 to 0.70", row("| T2 |")[2] == "1.60 to 1.60"]
    ok += [not any("never learned rather" in x for x in build(made(rng, 0, ln(1.1)))[0])]
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers; the band covers the truth in {hit} of 60 made-up follow-ups" + ("" if all(ok) else f"; not: {[i for i, x in enumerate(ok) if not x]}"))
    return all(map(bool, ok))


# ---------------------------------------------------------------- the page


def grid(head, rows):
    return ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def span(v, digits=2):
    return f"{v[0]:.{digits}f} ({v[1]:.{digits}f} to {v[2]:.{digits}f})"


def geo(x):
    return math.exp(np.log(x).mean())


def build(scores):
    """The page's lines and the numbers the second count is compared with"""
    games, T = list(dict.fromkeys(scores.game)), "table"
    one, two = t1(scores), t2(scores)
    course = {(k, arm): factors(scores, k, arm) for k in (T, "network") for arm in ARMS}
    out = ["# Follow-up F1: a table on topic 55's games", "", "Written by `experiments/f1_tables.py tables`; how every number is made is described there. Table runs: `f1_learn.py`. Networks: topic 55's stored runs, scored again with the same code. "
           "*Error:* NashConv over the payoff range. *Last stage:* mean error after passes 960, 980 and 1,000. *Mean:* geometric, over ten games and two seeds. *Band:* 90%, by redrawing the games. *Arms:* "
           + "; ".join(f"**{a}** pull {s}" for a, s in SETTING.items()) + ".", "", "## Verdicts", ""]
    out += grid(["", "Result (band)", "Lines", "Then the page says"], [
        ["**T1.** Error of b over a, tables, last policy", f"**{one['value']:.2f}** ({one['band'][0]:.2f} to {one['band'][1]:.2f})", "at most 0.8 with a band below 1; at least 1 with a band above 0.8", WORDS["T1"][one["verdict"]]],
        ["**T2.** Hole factor of arm a, tables, last policy", f"**{two['value']:.2f}** ({two['band'][0]:.2f} to {two['band'][1]:.2f})", "at most 1.2; at least 1.5", WORDS["T2"][two["verdict"]]]])
    f = course[T, "a"]
    if two["verdict"] == "tables":
        out += [f"*Never learned or forgotten (amendment 4)?* Arm a's factor is {f[0]:.2f} after pass 100, at most {max(f[1:]):.2f} later and {f[-1]:.2f} after pass 1,000. " + ("So it is high from the start and doesn't rise: **never learned rather than forgotten.**" if never_learned(f) else "By the rule fixed beforehand (at least 1.5 after pass 100, later never over 1.1 times that) this isn't simply *never learned*."), ""]
    rows = []
    for who, name in WHO.items():
        x, y = t1(scores, who), t2(scores, who)
        rows.append([name, span((x["value"], *x["band"])), span(x["means"][0]), f"{x['means'][1]} of {len(games)}", span((y["value"], *y["band"])), f"{y['games']} of {len(games)}, {y['runs']} of {2 * len(games)}"])
    for who in ("last", "own"):
        x, y = t1(scores, who, "network"), t2(scores, who, "network")
        rows.append([f"*networks, {WHO[who]}*", span((x["value"], *x["band"])), span(x["means"][0]), f"{x['means'][1]} of {len(games)}", span((y["value"], *y["band"])), f"{y['games']} of {len(games)}, {y['runs']} of {2 * len(games)}"])
    out += ["### Beside the lines: ratio of mean errors, averaged policies, networks", ""] + grid(["Policy", "T1: b over a, geometric", "Ratio of the mean errors", "Games with a lower error in b", "T2: hole factor of arm a", "Games and runs at 1.5 or more"], rows)

    rows, less = [], {}
    for n, f_, x in (("T1", t1, one), ("T2", t2, two)):
        less[n] = {g: f_(scores[scores.game != g]) for g in games}
        v = [y["value"] for y in less[n].values()]
        rows.append([n, f"{x['value']:.2f}", f"{min(v):.2f} to {max(v):.2f}", ", ".join(f"{w} {[y['verdict'] for y in less[n].values()].count(w)} times" for w in dict.fromkeys(y["verdict"] for y in less[n].values())), ", ".join(str(g) for g, y in less[n].items() if y["verdict"] != x["verdict"]) or "none"])
    out += ["### With one game left out", ""] + grid(["", "All games", "Range of the ten values", "Verdicts", "Games without which it changes"], rows)
    seeds = {n: {s: f_(scores[scores.seed == s]) for s in (1, 2)} for n, f_ in (("T1", t1), ("T2", t2))}
    out += ["### The two seeds apart", ""] + grid(["", "Seed 1", "Seed 2"], [[n, *(f"{span((x['value'], *x['band']))}, {x['verdict']}" for x in v.values())] for n, v in seeds.items()])

    # side by side
    rows = []
    for k in (T, "network"):
        for arm in ARMS:
            d = pick(scores, k, arm)
            h = {t: ln_holes(scores, k, arm, t=t) >= math.log(1.5) for t in (900, 1000)}
            y = t2(scores, kind=k, arm=arm)
            rows.append([f"{k} **{arm}**", *(f"{geo(d[d.t == t].as_is):.4f}" for t in (100, 300, 500, 1000)), f"**{geo(stage(scores, k, arm)):.4f}**", f"{geo(stage(scores, k, arm, 'own')):.4f}", f"{geo(stage(scores, k, arm, 'reach')):.4f}" if len(pick(scores, k, arm, "reach")) else "",
                         span((y["value"], *y["band"])), f"{int(h[1000].sum())}, {int((h[900] & h[1000]).sum())}", f"{geo(stage(scores, k, arm, column='exact')):.4f}", f"{geo(stage(scores, k, arm, column='nofold')):.4f}"])
    out += ["## Tables and networks side by side", ""] + grid(["Arm", "Error at pass 100", "300", "500", "1,000", "Last stage", "Own average", "Reach average", "Hole factor", "Runs of 20 at 1.5 or more: at 1,000, at 900 and 1,000", "Last stage, exact play at rare places", "Last stage without folds there"], rows)
    rows = []
    for arm in ARMS:
        for who in ("last", "own"):
            for column, say in (("as_is", "as it is"), ("exact", "exact play at each one's rare places")):
                a, b = stage(scores, "network", arm, who, column), stage(scores, T, arm, who, column)
                m, lower = of_means(a, b)
                rows.append([arm, WHO[who], say, span(mean_and_band(ratio(a, b))), span(m), f"{lower} of {len(games)}"])
    out += ["### Network over table, last stage", ""] + grid(["Arm", "Policy", "Error", "Mean ratio (band)", "Ratio of the mean errors", "Games in which the network is better"], rows)
    rows = []
    for say, x, y in (("c over b (the share taken away at pull 0.1)", "c", "b"), ("c over a", "c", "a")):
        for k in (T, "network"):
            for who in (WHO if k == T else ("last", "own")):
                a, b = stage(scores, k, x, who), stage(scores, k, y, who)
                rows.append([say, k, WHO[who], span(mean_and_band(ratio(a, b))), span(of_means(a, b)[0]), f"{of_means(a, b)[1]} of {len(games)}"])
    out += ["### Arm c (no line)", ""] + grid(["", "", "Policy", "Mean ratio (band)", "Ratio of the mean errors", "Games with a lower error"], rows)

    # by pass
    long = []
    for (k, arm, who, t), d in scores.groupby(["kind", "arm", "who", "t"]):
        long.append(dict(kind=k, arm=arm, who=who, t=t, error=geo(d.as_is), hole_factor=geo(d.as_is / d.exact), added_at_rare=(d.as_is - d.exact).mean(), factor_under_0_1=geo(d.as_is / d.exact_low), factor_0_1_to_1=geo(d.as_is / d.exact_high), runs_open=int((d.as_is / d.exact >= 1.5).sum()),
                         fold_late_under_0_1=pooled(d, "late_low", "n_late_low"), fold_late_from_0_1=pooled(d, "late_high", "n_late_high"), fold_now_under_0_1=pooled(d, "now_low", "n_now_low"), fold_now_from_0_1=pooled(d, "now_high", "n_now_high"),
                         uniform_under_0_1=pooled(d, "even_low", "n_late_low"), uniform_from_0_1=pooled(d, "even_high", "n_late_high"), places_late_under_0_1=int(d.n_late_low.sum()), places_late_from_0_1=int(d.n_late_high.sum()), places_now_under_0_1=int(d.n_now_low.sum()), places_now_from_0_1=int(d.n_now_high.sum())))
    long = pd.DataFrame(long)
    at = long.set_index(["kind", "arm", "who", "t"]).sort_index()
    kinds = [(k, arm) for k in (T, "network") for arm in ARMS]
    out += ["## By pass", "", "### Error, mean over games and seeds (picture: `f1-course.png`)", ""]
    head = [f"table {a}" for a in ARMS] + [f"table {a}, {w} average" for w in ("own", "reach") for a in ARMS] + [f"network {a}" for a in ARMS]
    keys = [(T, a, "last") for a in ARMS] + [(T, a, w) for w in ("own", "reach") for a in ARMS] + [("network", a, "last") for a in ARMS]
    cell = lambda key, t, c, form: form(at.loc[(*key, t), c]) if (*key, t) in at.index else ""                     # noqa: E731
    out += grid(["Pass", *head], [[f"{t:,}", *(cell(x, t, "error", lambda v: f"{v:.4f}") for x in keys)] for t in KEPT])
    out += ["### Hole factor of the last policy, and in brackets the runs of 20 at 1.5 or more", "", "The rare places are each arm's own (passes 800 to 1,000) at every pass. A factor early on is measured against a larger error elsewhere, so the *error added* at these places stands beside it (error minus that with exact play there, plain mean).", ""]
    out += grid(["Pass", *(f"{k} {a}" for k, a in kinds), *(f"added, {k} {a}" for k, a in kinds)],
                [[f"{t:,}", *(f"{at.loc[(k, a, 'last', t), 'hole_factor']:.2f} ({at.loc[(k, a, 'last', t), 'runs_open']})" for k, a in kinds), *(f"{at.loc[(k, a, 'last', t), 'added_at_rare']:.4f}" for k, a in kinds)] for t in HUNDREDS])
    out += ["### The same by visits: exact play only at rare places with a median under 0.1 visits a pass, and only at those with 0.1 to 1", ""]
    out += grid(["Pass", *(f"{k} {a}, {w}" for k, a in kinds for w in ("under 0.1", "0.1 to 1"))], [[f"{t:,}", *(f"{at.loc[(k, a, 'last', t), c]:.2f}" for k, a in kinds for c in ("factor_under_0_1", "factor_0_1_to_1"))] for t in HUNDREDS])
    pc = lambda v: "" if math.isnan(v) else f"{100 * v:.1f}%" if v >= 0.0995 else f"{100 * v:.2f}%"                 # noqa: E731
    out += ["### Folded hands that can't lose, last policy", "", "Mean probability of the fold over all safe places of all runs. *Safe:* the fold is legal, the call ends the game, and every game that ends right after it pays the caller at least 0. *Under 0.1:* the geometric mean of the run's own visits at passes 300, 400 ... 1,000 is under 0.1 a pass, so the "
            "groups are the same at every pass. *Uniform* is what play before any learning folds there.", ""]
    n = lambda k, a, c: f"{at.loc[(k, a, 'last', 1000), c] / (2 * len(games)):.0f}"                                    # noqa: E731
    out += grid(["Pass", *(f"{k} {a}, {w}" for k, a in kinds for w in ("under 0.1", "from 0.1"))],
                [["places a run", *(n(k, a, c) for k, a in kinds for c in ("places_late_under_0_1", "places_late_from_0_1"))], ["*uniform*", *(pc(at.loc[(k, a, "last", 1000), c]) for k, a in kinds for c in ("uniform_under_0_1", "uniform_from_0_1"))]]
                + [[f"{t:,}", *(pc(at.loc[(k, a, "last", t), c]) for k, a in kinds for c in ("fold_late_under_0_1", "fold_late_from_0_1"))] for t in HUNDREDS])
    out += ["The same with groups by the visits in this very pass:", ""] + grid(["Pass", *(f"{k} {a}, {w}" for k, a in kinds for w in ("under 0.1", "from 0.1"))], [[f"{t:,}", *(pc(at.loc[(k, a, "last", t), c]) for k, a in kinds for c in ("fold_now_under_0_1", "fold_now_from_0_1"))] for t in HUNDREDS])
    out += ["The tables' averaged policies after pass 1,000 (groups by their own visits):", ""] + grid(["Policy", *(f"{a}, {w}" for a in ARMS for w in ("under 0.1", "from 0.1"))], [[WHO[w], *(pc(at.loc[(T, a, w, 1000), c]) for a in ARMS for c in ("fold_late_under_0_1", "fold_late_from_0_1"))] for w in ("last", "own", "reach")])

    # game by game
    hole = {x: np.exp(by_game(ln_holes(scores, *x))) for x in kinds}
    last = {x: np.exp(by_game(np.log(stage(scores, *x)))) for x in kinds}
    out += ["## Game by game", "", "Both seeds' mean (of the logs): error of the last stage and hole factor after pass 1,000, last policy.", ""]
    out += grid(["Game", *(f"error, {k} {a}" for k, a in kinds), *(f"factor, {k} {a}" for k, a in kinds), "T1's ratio, tables"], [[g, *(f"{last[x][g]:.4f}" for x in kinds), *(f"{hole[x][g]:.2f}" for x in kinds), f"{last[T, 'b'][g] / last[T, 'a'][g]:.2f}"] for g in games])
    both = lambda x: dict(value=x["value"], band=list(x["band"]), verdict=x["verdict"])                               # noqa: E731
    stored = dict(T1=both(one) | dict(means=[*one["means"][0]]), T2=both(two), others={f"{n} {who}": both(f_(scores, who)) for n, f_ in (("T1", t1), ("T2", t2)) for who in ("own", "reach")}, c=both(t2(scores, arm="c")), b=both(t2(scores, arm="b")),
                  less={n: {str(g): y["value"] for g, y in v.items()} for n, v in less.items()}, seeds={n: {str(s): y["value"] for s, y in v.items()} for n, v in seeds.items()}, factors={f"{k} {a}": v for (k, a), v in course.items()},
                  stage={f"{k} {a}": geo(stage(scores, k, a)) for k, a in kinds})
    build.long = long
    return out, stored


def picture(course, path):
    """Mean error by pass of the last policy: colour is the arm, solid with filled marks the table, dashed with open marks the network"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    colours, marks, ink, soft = dict(a="#257de0", b="#f47230"), dict(a="o", b="s"), "#191919", "#666666"
    names = {("table", "a"): "Table, pull 0.045 (a)", ("table", "b"): "Table, pull 0.1 (b)", ("network", "a"): "Network, pull 0.045 (a)", ("network", "b"): "Network, pull 0.1 (b)"}
    fig, ax = plt.subplots(figsize=(9.4, 5.4), dpi=160)
    fig.subplots_adjust(left=0.085, right=0.69, top=0.86, bottom=0.12)
    ends, all_ = [], []
    for (k, a), name in names.items():
        d = course[(course.kind == k) & (course.arm == a) & (course.who == "last")]
        x = np.exp(np.log(d.level).groupby(d.t).mean()).sort_index()
        table = k == "table"
        ax.plot(x.index, x, color=colours[a], lw=2, ls="-" if table else (0, (4, 2)), solid_capstyle="round", zorder=3)
        m = x[x.index % 100 == 0]
        ax.plot(m.index, m, marks[a], color=colours[a], mfc=colours[a] if table else "white", mec="white" if table else colours[a], ms=8, mew=1.5, zorder=4, ls="none", clip_on=False)
        ends.append((float(x.loc[1000]), k, a, name))
        all_ += x.tolist()
    ax.set_yscale("log")
    low, high = min(all_) / 1.25, max(all_) * 1.15
    ax.set_ylim(low, high)
    ax.set_xlim(0, 1000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.yaxis.set_major_locator(FixedLocator([y for y in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5) if low < y < high]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}%"))
    ax.grid(axis="y", color="#e4e4e4", lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=soft, length=0, labelsize=10)
    ax.set_xlabel("Training pass", color=soft, fontsize=10.5)
    ax.set_ylabel("Error (NashConv, share of the payoff range)", color=soft, fontsize=10.5)
    ends.sort()
    a0, a1 = map(math.log, ax.get_ylim())
    place = [(math.log(y) - a0) / (a1 - a0) for y, *_ in ends]
    at = place[:]
    for _ in range(200):
        for k in range(len(at) - 1):
            if (gap := 0.055 - (at[k + 1] - at[k])) > 0:
                at[k], at[k + 1] = at[k] - gap / 2, at[k + 1] + gap / 2
    for (y, k, a, name), p, q in zip(ends, place, at):
        ax.annotate("", xy=(1.012, p), xytext=(1.04, q), xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.8), annotation_clip=False)
        ax.plot([1.055], [q], marks[a], color=colours[a], mfc=colours[a] if k == "table" else "white", mec="white" if k == "table" else colours[a], ms=8, mew=1.5, transform=ax.transAxes, clip_on=False)
        ax.text(1.075, q, f"{name}, {100 * y:.2f}%", transform=ax.transAxes, va="center", color=ink, fontsize=10)
    fig.text(0.085, 0.945, "Error by training pass: tables against small networks", color=ink, fontsize=13.5, weight="bold")
    fig.text(0.085, 0.9, "Last policy, geometric mean of ten games and two seeds each. Lower is better. Solid: tables, dashed: networks.", color=soft, fontsize=10)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def read():
    import csv
    seeds = [int(r["seed"]) for r in csv.DictReader(open(RESULTS / "t55-games.csv")) if r["dropped"] == ""]
    places = {"table": (HOME / "scores", HOME / "parts"), "network": (HOME / "netscores", HOME.parent / "t55/parts")}
    if missing := [f"{k} {s}-{a}" for k, (x, _) in places.items() for s in seeds for a in ARMS if not (x / f"{s}-{a}.csv").exists()]:
        raise SystemExit(f"{len(missing)} parts are missing, nothing is opened: {missing[:4]}")
    scores, course, seconds = [], [], []
    names = dict(net="last", avg="own", begun="reach")
    for k, (x, y) in places.items():
        for a in ARMS:
            for s in seeds:
                scores.append(pd.read_csv(x / f"{s}-{a}.csv").assign(kind=k, arm=a, game=s))
                c = pd.read_csv(y / f"{s}-{a}.csv")
                seconds.append(dict(kind=k, arm=a, seconds=c.seconds.iloc[0]))
                parts = [c[["seed", "t", "level"]].assign(who="last"), c[["seed", "t", "average"]].dropna().rename(columns=dict(average="level")).assign(who="own")]
                if k == "table":
                    parts.append(pd.read_csv(y / f"{s}-{a}-begun.csv").rename(columns=dict(begun="level")).assign(who="reach"))
                course.append(pd.concat(parts).assign(kind=k, arm=a, game=s))
    scores, course = pd.concat(scores, ignore_index=True), pd.concat(course, ignore_index=True)
    scores["who"] = scores.who.map(names)
    n = scores.groupby(["kind", "arm", "who"]).size()
    assert (n.xs("last", level="who") == 280).all() and (n.xs("own", level="who") == 260).all() and (n.xs("reach", level="who") == 280).all() and len(n) == 15
    both = scores.merge(course, on=["kind", "arm", "game", "who", "seed", "t"])
    assert len(both) == 20 * (3 * 11 + 3 * 11 + 3 * 10 + 3 * 10 + 3 * 11) and np.allclose(both.as_is, both.level, rtol=1e-12, atol=0), "scores and readings differ"
    old = pd.read_csv(RESULTS / "t55-scores.csv.gz")
    old = old[old.arm.isin(list(ARMS))].assign(who=lambda d: d.who.map(names)).merge(scores[scores.kind == "network"], on=["arm", "game", "who", "seed", "t"], suffixes=("_old", ""))
    assert len(old) == 1620 and all(np.array_equal(old[c], old[c + "_old"], equal_nan=True) for c in ("as_is", "exact", "nofold", "exact_now", "rare", "safe_rare", "fold_rare")), "the networks' scores aren't topic 55's"
    return scores, course, pd.DataFrame(seconds)


def tables():
    if not test():
        raise SystemExit("the analysis fails its own test")
    scores, course, seconds = read()
    out, stored = build(scores)
    here = RESULTS / "f1"
    scores.to_csv(f"{here}-scores.csv.gz", index=False)
    course.to_csv(f"{here}-course.csv.gz", index=False)
    build.long.to_csv(f"{here}-by-pass.csv", index=False)
    Path(f"{here}-verdicts.json").write_text(json.dumps(stored, indent=1))
    picture(course, f"{here}-course.png")
    import f1_look                                                          # added after the verdicts were known
    out += f1_look.section()
    s = seconds.groupby(["kind", "arm"]).seconds.mean()
    out += ["## Cost", "", "Core-seconds a run: " + ", ".join(f"{k} {a} {x:.0f}" for (k, a), x in s.items()) + "."]
    Path(f"{here}-tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "tables"):
        sys.exit(__doc__)
    began = time.time()
    ok = test() if what == "test" else tables()
    (HOME / "cpu" / f"{int(began)}-{what}.json").write_text(json.dumps(dict(what=what, wall=time.time() - began, cpu=time.process_time())))
    sys.exit(ok is False)
