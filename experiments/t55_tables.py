"""Topic 55: verdicts and tables from the finished runs

    python experiments/t55_tables.py test       the analysis on made-up numbers
    python experiments/t55_tables.py first      arm a's mean hole factor alone, and whether d and e run -> HOME/go.json
    python experiments/t55_tables.py tables     results/t55-scores.csv.gz, t55-course.csv.gz, t55-verdicts.json, t55-tables.md, t55-course.png; refuses unless every planned run is there and `test` holds

Every number comes from the kept policies (t55_learn.py score) but for the course, which has the readings after every 7th and every 100th pass. ERROR: NashConv over the payoff range. In a game the two
seeds are averaged first, logs for ratios and plain errors for differences. BAND: 5% to 95% of 10,000 redrawings of the games, numpy's default_rng(55).

  HOLE FACTOR   after pass 1,000: the error over that with exact play at the arm's rare places. MEAN: e to the mean of its ln over games and seeds
  STAGES        the mean error after passes 460, 480 and 500, and after 960, 980 and 1,000. The second decides
  P1   arm a's mean hole factor: at least 1.5 holds, at most 1.2 against. No band is asked for
  P2   1 - mean ln(hole factor of b) / mean ln(that of c): at least a half with a band above 0 holds, at most a fifth with a band below a half is against; no verdict if c's mean factor is under 1.65
  P3   d over a, P4 e over a: geometric mean of the games' ratios of the second stage. At most 0.67 with a band below 1 holds, at least 0.87 with a band above 0.67 is against
  STAYS OPEN    a run with a hole factor of at least 1.5 after pass 900 and after pass 1,000 (amendment 15)
  ENDS HIGH     a run whose second stage is over 1.5 times its own best, the lowest mean of three neighbouring readings
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t55_games as S                                                       # first

import numpy as np
import pandas as pd

STAGES = {1: (460, 480, 500), 2: (960, 980, 1000)}
HOLDS, AGAINST, ENOUGH = 1.5, 1.2, 1.65                                    # P1, and what P2 needs of c
LINES, DRAWN, OPEN, HIGH = (0.67, 0.87), 10_000, 1.5, 1.5
RATIOS = {"P3": ("d", "a"), "P4": ("e", "a")}


# ---------------------------------------------------------------- the analysis, from frames alone
# scores: game, arm, who, seed, t, as_is, exact, nofold and more, one row a kept policy. course: game, arm, seed, t, level, average, one row a reading


def redrawn(n):
    return np.random.default_rng(55).integers(n, size=(DRAWN, n))


def band(x):
    x = np.asarray(x, float)
    return tuple(map(float, np.quantile(x[redrawn(len(x))].mean(1), (0.05, 0.95))))


def ln_holes(scores, arm, t=1000, who="net", column="exact"):
    """By game and seed"""
    d = scores[(scores.arm == arm) & (scores.who == who) & (scores.t == t)].set_index(["game", "seed"]).sort_index()
    return np.log(d.as_is / d[column])


def stage(scores, arm, n=2, column="as_is", who="net"):
    """By game and seed"""
    d = scores[(scores.arm == arm) & (scores.who == who) & scores.t.isin(STAGES[n])]
    assert (d.groupby(["game", "seed"]).size() == 3).all()
    return d.groupby(["game", "seed"])[column].mean().sort_index()


def by_game(x):
    return x.groupby("game").mean()


def judge_first(factor):
    return "holds" if factor >= HOLDS else "against" if factor <= AGAINST else "between"


def judge_share(gone, low, high, factor):
    if factor < ENOUGH:
        return "no verdict"
    return "holds" if gone >= 0.5 and low > 0 else "against" if gone <= 0.2 and high < 0.5 else "between"


def judge_ratio(value, low, high):
    return "holds" if value <= LINES[0] and high < 1 else "against" if value >= LINES[1] and low > LINES[0] else "between"


def share_gone(b, c):
    """b, c: mean ln(hole factor) by game"""
    assert list(b.index) == list(c.index)
    b, c = b.to_numpy(float), c.to_numpy(float)
    i = redrawn(len(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        some = 1 - b[i].mean(1) / c[i].mean(1)
    return float(1 - b.mean() / c.mean()), *map(float, np.quantile(some, (0.05, 0.95)))


def ratio(scores, x, y, n=2, column="as_is", who="net"):
    """ln of arm x over arm y by game"""
    a, b = (by_game(np.log(stage(scores, k, n, column, who))) for k in (x, y))
    assert list(a.index) == list(b.index)
    return a - b


def beside(scores, x, y, n=2, column="as_is", who="net"):
    """(ratio of the mean errors, its band), (mean difference, its band), and in how many games x's error is lower"""
    a, b = (by_game(stage(scores, k, n, column, who)).to_numpy() for k in (x, y))
    i = redrawn(len(a))
    return (a.mean() / b.mean(), *np.quantile(a[i].mean(1) / b[i].mean(1), (0.05, 0.95))), ((a - b).mean(), *band(a - b)), int((a < b).sum())


def exp_band(x):
    return math.exp(np.mean(x)), *map(math.exp, band(x))


def verdicts(scores):
    """What the plan asks for, for the arms that are there"""
    arms, out = set(scores.arm), {}
    a = ln_holes(scores, "a")
    v = exp_band(by_game(a))
    out["P1"] = dict(value=v[0], band=v[1:], games=int((by_game(a) >= math.log(OPEN)).sum()), runs=int((a >= math.log(OPEN)).sum()), verdict=judge_first(v[0]))
    if {"b", "c"} <= arms:
        b, c = (by_game(ln_holes(scores, k)) for k in "bc")
        gone, low, high = share_gone(b, c)
        out["P2"] = dict(value=gone, band=(low, high), b=exp_band(b), c=exp_band(c), verdict=judge_share(gone, low, high, math.exp(c.mean())))
    for name, (x, y) in RATIOS.items():
        if {x, y} <= arms:
            v = {n: exp_band(ratio(scores, x, y, n)) for n in STAGES}
            out[name] = dict(value=v[2][0], band=v[2][1:], first=v[1], verdict=judge_ratio(*v[2]), verdict_first=judge_ratio(*v[1]))
    return out


def stays_open(scores, arm):
    x, y = (ln_holes(scores, arm, t) >= math.log(OPEN) for t in (900, 1000))
    return int((x & y).sum()), int(x.sum()), int(y.sum())


def own_best(levels):
    x = np.asarray(levels, float)
    return min((x[k] + x[k + 1] + x[k + 2]) / 3 for k in range(len(x) - 2))


def ends_high(scores, course, arm):
    """By game and seed: the last stage over the run's own best, and the pass of the middle reading of that best"""
    last, rows = stage(scores, arm), {}
    for k, d in course[course.arm == arm].groupby(["game", "seed"]):
        d = d.sort_values("t")
        x = d.level.to_numpy()
        three = (x[:-2] + x[1:-1] + x[2:]) / 3
        rows[k] = last[k] / own_best(x), int(d.t.iloc[int(three.argmin()) + 1])
    return pd.DataFrame(rows, index=["over", "best"]).T


# ---------------------------------------------------------------- made-up numbers


def made(rng, holes, errors=None, noise=0.0, between=0.0, games=S.WANTED):
    """Scores with known ln hole factors and ln errors by arm; `between` is a spread of the arm's effect over games"""
    rows, base = [], rng.normal(-3, 0.5, games)
    for arm, h in holes.items():
        own = between * rng.normal(size=games)
        for g in range(games):
            for s in (1, 2):
                for t in sorted({*range(100, 1001, 100), 460, 480, 960, 980}):
                    for who in ("net", "avg"):
                        x = math.exp(base[g] + (errors or {}).get(arm, 0) + own[g] + noise * rng.normal())
                        rows.append(dict(game=g, arm=arm, who=who, seed=s, t=t, as_is=x, exact=x / math.exp(h + own[g] + noise * rng.normal()), nofold=x * 0.5))
    return pd.DataFrame(rows)


def test():
    ok, near = [], lambda a, b, by=1e-9: abs(a - b) < by                    # noqa: E731
    rng = np.random.default_rng(1)
    ln = math.log
    # known effects come out, without noise exactly
    d = made(rng, dict(a=0.5, b=0.3, c=0.9, d=0.1, e=0.4), dict(d=-0.6, e=-0.05))
    v = verdicts(d)
    ok += [near(v["P1"]["value"], math.exp(0.5)), v["P1"]["verdict"] == "holds", v["P1"]["games"] == 10, v["P1"]["runs"] == 20, near(v["P2"]["value"], 1 - 0.3 / 0.9), v["P2"]["verdict"] == "holds", near(v["P2"]["c"][0], math.exp(0.9)),
           near(v["P3"]["value"], math.exp(-0.6)), v["P3"]["verdict"] == "holds", near(v["P4"]["value"], math.exp(-0.05)), v["P4"]["verdict"] == "against", near(v["P3"]["first"][0], math.exp(-0.6))]
    ok += [set(verdicts(d[d.arm.isin(list("abc"))])) == {"P1", "P2"}, set(verdicts(d[d.arm == "a"])) == {"P1"}]
    # each line of P1 from both sides
    ok += [judge_first(x) == w for x, w in ((1.5, "holds"), (1.4999, "between"), (1.2, "against"), (1.2001, "between"), (0.9, "against"), (4.35, "holds"))]
    # P2: both lines, both bands, and what c has to have
    ok += [judge_share(*x) == w for x, w in (((0.5, 0.01, 0.9, 1.65), "holds"), ((0.4999, 0.01, 0.9, 2), "between"), ((0.5, 0.0, 0.9, 2), "between"), ((0.5, 0.01, 0.9, 1.6499), "no verdict"), ((0.2, -0.5, 0.49, 2), "against"),
                                             ((0.2001, -0.5, 0.49, 2), "between"), ((0.2, -0.5, 0.5, 2), "between"), ((-0.7, -2, 0.1, 2), "against"), ((0.0, -1, 0.4, 1.2), "no verdict"))]
    # P3 and P4
    ok += [judge_ratio(*x) == w for x, w in (((0.67, 0.4, 0.99), "holds"), ((0.6701, 0.5, 0.9), "between"), ((0.67, 0.4, 1.0), "between"), ((0.87, 0.68, 1.1), "against"), ((0.8699, 0.7, 1.0), "between"), ((0.87, 0.67, 1.1), "between"),
                                             ((1.0, 0.7, 1.4), "against"), ((2.0, 0.6, 5), "between"), ((0.29, 0.2, 0.5), "holds"))]
    # a hole factor near P1's line decides from the whole analysis too
    for h, w in ((ln(1.5) + 1e-6, "holds"), (ln(1.5) - 1e-6, "between"), (ln(1.2) + 1e-6, "between"), (ln(1.2) - 1e-6, "against")):
        ok.append(verdicts(made(rng, dict(a=h)))["P1"]["verdict"] == w)
    for e, w in ((ln(0.67) - 1e-6, "holds"), (ln(0.67) + 1e-6, "between"), (ln(0.87) - 1e-6, "between"), (ln(0.87) + 1e-6, "against")):
        ok.append(verdicts(made(rng, dict(a=1, d=1), dict(d=e)))["P3"]["verdict"] == w)
    for b, w in ((0.4999, "holds"), (0.5001, "between"), (0.7999, "between"), (0.8001, "against")):
        ok.append(verdicts(made(rng, dict(a=1, b=b, c=1)))["P2"]["verdict"] == w)
    # seeds and passes by hand: one run's last stage doubled in one pass, one game's hole in one seed
    z = d.copy()
    pick = (z.game == 3) & (z.arm == "d") & (z.who == "net") & (z.seed == 2)
    x0 = z[pick & (z.t == 980)].as_is.iloc[0]
    z.loc[pick & (z.t == 980), "as_is"] = 4 * x0
    ok += [near(ratio(z, "d", "a")[3], -0.6 + ln(2) / 2), near(ratio(z, "d", "a", 1)[3], -0.6), near(verdicts(z)["P3"]["value"], math.exp(-0.6 + ln(2) / 20))]
    z = d.copy()
    pick = (z.game == 4) & (z.arm == "a") & (z.who == "net") & (z.seed == 1)
    z.loc[pick & (z.t == 1000), "exact"] *= math.exp(2)
    ok += [near(ln(verdicts(z)["P1"]["value"]), 0.5 - 2 / 20), verdicts(z)["P1"]["games"] == 9, verdicts(z)["P1"]["runs"] == 19, stays_open(z, "a") == (19, 20, 19), stays_open(z, "d") == (0, 0, 0)]
    # a spike after pass 900 alone or after pass 1,000 alone doesn't stay open; `avg` and other passes change nothing
    z = d.copy()
    z.loc[(z.arm == "d") & (z.who == "net") & (z.seed == 1) & (z.t == 1000), "exact"] /= 9
    z.loc[(z.arm == "d") & (z.who == "net") & (z.seed == 2) & (z.t == 900), "exact"] /= 9
    z.loc[(z.arm == "d") & (z.who == "avg"), "exact"] /= 9
    z.loc[(z.arm == "d") & (z.t == 800), "exact"] /= 9
    ok += [stays_open(z, "d") == (0, 10, 10), stays_open(z, "a") == (20, 20, 20)]
    # beside the ratios, by hand
    one = pd.DataFrame([dict(game=g, arm=k, who="net", seed=s, t=t, as_is=x) for k, values in (("a", (0.1, 0.4)), ("d", (0.2, 0.1))) for g, x in enumerate(values) for s in (1, 2) for t in STAGES[2]])
    r, diff, lower = beside(one, "d", "a")
    ok += [near(r[0], 0.6), near(diff[0], -0.1), lower == 1, near(ratio(one, "d", "a").mean(), (ln(2) + ln(0.25)) / 2), near(diff[1], -0.3), near(diff[2], 0.1)]
    # bands: normal, the same every time, covering the truth about as often as they should with ten games
    x = rng.normal(size=400)
    ok += [near((band(x)[1] - band(x)[0]) / 2 / (x.std() / 20), 1.645, 0.06), band(x) == band(x)]
    hit = sum(low < -0.5 < high for low, high in (band(ratio(made(np.random.default_rng(k), dict(a=0, d=0), dict(d=-0.5), 0.2, 0.3), "d", "a")) for k in range(60)))
    ok += [42 <= hit <= 59]
    # the share's band: a c near 0 in a few games widens it
    b, c = pd.Series([0.6] * 10), pd.Series([8.0] + [0.05] * 9)
    ok += [judge_share(*share_gone(b, c), math.exp(c.mean())) == "between", near(share_gone(pd.Series([1.0, 1]), pd.Series([1.0, 3]))[0], 0.5)]
    # the course
    t = [7 * k for k in range(1, 143)]
    y = pd.DataFrame([dict(game=0, arm="a", seed=s, t=u, level=0.05 if u == 70 else 0.2 if 280 <= u <= 294 else 0.4) for s in (1, 2) for u in t])
    f = pd.DataFrame([dict(game=0, arm="a", who="net", seed=s, t=u, as_is=x) for s, x in ((1, 0.4), (2, 0.2999)) for u in STAGES[2]])
    h = ends_high(f, y, "a")
    ok += [near(own_best([3, 1, 2, 6, 0]), 2), near(h.over.iloc[0], 2), h.best.tolist() == [287, 287], int((h.over > HIGH).sum()) == 1, near(h.over.iloc[1], 1.4995)]
    import t55_report as P
    ok += P.test(made, rng)
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers; the band covers the truth in {hit} of 60 made-up topics" + ("" if all(ok) else f"; not: {[i for i, x in enumerate(ok) if not x]}"))
    return all(map(bool, ok))


# ---------------------------------------------------------------- the real runs


def read(arms):
    import t55_runs as R
    seeds, scores, course = S.draws(), [], []
    if missing := [f"{s}-{a}" for a in arms for s in seeds if not (R.SCORES / f"{s}-{a}.csv").exists()]:
        raise SystemExit(f"{len(missing)} parts are missing, nothing is opened: {missing[:5]}")
    for a in arms:
        for s in seeds:
            scores.append(pd.read_csv(R.SCORES / f"{s}-{a}.csv").assign(game=s, arm=a))
            course.append(pd.read_csv(R.PARTS / f"{s}-{a}.csv")[["seed", "t", "level", "average", "seconds"]].assign(game=s, arm=a))
    scores, course = pd.concat(scores, ignore_index=True), pd.concat(course, ignore_index=True)
    assert (scores[scores.who == "net"].groupby(["game", "arm", "seed"]).size() == 14).all() and (course.groupby(["game", "arm", "seed"]).size() == 151).all()
    # the scores' errors are the trainer's own readings where both exist
    both = scores[scores.who == "net"].merge(course, on=["game", "arm", "seed", "t"])
    assert len(both) == 11 * 2 * len(arms) * len(seeds) and np.allclose(both.as_is, both.level, rtol=1e-12, atol=0), "scores and readings differ"
    return scores, course


def first():
    if not test():
        raise SystemExit("the analysis fails its own test")
    v = verdicts(read("a")[0])["P1"]
    go = v["value"] >= HOLDS
    (S.HOME / "go.json").write_text(json.dumps(dict(go=bool(go), factor=v["value"])))
    print(f"arm a: mean hole factor {v['value']:.4f} (band {v['band'][0]:.2f} to {v['band'][1]:.2f}), at least {OPEN} in {v['games']} of {S.WANTED} games and {v['runs']} of {2 * S.WANTED} runs. P1 {v['verdict']}. d and e {'run' if go else 'are not run'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "first", "tables"):
        sys.exit(__doc__)
    S.G.idle()
    S.pin(*S.CORES)
    meter = S.Meter(f"tables {what}")
    if what == "test":
        sys.exit(not test())
    if what == "first":
        first()
    else:
        if not test():
            raise SystemExit("the analysis fails its own test")
        import t55_report
        t55_report.tables()
