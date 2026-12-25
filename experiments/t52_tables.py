"""Topic 52: the first check, the control, the noise line and P1 from the finished runs, and the tables

    python experiments/t52_tables.py test       the analysis on made-up numbers
    python experiments/t52_tables.py check      results/t52-check.csv; HOME/choice.json if a setting passes
    python experiments/t52_tables.py control    results/t52-control.csv; HOME/control.json
    python experiments/t52_tables.py main       results/t52-effects.csv, t52-verdicts.json, t52-runs.csv.gz, t52-tables.md; refuses unless every run is there and `test` holds
(`spread` is called by t52_runs.py first: it prints the spread between games and nothing else.)

Written before any run of the topic was looked at. The plan's words are in research_topics_5/52-disguises.md in claude-scratch; what they leave open is fixed here.

ERROR: NashConv over the payoff range, mean over the 64 unseen disguises (with one disguise, that one), of the averaged weights unless another policy is named.
LEVEL of a trunk: geometric mean of the error over rounds 700, 710, ... 800, then over the seeds.
GAUGE: sum of `own` over sum of `other`, rounds 710 to 800 and both seeds, twenty updates. If the sum of `other` isn't above zero it counts as over 5 (infinite here).
A SETTING PASSES if in both games the gauge with new disguises is over 5 and at least twice that with one disguise, and the level with new disguises is at most half of uniform play's.
If several pass: the one with the lowest geometric mean of both games' levels with new disguises.
CONTROL: level with four passes over level with one, new disguises, geometric mean over ten games. At least 1.3: the family shows it. At most 1.05: it doesn't, and the easing test isn't run.
EFFECT of a game: ln of the median error over rounds 20, 40, ... 100 of the second part, `pull+share` over `keep`, mean of the seeds. P1'S DIFFERENCE: that with new disguises minus that with one.
NOISE LINE: exp(1.96 * s / sqrt(20)), s the standard deviation of P1's difference over the first five games; above 1.5 the topic stops.
P1 holds if the mean difference is at least ln 1.5 to either side and its 90% band (10,000 redrawings of the games, numpy's default_rng(52)) leaves out no difference. It is against if the
mean is at most ln 1.15 to either side and the band lies wholly inside 1/1.5 to 1.5 (as in topics 49 and 51; a band that leaves out 1 can't speak for "no difference"). Else undecided.
"""

import json
import math
import sys

sys.dont_write_bytecode = True

import t52_games as S

import numpy as np
import pandas as pd

HOME, RESULTS = S.HOME, S.RESULTS
LINES = dict(gauge=5, twice=2, half=0.5, control=(1.3, 1.05), noise=1.5, p1=(1.5, 1.15), pull=1.5)
LATE, UPDATES, JUDGED = range(700, 801, 10), range(710, 801, 10), (20, 40, 60, 80, 100)
KEYS = ["game", "wear", "games", "width", "passes", "seed"]


# ---------------------------------------------------------------- the analysis, from frames alone
# trunks: KEYS, t, what (last, avg, uniform, spread, own, other), value, second (nofold; counts for own and other). branches: the same and part, branch


def geo(x):
    return math.exp(np.mean(np.log(np.asarray(x, float))))


def band(x):
    x = np.asarray(x, float)
    return tuple(np.quantile(x[np.random.default_rng(52).integers(len(x), size=(10_000, len(x)))].mean(1), (0.05, 0.95)))


def levels(trunks, who="avg", column="value"):
    """ln of the level by run"""
    d = trunks[(trunks.what == who) & trunks.t.isin(LATE)]
    assert (d.groupby(KEYS).size() == len(LATE)).all()
    return np.log(d[column].astype(float)).groupby([d[k] for k in KEYS]).mean()


def gauges(trunks, by=()):
    """own over other, summed over updates and seeds"""
    d = trunks[trunks.what.isin(["own", "other"]) & trunks.t.isin(UPDATES)]
    s = d.groupby([*KEYS[:-1], *by, "what"]).value.sum().unstack("what")
    return (s.own / s.other).where(s.other > 0, np.inf)


def judge_check(trunks):
    """One row a setting and game, and the setting that is taken (or None)"""
    g, lv = gauges(trunks), levels(trunks).groupby(KEYS[:-1]).mean()
    even = trunks[trunks.what == "uniform"].groupby("game").value.first()
    rows = []
    for (n, w), _ in trunks.groupby(["games", "width"]):
        for game in even.index:
            k = lambda wear: (game, wear, n, w, 4)                          # noqa: E731
            r = dict(games=n, width=w, game=game, gauge_new=g[k("new")], gauge_one=g[k("one")], level_new=math.exp(lv[k("new")]), level_one=math.exp(lv[k("one")]), uniform=even[game])
            r |= dict(over=r["gauge_new"] > LINES["gauge"], twice=r["gauge_new"] >= LINES["twice"] * r["gauge_one"], learned=r["level_new"] <= LINES["half"] * r["uniform"])
            rows.append(r | dict(passes=r["over"] and r["twice"] and r["learned"]))
    d = pd.DataFrame(rows)
    good = [(geo(x.level_new), k) for k, x in d.groupby(["games", "width"]) if x.passes.all()]
    return d, min(good)[1] if good else None


def judge_control(trunks, wear="new", who="avg", column="value"):
    """ln(four passes over one) by game, and the verdict on their mean"""
    lv = levels(trunks[trunks.wear == wear], who, column).groupby(["game", "passes"]).mean().unstack("passes")
    x = lv[4] - lv[1]
    ratio, (shows, not_) = math.exp(x.mean()), LINES["control"]
    return x, "shows it" if ratio >= shows else "doesn't show it" if ratio <= not_ else "in between"


def effects(branches, who="avg", column="value"):
    """By game and disguise setting: ln of the eased branch's error over the kept one's, seeds averaged; and by seed"""
    d = branches[(branches.part == "second") & (branches.what == who) & branches.t.isin(JUDGED)]
    x = np.log(d[column].astype(float).groupby([d.game, d.wear, d.seed, d.branch]).median()).unstack("branch")
    assert not x.isna().any().any()
    x = x["pull+share"] - x["keep"]
    return x.groupby(["game", "wear"]).mean().unstack("wear"), x


def judge(diff):
    m, (low, high) = float(np.mean(diff)), band(diff)
    holds, against = (math.log(v) for v in LINES["p1"])
    verdict = "holds" if abs(m) >= holds and (low > 0 or high < 0) else "against" if abs(m) <= against and -holds < low and high < holds else "undecided"
    return dict(factor=math.exp(m), low=math.exp(low), high=math.exp(high), verdict=verdict, direction="easing is worse with new disguises" if m > 0 else "easing is worse with one disguise")


def noise(diff):
    s = float(np.std(np.asarray(diff, float), ddof=1))
    return s, math.exp(1.96 * s / math.sqrt(2 * S.WANTED))


def pulls(trunks):
    """The pull in payoffs by game and setting: 0.1 times the advantages' spread, geometric mean over rounds 701 to 800 and the seeds"""
    d = trunks[(trunks.what == "spread") & (trunks.t > 700)]
    return np.exp(np.log(0.1 * d.value).groupby([d.game, d.wear]).mean()).unstack("wear")


# ---------------------------------------------------------------- made-up numbers


def made_up(effect, seed=0, wobble=0.0, games=20, four=1.4, spread=(1.0, 1.0), nofold=None):
    """Runs whose answers are known: ln effect of easing by setting, four passes' factor, the spreads' sizes"""
    r, trunks, rows = np.random.default_rng(seed), [], []
    for g in range(games):
        shift = r.normal(0, wobble)
        for i, wear in enumerate(("new", "one")):
            for s in (1, 2):
                k = dict(game=f"g{g:02d}", wear=wear, games=1000, width=64, seed=s)
                base = math.exp(r.normal(-4, 1))
                for p in (1, 4):
                    f = four if p == 4 and wear == "new" else 1.0
                    trunks += [k | dict(passes=p, t=t, what="avg", value=base * f * math.exp(0.3 * (-1) ** (t // 10)) if t not in (800,) else base * f, second=base) for t in LATE]
                    trunks += [k | dict(passes=p, t=t, what="spread", value=spread[i] if t > 700 else 99.0, second=None) for t in (1, 700, 701, 750, 800)]
                for b in ("keep", "pull+share"):
                    e = (effect[i] + (shift if i == 0 else 0) + (0.2 if s == 1 else -0.2)) if b != "keep" else 0
                    e2 = nofold[i] if nofold and b != "keep" else e
                    for t, wild in zip((10, *JUDGED), (50, 1, 1, 1, 30, 0.01)):
                        rows.append(k | dict(passes=1, part="second", branch=b, t=t, what="avg", value=base * math.exp(e) * wild, second=base * math.exp(e2) * wild))
                    rows.append(k | dict(passes=1, part="first", branch=b, t=20, what="avg", value=77.0, second=77.0))
                    rows.append(k | dict(passes=1, part="second", branch=b, t=20, what="last", value=55.0, second=55.0))
    return pd.DataFrame(trunks), pd.DataFrame(rows)


def test():
    done = []

    def say(name, ok):
        done.append(bool(ok))
        print("ok  " if ok else "FAIL", name)
    near = lambda a, b, e=1e-9: abs(a - b) < e                               # noqa: E731
    # the check: the first setting passes, every other one fails for one reason, one passes with a higher level
    def runs(n, w, own, other, own1, other1, level):
        out = []
        for game, even in (("a", 1.0), ("b", 0.5)):
            for wear, o, q in (("new", own, other), ("one", own1, other1)):
                for s in (1, 2):
                    k = dict(game=game, wear=wear, games=n, width=w, passes=4, seed=s)
                    out += [k | dict(t=0, what="uniform", value=even, second=even)] + [k | dict(t=t, what="avg", value=level * even * (2 if s == 1 else 0.5), second=0) for t in LATE] + [k | dict(t=300, what="avg", value=9, second=0)]
                    out += [k | dict(t=t, what=x, value=v * (1.5 if t == 710 else 0.5 if t == 720 else 1), second=1) for t in UPDATES for x, v in (("own", o), ("other", q))]
        return out
    cases = {(1, 64): (.6, .1, .29, .1, .4), (2, 64): (.49, .1, .1, .1, .1), (3, 64): (.6, .1, .31, .1, .1), (4, 64): (.6, .1, .1, .1, .51), (5, 64): (.1, -.01, .29, .1, .45), (6, 64): (.6, .1, .1, -.1, .1)}
    d, took = judge_check(pd.DataFrame([r for (n, w), c in cases.items() for r in runs(n, w, *c)]))
    good = {k: bool(x.passes.all()) for k, x in d.groupby(["games", "width"])}
    say("check: passes, and each condition alone stops it", good == {(1, 64): True, (2, 64): False, (3, 64): False, (4, 64): False, (5, 64): True, (6, 64): False} and took == (1, 64))
    x = d[(d.games == 1) & (d.game == "b")].iloc[0]
    say("check: gauge and level as put in", near(x.gauge_new, 6) and near(x.gauge_one, 2.9) and near(x.level_new, .2) and d[(d.games == 5)].gauge_new.eq(np.inf).all())
    d2 = pd.DataFrame([r for r in runs(1, 64, *cases[1, 64])])
    d2.loc[(d2.game == "b") & (d2.what == "own"), "value"] *= 0.8
    say("check: one game isn't enough", judge_check(d2)[1] is None)
    # the control
    for four, want in ((1.31, "shows it"), (1.29, "in between"), (1.06, "in between"), (1.04, "doesn't show it"), (0.5, "doesn't show it")):
        x, v = judge_control(made_up((0, 0), four=four, games=10)[0])
        say(f"control {four}: {want}", v == want and near(math.exp(x.mean()), four))
    x, v = judge_control(made_up((0, 0), four=1.4, games=10)[0], "one")
    say("control: one disguise is kept apart", near(x.mean(), 0))
    # P1
    for eff, wobble, want, words in (((.5, 0), .1, "holds", "new"), ((0, .5), .1, "holds", "one"), ((.39, 0), .0, "undecided", "new"), ((.1, 0), .1, "against", "new"), ((.1, .05), 2.5, "undecided", ""), ((.6, 0), 6, "undecided", ""), ((-1, -1.1), .05, "against", "new")):
        x, by = effects(made_up(eff, wobble=wobble)[1])
        v = judge((x.new - x.one).to_numpy())
        say(f"P1 {eff}, wobble {wobble}: {want}", v["verdict"] == want and words in v["direction"] and (wobble > .2 or abs(math.log(v["factor"]) - eff[0] + eff[1]) < .1))
    x, by = effects(made_up((.7, .2))[1])
    say("effects: medians of rounds 20 to 100, seeds averaged in logarithms", near(x.new.mean(), .7) and near(x.one.mean(), .2) and near(by.xs(1, level="seed").mean(), .65) and len(x) == 20)
    x, _ = effects(made_up((.7, .2), nofold=(.1, .3))[1], column="second")
    say("effects without the folds come from their own column", near(x.new.mean(), .1) and near(x.one.mean(), .3))
    s, reach = noise([1, 2, 3, 4, 5])
    say("noise line", near(s, math.sqrt(2.5)) and near(reach, math.exp(1.96 * math.sqrt(2.5 / 20))))
    p = pulls(made_up((0, 0), spread=(.6, .3))[0].query("passes == 1"))
    say("pull in payoffs, last 100 rounds", near(p.new.mean(), .06) and near(p.one.mean(), .03))
    x = np.random.default_rng(1).normal(0, 1, 20)
    low, high = band(x)
    say("band: about 1.64 standard errors to each side", abs((high - low) / (3.29 * x.std() / math.sqrt(20)) - 1) < 0.05)
    print(f"{sum(done)} of {len(done)} hold")
    return all(done)


# ---------------------------------------------------------------- the finished runs


def read(jobs):
    """The parts' tables, with the setting from their names"""
    out = []
    for path, (_, wear, games, width, passes), _, _ in jobs:
        d = pd.read_csv(path, dtype=dict(what=str))
        out.append(d.assign(wear=wear, games=games, width=width, passes=passes))
    return pd.concat(out, ignore_index=True)


def check():
    import t52_runs as R
    t = read(R.check_jobs())
    d, took = judge_check(t)
    by = gauges(t, by=("seed",)).rename("gauge").reset_index()
    for wear in ("new", "one"):
        for s in (1, 2):
            x = by[(by.wear == wear) & (by.seed == s)].set_index(["games", "width", "game"]).gauge
            d[f"gauge_{wear}_{s}"] = [x[a, b, c] for a, b, c in zip(d.games, d.width, d.game)]
    last = np.exp(levels(t, "last").groupby(KEYS[:-1]).mean())
    d["last_new"], d["last_one"] = ([last[g, w, a, b, 4] for a, b, g in zip(d.games, d.width, d.game)] for w in ("new", "one"))
    d.to_csv(RESULTS / "t52-check.csv", index=False, float_format="%.6g")
    print(d.round(4).to_string(index=False))
    if took:
        (HOME / "choice.json").write_text(json.dumps(dict(setting=[int(x) for x in took])))
    print(f"taken: {took[0]} games a round, width {took[1]}" if took else "no setting passes: the topic ends here")


def control():
    import t52_runs as R
    t = read(R.control_jobs(R.chosen()))
    rows, order = {}, S.games()[:R.CONTROL]
    for wear in ("new", "one"):
        for who, column in (("avg", "value"), ("avg", "second"), ("last", "value")):
            rows[wear, who, "nofold" if column == "second" else "plain"], v = judge_control(t, wear, who, column)
            if (who, column) == ("avg", "value"):
                x = rows[wear, who, "plain"]
                low, high = band(x)
                print(f"{wear}: four passes over one {math.exp(x.mean()):.3f} (90% band {math.exp(low):.2f} to {math.exp(high):.2f}), {(x > 0).sum()} of {len(x)} games above 1" + (f": the family {v}" if wear == "new" else ", no line"))
                if wear == "new":
                    (HOME / "control.json").write_text(json.dumps(dict(ratio=math.exp(x.mean()), low=math.exp(low), high=math.exp(high), verdict=v, go=v != "doesn't show it")))
    d = pd.DataFrame(rows).loc[order]
    d.columns = ["_".join(c) for c in d.columns]
    np.exp(d).to_csv(RESULTS / "t52-control.csv", float_format="%.6g")
    print(np.exp(d).round(3).to_string())
    print("means:", np.exp(d.mean()).round(3).to_dict())


def spread():
    import t52_runs as R
    x, _ = effects(read([j for j in R.main_jobs(R.chosen(), S.games()[:R.FIRST]) if j[1][0] == "branches"]))
    s, reach = noise(x.new - x.one)
    (HOME / "spread.json").write_text(json.dumps(dict(s=s, reach=reach, go=reach <= LINES["noise"])))
    print(f"P1's difference between the first five games: standard deviation {s:.3f}; with 20 games chance reaches {reach:.2f} (line {LINES['noise']}): " + ("the others may run" if reach <= LINES["noise"] else "STOP"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "check", "control", "main"):
        sys.exit(__doc__)
    S.G.idle()
    if what == "main":
        import t52_report
        t52_report.main()
    else:
        dict(test=test, check=check, control=control)[what]()
