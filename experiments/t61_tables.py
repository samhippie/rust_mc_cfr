"""Topic 61: verdicts from the scored runs (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t61_tables.py test      the analysis on made-up numbers, on both sides of every line
    python experiments/t61_tables.py check     topic 55's stored runs a, b and d in the place of a, b and s, scored by `t61_runs.py old`: its hole factor of a and its b over a have to come out
    python experiments/t61_tables.py stop      arm a alone: its hole factor, and whether the other arms run
    python experiments/t61_tables.py p2        arms a and s alone: whether w runs
    python experiments/t61_tables.py check2    the tables beside the lines from topic 55's networks and follow-up F1's tables: what those topics published has to come out
    python experiments/t61_tables.py all       the verdicts and everything beside them -> results/t61-tables.md, t61-verdicts.json, t61-scores.csv.gz, t61-course.csv.gz

`stop` and `p2` refuse unless `test` and `check` have passed and every run they need is scored.

ERROR: NashConv over the payoff range, of the last policy. HOLE FACTOR, after pass 1,000: the error over that with exact play (UC, under 0.0001) at the arm's rare places, those under 1 visit a pass in its own
self-play (median over passes 800, 900, 1,000 and both seeds). STAGE ERROR: a run's mean over passes 960, 980 and 1,000. MEANS are of logarithms: first a game's two seeds, then the ten games. SHARE GONE of a's
hole in an arm: 1 - mean ln(factor there) / mean ln(factor of a). BAND: 5% to 95% of 10,000 redrawings of the games, numpy's default_rng(61); both arms of a comparison get the same games.

  P1  stage error of b over a          holds: at most 0.67, band under 1       against: 1 and more
  P2  share gone in s                  holds: at least 1/2, band above 0       against: under 1/4
  P3  hole factor of x20 over x        holds: at most 0.8, band under 1        against: 0.95 and more       It doesn't count if x's factor is under 1.2: then x protects by itself (amendment 2)
  P4  share gone in w                  holds: under 1/4                        against: 1/2 and more        w only runs if P2 holds (amendment 11)
  Everything else is `between`.
  STOP    a's hole factor under 1.5: nothing else runs
  x NEAR 1   x's hole factor over a's at 0.85 or more (amendment 3)
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import t61_core as C

import numpy as np
import pandas as pd

DRAWN = 10_000
ALONE = "x protects by itself"


# ---------------------------------------------------------------- the analysis, from one frame: arm, game, seed, t, as_is, exact and more, one row a kept policy


def redrawn(n):
    return np.random.default_rng(61).integers(n, size=(DRAWN, n))


def spread(logs):
    """ln by game -> e to the mean, and the band"""
    x = np.asarray(logs, float)
    return math.exp(x.mean()), *(math.exp(q) for q in np.quantile(x[redrawn(len(x))].mean(1), (0.05, 0.95)))


def by_game(x):
    return x.groupby("game").mean()


def hole(scores, arm, t=1000):
    """ln hole factor by game and seed"""
    d = scores[(scores.arm == arm) & (scores.t == t)].set_index(["game", "seed"]).sort_index()
    assert len(d) and d.index.is_unique
    return np.log(d.as_is / d.exact)


def stage(scores, arm, column="as_is", passes=C.STAGE):
    """ln of the run's mean error by game and seed"""
    d = scores[(scores.arm == arm) & scores.t.isin(passes)].groupby(["game", "seed"])[column].agg(["mean", "size"]).sort_index()
    assert len(d) and (d["size"] == len(passes)).all()
    return np.log(d["mean"])


def minus(a, b):
    a, b = by_game(a), by_game(b)
    assert list(a.index) == list(b.index)
    return a - b


def gone(there, a):
    """Share of a's mean ln hole factor that is gone, and its band"""
    x, y = by_game(there), by_game(a)
    assert list(x.index) == list(y.index)
    x, y = x.to_numpy(float), y.to_numpy(float)
    i = redrawn(len(x))
    with np.errstate(divide="ignore", invalid="ignore"):
        some = 1 - x[i].mean(1) / y[i].mean(1)
    return float(1 - x.mean() / y.mean()), *map(float, np.quantile(some, (0.05, 0.95)))


def judge_p1(value, low, high):
    return "holds" if value <= 0.67 and high < 1 else "against" if value >= 1 else "between"


def judge_p2(value, low, high):
    return "holds" if value >= 0.5 and low > 0 else "against" if value < 0.25 else "between"


def judge_p3(value, low, high, x):
    """x: the hole factor of arm x"""
    return ALONE if x < 1.2 else "holds" if value <= 0.8 and high < 1 else "against" if value >= 0.95 else "between"


def judge_p4(value, low, high):
    return "holds" if value < 0.25 else "against" if value >= 0.5 else "between"


def stops(factor):
    return factor < 1.5


def verdicts(scores):
    """Everything that can be judged with the arms that are there"""
    arms, out = set(scores.arm), {}
    a = hole(scores, "a")
    v = spread(by_game(a))
    out["a"] = dict(value=v[0], band=v[1:], stop=stops(v[0]), games=int((by_game(a) >= math.log(1.5)).sum()), runs=int((a >= math.log(1.5)).sum()))
    if "b" in arms:
        v = spread(minus(stage(scores, "b"), stage(scores, "a")))
        out["P1"] = dict(value=v[0], band=v[1:], verdict=judge_p1(*v))
    if "s" in arms:
        v = gone(hole(scores, "s"), a)
        out["P2"] = dict(value=v[0], band=v[1:], factor=spread(by_game(hole(scores, "s"))), verdict=judge_p2(*v))
    if "x" in arms:
        v = spread(minus(hole(scores, "x"), a))
        out["x"] = dict(factor=spread(by_game(hole(scores, "x"))), over_a=v[0], band=v[1:], near=v[0] >= 0.85, gone=gone(hole(scores, "x"), a))
    if {"x", "x20"} <= arms:
        v = spread(minus(hole(scores, "x20"), hole(scores, "x")))
        out["P3"] = dict(value=v[0], band=v[1:], factor=spread(by_game(hole(scores, "x20"))), verdict=judge_p3(*v, out["x"]["factor"][0]))
    if "w" in arms:
        v = gone(hole(scores, "w"), a)
        out["P4"] = dict(value=v[0], band=v[1:], factor=spread(by_game(hole(scores, "w"))), verdict=judge_p4(*v))
    return out


def then(v):
    """What the plan's last table says about these verdicts, a sentence each"""
    if v["a"]["stop"]:
        return ["Arm a's hole factor is under 1.5: there is nothing to keep, no other arm runs."]
    out = []
    if "P1" in v:
        out.append(dict(holds="P1 holds: the lead \"0.1 next time\" is confirmed on small games. The ML session hears it with the price.", against="P1 is against: the lead goes, from the wiki and from the ML session's list.",
                        between="P1 is between: size and band. The plan has no action for that.")[v["P1"]["verdict"]])
    if "P2" in v:
        two, four = v["P2"]["verdict"], v.get("P4", {}).get("verdict")
        out.append("P2 is against: better inputs don't protect. Sharing isn't the cause by itself." if two == "against" else "P2 is between: size and band, and w doesn't run." if two == "between" else "P2 holds: w has to run." if four is None else
                   "P2 and P4 hold: a network that is told the answer uses it. We ask the ML session which plain facts its inputs lack. New inputs there need the user's yes." if four == "holds" else
                   "P2 holds, P4 is against: two more inputs help even with the wrong hands. So it isn't the answer in them that helps. The plan has no action for that." if four == "against" else
                   "P2 holds, P4 is between: size and band. The plan has no action for that.")
    if "P3" in v:
        three = v["P3"]["verdict"]
        out.append("P3 doesn't count: x protects by itself, its hole factor is under 1.2." if three == ALONE else
                   "P3 holds: twenty percent even play for the bot's attacker is the cheapest change to its recipe. We propose it after topic 59, to the user." if three == "holds" else "P3 is between: size and band, no proposal." if three == "between" else
                   "P3 is against and x is near 1: such an attacker is no protection." if v["x"]["near"] else "P3 is against, but x isn't near 1: the attacker takes part of the hole away, and even play adds nothing. The plan has no action for that.")
    return out


# ---------------------------------------------------------------- made-up numbers


def made(rng, holes, errors=None, noise=0.0, swing=0.0):
    """ln hole factors and ln errors by arm; swing: how much an arm's effect differs from game to game (it sums to 0 over the ten games)"""
    rows, base = [], rng.normal(-4, 0.5, 10)
    for arm, h in holes.items():
        own = rng.normal(size=10)
        own = swing * (own - own.mean())
        for g in range(10):
            for s in (1, 2):
                for t in C.KEPT:
                    x = math.exp(base[g] + (errors or {}).get(arm, 0) + own[g] + noise * rng.normal())
                    rows.append(dict(arm=arm, game=g, seed=s, t=t, as_is=x, exact=x / math.exp(h + own[g] + noise * rng.normal())))
    return pd.DataFrame(rows)


def test():
    ok, ln, e = [], math.log, 1e-6
    near = lambda x, y, by=1e-9: abs(x - y) < by                            # noqa: E731
    rng = np.random.default_rng(3)
    # each line alone, from both sides, with its band
    ok += [judge_p1(*x) == w for x, w in (((0.67, 0.5, 0.99), "holds"), ((0.6701, 0.5, 0.99), "between"), ((0.67, 0.5, 1.0), "between"), ((0.3, 0.2, 0.4), "holds"), ((0.9999, 0.7, 1.4), "between"), ((1.0, 0.7, 1.4), "against"), ((1.5, 1.1, 2.0), "against"), ((0.4, 0.1, 1.2), "between"))]
    ok += [judge_p2(*x) == w for x, w in (((0.5, 0.01, 0.9), "holds"), ((0.4999, 0.3, 0.9), "between"), ((0.5, 0.0, 0.9), "between"), ((0.8, -0.1, 1.2), "between"), ((0.25, -0.2, 0.5), "between"), ((0.2499, 0.1, 0.4), "against"), ((-0.4, -1, 0), "against"), ((1.1, 0.9, 1.3), "holds"))]
    ok += [judge_p3(*x) == w for x, w in (((0.8, 0.6, 0.99, 2), "holds"), ((0.8001, 0.6, 0.99, 2), "between"), ((0.8, 0.6, 1.0, 2), "between"), ((0.9499, 0.8, 1.1, 2), "between"), ((0.95, 0.8, 1.1, 2), "against"), ((1.2, 1.1, 1.3, 2), "against"),
                                            ((0.5, 0.4, 0.6, 1.2), "holds"), ((0.5, 0.4, 0.6, 1.1999), ALONE), ((0.99, 0.9, 1.1, 1.1999), ALONE), ((0.99, 0.9, 1.1, 1.2), "against"), ((0.85, 0.8, 0.9, 1.0), ALONE))]
    ok += [judge_p4(*x) == w for x, w in (((0.2499, 0, 1), "holds"), ((0.25, 0, 1), "between"), ((0.4999, 0, 1), "between"), ((0.5, 0, 1), "against"), ((-0.3, -1, 1), "holds"))]
    ok += [stops(1.4999), not stops(1.5)]
    # through the whole analysis: what is made up, the line, its word, what comes of it
    A = dict(a=1.0, b=0.05, s=0.2, x=0.8, x20=0.5, w=0.95)
    cases = [(A, dict(b=ln(0.67) - e), "P1", "holds", "P1 holds"), (A, dict(b=ln(0.67) + e), "P1", "between", "P1 is between"), (A, dict(b=-e), "P1", "between", "P1 is between"), (A, dict(b=e), "P1", "against", "P1 is against"),
             (A | dict(s=0.5 - e), {}, "P2", "holds", "P2 and P4 hold"), (A | dict(s=0.5 + e), {}, "P2", "between", "w doesn't run"), (A | dict(s=0.75 - e), {}, "P2", "between", "w doesn't run"), (A | dict(s=0.75 + e), {}, "P2", "against", "P2 is against"), (A | dict(s=1.3), {}, "P2", "against", "P2 is against"),
             (A | dict(x20=0.8 + ln(0.8) - e), {}, "P3", "holds", "P3 holds"), (A | dict(x20=0.8 + ln(0.8) + e), {}, "P3", "between", "P3 is between"), (A | dict(x20=0.8 + ln(0.95) - e), {}, "P3", "between", "P3 is between"),
             (A | dict(x20=0.8 + ln(0.95) + e), {}, "P3", "against", "against, but x isn't near 1"), (A | dict(x=1 + ln(0.85) + e, x20=1.0), {}, "P3", "against", "x is near 1"), (A | dict(x=1 + ln(0.85) - e, x20=1.0), {}, "P3", "against", "against, but x isn't near 1"),
             (A | dict(x=ln(1.2) + e, x20=ln(1.2)), {}, "P3", "against", "x isn't near 1"), (A | dict(x=ln(1.2) - e, x20=ln(1.2)), {}, "P3", ALONE, "x protects by itself"), (A | dict(x=ln(1.2) - e, x20=-1.0), {}, "P3", ALONE, "x protects by itself"), (A | dict(x=0.0, x20=0.0), {}, "P3", ALONE, "x protects by itself"),
             (A | dict(w=0.75 + e), {}, "P4", "holds", "P2 and P4 hold"), (A | dict(w=0.75 - e), {}, "P4", "between", "P4 is between"), (A | dict(w=0.5 + e), {}, "P4", "between", "P4 is between"), (A | dict(w=0.5 - e), {}, "P4", "against", "P4 is against")]
    for holes, errors, name, word, text in cases:
        v = verdicts(made(rng, holes, dict(b=-1.0) | errors))
        ok += [v[name]["verdict"] == word, sum(text in x for x in then(v)) == 1, len(then(v)) == 3]
    # the arms that aren't there: a alone, a and s, w not run because P2 is between, and P2 holding without w
    v = verdicts(made(rng, dict(a=ln(1.5) + e)))
    ok += [set(v) == {"a"}, not v["a"]["stop"], v["a"]["games"] == 10, v["a"]["runs"] == 20, then(v) == []]
    v = verdicts(made(rng, dict(a=ln(1.5) - e)))
    ok += [v["a"]["stop"], v["a"]["games"] == 0, len(then(v)) == 1, "nothing to keep" in then(v)[0]]
    v = verdicts(made(rng, dict(a=1.0, s=0.6, b=0.0, x=0.9, x20=0.6)))
    ok += [set(v) == {"a", "P1", "P2", "x", "P3"}, v["P2"]["verdict"] == "between", any("w doesn't run" in x for x in then(v))]
    ok += [any("w has to run" in x for x in then(verdicts(made(rng, dict(a=1.0, s=0.1)))))]
    # the numbers themselves
    v = verdicts(made(rng, A, dict(b=-1.2)))
    ok += [near(v["a"]["value"], math.e), near(v["P1"]["value"], math.exp(-1.2)), near(v["P2"]["value"], 0.8), near(v["P2"]["factor"][0], math.exp(0.2)), near(v["x"]["over_a"], math.exp(-0.2)), near(v["x"]["gone"][0], 0.2), near(v["P3"]["value"], math.exp(-0.3)), near(v["P4"]["value"], 0.05)]
    # a band decides: the same mean, once alike in all games, once swinging
    v = verdicts(made(rng, dict(a=1.0, s=0.45, x=0.9, x20=0.6), swing=3.0))
    ok += [near(v["P2"]["value"], 0.55), v["P2"]["band"][0] <= 0, v["P2"]["verdict"] == "between", near(v["P3"]["value"], math.exp(-0.3)), v["P3"]["band"][1] >= 1, v["P3"]["verdict"] == "between"]
    v = verdicts(made(rng, dict(a=1.0, b=0.0), dict(b=ln(0.6)), swing=2.0))
    ok += [near(v["P1"]["value"], 0.6), v["P1"]["band"][1] >= 1, v["P1"]["verdict"] == "between"]
    # seeds and passes by hand: one run's stage doubled in one pass, a hole in one run, other passes count for nothing
    z = made(rng, A, dict(b=-1.2))
    here = (z.arm == "b") & (z.game == 3) & (z.seed == 2)
    y = z.copy()
    y.loc[here & (z.t == 960), "as_is"] *= 4
    ok += [near(ln(verdicts(y)["P1"]["value"]), -1.2 + ln(2) / 20), near(verdicts(y)["P2"]["value"], 0.8)]
    y = z.copy()
    y.loc[(z.arm == "x20") & (z.game == 5) & (z.seed == 1) & (z.t == 1000), "exact"] /= math.exp(2)
    ok += [near(ln(verdicts(y)["P3"]["value"]), -0.3 + 0.1), near(ln(verdicts(y)["P3"]["factor"][0]), 0.6)]
    y = z.copy()
    y.loc[~z.t.isin(C.STAGE), ["as_is", "exact"]] *= [7, 3]
    y.loc[z.t.isin((960, 980)), "exact"] *= 5
    ok += [all(near(verdicts(y)[k]["value"], verdicts(z)[k]["value"]) for k in ("a", "P1", "P2", "P3", "P4"))]
    y = z.sample(frac=1, random_state=1)                                    # the order of the rows means nothing
    ok += [all(near(verdicts(y)[k]["value"], verdicts(z)[k]["value"]) and np.allclose(verdicts(y)[k]["band"], verdicts(z)[k]["band"]) for k in ("a", "P1", "P2", "P3", "P4"))]
    # a missing game or a doubled row is refused
    for bad in (z[~((z.arm == "s") & (z.game == 4))], pd.concat([z, z[(z.arm == "a") & (z.t == 1000)].head(1)]), z[~((z.arm == "b") & (z.game == 1) & (z.seed == 1) & (z.t == 980))]):
        try:
            verdicts(bad)
            ok.append(False)
        except AssertionError:
            ok.append(True)
    # noise as in topic 55 (two seeds 0.68 apart in ln, so 0.48 a run): where P3 ends if the truth is 0.84, as amendment 1 has it
    seen = [verdicts(made(np.random.default_rng(100 + k), dict(a=1.17, x=0.8, x20=0.8 + ln(0.84)), noise=0.48))["P3"]["verdict"] for k in range(200)]
    print(f"P3 with a true ratio of 0.84 and topic 55's noise, 200 made-up topics: " + ", ".join(f"{w} {seen.count(w) / 2:.0f}%" for w in dict.fromkeys(sorted(seen))))
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers" + ("" if all(ok) else f"; not: {[i for i, x in enumerate(ok) if not x]}"))
    return all(map(bool, ok))


# ---------------------------------------------------------------- the real runs


def read(arms, folder=C.HOME / "scores", seeds=None, called=None):
    """arms: what the files are called; called: what the arms are called here"""
    seeds, out = seeds or C.draws(), []
    if missing := [f"{s}-{a}" for a in arms for s in seeds if not (folder / f"{s}-{a}.csv").exists()]:
        raise SystemExit(f"{len(missing)} scores are missing, nothing is opened: {missing[:5]}")
    for a, name in zip(arms, called or arms):
        out += [pd.read_csv(folder / f"{s}-{a}.csv").assign(arm=name, game=s) for s in seeds]
    d = pd.concat(out, ignore_index=True)
    d = d[d.who == "net"]
    assert (d.groupby(["arm", "game", "seed"]).size() == len(C.KEPT)).all() and len(d) == len(arms) * len(seeds) * 2 * len(C.KEPT)
    return d


def text(x, band=None):
    band = band or x["band"]
    return f"{x['value'] if isinstance(x, dict) else x:.2f} ({band[0]:.2f} to {band[1]:.2f})"


def check():
    """Topic 55: a and b are this topic's a and b; its odd opponents d stand in for s ("all" of the hole gone, says the plan)"""
    t55 = json.loads((C.RESULTS / "t55-verdicts.json").read_text())
    seeds, ok = C.draws(C.RESULTS / "t55-games.csv"), []
    v = verdicts(read("abd", C.HOME / "old", seeds, "abs"))
    one = t55["verdicts"]["P1"]
    ok += [abs(v["a"]["value"] / one["value"] - 1) < 1e-12, max(abs(p - q) for p, q in zip(v["a"]["band"], one["band"])) < 0.03, v["a"]["games"] == one["games"], v["a"]["runs"] == one["runs"], not v["a"]["stop"]]
    ok += [f"{v['a']['value']:.2f}" == "3.21", f"{v['P1']['value']:.2f}" == "0.30", v["P1"]["verdict"] == "holds", max(abs(p - q) for p, q in zip(v["P1"]["band"], (0.22, 0.42))) < 0.015, v["P2"]["verdict"] == "holds"]
    print(f"topic 55's stored runs: hole factor of a {text(v['a'])}, at 1.5 or more in {v['a']['games']} games and {v['a']['runs']} runs; b over a {text(v['P1'])}, {v['P1']['verdict']}; share gone with odd opponents {text(v['P2'])}, {v['P2']['verdict']}")
    u = verdicts(read("ad", C.HOME / "old-uc", seeds, "as"))
    ok.append(abs(u["a"]["value"] - 3.1) < 0.15)
    print(f"the same with this topic's exact play (UC): hole factor of a {text(u['a'])} (the analysis session had 3.1 with its own solution); share gone with odd opponents {text(u['P2'])}")
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(ok)} of {len(ok)} comparisons")
    return all(ok)


def ready():
    for f in ("test", "check"):
        p = C.HOME / f"tables-{f}.json"
        if not p.exists() or not json.loads(p.read_text())["go"]:
            raise SystemExit(f"t61_tables.py {f} hasn't passed")


def stop():
    ready()
    v = verdicts(read("a"))["a"]
    (C.HOME / "stop.json").write_text(json.dumps(dict(go=not v["stop"], factor=v["value"], band=v["band"])))
    print(f"arm a: hole factor {v['value']:.4f} (band {v['band'][0]:.2f} to {v['band'][1]:.2f}), at 1.5 or more in {v['games']} of 10 games and {v['runs']} of 20 runs: " + ("STOP, nothing to keep" if v["stop"] else "the other arms may run"))
    return True


def p2():
    ready()
    read(("a", "b", "s", "x", "x20"))                                       # nothing is opened before all judged arms are there
    v = verdicts(read(("a", "s")))["P2"]
    (C.HOME / "p2.json").write_text(json.dumps(dict(go=v["verdict"] == "holds", **{k: v[k] for k in ("value", "band", "verdict")})))
    print(f"P2: {text(v)} of a's hole gone, {v['verdict']}: w {'runs' if v['verdict'] == 'holds' else 'does not run'}")
    return True


# ---------------------------------------------------------------- beside the lines


SAYS = dict(a="pull 0.045 (the bot's)", b="pull 0.1", s="0.045, told its strength", x="0.045, attacker", x20="0.045, attacker with 20% even play", w="0.045, told a wrong strength", ta="table, 0.045", tb="table, 0.1")


def pooled(d, value, count):
    n = d[count].sum()
    return float((d[value].fillna(0) * d[count]).sum() / n) if n else math.nan


def course(arms, stems):
    """The readings of every 7th pass: arm, game, seed, t, level (NashConv over the range)"""
    out = [pd.read_csv(f"{stem}.csv", usecols=["seed", "t", "level"]).assign(arm=arm, game=g) for arm in arms for g, stem in stems(arm)]
    return pd.concat(out, ignore_index=True)


def overtakes(readings, one, other="a"):
    """The first reading from which on `one` is below `other` until the end, by the mean of the logs; and the same game by game. None: it isn't below at the end"""
    x = readings.assign(ln=np.log(readings.level))
    d = x[x.arm == one].groupby(["game", "t"]).ln.mean() - x[x.arm == other].groupby(["game", "t"]).ln.mean()
    d = d.unstack("game").sort_index()

    def since(v):
        above = np.nonzero(v.to_numpy() >= 0)[0]
        return int(v.index[0]) if not len(above) else None if above[-1] == len(v) - 1 else int(v.index[above[-1] + 1])

    return since(d.mean(axis=1)), [since(d[g]) for g in d]


def beside(scores, prices, foes, readings):
    """Everything without a line, as a dict of numbers"""
    arms, out = [a for a in SAYS if a in set(scores.arm)], {}
    out["stage"] = {k: spread(by_game(stage(scores, k))) for k in arms}
    out["over a"] = {k: spread(minus(stage(scores, k), stage(scores, "a"))) for k in arms if k not in ("a", "ta", "tb")}
    out["lower in"] = {k: int((minus(stage(scores, k), stage(scores, "a")) < 0).sum()) for k in out["over a"]}
    out["hole"] = {k: spread(by_game(hole(scores, k))) for k in arms}
    out["open"] = {k: int((hole(scores, k) >= math.log(1.5)).sum()) for k in arms}
    out["rare places"] = {k: float(scores[(scores.arm == k) & (scores.t == 1000)].drop_duplicates("game").rare.mean()) for k in arms}
    out["seeds apart"] = {k: math.sqrt(float((hole(scores, k).unstack("seed").diff(axis=1).iloc[:, -1] ** 2).mean())) for k in arms}
    for k, t in (("a", "ta"), ("b", "tb")):
        if {k, t} <= set(arms):
            out.setdefault("network over table", {})[k] = spread(minus(stage(scores, k), stage(scores, t)))
            out.setdefault("the same, exact play at rare places", {})[k] = spread(minus(stage(scores, k, "exact"), stage(scores, t, "exact")))
    if {"ta", "tb"} <= set(arms):
        out["tables, 0.1 over 0.045"] = spread(minus(stage(scores, "tb"), stage(scores, "ta")))
    if prices is not None:
        out["price"], out["price at 1000"] = {}, {}
        for k in dict.fromkeys(prices.arm):
            d = prices[prices.arm == k]
            sides = [d[d.which == w].assign(arm=w) for w in (k, "a")]
            both = pd.concat(sides)
            out["price"][k] = spread(minus(stage(both, k, "exact"), stage(both, "a", "exact")))
            out["price at 1000"][k] = spread(minus(stage(both, k, "exact", (1000,)), stage(both, "a", "exact", (1000,))))
    out["by pass"] = {k: {int(t): dict(error=math.exp(np.log(d.as_is).mean()), hole=math.exp(np.log(d.as_is / d.exact).mean()), fold_now_low=pooled(d, "now_low", "n_now_low"), fold_now_high=pooled(d, "now_high", "n_now_high"),
                                       fold_late_low=pooled(d, "late_low", "n_late_low"), fold_late_high=pooled(d, "late_high", "n_late_high"), n_now_low=float(d.n_now_low.mean())) for t, d in scores[scores.arm == k].groupby("t")} for k in arms}
    if foes is not None:
        assert not foes.duplicated(["arm", "game", "seed", "t"]).any()
        out["attacker"] = {k: {int(t): dict(of_best=float(d.policy.sum() / d.best.sum()), played=float(d.played.sum() / d.best.sum()), middle=float((d.policy / d.best).median()), least=float((d.policy / d.best).min()), most=float((d.policy / d.best).max()))
                               for t, d in foes[foes.arm == k].groupby("t")} for k in dict.fromkeys(foes.arm)}
    out["below a since pass"] = {k: overtakes(readings, k) for k in arms if k not in ("a", "ta", "tb")}
    if {"ta", "tb"} <= set(arms):
        out["below a since pass"]["tb, against ta"] = overtakes(readings, "tb", "ta")
    return out


def check2():
    """Topic 55's networks a, b, d (as s) and F1's tables, against results/f1-verdicts.json, f1-by-pass.csv, t55-verdicts.json and the page's corrections"""
    seeds, F1, ok = C.draws(C.RESULTS / "t55-games.csv"), C.DATA / "f1", []
    scores = pd.concat([read("abd", C.HOME / "old", seeds, "abs"), read("ab", F1 / "scores", seeds, ("ta", "tb"))], ignore_index=True)
    prices = pd.concat([pd.read_csv(C.HOME / f"old/{s}-price.csv").assign(game=s) for s in seeds]).replace(dict(arm=dict(d="s"), which=dict(d="s")))
    folder = dict(a=(C.T55, "a"), b=(C.T55, "b"), s=(C.T55, "d"), ta=(F1, "a"), tb=(F1, "b"))
    readings = course(folder, lambda k: [(s, folder[k][0] / f"parts/{s}-{folder[k][1]}") for s in seeds])
    x = beside(scores, prices, None, readings)
    f1, t55 = (json.loads((C.RESULTS / f).read_text()) for f in ("f1-verdicts.json", "t55-verdicts.json"))
    close = lambda p, q, by=1e-9: abs(p / q - 1) < by                       # noqa: E731
    ok += [close(x["stage"][k][0], f1["stage"][n]) for k, n in (("a", "network a"), ("b", "network b"), ("ta", "table a"), ("tb", "table b"))]
    ok += [close(x["tables, 0.1 over 0.045"][0], f1["T1"]["value"]), close(x["hole"]["ta"][0], f1["T2"]["value"]), x["open"]["a"] == 17, x["open"]["ta"] == 0]
    ok += [f"{x['network over table'][k][0]:.{d}f}" == v for k, d, v in (("a", 1, "6.6"), ("b", 2, "1.26"))] + [f"{x['the same, exact play at rare places'][k][0]:.{d}f}" == v for k, d, v in (("a", 1, "2.0"), ("b", 2, "1.20"))]
    ok += [f"{x['price at 1000']['s'][0]:.2f}" == "1.33", close(x["over a"]["s"][0], t55["verdicts"]["P3"]["value"])]
    old = pd.read_csv(C.RESULTS / "f1-by-pass.csv")
    old = old[(old.who == "last") & old.arm.isin(["a", "b"])]
    n = 0
    for r in old.itertuples():
        d = x["by pass"][("t" if r.kind == "table" else "") + r.arm][r.t]
        for mine, theirs in (("error", r.error), ("hole", r.hole_factor), ("fold_now_low", r.fold_now_under_0_1), ("fold_now_high", r.fold_now_from_0_1), ("fold_late_low", r.fold_late_under_0_1), ("fold_late_high", r.fold_late_from_0_1)):
            ok.append((math.isnan(d[mine]) and math.isnan(theirs)) or abs(d[mine] - theirs) < 1e-9 * max(1, abs(theirs)))
            n += 1
    last = readings[readings.t == 1000].set_index(["arm", "game", "seed"]).level.sort_index()
    same = scores[scores.t == 1000].set_index(["arm", "game", "seed"]).as_is.sort_index()
    ok.append(bool((last - same).abs().max() < 1e-9))
    since = x["below a since pass"]
    ok += [200 < since["b"][0] <= 300, since["tb, against ta"][0] is None]
    print(f"network over table a {text(x['network over table']['a'][0], x['network over table']['a'][1:])}, b {text(x['network over table']['b'][0], x['network over table']['b'][1:])}; tables 0.1 over 0.045 {text(x['tables, 0.1 over 0.045'][0], x['tables, 0.1 over 0.045'][1:])}; "
          f"price of odd opponents at pass 1,000 {text(x['price at 1000']['s'][0], x['price at 1000']['s'][1:])}, stage {text(x['price']['s'][0], x['price']['s'][1:])}; b below a since pass {since['b'][0]} (by game {since['b'][1]}), in tables {since['tb, against ta'][0]}")
    # made-up attackers and crossings
    t = [7, 14, 21, 28]
    y = pd.concat([pd.DataFrame(dict(arm=k, game=g, seed=s, t=t, level=v)) for g in (1, 2) for s in (1, 2) for k, v in (("a", [2, 2, 2, 2]), ("b", [3, 1, 3, 1]), ("s", [1, 1, 1, 1]), ("x", [1, 1, 1, 2]), ("x20", [3, 3, 1 if g == 1 else 3, 1]))])
    ok += [overtakes(y, k) == v for k, v in (("b", (28, [28, 28])), ("s", (7, [7, 7])), ("x", (None, [None, None])), ("x20", (21, [21, 28])))]
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} comparisons, {n} of them numbers by pass" + ("" if all(ok) else f"; not: {[i for i, z in enumerate(ok) if not z]}"))
    return all(map(bool, ok))


def grid(head, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)] + [""]


def everything():
    ready()
    if not json.loads((C.HOME / "tables-check2.json").read_text())["go"]:
        raise SystemExit("t61_tables.py check2 hasn't passed")
    arms = [k for k in SAYS if k != "w" or json.loads((C.HOME / "p2.json").read_text())["go"]]
    seeds, S = C.draws(), C.HOME / "scores"
    scores = read(arms)
    prices = pd.concat([pd.read_csv(S / f"{s}-price{x}.csv").assign(game=s) for s in seeds for x in (("", "-w") if "w" in arms else ("",))])
    foes = pd.concat([pd.read_csv(S / f"{s}-{k}-foe.csv").assign(game=s, arm=k) for s in seeds for k in ("x", "x20")])
    readings = course(arms, lambda k: [(s, C.HOME / f"parts/{s}-{k}") for s in seeds])
    v, b = verdicts(scores), beside(scores, prices, foes, readings)
    of = lambda x: f"{x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})"                  # noqa: E731
    small = lambda x: f"{x[0]:.4f} ({x[1]:.4f} to {x[2]:.4f})"               # noqa: E731
    out = ["# Topic 61: tables", "", "Made by `experiments/t61_tables.py all`. Ten games, two seeds, 1,000 passes. Means are geometric, bands 5% to 95% of 10,000 redrawings of the games.", "", "## Verdicts", ""]
    out += grid(["", "Result", "Verdict"], [["Stop rule: a's hole factor", text(v["a"]), "stop" if v["a"]["stop"] else "doesn't apply"], ["P1, stage error of b over a", text(v["P1"]), v["P1"]["verdict"]], ["P2, share of a's hole gone in s", text(v["P2"]), v["P2"]["verdict"]],
                                                ["P3, hole factor of x20 over x", text(v["P3"]), v["P3"]["verdict"]], ["P4, share gone in w", text(v["P4"]) if "P4" in v else "not run", v["P4"]["verdict"] if "P4" in v else ""],
                                                ["x (no line): hole factor over a's", f"{v['x']['over_a']:.2f} ({v['x']['band'][0]:.2f} to {v['x']['band'][1]:.2f})", "near 1" if v["x"]["near"] else "not near 1"], ["x (no line): share of a's hole gone", of(v["x"]["gone"]), ""]])
    out += [f"- {x}" for x in then(v)] + ["", "## Arms", ""]
    out += grid(["Arm", "Setting", "Stage error", "over a", "lower than a in", "with exact play at the rare places of both, over a", "Hole factor", "Runs of 20 at 1.5 or more", "Two seeds apart in ln"],
                [[k, SAYS[k], small(b["stage"][k]), of(b["over a"][k]) if k in b["over a"] else "", f"{b['lower in'][k]} of 10" if k in b["lower in"] else "", of(b["price"][k]) if k in b["price"] else "", of(b["hole"][k]), b["open"][k], f"{b['seeds apart'][k]:.2f}"] for k in arms])
    out += ["## Networks over tables, stage error", ""] + grid(["Pull", "As it is", "Exact play at each one's rare places"], [[n, of(b["network over table"][k]), of(b["the same, exact play at rare places"][k])] for k, n in (("a", "0.045"), ("b", "0.1"))])
    out += [f"Tables, pull 0.1 over 0.045: {of(b['tables, 0.1 over 0.045'])}", "", "## Error by pass", ""] + grid(["Pass", *arms], [[t, *(f"{b['by pass'][k][t]['error']:.4f}" for k in arms)] for t in C.KEPT])
    out += ["## Hole factor by pass", ""] + grid(["Pass", *arms], [[t, *(f"{b['by pass'][k][t]['hole']:.2f}" for k in arms)] for t in C.KEPT])
    pc = lambda x: "" if math.isnan(x) else f"{100 * x:.2f}%"               # noqa: E731
    out += ["## Folded hands that can't lose, by visits in that very pass (in brackets places a run under 0.1)", ""]
    out += grid(["Pass", *(f"{k}, {w}" for k in arms for w in ("under 0.1", "from 0.1"))], [[t, *(y for k in arms for d in (b["by pass"][k][t],) for y in (f"{pc(d['fold_now_low'])} ({d['n_now_low']:.0f})", pc(d["fold_now_high"])))] for t in C.KEPT])
    out += ["## Below a from which pass on (readings every 7 passes)", ""] + grid(["Arm", "By the mean", "Game by game"], [[k, x[0] or "never", ", ".join(str(y or "never") for y in x[1])] for k, x in b["below a since pass"].items()])
    out += ["## How good the attacker is: what it wins over what a perfect answer wins", "", "Pass 200, 400 ... are the last of an attacker's 200 passes; 100, 300 ... the middle.", ""]
    out += grid(["Pass", *(f"{k}, {w}" for k in b["attacker"] for w in ("all runs", "middle run", "lowest to highest", "as it plays"))], [[t, *(y for k in b["attacker"] for d in (b["attacker"][k][t],) for y in (f"{100 * d['of_best']:.0f}%", f"{100 * d['middle']:.0f}%", f"{100 * d['least']:.0f} to {100 * d['most']:.0f}%", f"{100 * d['played']:.0f}%"))] for t in C.KEPT])
    one = {k: hole(scores, k) for k in arms}
    out += ["## Hole factor by game (seed 1, seed 2)", ""] + grid(["Game", *arms], [[g, *(", ".join(f"{math.exp(one[k][g, s]):.2f}" for s in (1, 2)) for k in arms)] for g in seeds])
    err = {k: stage(scores, k) for k in arms}
    out += ["## Stage error by game (seed 1, seed 2)", ""] + grid(["Game", *arms], [[g, *(", ".join(f"{math.exp(err[k][g, s]):.4f}" for s in (1, 2)) for k in arms)] for g in seeds])
    (C.RESULTS / "t61-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    (C.RESULTS / "t61-verdicts.json").write_text(json.dumps(dict(verdicts=v, then=then(v), beside=b), indent=1, default=str), encoding="utf-8", newline="\n")
    scores.to_csv(C.RESULTS / "t61-scores.csv.gz", index=False)
    readings.to_csv(C.RESULTS / "t61-course.csv.gz", index=False)
    print("\n".join(out))
    return True


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "check", "check2", "stop", "p2", "all"):
        sys.exit(__doc__)
    C.settle()
    meter = C.Meter(f"tables {what}")
    with C.turn(20):
        good = dict(test=test, check=check, check2=check2, stop=stop, p2=p2, all=everything)[what]()
    if what in ("test", "check", "check2"):
        (C.HOME / f"tables-{what}.json").write_text(json.dumps(dict(go=bool(good))))
        both = [C.HOME / f"tables-{x}.json" for x in ("test", "check")]
        (C.HOME / "tables-tested.json").write_text(json.dumps(dict(go=all(p.exists() and json.loads(p.read_text())["go"] for p in both))))
    meter.write()
    sys.exit(not good)
