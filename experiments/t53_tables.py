"""Topic 53: verdicts and tables from the finished runs

    python experiments/t53_tables.py test       the analysis on made-up numbers
    python experiments/t53_tables.py tables     results/t53-numbers.csv, t53-holes.csv, t53-readings.csv.gz, t53-verdicts.json, t53-tables.md; refuses unless every run is there and `test` holds

DECIDING NUMBER (part 2). Of every game ln(NashConv / payoff range) at pass 1,000, mean of the two seeds, for the network and for the table. Both are ranked over the 60 games (ties share a
rank), each is regressed on the rank of ln(nodes), the families' dummies and a constant, and the residuals are correlated. BAND: 5% to 95% of 10,000 redrawings of the games within each family,
numpy's default_rng(53), ranked anew each time. One family alone: the same within its 20 games, without dummies.
  shared            at least +0.35 and the band above 0
  own kind of hard  at most +0.15
  between           the rest
A family alone `holds` by the same line. If only `signal` does, the advice is limited to it.

PART 3. Hole factor of a game: NashConv after pass 1,000 over that with exact play at the rare places, geometric mean of two seeds; from 1.5 it is a hole. A sign is right if it says yes and there
is a hole or no and there is none. One sign is right in at least three quarters of the games: that one. Else neither.

BESIDE. `late`: the mean of ln over the readings after pass 800 at multiples of 7. `no folds`: folds taken out where a call can't lose (t53_learn.py). `lag`: over the exact update's error at the same
readings; where that is under 1e-6 of the range a game has no lag (as in topic 51).
"""

import json
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DRAWN, SEED, HIGH, LOW, HOLE, RIGHT, FLOOR = 10_000, 53, 0.35, 0.15, 1.5, 0.75, 1e-6
FAMILIES = ("signal", "duel", "leduc")


# ---------------------------------------------------------------- the analysis, from arrays alone


def partial(a, b, size, family):
    """Rows: redrawings, columns: games; the family of a column is the same in all rows. Taking out dummies is taking out each family's mean; then one regressor is left"""
    def rest(x):
        r = rankdata(x, axis=1)
        for f in np.unique(family):
            m = family == f
            r[:, m] -= r[:, m].mean(1, keepdims=True)
        return r
    a, b, s = rest(a), rest(b), rest(size)
    dot = lambda x, y: (x * y).sum(1)                                       # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (x - (dot(x, s) / dot(s, s))[:, None] * s for x in (a, b))
        return dot(a, b) / np.sqrt(dot(a, a) * dot(b, b))


def redrawn(family, seed=SEED, n=DRAWN):
    """Columns of N redrawings, each family from itself"""
    rng, out = np.random.default_rng(seed), np.empty((n, len(family)), int)
    for f in sorted(set(family)):
        i = np.nonzero(family == f)[0]
        out[:, i] = i[rng.integers(len(i), size=(n, len(i)))]
    return out


def number(d, a, b, n=DRAWN):
    """The partial rank correlation of two columns and its band; games without one of the two are left out"""
    d = d[np.isfinite(d[a]) & np.isfinite(d[b])]
    if len(d) < 5:
        return dict(r=math.nan, low=math.nan, high=math.nan, games=len(d))
    x, y, s, f = d[a].to_numpy(float), d[b].to_numpy(float), np.log(d.nodes.to_numpy(float)), d.family.to_numpy()
    i = redrawn(f, n=n)
    many = partial(x[i], y[i], s[i], f)
    many = many[np.isfinite(many)]
    low, high = np.quantile(many, (0.05, 0.95)) if len(many) else (math.nan, math.nan)
    return dict(r=float(partial(x[None], y[None], s[None], f)[0]), low=float(low), high=float(high), games=len(d))


def line(x):
    return "shared" if x["r"] >= HIGH and x["low"] > 0 else "a network's own kind of hard" if x["r"] <= LOW else "between"


def limited(families):
    """families: {name: number}. Whether the advice is limited to `signal`"""
    holds = {f: line(x) == "shared" for f, x in families.items()}
    return holds["signal"] and not any(v for f, v in holds.items() if f != "signal")


def signs(d):
    """d: `factor`, the mean ln of the hole factor of a game's seeds; `rule`, `sign`: what the two signs say (true: a hole)"""
    hole = d.factor >= math.log(HOLE) - 1e-12
    right = {"plain rule": int((hole == d.rule.astype(bool)).sum()), "habit factor": int((hole == d.sign.astype(bool)).sum())}
    best = [k for k, v in right.items() if len(d) and v >= RIGHT * len(d)]
    return dict(games=len(d), holes=int(hole.sum()), right=right, verdict=best[0] if len(best) == 1 else "neither")


# ---------------------------------------------------------------- made-up numbers


def made(rng, share, n=20, size=0.6, noise=0.3, families=None):
    """Games whose network and table errors have a common part (weight `share` of 1) beside size and family. Columns as in the real frame"""
    rows = []
    for k, f in enumerate(FAMILIES):
        for _ in range(n):
            w = share if families is None else families[f]
            nodes, common = math.exp(rng.uniform(math.log(300), math.log(20_000))), rng.normal()
            base = size * math.log(nodes) + 2 * k
            net, table = (base + math.sqrt(w) * common + math.sqrt(1 - w) * rng.normal() for _ in range(2))
            rows.append(dict(family=f, nodes=nodes, net=net + noise * rng.normal() / math.sqrt(2), table=table + noise * rng.normal() / math.sqrt(2)))
    return pd.DataFrame(rows)


def by_least_squares(d, a, b):
    """The deciding number written out: ranks, dummies, a constant, two regressions"""
    y = [d[k].rank().to_numpy() for k in (a, b)]
    X = np.column_stack([np.ones(len(d)), np.log(d.nodes).rank(), *(d.family == f for f in FAMILIES[1:])]).astype(float)
    e = [v - X @ np.linalg.lstsq(X, v, rcond=None)[0] for v in y]
    return float(np.corrcoef(*e)[0, 1])


def test():
    ok, said = [], []
    near = lambda a, b, by=1e-9: abs(a - b) < by                            # noqa: E731
    rng = np.random.default_rng(1)
    d = made(rng, 0.5)
    d["tied"] = d.table.round(0)
    ok += [near(number(d, "net", k, 10)["r"], by_least_squares(d, "net", k)) for k in ("table", "tied")]
    # one redrawing written out
    i = redrawn(d.family.to_numpy(), n=3)
    ok += [near(partial(*(x.to_numpy()[i] for x in (d.net, d.table, np.log(d.nodes))), d.family.to_numpy())[2], by_least_squares(d.iloc[i[2]].reset_index(drop=True), "net", "table"))]
    ok += [all((d.family.to_numpy()[i] == d.family.to_numpy()).all(1)), number(d, "net", "table") == number(d, "net", "table")]
    one = d[d.family == "duel"]
    ok += [near(number(one, "net", "table", 10)["r"], float(np.corrcoef(*(lambda S, z: [v - np.polyval(np.polyfit(S, v, 1), S) for v in z])(np.log(one.nodes).rank(), [one.net.rank(), one.table.rank()]))[0, 1]))]
    # extremes: the same order, the opposite one, size and family alone
    ok += [near(number(d.assign(same=np.exp(d.net)), "net", "same", 10)["r"], 1), near(number(d.assign(turned=-d.net), "net", "turned", 10)["r"], -1)]
    # planted: the mean over made-up topics is that of a very large one; the band covers it about nine times in ten; the line is found
    for share in (0.0, 0.3, 0.7):
        truth = number(made(np.random.default_rng(99), share, 4000), "net", "table", 2)["r"]
        r = [number(made(np.random.default_rng(1000 + k), share), "net", "table", 1000) for k in range(200)]
        mean, hit = np.mean([x["r"] for x in r]), sum(x["low"] <= truth <= x["high"] for x in r)
        verdicts = pd.Series([line(x) for x in r]).value_counts().to_dict()
        said.append(f"  common part {share}: truth {truth:+.3f}, mean of 200 topics of 60 games {mean:+.3f}, spread {np.std([x['r'] for x in r]):.3f}, the band covers it in {hit}; {verdicts}")
        ok += [near(mean, truth, 0.05), 160 <= hit <= 195]
        ok += [verdicts.get("a network's own kind of hard", 0) > 150] if share == 0 else [verdicts.get("shared", 0) > 170] if share == 0.7 else []
    # without size and family taken out made-up errors with nothing in common would go together
    z = made(np.random.default_rng(3), 0.0, 200)
    ok += [z.net.corr(z.table, method="spearman") > 0.5, abs(number(z, "net", "table", 10)["r"]) < 0.1]
    # lines at their edges
    x = lambda r, low: dict(r=r, low=low, high=1)                           # noqa: E731
    ok += [line(x(0.35, 0.001)) == "shared", line(x(0.35, 0.0)) == "between", line(x(0.349, 0.2)) == "between", line(x(0.15, 0.1)).startswith("a net"), line(x(0.151, 0.1)) == "between", line(x(-0.9, -1)).startswith("a net")]
    yes, no = x(0.5, 0.1), x(0.3, 0.1)
    ok += [limited(dict(signal=yes, duel=no, leduc=no)), not limited(dict(signal=yes, duel=yes, leduc=no)), not limited(dict(signal=no, duel=no, leduc=no)), not limited(dict(signal=yes, duel=no, leduc=yes))]
    # a family with nothing in common beside two with much
    q = made(np.random.default_rng(4), 0, 300, families=dict(signal=0.9, duel=0, leduc=0.9))
    ok += [number(q[q.family == "signal"], "net", "table", 10)["r"] > 0.7, abs(number(q[q.family == "duel"], "net", "table", 10)["r"]) < 0.15]
    # games without a number are left out
    q = d.assign(table=d.table.where(d.index != 7))
    ok += [number(q, "net", "table", 10)["games"] == 59]
    # part 3
    s = lambda holes, rule: pd.DataFrame(dict(factor=[math.log(v) for v in holes], rule=rule, sign=[not v for v in rule]))                                           # noqa: E731
    ok += [signs(s([2] * 9 + [1] * 3, [True] * 12))["verdict"] == "plain rule", signs(s([2] * 8 + [1] * 4, [True] * 12))["verdict"] == "neither", signs(s([2] * 3 + [1] * 9, [True] * 12))["verdict"] == "habit factor",
           signs(s([1.5] * 6 + [1.49] * 2, [True] * 8))["verdict"] == "plain rule", signs(s([1] * 12, [False] * 12))["verdict"] == "plain rule", signs(s([1.5] * 12, [False] * 12))["verdict"] == "habit factor",
           signs(s([1.5] * 12, [False] * 12))["right"] == {"plain rule": 0, "habit factor": 12}, signs(s([2] * 6 + [1] * 5, [False] * 6 + [True] * 5))["verdict"] == "habit factor", signs(s([2, 1] * 6, [True] * 12))["verdict"] == "neither"]
    ok += whole()
    print(f"{'ok  ' if all(ok) else 'FAIL'} {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers")
    print("\n".join(said))
    return all(map(bool, ok))


def whole():
    """From made-up files' frames to the numbers: what goes in has to come out in the right place"""
    rng, runs, games, holes, beside = np.random.default_rng(8), [], [], [], []
    for k, f in enumerate(FAMILIES * 20):
        g = f"{f}:{k}"
        games.append(dict(number=k + 1, game=g, family=f, nodes=300 + 300 * k, infosets=50))
        base = rng.normal()
        for what, own, seeds in (("net", rng.normal(), (1, 2)), ("table", rng.normal(), (1, 2)), ("exact", -3, (0,))):
            for s in seeds:
                for t in [t for t in range(1, 1001) if t % 7 == 0 or t % 100 == 0]:
                    y = -5 + base + own + 0.001 * t + (0.2 if s == 1 else -0.2 if s == 2 else 0) + (0.5 if t % 7 else 0)
                    runs.append((g, what, s, t, math.exp(y), math.exp(y - 1)))
        for what in ("net", "table"):
            for who in ("net", "avg"):
                for s in (1, 2):
                    holes.append(dict(game=g, what=what, who=who, seed=s, as_is=2 * math.exp(0.1 * s), exact=1.0, rare=3))
                    beside.append(dict(game=g, what=what, who=who, seed=s, as_is=0.5, no_folds=0.25 * s, safe=4))
        beside.append(dict(game=g, what="uniform", who=None, seed=None, as_is=0.9, no_folds=None, safe=4))
    runs = pd.DataFrame(runs, columns=["game", "what", "seed", "t", "level", "average"])
    d = numbers(pd.DataFrame(games), runs, pd.DataFrame(holes), pd.DataFrame(beside), pd.DataFrame([dict(game=g["game"], ucf=0.01) for g in games]))
    a = runs[(runs.game == "duel:1") & (runs.what == "net")]
    at = lambda t: np.log(a[a.t == t].level).mean()                         # noqa: E731
    r = d.set_index("game").loc["duel:1"]
    near = lambda a, b: abs(a - b) < 1e-9                                   # noqa: E731
    # the page itself: a planted deciding number, two holes, a game without a lag, and part 3
    import t53_report
    z = made(np.random.default_rng(12), 0.8)
    e = d.astype({"nodes": float}).sort_values(["family", "number"]).reset_index(drop=True)
    for f in FAMILIES:
        e.loc[e.family == f, ["nodes", "net_1000", "table_1000"]] = z.loc[z.family == f, ["nodes", "net", "table"]].to_numpy()
    e["net_hole"], e["cap"], e["wins"], e["factor"] = 0.0, np.nan, np.nan, np.nan
    e.loc[[3, 25], "net_hole"], e.loc[5, "net_lag_1000"] = (math.log(4), math.log(1.6)), math.nan
    e.loc[e.family == "signal", ["cap", "wins", "factor"]] = [2, 5, 1.2]
    three = pd.DataFrame([dict(game=f"signal:{k}", infosets=99, wins=k % 2, cap=2, ranks=3, rule=k % 2 == 1, sign=k % 2 == 0, habit=3.0, exact=0.001, factor=math.log(4 if k % 2 else 1), average=0.0, seed1=1.0, seed2=1.0, rare=3, net=-4.0) for k in range(12)])
    out, stored = t53_report.build(e, three)
    text, n = "\n".join(out), stored["numbers"]
    page = [stored["verdict"] == "shared", "**Verdict: shared.**" in text, near(n["decides"]["all"]["r"], by_least_squares(e.assign(family=e.family), "net_1000", "table_1000")), n["lag"]["all"]["games"] == 59, sum(v["net_hole"] for v in stored["holes"].values()) == 2,
            stored["part3"]["verdict"] == "plain rule", stored["part3"]["right"] == {"plain rule": 12, "habit factor": 0}, "nan" not in text.lower().replace("nan or", ""), t53_report.build(e, pd.DataFrame())[1]["part3"] is None,
            any("hole factor 1.60" in x for x in t53_report.near(e, three, stored)), not stored["limited"]]
    return page + [len(d) == 60, near(r.net_1000, at(1000)), near(r.net_300, at(300)), near(r.net_late, np.mean([at(t) for t in range(805, 1001, 7)])), near(r.net_average, at(1000) - 1), near(r.net_seed1 - r.net_seed2, 0.4),
            near(r.net_hole, math.log(2) + 0.15), near(r.net_no_folds, (math.log(0.25) + math.log(0.5)) / 2), near(r.uniform, math.log(0.9)), near(r.ucf, math.log(0.01)),
            near(r.net_lag_1000, r.net_1000 - r.exact_1000), near(r.table_lag_late, r.table_late - r.exact_late), near(r.net_over_uniform, r.net_1000 - math.log(0.9))]


# ---------------------------------------------------------------- frames


def numbers(games, runs, holes, beside, ucf):
    """One row a game. runs: game, what (net, table, exact), seed, t, level, average. Everything in ln, seeds averaged"""
    d = games.set_index("game").copy()
    x = runs.assign(l=np.log(runs.level.clip(lower=1e-17)), v=np.log(runs.average.astype(float).clip(lower=1e-17)))
    late = x[(x.t > 800) & (x.t % 7 == 0)]
    for what, y in x.groupby("what"):
        for t in (300, 1000):
            d[f"{what}_{t}"] = y[y.t == t].groupby("game").l.mean()
        d[f"{what}_late"] = late[late.what == what].groupby("game").l.mean()
        if what != "exact":
            d[f"{what}_average"] = y[y.t == 1000].groupby("game").v.mean()
            for s in (1, 2):
                d[f"{what}_seed{s}"] = y[(y.t == 1000) & (y.seed == s)].set_index("game").l
    for what in ("net", "table"):
        h = holes[(holes.what == what)]
        for who, name in (("net", "hole"), ("avg", "hole_average")):
            q = h[h.who == who]
            d[f"{what}_{name}"] = np.log(q.as_is / q.exact).groupby(q.game).mean()
        d[f"{what}_rare"] = h[h.who == "net"].groupby("game").rare.first()
        q = beside[(beside.what == what) & (beside.who == "net")]
        d[f"{what}_no_folds"] = np.log(q.no_folds.astype(float)).groupby(q.game).mean()
        for t in (300, 1000, "late"):
            d[f"{what}_lag_{t}"] = (d[f"{what}_{t}"] - d[f"exact_{t}"]).where(d[f"exact_{t}"] >= math.log(FLOOR))
    q = beside[beside.what == "uniform"].set_index("game")
    d["uniform"], d["safe"], d["ucf"] = np.log(q.as_is), q.safe, np.log(ucf.set_index("game").ucf)
    for what in ("net", "table"):
        d[f"{what}_over_uniform"] = d[f"{what}_1000"] - d.uniform
    return d.reset_index()


def readings(game, part3=False):
    import t53_runs as R
    out = [pd.read_csv(R.EXACT / f"{R.S.file_of(game)}.csv").assign(what="exact", seed=0, average=np.nan)]
    out += [pd.read_csv(f"{R.stem(game, w)}.csv")[["seed", "t", "level", "average"]].assign(what=w) for w in (("net",) if part3 else ("net", "table"))]
    return pd.concat(out).assign(game=game)[["game", "what", "seed", "t", "level", "average"]]


def holes_of(game, whats):
    import t53_runs as R
    return pd.concat([pd.read_csv(R.HOLES / f"{R.S.file_of(game)}-{w}.csv").assign(game=game, what=w) for w in whats])


def main():
    import t53_runs as R
    import t53_report
    todo = R.games()
    if any(R.missing(x[4]) for x in todo):
        raise SystemExit("not every run is there")
    S = R.S
    games = pd.read_csv(S.TABLE)
    runs = pd.concat([readings(g) for g in games.game])
    holes = pd.concat([holes_of(g, ("net", "table")) for g in games.game])
    beside = pd.concat([pd.read_csv(R.BESIDE / f"{S.file_of(g)}.csv").assign(game=g) for g in games.game])
    d = numbers(games, runs, holes, beside, pd.read_csv(S.HOME / "ucf.csv"))
    s = pd.DataFrame([dict(game=g) | json.loads((R.SIGNS / f"{S.file_of(g)}.json").read_text()) for g, r in zip(games.game, games.rules) if R.card_of(r)])
    d = d.merge(s[["game", "cap", "wins", "factor"]], on="game", how="left")
    three = pd.DataFrame()
    if any(x[0] == 3 for x in todo):
        three = pd.read_csv(S.CHOSEN)
        h = pd.concat([holes_of(g, ("net",)) for g in three.game])
        f = {who: np.log(q.as_is / q.exact).groupby(q.game).mean() for who, q in h.groupby("who")}
        by = {s: np.exp(np.log(q.as_is / q.exact).groupby(q.game).mean()) for s, q in h[h.who == "net"].groupby("seed")}
        more = pd.concat([readings(g, True) for g in three.game])
        three = three.rename(columns={"factor": "habit", "sign": "says"})
        three = three.assign(sign=three.says == "yes", factor=three.game.map(f["net"]), average=three.game.map(f["avg"]), seed1=three.game.map(by[1]), seed2=three.game.map(by[2]), rare=three.game.map(h[h.who == "net"].groupby("game").rare.first()),
                             net=three.game.map(np.log(more[(more.what == "net") & (more.t == 1000)].set_index("game").level).groupby("game").mean()))
        runs, holes = pd.concat([runs, more]), pd.concat([holes, h])
    t53_report.write(d, three, runs, holes)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "tables"):
        sys.exit(__doc__)
    if not test():
        sys.exit(1)
    if what == "tables":
        main()
