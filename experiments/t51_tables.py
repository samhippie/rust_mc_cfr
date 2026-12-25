"""Topic 51: spreads, verdicts and tables from the finished runs

    python experiments/t51_tables.py test       the analysis on made-up numbers
    python experiments/t51_tables.py tables     results/t51b-runs.csv.gz, t51b-holes.csv.gz, t51b-effects.csv.gz, t51b-verdicts.json, t51b-tables.md; refuses unless every run is there and `test` holds
(`spreads` is called by t51_runs.py; with `v1` behind the command it is the first, stopped version, see t51_games.py)

RAW error of a run: geometric mean of the network's NashConv over the payoff range, passes 801 to 1,000, every 7th. LAG: that over the exact update's in the same game. EFFECTS,
one number a draw, all in ln, seeds averaged first:
  P1  five cards over three, mean of both raises          P2  three raises over one, mean of both card numbers           (arm `practice`)
  P3  P1 of the network minus P1 of the table             P4  arm `games` over arm `practice`, three cards and one raise
  P5  hole factor of `plain` and of `share` on the largest shape
Where the exact update's level is under 1e-6 of the payoff range, that game has no lag (amendment 11): the pairs it is in are left out of the lag's means, and a draw without a pair is
left out. BAND: 5% to 95% of 10,000 redrawings of the draws, numpy's default_rng(51).

VERDICTS. holds: both measures past the line and both bands without 1. against: both past the other line and both bands wholly on the near side of the line for `holds` (written in
amendment 10 for P1 to P3, used for P4 and P5 as well). P3 and P4 compare runs on the same game, so there the exact update's level falls out and lag and raw error are the same number
unless a lag is missing. P5 has one measure, the share of `plain`'s mean ln(hole factor) that is gone with the share; no verdict if `plain`'s mean factor, exp(mean ln), is under 1.65.

KINDS. `kind` (t51_traits.py) names games that are the same but for the cards' names; `by kind` is the band if whole kinds of three-card games are redrawn instead of single draws. In
the first version the 20 three-card games were only four kinds. No verdict uses it.
"""

import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import t51_games as S                                                       # which version

import numpy as np
import pandas as pd

N = S.WANTED                                                                # draws
LINES = {"P1": (1.5, 1.15), "P2": (1.5, 1.15), "P3": (1.3, 1.1), "P4": (0.67, 0.87)}      # holds, against
SHARES, ENOUGH, FLOOR, FACTOR, DRAWN = (0.5, 0.2), 1.65, 1e-6, 1.5, 10_000
SHAPES = [(3, 1), (5, 1), (3, 3), (5, 3)]


# ---------------------------------------------------------------- the analysis, from frames alone


def redrawn(n):
    return np.random.default_rng(51).integers(n, size=(DRAWN, n))


def band(x):
    x = np.asarray(x, float)
    return tuple(np.quantile(x[redrawn(len(x))].mean(1), (0.05, 0.95)))


def band_by(x, groups):
    """The same with whole groups redrawn"""
    x, groups = np.asarray(x, float), np.asarray(groups)
    names = sorted(set(groups))
    total, count = np.array([x[groups == g].sum() for g in names]), np.array([(groups == g).sum() for g in names])
    i = redrawn(len(names))
    return tuple(np.quantile(total[i].sum(1) / count[i].sum(1), (0.05, 0.95)))


def logs(runs, measure, arm):
    """ln of the measure, seeds averaged: rows draws, columns (cards, raises). runs: draw, cards, raises, arm, seed, raw, exact"""
    d = runs[runs.arm == arm]
    x = np.log(d.raw)
    if measure == "lag":
        x = (x - np.log(d.exact)).where(d.exact >= FLOOR)
    return x.groupby([d.draw, d.cards, d.raises]).mean().unstack(["cards", "raises"]).sort_index()


def cards(runs, measure, arm="practice"):
    x = logs(runs, measure, arm)
    return pd.concat([x[5, r] - x[3, r] for r in (1, 3)], axis=1).mean(axis=1).dropna()


def raises(runs, measure, arm="practice"):
    x = logs(runs, measure, arm)
    return pd.concat([x[c, 3] - x[c, 1] for c in (3, 5)], axis=1).mean(axis=1).dropna()


def effects(runs):
    """{prediction: {measure: a series by draw}}"""
    out = {"P1": {m: cards(runs, m) for m in ("lag", "raw")}, "P2": {m: raises(runs, m) for m in ("lag", "raw")}}
    out["P3"] = {m: (cards(runs, m) - cards(runs, m, "table")).dropna() for m in ("lag", "raw")}
    out["P4"] = {m: (logs(runs, m, "games")[3, 1] - logs(runs, m, "practice")[3, 1]).dropna() for m in ("lag", "raw")}
    return out


def judge(name, values, bands):
    """values, bands: of every measure, as ratios"""
    holds, against = LINES[name]
    if holds > 1:
        if all(v >= holds for v in values) and all(low > 1 for low, _ in bands):
            return "holds"
        return "against" if all(v <= against for v in values) and all(high < holds for _, high in bands) else "undecided"
    if all(v <= holds for v in values) and all(high < 1 for _, high in bands):
        return "holds"
    return "against" if all(v >= against for v in values) and all(low > holds for low, _ in bands) else "undecided"


def protection(plain, share):
    """plain, share: a draw's mean ln(hole factor), by draw. The share of plain's mean that is gone, its band, and the verdict"""
    a, b = plain.sort_index().to_numpy(float), share.sort_index().to_numpy(float)
    assert list(plain.sort_index().index) == list(share.sort_index().index)
    i = redrawn(len(a))
    with np.errstate(divide="ignore", invalid="ignore"):
        gone, some = 1 - b.mean() / a.mean(), 1 - b[i].mean(1) / a[i].mean(1)
    low, high = np.quantile(some, (0.05, 0.95))
    if math.exp(a.mean()) < ENOUGH:
        return gone, (low, high), "no verdict"
    return gone, (low, high), "holds" if gone >= SHARES[0] and low > 0 else "against" if gone <= SHARES[1] and high < SHARES[0] else "undecided"


def ranks(a, b):
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank()))


# ---------------------------------------------------------------- made-up numbers


def made(rng, five=0.0, three=0.0, network=0.0, practice=0.0, noise=0.0, between=0.0, draws=N):
    """Runs with known effects in ln: `five` cards and `three` raises on everything, `network` on five cards for the network alone, `practice` for the many games on the smallest shape"""
    rows = []
    for d in range(draws):
        own = between * rng.normal(size=2)
        for c, r in SHAPES:
            exact = math.exp(-6 + 0.3 * (c == 5) - 0.2 * (r == 3) + rng.normal())
            for arm in ("practice", "table", "games"):
                for s in (1, 2):
                    lag = (five + own[0]) * (c == 5) + (three + own[1]) * (r == 3) + network * (c == 5) * (arm != "table") + practice * (arm == "games") + noise * rng.normal()
                    rows.append(dict(draw=d, cards=c, raises=r, arm=arm, seed=s, raw=exact * 2 * math.exp(lag), exact=exact))
    return pd.DataFrame(rows)


def whole_tables():
    """The tables themselves from made-up frames in memory: what goes in has to come out in the right cell"""
    import t51_report as P
    rng = np.random.default_rng(5)
    runs = made(rng, 0.6, 0.02, 0.4, -0.5, 0.05, 0.1)
    large = runs[(runs.arm == "practice") & (runs.cards == 5) & (runs.raises == 3)]
    runs = pd.concat([runs[~((runs.arm == "games") & (runs.cards == 5) & (runs.raises == 3))], large.assign(arm="plain"), large.assign(arm="share")])
    runs["average"], runs["seconds"] = runs.raw * np.exp(-0.2 - 0.3 * (runs.cards == 5)), 10.0
    depth = {"plain": 0.9, "share": 0.3, "games": 0.1, "practice": 0.5}
    holes = pd.DataFrame([dict(draw=r.draw, cards=r.cards, raises=r.raises, arm=r.arm, who=w, seed=r.seed, ln=depth[r.arm] + 0.01 * rng.normal(), rare=7) for r in runs[runs.arm != "table"].itertuples() for w in ("net", "avg")])
    traits = runs[(runs.arm == "practice") & (runs.seed == 1)][["draw", "cards", "raises", "exact", "raw"]].copy()
    traits = traits.assign(table=traits.draw != 2, kind=[f"{d % 4}" if c == 3 else f"{d}" for d, c in zip(traits.draw, traits.cards)], nash_conv=1e-13, mix_share=np.log(traits.raw).rank() / 100, mix_places=5)
    out, stored, by_draw = P.build(runs, holes, traits)
    text = {x.split("|")[1].strip().split("**")[1]: [y.strip() for y in x.split("|")[2:-1]] for x in out if x.startswith("| **P")}
    first = lambda x: float(x.split()[0])                                   # noqa: E731
    ok = [abs(first(text["P1."][0]) - math.e) < 0.25, text["P1."][3] == "**holds**", abs(first(text["P2."][0]) - 1.02) < 0.12, text["P2."][3] == "**against**", abs(first(text["P3."][0]) - math.exp(0.4)) < 0.06, text["P3."][3] == "**holds**",
          abs(first(text["P4."][1]) - math.exp(-0.5)) < 0.03, text["P4."][3] == "**holds**", text["P5."][0].startswith("67% gone"), text["P5."][3] == "**holds**", abs(stored["P5"]["plain"] - math.exp(0.9)) < 0.02, abs(stored["P5"]["share"] - math.exp(0.3)) < 0.02]
    ok += [stored["common"] == {"31": [0, 2 * N], "51": [0, 2 * N], "33": [0, 2 * N], "53": [2 * N, 2 * N]}, len(by_draw) == N, by_draw.table.sum() == N - 1]
    gauge = next(x for x in out if x.startswith("| network, equal practice")).split("|")
    ok += [abs(first(gauge[2].strip()) - math.exp(0.3)) < 0.011, abs(first(gauge[3].strip()) - 1) < 0.011]
    rank = next(x for x in out if x.startswith("| raw | +")).split("|")
    ok += [first(rank[2].strip()) > 0.97, first(rank[3].strip()) > 0.97]
    return ok


def test():
    rng, ok = np.random.default_rng(1), []
    near = lambda a, b, by=1e-9: abs(a - b) < by                            # noqa: E731
    d = made(rng, 0.7, 0.3, 0.2, -0.4)
    e = effects(d)
    ok += [near(e["P1"]["lag"].mean(), 0.9), near(e["P2"]["lag"].mean(), 0.3), near(e["P3"]["lag"].mean(), 0.2), near(e["P3"]["raw"].mean(), 0.2), near(e["P4"]["lag"].mean(), -0.4), near(e["P4"]["raw"].mean(), -0.4)]
    ok += [all(len(x) == N for m in e.values() for x in m.values())]
    # the raw error has the exact update's own differences in it, draw by draw
    x = d[(d.arm == "practice") & (d.seed == 1)].set_index(["draw", "cards", "raises"]).exact.map(math.log)
    by_hand = [np.mean([x[k, 5, r] - x[k, 3, r] for r in (1, 3)]) + 0.9 for k in range(N)]
    ok += [np.allclose(e["P1"]["raw"], by_hand)]
    # seeds and pairs by hand on one draw
    y = d[d.draw == 3].copy()
    y.loc[(y.arm == "practice") & (y.cards == 5) & (y.raises == 1) & (y.seed == 2), "raw"] *= math.e ** 2
    ok += [near(effects(y)["P1"]["lag"][3], 0.9 + 0.5), near(effects(y)["P2"]["lag"][3], 0.3 - 0.5), near(effects(y)["P4"]["lag"][3], -0.4)]
    # a lag that is left out: only its pairs go, the raw error stays
    z = d.copy()
    z.loc[(z.draw == 4) & (z.cards == 3) & (z.raises == 1), ["exact", "raw"]] *= 1e-7
    z.loc[(z.draw == 5) & (z.cards == 3), ["exact", "raw"]] *= 1e-7
    f = effects(z)
    ok += [near(f["P1"]["lag"][4], 0.9), 5 not in f["P1"]["lag"].index, len(f["P1"]["lag"]) == N - 1, near(f["P2"]["lag"][5], 0.3), len(f["P2"]["lag"]) == N, len(f["P1"]["raw"]) == N, f["P1"]["raw"][4] > 5, 4 not in f["P4"]["lag"].index, len(f["P4"]["raw"]) == N]
    # bands: a normal sample's 90% band is about 1.645 standard errors wide on each side; the same every time; whole groups
    v = rng.normal(size=400)
    low, high = band(v)
    ok += [near((high - low) / 2 / (v.std() / 20), 1.645, 0.06), band(v) == band(v), low < v.mean() < high]
    ok += [np.allclose(band_by(v, np.arange(400)), band(v)), band_by(np.repeat([0.0, 1.0], 10), np.repeat(["a", "b"], 10)) == (0.0, 1.0), band(np.repeat([0.0, 1.0], 10))[0] > 0.2]
    # verdicts at their edges
    b = lambda *x: list(x)                                                  # noqa: E731
    cases = [("P1", (1.5, 1.6), b((1.01, 2), (1.2, 2)), "holds"), ("P1", (1.49, 1.6), b((1.01, 2), (1.2, 2)), "undecided"), ("P1", (1.5, 1.6), b((0.99, 2), (1.2, 2)), "undecided"), ("P1", (1.15, 1.0), b((0.9, 1.49), (0.8, 1.2)), "against"),
             ("P1", (1.16, 1.0), b((0.9, 1.49), (0.8, 1.2)), "undecided"), ("P1", (1.15, 1.0), b((0.9, 1.5), (0.8, 1.2)), "undecided"), ("P2", (0.5, 0.4), b((0.3, 0.8), (0.3, 0.6)), "against"), ("P2", (1.2, 1.6), b((1.1, 1.4), (1.1, 1.9)), "undecided"),
             ("P3", (1.3, 1.3), b((1.01, 2), (1.01, 2)), "holds"), ("P3", (1.1, 1.1), b((0.9, 1.29), (0.9, 1.29)), "against"), ("P3", (1.1, 1.1), b((0.9, 1.31), (0.9, 1.29)), "undecided"),
             ("P4", (0.67, 0.6), b((0.5, 0.99), (0.4, 0.8)), "holds"), ("P4", (0.67, 0.6), b((0.5, 1.01), (0.4, 0.8)), "undecided"), ("P4", (0.68, 0.6), b((0.5, 0.9), (0.4, 0.8)), "undecided"), ("P4", (0.87, 1.2), b((0.68, 1.1), (0.7, 2)), "against"),
             ("P4", (0.86, 1.2), b((0.68, 1.1), (0.7, 2)), "undecided"), ("P4", (0.87, 1.2), b((0.66, 1.1), (0.7, 2)), "undecided")]
    ok += [judge(n, v, w) == want for n, v, w, want in cases]
    # P5
    s = lambda x: pd.Series(x, dtype=float)                                 # noqa: E731
    base = s(rng.normal(0.8, 0.3, N))
    ok += [protection(base, 0.4 * base)[2] == "holds", near(protection(base, 0.4 * base)[0], 0.6), protection(base, 0.6 * base)[2] == "undecided", protection(base, 0.9 * base)[2] == "against", protection(base, 1.3 * base)[2] == "against",
           protection(base - base.mean() + 0.49, 0 * base)[2] == "no verdict", protection(base - base.mean() + 0.51, 0 * base)[2] == "holds"]
    wild = s([8.0] + [0.45] * (N - 1))
    ok += [protection(wild, s([0.0] + [0.6] * (N - 1)))[2] == "undecided", near(protection(s([1, 3]), s([1, 1]))[0], 0.5)]
    # with noise the band covers the truth about nine times in ten
    hit = 0
    for k in range(200):
        x = effects(made(np.random.default_rng(k), 0.5, 0.2, 0.1, -0.3, 0.3, 0.6))["P1"]["lag"]
        low, high = band(x)
        hit += low < 0.6 < high
    ok += [160 <= hit <= 192]
    ok += [near(ranks([1, 2, 3, 9], [2, 3, 5, 6]), 1), near(ranks([1, 2, 3], [3, 2, 1]), -1)]
    ok += whole_tables()
    print(f"{'ok  ' if all(ok) else 'FAIL'} analysis for {N} draws: {sum(map(bool, ok))} of {len(ok)} checks on made-up numbers; the band covers the truth in {hit} of 200 made-up topics")
    return all(map(bool, ok))


# ---------------------------------------------------------------- the real runs


def reading(f):
    d = pd.read_csv(f)
    return d[(d.t > 800) & (d.t % 7 == 0)]


def geo(x):
    return math.exp(np.log(x).mean())


def read(draws, arms):
    """One row a run"""
    import t51_runs as R
    rows = []
    for s in draws:
        exact = {k: reading(R.exact_of(s, k).with_suffix(".csv")) for k in SHAPES}
        assert all(len(x) == 28 for x in exact.values())
        for arm in arms:
            for k in R.ARMS[arm]:
                d = reading(R.stem(s, k, arm).with_suffix(".csv"))
                for seed, x in d.groupby("seed"):
                    assert len(x) == 28 and (x[["level", "average"]] > 0).all().all(), (s, k, arm, seed)
                    rows.append(dict(draw=s, cards=k[0], raises=k[1], arm=arm, seed=seed, raw=geo(x.level), average=geo(x.average), exact=geo(exact[k].level), seconds=x.seconds.iloc[0]))
    return pd.DataFrame(rows)


def spreads(draws):
    """Only spreads between draws, never an effect. P1 and P2 can stop the topic; P3 and P4 are printed beside them (amendment 18)"""
    import t51_runs as R
    e = effects(read(draws, ["practice", "table", "games"]))
    limit, rows = math.log(1.5), []
    for name in ("P1", "P2", "P3", "P4"):
        for m, x in e[name].items():
            sd = float(x.std(ddof=1))
            rows.append(dict(prediction=name, measure=m, draws=len(x), spread=round(sd, 3), reach=round(math.exp(1.96 * sd / math.sqrt(N)), 3), counts=name in ("P1", "P2"), fine=bool(1.96 * sd / math.sqrt(N) <= limit and len(x) > 1)))
    print(pd.DataFrame(rows).to_string(index=False))
    go = all(r["fine"] for r in rows if r["counts"])
    (R.HOME / "go.json").write_text(json.dumps(dict(go=go, spreads=rows), indent=1))
    print(f"chance's reach with {N} draws is at most 1.5: the rest may run" if go else f"STOP: chance reaches more than 1.5 with {N} draws")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what == "test":
        sys.exit(not test())
    if what != "tables":
        sys.exit(__doc__)
    import t51_report
    t51_report.tables()
