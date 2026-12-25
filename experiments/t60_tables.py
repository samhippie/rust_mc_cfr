"""Topic 60, part C: C1 and C2 with bands and controls, and what the amendments want beside them

    python experiments/t60_tables.py        results/t60-numbers.csv (one row a game), t60-links.csv (every rank correlation), t60-verdicts.json. Refuses unless every run is there and the tests of t60_measure.py hold

Columns, all but G and EVPI natural logs of an error over the payoff range:
  net_1000, table_1000   topic 53's stored numbers: last policy at pass 1,000, mean of two seeds. net_average: the network's averaged weights
  sampled                averaged policy at 10^7 nodes, mean of four seeds
  G                      summed over both players, over the range
  cfr                    plain CFR's averaged policy after 100 passes, the one G is measured against
"""

import json
import math
import re
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import t60_core as C
import t60_measure as M

OLD_GAMES = ("signal:seed=8988", "signal:seed=1190")
LINKS = [                                                                   # name, the two columns, what else
    ("C1", "net_1000", "sampled", {}, "network with sampled (decides C1)"),
    ("C2", "net_1000", "G", {}, "network with G (decides C2)"),
    ("C2 less cfr", "net_1000", "G", dict(more="cfr"), "network with G, CFR's error after 100 passes taken out by a line for each family"),
    ("C2 less cfr, curve", "net_1000", "G", dict(more="cfr", power=3), "the same by a curve for each family"),
    ("net cfr", "net_1000", "cfr", {}, "network with CFR's error after 100 passes"),
    ("net cfr less G", "net_1000", "cfr", dict(more="G"), "network with CFR's error, G taken out by a line"),
    ("C1 less cfr", "net_1000", "sampled", dict(more="cfr"), "network with sampled, CFR's error taken out by a line"),
    ("table sampled", "table_1000", "sampled", {}, "table with sampled"),
    ("table G", "table_1000", "G", {}, "table with G"),
    ("table G less cfr", "table_1000", "G", dict(more="cfr"), "table with G, CFR's error taken out by a line"),
    ("table cfr", "table_1000", "cfr", {}, "table with CFR's error"),
    ("sampled G", "sampled", "G", {}, "sampled with G"),
    ("sampled cfr", "sampled", "cfr", {}, "sampled with CFR's error"),
    ("average sampled", "net_average", "sampled", {}, "network's averaged weights with sampled"),
    ("average G", "net_average", "G", {}, "network's averaged weights with G"),
    ("sampled seeds", "sampled_12", "sampled_34", {}, "sampled: seeds 1 and 2 with seeds 3 and 4"),
    ("old: table", "net_1000", "table_1000", {}, "OLD: network with table"),
    ("old: ucf", "net_1000", "ucf", {}, "OLD: network with UCF after 100 passes"),
]
OTHER_WAYS = (("second power", dict(curve=2)), ("ranks in each family", dict(ranks="family")))                         # of taking out size, for C1 and C2


def join(old, runs, traits):
    """old: topic 53's numbers, which are errors over the range in the file; runs: game, seed, nash_conv in payoffs; traits: game, G, cfr, evpi (over the range)"""
    d = old.set_index("game")[["number", "family", "nodes", "infosets", "range", "net_1000", "net_average", "table_1000", "ucf"]].copy()
    for k in ("net_1000", "net_average", "table_1000", "ucf"):
        d[k] = np.log(d[k])
    x = runs.assign(l=np.log(np.maximum(runs.nash_conv.to_numpy(float), 1e-17) / runs.game.map(d["range"]).to_numpy(float)))
    d["sampled"] = x.groupby("game").l.mean()
    d["sampled_12"], d["sampled_34"] = x[x.seed <= 2].groupby("game").l.mean(), x[x.seed >= 3].groupby("game").l.mean()
    d["sampled_spread"] = x.groupby("game").l.std()
    t = traits.set_index("game")
    d["G"], d["cfr"], d["evpi"] = t.G, np.log(t.cfr.clip(lower=1e-17)), t.evpi
    return d.reset_index()


def once(d):
    """Leduc games that differ only by their noise as one: means of their columns"""
    base = [re.sub(r"\+noise:[^+]*", "", g) if f == "leduc" else g for g, f in zip(d.game, d.family)]
    return d.assign(game=base).groupby(["family", "game"], as_index=False).mean(numeric_only=True)


def links(d, **quick):
    out = []

    def add(key, which, x, a, b, k, name):
        out.append(dict(key=key, games=which, name=name) | {("n" if s == "games" else s): v for s, v in M.number(x, a, b, **k, **quick).items()})

    less = d[~d.game.isin(OLD_GAMES)]
    for key, a, b, k, name in LINKS:
        add(key, "all", d, a, b, k, name)
        for f in ("signal", "duel", "leduc"):
            add(key, f, d[d.family == f], a, b, k, name)
        add(key, "without the two old ones", less, a, b, k, name)
    for key, a, b, k, name in LINKS[:3]:
        add(key, "near copies once", once(d), a, b, k, name)
        for way, more in OTHER_WAYS:
            add(key, way, d, a, b, k | more, name)
    return pd.DataFrame(out)


def test():
    """Made-up files in, numbers in the right place out"""
    rng, old, runs, traits = np.random.default_rng(3), [], [], []
    for i in range(60):
        g, f = f"{('signal', 'duel', 'leduc')[i % 3]}:{i // 6 if i % 3 == 2 else i}+noise:0.1:{i}", ("signal", "duel", "leduc")[i % 3]
        old.append(dict(game=g, number=i + 1, family=f, nodes=300 * (i // 6 if f == "leduc" else i + 1) + 300, infosets=5, range=2.0 + i, net_1000=math.exp(rng.normal()), net_average=1.0, table_1000=math.e, ucf=2.0))
        runs += [dict(game=g, seed=s, nash_conv=(2.0 + i) * math.exp(-i / 10 + s / 10)) for s in (4, 2, 1, 3)]
        traits.append(dict(game=g, G=i / 60, cfr=math.exp(-i), evpi=0.5))
    d = join(pd.DataFrame(old), pd.DataFrame(runs).sample(frac=1, random_state=1), pd.DataFrame(traits[::-1]))
    r = d[d.number == 18].iloc[0]                                           # i = 17
    near = lambda a, b: abs(a - b) < 1e-9                                   # noqa: E731
    o = once(d)
    ok = [len(d) == 60, near(r.sampled, -1.7 + 0.25), near(r.sampled_12, -1.7 + 0.15), near(r.sampled_34, -1.7 + 0.35), near(r.G, 17 / 60), near(r.cfr, -17), near(r.net_1000, math.log(old[17]["net_1000"])), near(r.table_1000, 1), near(r.net_average, 0), not d.isna().any().any()]
    ok += [len(o) == 50, near(o[(o.family == "leduc") & (o.game == "leduc:0")].G.iloc[0], (2 + 5) / 120)]
    # planted: the network's error follows sampled play and not G
    s = d.assign(net_1000=d.sampled * np.where(d.number % 2, 1, 1.001) + 0.8 * rng.normal(size=60), G=rng.normal(size=60), sampled=rng.normal(size=60))
    s["net_1000"] = s.sampled + 0.2 * rng.normal(size=60)
    t = links(s, n=300, swaps=20).set_index(["key", "games"])
    ok += [M.verdict(t.loc[("C1", "all")]) == "holds", t.loc[("C1", "all")].r > 0.8, abs(t.loc[("C2", "all")].r) < 0.35, t.loc[("C1", "duel")].n == 20, t.loc[("C1", "near copies once")].n == 50, len(t) == 5 * len(LINKS) + 9]
    ok += [near(t.loc[("C1", "duel")].r, M.number(s[s.family == "duel"], "sampled", "net_1000", n=0, swaps=0)["r"])]
    ok += [near(t.loc[("C2 less cfr", "all")].r, M.number(s, "net_1000", "G", more="cfr", n=0, swaps=0)["r"])]
    return ok


def gather():
    import t60_runs as R
    games = R.games()
    rows = []
    for r in games.itertuples():
        for s in R.SEEDS:
            x = pd.read_csv(C.HOME / "runs" / f"{r.number:02d}-{s}.csv", comment="#").sort_values("steps").iloc[-1]
            assert (x.game, x.seed, x.rule, x.estimator, str(x.batch)) == (r.game, s, R.RULE, R.EST, R.BATCH) and 0 <= x.touches - R.NODES < 20_000, x
            rows.append(dict(game=r.game, seed=s, nash_conv=x.nash_conv))
    d = join(pd.read_csv(C.RESULTS / "t53-numbers.csv"), pd.DataFrame(rows), R.stored())
    assert len(d) == 60 and not d.isna().any().any()
    return d


def main():
    import t60_tests
    if not t60_tests.main():
        sys.exit(1)
    d = gather()
    d.to_csv(C.RESULTS / "t60-numbers.csv", index=False)
    t = links(d)
    t.insert(3, "line", [M.verdict(x) if x["key"] in ("C1", "C2") else "" for x in t.to_dict("records")])
    t.to_csv(C.RESULTS / "t60-links.csv", index=False)
    x = t.set_index(["key", "games"])
    out = {k: dict(verdict=x.loc[(k, "all"), "line"]) | {c: float(x.loc[(k, "all"), c]) for c in ("r", "low", "high", "control", "control_low", "control_high")} for k in ("C1", "C2")}
    (C.RESULTS / "t60-verdicts.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    for r in t.to_dict("records"):
        print(f"{r['key']:20s} {r['games']:26s} {r['r']:+.2f} ({r['low']:+.2f} to {r['high']:+.2f}) control {r['control']:+.2f} ({r['control_low']:+.2f} to {r['control_high']:+.2f})  n {r['n']} lost {r['lost']} {r['line']}")
    print(d.groupby("family")[["net_1000", "table_1000", "sampled", "cfr", "sampled_spread"]].mean().assign(**{k: lambda y, k=k: np.exp(y[k]) for k in ("net_1000", "table_1000", "sampled", "cfr")}).to_string())
    print(d.groupby("family")[["G"]].agg(["min", "median", "max"]).to_string())


if __name__ == "__main__":
    C.settle()
    with C.turn():
        main()
    C.note("tables", C.cpu())
    print(f"{C.cpu():.1f} core-seconds")
