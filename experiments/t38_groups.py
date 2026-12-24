"""Topic 38, added after the results: the spreads when whole base games are resampled and not single games

    python experiments/t38_groups.py      -> results/t38-groups.csv

Many of the 120 games are changed versions of one base game (37 Leduc games of 8), so they aren't independent. The base game is the name up to the first
`+`. Shares within 3 times and R^2 are recomputed here from the stored runs, apart from t38_forecast.py. 10,000 resamplings, seed 380; 5% and 95%.
"""
import numpy as np
import pandas as pd

from t17_runs import RESULTS

RULES = {"old": "1000", "new": "1000/hold:10", "growing": "1000/hold:sqrt:0.3"}


def main():
    t, g = pd.read_csv(RESULTS / "t38-traits.csv").set_index("game"), pd.read_csv(RESULTS / "t35-games.csv")
    g = g[(g["set"] == "new") & ~g.settled].set_index("game")
    t, d = t.loc[g.index], pd.read_csv(RESULTS / "t35-new.csv.gz")
    d = d[d.game.isin(g.index)]
    y = np.log10(d.nash_conv / d.game.map(g.range)).groupby([d.batch, d.game]).mean()
    size, G, E = np.log10(t.infosets), np.log10(t.G.clip(lower=0.00061)), np.log10(t.evpi.clip(lower=0.0002))
    guess = {"constant": 0 * size, "infosets": 0.52 * size, "G": 0.46 * size + 0.63 * G, "EVPI": 0.60 * size + 0.59 * E}
    base = g.index.str.split("+").str[0]
    members = [np.flatnonzero(base == b) for b in base.unique()]
    rng, rows = np.random.default_rng(380), []
    picks = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(10_000)]
    for rule, batch in RULES.items():
        v = y[batch].loc[g.index].values
        gap = {n: v - p.values for n, p in guess.items()}

        def score(i):
            e = {n: x[i] - x[i].mean() for n, x in gap.items()}
            s, r = {n: 100 * (abs(x) <= np.log10(3)).mean() for n, x in e.items()}, {n: 1 - (x ** 2).sum() / (e["constant"] ** 2).sum() for n, x in e.items()}
            return {**{f"share {n}": q for n, q in s.items()}, **{f"R2 {n}": q for n, q in r.items()}, "gain of G in share": s["G"] - s["infosets"], "gain of G in R2": r["G"] - r["infosets"], "EVPI minus G in share": s["EVPI"] - s["G"]}

        here, many = score(np.arange(len(v))), pd.DataFrame([score(i) for i in picks])
        rows += [dict(rule=rule, what=k, value=q, low=many[k].quantile(0.05), high=many[k].quantile(0.95), groups=len(members)) for k, q in here.items()]
    d = pd.DataFrame(rows).round(3)
    d.to_csv(RESULTS / "t38-groups.csv", index=False, lineterminator="\n")
    print(d.to_string())


if __name__ == "__main__":
    main()
