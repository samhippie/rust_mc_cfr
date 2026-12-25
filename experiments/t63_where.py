"""Topic 63, step 2: what the instrumented runs say -> results/t63-where.csv (one row a game), results/t63-by-group.csv, results/t63-top-places.csv

    python experiments/t63_where.py

Per game and way of sampling, geometric means over the seeds there are (4 for the plain duels and their controls, 2 for the rest), everything over the payoff range:
  slope    of ln error in ln nodes from 10^7 to 10^8. Old play that is only washed out gives -2 (iteration t weighs t, so what came before S nodes weighs (S/t)^2), noise -0.5
  settled  nodes at which the last strategy's NashConv is under 10^-12 of the range for good (nan: never)
  reach1   nodes at which the average's error first falls to 1% of the range (straight line between the readings in ln-ln)
  old      share of the weight that went to moves the solution doesn't play which was there already at 10^7 nodes, over the places that hold the error (fall > 0)
  first, straight, odd   share of the falls that sits at a player's first decisions; at other places which the other player reaches by moves the solution plays; at places
           behind one or more moves of the other player that it doesn't play. Falls of single places, negative ones left out
"""

import csv

import numpy as np
import pandas as pd

import t63_lib as T
from t63_places import RUNS, games, rest, slug


def cross(nodes, error, level):
    low = np.minimum.accumulate(np.log(error))
    t, want = np.log(nodes), np.log(level)
    if low[0] <= want or low[-1] > want:
        return float("nan")
    i = int(np.argmax(low <= want))
    return float(np.exp(t[i - 1] + (t[i] - t[i - 1]) * (low[i - 1] - want) / (low[i - 1] - low[i])))


def one_run(game, way, seed, span):
    stem = RUNS / f"{slug(game)}-{way}-{seed}"
    c, p = pd.read_csv(f"{stem}.curve.csv"), pd.read_csv(f"{stem}.places.csv")
    e, last = c.average.to_numpy() / span, c["last"].to_numpy() / span
    bad = np.nonzero(last > 1e-12)[0]
    at7, at8 = (p[p.budget == b].set_index("infoset") for b in (10**7, 10**8))
    x = at8[at8.fall > 0]
    s = x.fall.sum()
    k7, k8 = int(np.argmin(abs(c.nodes - 10**7))), len(c) - 1
    return dict(error=e[k8], slope=np.log(e[k8] / e[k7]) / np.log(c.nodes[k8] / c.nodes[k7]), settled=float("nan") if len(bad) and bad[-1] == k8 else float(c.nodes[bad[-1] + 1 if len(bad) else 0]),
                reach1=cross(c.nodes.to_numpy(), e, .01), old=(at7.wrong.reindex(x.index) * x.fall).sum() / max((x.wrong * x.fall).sum(), 1e-300), first=x.fall[x.stage == 0].sum() / s,
                straight=x.fall[(x.stage > 0) & (x.their_odd == 0)].sum() / s, odd=x.fall[(x.stage > 0) & (x.their_odd > 0)].sum() / s, traversals=c.traversals[k8]), at8, c


if __name__ == "__main__":
    info = {r["game"]: float(r["payoff_max"]) - float(r["payoff_min"]) for r in csv.DictReader(open(T.RESULTS / "e4-corpus.csv", newline=""))}
    for r in csv.DictReader(open(T.RESULTS / "t63-variants-info.csv", newline=""), skipinitialspace=True):
        info.setdefault(r["game"], float(r["payoff_max"]) - float(r["payoff_min"]))
    rows, tops = [], []
    for g in dict.fromkeys(games() + rest()):
        row = dict(game=g)
        for way in ("one", "every"):
            seeds = [s for s in T.SEEDS if (RUNS / f"{slug(g)}-{way}-{s}.groups.csv").exists()]
            got = [one_run(g, way, s, info[g]) for s in seeds]
            d = pd.DataFrame([x[0] for x in got])
            for k in d:
                row[f"{k}_{way}"] = np.exp(np.log(d[k]).mean(skipna=False)) if k in ("error", "settled", "reach1", "traversals") else d[k].mean()
            row["seeds"] = len(seeds)
            top = got[0][1].sort_values("fall", ascending=False).head(6).reset_index()
            tops.append(top.assign(game=g, way=way, share=top.fall / (got[0][0]["error"] * info[g]), effective=top["sum"] ** 2 / top.square, largest=top["max"] / top["sum"], still_wrong=top.last_wrong / got[0][0]["traversals"]))
        row["ratio"] = row["error_one"] / row["error_every"]
        row["lag1"], row["lag_settled"] = row["reach1_one"] / row["reach1_every"], row["settled_one"] / row["settled_every"]
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(T.RESULTS / "t63-where.csv", index=False, float_format="%.5g")
    t = pd.concat(tops)[["game", "way", "infoset", "player", "stage", "own", "others", "their_odd", "my_odd", "share", "off", "n", "effective", "largest", "max_ratio", "still_wrong", "learn_n", "learn_max", "one_way", "every_way"]]
    t.to_csv(T.RESULTS / "t63-top-places.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    f = lambda v: f"{v:.3g}"  # noqa: E731
    print(d[["game", "seeds", "ratio", "slope_one", "slope_every", "settled_one", "settled_every", "lag_settled", "reach1_one", "reach1_every", "lag1"]].to_string(float_format=f))
    print(d[["game", "old_one", "old_every", "first_one", "straight_one", "odd_one", "first_every", "straight_every", "odd_every"]].to_string(float_format=f))
