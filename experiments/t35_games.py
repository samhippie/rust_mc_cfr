"""Topic 35's games: new ones, their kind, and the larger ones

    python experiments/t35_games.py          -> results/t35-games.csv

120 unsettled and 60 settled games from topic 25's generator with new seeds, in topic 34's proportions of families, and a dozen larger
unsettled ones named beforehand (LARGE; SPARE holds each family's replacement). Kind: E4's test, plain CFR's last iterate under 10^-12
of the payoff range after 5,000 full passes = settled. No sampled run is looked at here. `visits` is the expected number of visits of the
median chance node in 10^7 nodes, `chance` chance's exact share of the variance, both as in topic 34 (external sampling at CFR's average).
"""

import random
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import t25_curve
import t27_noise
import t34_runs
from t34_runs import HOME, LAB, RESULTS, room

QUOTA = {"signal": (48, 26), "leduc": (37, 5), "duel": (30, 20), "liars-dice": (5, 9)}                 # unsettled, settled
LARGE = {"leduc": ["leduc:ranks=7:cap=1", "leduc:ranks=4:rounds=3:cap=1", "leduc:ranks=7:table=4127"],
         "liars-dice": ["liars-dice:sides=5:dice=1-1+skew:1:4410", "liars-dice:sides=3:dice=2-2"],
         "goofspiel": ["goofspiel:4:order=random:info=winners+noise:0.1:7121", "goofspiel:5+noise:0.1:5527"],
         "duel": ["duel:seed=3127:stages=4", "duel:seed=5096:stages=3:types=4", "duel:seed=6410:stages=4"],
         "signal": ["signal:seed=9058:rounds=2:ranks=6", "signal:seed=3829:ranks=9"]}
SPARE = {"leduc": "leduc:ranks=8:table=8203", "liars-dice": "liars-dice:sides=6:dice=1-1+noise:0.1:2093", "goofspiel": "goofspiel:5:info=winners:payoff=points+noise:0.3:6112",
         "duel": "duel:seed=2284:stages=3:actions=4", "signal": "signal:seed=9058:ranks=8"}
WORK = HOME.parent / "t35"


def used():
    """Every game named in a result file"""
    out = set()
    for p in [*RESULTS.rglob("*.csv"), *RESULTS.rglob("*.csv.gz")]:
        if not p.name.startswith("t35") and "game" in pd.read_csv(p, nrows=0, comment="#").columns:
            out |= set(pd.read_csv(p, usecols=["game"], comment="#", dtype=str).game.dropna())
    return out


def look(name):
    """The tree's hash and size, and whether both players have a choice and chance moves at all"""
    try:
        h, nodes, seqs = t25_curve.tree_id(name)
        kinds = {(k, e > 1) for k, _, e, _, _ in t25_curve.t04.export(name)[0]}
        return h[:16], nodes, seqs, {(1, True), (2, True), (3, True)} <= kinds
    except Exception as e:  # noqa: BLE001
        return repr(e)[:200], 0, 0, False


def settled(names):
    out = WORK / "kinds.csv"
    subprocess.run([str(LAB), "run", "--games", ",".join(names), "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", str(min(room(), 4)), "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
    d = pd.read_csv(out, comment="#").sort_values("steps").groupby("game").last().loc[names]
    span = [float(np.ptp(t.value[t.kind == 0])) for t in map(t27_noise.tree_of, names)]
    return pd.DataFrame({"range": span, "last": d.nash_conv_last / span}, index=names)


def visits(name):
    row = t27_noise.shares_one(name)
    return {"game": name, "chance": row["reach_chance"], "visits": row["reach_visits_median"]}


if __name__ == "__main__":
    t27_noise.idle()
    WORK.mkdir(exist_ok=True)
    names, rows = used(), []
    have = {h[:16] for h in pd.read_csv(RESULTS / "t25-games.csv").tree}
    with ProcessPoolExecutor(4, initializer=t27_noise.idle) as pool:
        have |= {x[0] for x in pool.map(look, pd.read_csv(RESULTS / "t04-games.csv.gz").game, chunksize=8)}
        for family, quota in QUOTA.items():
            rng, left, tried = random.Random(f"t35 {family}"), list(quota), 0
            while sum(left) and tried < 4000:
                batch = []
                while len(batch) < 24:
                    n = t25_curve.draw(family, rng)
                    tried += 1
                    if n not in names:
                        names.add(n)
                        batch.append(n)
                fit = []
                for n, (h, nodes, seqs, choice) in zip(batch, pool.map(look, batch)):
                    if choice and 20 <= nodes <= 60000 and seqs <= 350 and h not in have:
                        have.add(h)
                        fit.append((n, nodes, h))
                if fit:
                    room()
                    kind = settled([n for n, _, _ in fit])
                    for n, nodes, h in fit:
                        k = int(kind["last"][n] < 1e-12)
                        if left[k]:
                            left[k] -= 1
                            rows.append(dict(game=n, family=family, set="new", nodes=nodes, tree=h, range=kind.range[n], last=kind["last"][n], settled=bool(k)))
            print(family, "tried", tried, "missing", left, flush=True)
        for family, games in LARGE.items():
            for n in [*games, SPARE[family]]:
                if sum(r["family"] == family and r["set"] == "large" for r in rows) == len(games):
                    break
                kind = settled([n]).iloc[0]
                print(" ", n, f"{kind['last']:.1e}", flush=True)
                if kind["last"] >= 1e-12:
                    rows.append(dict(game=n, family=family, set="large", nodes=int(t27_noise.tree_of(n).n), tree="", range=kind.range, last=kind["last"], settled=False))
        d = pd.DataFrame(rows).merge(pd.DataFrame(pool.map(visits, [r["game"] for r in rows])), on="game")
    d.to_csv(RESULTS / "t35-games.csv", index=False)
    print(d.groupby(["set", "settled"]).agg(games=("game", "size"), nodes=("nodes", "median"), most=("nodes", "max"), visits=("visits", "median"), chance=("chance", "median")).round(2).to_string())
