"""Topic 34: chance's exact share and visits per chance node on topic 33's 194 games

    python experiments/t34_shares.py [JOBS]     -> results/t34-shares.csv

As `t27_noise.py shares`, which has the 276 corpus games, plus the number of chance events on a path (chance_depths:
the most on any path). Visits are for 10^7 nodes and grow in proportion.
"""

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import t27_noise as noise
import t33_runs


def one(name):
    row = noise.shares_one(name)
    tree = noise.tree_of(name)
    deep = tree.down_add((tree.kind[tree.eparent] == 1).astype(float))
    row["chance_depths"] = int(deep.max())
    return row


if __name__ == "__main__":
    noise.idle()
    games = t33_runs.games()
    games = games[games["set"] != "rest"].game.tolist()
    old = noise.corpus()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, initializer=noise.idle) as pool:
        d = pd.DataFrame(pool.map(one, games + [g for g in old if g not in set(games)], chunksize=1))
    d["fresh"] = d.game.isin(games)
    d.sort_values("game").to_csv(noise.RESULTS / "t34-shares.csv", index=False)
    print(len(d), "games,", d.fresh.sum(), "fresh; check", d.check.max(), "seconds", d.seconds.sum())
