"""Topic 17's games: 200 unsettled ones of each of three families that no run has touched -> results/t17-games.csv

    python experiments/t17_games.py

Topic 25's generator with the seeds `t17 FAMILY`: signal and duel games (one in four with a transform) and Leduc with one or two transforms;
20 to 60,000 nodes, chance and a choice for both players, no name and no tree used before. Kind: E4's test (t35_games.settled). `place`
counts the unsettled games of a family in the order drawn; topic 17 halves them by its parity. The number drawn and the settled ones go to
results/t17-drawn.csv.
"""

import random
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import t25_curve
import t27_noise
import t34_runs
import t35_games
from t34_runs import RESULTS, room

t34_runs.LAB = t35_games.LAB = t34_runs.HOME.parent / "t35" / "bin" / "lab-2982ba6+t35.exe"
FAMILIES, EACH = ["signal", "duel", "leduc"], 200
WORK = t34_runs.HOME.parent / "t17"

if __name__ == "__main__":
    t27_noise.idle()
    t35_games.WORK = WORK
    names, rows, drawn = t35_games.used() | set(pd.read_csv(RESULTS / "t35-games.csv").game), [], []
    have = {h[:16] for f in ("t25", "t35") for h in pd.read_csv(RESULTS / f"{f}-games.csv").tree.dropna()}
    with ProcessPoolExecutor(6, initializer=t27_noise.idle) as pool:
        have |= {x[0] for x in pool.map(t35_games.look, pd.read_csv(RESULTS / "t04-games.csv.gz").game, chunksize=8)}
        for family in FAMILIES:
            rng, tried, unfit, settled, k = random.Random(f"t17 {family}"), 0, 0, 0, 0
            while k < EACH:
                batch = []
                while len(batch) < 48:
                    n = t25_curve.draw(family, rng)
                    tried += 1
                    if n not in names:
                        names.add(n)
                        batch.append(n)
                fit = []
                for n, (h, nodes, seqs, choice) in zip(batch, pool.map(t35_games.look, batch)):
                    if choice and 20 <= nodes <= 60000 and h not in have:
                        have.add(h)
                        fit.append((n, nodes, seqs, h))
                    else:
                        unfit += 1
                if not fit:
                    continue
                room()
                kind = t35_games.settled([x[0] for x in fit])
                for n, nodes, seqs, h in fit:
                    if k == EACH:
                        break
                    if kind["last"][n] < 1e-12:
                        settled += 1
                    else:
                        rows.append(dict(game=n, family=family, place=k, nodes=nodes, seqs=seqs, tree=h, range=kind.range[n], last=kind["last"][n]))
                        k += 1
                print(family, "drawn", tried, "unfit", unfit, "settled", settled, "unsettled", k, flush=True)
            drawn.append(dict(family=family, drawn=tried, unfit=unfit, settled=settled, unsettled=k))
    pd.DataFrame(rows).to_csv(RESULTS / "t17-games.csv", index=False)
    pd.DataFrame(drawn).to_csv(RESULTS / "t17-drawn.csv", index=False)
