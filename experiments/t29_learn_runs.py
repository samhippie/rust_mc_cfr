"""Topic 29, stage 2: the runs of t29_learn.py (rungs 3 and 4)

    python experiments/t29_learn_runs.py rates 3|4       rate and epochs, on the two games outside the list -> results/t29-rates.csv
    python experiments/t29_learn_runs.py batch           episodes a pass, on the same games -> results/t29-batch.csv
    python experiments/t29_learn_runs.py main            the six games, six recipes, both rungs, 4 seeds -> results/t29-learn.csv.gz
    python experiments/t29_learn_runs.py larger          after the fact: P1's recipe with 200,000 episodes a pass on the two games over 2x -> results/t29-larger.csv
    python experiments/t29_learn_runs.py together        rung 1 with both players updating at once, as in self-play -> results/t29-together.csv

Every process trains several runs side by side (t29_learn.py says why). JOBS processes at most, idle priority; topic 34's look at the
training's speed (`room`) sets how many. What was chosen is in RATES and BATCH, filled in after `rates` and `batch`, before `main`.
"""

import io
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t29_runs
import t34_runs
from t29_views import SIX, STEP, path
from t34_runs import RESULTS, room, training

TORCH = "C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe"
LEARN = str(t34_runs.RESULTS.parent / "experiments" / "t29_learn.py")
RECIPES = [(a, n) for a, n, _ in t29_runs.RECIPES]                         # P2's six: pull, passes between copies
TWO = [(0.1, 100), (0.4, 10)]                                              # for choosing settings
GRID = {3: [0.01, 0.03, 0.1], 4: [0.0003, 0.001, 0.003]}
EPOCHS = [2, 4, 8]
RATES = {3: (0.003333, 2), 4: (0.001, 2)}                                   # rung: (rate, epochs), from `rates`
BATCH = 50_000                                                             # episodes a pass at both rungs, from `batch`


def learn(job):
    game, rung, rate, epochs, batch, runs = job
    start = time.time()
    p = subprocess.run([TORCH, "-W", "ignore", LEARN, str(path(game)), str(rung), str(rate), str(epochs), str(batch), ",".join(f"{a}:{n}:{s}" for a, n, s in runs)],
                       capture_output=True, text=True, creationflags=0x40)
    if p.returncode:
        raise RuntimeError(f"{job}: {p.stderr[-600:]}")
    d = pd.read_csv(io.StringIO(p.stdout))
    for name, v in reversed(dict(game=game, rung=rung, rate=rate, epochs=epochs, batch=batch, seconds=(time.time() - start) / len(runs)).items()):
        d.insert(0, name, v)
    return d


def run(what, jobs, work=learn):
    """In blocks, with a look at the training before each"""
    while (now := training()) and now > 24.7:
        print(f"training at {now:.1f} s an iteration: not starting yet", flush=True)
        time.sleep(110)
    start, rows, total = time.time(), [], len(jobs)
    while jobs:
        n = room()
        block, jobs = jobs[:n], jobs[n:]
        with ThreadPoolExecutor(n) as pool:
            rows += pool.map(work, block)
        print(f"  {what}: {len(rows)} of {total} done, {time.time() - start:.0f} s, training at {training() or 0:.1f} s", flush=True)
    return pd.concat(rows)


def spent(d):
    return d.drop_duplicates(["game", "rung", "rate", "epochs", "batch", "alpha", "every", "seed"]).seconds.sum() / 3600


def rates(rung):
    file, grid, done = RESULTS / "t29-rates.csv", list(GRID[rung]), []
    todo = grid
    for more in range(3):
        jobs = [(g, rung, r, e, 10_000, [(a, n, s) for a, n in TWO for s in (1, 2)]) for r in todo for e in sorted(EPOCHS, reverse=True) for g in STEP]
        done.append(run(f"rates, rung {rung}", jobs))
        d = pd.concat(done)
        x = d[(d.policy == "last") & (d.budget == 1000)]
        mean = np.log10(x.level).groupby([x.rate, x.epochs]).mean()
        print(mean.unstack().round(3).to_string(), flush=True)
        best = mean.idxmin()[0]
        if more == 2 or min(grid) < best < max(grid):
            break
        todo = [round(best * 3 if best == max(grid) else best / 3, 6)]
        grid += todo
        print(f"the best rate is at an end: adding {todo[0]}", flush=True)
    old = pd.read_csv(file) if file.exists() else None
    d = pd.concat([old[old.rung != rung], d]) if old is not None else d
    d.to_csv(file, index=False)
    print(f"rung {rung}: rate, epochs {mean.idxmin()}; {spent(d[d.rung == rung]):.2f} core-hours", flush=True)


def together(game):
    p = subprocess.run([t29_runs.RUN, game, "1", "0.1", "100", "hold", "together", "1000", "0", "1", "300,1000"], check=True, capture_output=True, text=True)
    d = pd.read_csv(io.StringIO(p.stdout))
    d.insert(0, "game", game)
    return d


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "rates":
        rates(int(sys.argv[2]))
    elif what == "batch":
        d = run(what, [(g, r, *RATES[r], b, [(a, n, s) for a, n in TWO for s in (1, 2, 3, 4)]) for b in (50_000, 10_000, 2000) for r in (4, 3) for g in STEP])
        d.to_csv(RESULTS / "t29-batch.csv", index=False)
        x = d[(d.policy == "last") & (d.budget == 1000)]
        print(np.exp(np.log(x.level).groupby([x.rung, x.game, x.batch]).mean()).unstack().map("{:.2e}".format).to_string(), f"\n{spent(d):.2f} core-hours", flush=True)
    elif what == "main":
        d = run(what, [(g, r, *RATES[r], BATCH, [(a, n, s) for a, n in RECIPES for s in seeds]) for seeds in ((1, 2), (3, 4)) for r in (4, 3) for g in SIX])
        d.to_csv(RESULTS / "t29-learn.csv.gz", index=False)
        print(f"{spent(d):.2f} core-hours, training at {training() or 0:.1f} s", flush=True)
    elif what == "larger":
        d = run(what, [(g, r, *RATES[r], 200_000, [(0.1, 100, s)]) for r in (4, 3) for g in ("leduc:ranks=3", "signal:seed=10") for s in (1, 2, 3, 4)])
        d.to_csv(RESULTS / "t29-larger.csv", index=False)
        print(f"{spent(d):.2f} core-hours", flush=True)
    elif what == "together":
        pd.concat(map(together, SIX)).to_csv(RESULTS / "t29-together.csv", index=False)
    else:
        sys.exit(__doc__)
