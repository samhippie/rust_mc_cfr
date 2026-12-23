"""Topic 29, stage 1: tabular mirror descent with a copied reference, exact (rung 1) and from sampled play (rung 2)

    python experiments/t29_runs.py step      two games outside the list, 1,000 passes, three step sizes -> results/t29-step.csv
    python experiments/t29_runs.py exact     the 22 games of results/t29-games.csv, all recipes and step sizes, 10,000 passes -> t29-exact.csv.gz
    python experiments/t29_runs.py sampled   the six games of stage 2, two recipes, four batch sizes, 4 seeds -> t29-sampled.csv.gz

The program is examples/t29_rungs.rs; its columns (budget, policy, level, before, at) follow the run's settings here. `batch` 0 is exact.
JOBS runs at a time at most, idle priority; topic 34's look at the training's speed (`room`) sets how many. The step size is ETA.
"""

import io
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import t29_games
import t34_runs
from t34_runs import RESULTS, room, training

RUN = str(t34_runs.HOME.parent / "t29" / "bin" / "t29_rungs-75e4b82+t29.exe")
RECIPES = [(a, 10, "hold") for a in (0.05, 0.1, 0.2, 0.4, 0.8)] + [(0.1, 100, "hold")]                  # P2's six: pull, passes between copies
FADE = (0.1, 100, "fade")
ETAS = [0.1, 0.3, 1]
ETA = 1                                                                    # from `step`: the best on both of its games; set before `exact`
MARKS = [150, 300, 1000, 3000, 10_000]


def rungs(job):
    game, eta, (alpha, every, pull), passes, batch, seed, marks = job
    start = time.time()
    p = subprocess.run([RUN, game, str(eta), str(alpha), str(every), pull, "turns", str(passes), str(batch), str(seed), ",".join(map(str, marks))], capture_output=True, text=True, creationflags=0x40)
    if p.returncode:
        raise RuntimeError(f"{job}: {p.stderr[-400:]}")
    d = pd.read_csv(io.StringIO(p.stdout))
    d.insert(0, "seconds", time.time() - start)
    for name, v in reversed(dict(game=game, eta=eta, alpha=alpha, every=every, pull=pull, batch=batch, seed=seed).items()):
        d.insert(0, name, v)
    return d


def exact(games, marks):
    """Fading depends on a run's length, so there every budget is its own run"""
    return [(g, e, r, max(marks), 0, 1, marks) for g in games for e in ETAS for r in RECIPES] + [(g, e, FADE, m, 0, 1, [m]) for g in games for e in ETAS for m in marks]


def sampled():
    recipes = [(0.1, 100, "hold"), (0.4, 10, "hold")]
    return [(g, ETA, r, 300 if k == 100_000 else 3000, k, s, [150, 300] if k == 100_000 else MARKS[:4]) for k in (100_000, 10_000, 1000, 100) for g in t29_games.SIX for r in recipes for s in (1, 2, 3, 4)]


if __name__ == "__main__":
    games = pd.read_csv(RESULTS / "t29-games.csv").sort_values("nodes", ascending=False)
    stages = {"step": lambda: exact(t29_games.STEP, [1000]), "exact": lambda: exact(games[games.group != "step"].game, MARKS), "sampled": sampled}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    what, start, rows = sys.argv[1], time.time(), []
    while (now := training()) and now > 24.7:                              # the look before the stage
        print(f"training at {now:.1f} s an iteration: not starting yet", flush=True)
        time.sleep(110)
    jobs = stages[what]()
    while jobs:                                                            # in blocks, with a look before each
        n = room()
        block, jobs = jobs[:4 * n], jobs[4 * n:]
        with ThreadPoolExecutor(n) as pool:
            rows += pool.map(rungs, block)
        print(f"  {what}: {len(rows)} done, {len(jobs)} to go, {time.time() - start:.0f} s, training at {training() or 0:.1f} s", flush=True)
    d = pd.concat(rows)
    d.to_csv(RESULTS / f"t29-{what}.csv{'' if what == 'step' else '.gz'}", index=False)
    spent = sum(r.seconds.iloc[0] for r in rows) / 3600
    print(f"{what}: {len(rows)} runs, {spent:.2f} core-hours, training at {training() or 0:.1f} s", flush=True)
