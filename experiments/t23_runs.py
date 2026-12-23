"""Topic 23 (branch a run instead of restarting it): UCF on many copies of the games whose outcome hangs on rounding

    python experiments/t23_runs.py copies GAME FROM TO    copies FROM..TO of a game to 150,000 -> results/t23-copies.csv.gz (all games so far)
    python experiments/t23_runs.py branch                 duel:seed=24: 65 prefixes, each branched into 10 at an iteration -> results/t23-branch.csv.gz

GAME is a name of GAMES. Copies: on duel:seed=24 every payoff times 1 + k 1e-10 (k the copy's number; the game has no exact ties), on the
others every payoff times its own 1 + 1e-13 u (the seed is the copy's number), which breaks ties as well. A branch: the same prefix, with
all regret sums times 1 + j 1e-10 after the branch's iteration, j = 1 to 10 (t21_run --kick); nothing else differs.
Per copy and budget: answer and last iterate's NashConv over the range, restarts, and the pace's products after the last pass: their mean
log10 over all infosets, the lowest, and on duel:seed=24 each of the four.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import t21_half
from t21_runs import LOW, ROOT, UCF

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t23")
RUN = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t33/bin/t21_run-dc5229b+t33.exe"
JOBS = int(os.environ.get("JOBS", 10))
GAMES = {"duel24": "duel:seed=24", "duel27": "duel:seed=27", "signal280": "signal:seed=280+mistake:30:0.5:335+noise:0.03:555", "signal554": "signal:seed=554+mistake:30:1:257"}
BUDGETS = [1000, 2500, 5000, 10000, 20000, 50000, 100000, 130000, 150000]
BRANCH = [500, 2000, 5000, 20000, 50000]


def go(game, stem, budgets, extra=()):
    t = time.time()
    p = subprocess.run([RUN, str(game), UCF, ",".join(map(str, budgets)), "2", str(stem), *map(str, extra)], capture_output=True, text=True, creationflags=LOW)
    if p.returncode:
        raise RuntimeError(f"{stem}: {p.stderr[-400:]}")
    d = pd.read_csv(f"{stem}.csv")
    N, M = int(d.infosets[0]), int(d.slots[0])
    b = np.fromfile(f"{stem}.bin", "<f8").reshape(len(budgets), 3 * M + 2 * (3 * N + 3 * M))
    rows = []
    for i, (budget, x) in enumerate(d.groupby("budget", sort=False)):
        x = x.iloc[-1]
        old, new = b[i, 3 * M:].reshape(2, 3 * N + 3 * M)
        pace = np.log10(new[:N])
        rows.append({"budget": budget, "steps": x.steps, "restarts": x.restarts, "answer": x.nash_conv / x["range"], "last": x.nash_conv_last / x["range"], "pace_mean": pace.mean(), "pace_low": pace.min(),
                     "moved": np.abs(new[3 * N:3 * N + M] - old[3 * N:3 * N + M]).max(), **({f"pace_{j}": pace[j] for j in range(N)} if N <= 4 else {})})
    for end in (".csv", ".bin"):
        Path(f"{stem}{end}").unlink()
    return pd.DataFrame(rows).assign(wall=time.time() - t)


def keep(f, work):
    if not f.exists():
        d = work()
        d.to_csv(f.with_suffix(".part"), index=False)
        f.with_suffix(".part").replace(f)
    return pd.read_csv(f)


def scaled(k):
    return f"{GAMES['duel24']}+scale:{1 + k * 1e-10:.10f}"


def copy(job):
    name, k = job

    def work():
        stem = HOME / "runs" / f"{name}-{k}"
        if name == "duel24":
            return go(scaled(k), stem, BUDGETS)
        tree = HOME / "trees" / f"{name}-{k}.tree"
        t21_half.copy(GAMES[name], k, tree)
        d = go(f"file:{tree}", stem, BUDGETS)
        tree.unlink()
        return d
    return keep(HOME / "parts" / f"{name}-{k}.csv", work).assign(game=name, copy=k)


def branch(job):
    k, at, j = job
    return keep(HOME / "parts" / f"branch-{k}-{at}-{j}.csv", lambda: go(scaled(k), HOME / "runs" / f"b-{k}-{at}-{j}", [150000], ["--kick", "all", at, f"{1 + j * 1e-10:.10f}"])).assign(copy=k, at=at, branch=j)


def pool(work, jobs):
    t = time.time()
    with ThreadPoolExecutor(JOBS) as p:
        d = pd.concat(p.map(work, jobs), ignore_index=True)
    print(f"{len(jobs)} runs, {time.time() - t:.0f} s here", flush=True)
    return d


if __name__ == "__main__":
    for x in ("parts", "trees", "runs"):
        (HOME / x).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "copies":
        name, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        pool(copy, [(name, k) for k in range(a, b + 1)])
        d = pd.concat([pd.read_csv(f).assign(game=f.stem.split("-")[0], copy=int(f.stem.split("-")[1])) for f in (HOME / "parts").glob("*.csv") if not f.stem.startswith("branch")])
        d.sort_values(["game", "copy", "budget"]).to_csv(ROOT / "results" / "t23-copies.csv.gz", index=False)
        print(d.groupby(["game", "copy"]).wall.first().groupby("game").agg(["size", "median", "sum"]).round(1).to_string())
    else:
        pool(branch, [(k, at, j) for k in range(33, 98) for at in BRANCH for j in range(1, 11)]).to_csv(ROOT / "results" / "t23-branch.csv.gz", index=False)
