"""Topic 21, P4 stage 2: growth on ordinary games (half B's 96) at 20,000 iterations

    python experiments/t21_half.py ["late KEEP" "KEEP" "UCF"]    -> results/t21-half.csv.gz
    python experiments/t21_half.py long    the games where late KEEP and UCF differ by over an order, on to 50,000 -> results/t21-half-long.csv

Two tie-breaking copies per game (seeds 1 and 2, as in t21_runs.py). The answer's NashConv is raw; the tables divide by the range and
floor it. Parts are kept in F:/claude-hdd-scratch/rust_mc_cfr-lab/t21/half, the large games' trees go when their runs are done.
"""
import hashlib
import io
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import n16_runs
from t21_runs import HOME, JOBS, LOW, ROOT, RULES

LAB = str(HOME / "bin" / "lab-cfd108f+t21.exe")
PARTS = HOME / "half"
STEPS, AT = 20000, "1000,3000,5000,10000,20000"


def copy(name, seed, out):
    """The tree file with every payoff times its own 1 + 1e-13 u; returns the payoff range"""
    subprocess.run([LAB, "export", name, str(out)], check=True, capture_output=True, creationflags=LOW)
    with open(out, "r+b") as f:
        head = np.frombuffer(f.read(40), "<u8", 2, 8)
        at, n = 40 + int(head[0]), int(head[1])
        nodes = np.memmap(f, np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]), "r+", at, n)
        ends = nodes["k"] == 0
        v = nodes["v"][ends]
        nodes["v"] *= 1 + 1e-13 * np.random.default_rng(seed).uniform(-1, 1, n)
        nodes.flush()
        del nodes
    return float(v.max() - v.min())


def one(job):
    name, seed, rules = job
    key = hashlib.sha256(name.encode()).hexdigest()[:12]
    todo = [r for r in rules if not (PARTS / f"{key}-{seed}-{r}.csv".replace(" ", "_")).exists()]
    if todo:
        t = PARTS / f"{key}-{seed}.tree"
        span = copy(name, seed, t)
        for r in todo:
            t0 = time.time()
            p = subprocess.run([LAB, "run", "--jobs", "1", "--games", f"file:{t}", "--algos", RULES[r], "--est", "full", "--steps", str(STEPS), "--at", AT], capture_output=True, text=True, creationflags=LOW)
            if p.returncode:
                raise RuntimeError(f"{name} {r}: {p.stderr[-400:]}")
            d = pd.read_csv(io.StringIO(p.stdout), comment="#")[["steps", "nash_conv", "nash_conv_last", "seconds"]]
            f = PARTS / f"{key}-{seed}-{r}.csv".replace(" ", "_")
            d.assign(game=name, seed=seed, rule=r, range=span, wall=time.time() - t0).to_csv(f.with_suffix(".part"), index=False)
            f.with_suffix(".part").replace(f)
        t.unlink()
    return [pd.read_csv(PARTS / f"{key}-{seed}-{r}.csv".replace(" ", "_")) for r in rules]


def score(d):
    return np.log10(np.maximum(np.minimum(d.nash_conv, d.nash_conv_last) / d.range, 2e-15))


def long():
    d = pd.read_csv(ROOT / "results" / "t21-half.csv.gz")
    p = d[d.steps == 20000].assign(score=score).pivot_table(index="game", columns=["rule", "seed"], values="score")
    gap = p["late KEEP"].mean(axis=1) - p["UCF"].mean(axis=1)

    def go(job):
        name, seed, r = job
        t = PARTS / f"long-{hashlib.sha256(repr(job).encode()).hexdigest()[:12]}.tree"
        span = copy(name, seed, t)
        q = subprocess.run([LAB, "run", "--jobs", "1", "--games", f"file:{t}", "--algos", RULES[r], "--est", "full", "--steps", "50000", "--at", "20000,35000,50000"], capture_output=True, text=True, creationflags=LOW, check=True)
        t.unlink()
        return pd.read_csv(io.StringIO(q.stdout), comment="#").assign(game=name, seed=seed, rule=r, range=span)

    with ThreadPoolExecutor(JOBS) as pool:
        e = pd.concat(pool.map(go, [(n, s, r) for n in gap[gap.abs() > 1].index for s in (1, 2) for r in ("UCF", "late KEEP")]))
    e.assign(score=score)[["game", "seed", "rule", "steps", "score"]].to_csv(ROOT / "results" / "t21-half-long.csv", index=False)


if __name__ == "__main__" and sys.argv[1:] == ["long"]:
    long()
elif __name__ == "__main__":
    PARTS.mkdir(exist_ok=True)
    rules = sys.argv[1:] or ["late KEEP", "KEEP", "UCF"]
    games = n16_runs.halves()[1]
    big = [g for g in games if g.startswith("goofspiel")]                             # the slow ones first
    jobs = [(g, s, rules) for g in big + [g for g in games if g not in big] for s in (1, 2)]
    t = time.time()
    with ThreadPoolExecutor(JOBS) as pool:
        d = pd.concat([x for y in pool.map(one, jobs) for x in y], ignore_index=True)
    d.to_csv(ROOT / "results" / "t21-half.csv.gz", index=False)
    print(f"half B: {len(jobs) * len(rules)} runs, {time.time() - t:.0f} s here, {d.groupby(['game', 'seed', 'rule']).wall.first().sum() / 3600:.2f} core-hours")
