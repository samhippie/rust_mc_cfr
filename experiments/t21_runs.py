"""Topic 21 (the two games no rule reliably solves): runs on tie-breaking copies

    python experiments/t21_runs.py copies   UCF, GTPOOL and KEEP (UCF with every growth kept) on five copies of both games, 50,000 iterations
    python experiments/t21_runs.py parts    P3: KEEP with a factor of 2, and with a wait of 10 passes
    python experiments/t21_runs.py late     P4, stage 1: UCF, KEEP and both with growth from iteration 5,000 on, on five new copies (seeds 6 to 10)

NashConv is raw here (not over the payoff range), as `lab run` prints it.

A copy is a tree file whose payoffs are each multiplied by 1 + 1e-13 u, u uniform in -1..1 (seeds 1 to 5), as in topic 24. Parts are
kept in F:/claude-hdd-scratch/rust_mc_cfr-lab/t21/parts, so a stopped run goes on where it was. Each stage writes results/t21-STAGE.csv.
"""
import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t21")
LAB = os.environ.get("T21_LAB", "F:/claude-hdd-scratch/rust_mc_cfr-lab/t20/bin/lab-814bb49+t20.exe")
JOBS = int(os.environ.get("JOBS", 10))
LOW = 0x40                                                                            # Idle priority
SEEDS = [1, 2, 3, 4, 5]
GAMES = {"signal9": "signal:seed=9", "leduc+noise": "leduc+noise:0.1:953+skew:2:122"}
TAIL = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + TAIL


def grow(factor=4, wait=20, coin="", more=""):
    """UCF with growth: by FACTOR where the increment flipped on 8 of the last 10 passes, judged after WAIT passes (GTPOOL's test, or COIN)"""
    return UCF.replace(TAIL, f"/pacegrow:8:10:{factor}/pacegrowtest:{wait}:1.5:10:pooled:double{coin}{more}{TAIL}")


ALL = "/pacegrowcoin:1:1"                                                             # every growth kept
FROM = "/pacegrowfrom:5000"
RULES = {"late GTPOOL": grow(more=FROM), "late KEEP": grow(coin=ALL, more=FROM), "UCF": UCF, "GTPOOL": grow(), "KEEP": grow(coin=ALL), "KEEP factor 2": grow(factor=2, coin=ALL), "KEEP wait 10": grow(wait=10, coin=ALL)}


def tree(game, seed):
    """The tree file of a game with every payoff nudged by its own factor, 1 + 1e-13 u (seed 0: as it is)"""
    out = HOME / "trees" / f"{game}-{seed}.tree"
    if not out.exists():
        plain = out.with_suffix(f".{os.getpid()}")
        subprocess.run([LAB, "export", GAMES[game], str(plain)], check=True, capture_output=True, creationflags=LOW)
        b = plain.read_bytes()
        name, n = np.frombuffer(b, "<u8", 2, 8)
        at = 40 + int(name)
        nodes = np.frombuffer(b, np.dtype([("k", "u1"), ("e", "<u4"), ("i", "<u4"), ("v", "<f8")]), int(n), at).copy()
        if seed:
            nodes["v"] *= 1 + 1e-13 * np.random.default_rng(seed).uniform(-1, 1, len(nodes))
        plain.write_bytes(b[:at] + nodes.tobytes() + b[at + nodes.nbytes:])
        plain.replace(out)
    return out


def lab(game, seed, rule, steps, at, *more):
    args = [LAB, "run", "--jobs", 1, "--games", f"file:{tree(game, seed)}", "--algos", rule, "--est", "full", "--steps", steps, "--at", at, *more]
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, creationflags=LOW)
    if r.returncode:
        raise RuntimeError(r.stderr[-500:])
    return pd.read_csv(io.StringIO(r.stdout), comment="#")


def stage(name, rules, steps, at, seeds=SEEDS):
    def one(job):
        game, seed, rule = job
        f = HOME / "parts" / f"{name}-{game}-{seed}-{rule}.csv".replace(" ", "_")
        if not f.exists():
            t = time.time()
            d = lab(game, seed, RULES[rule], steps, at)
            d = d[[c for c in ("steps", "nash_conv", "nash_conv_last", "seconds") if c in d]].assign(game=game, seed=seed, rule=rule, wall=time.time() - t)
            d.to_csv(f.with_suffix(".part"), index=False)
            f.with_suffix(".part").replace(f)
        return pd.read_csv(f)

    jobs = [(g, s, r) for g in GAMES for s in seeds for r in rules]
    for g in GAMES:
        for s in seeds:
            tree(g, s)
    t = time.time()
    with ThreadPoolExecutor(JOBS) as pool:
        d = pd.concat(list(pool.map(one, jobs)), ignore_index=True)
    d.to_csv(ROOT / "results" / f"t21-{name}.csv", index=False)
    print(f"{name}: {len(jobs)} runs, {time.time() - t:.0f} s here, {d.groupby(['game', 'seed', 'rule']).wall.first().sum() / 3600:.2f} core-hours")
    d = d[d.steps == steps].assign(level=lambda x: np.log10(x.nash_conv))
    print(d.pivot_table(index=["game", "rule"], columns="seed", values="level").assign(median=lambda x: x.median(axis=1)).round(2).to_string())


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"copies": lambda: stage("copies", ["UCF", "GTPOOL", "KEEP"], 50000, "1000,3000,10000,20000,30000,40000,50000"),
         "late": lambda: stage("late", ["UCF", "KEEP", "late GTPOOL", "late KEEP"], 50000, "1000,3000,5000,10000,20000,30000,40000,50000", [6, 7, 8, 9, 10]),
         "parts": lambda: stage("parts", ["KEEP factor 2", "KEEP wait 10"], 50000, "1000,3000,10000,20000,30000,40000,50000")}[s]()
