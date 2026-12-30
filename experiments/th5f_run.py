"""Follow-up F5 of side batch 2: does the pull help sampled runs? Games, runs and the reader. Page: topics/theory/side-2/F5.md in the docs repository. The sampler is th5f_sampler.rs.

    python experiments/th5f_run.py match          the arm `none` against the lab's program, same seeds
    python experiments/th5f_run.py draw HALF      results/th5f-draws-HALF.csv: every name drawn and what became of it. HALF is trial or test. Only DCFR with full passes runs here, for the filter
    python experiments/th5f_run.py run HALF       raw output F:/claude-hdd-scratch/theory/F5/runs-HALF.jsonl, a line for each game and call. What is done is skipped, so it may be stopped
    python experiments/th5f_run.py read HALF      the table of the page
    python experiments/th5f_run.py test           the settled variant on the test's games, and on up to 8 of its draws that DCFR solves (runs-solved.jsonl, a look for harm)
"""
import csv
import io
import json
import random
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student

import th54_games as X
import th_games as G
import th_pool as P

HOME = X.HOME.parent / "F5"
EXE = HOME / "bin/sampler.exe"
LOOKS = (100_000, 600_000, 3_600_000)
VARIANTS = ("pull:23:run:0:1", "pull:5:run:0:1", "pull:2:run:0:1", "pull:5:place:0:1", "pull:23:run:1:1", "pull:5:run:1:1")
EACH = dict(trial=(3, 3, 2, 2, 2), test=(5, 5, 5, 5, 4))
NAMES = dict(trial=(1_055_000, 1_055_499), test=(1_053_000, 1_054_499))              # seeds in the names of games
LOTS = dict(trial=1_055_500, test=1_054_500)                                         # and 1 to 4 after it
SAMPLING = dict(trial=1_055_600, test=1_054_600, solved=1_054_900)
CHOSEN = "pull:5:place:0:1"                                                          # settled on the trial
CALLS = dict(today=("dcfr:2:0.5:1", "es+even:opp/predict", "1000/hold:10"), plain=("cfr", "es", "1"))


class Lot(random.Random):
    """The pool's lot, but its seeds come from my range"""
    span = (0, 0)

    def randint(self, a, b):
        return super().randint(*self.span) if (a, b) == (1000, 9999) else super().randint(a, b)


def draw(half):
    X.NODES, P.SEEDS, rows = (1000, 50_000), 0, []
    known = X.Known()
    seen = [r for f in X.RESULTS.glob("th5*-draws-*.csv") if f.name != f"th5f-draws-{half}.csv" for r in csv.DictReader(open(f, encoding="utf-8")) if r["became"] == "kept"]
    for r in seen:
        known.by_size.setdefault(int(r["nodes"]), []).append(r["name"])
    X.drawn = lambda family, r: P.draw(family, r)
    for k, (family, each) in enumerate(zip(("signal", "duel", "leduc", "liars-dice", "goofspiel"), EACH[half])):
        X.FAMILIES = (family,)
        r = Lot(LOTS[half] + k)
        r.span = NAMES[half]
        X.lot = lambda kind, family: r
        X.draw(half, each, known, rows)
        print(family, [(r["name"], r["nodes"]) for r in rows if r["became"] == "kept" and r["family"] == family], flush=True)
    with open(X.RESULTS / f"th5f-draws-{half}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["family", "draw", "name", "nodes", "dcfr", "became"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def games(half):
    if half == "solved":
        return [r for r in csv.DictReader(open(X.RESULTS / "th5f-draws-test.csv", encoding="utf-8")) if r["became"] == "DCFR is exact"][:8]
    return [r for r in csv.DictReader(open(X.RESULTS / f"th5f-draws-{half}.csv", encoding="utf-8")) if r["became"] == "kept"]


def sample(path, call, arms, looks, seed, runs):
    """rows: arm, seed, nodes, best answer of player 1, of player 2, seconds"""
    out = subprocess.run([str(EXE), str(path), call, ",".join(arms), ",".join(map(str, looks)), str(seed), str(runs)], capture_output=True, text=True, check=True, creationflags=0x40).stdout
    return [[x.split()[0], *map(float, x.split()[1:])] for x in out.splitlines()]


def match():
    for name in ("leduc:cap=1", "signal:seed=1055500", "goofspiel:3"):
        G.Game.lab(name)
        for call, (rule, est, batch) in CALLS.items():
            text = G.lab("run", "--games", name, "--algos", rule, "--est", est, "--batch", batch, "--touches", 1_000_000, "--first", 100_000, "--points", 1, "--seeds", "1-3", "--jobs", 1)
            lab = pd.read_csv(io.StringIO(text), comment="#").sort_values(["seed", "touches"])
            me = np.array([r[1:] for r in sample(X.tree_path(name), call, ["none"], (100_000, 1_000_000), 1, 3)])
            err = me[:, 2] + me[:, 3]
            print(f"{name}, {call}: nodes the same in {(me[:, 1] == lab.touches.to_numpy()).sum()} of {len(me)} looks, NashConv {err.mean():.6f}, largest difference {abs(err / lab.nash_conv.to_numpy() - 1).max():.0e} of it", flush=True)


def run(half, plain=True, arms=("none", "floor", *VARIANTS), runs=4, more=4):
    out = HOME / f"runs-{half}.jsonl"
    done = {(r["name"], r["call"]) for r in map(json.loads, open(out, encoding="utf-8"))} if out.exists() else set()
    for j, g in enumerate(games(half)):
        G.Game.lab(g["name"])
        for call in ("today", "plain") if plain else ("today",):
            if (g["name"], call) in done:
                continue
            seed = SAMPLING[half] + 10 * j
            rows = sample(X.tree_path(g["name"]), call, arms, LOOKS, seed, runs) + (sample(X.tree_path(g["name"]), call, ["none"], LOOKS, seed + runs, more) if more else [])
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(name=g["name"], family=g["family"], nodes=int(g["nodes"]), call=call, rows=rows)) + "\n")
            print(j, g["name"], call, flush=True)


def mean(x, log=True):
    """geometric mean over games with its 95% band"""
    x = np.log(x)
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return "{:.2f} ({:.2f} to {:.2f})".format(*np.exp([x.mean(), x.mean() - half, x.mean() + half]))


def table(half):
    """by game, call, arm, look: mean error and mean seconds"""
    rows = []
    for g in map(json.loads, open(HOME / f"runs-{half}.jsonl", encoding="utf-8")):
        count = {}
        for a, s, n, x, y, sec in g["rows"]:
            k = count[a, s] = count.get((a, s), -1) + 1
            rows.append((g["name"], g["family"], g["nodes"], g["call"], a, k, x + y, sec))
    d = pd.DataFrame(rows, columns=["name", "family", "nodes", "call", "arm", "look", "error", "seconds"])
    return d.groupby(["call", "arm", "look", "name", "family", "nodes"], sort=False)[["error", "seconds"]].mean().reset_index()


def read(half):
    d = table(half)
    for call in d.call.unique():
        base = d[(d.call == call) & (d.arm == "none")].set_index(["look", "name"])
        print(f"\n{call}, {base.loc[0].shape[0]} games: error over the call's own at {', '.join(f'{x:,}' for x in LOOKS)} nodes; seconds over its own at the last")
        print("    the call itself: error over the payoff range", " ".join(f"{np.exp(np.mean([np.log(base.error[k, n] / G.Game.lab(n).range) for n in base.loc[k].index])):.4f}" for k in range(3)))
        for arm in d.arm.unique():
            if arm == "none" or not len(d[(d.call == call) & (d.arm == arm)]):
                continue
            e = d[(d.call == call) & (d.arm == arm)].set_index(["look", "name"])
            q = [(e.loc[k].error / base.loc[k].error) for k in range(3)]
            print(f"    {arm:17}", ", ".join(mean(x) for x in q), "| seconds", mean(e.loc[2].seconds / base.loc[2].seconds), "| below 1 in", (q[2] < 1).sum(), "| by family", " ".join(f"{f} {np.exp(np.log(q[2][e.loc[2].family == f]).mean()):.2f}" for f in e.loc[2].family.unique()))


        for arm in d.arm.unique() if half != "trial" else (CHOSEN,):
            if arm == "none":
                continue
            e = d[(d.call == call) & (d.arm == arm)].set_index(["look", "name"])
            q, names = e.loc[2].error / base.loc[2].error, e.loc[2].index
            cut = np.sort(q)[1:-1]
            y = [np.log(e.loc[k].error) for k in range(3)]
            x = [np.log(e.loc[k].seconds) for k in range(3)]
            same = np.exp(y[2] - (y[2] - y[1]) / (x[2] - x[1]) * (x[2] - np.log(base.loc[2].seconds))) / base.loc[2].error           # its error when the call without it ends
            print(f"    {arm}, last look: without the largest gain and loss {mean(cut)}, median {np.median(q):.2f}, at equal seconds {mean(same)}")
            for n in names:
                print(f"        {n:75} {e.loc[2, n].nodes:6} nodes, the call's own {base.error[2, n]:.4f}, ratios", " ".join(f"{e.error[k, n] / base.error[k, n]:.2f}" for k in range(3)))


def test():
    run("test", arms=("none", CHOSEN), runs=5, more=0)
    run("solved", arms=("none", CHOSEN), runs=5, more=0)


if __name__ == "__main__":
    what = sys.argv[1]
    match() if what == "match" else test() if what == "test" else dict(draw=draw, run=run, read=read)[what](*sys.argv[2:])
