"""Phase 5, E2: parameter sensitivity. Run with the analysis venv's Python:

    python experiments/e2.py [a] [b] [c]     (all three parts if none are named)

E2a  DCFR's exponents and the discount clock under sampling, by successive halving: every
     (alpha, beta, gamma, clock) on a short budget with a few seeds, the best quarter on a
     budget ten times larger, the best fifth of those on the full budget with 30 seeds. The
     reference rules run at every rung, whatever their rank.
E2b  Outcome sampling's epsilon against the baselines' learning rates, for three rules.
E2c  The same exponent grid with full passes, with and without prediction.

Every part appends to results/e2*.csv and skips runs the file already holds, so it can
be stopped and rerun. `lab` runs below normal priority, JOBS (4) runs at a time.
"""

import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from curves import at_budget, load  # noqa: E402

LAB = str(ROOT / "target" / "release" / "lab")
RESULTS = ROOT / "results"
JOBS = os.environ.get("JOBS", "4")
GAMES = ["leduc", "liars-dice:4", "goofspiel:4:info=winners"]

ALPHAS = ["-", "0.5", "1", "1.5", "2", "3"]
# a floored rule never keeps negative regret; "-" never discounts it
BETAS = ["floor", "0", "0.5", "1", "-"]
GAMMAS = ["0", "1", "2", "4"]
CLOCKS = ["1", "100", "1000", "10000"]
REFERENCES = [("cfr", "1"), ("linear", "1"), ("dcfr", "1"), ("dcfr", "1000"), ("plus", "1")]


def grid():
    rules = []
    for a, b, g in itertools.product(ALPHAS, BETAS, GAMMAS):
        rules.append(f"dcfr:{a}:-:{g}+" if b == "floor" else f"dcfr:{a}:{b}:{g}")
    return rules


def lab(*args):
    command = [LAB, "run", "--jobs", JOBS, *map(str, args)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)


def run_configs(configs, seeds, touches, out):
    """configs: (game, rule, estimator, clock); one `lab run` per (game, estimator, clock)"""
    groups = {}
    for game, rule, est, clock in configs:
        groups.setdefault((game, est, clock), []).append(rule)
    for (game, est, clock), rules in groups.items():
        lab("--games", game, "--algos", ",".join(dict.fromkeys(rules)), "--est", est, "--batch", clock,
            "--seeds", seeds, "--touches", touches, "--points", 2, "--out", out)


def scores(path, touches):
    """Median over seeds of log NashConv at `touches`, per (game, rule, estimator, clock)"""
    frame = load(path).drop_duplicates(subset=["game", "rule", "estimator", "batch", "seed", "touches"])
    values = at_budget(frame, touches)
    values["log"] = np.log(values["value"])
    return values.groupby(["game", "rule", "estimator", "batch"])["log"].median().reset_index()


def e2a():
    estimators = ["es/predict", "os/predict"]
    rungs = [("1-4", 3_000_000, 0.25), ("1-8", 30_000_000, 0.2), ("1-30", 300_000_000, None)]
    configs = [(g, r, e, c) for g in GAMES for e in estimators for r in grid() for c in CLOCKS]
    configs += [(g, r, e, c) for g in GAMES for e in estimators for r, c in REFERENCES]
    for k, (seeds, touches, keep) in enumerate(rungs, 1):
        out = RESULTS / f"e2a-rung{k}.csv"
        print(f"E2a rung {k}: {len(set(configs))} configurations, seeds {seeds}, {touches:.0e} nodes", flush=True)
        run_configs(configs, seeds, touches, out)
        if keep is None:
            break
        ranked = scores(out, touches)
        survivors = []
        for (game, est), group in ranked.groupby(["game", "estimator"]):
            best = group.nsmallest(max(1, int(round(len(group) * keep))), "log")
            survivors += [(game, r.rule, est, r.batch) for r in best.itertuples()]
        # the references go on whatever their rank (the CSV names them by preset)
        names = {"cfr", "linear", "dcfr", "plus"}
        refs = [(g, r, e, c) for g in GAMES for e in estimators for r, c in REFERENCES]
        configs = list(dict.fromkeys(survivors + refs))
        assert all(r in names or r.startswith("dcfr") for _, r, _, _ in configs)


def e2b():
    baselines = ["", "/learned:0.1", "/learned:0.3", "/learned:0.5", "/learned:0.9", "/mean", "/predict"]
    estimators = [f"es{b}" for b in baselines]
    estimators += [f"os:{eps}{b}" for eps in ["0.1", "0.2", "0.4", "0.6", "0.8", "1"] for b in baselines]
    print(f"E2b: {len(estimators)} estimators x 3 rules x {len(GAMES)} games, 10 seeds", flush=True)
    for game in GAMES:
        for rules, clock in [("cfr,linear", "1"), ("dcfr", "1000")]:
            lab("--games", game, "--algos", rules, "--est", ",".join(estimators), "--batch", clock,
                "--seeds", "1-10", "--touches", 100_000_000, "--points", 2, "--out", RESULTS / "e2b-estimators.csv")


def e2c():
    rules = grid()
    rules += [r + "/predict" for r in rules]
    games = ["kuhn", "leduc", "ocp", "liars-dice:4", "goofspiel:4:info=winners", "goofspiel:4:order=random"]
    print(f"E2c: {len(rules)} rules x {len(games)} games, full passes", flush=True)
    for game in games:
        lab("--games", game, "--algos", ",".join(rules), "--est", "full", "--steps", 5000, "--points", 4,
            "--out", RESULTS / "e2c-full.csv")


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    parts = sys.argv[1:] or ["c", "b", "a"]
    for part in parts:
        {"a": e2a, "b": e2b, "c": e2c}[part]()
    print("done", flush=True)
