"""Phase 5, E3: one knob at a time. Run with the analysis venv's Python:

    python experiments/e3.py [full] [sampled]     (both if none are named)

Each knob changes one rule of a base game and leaves the rest alone: a mistake action's
size, a draw band, the chance that the game is revealed, the dice, the deck, payoff noise.
Every game runs a few rules with full passes and five rules under sampling (20 seeds).

Appends to results/e3-full.csv and results/e3-sampled.csv and skips runs they already hold,
so it can be stopped and rerun. `lab` runs below normal priority, JOBS (4) runs at a time.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = str(ROOT / "target" / "release" / "lab")
RESULTS = ROOT / "results"
JOBS = os.environ.get("JOBS", "4")

# knob -> [(value, game)], the base game included at its natural value
KNOBS = {
    "mistake": [("0", "leduc")] + [(m, f"leduc+mistake:{m}:0.5") for m in ["1", "3", "10", "30", "100"]],
    "draw": [("0", "leduc")] + [(d, f"leduc+draw:{d}") for d in ["1", "2", "3", "5"]],
    "reveal": [("0", "leduc")] + [(p, f"leduc+reveal:{p}") for p in ["0.1", "0.3", "0.5", "0.7", "0.9"]],
    "noise": [("0", "leduc")] + [(s, f"leduc+noise:{s}") for s in ["0.01", "0.1", "0.3", "1", "3"]],
    "ranks": [(r, "leduc" if r == "3" else f"leduc:ranks={r}") for r in ["3", "4", "5", "6"]],
    "cards": [(n, "kuhn" if n == "3" else f"kuhn:{n}") for n in ["3", "4", "6", "9", "13"]],
    "sides": [(s, f"liars-dice:{s}") for s in ["3", "4", "5"]],
    "dice": [("1", "liars-dice:3"), ("2", "liars-dice:sides=3:dice=1-2")],
}

FULL_RULES = ["cfr", "linear", "dcfr", "plus", "pcfr+", "pdcfr+", "dcfr:3:0.5:4/predict"]
# (rules, clock): the presets, and E2a's typical winner under sampling
SAMPLED = [("cfr,linear,plus", "1"), ("dcfr,dcfr:2:0.5:1", "1000")]
ESTIMATORS = "es/predict,os/predict"


def games():
    return list(dict.fromkeys(g for values in KNOBS.values() for _, g in values))


def lab(*args):
    command = [LAB, "run", "--jobs", JOBS, *map(str, args)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)


def full():
    print(f"E3 full passes: {len(FULL_RULES)} rules x {len(games())} games", flush=True)
    for game in games():
        lab("--games", game, "--algos", ",".join(FULL_RULES), "--est", "full", "--steps", 5000,
            "--points", 4, "--out", RESULTS / "e3-full.csv")


def sampled():
    print(f"E3 sampling: 5 rules x 2 estimators x {len(games())} games, 20 seeds, 1e8 nodes", flush=True)
    for game in games():
        for rules, clock in SAMPLED:
            lab("--games", game, "--algos", rules, "--est", ESTIMATORS, "--batch", clock,
                "--seeds", "1-20", "--touches", 100_000_000, "--points", 6, "--out", RESULTS / "e3-sampled.csv")
        print(f"  {game} done", flush=True)


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    parts = sys.argv[1:] or ["full", "sampled"]
    for part in parts:
        {"full": full, "sampled": sampled}[part]()
    print("done", flush=True)
