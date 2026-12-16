"""Phase 6: features of every game in E4's corpus, for predicting E4's results. Run with the
analysis venv's Python:

    python experiments/features.py [tree] [probe] [variance]     (all three if none are named)

tree      `lab features` on each game: the tree's features, a solved game's (2,000
          iterations of full-width PDCFR+) and plain CFR's first 1,000 full-width iterations.
          Writes results/features.csv.
probe     Short sampled runs, 10^6 nodes on seeds 101-103 (E4 used 1-5): cfr es/predict,
          cfr os/predict and dcfr:2:0.5:1 os/predict batched 1,000. Writes
          results/probe-runs.csv.
variance  `lab probe` for es/predict and os/predict: the sampled regrets' variance at the
          uniform strategy and after 10,000 traversals of plain CFR, 10,000 samples each.
          Writes results/probe-variance.csv.

Each part appends and skips what its file already holds. `lab` runs below normal
priority, JOBS (4) at a time.
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = str(ROOT / "target" / "release" / "lab")
RESULTS = ROOT / "results"
JOBS = os.environ.get("JOBS", "4")


def games():
    with open(RESULTS / "e4-corpus.csv", newline="") as f:
        return [row["game"] for row in csv.DictReader(f)]


def tree():
    out = RESULTS / "features.csv"
    names = games()
    # in chunks, so a stop loses little
    for start in range(0, len(names), 40):
        subprocess.run([LAB, "features", *names[start:start + 40], "--jobs", JOBS, "--out", str(out)], check=True, cwd=ROOT)
        print(f"  features: {min(start + 40, len(names))} of {len(names)}", flush=True)


def probe():
    out = RESULTS / "probe-runs.csv"
    names = games()
    for start in range(0, len(names), 40):
        chunk = ",".join(names[start:start + 40])
        for algos, est, batch in [("cfr", "es/predict,os/predict", "1"), ("dcfr:2:0.5:1", "os/predict", "1000")]:
            subprocess.run([LAB, "run", "--games", chunk, "--algos", algos, "--est", est, "--batch", batch,
                            "--seeds", "101-103", "--touches", "1_000_000", "--points", "2", "--jobs", JOBS, "--out", str(out)],
                           check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
        print(f"  probe runs: {min(start + 40, len(names))} of {len(names)}", flush=True)


def variance():
    out = RESULTS / "probe-variance.csv"
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            done = {(r["game"], r["estimator"], r["warm"]) for r in csv.DictReader(f)}
    names = games()
    for warm in ["0", "10000"]:
        for est in ["es/predict", "os:0.6/predict"]:
            todo = [g for g in names if (g, est, warm) not in done]
            for start in range(0, len(todo), 40):
                subprocess.run([LAB, "probe", "--games", ",".join(todo[start:start + 40]), "--est", est, "--warm", warm,
                                "--samples", "10000", "--jobs", JOBS, "--out", str(out)], check=True, cwd=ROOT)
            print(f"  variance: {est} warm {warm} done", flush=True)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["tree", "probe", "variance"]
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    for part in parts:
        {"tree": tree, "probe": probe, "variance": variance}[part]()
