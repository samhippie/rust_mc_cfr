"""Topic 57, afterwards, no line: is it the 5% uniform share that makes tightening the pull harmful?

    python experiments/t57_share.py        runs what is missing (640 parts, about a minute, one process), then writes results/t57-share.csv and prints it

The plan's runs (t57_pull.py: 100 traversals, share 5%) made again on the same draws 311 to 390 without the share, and both with exact values. Pulls 0.045 and 0.1, trunk 3,200,
read after 1,000 passes. Error, effect and band as in the plan: median of five readings, mean of the seeds (one with exact values), ratio of the means over the draws, 90% from
10,000 redrawings of the draws. The code shares nothing with the analysis in t57_pull.py but the games.
"""
import csv
import subprocess
from pathlib import Path

import numpy as np

import t57_pull as T

HERE, DRAWS, BRANCHES = T.HOME / "share", range(311, 391), ("keep", "ease", "tighten")
SETTINGS = [(share, batch) for batch in (100, 0) for share in (0.05, 0)]


def stem(pull, share, batch, draw, seed):
    if (share, batch) == (0.05, 100):
        return T.HOME / "parts" / f"{pull}-{draw}-{seed}.csv"
    return HERE / f"{pull}-{share}-{batch}-{draw}-{seed}.csv"


def seeds(batch):
    return (1, 2) if batch else (1,)


def run():
    HERE.mkdir(exist_ok=True)
    for pull in (0.045, 0.1):
        for share, batch in SETTINGS[1:]:
            for draw in DRAWS:
                for seed in seeds(batch):
                    f = stem(pull, share, batch, draw, seed)
                    if not f.exists():
                        command = [str(T.EXE), "run", T.tree(draw, True), "3.7", str(pull), str(share), str(batch), str(seed), ",".join(BRANCHES)]
                        f.write_text(subprocess.run(command, check=True, capture_output=True, text=True, creationflags=0x40).stdout)


def errors(pull, share, batch, policy):
    """draws x branches"""
    out = np.zeros((len(DRAWS), len(BRANCHES)))
    for i, draw in enumerate(DRAWS):
        for seed in seeds(batch):
            read = {(r["branch"], int(r["pass"])): float(r["value"]) for r in csv.DictReader(stem(pull, share, batch, draw, seed).open())
                    if r["after"] == "3200" and r["part"] == "rest" and r["policy"] == policy}
            out[i] += [np.median([read[b, t] for t in range(920, 1001, 20)]) / len(seeds(batch)) for b in BRANCHES]
    return out


def main():
    run()
    again = np.random.default_rng(57).integers(0, len(DRAWS), (10_000, len(DRAWS)))
    with open(Path(__file__).resolve().parent.parent / "results/t57-share.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("pull,share,values,policy,branch,error,effect,low,high,worse_in".split(","))
        for pull in (0.045, 0.1):
            for share, batch in SETTINGS:
                for policy in ("begun", "last"):
                    x = errors(pull, share, batch, policy)
                    for k, branch in enumerate(BRANCHES):
                        band = np.quantile(x[again, k].mean(1) / x[again, 0].mean(1), [0.05, 0.95])
                        row = [pull, share, "sampled" if batch else "exact", policy, branch, f"{x[:, k].mean():.6g}", *(f"{v:.4g}" for v in (x[:, k].mean() / x[:, 0].mean(), *band)), int((x[:, k] > x[:, 0]).sum())]
                        w.writerow(row)
                        print(*row)


if __name__ == "__main__":
    main()
