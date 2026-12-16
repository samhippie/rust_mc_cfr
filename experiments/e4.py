"""Phase 5, E4: a corpus of generated and varied games, the dataset for Phase 6. Run with
the analysis venv's Python:

    python experiments/e4.py [corpus] [full] [sampled]     (all three if none are named)

corpus   Draws the games (seeded, so the same list every time), keeps those that build
         and have 20 to 100,000 nodes, and writes results/e4-corpus.csv: each game's name,
         family and size. The families are meant for leave-one-family-out tests.
full     Seven rules with full passes, 5,000 iterations.
sampled  Twelve configurations, 5 seeds at 1e8 nodes: cfr, linear, plus (per traversal),
         dcfr and dcfr:2:0.5:1 (batched 1,000) under es/predict and os/predict, and plain
         cfr under es and os with no baseline.

Appends to results/e4-full.csv and results/e4-sampled.csv and skips runs they already
hold, so it can be stopped and rerun. `lab` runs below normal priority, JOBS (4) at a time.
"""

import csv
import io
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = str(ROOT / "target" / "release" / "lab")
RESULTS = ROOT / "results"
CORPUS = RESULTS / "e4-corpus.csv"
JOBS = os.environ.get("JOBS", "4")
MIN_NODES, MAX_NODES = 20, 100_000

FULL_RULES = ["cfr", "linear", "dcfr", "plus", "pcfr+", "pdcfr+", "dcfr:3:0.5:4/predict"]
SAMPLED = [
    ("cfr,linear,plus", "es/predict,os/predict", "1"),
    ("dcfr,dcfr:2:0.5:1", "es/predict,os/predict", "1000"),
    ("cfr", "es,os", "1"),
]


def info(game):
    """lab info's row for a game, or None if it doesn't build"""
    result = subprocess.run([LAB, "info", game], capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        return None
    rows = list(csv.DictReader(io.StringIO(result.stdout), skipinitialspace=True))
    return rows[0] if rows else None


def candidates(rng):
    """(family, base family, game) for every game the corpus may hold"""
    out = []
    out += [("signal", "signal", f"signal:seed={s}") for s in range(1, 90)]
    out += [("duel", "duel", f"duel:seed={s}") for s in range(1, 90)]
    out += [("matrix", "matrix", f"matrix:seed={s}") for s in range(1, 61)]
    out += [("classic", "poker", g) for g in
            ["kuhn", "leduc", "ocp", "kuhn:4", "kuhn:6", "kuhn:9", "leduc:ranks=4", "leduc:ranks=5",
             "leduc:suits=3", "leduc:rounds=1", "leduc:bets=2-2", "leduc:cap=1"]]
    for sides in [2, 3, 4, 5, 6]:
        for dice in ["1-1", "1-2", "2-2"]:
            for wild in [0, 1]:
                out.append(("dice", "dice", f"liars-dice:sides={sides}:dice={dice}:wild={wild}"))
    for n in [3, 4, 5]:
        for order in ["fixed", "random"]:
            for inf in ["bids", "winners"]:
                for payoff in ["winloss", "points"]:
                    out.append(("goofspiel", "goofspiel", f"goofspiel:{n}:order={order}:info={inf}:payoff={payoff}"))
    # transformed: a random base, one or two random transforms
    bases = [("poker", "kuhn"), ("poker", "leduc"), ("poker", "kuhn:6"), ("dice", "liars-dice:4"),
             ("goofspiel", "goofspiel:4:info=winners"), ("goofspiel", "goofspiel:4:order=random")]

    def transform():
        kind = rng.choice(["reveal", "mistake", "noise", "skew", "dup", "drop", "depth"])
        seed = rng.randint(1, 999)
        if kind == "reveal":
            return f"reveal:{rng.choice([0.1, 0.3, 0.5, 0.7])}"
        if kind == "mistake":
            return f"mistake:{rng.choice([15, 30, 100])}:{rng.choice([0.25, 0.5, 1])}:{seed}"
        if kind == "noise":
            return f"noise:{rng.choice([0.03, 0.1, 0.3])}:{seed}"
        if kind == "skew":
            return f"skew:{rng.choice([0.5, 1, 2])}:{seed}"
        if kind == "dup":
            return f"dup:{rng.choice([1, 2])}:{rng.choice([0.25, 0.5])}:{seed}"
        if kind == "drop":
            return f"drop:{rng.choice([0.25, 0.5])}:{seed}"
        return f"depth:{rng.choice([3, 4, 5, 6])}"

    for _ in range(100):
        if rng.random() < 0.3:
            fam = rng.choice(["signal", "duel"])
            base_family, base = fam, f"{fam}:seed={rng.randint(100, 999)}"
        else:
            base_family, base = rng.choice(bases)
        ts = [transform() for _ in range(rng.choice([1, 1, 2]))]
        out.append(("transformed", base_family, base + "".join("+" + t for t in ts)))
    return out


def corpus():
    rng = random.Random(4)
    rows, seen = [], set()
    caps = {"signal": 70, "duel": 70, "transformed": 70, "matrix": 20}
    counts = {}
    for family, base_family, game in candidates(rng):
        if game in seen or counts.get(family, 0) >= caps.get(family, 10**9):
            continue
        seen.add(game)
        row = info(game)
        if row is None or not MIN_NODES <= int(row["nodes"]) <= MAX_NODES:
            continue
        counts[family] = counts.get(family, 0) + 1
        rows.append({"game": game, "family": family, "base_family": base_family,
                     **{k: v for k, v in row.items() if k != "game"}})
    with open(CORPUS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"E4 corpus: {len(rows)} games, " + ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)


def games_by_family():
    with open(CORPUS) as f:
        rows = list(csv.DictReader(f))
    families = {}
    for r in rows:
        families.setdefault(r["family"], []).append(r["game"])
    return families


def lab(*args):
    command = [LAB, "run", "--jobs", JOBS, *map(str, args)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)


def full():
    families = games_by_family()
    print(f"E4 full passes: {len(FULL_RULES)} rules x {sum(map(len, families.values()))} games", flush=True)
    for family, games in families.items():
        lab("--games", ",".join(games), "--algos", ",".join(FULL_RULES), "--est", "full", "--steps", 5000,
            "--points", 4, "--out", RESULTS / "e4-full.csv")
        print(f"  {family} done", flush=True)


def sampled():
    families = games_by_family()
    print(f"E4 sampling: 12 configurations x {sum(map(len, families.values()))} games, 5 seeds, 1e8 nodes", flush=True)
    for family, games in families.items():
        for rules, estimators, clock in SAMPLED:
            lab("--games", ",".join(games), "--algos", rules, "--est", estimators, "--batch", clock,
                "--seeds", "1-5", "--touches", 100_000_000, "--points", 6, "--out", RESULTS / "e4-sampled.csv")
        print(f"  {family} done", flush=True)


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    parts = sys.argv[1:] or ["corpus", "full", "sampled"]
    for part in parts:
        {"corpus": corpus, "full": full, "sampled": sampled}[part]()
    print("done", flush=True)
