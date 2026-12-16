"""E6: does sampled prediction's gain shrink as games grow, and does fitting the guess fix it?

E5 found `dcfr:2:0.5:1/predict` ahead of the default on small games and level or behind on
big ones. E6 runs four families across a ladder of sizes (6 to 12,288 infosets a player),
5 seeds at 10^8 nodes:
- default: `dcfr:2:0.5:1 os/predict` batched 1,000;
- `/predict`, and `/predict/fit` (each infoset scales its guess by a least-squares fit of how
  well its past guesses predicted the next iteration);
- `/predict/guess:base:0.3`, E5's most robust finalist;
- the default and `/predict` batched 10,000: more visits an iteration should make the guess
  better in the big games.

Appends to results/e6-ladder.csv and skips runs it already holds.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e6-ladder.csv"

LADDER = {
    "kuhn": ["kuhn:3", "kuhn:5", "kuhn:8", "kuhn:13"],
    "dice": [f"liars-dice:sides={s}:dice=1-1:wild=1" for s in range(2, 7)],
    "leduc": ["leduc:ranks=3", "leduc:ranks=4", "leduc:ranks=6", "leduc:ranks=8"],
    "goofspiel": ["goofspiel:3:order=random:info=bids:payoff=points", "goofspiel:4:order=random:info=bids:payoff=points"],
}

CANDIDATES = [
    ("default", "dcfr:2:0.5:1", "os/predict", 1000),
    ("predict", "dcfr:2:0.5:1/predict", "os/predict", 1000),
    ("predict/fit", "dcfr:2:0.5:1/predict/fit", "os/predict", 1000),
    ("guess:base:0.3", "dcfr:2:0.5:1/predict/guess:base:0.3", "os/predict", 1000),
    ("default @10000", "dcfr:2:0.5:1", "os/predict", 10000),
    ("predict @10000", "dcfr:2:0.5:1/predict", "os/predict", 10000),
]


def games():
    return [g for family in LADDER.values() for g in family]


def main():
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    print(f"E6: {len(CANDIDATES)} candidates x {len(games())} games, seeds 1-5, 1e8 nodes", flush=True)
    e5.run_all(CANDIDATES, games(), "1-5", 100_000_000, OUT)
    print("done", flush=True)


if __name__ == "__main__":
    main()
