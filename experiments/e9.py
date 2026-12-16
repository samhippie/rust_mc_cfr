"""E9: stabilising predictive RM+ with full passes, and greedy weights

E4 found PDCFR+ stalls short of the floating-point floor on 69 of the 192 games with mixed
equilibria. E9 tries the two fixes for predictive RM+'s instability in Farina et al. (2023),
adapted per infoset (`/chop:K`, `/restart:K`, with K times the infoset's largest per-iteration
regret as the level), and greedy weights (Zhang, Lerer & Brown 2022), which need simultaneous
updates (`/sim`), against `cfr/sim`. All 192 mixed games of E4, full passes, 5,000
iterations: the same budget as E4's, whose three predictive rules are rerun here as
references. Set in advance: each modifier's K is chosen on a seeded half of the games (lowest
geometric mean against the rule it modifies) and reported on the other half.

Appends to results/e9-full.csv and skips runs it already holds.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e9-full.csv"

RULES = [
    "pdcfr+", "pcfr+", "dcfr:3:0.5:4/predict",
    "pdcfr+/chop:0.01", "pdcfr+/chop:0.1", "pdcfr+/restart:0.01", "pdcfr+/restart:0.1",
    "pcfr+/chop:0.01", "pcfr+/chop:0.1", "pcfr+/restart:0.01", "pcfr+/restart:0.1",
    "cfr", "cfr/sim", "cfr/sim/greedy", "cfr/sim/greedy:0.5",
]


def games():
    return sorted(e5.mixed_games().index)


def main():
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    names = games()
    print(f"E9: {len(RULES)} rules x {len(names)} games, full passes, 5,000 iterations", flush=True)
    for start in range(0, len(names), 24):
        chunk = names[start:start + 24]
        subprocess.run([e5.LAB, "run", "--jobs", e5.JOBS, "--games", ",".join(chunk), "--algos", ",".join(RULES),
                        "--est", "full", "--steps", "5000", "--points", "4", "--out", str(OUT)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
        print(f"  {min(start + 24, len(names))} of {len(names)} games", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
