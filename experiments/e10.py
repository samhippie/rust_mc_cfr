"""E10: restarts from the average and from an extrapolation, full passes

The stall diagnosis (analysis/sharpness.py) found PDCFR+ slow where the equilibrium is flat.
E10 tries the remedy first-order LP solvers use for that, restarts from the average since the
last restart when its exact NashConv has fallen enough (`/restart-avg:F`), and adds a second
candidate to restart from: an extrapolation of the last M snapshots of the iterates, taken
every S iterations (`/extrapolate:M:S`, reduced rank extrapolation). Both were worked out on
analysis/prototype.py with a handful of small games. All 192 mixed games of E4, full passes,
a budget of 5,000 iterations, where each NashConv check a restart rule makes counts as an
iteration. `pcfr+` and `pdcfr+` are rerun as references.

Set in advance: among the six extrapolating `pcfr+` variants, the one with the lowest mean
log NashConv on E9's seeded half A of the games is reported on half B. `duel:seed=24` and
`duel:seed=64` were used while developing the rules, so half B is also reported without them.

Appends to results/e10-full.csv and skips runs it already holds.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e10-full.csv"

REFERENCES = ["pcfr+", "pdcfr+"]
VARIANTS = [
    "pcfr+/restart-avg:0.5/extrapolate:10:10",
    "pcfr+/restart-avg:0.2/extrapolate:10:10", "pcfr+/restart-avg:0.8/extrapolate:10:10",
    "pcfr+/restart-avg:0.5/extrapolate:5:10", "pcfr+/restart-avg:0.5/extrapolate:20:10",
    "pcfr+/restart-avg:0.5/extrapolate:10:3", "pcfr+/restart-avg:0.5/extrapolate:10:30",
]
# A second round, set after the first one's results (both halves) were seen: checks further
# apart, since the first round is behind at 1,000 iterations, and /observe, which leaves the
# run alone and only keeps the candidates as answers, since a restart can throw a run off a
# path that was about to converge. Chosen on half A among all of ROUND_2 and VARIANTS.
ROUND_2 = [
    "pcfr+/restart-avg:0.5:1.5/extrapolate:10:10", "pcfr+/restart-avg:0.5:2/extrapolate:10:10",
    "pcfr+/restart-avg:0.5/extrapolate:10:10/observe", "pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/observe",
    "pdcfr+/restart-avg:0.5/extrapolate:10:10/observe", "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/observe",
    "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10",
]
OTHERS = ["pcfr+/restart-avg:0.5", "pdcfr+/restart-avg:0.5", "pdcfr+/restart-avg:0.5/extrapolate:10:10"]
RULES = REFERENCES + VARIANTS + OTHERS + ROUND_2
DEVELOPED_ON = ["duel:seed=11", "duel:seed=24", "duel:seed=64", "duel:seed=62", "kuhn:6+mistake:15:1:308",
                "duel:seed=10", "duel:seed=57", "signal:seed=1"]


def games():
    return sorted(e5.mixed_games().index)


def main():
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    names = games()
    print(f"E10: {len(RULES)} rules x {len(names)} games, full passes, 5,000 iterations and checks", flush=True)
    for start in range(0, len(names), 24):
        chunk = names[start:start + 24]
        subprocess.run([e5.LAB, "run", "--jobs", e5.JOBS, "--games", ",".join(chunk), "--algos", ",".join(RULES),
                        "--est", "full", "--steps", "5000", "--points", "4", "--out", str(OUT)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
        print(f"  {min(start + 24, len(names))} of {len(names)} games", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
