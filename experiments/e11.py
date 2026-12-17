"""E11: guards against bad restarts, longer budgets and bigger games

E10's restarts lose badly on a few games: the rule they modify drops actions for thousands
of iterations and then converges fast, and a restart can delay that. Three parts:

guards   Two guards on E10's chosen rule, on all 192 mixed games at 5,000 iterations (checks
         included): `/rollback:R` goes back to the regrets before a restart if the run then
         goes R times the last stretch between restarts without another, and `/sparse` never
         restarts onto an action the current iterate has dropped. Both were tried first on
         a dozen games of half A. Set in advance: the guard with the lowest mean log
         NashConv on half A is reported on half B, against the unguarded rule.
long     The unguarded rule, the chosen guard and both references for 50,000 iterations on
         the games where `pdcfr+` stops short of the floor at 5,000 (E9), to see whether
         the gains and the losses last.
big      The same rules for 2,000 iterations on six games of 0.3 to 8.4 million nodes (the
         corpus's largest has 92,620).

    python experiments/e11.py guards|long|big

Each part appends to its own results/e11-*.csv and skips runs it already holds.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

BASE = "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10"
GUARDS = [BASE + "/sparse", BASE + "/rollback:2", BASE + "/rollback:4", BASE + "/sparse/rollback:4",
          "pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse", "pdcfr+/restart-avg:0.5:1.5/sparse"]
REFERENCES = ["pdcfr+", "pcfr+"]
BIG = ["leduc:ranks=10", "leduc:ranks=13", "liars-dice:sides=7", "liars-dice:sides=8", "goofspiel:6:order=fixed",
       "liars-dice:dice=2-1:sides=4"]


def run(games, rules, steps, out, points="4"):
    for start in range(0, len(games), 24):
        chunk = games[start:start + 24]
        subprocess.run([e5.LAB, "run", "--jobs", e5.JOBS, "--games", ",".join(chunk), "--algos", ",".join(rules),
                        "--est", "full", "--steps", str(steps), "--points", points, "--out", str(out)],
                       check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
        print(f"  {min(start + 24, len(games))} of {len(games)} games", flush=True)


def stuck_games():
    import numpy as np
    import pandas as pd
    path = RESULTS / "e9-full.csv"
    d = pd.read_csv(path if path.exists() else str(path) + ".gz")
    d = d[d.rule == "pdcfr+"]
    last = d.loc[d.groupby("game").steps.idxmax()].set_index("game")
    score = np.log10(np.maximum(np.minimum(last.nash_conv, last.nash_conv_last), 1e-15))
    return sorted(score.index[score > -14])


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    subprocess.run(["cargo", "build", "-j", "4", "--release", "--bin", "lab"], check=True, cwd=ROOT)
    if part == "guards":
        run(sorted(e5.mixed_games().index), GUARDS, 5000, RESULTS / "e11-guards.csv")
    elif part == "long":
        chosen = sys.argv[2:] or [BASE + "/sparse"]
        run(stuck_games(), REFERENCES + [BASE] + chosen, 50000, RESULTS / "e11-long.csv")
    elif part == "big":
        chosen = sys.argv[2:] or [BASE + "/sparse"]
        run(BIG, REFERENCES + [BASE] + chosen, 2000, RESULTS / "e11-big.csv")
    else:
        raise SystemExit(__doc__)
    print("done", flush=True)


if __name__ == "__main__":
    main()
