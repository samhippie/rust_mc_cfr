"""Audit: rounding-only sensitivity, by payoff shifts (examples/audit_shift.rs)

    python experiments/audit_shift.py noise|chaos|report
noise  UCF's final profile at 1,000 on the 48 det games, NashConv on 9 shifted trees:
       results/audit-noise.csv
chaos  5 shifts x rules (pdcfr+, pdcfr+ with the pace, pdcfr+ with restarts, UCF) x 48 games
       at 1,000 iterations: results/audit-chaos.csv
"""
import sys
from audit_common import *

EXE = BIN / "examples" / "audit_shift.exe"
RULES = ["plus", "pdcfr+", "pdcfr+/gainp:10:0.6", "pdcfr+/gainp:10:0.6/pace:0.1",
         "pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse", UCF]

if __name__ == "__main__":
    lower_priority()
    part = sys.argv[1]
    steps = sys.argv[2] if len(sys.argv) > 2 else "1000"
    if part == "noise":
        run(EXE, "noise", steps, 2, UCF, ",".join(GAMES), out=RESULTS / f"audit-noise-{steps}.csv")
    elif part == "chaos":
        run(EXE, "chaos", steps, 2, ";".join(RULES), ",".join(GAMES), out=RESULTS / f"audit-chaos-{steps}.csv")
