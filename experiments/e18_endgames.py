"""E18: PMU and UC on pokesim's endgames, at E14's equal work (3,000: iterations plus restart
checks)

pmu     e8, e9 and e10 with the gain pooled and lifted under the pace undone at restarts:
            PMU     R/sparse with --gainp 10:0.6:mass:pooled --pace 0.1:undo
        The gain's k is one ratio of running sums (`pooled`), so a pass that barely moves
        adds no bias; where g > 2C the regrets are lifted to g = 2C (`mass`), and the pace
        shrinks them where g < 0.1, so g is held between the two; restarts take back the
        pace. On the lab's 192 mixed games it had 0.73 and 0.71 times the NashConv of E17's
        GPPU (the same without `mass:pooled`), but it froze on the stalled games.
uc      e8, e9 and e10 with E17's default and the pace capped:
            UC      R/sparse with --gainp 10:0.6 --pace 0.1:undo --pace-cap 100
        No infoset's regrets are shrunk more than 100 times since the last restart. Once
        restarts stop, the pace could shrink an infoset that drifts without end (to 1e-11 on
        the lab's leduc:bets=2-2), which kept it drifting. On the lab's 192 mixed games UC
        had 0.96 and 0.76 times the NashConv of GPPU, never 10 times behind it.

As experiments/e14_endgames.py, whose runs, and E15 to E17's, these join, with pokesim-mccfr
rebuilt against this crate with the lift and the pooled fit, then the cap (the arithmetic of
the other rules unchanged). Logs go to results/e18-endgames/.

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e18_endgames.py pmu|uc
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_endgames  # noqa: E402

e14_endgames.RESULTS = Path(__file__).resolve().parent.parent / "results" / "e18-endgames"

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "pmu":
        e14_endgames.RULES = {"PMU": ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6:mass:pooled", "--pace", "0.1:undo"]}
    elif part == "uc":
        e14_endgames.RULES = {"UC": ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", "0.1:undo", "--pace-cap", "100"]}
    else:
        sys.exit(__doc__)
    e14_endgames.main()
