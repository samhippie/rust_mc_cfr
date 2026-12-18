"""E15 part 3: the switch and the warm-up, now in the crate's FullWidth, on pokesim's
endgames e8, e9 and e10 at E14's equal work (3,000: iterations plus restart checks)

    S      R/sparse with --switch 0.25:3          (the lab's /switch:0.25:3)
    W      R/sparse with --warmup 100             (the lab's /warmup:100)

and with SET=trend, E12's trend restart (the lab's /trend), for e10's drift:

    R25T   the quarter with --trend
    RT     R/sparse with --trend

and with SET=gain, the lab's per-infoset scale from the cycle model (/gain:10:0.3), which
beat the switch on every set of the lab's games:

    G      R/sparse with --gain 10:0.3
    PG     PDCFR+ with --gain 10:0.3, no restarts: whether the gain alone ends e10's cycle

As experiments/e14_endgames.py, whose P, R, R25 and DCFR runs these join, with
pokesim-mccfr rebuilt against this crate at e4900e9 (the same arithmetic for those four
rules). Logs go to results/e15-endgames/.

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e15_endgames.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_endgames  # noqa: E402

e14_endgames.RESULTS = Path(__file__).resolve().parent.parent / "results" / "e15-endgames"
if os.environ.get("SET") == "gain":
    e14_endgames.RULES = {"G": ["--algorithm", "pdcfr+", "--restarts", "--gain", "10:0.3"],
                          "PG": ["--algorithm", "pdcfr+", "--gain", "10:0.3"]}
elif os.environ.get("SET") == "trend":
    e14_endgames.RULES = {"R25T": ["--algorithm", "pdcfr+", "--restarts", "--predict-scale", "0.25", "--trend"],
                          "RT": ["--algorithm", "pdcfr+", "--restarts", "--trend"]}
else:
    e14_endgames.RULES = {"S": ["--algorithm", "pdcfr+", "--restarts", "--switch", "0.25:3"],
                          "W": ["--algorithm", "pdcfr+", "--restarts", "--warmup", "100"]}

if __name__ == "__main__":
    e14_endgames.main()
