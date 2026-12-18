"""E16: the projected gain (the lab's /gainp:10:0.6, the crate's --gainp 10:0.6) on pokesim's
endgames e8, e9 and e10 at E14's equal work (3,000: iterations plus restart checks)

    GP     R/sparse with --gainp 10:0.6
    PGP    PDCFR+ with --gainp 10:0.6, no restarts

As experiments/e14_endgames.py, whose P, R, R25 and DCFR runs and E15's S, W, G and PG these
join, with pokesim-mccfr rebuilt against this crate with --gainp (the arithmetic of the other
rules unchanged). Logs go to results/e16-endgames/.

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e16_endgames.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_endgames  # noqa: E402

e14_endgames.RESULTS = Path(__file__).resolve().parent.parent / "results" / "e16-endgames"
e14_endgames.RULES = {"GP": ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6"],
                      "PGP": ["--algorithm", "pdcfr+", "--gainp", "10:0.6"]}

if __name__ == "__main__":
    e14_endgames.main()
