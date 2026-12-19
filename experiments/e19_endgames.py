"""E19: UCF on pokesim's endgames, at E14's equal work (3,000: iterations plus restart checks)

    UCF     R/sparse with --gainp 10:0.6 --pace 0.1:undo --pace-cap 100:0.001

E18's UC (`--pace-cap 100`), with the cap holding only for shrinks where the gain g is 0.001
or more; below that the pace shrinks without limit (those shrinks still count in the
product). On the lab's sets it has UC's results on the 192, hard and stalled games and
0.17 times UNDO's NashConv on E11's six big games, where UC was 5.8 times behind.

As experiments/e14_endgames.py, whose runs, and E15 to E18's, these join, with pokesim-mccfr
rebuilt against this crate with the cap's FREE (the arithmetic of the other rules
unchanged). Logs go to results/e19-endgames/.

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e19_endgames.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_endgames  # noqa: E402

e14_endgames.RESULTS = Path(__file__).resolve().parent.parent / "results" / "e19-endgames"

if __name__ == "__main__":
    e14_endgames.RULES = {"UCF": ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", "0.1:undo", "--pace-cap", "100:0.001"]}
    e14_endgames.main()
