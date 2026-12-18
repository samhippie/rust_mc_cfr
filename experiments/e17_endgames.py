"""E17: the per-infoset step size (the lab's /pace, the crate's --pace) on pokesim's endgames,
at E14's equal work (3,000: iterations plus restart checks)

pilot   e10, PDCFR+ with --gainp 10:0.6 and no restarts (E16's best start there, 9.4e-6 at
        3,000 work) and each of the lab's screened paces:
            PGP-P01   --pace 0.1          shrink regret sums towards g = 0.1
            PGP-P04   --pace 0.4          towards 0.4, where the guess is whole at C 0.6
            PGP-P04H2 --pace 0.4:2        and grow them above g = 2
            PGP-P08   --pace 0.8:1.2      g held to [0.8, 1.2]
        E16 shrank the five infosets that crawl on e10 by hand (times 0.1 at iteration
        1,400) and took it from 1.0e-5 to 3.0e-6: the pilot asks whether pace finds that.
all     e8, e9 and e10 with the chosen pace (PACE; the lab's screen chose 0.1):
            GPP     R/sparse with --gainp 10:0.6 --pace PACE
            PGPP    PDCFR+ with --gainp 10:0.6 --pace PACE, no restarts
        With PACE 0.1, e10's PGPP is the pilot's PGP-P01 (the same arguments), copied
        rather than run again.
undo    e8, e9 and e10 with the pace undone at restarts (the lab's /pace:0.1:undo, which
        did better than the plain pace on the hard, stalled and fresh big games):
            GPPU    R/sparse with --gainp 10:0.6 --pace PACE:undo

As experiments/e14_endgames.py, whose P, R, R25 and DCFR runs, E15's S, W, G and PG and
E16's GP and PGP these join, with pokesim-mccfr rebuilt against this crate with --pace (the
arithmetic of the other rules unchanged), and for `undo` rebuilt again with the pace's undo.
Logs go to results/e17-endgames/.

    POKESIM=path/to/pokesim-mccfr.exe python experiments/e17_endgames.py pilot|all|undo
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_endgames  # noqa: E402

PGP = ["--algorithm", "pdcfr+", "--gainp", "10:0.6"]
PILOT = {"PGP-P01": PGP + ["--pace", "0.1"], "PGP-P04": PGP + ["--pace", "0.4"],
         "PGP-P04H2": PGP + ["--pace", "0.4:2"], "PGP-P08": PGP + ["--pace", "0.8:1.2"]}
PACE = os.environ.get("PACE", "0.1")

e14_endgames.RESULTS = Path(__file__).resolve().parent.parent / "results" / "e17-endgames"

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "pilot":
        e14_endgames.GAMES = ["e10"]
        e14_endgames.RULES = PILOT
    elif part == "all":
        e14_endgames.RULES = {"GPP": ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", PACE],
                              "PGPP": PGP + ["--pace", PACE]}
    elif part == "undo":
        e14_endgames.RULES = {"GPPU": ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", f"{PACE}:undo"]}
    else:
        sys.exit(__doc__)
    e14_endgames.main()
