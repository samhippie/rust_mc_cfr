"""Topic T54, before the plan: which restarts from the average does half prediction get? Trial games only (th54-draws-trial.csv). python th54_settle.py -> results/th54-settle.md"""
import sys

sys.dont_write_bytecode = True

import numpy as np
import th54_games as X
import th54_run as R
from th54_tests import first

ARMS = {"half": "guess 0.5 0 0", "pull": "log 5 0 0"} | {f"{share}:{growth}{'/sparse' * sparse}": f"restart {share} {growth} {sparse}" for share in (0.25, 0.5, 0.8) for growth in (1.5, 2) for sparse in (0, 1)}
at, marks = R.looks(R.MOST), (1e-3, 1e-4, 1e-6, 1e-8)
T = []
for i, r in enumerate(R.names("trial")):
    g = X.game(r["name"], 1_049_000 + i)
    o = R.ours(g, ARMS, R.MOST, at)
    T.append([[first(a["at"], np.minimum(np.minimum(a["last"], a["average"]), a["third"]), m) for m in marks] for a in o.values()])
T = np.array(T, float)
lines = [f"{len(T)} trial games. Passes to an error over those of plain half prediction: median, and in brackets games over 2 times quicker / slower. Last column: runs that don't get to 1e-6 in {R.MOST} passes",
         f"{'share:growth':16s}" + "".join(f"{m:>20.0e}" for m in marks)]
for j, k in enumerate(ARMS):
    q = T[:, j] / T[:, 0]
    lines.append(f"{k:16s}" + "".join(f"{np.median(q[:, c]):10.2f} ({(q[:, c] < .5).sum():2d}/{(q[:, c] > 2).sum():2d})" for c in range(4)) + f"{(T[:, j, 2] > R.MOST).sum():6d}")
print("\n".join(lines))
(X.RESULTS / "th54-settle.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
