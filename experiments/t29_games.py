"""Topic 29's games: the 22 of stage 1 and the two that choose the step size -> results/t29-games.csv

    python experiments/t29_games.py

Hidden-type duels: every unsettled duel of the corpus with more than one type, more than one stage and at most 30,000 nodes; there are five.
`shown` is the duel with both players told both types from the start. Flat and sharp: the signal games at the 10% and 90% points of LP
sharpness over the payoff range (results/sharpness.csv), among the corpus's unsettled ones with 500 to 10,000 nodes. Kind: E4's test.
"""

import subprocess

import numpy as np
import pandas as pd

import t27_noise
import t34_runs

DUELS = [f"duel:seed={s}" for s in (4, 27, 38, 57, 68)]
SHOWN = "+refine:1:0:c1+refine:2:0:c1"
GAMES = [(g, "hint", s) for b in ("leduc", "signal:seed=48") for g, s in ((b, "none"), (f"{b}:hint2=0.999", "0.999"), (f"{b}:hint2=1", "exact"))]
GAMES += [(g, "stall", "") for g in ("signal:seed=5", "signal:seed=63", "leduc+skew:2:883+drop:0.25:838", "signal:seed=890+skew:1:891")]
GAMES += [(d + end, "types", what) for d in DUELS for end, what in (("", "hidden"), (SHOWN, "shown"))]
GAMES += [("signal:seed=533+noise:0.3:898", "sharpness", "flat"), ("signal:seed=10", "sharpness", "sharp")]
STEP = ["kuhn:3", "leduc:ranks=4:cap=1"]                                   # choose the step size; not among the 22
PILOT = ["leduc", "signal:seed=48", "signal:seed=5"]                       # unhinted games the pilot had seen
SIX = ["leduc", "signal:seed=63", "signal:seed=533+noise:0.3:898", "signal:seed=10", "duel:seed=57", "duel:seed=57" + SHOWN]

if __name__ == "__main__":
    t27_noise.idle()
    rows = [dict(game=g, group=k, what=w) for g, k, w in GAMES] + [dict(game=g, group="step", what="") for g in STEP]
    names = [r["game"] for r in rows]
    out = t34_runs.HOME.parent / "t29" / "kinds.csv"
    subprocess.run([str(t34_runs.LAB), "run", "--games", ",".join(names), "--algos", "cfr", "--est", "full", "--steps", "5000", "--jobs", str(min(t34_runs.room(), 4)), "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL, creationflags=0x40)
    last = pd.read_csv(out, comment="#").sort_values("steps").groupby("game").last().nash_conv_last
    for r in rows:
        t = t27_noise.tree_of(r["game"])
        r |= dict(nodes=int(t.n), range=float(np.ptp(t.value[t.kind == 0])), last=float(last[r["game"]]), six=r["game"] in SIX)
        r["settled"] = r["last"] < 1e-12 * r["range"]
    d = pd.DataFrame(rows)
    d.to_csv(t34_runs.RESULTS / "t29-games.csv", index=False)
    print(d.to_string(max_colwidth=60), "\nnodes in all", d.nodes.sum())
