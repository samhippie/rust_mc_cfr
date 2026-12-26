"""Topic 65, seen afterwards (no line): the bot's best tenth under other random halvings of the games, with and without products. Checks the analysis session's finding that the verdict hangs on the halving
    python experiments/t65_own_halves.py"""
import t65_core as C
import numpy as np
import t65_reading as R, t65_bot as B
rng = np.random.default_rng(6502); out = {True: [], False: []}
with C.job(C.T65, "own look, other halves"):
    with C.turn(C.T65, 100):
        X, g, w, b, half = B.pairs(0)
        for k in range(13):
            s = half if k == 0 else (rng.random(14000) < .5)[b]
            for p in out: out[p].append(R.reading(X, g, w, s, p, np.float32)[0])
for p, x in out.items(): print("with products" if p else "squares only", "| planned halves %.4f | twelve others: mean %.4f, %.3f to %.3f, %d under 0.13, %d under 0.01" % (x[0], np.mean(x[1:]), min(x[1:]), max(x[1:]), sum(v < .13 for v in x[1:]), sum(v < .01 for v in x[1:])))
