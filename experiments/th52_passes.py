"""T52, small check with runs: half prediction on the two arms with a small first bet, which differ only in whether a card can be dealt twice.

    python th52_passes.py BASE OUT R,R k,k          at most 30,000 passes a game, error of the last strategies looked at every 20 passes
"""
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

import th52_games as P
import th52_run as T
from th52_games import G

HALF, MOST, MARKS = replace(G.RULES["pdcfr+"], theta=0.5), 30000, (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)

if __name__ == "__main__":
    base, out = int(sys.argv[1]), sys.argv[2]
    seen = {tuple(json.loads(x)[q] for q in ("arm", "R", "k")) for x in open(out)} if os.path.exists(out) else set()
    with open(out, "a", encoding="utf-8") as f:
        for R in map(int, sys.argv[3].split(",")):
            for k in map(int, sys.argv[4].split(",")):
                for arm in ("small bet independent", "small bet one deck"):
                    if (arm, R, k) in seen:
                        continue
                    t, marks = time.process_time(), {}
                    g, _ = T.make(base, arm, 2, R, k)

                    def look(at, r):
                        if at % 20 == 0:
                            e = g.nash_conv(g.plans(r.current())) / g.range
                            marks.update({str(m): at for m in MARKS if e <= m and str(m) not in marks})
                            return str(MARKS[-1]) in marks
                    r = G.run(g, HALF, MOST, look)
                    c = P.count(g, sides=False)
                    s, n = c["solution"], c["rotations"]
                    x = g.only(g.plans(r.average()), s.used)
                    h = np.linalg.svd(G.coupling(g, x, r.sums()), compute_uv=False)[:n]
                    f.write(json.dumps(dict(arm=arm, R=R, k=k, rotations=n, ok=c["ok"], marks=marks, passes=r.t, strongest=float(h[0]), weakest=float(h[-1]), own_spread=float(h[0] / h[-1]),
                                            best_spread=P.best_spread(g, s, n)[0], seconds=round(time.process_time() - t, 2))) + "\n")
                    f.flush()
    print("done", round(time.process_time(), 1), "s")
