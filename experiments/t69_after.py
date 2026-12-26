"""Topic 69, seen AFTERWARDS: numbers beside the lines, written after the verdicts were known (2026-12-26). No line hangs on them            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t69_after.py      -> results/t69-after.json

  seeds    hidden error at pass 1,000, last weights, for each game and seed
  without  P3's and P4's ratio with one game left out, for each game
  first    of the moves gone at pass 300, and of the good moves that are dropped at pass 1,000: at which kept reading each was under 0.1% for the first time. Readings are 100 passes apart, so `100` means pass 100 or before
  start    how level the policies are at pass 100: the median, over places with 10 visits, of the least likely legal move's chance
  runs     how many of the 12 runs have a hidden error above 0.02
"""

import json
import sys

sys.dont_write_bytecode = True
import t69_core as K

import numpy as np
import pandas as pd

import t69_score as S
import t69_verdict as V

if __name__ == "__main__":
    K.C.settle()
    meter = K.Meter("after")
    d = pd.read_csv(K.ALL)
    x = d[(d.who == "net") & (d.t == K.LAST)]
    games, out = K.games(), {}
    out["seeds"] = {arm: {str(g): [round(float(v), 4) for v in x[(x.arm == arm) & (x.game == g)].sort_values("seed").hidden] for g in games} for arm in K.ARMS}
    out["runs"] = {arm: int((x[x.arm == arm].hidden > 0.02).sum()) for arm in K.ARMS}
    out["without"] = {p: {str(g): round(V.ratio(d, arm, "net", [k for k in games if k != g])["ratio"], 3) for g in games} for p, arm in (("P3", "exact"), ("P4", "own"))}
    first, start = {}, {}
    with K.turn(30):
        for arm in K.ARMS:
            gone, drop, least = {t: 0 for t in K.KEPT}, {t: 0 for t in K.KEPT}, []
            for s in games:
                g, p = S.M.Game(K.json_of(s)), S.stored(K.source(s, arm))
                for seed in (1, 2):
                    low = np.array([p["net", seed, t] < K.LOW for t in K.KEPT])
                    when = np.array(K.KEPT)[low.argmax(0)]
                    a = S.gone(g, p["net", seed, 300])[0]
                    b = S.leads(g, p["net", seed, K.LAST]) & low[-1]
                    for t in K.KEPT:
                        gone[t] += int((a & (when == t)).sum())
                        drop[t] += int((b & (when == t)).sum())
                    q = p["net", seed, 100]
                    least.append(np.median(np.where(g.mask, q, 9).min(1)[g.visits(q, K.C.GAMES) >= K.VISITS]))
            first[arm], start[arm] = dict(gone_at_300={t: n for t, n in gone.items() if n}, dropped_at_1000={t: n for t, n in drop.items() if n}), round(float(np.mean(least)), 4)
    out |= dict(first=first, start=start)
    (K.RESULTS / "t69-after.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for k, v in out.items():
        print(k)
        for a, b in v.items():
            print("  ", a, b)
    meter.write()
