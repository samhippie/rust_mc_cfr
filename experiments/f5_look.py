"""Follow-up F5, seen after the verdict, no lines (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f5_look.py       -> results/f5-look.json (f5_recount.py look counts it again), and printed

  by pass     b over a and tb over ta at each kept pass, with bands; in how many games b is lower
  averaged    the stage errors of the trainer's averaged weights (0.99 a pass from pass 200 on), and b over a with them
  behind      where does b win? A game's b over a in one seed against a over ta in the OTHER seed, so that the luck of one run of a isn't on both sides: rank correlations; the games in which network a's error is
              twice its table's or more, against the rest
  traits      rank correlations of b over a with plain CFR's last error, the rules' spread and edge, nodes and infosets
"""

import json
import math
import sys

sys.dont_write_bytecode = True
import f5_core as F
from f5_core import C
import f5_tables as T

import numpy as np
import pandas as pd


def look():
    n, seeds = {}, F.draws()
    whole = pd.concat([pd.read_csv(F.SCORES / f"{s}-{a}.csv").assign(arm=a, game=s) for a in F.ARMS for s in seeds], ignore_index=True)
    d, avg = whole[whole.who == "net"], whole[whole.who == "avg"]
    put = lambda name, x: n.update({name: x[0], f"{name} low": x[1], f"{name} high": x[2]})      # noqa: E731
    for t in F.KEPT:
        x = np.log(d[d.t == t].set_index(["arm", "game", "seed"]).as_is).groupby(["arm", "game"]).mean()
        for name, one, other in (("b/a", "b", "a"), ("tb/ta", "tb", "ta")):
            put(f"{name} at {t}", T.spread(x[one] - x[other]))
        n[f"b/a lower in at {t}"] = int((x["b"] < x["a"]).sum())
    for a in F.ARMS:
        put(f"averaged {a}", T.spread(T.by_game(T.stage(avg, a))))
        put(f"averaged over last {a}", T.spread(T.minus(T.stage(avg, a), T.stage(d, a))))
    put("averaged b/a", T.spread(T.minus(T.stage(avg, "b"), T.stage(avg, "a"))))
    err = {a: T.stage(d, a).unstack("seed") for a in F.ARMS}
    ranks = lambda x, y: float(pd.Series(np.asarray(x)).rank().corr(pd.Series(np.asarray(y)).rank()))      # noqa: E731
    gain, behind = err["b"] - err["a"], err["a"] - err["ta"]
    n["rank correlation, b/a of seed 1 with a/ta of seed 2"], n["rank correlation, b/a of seed 2 with a/ta of seed 1"] = ranks(gain[1], behind[2]), ranks(gain[2], behind[1])
    far = behind.mean(axis=1) >= math.log(2)
    n["games with a/ta of 2 or more"] = sorted(int(g) for g in far.index[far])
    n["b/a in these games"], n["b/a in the others"] = (math.exp(gain.mean(axis=1)[k].mean()) for k in (far, ~far))
    g, m = pd.read_csv(F.TABLE).set_index("seed"), gain.mean(axis=1)
    for c in ("cfr_last", "spread", "edge", "nodes", "infosets"):
        n[f"rank correlation, b/a with {c}"] = ranks(m[seeds], g.loc[seeds, c])
    (F.RESULTS / "f5-look.json").write_text(json.dumps(n, indent=0), encoding="utf-8", newline="\n")
    band = lambda k, p=2: f"{n[k]:.{p}f} ({n[k + ' low']:.{p}f} to {n[k + ' high']:.{p}f})"      # noqa: E731
    for t in F.KEPT:
        print(f"  pass {t}: b/a {band(f'b/a at {t}')}, lower in {n[f'b/a lower in at {t}']}; tb/ta {band(f'tb/ta at {t}')}")
    for a in F.ARMS:
        print(f"  averaged weights, {a}: {band(f'averaged {a}', 4)}, over the last {band(f'averaged over last {a}')}")
    print(f"  averaged weights, b/a: {band('averaged b/a')}")
    for k, v in n.items():
        if "correlation" in k or "games" in k or "others" in k:
            print(f"  {k}: {v if isinstance(v, list) else round(v, 2)}")


if __name__ == "__main__":
    C.settle()
    meter = C.Meter("look")
    with C.turn(15):
        look()
    meter.write()
