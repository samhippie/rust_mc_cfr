"""Topic 32: checks of the smallest game the shrinking kept (order 3) -> results/t32-small.csv

  fresh      copies 401 to 441, 50,000 iterations
  long       the same copies, 1,000,000 iterations: late or stuck?
  changed    40 games with every payoff changed by up to 5% of itself, one copy each, 50,000
  margin     player 1's dominated row (type 0) made worse and player 2's dominated column (type 1) made worse for player 2 by c,
             copies 401 to 441
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("JOBS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

import rep_shift  # noqa: E402
import t32_common as C  # noqa: E402
import t32_shrink as S  # noqa: E402

FRESH, SHOW = range(401, 442), ["UCF", "fitskip", "noundo", "nopace"]


def value(g):
    """The game's value by a linear program over player 1's strategy per type"""
    p, a = g
    n1, n2 = p.shape
    rows = [a[s][0].shape[0] for s in range(n1)]
    at = np.r_[0, np.cumsum(rows)]
    n = at[-1] + n2
    ub, eq = [], []
    for t in range(n2):
        for j in range(a[0][t].shape[1]):
            r = np.zeros(n)
            r[at[-1] + t] = 1
            for s in range(n1):
                r[at[s]:at[s + 1]] -= p[s, t] * a[s][t][:, j]
            ub.append(r)
    for s in range(n1):
        r = np.zeros(n)
        r[at[s]:at[s + 1]] = 1
        eq.append(r)
    c = np.r_[np.zeros(at[-1]), -np.ones(n2)]
    return -linprog(c, np.array(ub), np.zeros(len(ub)), np.array(eq), np.ones(n1), [(0, None)] * at[-1] + [(None, None)] * n2, method="highs").fun


def main():
    g = S.load(json.loads((S.HOME / "3.json").read_text())[-1])
    p, a = g
    s0 = S.start()
    core = (s0[0], [[np.delete(np.delete(m, 0, 0), 1, 1) for m in row] for row in s0[1]])
    print("values by linear program: duel %.12f, all dominated actions dropped %.12f, order 3's game %.6f" % (value(s0), value(core), value(g)))
    rng = np.random.default_rng(32)
    jobs = [("fresh", 0, g, FRESH, 50_000)]
    jobs += [("long", 0, g, FRESH[i::6], 1_000_000) for i in range(6)]
    jobs += [("changed", i, (p, [[m * (1 + 0.05 * rng.uniform(-1, 1, m.shape)) for m in row] for row in a]), [1], 50_000) for i in range(40)]
    for c in (0.02, 0.05, 0.1, 0.2, 0.4):
        b = [[m.copy() for m in row] for row in a]
        for t in range(2):
            b[0][t][0] -= c
            b[t][1][:, 1] += c
        jobs.append(("margin", c, (p, b), FRESH, 50_000))

    def one(k):
        what, x, h, copies, most = jobs[k]
        r = S.score(h, copies, f"small{k}", SHOW, most)
        return dict(check=what, at=x, runs=len(copies), **{q: v[0] for q, v in r.items()}, **{f"{q} times": " ".join(f"{z:.0f}" for z in v[1]) for q, v in r.items()})
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        d = pd.DataFrame(pool.map(one, range(len(jobs))))
    d.to_csv(C.ROOT / "results" / "t32-small.csv", index=False)
    print(d.groupby(["check", "at"])[["runs"] + SHOW].sum().drop("changed").to_string())
    q = d[d.check == "changed"]
    print("changed by 5%:", len(q), "games, solved:", {r: int(q[r].sum()) for r in SHOW})
    for r in SHOW:
        t = np.sort(np.concatenate([np.array(x.split(), float) for x in d[d.check == "long"][f"{r} times"]]))
        print("long", r, len(t), "of 41 by 1,000,000; quantiles 0 25 50 75 100%:", np.quantile(np.r_[t, [np.inf] * (41 - len(t))], [0, .25, .5, .75, 1], method="lower"), "by 100,000:", int((t <= 1e5).sum()), "by 300,000:", int((t <= 3e5).sum()))


if __name__ == "__main__":
    main()
