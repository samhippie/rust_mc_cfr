"""Topic 32: how large a payoff change the failure survives -> results/t32-robust.csv

Games: the duel (chance averaged, 53 nodes), order 3's 40-node game, and that game with its two dominated actions made worse by 0.4
(margin). Each is changed 40 times per size e, one copy each, 50,000 iterations, in two ways:
  each    every payoff times 1 + e u, u uniform on [-1, 1], each on its own
  tied    the same, but the payoffs that the duel's rules make equal (type pairs 00 and 11 have one matrix) change together
and, for the duel only, one coordinate at a time:
  split   only the second of the two equal matrices is changed (so only the tie breaks)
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

import rep_shift  # noqa: E402
import t32_common as C  # noqa: E402
import t32_shrink as S  # noqa: E402

SHOW = ["UCF", "fitskip", "noundo", "nopace"]
SIZES = (0.0001, 0.001, 0.003, 0.01, 0.02, 0.05)


def changed(g, e, how, rng):
    p, a = g
    f = [[1 + e * rng.uniform(-1, 1, m.shape) for m in row] for row in a]
    if how in ("tied", "split"):
        # the equal matrices share the factors of the full 3 x 3 table, whatever actions each type kept
        whole = 1 + e * rng.uniform(-1, 1, (3, 3))
        keep = lambda m, s, t: whole[(3 - m.shape[0]):, :][:, [0, 2] if m.shape[1] == 2 else [0, 1, 2]]  # noqa: E731
        f[0][0], f[1][1] = keep(a[0][0], 0, 0), keep(a[1][1], 1, 1)
        if how == "split":
            f = [[np.ones_like(f[0][0]), np.ones_like(f[0][1])], [np.ones_like(f[1][0]), f[1][1]]]
    return p, [[m * w for m, w in zip(r, q)] for r, q in zip(a, f)]


def main():
    small = S.load(json.loads((S.HOME / "3.json").read_text())[-1])
    b = [[m.copy() for m in row] for row in small[1]]
    for t in range(2):
        b[0][t][0] -= 0.4
        b[t][1][:, 1] += 0.4
    games = {"duel": S.start(), "small": small, "margin": (small[0], b)}
    rng = np.random.default_rng(3232)
    jobs = [(n, how, e, [changed(g, e, how, rng) for _ in range(40)]) for n, g in games.items() for how in ("each", "tied", "split") for e in SIZES if how == "each" or n == "duel"]

    def one(k):
        n, how, e, gs = jobs[k]
        rows = []
        for i, g in enumerate(gs):
            size = np.ptp(S.values(g))
            C.save(C.HOME / f"shrink/rb{k}_{i}.tree", "x", g[0], [[m / size for m in row] for row in g[1]])
        raw = S.HOME / f"rb{k}.csv"
        raw.unlink(missing_ok=True)
        t = C.times(C.solve([(f"shrink/rb{k}_{i}.tree", 0) for i in range(40)], SHOW, 50_000, raw)).unstack()
        raw.unlink()
        for name, r in t.iterrows():
            rows.append(dict(game=n, how=how, e=e, draw=int(name.split("_")[-1].split(".")[0]), **{q: r[q] if np.isfinite(r[q]) else None for q in SHOW}))
        return rows
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        d = pd.DataFrame([r for rows in pool.map(one, range(len(jobs))) for r in rows])
    d.to_csv(C.ROOT / "results" / "t32-robust.csv", index=False)
    f = d.set_index(["game", "how", "e"])[SHOW]
    print(pd.concat({"solved of 40": f.notna().groupby(level=[0, 1, 2]).sum(), "median": f.fillna(np.inf).groupby(level=[0, 1, 2]).median()}, axis=1).to_string())


if __name__ == "__main__":
    main()
