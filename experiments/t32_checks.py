"""Topic 32: two exhaustive looks beside the greedy shrinking

    python experiments/t32_checks.py structure   -> results/t32-structure.csv: duel:seed=24 with every set of its dominated actions
          dropped (player 1's action 0, player 2's action 1, per type), whole, with one type of a player dropped or both merged;
          UCF, /fitskip, noundo, nopace on copies 201 to 241 at 50,000
    python experiments/t32_checks.py points      -> results/t32-points.csv: the 2 x 2 points where a pair of rules differed by ten
          times or more on copies 1 to 5, on the unused copies 11 to 51 at 2,000,000
"""
import itertools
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
import t32_runs as R  # noqa: E402
import t32_shrink as S  # noqa: E402


def structure():
    p, a = S.start()
    games = {}
    for r0, r1, c0, c1 in itertools.product((0, 1), repeat=4):
        b = [[a[s][t] for t in range(2)] for s in range(2)]
        for s, r in enumerate((r0, r1)):
            for t, c in enumerate((c0, c1)):
                m = b[s][t]
                m = np.delete(m, 0, 0) if r else m
                b[s][t] = np.delete(m, 1, 1) if c else m
        g = (p, b)
        name = f"rows {'01'[r0 ^ 1]}{'01'[r1 ^ 1]} cols {'01'[c0 ^ 1]}{'01'[c1 ^ 1]}"
        games[name, "whole"] = g
        for what, h in S.structural(g):
            if "loses" in what or "merged" in what:
                games[name, what] = h
                for w2, h2 in S.structural(h):
                    if "loses" in w2 or "merged" in w2:
                        games[name, " + ".join(sorted((what, w2)))] = h2
    todo = list(games.items())

    def one(k):
        (name, what), g = todo[k]
        s = S.score(g, S.CONFIRM, f"st{k}", ["UCF", "fitskip", "noundo", "nopace"])
        return dict(kept=name, types=what, nodes=S.nodes(g), slots=S.slots(g), **{r: v[0] for r, v in s.items()}, **{f"median {r}": np.median((v[1] + [np.inf] * 41)[:41]) for r, v in s.items()})
    S.HOME.mkdir(exist_ok=True)
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        d = pd.DataFrame(pool.map(one, range(len(todo))))
    d.to_csv(C.ROOT / "results" / "t32-structure.csv", index=False)


def points():
    d = pd.read_csv(C.ROOT / "results" / "t32-square.csv.gz")
    d["t"] = d.best.fillna(50_000)
    m = d.groupby(["x", "y", "rule"]).t.median().unstack()
    pick = {}
    for a, b in (("UCF", "fitskip"), ("fitskip", "UCF"), ("UCF", "nopace"), ("UCF", "noundo")):
        r = (m[a] / m[b]).sort_values(ascending=False)
        for q in r.index[:6]:
            pick.setdefault(q, []).append(f"{a}/{b} {r[q]:.1f}")
    todo = [(q, r) for q in pick for r in ("UCF", "fitskip", "noundo", "nopace")]

    def one(t):
        (x, y), r = t
        return R.one(f"pt_{x}_{y}_{r}", [(f"trees/sq_{x}_{y}.tree", k) for k in range(11, 52)], [r], 2_000_000).assign(x=x, y=y, picked="; ".join(pick[x, y]))
    with ThreadPoolExecutor(rep_shift.allowed(0)) as pool:
        out = pd.concat(pool.map(one, todo))
    out.drop(columns="game").to_csv(C.ROOT / "results" / "t32-points.csv", index=False)


if __name__ == "__main__":
    {"structure": structure, "points": points}[sys.argv[1]]()
