"""Topic 32: does the duel's failure need an equilibrium that mixes along the nearly flat direction?

    python analysis/t32_support.py   -> results/t32-support.csv: the changed duels of experiments/t32_robust.py (same draws), each with
          the number of actions its equilibrium plays, its smallest played share, and the ratio of the two singular values of the
          coupling between type pairs (the double payoff difference over the played actions, times the pair's chance)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import t32_robust as Rb  # noqa: E402
import t32_shrink as S  # noqa: E402


def optimum(p, a):
    """One player's equilibrium shares, per type in a row (a vertex: the equilibrium is unique in these games)"""
    n1, n2 = p.shape
    k = a[0][0].shape[0]
    at, n = n1 * k, n1 * k + n2
    ub = []
    for t in range(n2):
        for j in range(a[0][t].shape[1]):
            r = np.zeros(n)
            r[at + t] = 1
            for s in range(n1):
                r[s * k:s * k + k] -= p[s, t] * a[s][t][:, j]
            ub.append(r)
    eq = np.zeros((n1, n))
    for s in range(n1):
        eq[s, s * k:s * k + k] = 1
    return linprog(np.r_[np.zeros(at), -np.ones(n2)], np.array(ub), np.zeros(len(ub)), eq, np.ones(n1), [(0, None)] * at + [(None, None)] * n2, method="highs").x[:at]


def main():
    rng, g, out = np.random.default_rng(3232), S.start(), []
    runs = pd.read_csv(ROOT / "results" / "t32-robust.csv").set_index(["game", "how", "e", "draw"])
    # the draws come in the order the driver made them: the duel first
    for how in ("each", "tied", "split"):
        for e in Rb.SIZES:
            for i in range(40):
                p, a = Rb.changed(g, e, how, rng)
                both = np.r_[optimum(p, a), optimum(p.T, [[-a[s][t].T for s in range(2)] for t in range(2)])]
                D = p * np.array([[m[1, 0] - m[1, 2] - m[2, 0] + m[2, 2] for m in r] for r in a])
                s = np.linalg.svd(D, compute_uv=False)
                r = runs.loc[("duel", how, e, i)]
                out.append(dict(how=how, e=e, draw=i, played=int((both > 1e-7).sum()), least=both[both > 1e-7].min(), flat=s[1] / s[0], **{q: r[q] for q in Rb.SHOW}))
    d = pd.DataFrame(out)
    d.to_csv(ROOT / "results" / "t32-support.csv", index=False)
    d["fail"] = d.UCF.isna()
    print(d.groupby(["e", "played"]).agg(games=("fail", "size"), UCF_unsolved=("fail", "sum"), fitskip_unsolved=("fitskip", lambda v: v.isna().sum()), UCF_median=("UCF", lambda v: v.fillna(np.inf).median()), noundo_median=("noundo", lambda v: v.fillna(np.inf).median())).to_string())
    print(d.groupby("played").agg(games=("fail", "size"), UCF_unsolved=("fail", "sum"), fitskip_unsolved=("fitskip", lambda v: v.isna().sum()), flat=("flat", "median")).to_string())
    e = d[(d.played == 8) & (d.e >= 0.003)]
    print("played 8, e >= 0.003, by flatness:")
    print(e.groupby(pd.cut(e.flat, [0, 0.004, 0.007, 0.01, 0.015, 1])).agg(games=("fail", "size"), UCF_unsolved=("fail", "sum"), least=("least", "median")).to_string())


if __name__ == "__main__":
    main()
