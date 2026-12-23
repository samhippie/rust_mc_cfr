"""Topic 32: does half prediction's window follow the start? Own alternating PDCFR+ (the lab binary always starts uniform)

    python experiments/t32_start.py predict   -> results/t32-start-predicted.csv, from the formula, before the runs
    python experiments/t32_start.py run       -> results/t32-start.csv: passes to 1e-12 at d = 0.001, at most 30,000 (a slow run needs
                                                 about 200,000), and the check of this code against the lab's dial

Games: x* = 0.001 for player 1, who moves first, y* from 0.03 to 0.97. Cases: the strategies of the first pass (x0, y0), with
prediction scale 0.5 or 1; and from the uniform start, the first k passes with one scale and the rest with the other.
The formula: a run is fast where the first passes leave S1 S2 above P = (1 + 2 th)^2 g / 4, th the scale used from then on.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
Y = np.round(np.arange(0.03, 0.98, 0.02), 2)
CASES = [(x0, y0, th, 0, th) for th in (0.5, 1.0) for x0, y0 in ((0.5, 0.5), (0.5, 0.3), (0.5, 0.7), (0.2, 0.5), (0.8, 0.5), (0.8, 0.2), (0.2, 0.8))]
CASES += [(0.5, y0, 0.5, 0, 0.5) for y0 in (0.4, 0.45, 0.55, 0.6)]
CASES += [(0.5, 0.5, 0.5, k, 1.0) for k in (1, 2, 3, 5, 10, 30)] + [(0.5, 0.5, 1.0, k, 0.5) for k in (2, 5, 30)]


def simulate(d, y, x0, y0, th, k, early, passes, tol=1e-12, alpha=2.3):
    """All arguments but passes may be arrays. Returns (first pass at tol or 0, S1, the length of player 2's sums)"""
    y, x0, y0, th, k, early = np.broadcast_arrays(*(np.asarray(v, float) for v in (y, x0, y0, th, k, early)))
    n = len(y)
    A = np.stack([np.stack([1 - d - y, -y], -1), np.stack([np.full(n, -d), np.zeros(n)], -1)], 1)
    size = np.ptp(A.reshape(n, -1), axis=1)
    R, Q, m, q = (np.zeros((n, 2)) for _ in range(4))
    hit = np.zeros(n, int)

    def play(z):
        z = np.maximum(z, 0)
        s = z.sum(1, keepdims=True)
        return np.where(s > 0, z / np.where(s > 0, s, 1), 0.5)
    for t in range(1, passes + 1):
        c = np.where(t <= k, early, th)[:, None]
        if t > 1:
            f = (t - 1) ** alpha / ((t - 1) ** alpha + 1)
            R, Q = R * f, Q * f
            x, z = play(R + c * m), play(Q + c * q)
        else:
            x, z = np.stack([x0, 1 - x0], 1), np.stack([y0, 1 - y0], 1)
        u = np.einsum("gij,gj->gi", A, z)
        gap = (u.max(1) - np.einsum("gij,gi->gj", A, x).min(1)) / size
        hit = np.where((hit == 0) & (gap < tol), t, hit)
        if hit.all():
            break
        m = u - (x * u).sum(1, keepdims=True)
        R = np.maximum(R + m, 0)
        w = -np.einsum("gij,gi->gj", A, play(R + c * m))
        q = w - (z * w).sum(1, keepdims=True)
        Q = np.maximum(Q + q, 0)
    return hit, R.sum(1), np.hypot(*Q.T)


def ratio(y, x0, y0, th, k=0, early=0.5):
    """S1 S2 / P once y has climbed to y*, from a run at a tiny d"""
    _, s1, q = simulate(1e-9, y, x0, y0, th, k, early, 400, tol=-1)
    g = y * y + (1 - y) ** 2
    return s1 * q / np.sqrt(g) / ((1 + 2 * np.asarray(th)) ** 2 * g / 4)


def table():
    return pd.DataFrame([dict(x0=a, y0=b, th=th, k=k, early=e, y=y) for a, b, th, k, e in CASES for y in Y])


def windows(d, col):
    for (a, b, th, k, e), g in d.groupby(["x0", "y0", "th", "k", "early"], sort=False):
        w = g.y[g[col]]
        print(f"  start ({a}, {b}) scale {th}" + (f", the first {k} passes at {e}" if k else "") + ":", f"{len(w)} fast, y* " + " ".join(f"{v:.2f}" for v in w) if len(w) else "none")


def predict():
    d = table()
    d["ratio"] = ratio(d.y.values, d.x0, d.y0, d.th, d.k, d.early)
    d["fast"] = d.ratio >= 1
    d.to_csv(ROOT / "results" / "t32-start-predicted.csv", index=False)
    windows(d, "fast")
    r = np.random.default_rng(32)
    x0, y0, y = r.uniform(size=(3, 40_000))
    for th in (0.5, 1.0):
        v = ratio(y, x0, y0, th)
        print(f"random start and y*, scale {th}: predicted fast {np.mean(v >= 1):.3f}, largest ratio {v.max():.2f}")
        if th == 0.5:
            pick = np.r_[np.flatnonzero(v >= 1)[:300], np.flatnonzero(v < 1)[:300]]
            e = pd.DataFrame(dict(x0=x0[pick], y0=y0[pick], th=th, k=0, early=th, y=y[pick], ratio=v[pick], fast=v[pick] >= 1))
            e.to_csv(ROOT / "results" / "t32-start-random.csv", index=False)
            w = e[e.fast]
            print("  the 300 fast ones: y* - y0 quantiles 0 5 50 95 100%:", (w.y - w.y0).quantile([0, .05, .5, .95, 1]).round(3).tolist(), "| y0", w.y0.quantile([0, .5, 1]).round(2).tolist(), "| y*", w.y.quantile([0, .5, 1]).round(2).tolist())


def run():
    c = simulate(0.001, np.array([0.4, 0.6]), 0.5, 0.5, 0.5, 0, 0.5, 240_000)[0]
    print("check, half prediction at d = 0.001: y* 0.4 and 0.6 here", c, "| the lab 225,033 and 1,150 (checkpoints 1% apart)")
    d = pd.read_csv(ROOT / "results" / "t32-start-predicted.csv")
    d["passes"] = simulate(0.001, d.y.values, d.x0, d.y0, d.th, d.k, d.early, 30_000)[0]
    d["solved"] = d.passes > 0
    d.to_csv(ROOT / "results" / "t32-start.csv", index=False)
    windows(d, "solved")
    far = (d.ratio - 1).abs() > 0.05
    print(f"{len(d)} points, {far.sum()} off the 5% margin, wrong there {(far & (d.solved != d.fast)).sum()}; on the margin wrong {(~far & (d.solved != d.fast)).sum()}")
    print(d[far & (d.solved != d.fast)].to_string())
    e = pd.read_csv(ROOT / "results" / "t32-start-random.csv")
    e["passes"] = simulate(0.001, e.y.values, e.x0, e.y0, e.th, 0, e.th, 30_000)[0]
    e["solved"] = e.passes > 0
    e.to_csv(ROOT / "results" / "t32-start-random.csv", index=False)
    far = (e.ratio - 1).abs() > 0.05
    print("random starts:", pd.crosstab(e.fast, e.solved).to_dict(), f"| off the margin {far.sum()}, wrong there {(far & (e.solved != e.fast)).sum()}; off it and predicted fast {(far & e.fast).sum()}")


if __name__ == "__main__":
    {"predict": predict, "run": run}[sys.argv[1]]()
