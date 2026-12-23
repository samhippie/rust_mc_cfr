"""Topic 31, P3: one temperature everywhere against a temperature proportional to the spread of the action values

Policies on `t31_duel.Duel`. Values are divided by the counterfactual reach of the infoset, as `mmd-fixed` does. The average entropy is
weighted by the total reach under the policy, both players together: sum of reach(I) H(I) over sum of reach(I), over the positions
where the winner is still open.

fixed(g, alpha)     the profile in which every infoset plays softmax(values / alpha)
tremble(g, d)       the equilibrium of the game in which no action may be played less than d. With two actions these are the fixed points of a
                    temperature c * |gap|, with d = 1 / (1 + e^(1/c))
relative(g, c)      softmax(values / (c * (highest - lowest value))). Where the values are all equal any limit of such policies is allowed, so the
                    answer is the average of a run; `off` tells how far it is from its own response (at an infoset with equal values
                    that distance need not vanish)
matched(g, H, how)  the weakest scaled pull whose average entropy reaches H
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t31_duel import Duel, histories, match  # noqa: E402


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def values(g, p, s):
    """Player p's action values per infoset, divided by the reach, and that reach"""
    q, _ = g.values(p, s)
    r, _ = g.others(p, s)
    return [a / b[:, None] for a, b in zip(q, r)], r


def entropy(g, s, decided=False):
    """Positions where the winner is already certain are left out of the average (unless DECIDED): every action is worth the same there, so
    a single temperature plays uniformly and a scaled one may play anything"""
    total = reach = 0.0
    lev = histories(g.N, g.A)
    for p in (0, 1):
        o, _ = g.others(p, s)
        for k, r in enumerate(g.own_reach(p, s)):
            x = np.where(s[p][k] > 0, s[p][k], 1.0)
            w = r * o[k] * (decided | np.repeat(np.abs(lev[k]) <= g.N - k, len(r) // len(lev[k])))
            total += float(w @ -(x * np.log(x)).sum(1))
            reach += float(w.sum())
    return total / reach


def fixed(g, alpha, eta=0.1, most=20000, tol=1e-7):
    s, z = g.uniform(), [[np.zeros((n, g.A)) for n in g.views[p]] for p in (0, 1)]
    for t in range(1, most + 1):
        worst = 0.0
        for p in (0, 1):
            Q, _ = values(g, p, s)
            for k in range(g.N):
                new = (1 - eta * alpha) * z[p][k] + eta * (Q[k] - Q[k].mean(1, keepdims=True))
                worst = max(worst, float(np.abs(new - z[p][k]).max()) / (eta * alpha))
                z[p][k] = new
                s[p][k] = softmax(new)
        if worst < tol:
            break
    return s, {"passes": t, "off": worst}


def tremble(g, d, most=20000, tol=1e-7, every=25):
    """PDCFR+ on the free part of each strategy"""
    free = 1 - g.A * d
    best = lambda k, q: d * q.sum(1) + free * q.max(1)
    new = lambda: [[np.zeros((n, g.A)) for n in g.views[p]] for p in (0, 1)]
    R, last, S = new(), new(), new()
    s = g.uniform()
    for t in range(1, most + 1):
        for p in (0, 1):
            f = (t - 1) ** 2.3 / ((t - 1) ** 2.3 + 1)
            for k, r in enumerate(g.own_reach(p, s)):
                S[p][k] += t**3 * r[:, None] * s[p][k]
            q, _ = g.values(p, s)
            for k in range(g.N):
                x = q[k] - (((s[p][k] - d) / free) * q[k]).sum(1, keepdims=True)
                R[p][k] = np.maximum(R[p][k] * f + x, 0)
                last[p][k] = x
                s[p][k] = d + free * match(R[p][k] + x)
        if t % every == 0:
            a = [[x / x.sum(1, keepdims=True) for x in S[p]] for p in (0, 1)]
            na, ns = g.nash_conv(a, best), g.nash_conv(s, best)
            if min(na, ns) < tol:
                break
    return (a if na < ns else [[x.copy() for x in y] for y in s]), {"passes": t, "off": min(na, ns)}


def relative(g, c, passes=2000):
    """Alternating passes in which every infoset plays softmax(z / (c * spread(z) + m)), z its summed counterfactual values with the last ones
    counted twice, m the largest recent change of one pass. m makes the answer continuous where the values are equal and stops mattering
    elsewhere as the sums grow. The answer is the average, pass t weighted by t^2"""
    new = lambda w: [[np.zeros((n, w)) for n in g.views[p]] for p in (0, 1)]
    S, V, m, s = new(g.A), new(g.A), new(1), g.uniform()
    for t in range(1, passes + 1):
        f = (t - 1) ** 1.5 / ((t - 1) ** 1.5 + 1)
        for p in (0, 1):
            for k, r in enumerate(g.own_reach(p, s)):
                S[p][k] += t**2 * r[:, None] * s[p][k]
            q, _ = g.values(p, s)
            for k in range(g.N):
                x = q[k] - q[k].mean(1, keepdims=True)
                m[p][k] = np.maximum(m[p][k] * 0.99, np.ptp(x, axis=1)[:, None])
                V[p][k] = V[p][k] * f + x
                z = V[p][k] + x
                s[p][k] = softmax(z / (c * np.ptp(z, axis=1)[:, None] + m[p][k] + 1e-300))
    a, off = [[x / x.sum(1, keepdims=True) for x in S[p]] for p in (0, 1)], 0.0
    for p in (0, 1):
        Q, o = values(g, p, a)
        for k, r in enumerate(g.own_reach(p, a)):
            off += float((r * o[k]) @ np.abs(a[p][k] - softmax(Q[k] / (c * np.ptp(Q[k], axis=1)[:, None] + 1e-9))).sum(1)) / (2 * g.N)
    return a, {"off": off}


GRID = (14.0, 7.0, 5.0, 4.0, 3.3, 2.8, 2.4, 2.1, 1.8, 1.55, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1)     # 1 / c, so d from 8e-7 to 0.475


def matched(g, H, how, rel=3e-3, steps=8):
    """The weakest scaled pull whose average entropy reaches H: up GRID to the first crossing, then secant and bisection steps inside it.
    `already` is 1 when the weakest one on the grid has more entropy than H"""
    def solve(z, passes=2000):
        s, i = tremble(g, 1 / (1 + math.exp(z)), 1500, 1e-6) if how == "tremble" else relative(g, 1 / z, passes)
        return s, i, entropy(g, s)

    lo = None
    for n, z in enumerate(GRID):
        s, i, h = solve(z, 600)
        if h >= H and how == "relative":                         # an unsettled run tends to have too much entropy
            s, i, h = solve(z)
        if h >= H:
            break
        lo = (z, h)
    if lo is None or h < H:
        return s, {"z": z, "entropy": h, "off": i["off"], "already": int(lo is None), "solves": n + 1}
    hi, best = (z, h), (s, i, h, z)
    for m in range(steps):
        if abs(best[2] / H - 1) < rel:
            break
        z = lo[0] + (hi[0] - lo[0]) * (H - lo[1]) / (hi[1] - lo[1]) if m % 3 < 2 else (lo[0] + hi[0]) / 2
        s, i, h = solve(z)
        if h < H:
            lo = (z, h)
        else:
            hi = (z, h)
        if abs(h - H) < abs(best[2] - H):
            best = (s, i, h, z)
    s, i, h, z = best
    return s, {"z": z, "entropy": h, "off": i["off"], "already": 0, "solves": n + m + 2}


def show(job):
    seed, A, n = job
    g, t = Duel(seed, n, A), time.time()
    s, i = fixed(g, 0.05)
    H = entropy(g, s)
    out = f"{seed} A{A} N{n}: fixed {g.nash_conv(s):.5f} (H {H:.4f}, off {i['off']:.0e}, {time.time() - t:.1f} s)"
    for how in ("tremble", "relative") if A == 2 else ("relative",):
        t = time.time()
        u, j = matched(g, H, how)
        out += f" | {how} {g.nash_conv(u):.5f} (1/c {j['z']:.2f}, H {j['entropy']:.4f}, already {j['already']}, {j['solves']} solves, off {j['off']:.0e}, {time.time() - t:.1f} s)"
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as p:
        for x in p.map(show, [(s, A, n) for A, n in ((2, 1), (2, 2), (3, 1)) for s in range(9001, 9007)] + [(9002, 3, 2), (9002, 3, 3)]):
            print(x, flush=True)
