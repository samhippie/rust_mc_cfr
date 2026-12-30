"""Topic T53: the lines of topics/theory/side-2/T53.md, then tables. HALF is trial or test.

    python experiments/th53_read.py HALF
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student

import th53_games as D
import th53_run as R
import th_games as G

OUT = R.OUT


def band(v):
    """Geometric mean over games of e^v with its 95% band (t)"""
    v = np.asarray(v, float)
    b = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return np.exp([v.mean(), v.mean() - b, v.mean() + b])


def show(b):
    return f"{b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f})"


def visit(g, x, me):
    """For player `me` at the solution x: own reach of each node, the others' (chance's too), and the mean and covariance-free second moments of what one traversal brings back: (own, others, mean, variance), by node"""
    kind, info, edges, value = g.nodes["kind"], g.nodes["info"].astype(int), g.nodes["edges"].astype(int), g.nodes["value"]
    first, sigma = np.cumsum(edges) - edges, {}
    for p in (0, 1):
        s = g.side[p]
        for i in range(s.m):
            sigma[int(s.number[i])] = np.clip(x.sigma[p][s.start[i]:s.start[i] + s.count[i]], 0, None)
    n = len(kind)
    own, others, m1, m2 = np.ones(n), np.ones(n), np.zeros(n), np.zeros(n)
    for h in range(n):
        for a in range(edges[h]):
            c = g.child[first[h] + a]
            f = g.prob[first[h] + a] if kind[h] == 1 else sigma[info[h]][a]
            own[c], others[c] = own[h] * (f if kind[h] == 2 + me else 1), others[h] * (1 if kind[h] == 2 + me else f)
    for h in range(n - 1, -1, -1):
        c = g.child[first[h]:first[h] + edges[h]]
        if kind[h] == 0:
            m1[h] = value[h] * (1 if me == 0 else -1)
            m2[h] = m1[h] ** 2
        elif kind[h] == 2 + me:
            f = sigma[info[h]]
            m1[h] = f @ m1[c]
            m2[h] = m1[h] ** 2 + (f**2) @ (m2[c] - m1[c] ** 2)
        else:
            f = g.prob[first[h]:first[h] + edges[h]] if kind[h] == 1 else sigma[info[h]]
            m1[h], m2[h] = f @ m1[c], f @ m2[c]
    return own, others, m1, m2 - m1**2, first, sigma


Z = np.random.default_rng(53).standard_normal((20_000, 8))


def push(q, S):
    """What the pushes B are worth to a best answer beyond the play q, if copies with luck of covariance S under them play their best move and all together play q: max B - q.B with P(B + luck is largest at a) = q[a]"""
    w, v = np.linalg.eigh(S)
    luck = Z[:, :len(q)] @ (v * np.sqrt(np.clip(w, 0, None))).T
    size, B = np.sqrt(max(np.trace(S), 1e-300)), np.zeros(len(q))
    for step in range(400):
        share = np.bincount((B + luck).argmax(1), minlength=len(q)) / len(luck)
        B += size * 2 / (1 + step / 20) * (q - share)
        B -= B.mean()
    return B.max() - q @ B


def told(g, x, me, base, k, T):
    """(own error, the other's) of a useless signal of k values that player `me` sees, from the errors `base` of both players' play without one. Critique K's sum over places, nothing fitted:
      other's: hypot(base x k^(1/4), root of (k / T) x sum over the seeing player's mixing places of own reach x push at one visit x root of the others' reach)
      own:     base + sum over worse moves of T2's price of the move after T / k traversals: own reach x 0.565 x s / gap x k / T x (1 - exp(-0.64 (visits a copy x gap^2 / s)^0.95)), s = E[lead^2]"""
    own, others, m1, var, first, sigma = visit(g, x, me)
    kind, info = g.nodes["kind"], g.nodes["info"].astype(int)
    other, price = 0.0, 0.0
    for i in np.unique(info[kind == 2 + me]):
        hs = np.flatnonzero((kind == 2 + me) & (info == i))
        r, w, q = own[hs[0]], others[hs], sigma[i]
        if r < 1e-9 or w.sum() < 1e-12 or len(q) < 2:
            continue
        kids = g.child[first[hs][:, None] + np.arange(len(q))]                                    # node by move
        used, top, w1 = np.flatnonzero(q > 1e-7), int(np.argmax(q)), w / w.sum()
        if len(used) > 1:
            m, v = m1[kids][:, used], var[kids][:, used]
            m = m - m.mean(1, keepdims=True)
            other += r * q[used].sum() * push(q[used] / q[used].sum(), (m * w1[:, None]).T @ m + np.diag(w1 @ v)) * np.sqrt(w.sum())
        for a in np.flatnonzero(q <= 1e-7):
            d = m1[kids[:, top]] - m1[kids[:, a]]
            gap, square = w1 @ d, w1 @ (d**2 + var[kids[:, top]] + var[kids[:, a]])
            if gap > 1e-9:
                price += r * 0.5646534 * square / gap * k / T * (1 - np.exp(-0.64 * (T * w.sum() / k * gap**2 / square) ** 0.95))
    return base[me] + price, np.hypot(base[1 - me] * k**0.25, other * np.sqrt(k / T))


def sizes(half, d):
    """Rows game, signals, own told and found, other's told and found, at the last look"""
    T, rows = R.LOOKS[-1], []
    for t in pd.read_csv(OUT / f"th53-games-{half}.csv").itertuples():
        g = D.base(int(t.id[1:]), int(t.seed))
        x, me = G.solve(g, inner=True), t.sees - 1
        error = lambda call, k: (lambda r: (r.best2 + t.value, r.best1 - t.value))(d[(d.id == t.id) & (d.call == call) & (d.signals == k) & (d.dial == 0) & (d.arm == "apart") & (d["T"] == T)].iloc[0])
        base = error("plain", 1)                                                                  # what player 1's play loses, what player 2's loses
        for k in (16, 64):
            f, (own, other) = error("sizes", k), told(g, x, me, base, k, T)
            rows.append((t.id, k, own, f[me], other, f[1 - me], base[me], base[1 - me]))
    return pd.DataFrame(rows, columns=["id", "signals", "own_told", "own_found", "other_told", "other_found", "own_base", "other_base"])


def ratio(d, call, signals=16, arm="lean", rivals=("apart", "joined")):
    """ln of an arm's error over the better rival's: game x dial x look"""
    e = d[(d.call == call) & (d.signals == signals)].pivot_table(index=["id", "dial", "T"], columns="arm", values="nash_conv")
    q = np.log(e[arm] / e[list(rivals)].min(axis=1)).unstack("T")
    return q.to_numpy().reshape(q.index.get_level_values(0).nunique(), -1, len(R.LOOKS)), sorted(set(q.index.get_level_values(1)))


def verdict(b, good, top, no):
    return "YES" if (b[:, 0] <= good).all() and (b[:, 2] < top).all() else "NO" if (b[:, 1] > no).any() or (b[:, 0] > no).any() else "undecided"


def lines(half):
    d = pd.read_csv(OUT / f"th53-found-{half}.csv.gz")
    own = d[d.id.isin(D.OWN)]
    d = d[~d.id.isin(D.OWN)]
    out = {}
    for call, name in (("today", "MAIN, today's call"), ("plain", "the same, plain call")):
        q, dials = ratio(d, call)
        b = np.array([band(q.mean(1)[:, l]) for l in range(len(R.LOOKS))])
        out[name] = verdict(b, 1.15, 1.25, 1.25)
        print(f"{name}: lean over the better of apart and joined, {len(q)} games, mean over the dial, at {R.LOOKS} traversals: {', '.join(map(show, b))}: {out[name]}")
    for call in ("today", "plain"):
        q, _ = ratio(d, call, rivals=("joined",))
        b = band(q[:, 0].mean(1))
        v = out[f"useless {call}"] = "YES" if b[2] < 1.3 else "NO" if b[1] > 1.3 else "undecided"
        print(f"useless signal, {call}: lean over joined, mean over the lengths: {show(b)}: {v}")
    s = sizes(half, d)
    miss = {(w, k): np.exp(np.median(abs(np.log(r[f"{w}_told"] / r[f"{w}_found"])))) for w in ("own", "other") for k, r in s.groupby("signals")}
    v = "YES" if max(miss.values()) <= 1.4 else "NO" if max(miss.values()) > 1.7 else "undecided"
    print(f"K1 by place, plain call, useless signals, {R.LOOKS[-1]} traversals: typical miss " + ", ".join(f"{w} error at {k}: {m:.2f}" for (w, k), m in miss.items()) + f": {v}")
    return d, own, s


def tables(d, own, s):
    print("\nTables. Geometric means over games of an arm's error over the better of apart and joined, (worst game); three numbers: the looks")
    for call in ("today", "plain"):
        for arm in ("lean", "apart", "joined", "apart+borrow"):
            if call == "plain" and arm == "apart+borrow":
                continue
            q, dials = ratio(d, call, arm=arm)
            print(f"  {call:6}{arm:13}" + "; ".join(f"dial {t:g}: " + " ".join(f"{np.exp(q[:, i, l].mean()):.2f} ({np.exp(q[:, i, l].max()):.1f})" for l in range(3)) for i, t in enumerate(dials)))
    print("  today, lean over the better of apart+borrow and joined, by look: " + ", ".join(show(band(ratio(d, "today", rivals=("apart+borrow", "joined"))[0].mean(1)[:, l])) for l in range(3)))
    for call in ("today", "plain"):
        print(f"  {call}, lean over the better one, all looks and dials, by kind: " + ", ".join(f"{n} {show(band(q))}" for n, q in kinds(d, call)))
        for k in (4, 64):
            q, dials = ratio(d, call, k)
            print(f"  {call}, {k} signals: " + "; ".join(f"dial {t:g}: " + ", ".join(show(band(q[:, i, l])) for l in range(3)) for i, t in enumerate(dials)))
        w = d[(d.call == call) & (d.signals == 16) & (d.arm == "lean")].groupby(["dial", "T"]).weight.mean().unstack()
        print(f"  {call}, mean weight on the own sums, dial by look:\n{w.round(2).to_string()}")
    print("  signals of their own: error of each arm at the three looks")
    for (i, call, arm), r in own.groupby(["id", "call", "arm"]):
        print(f"    {i:6}{call:6}{arm:13}" + " ".join(f"{v:.2e}" for v in r.sort_values("T").nash_conv))
    print("  K1: told over found and growth against no signal")
    for k, r in s.groupby("signals"):
        print(f"    {k} signals: " + "; ".join(f"{w} error: grew {np.exp(np.log(r[f'{w}_found'] / r[f'{w}_base']).mean()):.2f} times, told over found {np.exp(np.log(r[f'{w}_told'] / r[f'{w}_found']).mean()):.2f}" for w in ("own", "other"))
              + f"; the other's grew more in {((r.other_found / r.other_base) > (r.own_found / r.own_base)).sum()} of {len(r)}, the forecast names the one that grew more in {(((r.other_told / r.other_base) > (r.own_told / r.own_base)) == ((r.other_found / r.other_base) > (r.own_found / r.own_base))).sum()}")


def kinds(d, call):
    q, _ = ratio(d, call)
    t = [D.plan(j) for j in range(len(q))]
    a, one = np.array([x[0].startswith("cards") for x in t]), np.array([x[2] for x in t])
    m = q.mean((1, 2))
    return [("card tables", m[a]), ("trees", m[~a]), ("everywhere", m[~one]), ("one place", m[one])]


if __name__ == "__main__":
    tables(*lines(sys.argv[1]))
