"""Topic 92, afterwards, no line: at lambda 0 a value learns from the result only at a seat's LAST own place on the way, elsewhere from its own later guess. For the hole's good moves: what does the credit come from, and where does the wrong part of the player's own guess sit?
    result: no own place follows | last: the next own place is always the last one (learned from results already) | mixed: an own place may follow the next one (learned at least partly from guesses)"""
import numpy as np, b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t92/"; R = {}
for b in ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"):
    g = L.Game(f"{H}../b12-f18/games/thin_{b}.json"); follows = np.zeros(g.n, bool); follows[g.before[g.before >= 0] // g.A] = True; i = np.arange(g.n)
    for a in ("S", "KS"):
        p = f"{H}{{}}/thin-{b}-{a}-s1"; t = np.load(p.format("truth") + ".npz"); q = np.where(g.ok, t["play"], 0); W, vis = g.worths(q); U = (W * q).sum(1); top = np.where(g.ok, W, -9).argmax(1); lead = W[i, top] - U; m = g.free & (lead > .08) & (q[i, top] < .005); w = np.where(m, vis * lead, 0)
        V = {"own": np.fromfile(p.format("own") + ".f64", "<f8").reshape(2, -1)[0], "on": np.fromfile(p.format("values") + "-on.f64", "<f8").reshape(2, -1)[1]}; c = g.chances(q); come = [x.prod(1) for x in c]; tot, kind, off = np.zeros(g.n * g.A + 1), np.zeros((3, g.n * g.A + 1)), {k: np.zeros((2, g.n * g.A + 1)) for k in V}
        for s in (0, 1):
            x = g.way[s]; later = np.cumprod(np.concatenate([np.ones((g.N, 1)), c[s][:, :0:-1]], 1), 1)[:, ::-1]
            for k in range(x.shape[1]):
                z = g.luck * come[1 - s] * later[:, k]; nx = x[:, k + 1] if k + 1 < x.shape[1] else np.full(g.N, g.n * g.A); at = np.minimum(nx // g.A, g.n - 1); has = nx < g.n * g.A; ty = np.where(~has, 0, np.where(follows[at], 2, 1)); tot += np.bincount(x[:, k], z, g.n * g.A + 1)
                for y in (0, 1, 2): kind[y] += np.bincount(x[:, k], z * (ty == y), g.n * g.A + 1)
                for n, v in V.items():
                    for y in (1, 2): off[n][y - 1] += np.bincount(x[:, k], z * (ty == y) * (v[at] - U[at]), g.n * g.A + 1)
        s = i * g.A + top; d = np.maximum(tot[s], 1e-300); R.setdefault(a, []).append(np.concatenate([[w.sum()], *[[(w * kind[y][s] / d).sum()] for y in (0, 1, 2)], *[[(vis * m * off[n][y][s] / d).sum()] for n in V for y in (0, 1)]]))
for a, r in R.items(): r = np.sum(r, 0); print(a, "of the good moves' credit: result %.2f, last places %.2f, places with own ones behind them %.2f" % tuple(r[1:4] / r[0]), "| wrong part after the good move, over its true lead: own guess, last %.2f, others %.2f; On, last %.2f, others %.2f" % tuple(r[4:] / r[0]))
