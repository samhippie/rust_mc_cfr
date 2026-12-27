"""Batch 12, the coordinator's measures, written before any run of the batch. Written from the learner's file format, not from the analysis session's or its critic's scripts; checked against their stored numbers in t87_recount.py `try`.
An end of the game has, for each seat, the list of its own moves on the way (`own`, slot = place x moves + move), the chance's part (`chance`) and what seat 1 gets (`value`, range 2)."""
import json
import numpy as np
T95 = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015, 7: 1.943, 8: 1.895, 9: 1.860, 10: 1.833, 11: 1.812, 12: 1.796}


class Game:
    def __init__(s, path):
        j = json.loads(open(path, encoding="utf-8").read()); s.name = j["game"]; s.n, s.A = len(j["player"]), j["actions"]; s.seat = np.array(j["player"]); s.pay = np.array(j["value"], float); s.pay *= 2 / (s.pay.max() - s.pay.min()); s.luck = np.array(j["chance"], float); s.N = len(s.pay)
        s.ok = np.zeros((s.n, s.A), bool); s.ok[np.repeat(np.arange(s.n), [len(l) for l in j["legal"]]), np.concatenate(j["legal"])] = True; s.free = s.ok.sum(1) > 1; s.before = np.full(s.n, -1); s.step = np.zeros(s.n, int); s.way = []
        for p in (0, 1):
            most = max(len(o[p]) for o in j["own"]); w = np.full((s.N, most), s.n * s.A)                           # the slot past the last one stands for "no move" and has chance 1
            for e, o in enumerate(j["own"]): w[e, :len(o[p])] = o[p]
            for k in range(most): on = w[:, k] < s.n * s.A; at = w[on, k] // s.A; s.step[at] = k; s.before[at] = w[on, k - 1] if k else -1
            s.way.append(w)

    def chances(s, q): x = np.append(np.where(s.ok, q, 0).ravel(), 1.); return [x[w] for w in s.way]

    def worths(s, q):
        """worth of every move if both go on by q (payoffs of range 2), and how often a game of q comes by a place"""
        c = s.chances(q); come = [x.prod(1) for x in c]; num, den, vis = np.zeros(s.n * s.A + 1), np.zeros(s.n * s.A + 1), np.zeros(s.n)
        for p in (0, 1):
            other = s.luck * come[1 - p]; later = np.cumprod(np.concatenate([np.ones((s.N, 1)), c[p][:, :0:-1]], 1), 1)[:, ::-1]                      # chance of the seat's own moves after move k
            for k in range(s.way[p].shape[1]): w = other * later[:, k]; num += np.bincount(s.way[p][:, k], w * s.pay * (1 - 2 * p), s.n * s.A + 1); den += np.bincount(s.way[p][:, k], w, s.n * s.A + 1); on = s.way[p][:, k] < s.n * s.A; vis += np.bincount(s.way[p][on, k] // s.A, (s.luck * come[0] * come[1])[on], s.n)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)[:-1].reshape(s.n, s.A), vis

    def loss(s, q):
        """-> the error (both seats, share of the payoff range); by place: chance of the best move, and what is given away there, added up along the perfect answer's way (A) and along the player's own way (B)"""
        q = np.where(s.ok, q, 0); c = s.chances(q); come = [x.prod(1) for x in c]; root, whole = s.n * s.A, 0.; chance, A, B = np.zeros(s.n), np.zeros(s.n), np.zeros(s.n)
        for p in (0, 1):
            left = (s.way[p] < root).sum(1); last = np.where(left > 0, s.way[p][np.arange(s.N), np.maximum(left - 1, 0)], root); w = s.luck * come[1 - p] * s.pay * (1 - 2 * p) / 2; top, own = np.bincount(last, w, root + 1), np.bincount(last, w, root + 1); mine = np.flatnonzero(s.seat == p); order = [mine[s.step[mine] == k] for k in range(s.way[p].shape[1])]
            for at in reversed(order):
                up = np.where(s.before[at] < 0, root, s.before[at]); t = top[:-1].reshape(s.n, s.A)[at]; o = own[:-1].reshape(s.n, s.A)[at]; np.add.at(top, up, np.where(s.ok[at], t, -np.inf).max(1)); np.add.at(own, up, (q[at] * o).sum(1))
            whole += top[-1] - own[-1]; perfect, played = np.zeros(root + 1), np.zeros(root + 1); perfect[-1] = played[-1] = 1
            for at in order:
                up = np.where(s.before[at] < 0, root, s.before[at]); t = np.where(s.ok[at], top[:-1].reshape(s.n, s.A)[at], -np.inf); o = own[:-1].reshape(s.n, s.A)[at]; b = t.argmax(1); i = np.arange(len(at)); chance[at] = q[at, b]
                A[at] = perfect[up] * (o[i, b] - (q[at] * o).sum(1)); B[at] = played[up] * (t[i, b] - (q[at] * np.where(s.ok[at], t, 0)).sum(1)); perfect[at * s.A + b] = perfect[up]; played[(at[:, None] * s.A + np.arange(s.A)).ravel()] = (played[up][:, None] * q[at]).ravel()
        assert abs(A.sum() - whole) < 1e-9 and abs(B.sum() - whole) < 1e-9; return whole, chance, A, B

    def parts(s, q):
        """the error's parts by the chance of the best move: under 0.1%, to 0.5%, to 10%, more; both ways"""
        whole, c, A, B = s.loss(q); k = np.digitize(c, (1e-3, 5e-3, .1)); return whole, np.bincount(k, A, 4), np.bincount(k, B, 4)


def follow(g, plays, starts, ahead=100):
    """moves played 10 to 50% at a start against the place's most played one, weighed by visits. -> pace (log odds moved in `ahead` passes per unit of worth), whether the ask stands, the rest of the movement; pull x pace = share of the ask"""
    s = np.zeros(6)
    for t in starts:
        x, y = plays[t], plays[t + ahead]; (w, v), (w2, _) = g.worths(x), g.worths(y); top = x.argmax(1); at, a = np.nonzero(g.ok & g.free[:, None] & (x >= .1) & (x <= .5) & (np.arange(g.A) != top[:, None])); b = top[at]; odds = lambda z: np.log(np.maximum(z[at, a], 1e-12)) - np.log(np.maximum(z[at, b], 1e-12))
        ask, later, move, h = w[at, a] - w[at, b], w2[at, a] - w2[at, b], odds(y) - odds(x), v[at]; s += [h @ ask ** 2, h @ (ask * move), h @ (ask * later), h @ move ** 2, h.sum(), len(at)]
    return dict(pace=s[1] / s[0], stands=s[2] / s[0], other=(max(s[3] - s[1] ** 2 / s[0], 0) / s[4]) ** .5, moves=s[5] / len(starts))


def band(x):
    x = np.asarray(x, float); h = T95[len(x)] * x.std(ddof=1) / len(x) ** .5; return np.exp([x.mean(), x.mean() - h, x.mean() + h])


def text(m): return f"{m[0]:.3f} ({m[1]:.2f} to {m[2]:.2f})"


def plays(stem, g):
    """STEM.json and STEM.f64 -> settings, {(who, seed, pass): policy}"""
    j = json.loads(open(f"{stem}.json").read()); x = np.memmap(f"{stem}.f64", "<f8", "r").reshape(len(j["index"]), g.n, g.A); return j["settings"], {tuple(k): np.where(g.ok, x[i], 0) for i, k in enumerate(j["index"])}
