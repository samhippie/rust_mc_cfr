"""Topic 65, step 2, counted again by the coordinator with own code (weighted ridge through its dual-free normal equations in doubles, own selection and interval). The same reading, no other. Opens the ML session's file for reading only.
    python experiments/t65_own_bot.py"""
import t65_core as C
import numpy as np
z = np.load("D:/claud-ssd-scratch/randbats9/learn/tmp/switch.npz"); iu = np.triu_indices(39, 1)
with C.job(C.T65, "own recount, bot"), C.turn(C.T65, 40):
    for arm, name in ((0, "own first choice"), (1, "best matchup")):
        k = np.flatnonzero((z["kind"] == 0) & (z["arm"] == arm) & z["same_row"] & (z["reason_a"] != 4) & (z["reason_b"] != 4)); X = np.hstack([z["figures"][k].astype(float), np.log10(np.clip(z["p_switch"][k].astype(float), 1e-20, None))[:, None], z["value"][k].astype(float)[:, None]])
        g = z["result_b"][k].astype(float) - z["result_a"][k].astype(float); w = z["weight"][k].astype(float); b = z["battle"][k]; half = b >= 7000; r = []
        for tr, te in ((~half, half), (half, ~half)):
            v = w[tr] / w[tr].sum(); c = v @ X[tr]; d = np.sqrt(v @ (X[tr] - c) ** 2 / (1 - (v ** 2).sum()))
            def big(Q): Q = np.clip((Q - c) / (d + 1e-9), -4, 4); return np.hstack([np.ones((len(Q), 1)), Q, Q ** 2, Q[:, iu[0]] * Q[:, iu[1]]])
            M = big(X[tr]); u = w[tr] / w[tr].mean(); P = np.full(M.shape[1], 300.0); P[0] = 0; beta = np.linalg.solve((M * u[:, None]).T @ M + np.diag(P), M.T @ (u * g[tr])); f = big(X[te]) @ beta; o = np.argsort(-f); n = np.searchsorted(np.cumsum(w[te][o]), .1 * w[te].sum(), "right"); i = np.flatnonzero(te)[o[:n]]
            m = -(w[i] @ g[i]) / w[i].sum(); G = {}
            for q in i: G[b[q]] = G.get(b[q], 0) + w[q] * (-g[q] - m)
            e = np.array(list(G.values())); r.append((m, 1.96 * np.sqrt((e ** 2).sum() * len(e) / (len(e) - 1)) / w[i].sum(), n))
        rest = -(w @ g) / w.sum(); print(f"{name}: {np.mean([x[0] for x in r]):.4f} ± {np.hypot(r[0][1], r[1][1]) / 2:.4f}; ways", [(round(a, 4), round(h, 4), n) for a, h, n in r], f"| all forced switches lose {rest:.4f}, {len(k)} pairs")
