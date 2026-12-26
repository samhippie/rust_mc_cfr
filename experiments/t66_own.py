"""Topic 66, counted again by the coordinator: errors from the raw files, own correlations (regression by QR, own redrawing), the critic's kind of measure beside it, and the traits of 16 games by a plain walk through the tree, node by node.
    python experiments/t66_own.py"""
import t65_core as C
import numpy as np, pandas as pd
import t66_traits as T
def frame():
    x = pd.read_csv(T.NEW); a = pd.read_csv(C.RESULTS / "t34-short.csv.gz"); b = pd.read_csv(C.RESULTS / "t35-new.csv.gz"); e = pd.concat([a, b]); e = e[e.config.str.startswith("dcfr:2:0.5:1 ") & e.config.str.contains("os:0.6+even:all/predict", regex=False) & e.config.str.endswith("1000/hold:10") & (e.budget == 10**7)]
    print("configurations taken:", e.config.unique(), "| budgets left:", e.budget.unique()); e = e.merge(x[["game", "range"]], on="game"); y = np.log(e.nash_conv / e["range"]).groupby(e.game).mean(); x["y"] = x.game.map(y); assert x.y.notna().all() and len(x) == 223
    x["family"] = x.game.str.replace(r"[:+].*", "", regex=True); x["base"] = x.game.str.replace(r"\+.*", "", regex=True); return x
def partial(d, t, less, kind="ranks"):
    r = lambda s: s.rank().values / len(d) if kind == "ranks" else np.log(np.maximum(s.astype(float), 1e-9)).values
    z = r(d.nodes); z = z - z.mean(); cols = []
    for f, n in (("signal", 3), ("leduc", 3), ("duel", 3), ("liars-dice", 1)):
        i = (d.family == f).values.astype(float); cols += [i * z ** k for k in range(n + 1)] if i.any() else []
    y = d.y.rank().values if kind == "ranks" else d.y.values; Q = np.linalg.qr(np.column_stack(cols + [r(d[l]) for l in less]))[0]; u, v = r(d[t]), y; u, v = u - Q @ (Q.T @ u), v - Q @ (Q.T @ v)
    return np.corrcoef(u, v)[0, 1] if kind == "ranks" else pd.Series(u).corr(pd.Series(v), method="spearman")
def walk(name):
    t = T.tree_of(name); s, _ = t.cfr(100); n = t.n; pr = np.zeros(n); r = [np.zeros(n), np.zeros(n)]; r[0][0] = r[1][0] = 1.0; m = [np.zeros(n) for _ in range(2)]
    for h in range(n):
        for e in range(t.first[h], t.first[h] + t.nedges[h]):
            c, k = t.echild[e], t.kind[h]; p = t.cprob[e] if k == 1 else s[t.off[t.infoset[h]] + e - t.first[h]]
            pr[c] = p; r[0][c] = r[0][h] * (1 if k == 2 else p); r[1][c] = r[1][h] * (1 if k == 3 else p)
    for h in range(n - 1, -1, -1):
        if t.nedges[h] == 0: m[0][h] = t.value[h] / t.range; m[1][h] = m[0][h] ** 2
        else:
            for j in (0, 1): m[j][h] = sum(pr[t.echild[e]] * m[j][t.echild[e]] for e in range(t.first[h], t.first[h] + t.nedges[h]))
    I = {}
    for h in range(n):
        if t.kind[h] >= 2: I.setdefault(t.infoset[h], []).append(h)
    S = K = 0.0
    for i, H in I.items():
        A = t.nedges[H[0]]; w = np.array([r[t.kind[H[0]] - 2][h] for h in H])
        if A < 2 or w.sum() <= 1e-15: continue
        var = [max(0, sum(x * m[1][t.echild[t.first[h] + a]] for x, h in zip(w, H)) / w.sum() - (sum(x * m[0][t.echild[t.first[h] + a]] for x, h in zip(w, H)) / w.sum()) ** 2) for a in range(A)]
        S += np.sqrt(w.sum() * np.mean(var)); K += np.sqrt(w.sum())
    return S, K
with C.job(C.T66, "own recount"):
    with C.turn(C.T66, 120):
        d = frame(); P1, P2 = ("infosets", "G"), ("infosets", "G", "K"); rng = np.random.default_rng(662); print("ranks: P1 %.4f, P2 %.4f" % (partial(d, "K", P1), partial(d, "S", P2)), "| logs, then Spearman: P1 %.3f, P2 %.3f" % (partial(d, "K", P1, "logs"), partial(d, "S", P2, "logs")))
        groups = {f: [g for _, g in x.groupby("base")] for f, x in d.groupby("family")}; B = []
        for _ in range(600):
            z = pd.concat([g[i] for g in groups.values() for i in rng.integers(0, len(g), len(g))]); B.append((partial(z, "K", P1), partial(z, "S", P2)))
        print("bands", np.quantile(B, [.05, .95], 0).round(2).T.tolist(), "P1 holds in %.0f%%, P2 in %.0f%%; bases %d" % (100 * np.mean([b[0] >= .3 for b in B]), 100 * np.mean([b[1] >= .2 for b in B]), sum(map(len, groups.values()))))
        for f, x in d.groupby("family"): print(f, len(x), "P1 %.2f P2 %.2f" % (partial(x, "K", P1), partial(x, "S", P2)), end=" | ")
        s = d.sample(223, random_state=4); small = pd.concat([x[x.nodes < 6000].head(4) for _, x in s.groupby("family")]); worst = 0
        for q in small.itertuples(): S, K = walk(q.game); worst = max(worst, abs(S / q.S - 1), abs(K / q.K - 1))
        print("\ntraits by the walk,", len(small), "games of", dict(small.family.value_counts()), "nodes", small.nodes.min(), "to", small.nodes.max(), ": largest relative difference %.1e" % worst)
