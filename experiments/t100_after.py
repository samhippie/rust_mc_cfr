"""Topic 100, seen afterwards, no line: one round of lessons (V1) brings the guesses nearly as near as four (V75) and lowers the error far less. Is what the CREDIT shows different? By arm, at every pass whose weights are stored: the guesses' distance by level (as in the reading) and
after taking off each player's mean error by seat and step (a shift common to all moves of a choice changes no credit); the credit's error at moves of 10 to 50%, and how much of the clear leads it shows (b13_lib.sight). The credit is the arm's own rule on its own play: guesses at lambda 0.75, for X and XV exact worths.
    python t100_after.py"""
import json, sys, zipfile
import numpy as np
import b12_lib as L, b13_lib as M
sys.argv = ["t100_recount.py"]; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import t100_recount as T
gm, OLD, FRESH, BETS, ARMS = T.gm, T.OLD, T.FRESH, T.BETS, T.ARMS; R = {}; have = None
for b in BETS:
    path = f"{T.D}{'t94' if b in OLD else 't100'}/games/T_{b}.json"; g = L.Game(path); X = np.array(json.load(open(path))["inputs"], float); f = np.flatnonzero([u >= 0 and g.free[u // g.A] for u in g.before]); real = g.free
    for a in ARMS:
        z = T.stem(b, a); at = M._Read(zipfile.ZipFile(z + ".pt")).load()["at"]
        for t in (100, 200, 300):
            if t not in at and str(t) not in at: continue
            w = M.weights(z, t)
            for r, s in enumerate((1, 2)):
                q, V = M.net(g, X, w, r); W, vis = g.worths(q); true = (W * q).sum(1); e = V - true; k = g.seat * 100 + g.step; m = np.bincount(k[f], vis[f] * e[f], 300) / np.maximum(np.bincount(k[f], vis[f], 300), 1e-300); lev = (vis[f] @ e[f] ** 2 / vis[f].sum()) ** .5; rest = (vis[f] @ (e[f] - m[k[f]]) ** 2 / vis[f].sum()) ** .5
                C = W if a in ("X", "XV") else M.credit(g, q, V, .75); part, off = M.sight(g, q, C); R[a, b, s, t] = lev, rest, off, *part[0], *part[1]
times = sorted({k[3] for k in R if all((a, b, s, k[3]) in R for a in ARMS for b in BETS for s in (1, 2))}); print("passes with weights in every part:", times)
for t in times:
    print(f"\npass {t}: guesses off by level, and beyond the common shift | credit off at moves of 10 to 50% | shown of the clear leads, all and best move under 0.5% (their size)")
    for a in ARMS: v = np.array([[R[a, b, s, t] for s in (1, 2)] for b in BETS]); print(f"  {a:4s} {gm(v[..., 0]):.4f} {gm(v[..., 1]):.4f} | {(v[..., 2] ** 2).mean() ** .5:.4f} | {v[..., 4].sum() / v[..., 3].sum():.2f} {v[..., 6].sum() / v[..., 5].sum():.2f} ({v[..., 3].mean():.4f}, {v[..., 5].mean():.4f})")
    for a, r in (("V75", "L75"), ("V1", "L75"), ("V1", "V75")):
        d = [L.text(L.band(np.array([np.mean([np.log(R[a, b, s, t][i] / R[r, b, s, t][i]) for s in (1, 2)]) for b in BETS]))) for i in (0, 1, 2)]; print(f"     {a} over {r}: level {d[0]}, beyond the shift {d[1]}, credit off {d[2]}")
v = np.array([[T.ratio(a, "L75").mean(1)[i], np.mean([np.log(R[a, b, s, 300][2] / R["L75", b, s, 300][2]) for s in (1, 2)])] for a in ("V75", "V1", "R75") for i, b in enumerate(BETS)]); print("\nover bets and the three arms with guesses: error over L75's against the credit's error over L75's at pass 300, correlation %.2f" % np.corrcoef(v.T)[0, 1])
