"""Topic 96, looked at after the reading, no line: is the rise of All, by which everything is divided, a pace or a ceiling? The settled answer of one hold (reference = play at the turn with the arm's even share, exact worths at the turn's play, pull 0.1) beside the kept rises; and own tries over spillover, which doesn't need All.   python t96_after.py"""
import contextlib, io, sys
import numpy as np
sys.argv = ["x"]; d = {"__name__": "x"}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(open("t96_recount.py", encoding="utf-8").read(), "t96_recount.py", "exec"), d)
L, H, F, BETS, num, game, R = (d[k] for k in ("L", "H", "FEE", "BETS", "num", "game", "R")); S = []
for b in BETS:
    g, sc = game(b, "all"), game(b, "scattered"); r = np.flatnonzero(g.ok[:, 2] & g.free); o = np.where(g.ok[r, 1], 1, 0); B = b.replace("_", "-"); ten = np.array([num(f"t96 {B} {i}") % 10 == 0 for i in r]); row = []
    for one, share in (("One", .05), ("One-0", 0.)):
        _, x = L.plays(f"{H}parts/thin-{b}-{F}-{one}", g); z = []
        for s in (1, 2):
            q = x["net", s, 300]; W, v = g.worths(q); W2, _ = sc.worths(q); lead, l2 = W[r, 2] - W[r, o], W2[r, 2] - W2[r, o]; c = ten & (np.minimum(lead, l2) >= .04) & (2000 * v[r] >= .5) & (q[r, 2] < .02); p = q[r, 2]; rho = (1 - share) * p + share / 2; u = np.log(rho / (1 - rho)) + lead / .1; z.append((np.log(1 / (1 + np.exp(-u))) - np.log(p))[c])
        row.append(np.concatenate(z).mean())
    S.append(row)
S = np.array(S); A = lambda a, t, k=0: np.array([R[b, a, t][k] for b in BETS])
print("settled answer of the first hold, mean rise: share 5%% %.2f (by bet %s), kept All at 50 %.2f, at 100 %.2f | share 0 %.2f, kept All-0 at 50 %.2f, at 100 %.2f" % (S[:, 0].mean(), S[:, 0].round(2), A("All", 50).mean(), A("All", 100).mean(), S[:, 1].mean(), A("All-0", 50).mean(), A("All-0", 100).mean()))
print("All over the settled answer by bet, pass 50", (A("All", 50) / S[:, 0]).round(2), "pass 100", (A("All", 100) / S[:, 0]).round(2))
for a in ("Tries", "Tries-20"):
    for t in (50, 100, 200, 300): w, n = A(a, t, 1) - A("Scattered", t, 1), A(a, t, 2) - A("Scattered", t, 2); m, h = d["band"](w - n)[0], d["band"](n); print(f"{a:8s} pass {t}: rise in ln chance, own tries {m:.3f} ({d['band'](w - n)[1]:.2f} to {d['band'](w - n)[2]:.2f}), spillover {h[0]:.3f} ({h[1]:.2f} to {h[2]:.2f}), own over spillover {m / h[0]:.1f} | bets where own is the larger {(w - n > n).sum()} of 6")
print("foretold, own over spillover: 0.05 to 0.06 at any dose")
