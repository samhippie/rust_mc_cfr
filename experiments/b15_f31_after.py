"""Follow-up F31, seen afterwards (no line): poker and dice among the seven told apart; how many moves share the even share; how far down the moves are through which a best answer wins the hidden part. Own count, b15_f31_recount.py's stored rows and plays.   python b15_f31_after.py"""
import csv, json
from collections import defaultdict
import numpy as np
import b12_lib as L
src = open("b15_f31_recount.py", encoding="utf-8").read().split("E, rows = {}, []")[0].split('"""', 2)[2]; exec(src)
E = {(r["game"], r["arm"], r["who"], int(r["seed"]), int(r["t"])): (float(r["error"]), float(r["hidden"])) for r in csv.DictReader(open("../results/b15-f31.csv"))}
def cell(n, a): w, T, sd = HOW[KIND[n]]; return np.array([np.mean([E[LABEL(n), a, w, s, t][0] for t in T]) for s in sd])
def bnd(x): x = np.asarray(x); h = {2: 2.92, 3: 2.353, 5: 2.015}[len(x) - 1] * x.std(ddof=1) / len(x) ** .5; return "%.2f (%.2f to %.2f)" % tuple(np.exp([x.mean(), x.mean() - h, x.mean() + h]))
G = dict(poker=SEVEN[:4], dice=SEVEN[4:], thin=list(THIN))
for k, N in G.items(): print(k, "|", ", ".join(f"{a}/{r} {bnd([np.log(cell(n, a) / cell(n, r)).mean() for n in N])}" for a, r in ("AS", "BP", "BS", "SP", "AP")), "| runs over 3 times S's error:", {a: sum(int((cell(n, a) / gm(cell(n, "S")) > 3).sum()) for n in N) for a in "SPAB"}, "of", 2 * len(N))
print("\nmoves a place with a choice, by visits; even part of one move in the reference at 5% and 20%; chance of the moves (under 0.1%) by which a best answer's gain is hidden: clear leads at places on the player's own way")
for k, N in G.items():
    for n in N if k != "thin" else N[:1]:
        stem, path = where(n, "B"); g = L.Game(path); _, x = L.plays(stem, g); w, T, sd = HOW[KIND[n]]; out = []
        for a in "SPB":
            stem = where(n, a)[0]; _, y = L.plays(stem, g)
            for s in sd:
                q = np.where(g.ok, y[w, s, 1000], 0); W, v = g.worths(q); i = np.arange(g.n); top = np.where(g.ok, W, -9).argmax(1); lead = W[i, top] - (W * q).sum(1); m = g.free & (q[i, top] < 1e-3) & (lead > .04) & (v > 0); out.append(f"{a}{s}: {int(m.sum())} places, loss {(v * lead)[m].sum() / 2:.4f}")
        m = g.ok.sum(1)[g.free]; print(f"  {k} {LABEL(n)}: moves {m.mean():.1f} (most {m.max()}), 5% -> {.05 / m.mean():.3f}, 20% -> {.2 / m.mean():.3f} | {'; '.join(out)}")
