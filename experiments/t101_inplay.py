"""Topic 101, a check of the critic's point (seen afterwards): the shares of the winning places counted only over places in play. Own count.   python t101_inplay.py"""
import csv, itertools, json
from collections import defaultdict
import numpy as np
import b12_lib as L, t101_recount as T
R = {}
for r in csv.DictReader(open("../results/t101.csv")): R[r["arm"], r["which"], int(r["t"]), r["bet"], int(r["seed"])] = float(r["rise"])
S, y, A = defaultdict(list), [], []; hist = []
for a in T.FOUR:
    for b in T.BETS:
        for s in (1, 2):
            g = T.game(T.path_of(b, a, s)); _, x = L.plays(T.one(b), g); q = x["net", s, 300]; v = g.worths(q)[1] * 2000; r = g.ok[:, 2] & g.free; w = T.sets(b, s, g.n)[a] & r; p = q[:, 2]; row = lambda z: z[w].sum() / z[r].sum()
            for n, z in (("all", np.ones(g.n)), ("over 0.1", v >= .1), ("over 0.5", v >= .5), ("over 3", v >= 3), ("visits", v), ("push", v * p * (1 - p))): S[n].append(row(np.asarray(z, float)))
            y.append(R[a, "losers", 100, b, s]); A.append(a); hist += [[(v[r] < .1).sum(), ((v[r] >= .1) & (v[r] < 3)).sum(), (v[r] >= 3).sum()]] if a == "FewHeavy" else []
y, A = np.array(y), np.array(A); S = {k: np.array(v) for k, v in S.items()}; print("raise places by visits a pass (under 0.1, to 3, 3 or more), least to most over the 12:", np.min(hist, 0), np.max(hist, 0))
for a in T.FOUR: print(f"  {a:10s}", ", ".join(f"{k} {v[A == a].mean():.2f}" for k, v in S.items()), f"| rise {y[A == a].mean():+.2f}")
def fit(*k): X = np.column_stack([np.ones(len(y))] + [S[i] for i in k]); c = np.linalg.lstsq(X, y, rcond=None)[0]; return 1 - ((y - X @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum(), c
for k in S: print(f"  {k} alone explains {fit(k)[0]:.2f}")
for k in itertools.combinations(("over 0.1", "over 0.5", "visits", "push"), 2): f = fit(*k); print("  ", " + ".join(k), f"{f[0]:.2f}, slopes {np.round(f[1][1:], 2).tolist()}")
print("correlation of the shares: in play (0.1) with visits %.2f, with push %.2f" % (np.corrcoef(S["over 0.1"], S["visits"])[0, 1], np.corrcoef(S["over 0.1"], S["push"])[0, 1]))
for a in T.FOUR: print(f"  within {a}: rise with", ", ".join(f"{k} {np.corrcoef(S[k][A == a], y[A == a])[0, 1]:+.2f}" for k in ("over 0.1", "visits", "push")))
print("\nLoud against few random: the same places win, so the same number and visits; 9 times the push at the winners")
z = {k: np.array([R[a, "losers", 100, b, s] for b in T.BETS for s in (1, 2)]) for k, a in (("few random", "FewRandom"), ("loud", "Loud"), ("few heavy", "FewHeavy"), ("many random", "ManyRandom"))}; push = S["push"][A == "FewRandom"]; loud = 9 * push / (9 * push + 1 - push)
d = (z["loud"] - z["few random"]).reshape(-1, 2).mean(1); print("  share of the push %.2f -> %.2f, number in play %.2f in both | losers' rise %+.2f -> %+.2f, difference %.2f (%.2f to %.2f)" % (push.mean(), loud.mean(), S["over 0.1"][A == "FewRandom"].mean(), z["few random"].mean(), z["loud"].mean(), *np.log(L.band(d))))
Y = np.concatenate([y, z["loud"]]); N = np.concatenate([S["over 0.1"], S["over 0.1"][A == "FewRandom"]]); P = np.concatenate([S["push"], loud]); V = np.concatenate([S["visits"], S["visits"][A == "FewRandom"]])
for n, cols in (("number in play", [N]), ("push", [P]), ("visits", [V]), ("number + push", [N, P]), ("visits + push", [V, P])): X = np.column_stack([np.ones(len(Y)), *cols]); c = np.linalg.lstsq(X, Y, rcond=None)[0]; print(f"  over the five arms, {n}: {1 - ((Y - X @ c) ** 2).sum() / ((Y - Y.mean()) ** 2).sum():.2f}, slopes {np.round(c[1:], 2).tolist()}")
