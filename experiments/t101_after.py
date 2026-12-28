"""Topic 101, seen afterwards, no line. (1) How selective is each lever: rise of the good raises less that of the losing ones, both less few random's, by bet. (2) Over the four arms' 48 sets (bet, seed, arm): own losers' rise at pass 100 fitted by the winners' share of the weight and their share of the places. (3) The law's miss by arms that rise and arms that sink."""
import csv, json
from collections import defaultdict
import numpy as np
import b12_lib as L
R = defaultdict(dict); F = defaultdict(dict)
for f, D in (("t101", R), ("t101-forecast", F)):
    for r in csv.DictReader(open(f"../results/{f}.csv")): D[r["arm"], r["which"], int(r["t"])][r["bet"], int(r["seed"])] = float(r["rise"])
Z = json.load(open("F:/claude-hdd-scratch/rust_mc_cfr-lab/t101/sets.json")); B = sorted({k[0] for k in R["Loud", "losers", 100]}); show = lambda x: "%.2f (%.2f to %.2f)" % tuple(np.log(L.band(x))); by = lambda D, a, w, t: np.array([np.mean([D[a, w, t][b, s] for s in (1, 2)]) for b in B])
for a in ("FewHeavy", "ManyRandom", "Loud", "Pull", "PullNoShare"):
    print(a, "| good less losing raises, in ln chance, beyond few random's:", " | ".join(f"pass {t}: {show(by(R, a, 'winners', t) - by(R, a, 'losers', t) - by(R, 'FewRandom', 'winners', t) + by(R, 'FewRandom', 'losers', t))}" for t in (50, 100, 200)))
y, W, P, O = [], [], [], []
for a in ("FewHeavy", "FewRandom", "ManyLight", "ManyRandom"):
    for (b, s), v in R[a, "losers", 100].items(): z = Z[b.replace("_", "-")][str(s)]; y.append(v); W.append(z["share_of_weight"][a]); P.append(z["share_of_places"][a]); O.append(F[a, "losers", 100][b, s])
y, W, P, O = map(np.array, (y, W, P, O)); X = np.column_stack([np.ones(len(y)), W, P])
for name, cols in (("both", [0, 1, 2]), ("weight alone", [0, 1]), ("places alone", [0, 2])): c, *_ = np.linalg.lstsq(X[:, cols], y, rcond=None); print(f"fit by {name}:", np.round(c, 2).tolist(), "R2 %.2f" % (1 - ((y - X[:, cols] @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
print("forecast against seen over the 48 sets: correlation %.2f" % np.corrcoef(O, y)[0, 1], "| within few random alone: weight share against rise %.2f" % np.corrcoef(W[12:24], y[12:24])[0, 1])
m = lambda D, a, w: np.mean(list(D[a, w, 100].values())); K = [(a, "losers") for a in ("FewHeavy", "FewRandom", "ManyLight", "ManyRandom")] + [(a, "winners") for a in ("Loud", "Pull", "PullNoShare")]; miss = {k: m(F, *k) - m(R, *k) for k in K}
print("miss, foretold less seen:", {k[0]: round(v, 2) for k, v in miss.items()}, "| arms foretold to rise %.2f, to sink %.2f" % tuple(np.mean([abs(v) for k, v in miss.items() if (m(F, *k) > 0) == up]) for up in (True, False)))
