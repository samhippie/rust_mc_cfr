"""Topic 105, looked at after its lines were read, no line. Reads results/t105-looks.csv only (averaged weights, pass 1,000).
1. Strength: what U's plain play (the other seed) wins from each arm's player, points a game as share of the payoff range, 90% t-band over bets; a minus: U loses. The same against a U of the other seed is 0 on average by construction.
2. How often an attack names the truly safer one of an arm's player and U's, true gap 10% or more, all four pairs of seeds: the target's own attack by learned values and by exact worths, and the foreign one (U's other seed) likewise; pairs inside a bet first, then over bets."""
import csv
import numpy as np
import b12_lib as L
R = {(r["bet"], r["arm"], int(r["seed"])): [float(v) for v in list(r.values())[3:]] for r in csv.DictReader(open("../results/t105-looks.csv"))}; BETS = list(dict.fromkeys(b for b, _, _ in R)); ARMS = ("B", "L25", "L5", "O")
print("U's plain play wins from the arm, share of the payoff range x 1,000 (and of U's error)")
u = np.mean([R[b, "U", s][0] for b in BETS for s in (1, 2)])
for a in ARMS: v = np.array([np.mean([R[b, a, s][2] - R[b, a, s][5] for s in (1, 2)]) for b in BETS]); m, lo, hi = (v.mean() + k * 1.833 * v.std(ddof=1) / len(v) ** .5 for k in (0, -1, 1)); print(f"   {a:3s} {m * 1000:+.2f} ({lo * 1000:+.2f} to {hi * 1000:+.2f}), {m / u:+.3f} | by bet", " ".join("%+.2f" % (x * 1000) for x in v))
print("wrong word, mean inside each bet, then over bets (90% t-band)")
for a in ARMS + ("all four",):
    out = []
    for i, h in ((1, "own, learned"), (3, "own, exact worths"), (2, "foreign, learned"), (4, "foreign, exact worths"), (6, "foreign, added, exact worths")):
        z = []
        for b in BETS:
            w = [float((R[b, k, r][i] < R[b, "U", s][i]) != (R[b, k, r][0] < R[b, "U", s][0])) for k in (ARMS if a == "all four" else (a,)) for r in (1, 2) for s in (1, 2) if min(R[b, k, r][0], R[b, "U", s][0]) / max(R[b, k, r][0], R[b, "U", s][0]) <= .9]
            if w: z.append(np.mean(w))
        z = np.array(z); out.append(f"{h} {z.mean():.2f} ({z.mean() - L.T95[len(z)] * z.std(ddof=1) / len(z) ** .5:.2f} to {z.mean() + L.T95[len(z)] * z.std(ddof=1) / len(z) ** .5:.2f})" if len(z) in L.T95 else f"{h} {z.mean():.2f}")
    print(f"   {a}: " + ", ".join(out), f"| {len(z)} bets")
