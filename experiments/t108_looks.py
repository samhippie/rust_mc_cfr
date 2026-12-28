"""Topic 108, line 3 and the look-aheads (b16_lib.py), written before any of its runs was read.
    python t108_looks.py         topic 103's eight bets: P = t108's P-l60, S = t103's S-l60, foreign = follow-up F29's K60, always the OTHER seed
    python t108_looks.py count 1/2 (and 2/2, side by side)     the slow part first, kept in t108/read, nothing printed; `try` may stand behind both calls
    python t108_looks.py try     the six older bets, guessed credit; foreign = the other pull's player of the other seed; by exact worths the plan's numbers have to come out (S own x 1.34, exact x 1.00, foreign x 1.12)
Averaged weights, pass 1,000, exponents 0.6, 1, 1.3, 1.65 on the TARGET. Own: goes on as the changed target, with the target's learned values. Foreign: goes on as trained. Both leave their play for a lead over 0.08. A foreign attack is the total it wins; added = the total less what the attacker's plain play wins from the same target (topic 106). Topic 106 (28 December, 11:33): own learned values decide, exact worths stand beside them.
LINE 3: the own look-ahead's rise on S from 1 to 1.65 over the exact error's rise, each the plain mean of the two seeds, then logarithms over bets, 90% t-band: YES 1.15 or more and band over 1, NO 1.05 or less, else SIZE ONLY.
Everything beside it as ratios of sums over bets, 90% by drawing bets (4,000 draws): by learned values a foreign look-ahead may win nothing from a single bet (seen on the six older ones), and a ratio by bet has no meaning then. "Can't say" where the sum at exponent 1 isn't clearly over 0."""
import csv, json, os, pickle, sys
import numpy as np
import b12_lib as L, b16_lib as B
TRY = sys.argv[-1] == "try"; COUNT = [int(k) for k in sys.argv[2].split("/")] if sys.argv[1:2] == ["count"] else None; assert COUNT or sys.argv[1:] in ([], ["try"]); H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; X = (.6, 1., 1.3, 1.65); HOW = ("exact", "own", "foreign", "own, exact worths", "foreign, exact worths", "foreign, added", "foreign, added, exact")
BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2") if TRY else ("1_3", "2_3", "3_4", "2_5", "3_2", "2_1", "3_1", "4_1")
PART = dict(P="t88/parts/thin-%s-P-l0", S="b12-f18/parts/thin-%s-S-l0") if TRY else dict(P="t108/parts/thin-%s-P-l60", S="t103/parts/thin-%s-S-l60", K="b15-f29/parts/thin-%s-K60"); PULL = dict(P=.045, S=.1, K=.1); D, rows = {}, []
KEEP = H + "t108/read/looks-%s-%%d.pkl" % ("try" if TRY else "eight")
for b in BETS[COUNT[0] - 1::COUNT[1]] if COUNT else ():
    files = {json.load(open(H + w % b + ".json"))["file"] for w in PART.values()}; assert len(files) == 1; f = files.pop(); g, x, who = L.Game(f), B.inputs(f), {}
    for a, w in PART.items():
        o, kept = L.plays(H + w % b, g); assert o["alpha"] == PULL[a] and (TRY or o["brake"] == (4 if a == "K" else 0)); who[a] = B.mind(g, x, H + w % b, 1000); assert all(abs(who[a][r][0] - kept["avg", r + 1, 1000]).max() < 2e-5 for r in (0, 1)), (b, a)
    for a in "PS":
        r = []
        for z in (0, 1):
            q, V = who[a][z]; F, FV = who[("S" if a == "P" else "P") if TRY else "K"][1 - z]
            r.append([[g.loss(t)[0], B.attack(g, t, V, t), f1, B.attack(g, t, None, t), f2, f1 - f0, f2 - f0] for t, f0, f1, f2 in ((t, B.wins(g, F, t), B.attack(g, F, FV, t), B.attack(g, F, None, t)) for t in (B.raised(q, g.ok, e) for e in X))])
            rows += [dict(bet=b, arm=a, seed=z + 1, exponent=e, **dict(zip(HOW, r[-1][k]))) for k, e in enumerate(X)]
        D[a, b] = np.mean(r, 0)
if COUNT: os.makedirs(H + "t108/read", exist_ok=True); pickle.dump((D, rows), open(KEEP % COUNT[0], "wb")); sys.exit()
for k in (1, 2): e = pickle.load(open(KEEP % k, "rb")); D |= e[0]; rows += e[1]
rows.sort(key=lambda r: BETS.index(r["bet"])); assert len(rows) == len(BETS) * 2 * 2 * len(X); draw = np.random.default_rng(108).integers(0, len(BETS), (4000, len(BETS)))
def over(M, k, i, l=1, j=0):
    """(what look-ahead i wins at exponent k over what it wins at l) over the same of j"""
    f = lambda d: M[d][..., k, i].sum(-1) / M[d][..., l, i].sum(-1) / (M[d][..., k, j].sum(-1) / M[d][..., l, j].sum(-1)); low = np.quantile(M[draw][..., l, i].sum(-1), .05)
    return "can't say" if low <= 0 else "%.2f (%.2f to %.2f)" % (f(np.arange(len(M))), *np.quantile(f(draw), (.05, .95)))
print("wins by exponent, sums over bets, share of the value at 1 (and at 1: mean a game, share of the payoff range)")
for a in "PS":
    M = np.array([D[a, b] for b in BETS]); s = M.sum(0)
    for i, h in enumerate(HOW): print(f"  {a} {h:22s}", " ".join("%.2f" % v for v in s[:, i] / s[1, i]), f"({s[1, i] / len(BETS):.4f}, {s[1, i] / s[1, 0]:.2f} of the error)", "" if i == 0 else f"| its change over the exact one, at 0.6, 1.3, 1.65: {', '.join(over(M, k, i) for k in (0, 2, 3))}")
M = np.array([D["S", b] for b in BETS]); v = M[:, 3, 1] / M[:, 1, 1] / (M[:, 3, 0] / M[:, 1, 0]); ok = (v > 0).all() and (M[:, 1, 1] > 0).all(); m = L.band(np.log(v)) if ok else None
print("\nLINE 3:", ("YES" if m[0] >= 1.15 and m[1] > 1 else "NO" if m[0] <= 1.05 else "SIZE ONLY") + f" {L.text(m)} = {m[0]:.4f}, spread between bets {np.log(v).std(ddof=1):.2f}" if ok else "NO WORD, a win isn't positive; by sums " + over(M, 3, 1), "| by bet", " ".join("%.2f" % k for k in v), "| by sums", over(M, 3, 1), "| wins at 1 by bet", " ".join("%.4f" % k for k in M[:, 1, 1]))
P = np.array([D["P", b] for b in BETS]); Z = np.concatenate([P, M], 1)
for k, n in ((1, "as trained"), (2, "both at 1.3")): print(f"S over P, {n}, over the exact ratio {M[:, k, 0].sum() / P[:, k, 0].sum():.2f}:", ", ".join(f"{h} {over(Z, 4 + k, i, k)}" for i, h in enumerate(HOW) if i))
if not TRY:
    with open("../results/t108-looks.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
