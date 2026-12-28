"""Topic 108, "Train with a strong pull, play sharper": the coordinator's reading of the exact errors, by the plan and amendment 1, written before any run (own count: b12_lib; nothing from the drafts' scripts).
    python t108_recount.py         topic 103's eight thin bets, lambda 0.6: P = t108's new parts (pull 0.045), S = t103's stored ones (pull 0.1)
    python t108_recount.py count 1/2 (and 2/2, side by side)     the slow part first: errors of half of the bets, kept in t108/read, nothing printed; `try` may stand behind both calls
    python t108_recount.py try     the six older bets, guessed credit: the plan's table has to come out (P 1.12 1.03 1.00 1.00 1.01 1.03, lowest at 1.1; S 0.97 0.79 0.73 0.70 0.70 0.73, lowest at 1.3)
Play: averaged weights after passes 960, 980 and 1,000, every chance raised to the exponent and scaled to a sum of 1, lawful moves only. ERROR: what a perfect opponent wins (both seats, share of the payoff range), exact. Plain mean over passes, geometric over the two seeds, then logarithms over bets; 90% t-bands.
LINE 1, S's lowest over P's lowest, each at the exponent where its own mean curve is lowest: YES 0.80 or less and band under 1, NO 0.95 or more.   LINE 2, S at 1.5 over S at 1: YES 1.05 or less and band's end at most 1.10, NO 1.10 or more.   MIDDLE EVENNESS: YES if P's lowest is at 0.9 or less and S's at 1.1 or more, NO if P's is at 1.0 or more.   Else SIZE ONLY.
Beside them, no line: each bet's own lowest, latest weights, passes 300 to 500, evenness, single seeds, S's match against P. Line 3 and the look-aheads wait for topic 106."""
import csv, json, os, pickle, sys
import numpy as np
import b12_lib as L
TRY = sys.argv[-1] == "try"; COUNT = [int(k) for k in sys.argv[2].split("/")] if sys.argv[1:2] == ["count"] else None; assert COUNT or sys.argv[1:] in ([], ["try"]); H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; X = np.round(np.arange(.6, 1.75, .1), 1); at = lambda e: int(np.argmin(abs(X - e)))
BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2") if TRY else ("1_3", "2_3", "3_4", "2_5", "3_2", "2_1", "3_1", "4_1"); LAM = 0. if TRY else .6
PART = dict(P="t88/parts/thin-%s-P-l0", S="b12-f18/parts/thin-%s-S-l0") if TRY else dict(P="t108/parts/thin-%s-P-l60", S="t103/parts/thin-%s-S-l60"); PULL = dict(P=.045, S=.1)
END, MID = (960, 980, 1000), (300, 400, 500); SETS = {("avg", END): "averaged weights, passes 960 to 1,000 (decides)", ("net", END): "latest weights, the same passes", ("avg", MID): "averaged weights, passes 300 to 500", ("net", MID): "latest weights, passes 300 to 500"}


def raised(q, ok, e):
    z = np.where(ok & (q > 0), np.exp(e * np.log(np.where(q > 0, q, 1.))), 0.); return z / z.sum(1, keepdims=True)


def even(g, q):
    """mean entropy a decision (natural logarithm), places weighed by how often the player's own games come by; the empty moves left out"""
    v = g.worths(q)[1] * g.free; return -(v * np.where(q > 0, q * np.log(np.where(q > 0, q, 1.)), 0).sum(1)).sum() / v.sum()


def match(g, a, b):
    """what a wins from b a game, mean of both seats, payoffs of range 2"""
    x, y = ([c.prod(1) for c in g.chances(q)] for q in (a, b)); return ((g.luck * g.pay * x[0] * y[1]).sum() - (g.luck * g.pay * y[0] * x[1]).sum()) / 2


E, N, W, rows = {}, {}, {}, []; KEEP = H + "t108/read/%s-%%d.pkl" % ("try" if TRY else "eight")
for b in BETS[COUNT[0] - 1::COUNT[1]] if COUNT else ():
    play, first = {}, None
    for a, where in PART.items():
        stem = H + where % b; j = json.load(open(stem + ".json")); g = L.Game(j["file"]); o, x = L.plays(stem, g); first = first or (j["file"], {k: v for k, v in x.items() if k[2] == 0 and k[0] == "net"})
        assert (o["alpha"], o["share"], o["games"], o["rate"], o["clip"], o["brake"], o["end"], o["every"], o["avg"], o["avg_from"], j["lambda"]) == (PULL[a], .05, 2000, .001, .2, 0, .1, 100, .99, 200, LAM), (stem, o)
        assert TRY or (j["lambda_value"], j.get("coin") or 0, j.get("extra"), o["rounds"]) == (LAM, 0, None, 2), stem
        assert j["file"] == first[0], stem
        if not TRY: assert len(first[1]) == 2 and all((x[k] == v).all() for k, v in first[1].items()), "not the same start"
        play[a] = x
        for (who, ts) in SETS:
            for s in (1, 2):
                if (who, s, ts[0]) not in x: continue
                r = np.array([[g.loss(raised(x[who, s, t], g.ok, e))[0] for e in X] for t in ts]); E[who, ts, a, b, s] = r.mean(0)
                if (who, ts) == ("avg", END): N[a, b, s] = np.mean([[even(g, raised(x[who, s, t], g.ok, e)) for e in X] for t in ts], 0); rows += [dict(bet=b, arm=a, seed=s, t=t, exponent=e, error=r[i, k], evenness=N[a, b, s][k]) for i, t in enumerate(ts) for k, e in enumerate(X)]
    for e in (1., 1.3, 1.5): W[b, e] = np.mean([match(g, raised(play["S"]["avg", s, 1000], g.ok, e), play["P"]["avg", z, 1000]) for s in (1, 2) for z in (1, 2)])
if COUNT:
    os.makedirs(H + "t108/read", exist_ok=True); pickle.dump((E, N, W, rows), open(KEEP % COUNT[0], "wb")); sys.exit()
for k in (1, 2): e = pickle.load(open(KEEP % k, "rb")); E |= e[0]; N |= e[1]; W |= e[2]; rows += e[3]
rows.sort(key=lambda r: BETS.index(r["bet"])); assert len(rows) == len(BETS) * 2 * 2 * 3 * len(X)
curve = lambda who, ts, a, seeds=(1, 2): np.array([np.mean([np.log(E[who, ts, a, b, s]) for s in seeds], 0) for b in BETS]); draw = np.random.default_rng(108).integers(0, len(BETS), (4000, len(BETS))); say = lambda z: L.text(L.band(z)); num = lambda v, f="%.2f": " ".join(f % x for x in v)


def read(who, ts, seeds=(1, 2), loud=True):
    P, S = curve(who, ts, "P", seeds), curve(who, ts, "S", seeds); p, s = P.mean(0).argmin(), S.mean(0).argmin(); zero = P[:, [at(1)]]
    one, two = S[:, s] - P[:, p], S[:, at(1.5)] - S[:, at(1)]
    if loud:
        print("   exponent      " + num(X, "%.1f "))
        for a, c in (("P", P), ("S", S)): low = [c[d].mean(0).argmin() for d in draw]; print(f"   {a} over P at 1 " + num(np.exp((c - zero).mean(0))) + f" | lowest at {X[c.mean(0).argmin()]} ({X[int(np.quantile(low, .05, method='nearest'))]} to {X[int(np.quantile(low, .95, method='nearest'))]}), by bet {X[c.argmin(1)].tolist()}, there over its own at 1 {say(c[:, c.mean(0).argmin()] - c[:, at(1)]) if c.mean(0).argmin() != at(1) else 1}")
    return one, two, X[p], X[s], P, S


for key, name in SETS.items():
    if not all((*key, a, b, 1) in E for a in PART for b in BETS): print(f"\n{name}: not kept"); continue
    print(f"\n{name}"); one, two, p, s, P, S = read(*key); m1, m2 = L.band(one), L.band(two)
    print(f"   S's lowest over P's lowest {say(one)} = {m1[0]:.4f}, spread between bets {one.std(ddof=1):.2f}, by bet {num(np.exp(one))} | S at 1.5 over S at 1 {say(two)} = {m2[0]:.4f}, spread {two.std(ddof=1):.2f}, by bet {num(np.exp(two))}")
    print(f"   S over P, both at 1 {say(S[:, at(1)] - P[:, at(1)])}; S at 1.3 over P at 1 {say(S[:, at(1.3)] - P[:, at(1)])}; S at 1.5 over P at 1 {say(S[:, at(1.5)] - P[:, at(1)])}; each bet at its own lowest {say(S.min(1) - P.min(1))}")
    if key == ("avg", END):
        print("\nLINE 1:", "YES" if m1[0] <= .8 and m1[2] < 1 else "NO" if m1[0] >= .95 else "SIZE ONLY", "\nLINE 2:", "YES" if m2[0] <= 1.05 and m2[2] <= 1.1 else "NO" if m2[0] >= 1.1 else "SIZE ONLY", "\nMIDDLE EVENNESS:", "NO" if p >= 1 else "YES" if p <= .9 and s >= 1.1 else "SIZE ONLY")
        for z in (1, 2): u = read(*key, seeds=(z,), loud=False); print(f"   seed {z} alone: line 1 {say(u[0])}, line 2 {say(u[1])}, lowest P {u[2]}, S {u[3]}")
        for i, t in enumerate(END): e = {(a, b): np.mean([[np.log(r["error"]) for r in rows if (r["bet"], r["arm"], r["seed"], r["t"]) == (b, a, z, t)] for z in (1, 2)], 0) for a in PART for b in BETS}; print(f"   pass {t} alone, the same exponents: line 1 {say([e['S', b][at(s)] - e['P', b][at(p)] for b in BETS])}, line 2 {say([e['S', b][at(1.5)] - e['S', b][at(1)] for b in BETS])}")
        for a in PART: n = np.array([np.mean([N[a, b, z] for z in (1, 2)], 0) for b in BETS]).mean(0); print(f"   evenness {a} " + num(n) + f" | at its lowest {n[at(p if a == 'P' else s)]:.3f}")
        print("   noise: seed 1 over seed 2 at exponent 1, spread of the logarithm over bets:", ", ".join(f"{a} {np.std([np.log(E['avg', END, a, b, 1][at(1)] / E['avg', END, a, b, 2][at(1)]) for b in BETS], ddof=1):.2f}" for a in PART), "| errors at 1, geometric mean over bets:", ", ".join(f"{a} {np.exp(c[:, at(1)].mean()):.4f}" for a, c in (("P", P), ("S", S))))
print("\nS against P as trained, points a game (payoffs of range 2), all pairs of seeds, pass 1,000:", ", ".join(f"S at {e} {np.mean(v):+.4f} +- {L.T95[len(v)] * np.std(v, ddof=1) / len(v) ** .5:.4f}" for e in (1., 1.3, 1.5) for v in [[W[b, e] for b in BETS]]))
if not TRY:
    with open("../results/t108.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
