"""Topic 95 (what sets the highest rate a network bears?), the coordinator's reading by the plan of 2026-12-27 with its amendments, written before any run on the fresh bets.
    python t95_recount.py [bets]             the four settings' borders, the shares, the bot's failure
    python t95_recount.py long [bets]        the long check
    LOOK=1: files from t95/look (2_2_3)
Everything is counted again from the kept plays. Changed on 2026-12-27, 15:15, after the look on 2-2-3 and before any fresh bet (the plan's points 9 to 17).
WON: what the play after each of the passes 301 to 320 wins from the play at 300 (both seats, share of the range), mean of the 20. BORDER: the highest rate that still earns half of the best, first crossing above the best rate, straight line in the rate's logarithm; a run that never crosses counts with its last rate, and over two of eight such runs leave only a bound. Geometric means over seeds, then bets, 90% t band.
SHARE: mean first KL over mean last KL of the 20 passes, KL(new || old) over places with a choice by the old play's exact visits; at the border by a straight line in both logarithms.
Line 1, border over Base's: at most 0.5 or at least 2 with the band clear of 1: the dial matters. 0.67 to 1.5: it doesn't. Line 2, share at the border, largest over smallest of Base, Wide, Calm: at most 2 it foretells, from 3 it doesn't.
Line 3, Base, plain means over the runs at one multiple: does some rate over the border win nothing from the play at 300, and is its share 0.5 or more? Both: the bot's failure is repeated in kind. Only the first: high rates fail in another way. Not the first: not repeated.
Long check: error at twice over half the border, averaged weights, mean of passes 960, 980, 1,000: >= 1.25 with the band over 1 the border holds for a full run, <= 0.8 with the band under 1 twenty passes undersell high rates, else nothing about a full run. The usual rate beside both.
Forecast from the look: calm at least 4, few 0.8 to 1.5, wide 0.4 to 0.8. From the old sum: 0.6, 2.5, 0.2 to 0.3. Beside it: the gain from pass to pass and its top (the plan's first measure, which goes in circles)."""
import json, os, sys
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t95/" + ("look/" if os.environ.get("LOOK") else ""); ARG = [a for a in sys.argv[1:] if a != "long"]; BETS = ARG or ["2_2_4", "2_3_3", "1_4_4", "2_4_4"]; SET = ("base", "wide", "calm", "few"); M = {a: (1, 2, 4, 8, 16, 32) + ((64, 128) if a == "calm" else ()) for a in SET}


def band(v):
    v = np.asarray(v, float); h = L.T95[len(v)] * v.std(ddof=1) / len(v) ** .5 if len(v) > 1 else np.nan; return v.mean(), v.mean() - h, v.mean() + h


geo = lambda v: np.exp(band(np.log(v))); txt = lambda m, f="%.3g": f"{f} ({f} to {f})" % tuple(m)
if "long" in sys.argv:
    E = {}
    for b in BETS:
        g = L.Game(f"{H}games/T_{b}.json")
        for a in ("half", "own", "twice"):
            o, x = L.plays(f"{H}long/T-{b}-{a}", g)
            for w in ("avg", "net"): E[b, a, w] = np.mean([g.loss(x[w, 1, t])[0] for t in (960, 980, 1000)])
    for w in ("avg", "net"):
        for u, v in (("twice", "half"), ("twice", "own"), ("half", "own")):
            q = [E[b, u, w] / E[b, v, w] for b in BETS]; m = geo(q); say = "" if (w, u, v) != ("avg", "twice", "half") else "THE BORDER HOLDS FOR A FULL RUN" if m[0] >= 1.25 and m[1] > 1 else "TWENTY PASSES UNDERSELL HIGH RATES" if m[0] <= .8 and m[2] < 1 else "says nothing about a full run"
            print(f"{'averaged' if w == 'avg' else 'latest'} weights, error at {u} over {v}: {txt(m)}", say, "| by bet", np.round(q, 2))
    print("errors, averaged", {b: [round(E[b, a, "avg"], 4) for a in ("half", "own", "twice")] for b in BETS}); sys.exit()


def came(g, q):
    """each seat's own chance of coming to every end, and how often a game of q comes by every place"""
    c = g.chances(q); x = [k.prod(1) for k in c]; v = np.zeros(g.n * g.A + 1)
    for p in (0, 1):
        z = g.luck * x[1 - p] * x[p]
        for k in range(g.way[p].shape[1]): v += np.bincount(g.way[p][:, k], z, g.n * g.A + 1)
    return x, v[:-1].reshape(g.n, g.A).sum(1)


wins = lambda g, x, y: float((g.luck * g.pay * (x[0] * y[1] - y[0] * x[1])).sum() / 2)


def kl(g, new, old, v):
    i = g.free & (v > 0); a, b = (np.where(g.ok, k, 0) for k in (new, old)); a, b = a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True); ok = g.ok & (a > 0); return ((np.where(ok, a * np.log(np.where(ok, a, 1) / np.where(ok, b, 1)), 0).sum(1) * v)[i]).sum() / v[i].sum()


D, bad = {}, []
for b in BETS:
    g = L.Game(f"{H}games/T_{b}.json"); even = g.loss(g.ok / g.ok.sum(1, keepdims=True))[0]
    for a in SET:
        s = f"{H}branches/T-{b}-{a}"; j = json.load(open(s + ".json")); assert [(r["multiple"], r["seed"]) for r in j["runs"]] == [(m, k) for m in M[a] for k in (1, 2)] and (j["settings"]["alpha"], j["settings"]["clip"], j["settings"]["share"], j["lambda"], j["schedule"], j["start"]) == (.1, .2, .05, 0, 1000, 300), s
        assert (j["steps_a_pass"], j["games_a_minibatch"]) == {"base": (32, 125), "wide": (32, 125), "calm": (32, 500), "few": (8, 125)}[a] and np.allclose([r["rate"] for r in j["runs"]], [j["usual"] * r["multiple"] for r in j["runs"]]), s; X = np.memmap(s + ".f64", "<f8", "r", shape=(2 * len(M[a]), 21, g.n, g.A)); F = np.memmap(s + "-first.f64", "<f8", "r", shape=(2 * len(M[a]), 20, g.n, g.A))
        for r in range(2 * len(M[a])):
            q = np.array(X[r]); assert (q[0] == X[r % 2, 0]).all(); c = [came(g, k) for k in q]; gain = np.mean([wins(g, c[t + 1][0], c[t][0]) for t in range(20)]); k1, k2 = (np.mean([kl(g, z, q[t], c[t][1]) for t, z in enumerate(Z)]) for Z in (np.array(F[r]), q[1:])); e = g.loss(q[0])[0], np.mean([g.loss(k)[0] for k in q[11:]])
            D[b, a, r % 2 + 1, r // 2] = dict(rate=j["runs"][r]["rate"], gain=gain, share=k1 / k2, kl=k2, far=np.mean([wins(g, c[t][0], c[0][0]) for t in range(1, 21)]), last=wins(g, c[20][0], c[0][0]), err=e[1] / e[0])
            if r < 2 and e[0] > even / 2: bad.append((b, a, r + 1))
if bad: print("VOID, over half of even play's error at pass 300:", bad)
B, at, ends, top = {}, {}, {a: 0 for a in SET}, {}; pick = lambda z, k, u, log: (np.exp if log else float)(np.interp(u, np.log([y["rate"] for y in z]), [np.log(y[k]) if log else y[k] for y in z]))
for a in SET:
    for b in BETS:
        for s in (1, 2):
            z = [D[b, a, s, k] for k in range(len(M[a]))]; y = np.array([k["far"] for k in z]); i = int(y.argmax()); cross = [k for k in range(i, len(y) - 1) if y[k] >= y[i] / 2 > y[k + 1]]
            if y[i] <= 0: print("NO RATE WINS ANYTHING from the play at 300:", b, a, s)
            if cross: k = cross[0]; u = np.log(z[k]["rate"]) + np.log(2) * (y[k] - y[i] / 2) / (y[k] - y[k + 1])
            else: ends[a] += 1; u = np.log(z[-1]["rate"])
            B[a, b, s] = np.exp(u); at[a, b, s] = {k: pick(z, k, u, k in ("share", "kl", "err")) for k in ("share", "kl", "err")}; w = np.array([k["gain"] for k in z]); top[a, b, s] = M[a][int(w.argmax())], M[a][i]
per = lambda f: [np.exp(np.mean([np.log(f(b, s)) for s in (1, 2)])) for b in BETS]
print("== by multiple, plain means over the runs: rate | WON from the play at 300 x 1e4 (runs over 0), at 320 alone | share, geometric | KL of a pass | error, mean of 311 to 320 over 300, geometric | gain from pass to pass x 1e4")
for a in SET:
    for k in range(len(M[a])): z = [D[b, a, s, k] for b in BETS for s in (1, 2)]; h = lambda n: np.array([x[n] for x in z]); print(f"{a:5s} {M[a][k]:3d}: {h('rate').mean():.6f} | {1e4 * h('far').mean():6.1f} ({(h('far') > 0).sum()}), {1e4 * h('last').mean():6.1f} | {h('share').mean():.4f}, {np.exp(np.log(h('share')).mean()):.4f} | {h('kl').mean():.6f} | {np.exp(np.log(h('err')).mean()):.3f} | {1e4 * h('gain').mean():6.2f}")
print("\n== borders")
for a in SET: m = geo(per(lambda b, s: B[a, b, s])); print(f"{a:5s} rate {txt(m, '%.5f')}, over its own usual rate {m[0] / np.mean([D[b, a, s, 0]['rate'] for b in BETS for s in (1, 2)]):.1f} | never crossed: {ends[a]} of {2 * len(BETS)}", "ONLY A BOUND" if ends[a] > len(BETS) / 2 else "", "| there: share", txt(geo(per(lambda b, s: at[a, b, s]["share"]))), "| error, 311 to 320 over 300", txt(geo(per(lambda b, s: at[a, b, s]["err"]))), "| by run", [f"{B[a, b, s]:.5f}" for b in BETS for s in (1, 2)], "| best multiple by pass-to-pass gain, by won", [top[a, b, s] for b in BETS for s in (1, 2)])
print("\n== line 1: border over Base's (foretold from the look: calm 4 or more, few 0.8 to 1.5, wide 0.4 to 0.8; by the old sum 0.6, 2.5, 0.2 to 0.3)"); few_ = lambda a: ends[a] > len(BETS) / 2
for a in SET[1:]: q = per(lambda b, s: B[a, b, s] / B["base", b, s]); m = geo(q); w = "IT MATTERS" if m[0] <= .5 and m[2] < 1 or m[0] >= 2 and m[1] > 1 else "it doesn't" if .67 <= m[0] <= 1.5 else "size only"; print(f"{a:5s} {'AT LEAST ' if few_(a) else ''}{'AT MOST ' if few_('base') else ''}{txt(m)}", w, "| by bet", np.round(q, 2))
sh = {a: geo(per(lambda b, s: at[a, b, s]["share"]))[0] for a in SET}; q = max(sh[a] for a in SET[:3]) / min(sh[a] for a in SET[:3]); print(f"\n== line 2: share at the border {({a: round(float(v), 4) for a, v in sh.items()})}, largest over smallest without few {q:.2f}", "IT FORETELLS THE BORDER" if q <= 2 else "IT DOESN'T" if q >= 3 else "open", "(a bound: " + str([a for a in SET[:3] if few_(a)]) + ")" if any(map(few_, SET[:3])) else "")
edge = geo(per(lambda b, s: B["base", b, s]))[0]; mean = lambda k, n: np.mean([D[b, "base", s, k][n] for b in BETS for s in (1, 2)]); z = [(M["base"][k], mean(k, "far"), mean(k, "share")) for k in range(6) if mean(k, "rate") > edge]; lost = [x for x in z if x[1] <= 0]
print("\n== line 3: Base over its border: multiple, won, share", [(m, "%.1e" % x, "%.3f" % y) for m, x, y in z], "REPEATED IN KIND" if any(x[2] >= .5 for x in lost) else "HIGH RATES FAIL, BUT IN ANOTHER WAY" if lost else "NOT REPEATED")
