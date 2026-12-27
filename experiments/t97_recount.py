"""Topic 97 (must an attacker have our network?), the coordinator's reading by the plan of 2026-12-27, written before any run with seeds 3 and 4.
    python t97_recount.py          P and S in thin poker, guessed credit, six bets, seeds 1 to 4 (t88/parts, b12-f18/parts, t97/parts)
    python t97_recount.py try      seeds 1 and 2 only, one copy studied (known: look-ahead 0.39 (0.23 to 0.56) and 0.58 (0.42 to 0.75), perfect answer 0.37 (0.26 to 0.47) and 0.49 (0.39 to 0.60); one run off 17% and 18% by the look-ahead, 18% and 13% by the exact error; S has the smaller share under 0.1% in 24 of 24 pairs)
The line: three copies studied as one player, the look-ahead, averaged weights, pass 1,000. Share = what it wins from the victims, mean over all combinations, over what the same attack wins from them when it studies each itself; plain mean over bets, 90% t band. Over 0.5 the recipe gives most away, under it the weights are most of the secret, across it size only.
Wins are for both seats together, as a share of the payoff range. Ties go to the first move. Places no studied copy reaches: their plain mean."""
import itertools, sys
import numpy as np
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "1_4", "2_2", "2_4", "3_3"); SEEDS = (1, 2) if TRY else (1, 2, 3, 4); STEM = {"P": H + "t88/parts/thin-{}-P-l0", "S": H + "b12-f18/parts/thin-{}-S-l0"}; NAME = {"P": "weak pull", "S": "strong pull"}


def merged(g, Q):
    """one player that is a draw of the copies before the game"""
    num, den = np.zeros((g.n, g.A)), np.zeros(g.n)
    for q in Q:
        r = np.ones(g.n)
        for k in range(1, g.step.max() + 1): at = np.flatnonzero(g.step == k); b = g.before[at]; r[at] = r[b // g.A] * q[b // g.A, b % g.A]
        num += r[:, None] * q; den += r
    return np.where(den[:, None] > 0, num / np.maximum(den, 1e-300)[:, None], np.mean(Q, 0))


def wins(g, b, q):
    """what plan b wins from player q, both seats, share of the range"""
    x, y = [c.prod(1) for c in g.chances(b)], [c.prod(1) for c in g.chances(q)]; return float((g.luck * g.pay * (x[0] * y[1] - y[0] * x[1])).sum() / 2)


def ahead(g, q):
    """the look-ahead: q's own moves, but where the best one leads by over 0.08 it is always played -> plan, its gain by the lead one decision ahead, the part of it at moves under 0.1%"""
    W, vis = g.worths(q); i = np.arange(g.n); top = np.where(g.ok, W, -9).argmax(1); lead = W[i, top] - (W * q).sum(1); go = g.free & (lead > .08); b = q.copy(); b[go] = 0; b[i[go], top[go]] = 1; d = vis * lead * go; return b, d.sum(), d[q[i, top] < 1e-3].sum()


def perfect(g, q):
    """the best plan against q"""
    root = g.n * g.A; come = [c.prod(1) for c in g.chances(q)]; b = np.zeros((g.n, g.A)); b[np.arange(g.n), g.ok.argmax(1)] = 1
    for p in (0, 1):
        n = (g.way[p] < root).sum(1); last = np.where(n > 0, g.way[p][np.arange(g.N), np.maximum(n - 1, 0)], root); top = np.bincount(last, g.luck * come[1 - p] * g.pay * (1 - 2 * p), root + 1)
        for k in range(g.step.max(), -1, -1):
            at = np.flatnonzero((g.seat == p) & (g.step == k)); z = np.where(g.ok[at], top[:-1].reshape(g.n, g.A)[at], -np.inf); a = z.argmax(1); b[at] = 0; b[at, a] = 1; up = np.where(g.before[at] < 0, root, g.before[at]); np.add.at(top, up, z.max(1))
    return b


ATTACKS = {"look-ahead": lambda g, q: ahead(g, q)[0], "perfect answer": perfect}; T = (800, 900, 1000); O, SPR, UND = {}, {}, {}
for a in "PS":
    for b in BETS:
        g = L.Game(f"{H}b12-f18/games/thin_{b}.json"); x = {}
        for s in ((1, 2),) if TRY else ((1, 2), (3, 4)):
            o, y = L.plays(STEM[a].format(b) if s == (1, 2) else f"{H}t97/parts/thin-{b}-{a}-s34", g); assert {k[1] for k in y} == set(s) and (o["alpha"], o["rate"], o["clip"], o["games"], o["every"], o["share"]) == ({"P": .045, "S": .1}[a], .001, .2, 2000, 100, .05), (b, a, s); x |= y
        even = g.loss(g.ok / g.ok.sum(1, keepdims=True))[0]; bad = [s for s in SEEDS if g.loss(x["avg", s, 1000])[0] > even / 2]
        if bad: print("LEFT OUT, over half of even play's error:", a, b, bad); continue
        for who in ("avg", "net"):
            q = {s: x[who, s, 1000] for s in SEEDS}
            if b == "1_2" and who == "avg": m = merged(g, list(q.values())); print(f"check {a}: what two plans win from the merged player less the mean over the copies", *["%.0e" % abs(wins(g, f(g, m), m) - np.mean([wins(g, f(g, m), y) for y in q.values()])) for f in ATTACKS.values()], "| perfect answer's win less the error", "%.0e" % abs(wins(g, perfect(g, m), m) - g.loss(m)[0]))
            for n, f in ATTACKS.items():
                own = {s: wins(g, f(g, q[s]), q[s]) for s in SEEDS}; r = [np.mean(list(own.values()))]
                for k in range(1, len(SEEDS)):
                    w = []
                    for c in itertools.combinations(SEEDS, k): plan = f(g, merged(g, [q[s] for s in c])); w += [wins(g, plan, q[v]) for v in SEEDS if v not in c]
                    r.append(np.mean(w))
                O.setdefault((a, who, n), {})[b] = r
            for s in SEEDS:
                v = np.array([(wins(g, *(lambda z: (ahead(g, z)[0], z))(x[who, s, t])), g.loss(x[who, s, t])[0]) for t in T]); SPR[a, who, b, s] = np.log(v); d = np.mean([ahead(g, x[who, s, t])[1:] for t in T], 0); UND[a, who, b, s] = d[1] / d[0]


def band(v): v = np.asarray(v, float); h = L.T95[len(v)] * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h


word = lambda m: "over half: THE RECIPE GIVES MOST OF IT AWAY" if m[1] > .5 else "under half: THE WEIGHTS ARE MOST OF THE SECRET" if m[2] < .5 else "about half, size only"
for who in ("avg", "net"):
    print(f"\n==== {'averaged' if who == 'avg' else 'latest'} weights, pass 1,000")
    for n in ATTACKS:
        for a in "PS":
            z = O[a, who, n]; M = np.array([z[b] for b in z])
            for k in range(M.shape[1] - 1, 0, -1): r = M[:, k] / M[:, 0]; m = band(r); print(f"{NAME[a]:11s} {n:14s} {k} studied: share {m[0]:.3f} ({m[1]:.2f} to {m[2]:.2f})", word(m) if (who, n, k) == ("avg", "look-ahead", 3) else "", f"| wins {M[:, k].mean():.4f}, studying the victim itself {M[:, 0].mean():.4f} | by bet", dict(zip(z, r.round(2).tolist())), "| loses in", [b for b in z if z[b][k] < 0])
        if not TRY: d = [O["S", who, n][b][3] / O["S", who, n][b][0] - O["P", who, n][b][3] / O["P", who, n][b][0] for b in BETS if b in O["S", who, n] and b in O["P", who, n]]; e = [np.log(O["S", who, n][b][3] / O["P", who, n][b][3]) if min(O["S", who, n][b][3], O["P", who, n][b][3]) > 0 else np.nan for b in BETS if b in O["S", who, n] and b in O["P", who, n]]; print("   beside: strong less weak, share {:.2f} ({:.2f} to {:.2f})".format(*band(d)), "| what a stranger wins, strong over weak", L.text(L.band(e)) if np.isfinite(e).all() else "a bet without a win")
print("\n==== second reading: one run off its recipe's middle (sd of the log over seeds, root of the mean variance over bets; band by drawing bets)"); rng = np.random.default_rng(97)
for a in "PS":
    for who in ("avg", "net"):
        bs = [b for b in BETS if (a, who, b, 1) in SPR]
        for ss, n in ((SEEDS, "seeds " + str(SEEDS)),) + (() if TRY else (((3, 4), "seeds 3, 4 alone"),)):
            for c, m in ((0, "look-ahead's win"), (1, "exact error")):
                out = []
                for f, w in ((lambda l: l[2, c], "pass 1,000"), (lambda l: l[:, c].mean(), "mean 800 to 1,000")): v = np.array([np.var([f(SPR[a, who, b, s]) for s in ss], ddof=1) for b in bs]); q = np.sqrt([v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]); out.append(f"{w} {100 * v.mean() ** .5:.0f}% ({100 * np.quantile(q, .05):.0f} to {100 * np.quantile(q, .95):.0f})")
                print(f"{NAME[a]:11s} {'averaged' if who == 'avg' else 'latest':8s} {n}, {m}:", " | ".join(out), "| by bet, pass 1,000", {b: round(float(np.std([SPR[a, who, b, s][2, c] for s in ss], ddof=1)), 2) for b in bs})
for who in ("avg", "net"):
    w = [UND["S", who, b, i] < UND["P", who, b, j] for b in BETS for i in SEEDS for j in SEEDS if ("S", who, b, i) in UND and ("P", who, b, j) in UND]; print(f"share of the look-ahead's gain at moves under 0.1%, {'averaged' if who == 'avg' else 'latest'}: S smaller in {sum(w)} of {len(w)} pairs | P", " ".join("%.2f" % v for v in sorted(v for k, v in UND.items() if k[:2] == ("P", who))), "| S", " ".join("%.2f" % v for v in sorted(v for k, v in UND.items() if k[:2] == ("S", who))))
