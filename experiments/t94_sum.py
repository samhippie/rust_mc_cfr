"""Topic 94, sums on the plan before any code of its own: what does the coin's price depend on, and what does a line of 0.90 need? Stored players of game T alone, no fresh bet.
  price BET ARM PASS   one stored player (topic 89's, seed 1): 4,000 games from its own play; the coin of 0.6 paid at each empty place. For lambdas 0, 0.6, 0.75, 0.95 with and without the coin: the credit's variance at the choices, the spread the trainer
                       divides by (over ALL own places, empty ones too), and the luck in the policy's push (sum over the weights of the variance of one game's gradient), before and after that division
  power                from results/t89-2.csv and b13-f23.csv: how far ratios of end and of best scatter over bets, and what the band then needs          (C:/Users/Sam/.venvs/cfr-lab)"""
import csv, math, os, sys
from collections import defaultdict
from statistics import NormalDist
import numpy as np
from scipy.stats import t as st
S = "C:/Users/Sam/repos/claude-scratch/"
band = lambda x: (lambda m, h: (m, m - h, m + h))(np.mean(x), st.ppf(.95, len(x) - 1) * np.std(x, ddof=1) / len(x) ** .5)
def price(b, a, at, M=4000):
    d = {}; exec(compile(open(S + "research_topics_13/critic-scripts/k.py", encoding="utf-8").read(), "k.py", "exec"), d); import zipfile
    H, F = d["H"], d["H"] + "t89/part2/games/T_%s.json" % b; g = d["G"](F); A = g.A; stem = H + "t89/parts2/T-%s-%s" % (b, a); z = zipfile.ZipFile(stem + ".pt"); w = d["Un"](z, z.namelist()[0].split("/")[0]).load()["at"][at]["weights"]; W, B = [[w[k + o][0].astype(float) for k in range(3)] for o in (0, 3)]
    from scipy.special import erf
    phi = lambda x: .5 * (1 + erf(x / 2 ** .5)); dg = lambda x: phi(x) + x * np.exp(-x * x / 2) / (2 * np.pi) ** .5
    h0 = g.x @ W[0] + B[0]; h1 = h0 * phi(h0); u0 = h1 @ W[1] + B[1]; h2 = u0 * phi(u0); o = h2 @ W[2] + B[2]; V, p = np.append(o[:, -1], 0.), d["soft"](g, o[:, :-1])
    y, w0 = g.reach(p); pr = (w0 * y.prod(1))[:g.E]; rng = np.random.default_rng(94); e = rng.choice(g.E, M, p=pr / pr.sum()); rows = np.concatenate([e, e + g.E]); game = np.tile(np.arange(M), 2); coin = rng.choice((-1., 1.), (M, 2)); sg = np.repeat((1., -1.), M)
    P, on = g.P[rows], g.on[rows]; em = on & (P >= g.real); ch = on & ~em; Vn = V[P]; r, k = np.nonzero(ch); pl, act, gm = P[r, k], g.S[rows][r, k] % A, game[r]; out = {}
    for m in (0., .6):
        for lam in (0., .6, .75, .95):
            C, x, left = np.zeros(P.shape), g.pay[rows].copy(), em.sum(1)
            for j in range(g.K - 1, -1, -1):
                left = left - em[:, j]; x = np.where(em[:, j], x + m * sg * coin[game, np.minimum(left, 1)], x); C[:, j] = np.where(on[:, j], x - Vn[:, j], 0); x = np.where(on[:, j], (1 - lam) * Vn[:, j] + lam * x, x)
            c = C[r, k]; d3 = (np.eye(A)[act] - p[pl]) * c[:, None]; d2 = (d3 @ W[2][:, :-1].T) * dg(u0[pl]); d1 = (d2 @ W[1].T) * dg(h0[pl]); od = np.argsort(gm, kind="stable"); cut = np.flatnonzero(np.r_[True, np.diff(gm[od]) > 0]); N = 0
            for hh, dd in ((g.x[pl], d1), (h1[pl], d2), (h2[pl], d3)): hh = np.c_[hh, np.ones(len(hh))]; f = np.add.reduceat((hh[od][:, :, None] * dd[od][:, None, :]).reshape(len(hh), -1).astype(np.float32), cut); n = len(f); N += (f ** 2).sum() / n - ((f.sum(0) ** 2).sum() - (f ** 2).sum()) / (n * (n - 1))
            out[m, lam] = dict(var=(c ** 2).mean(), spread=C[on].std(), alone=c.std(), luck=N, target=(C + Vn)[em].std() if em.any() else 0, scatter=x.std())
    print(f"{b} {a} {at}: empty places are {em.sum() / on.sum():.2f} of the visits | spread over all places by lambda 0, .6, .75, .95: no coin " + " ".join("%.3f" % out[0., l]["spread"] for l in (0., .6, .75, .95)) + " | coin " + " ".join("%.3f" % out[.6, l]["spread"] for l in (0., .6, .75, .95)) + " | choices alone, coin " + " ".join("%.3f" % out[.6, l]["alone"] for l in (0., .6, .75, .95)))
    for nm, (u, v) in {"0.6 over 0": (.6, 0.), "0.95 over 0.75": (.95, .75)}.items():
        q = lambda m, f: f(out[m, u]) / f(out[m, v]); print(f"   price of {nm:14s} coin / no coin: variance of the credit at choices {q(.6, lambda x: x['var']):.2f} / {q(0., lambda x: x['var']):.2f} | push before the division {q(.6, lambda x: x['luck']):.2f} / {q(0., lambda x: x['luck']):.2f} | push as the trainer has it, over spread^2 {q(.6, lambda x: x['luck'] / x['spread'] ** 2):.2f} / {q(0., lambda x: x['luck'] / x['spread'] ** 2):.2f}")
def power():
    D = defaultdict(dict)
    for f, arms in (("../results/t89-2.csv", ("P-short", "P-long", "A", "B", "D")), ("../results/b13-f23.csv", ("ten",))):
        for r in csv.DictReader(open(f)):
            if r["who"] == "net" and r["arm"] in arms: D[r["bets"], r["arm"], int(r["seed"])][int(r["t"])] = math.log(float(r["error"]))
    B = sorted({k[0] for k in D}); end = lambda x: np.log(np.mean([math.exp(x[t]) for t in (960, 980, 1000)])); best = lambda x: min(v for t, v in x.items() if t % 100 == 0 and t >= 200); q = st.ppf(.95, 7)
    for nm, f in (("end", end), ("best", best)):
        for a in ("P-short", "P-long", "A", "ten"): x = np.array([[f(D[b, a, s]) for s in (1, 2)] for b in B]); print(f"{nm:4s} {a:8s} mean {math.exp(x.mean()):.4f} | two seeds of one bet are apart by a factor of {math.exp(np.abs(x[:, 0] - x[:, 1]).mean()):.2f} on average | best at pass " + (str(sorted(min((v, t) for t, v in D[b, a, s].items() if t % 100 == 0 and t >= 200)[1] for b in B for s in (1, 2))) if nm == "best" else ""))
        for u, v in (("P-long", "P-short"), ("D", "A"), ("B", "A"), ("ten", "A")): x = np.array([np.mean([f(D[b, u, s]) - f(D[b, v, s]) for s in (1, 2)]) for b in B]); m, lo, hi = band(x); s = x.std(ddof=1); h = q * s / 8 ** .5; print(f"{nm:4s} {u} over {v}: {math.exp(m):.2f} ({math.exp(lo):.2f} to {math.exp(hi):.2f}), scatter over bets {s:.2f} in the log, band times or over {math.exp(h):.2f}; chance of 'at most 0.90, band under 1' if the truth is 0.70, 0.80, 0.85, 0.90: " + " ".join("%.2f" % power_of(math.log(t), s) for t in (.7, .8, .85, .9)) + "; of 'band above 0.90' if it is 1.00: %.2f" % power_of(0., s, True))
def power_of(mu, s, no=False, n=40_000):
    x = np.random.default_rng(1).normal(mu, s, (n, 8)); m, h = x.mean(1), st.ppf(.95, 7) * x.std(1, ddof=1) / 8 ** .5
    return ((m - h > math.log(.9)) if no else (m <= math.log(.9)) & (m + h < 0)).mean()
if __name__ == "__main__":
    if sys.argv[1] == "price": price(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else: power()
