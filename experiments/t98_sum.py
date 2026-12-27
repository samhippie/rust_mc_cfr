"""Topic 98, sums on the plan before any run: the 16 games' stored runs (topic 72, pull 0.045, seeds 1 and 2) by the coordinator's own count, and what the three lines can see. Trains nothing         (C:/Users/Sam/.venvs/cfr-lab)
Error: exact, both seats, payoffs of range 2, averaged weights, mean of passes 800, 900, 1,000. Open: what a perfect answer wins that may only use moves played with 0.1% or more; hidden: the rest."""
import glob, json, os, sys
import numpy as np
import b12_lib as L
P = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t72/"; HIGH = {"67190", "89593", "93884", "98152", "71988", "96749", "98223"}; LOW = {"28120", "54492", "70745", "45350", "64991"}
files = [f for f in sorted(glob.glob(P + "games/*.json")) if "suits_1_rounds_1_bets_2_cap_3" in f or "liars_dice_3" in f]; assert len(files) == 16; out = []
def answer(g, q, may):
    """what the best answer among the moves `may` wins from q over q's own play, both seats"""
    q = np.where(g.ok, q, 0); c = g.chances(q); come = [x.prod(1) for x in c]; root = g.n * g.A; tot = 0.
    for p in (0, 1):
        on = (g.way[p] < root).sum(1); last = np.where(on > 0, g.way[p][np.arange(g.N), np.maximum(on - 1, 0)], root); w = g.luck * come[1 - p] * g.pay * (1 - 2 * p); T = np.bincount(last, w, root + 1); mine = np.flatnonzero(g.seat == p)
        for k in range(g.step[mine].max(), -1, -1): at = mine[g.step[mine] == k]; np.add.at(T, np.where(g.before[at] < 0, root, g.before[at]), np.where(may[at], T[:-1].reshape(g.n, g.A)[at], -np.inf).max(1))
        tot += T[-1] - (w * come[p]).sum()
    return tot
def split(g, q): whole, op = answer(g, q, g.ok), answer(g, q, g.ok & (q >= 1e-3)); assert abs(whole - 2 * g.loss(q)[0]) < 1e-9; return whole, whole - op
for f in files:
    n = os.path.basename(f)[:-5]; k = n.split("_")[-1]; g = L.Game(f); r = dict(game=n, seed=k, dice="dice" in n)
    for who in ("net", "table"):
        o, x = L.plays(P + f"parts/{n}-{who}", g); w = sorted({a for a, _, _ in x}); e = np.array([[split(g, x["avg" if "avg" in w else w[0], s, t]) for t in (800, 900, 1000)] for s in (1, 2)]).mean(1); r[who], r[who + "_hidden"], r[who + "_o"] = e[:, 0], e[:, 1], o
    out.append(r); h = r["net_hidden"] / r["net"]; cls = "high" if k in HIGH else "low" if k in LOW else "between"; want = "high" if h.min() >= .3 else "low" if h.max() < .05 else "between"; r["cls"] = cls
    print(f"{'dice ' if r['dice'] else 'poker'} {k}: P {r['net'][0]:.4f} {r['net'][1]:.4f} hidden share {h[0]:.2f} {h[1]:.2f} {cls} {'' if cls == want else 'NOT AS LISTED ' + want} | open {(r['net'] - r['net_hidden']).mean():.4f} | table {r['table'][0]:.4f} {r['table'][1]:.4f}, open {(r['table'] - r['table_hidden'])[0]:.4f} {(r['table'] - r['table_hidden'])[1]:.4f} | S foretold (if a table's open error doubles) {(r['net'] - r['net_hidden']).mean() + (r['table'] - r['table_hidden']).mean():.4f} | payoffs {g.pay.min():.2f} to {g.pay.max():.2f}, alpha {r['net_o']['alpha']} {r['table_o']['alpha']}, places {g.n}")
lp = np.array([np.log(r["net"]) for r in out]); d = lp[:, 0] - lp[:, 1]; c = np.array([r["cls"] for r in out]); F = np.array([(r["net"] - r["net_hidden"]).mean() + (r["table"] - r["table_hidden"]).mean() for r in out])
for k in ("high", "between", "low"): print(f"{k}: one run of P off its game's mean by {(d[c == k] ** 2 / 2).mean() ** .5:.2f} in the log (seeds 1 against 2); foretold S over the stored P, geometric mean {np.exp((np.log(F) - lp.mean(1))[c == k].mean()):.2f}, by game {np.exp((np.log(F) - lp.mean(1))[c == k]).round(2)}")
R = np.random.default_rng(98); N = 20000
def line1(k, truth_s, sd_s, over):
    i = np.flatnonzero(c == k); sp = (d[i] ** 2 / 2).mean() ** .5; z = truth_s(i) + sd_s * R.normal(size=(N, len(i))) - lp[i].mean(1) - sp * R.normal(size=(N, len(i))) / 2 ** .5; m, h = z.mean(1), L.T95[len(i)] * z.std(1, ddof=1) / len(i) ** .5; return ((m >= np.log(1.1)) & (m - h > 0)).mean() if over else ((m <= np.log(.67)) & (m + h < 0)).mean()
print("line 1, chance to pass if S lands on the forecast (0.25 in the log about it): high %.2f, low %.2f; if S is just another P: high %.2f, low %.2f" % (line1("high", lambda i: np.log(F[i]), .25, False), line1("low", lambda i: np.log(F[i]), .25, True), line1("high", lambda i: lp[i].mean(1), .0, False), line1("low", lambda i: lp[i].mean(1), 0., True)))
def signs(k, truth_s, sd_s): i = np.flatnonzero(c == k); sp = (d[i] ** 2 / 2).mean() ** .5; z = truth_s(i) + sd_s * R.normal(size=(N, len(i))) - lp[i].mean(1) - sp * R.normal(size=(N, len(i))) / 2 ** .5; return (z < 0).sum(1)
print("by signs: S better in at least 6 of the 7 high games %.2f, worse in all 5 low ones %.2f; if S is just another P (each game a coin): 0.06, 0.03" % ((signs("high", lambda i: np.log(F[i]), .25) >= 6).mean(), (signs("low", lambda i: np.log(F[i]), .25) == 0).mean()))
# regression: the high ones' stored P is the mean of two picked runs. If a run's luck is all there is within a game, by how much would a fresh P be lower?
i = np.flatnonzero(c == "high"); print("high games, the lower of the two stored runs over their mean", np.exp(lp[i].min(1) - lp[i].mean(1)).round(2))
for sd, lab in ((.25, "as on the 40 stored games"), (.4, "at the line")): x = R.normal(0, sd, (N, 16)).std(1, ddof=1); print(f"line 2: spread measured over 16 games if it truly is {sd} ({lab}): {np.quantile(x, .05):.2f} to {np.quantile(x, .95):.2f}, at most 0.4 in {(x <= .4).mean():.2f}")
kind = np.array([r["dice"] for r in out]).astype(int)
def rel(a, b): f = lambda x: np.sqrt(sum(((x[..., kind == q] - x[..., kind == q].mean(-1, keepdims=True)) ** 2).sum(-1) for q in (0, 1)) / 14); return f(a) / f(b)
def line3(sa, sb, rho, n=300, m=600):
    w = [0, 0, 0]
    for _ in range(n):
        u, v = R.normal(size=16), R.normal(size=16); a, b = sa * u, sb * (rho * u + (1 - rho ** 2) ** .5 * v); q = rel(a, b); j = np.concatenate([R.choice(np.flatnonzero(kind == t), (m, (kind == t).sum())) for t in (0, 1)], 1); o = np.sort(kind)
        f = lambda x: np.sqrt(sum(((x[:, o == t] - x[:, o == t].mean(1, keepdims=True)) ** 2).sum(1) for t in (0, 1)) / 14); hi = np.quantile(f(a[j]) / f(b[j]), .95); w[0 if q <= .8 and hi < 1 else 1 if q >= 1 else 2] += 1
    return np.array(w) / n
for sa, sb in ((.25, .25), (.24, .22), (.25, .5), (.25, .7)): print(f"line 3 if the true spreads are {sa} with P's run and {sb} with the table alone (half in common): P says more / the table does / not told apart {line3(sa, sb, .5).round(2)}")
