"""Follow-ups F25 to F28 of batch 14: the coordinator's sums on stored runs, before any new run. No line is read here.   python b14_sum.py [power|f26|f28]
power  what the lines can tell: run-to-run scatter of topic 94's ends, chances of each word at true ratios
f26    topic 98's seven high games: latest against averaged weights at pass 1,000, and how much of the average is older than pass 500
f28    topic 96 at the turn (phase 1's player): what a raise at the OTHER places is worth if it neither pays nor earns, beside Scattered (pays 0.3) and All (earns 0.1)"""
import csv, json, math, sys
from collections import defaultdict
import numpy as np
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; what = sys.argv[1:] or ["power", "f26", "f28"]; rng = np.random.default_rng(1)
if "power" in what:
    D = {(r["bet"], r["arm"], int(r["seed"]), int(r["t"])): float(r["error"]) for r in csv.DictReader(open("../results/t94.csv")) if r["who"] == "net"}; B = sorted({k[0] for k in D}); A = ("L0", "L60", "L75", "L95", "V", "R")
    e = {(a, s): np.array([math.log(np.mean([D[b, a, s, t] for t in (960, 980, 1000)])) for b in B]) for a in A for s in (1, 2)}; run = {a: float(np.sqrt(np.mean((e[a, 1] - e[a, 2]) ** 2) / 2)) for a in A}; print("scatter of one run's end, logs:", {a: round(x, 3) for a, x in run.items()})
    m = {a: (e[a, 1] + e[a, 2]) / 2 for a in A}; sd = {(x, y): float((m[x] - m[y]).std(ddof=1)) for x, y in (("L60", "L0"), ("L75", "L60"), ("L95", "L75"), ("L95", "L60"), ("V", "L0"), ("V", "L95"), ("V", "L75"), ("R", "L0"))}; print("scatter over bets of a ratio, logs:", {"/".join(k): round(v, 3) for k, v in sd.items()})
    def chances(true, s, n, yes, no):
        z = math.log(true) + s * rng.standard_normal((200000, n)); d, h = z.mean(1), L.T95[n] * z.std(1, ddof=1) / n ** .5; y = (d <= math.log(yes)) & (d + h < 0); return "%d/%d" % (round(100 * y.mean()), round(100 * (d >= math.log(no)).mean()))
    for name, n, yes, no, S, T in (("F25", 8, .9, .95, (.10, .16, .22), (.75, .8, .85, .9, .93, .97, 1.)), ("F26 in T", 8, .9, 1., (.10, .16, .22), (.8, .85, .9, .95, 1., 1.03, 1.05, 1.1)), ("F26, the seven", 7, .7, 9e9, (.15, .25, .45), (.4, .5, .6, .65, .7)), ("F27, rate", 8, .85, .95, (.16, .22), (.68, .75, .8, .85, .9, 1.)), ("F27, credit", 8, .9, .95, (.16, .22), (.65, .75, .8, .85, .9, 1.))):
        for s in S: print(f"{name}: scatter {s}, yes/no in 100 at a true ratio of", " ".join(f"{t}: {chances(t, s, n, yes, no)}" for t in T))
if "f26" in what:
    D = defaultdict(dict)
    for r in csv.DictReader(open("../results/t98.csv")):
        if r["side"] == "high" and r["arm"] == "S": D[r["game"]][r["weights"], int(r["seed"])] = float(r["error"]), float(r["hidden"]) / float(r["error"])
    for w in ("net", "avg"): x = np.array([[math.log(d[w, s][0]) for s in (3, 4)] for d in D.values()]); print(f"seven high games, S, {w}: scatter of one run {np.sqrt(np.mean((x[:, 0] - x[:, 1]) ** 2) / 2):.3f}, shares over 0.1:", [(g[-14:], s, round(d[w, s][1], 2)) for g, d in D.items() for s in (3, 4) if d[w, s][1] >= .1])
    print("part of the average at pass 1,000 that is older than pass 501:", round(.99 ** 500, 4), "| at pass 700:", round(.99 ** 200, 3), "| share of the usual rate at pass 501:", 1 - .9 * 500 / 999)
if "f28" in what:
    import hashlib
    num = lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16); X = H + "t96/"
    def game(b, k): p = f"{X}games/thin_{b}-f0p3-{k}.json"; g = L.Game(p); g.pay = np.array(json.load(open(p))["value"], float); return g
    print("places with a raise outside the tenth, at the turn: visit-weighted mean lead of the raise | share of visits where it leads | push = visits x p(1-p) x lead, over All's push"); print("bet, seed | pays 0.3 (Scattered) | neither (F28) | earns 0.1 (All) | payment at which the push is 0")
    keep = []
    for b in ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2"):
        every, some = game(b, "all"), game(b, "scattered"); new = game(b, "scattered"); new.pay = some.pay + .75 * (every.pay - some.pay); _, x = L.plays(f"{X}parts/thin-{b}-f0p3-One", every); r = np.flatnonzero(every.ok[:, 2] & every.free); o = np.where(every.ok[r, 1], 1, 0); rest = np.array([num(f"t96 {b.replace('_', '-')} {i}") % 10 != 0 for i in r])
        for s in (1, 2):
            q, out = x["net", s, 300], []
            for g in (some, new, every): W, v = g.worths(q); lead = (W[r, 2] - W[r, o])[rest]; w = v[r][rest]; p = q[r, 2][rest]; out.append(((w * lead).sum() / w.sum(), (w * (lead > 0)).sum() / w.sum(), (w * p * (1 - p) * lead).sum()))
            P = np.array([z[2] for z in out]); f0 = np.interp(0, P, [-.3, 0, .1]) if P[0] < 0 < P[2] else np.nan; keep.append((*[z[0] for z in out], *[z[1] for z in out], *(P / P[2]))); print(b, s, "|", " | ".join("%+.3f %.2f %+.2f" % (z[0], z[1], z[2] / P[2]) for z in out), "| %.3f" % f0)
    print("means:", np.round(np.mean(keep, 0), 3))
