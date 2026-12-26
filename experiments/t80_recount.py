"""Topic 80, the coordinator's recount, written before the first run was read: errors and look-ahead readings from the kept policies with t80_own.py's game, the gate's ratios from the parts' own .csv files. Nothing from t80_core.py or t80_read.py.
    python experiments/t80_recount.py runs [ARM]      every part: errors against its .csv, then the readings of its last averaged weights -> C:/.../scratchpad/b11/t80-own.csv
    python experiments/t80_recount.py lines           ratios, bands and words"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
A = sys.argv[:]; sys.argv = ["", ""]
import t80_own as O
HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t80"); OUT = Path("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b11/t80-own.csv"); T90 = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015, 7: 1.943, 8: 1.895, 9: 1.860, 10: 1.833}      # by number of runs
two = list(itertools.combinations(range(4), 2)); LEFT = [O.FULL] + [(O.without(O.FULL[0], i), O.without(O.FULL[1], j)) for i in range(4) for j in range(4)] + list(itertools.product(two, two))


def mine(P): return tuple({s: P[:, p, k][:, list(s[p])].astype(float) / P[:, p, k][:, list(s[p])].astype(float).sum(1, keepdims=True) for k, s in enumerate(LEFT)} for p in (0, 1))


def leads(M, x, y):
    Q = O.sweep(M, x, y)[1]; out = {}
    for s in O.STATES: a, b = np.einsum("dij,dj->di", Q[s], y[s]), -np.einsum("dij,di->dj", Q[s], x[s]); out[s] = a - (a * x[s]).sum(1, keepdims=True), b - (b * y[s]).sum(1, keepdims=True)
    return out


def value(M, x, y): return O.sweep(M, x, y)[0][O.FULL]


def jump(P, L, bar, sunk=False, rounds=(4, 3, 2)):
    out = []
    for p in (0, 1):
        D = {}
        for s, q in P[p].items():
            l = L[s][p]; b = l.argmax(1); t = np.arange(len(q)); go = (l[t, b] > bar) & (q[t, b] < 1e-3 if sunk else True) & (len(s[0]) in rounds); d = q.copy(); d[go] = 0; d[go, b[go]] = 1; D[s] = d
        out.append(D)
    return out


def win(M, D, P): v = value(M, *P); return ((value(M, D[0], P[1]) - v) + (v - value(M, P[0], D[1]))) / 2


def look(M, P, history, bar):
    L = leads(M, *P); D = jump(P, L, bar); w = win(M, D, P).mean(); s = win(M, jump(P, L, bar, True), P).mean(); each = [win(M, jump(P, L, bar, rounds=(k,)), P).mean() for k in (4, 3, 2)]; r = O.visits(*P); H = [(h, leads(M, *h)) for h in history]; poor = all_ = first = 0
    for st in O.STATES:
        for p in (0, 1):
            low = (L[st][p] > bar) & (P[p][st] < 1e-3); wt = r[st][:, None] * L[st][p] * low
            if not low.any(): continue
            was = np.full(low.shape, np.nan); at = np.full(low.shape, -1)
            for t, (h, l) in enumerate(H): new = (at < 0) & (l[st][p] > .04); was[new] = h[p][st][new]; at[new] = t
            met = at >= 0; all_ += (wt * met).sum(); poor += (wt * met * (was < 1e-3)).sum(); first += (wt * (at == 0)).sum()
    return dict(ahead=w, sunk=s / w if w else np.nan, round1=each[0], round2=each[1], round3=each[2], poor=poor / all_ if all_ else np.nan, led_at_first=first / all_ if all_ else np.nan, easier=O.error(M, *D).mean() / O.error(M, *P).mean())


if A[1:2] == ["runs"]:
    draws = json.load(open(HOME / "draws.json")); test = np.array(draws["test"]); rows = []; off = 0
    for f in sorted((HOME / "parts").glob("*/*.json")):
        j = json.load(open(f)); run = f.parent.name
        if len(A) > 2 and not run.startswith(A[2] + "-"): continue
        if not f.with_suffix(".csv").exists(): continue
        X = np.fromfile(f.with_suffix(".f32"), "<f4").reshape(j["shape"]); c = pd.read_csv(f.with_suffix(".csv")); own = np.array(draws["four"][str(j["seed"])]); index = [tuple(k) for k in j["index"]]; M = {k: own if k == "own" else test if k == "test" else None for k in j["sets"]}
        for which, m in M.items():
            if m is None: continue
            a, b = j["sets"][which]; even = O.error(m, *O.even(len(m))).mean(); get = lambda k: mine(X[index.index(k)][a:b])
            for k in index: e = O.error(m, *get(k)).mean(); s = c[(c.part == k[0]) & (c.t == k[1]) & (c.who == k[2]) & (c.set == which)].error.iloc[0]; off = max(off, abs(e / s - 1))
            part = f.stem; end = max(k[1] for k in index if k[0] == part); past = [get(k) for k in sorted(k for k in index if k[2] == "last" and k[0] == part and k[1] % 100 == 0 and k[1] > 0)]
            for bar in (.08, .04): rows.append(dict(run=run, part=part, set=which, bar=bar, over_even=O.error(m, *get((part, end, "avg"))).mean() / even, **look(m, get((part, end, "avg")), past, bar)))
        print(run, f.stem, f"errors against the .csv: off by {off:.1e} at most", flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False); print(d.round(3).to_string())
if A[1:2] == ["lines"]:
    S = {}
    for f in (HOME / "parts").glob("*/*.csv"):
        if f.stem in ("trunk", "keep", "eased"):
            for r in pd.read_csv(f).itertuples(): S[f.parent.name, r.part, r.t, r.who, r.set] = r.error
    med = lambda run, part, who, w, T: np.median([S[run, part, t, who, w] for t in T]); names = sorted({k[0] for k in S}); arm = lambda a: [n for n in names if n.startswith(a + "-0.01-")]

    def say(name, r, repeats, no, up=True):
        l = np.log(r); h = T90[len(l)] * l.std(ddof=1) / len(l) ** .5; m, lo, hi = np.exp([l.mean(), l.mean() - h, l.mean() + h]); y = (m >= repeats and lo > 1) if up else (m <= repeats and hi < 1); n = m <= no if up else m >= no; print(f"{name:34s} {m:.2f} ({lo:.2f} to {hi:.2f}), {len(l)} runs: {'REPEATS' if y else 'does not' if n else 'between'} | {np.round(r, 2)}")
    for a, w in (("four", "own"), ("new", "test")):
        R = [n for n in arm(a) if (n, "eased", 300, "avg", w) in S]
        if len(R) > 1: say(f"{a}: eased over kept", np.array([med(n, "eased", "avg", w, range(220, 301, 20)) / med(n, "keep", "avg", w, range(220, 301, 20)) for n in R]), 1.3, 1.1)
        R = [n for n in arm(a) if (n, "trunk", 800, "avg", w) in S]
        if len(R) > 1: say(f"{a}: averaged over last", np.array([med(n, "trunk", "avg", w, range(400, 801, 25)) / med(n, "trunk", "last", w, range(400, 801, 25)) for n in R]), .75, .9, False)
        print(f"{a}: error of the averaged weights, passes 600 to 800, payoffs:", [round(med(n, "trunk", "avg", w, range(600, 801, 25)), 4) for n in R])
    R = [n for n in arm("new4") if n.replace("new4", "new") in names]
    if len(R) > 1: say("new: four passes over one", np.array([med(n, "trunk", "avg", "test", range(360, 401, 10)) / med(n.replace("new4", "new"), "trunk", "avg", "test", range(360, 401, 10)) for n in R]), 1.3, 1.05)
