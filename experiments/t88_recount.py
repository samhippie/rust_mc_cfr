"""Topic 88, step A, the coordinator's reading by amendment 1, written before the first run.
    python experiments/t88_recount.py          t88/parts/thin-BETS-P-l0 (F18's game, lambda 0, seeds 1, 2) against F18's stored S and KS at lambda 0
    python experiments/t88_recount.py try      the same on the plain poker's stored P, S and KS at lambda 0.95 (known: KS over P 0.389 at the end, 0.801 at pass 200, 0.549 at 300)
Error over the payoff range, latest weights, mean of passes 960, 980, 1,000. Seeds by geometric means, parts of the error by plain means, bands 90% t over the six bets."""
import json, os, sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); END = (960, 980, 1000); rows = []; KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise", "every")
WANT = dict(P=(.045, .05, .001, .1, .2, 0, .99, 200, 2000, 1, 100), S=(.1, .05, .001, .1, .2, 0, .99, 200, 2000, 1, 100), KS=(.1, .05, .003, .1, 0, 4, .99, 200, 2000, 1, 100))
def stem(b, a):
    if not TRY: return f"{B}t88/parts/thin-{b}-P-l0" if a == "P" else f"{B}b12-f18/parts/thin-{b}-{a}-l0"
    s = f"{B}b11-f14/parts/thin-{b}-{a}"; return s if os.path.exists(s + ".json") else f"{B}t64/parts/thin-{b}-net-{dict(P='0p045', S='0p1')[a]}"
for b in BETS:
    g = L.Game(f"{B}{'t64' if b in BETS[:3] else 'b11-f14'}/games/thin_{b}.json"); even = g.loss(g.ok / g.ok.sum(1, keepdims=True))[0]
    for a in WANT:
        s = stem(b, a); j = json.load(open(s + ".json")); n = j["infosets"]; o = j["settings"]; x = np.memmap(s + ".f64", "<f8", "r").reshape(len(j["index"]), n, g.A); assert tuple(o.get(k, 0) for k in KEYS) == WANT[a], (s, o)
        assert TRY or (float(j["lambda"]) == 0 and n == 12080 and (np.asarray(x[-1][g.n:]).max(1) == 1).all()), s; ix = {tuple(k): i for i, k in enumerate(j["index"])}; assert {k[1] for k in ix} == {1, 2}
        for (who, k, t), i in ix.items():
            if t: e, c, A, C = g.loss(np.where(g.ok, x[i][:g.n], 0)); rows.append(dict(bets=b, arm=a, seed=k, who=who, t=t, even=even, error=e, A0=A[c < 1e-3].sum(), B0=C[c < 1e-3].sum(), A5=A[c < 5e-3].sum(), B5=C[c < 5e-3].sum()))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t88-own" + ("-try" if TRY else "") + ".csv", index=False)
def table(who, T): return np.log(d[(d.who == who) & d.t.isin(T)].groupby(["bets", "arm", "seed"]).error.mean()).unstack("arm")
for who, name in (("net", "LATEST (the line)"), ("avg", "averaged, beside")):
    e = table(who, END); m = e.groupby("bets").mean(); r = lambda a, c, m=m: L.band(m[a] - m[c]); q = r("KS", "P")
    word = "STEP 3 IS WORTH ASKING FOR" if q[0] <= .75 and q[2] < 1 else "ADVISE AGAINST STEP 3 AS PLANNED" if q[0] >= .95 and q[1] > .85 else "B RUNS AND DECIDES"
    print(f"\n==== {name}"); print(np.exp(m[list(WANT)]).round(4).to_string()); print("P over half of even play's error:", [b for b in BETS if np.exp(m.P[b]) > d[d.bets == b].even.iloc[0] / 2] or "in no bet")
    print(f"KS over P: {L.text(q)} = {q[0]:.5f}  {word if who == 'net' else ''} | by bet", np.exp(m.KS - m.P).round(2).to_dict()); print("   without one bet", {b: round(float(np.exp((m.KS - m.P).drop(b).mean())), 3) for b in m.index}, "| by seed", [L.text(L.band((e.KS - e.P).xs(s, level="seed"))) for s in (1, 2)], "| lower in", int(((e.KS - e.P) < 0).sum()), "of 12")
    print("   beside: S over P", L.text(r("S", "P")), "| KS over S", L.text(r("KS", "S")), "| luck of a run, sd of the log", {a: round(float(e[a].groupby("bets").var(ddof=1).mean() ** .5), 2) for a in WANT})
    for t in (100, 200, 300, 400, 500, 700, 1000):
        if who == "net" or t >= 200: k = table(who, (t,)).groupby("bets").mean(); print(f"   pass {t}: KS over P {L.text(r('KS', 'P', k))} | S over P {L.text(r('S', 'P', k))} | KS over S {L.text(r('KS', 'S', k))} | errors {np.exp(k.mean()).round(4).to_dict()}")
    y = d[(d.who == who) & d.t.isin(END)].groupby(["arm", "bets"])[["error", "A0", "B0", "A5", "B5"]].mean(); print("   plain means: error, under 0.1% by way A and B, under 0.5% by way A and B"); print(y.groupby("arm").mean().round(4).to_string())
    for v in ("A0", "B0", "A5", "B5"): u = y[v].unstack("arm"); z = u.KS - u.P; print(f"   {v}: KS less P {z.mean():+.4f} ± {2.015 * z.std(ddof=1) / 6 ** .5:.4f}, by bet {z.round(4).to_dict()}")
