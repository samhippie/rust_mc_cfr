"""F22, beside its lines and seen afterwards: equal renewals against equal passes, best pass against best pass, and how even play still is (its entropy over that of even play, places with a choice, by visits), and the share of visits' moves gone under 0.5%.   python b13_f22_beside.py"""
import json
import numpy as np, pandas as pd
import b12_lib as L
S = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/"; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; d = pd.read_csv(S + "f22-own.csv"); d = d[d.who == "net"]
def at(arm, every, when): return np.log(d[(d.arm == arm) & (d.every == every) & d.t.isin(when)].groupby(["bets", "seed"]).error.mean()).groupby("bets").mean()
E, T = (280, 290, 300), (960, 980, 1000)
for a in "AD": print(a, "third hold, pass 1,000 (holds of 350) over pass 300 (holds of 100)", L.text(L.band(at(a, 350, T) - at(a, 100, E))), "| pass 1,000, holds of 350 over 100", L.text(L.band(at(a, 350, T) - at(a, 100, T))))
p = np.log(d[d.t % 100 == 0].set_index(["every", "arm", "bets", "seed", "t"]).error).groupby(["every", "arm", "bets", "t"]).mean().unstack("t"); print(np.exp(p.groupby(["every", "arm"]).mean()).round(4).to_string()); b = p.min(axis=1).unstack(["every", "arm"]); print("best pass over best pass, holds of 350 over 100:", {a: L.text(L.band(b[350, a] - b[100, a])) for a in "AD"})
f = json.load(open("../results/b13-floor.json")); fl = lambda k: np.array([f[x][k] for x in sorted(f)]); r = lambda e, when, k: L.text(L.band(np.log((np.exp(at("D", e, when)) - fl(k)) / (np.exp(at("A", e, when)) - fl(k))))); print("D over A less the exact floor: third hold at 300", r(100, E, "100@300"), "| third at 1,000", r(350, T, "350@1000"), "| tenth at 1,000", r(100, T, "100@1000"))
rows = []
for bet in sorted(f):
    g = L.Game(f"{H}t89/part2/games/T_{bet}.json")
    for a in "AD":
        for e, st in ((100, f"{H}t89/parts2/T-{bet}-{a}"), (350, f"{H}b13-f22/parts/T-{bet}-{a}350")):
            _, x = L.plays(st, g)
            for t in (300, 1000):
                for s in (1, 2):
                    q = x["net", s, t]; _, v = g.worths(q); w = v * g.free; h = -np.where(q > 0, q * np.log(np.where(q > 0, q, 1)), 0).sum(1); n = np.log(g.ok.sum(1).clip(2)); rows.append(dict(arm=a, every=e, t=t, even=(w @ (h / n)) / w.sum(), gone=(w[:, None] * ((q < .005) & g.ok)).sum() / (w * g.ok.sum(1)).sum()))
print(pd.DataFrame(rows).groupby(["arm", "every", "t"]).mean().round(3).to_string())
