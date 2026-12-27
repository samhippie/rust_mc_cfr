"""F22 of batch 13's follow-ups (A and D in game T with a new reference every 350 passes), the coordinator's reading by the plan and amendment 1, written before any run of it was read.   python b13_f22_recount.py [try]
Line 1: D over A, latest weights, passes 960 to 1,000: 0.65 or less with the band under 0.85, learning counts; 0.85 or more, renewals count; else size only (0.532 and 0.896 with holds of 100 late and in their third hold; the floor of three renewals alone would make about 0.59).
Line 2, A's sight at pass 1,000: 0.8 or more, renewals make it blind; 0.6 or less, learning does; else size only. If the lines disagree none decides.
try: the stored runs with holds of 100 (known: 0.532; sight 0.95 at 300, 0.43 at 1,000)."""
import json, sys
import numpy as np, pandas as pd
import b12_lib as L, b13_lib as M
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1_1", "1_1_2", "1_2_2", "1_2_4", "1_3_3", "2_1_2", "2_2_2", "2_3_4"); LAM = dict(A=0., D=.95); KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise", "every"); rows, see = [], []; floor = json.load(open("../results/b13-floor.json"))
for b in BETS:
    path = f"{H}t89/part2/games/T_{b}.json"; g = L.Game(path)
    for a, lam in LAM.items():
        for every in ((100,) if TRY else (100, 350)):
            stem = f"{H}t89/parts2/T-{b}-{a}" if every == 100 else f"{H}b13-f22/parts/T-{b}-{a}350"; o, x = L.plays(stem, g); j = json.load(open(stem + ".json")); assert (float(j["lambda"]), float(j["lambda_value"])) == (lam, lam) and tuple(o[k] for k in KEYS) == (.1, .05, .003, .1, 0, 4, .99, 200, 2000, 1, every), o
            for (who, s, t), q in x.items():
                if t: e, c, A, _ = g.loss(q); rows.append(dict(bets=b, arm=a, every=every, seed=s, who=who, t=t, error=e, A5=A[c < 5e-3].sum()))
            see += [dict(bets=b, arm=a, every=every, **r) for r in M.look(g, path, stem, lam, (300, 1000) if every == 100 else (300, 350, 700, 1000), x)]
d, v = pd.DataFrame(rows), pd.DataFrame(see); S = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/f22" + ("-try" if TRY else ""); d.to_csv(S + "-own.csv", index=False); v.to_csv(S + "-sight.csv", index=False); word = {}
for every in sorted(d.every.unique()):
    for who, when, n in (("net", (960, 980, 1000), "late, latest"), ("net", (280, 290, 300), "early, latest"), ("avg", (960, 980, 1000), "late, averaged")):
        z = d[(d.every == every) & (d.who == who) & d.t.isin(when)]; e = np.log(z.groupby(["bets", "arm", "seed"]).error.mean()).unstack("arm"); m = e.groupby("bets").mean(); q = L.band(m.D - m.A); w = "LEARNING COUNTS" if q[0] <= .65 and q[2] < .85 else "RENEWALS COUNT" if q[0] >= .85 else "size only"
        if n == "late, latest": word[every] = w
        print(f"holds of {every}, {n}: D over A {L.text(q)} = {q[0]:.5f}", w if n == "late, latest" else "", "| A, D", np.exp(m.mean()).round(4).to_dict(), "| by bet", np.exp(m.D - m.A).round(2).to_dict(), "| by seed", [L.text(L.band((e.D - e.A).xs(s, level="seed"))) for s in (1, 2)])
        if n == "late, latest": f = np.array([floor[b][f"{every}@1000"] for b in m.index]); print("   beside: less the exact floor", L.text(L.band(np.log(np.maximum(np.exp(m.D) - f, 1e-4) / np.maximum(np.exp(m.A) - f, 1e-4)))))
if not TRY:
    z = np.log(d[(d.who == "net") & d.t.isin((960, 980, 1000))].groupby(["bets", "arm", "every"]).error.mean()).unstack(["arm", "every"]); print("beside, holds of 350 over holds of 100:", {a: L.text(L.band(z[a, 350] - z[a, 100])) for a in LAM})
print("\nsight by each arm's own credit (hole in brackets)")
for every in sorted(v.every.unique()):
    for a in LAM:
        for t in sorted(v[v.every == every].t.unique()): print(f"  holds of {every}, {a}, pass {t:4d}: {M.show(v[(v.arm == a) & (v.t == t) & (v.every == every)])}")
for every in sorted(v.every.unique()):
    u = v[(v.arm == "A") & (v.t == 1000) & (v.every == every)]; s = u["all shown"].sum() / u["all hole"].sum(); w = "RENEWALS MAKE IT BLIND" if s >= .8 else "LEARNING MAKES IT BLIND" if s <= .6 else "size only"; print(f"LINE 2, holds of {every}: A's sight at 1,000 {s:.3f}", w, "| by bet", (u.groupby("bets")["all shown"].sum() / u.groupby("bets")["all hole"].sum()).round(2).to_dict(), "| by seed", (u.groupby("seed")["all shown"].sum() / u.groupby("seed")["all hole"].sum()).round(2).to_dict())
    print("   both lines:", {("LEARNING COUNTS", "LEARNING MAKES IT BLIND"): "step 3 is early, longer credit waits for a full run", ("RENEWALS COUNT", "RENEWALS MAKE IT BLIND"): "step 3 is late, longer credit goes on the user's list", ("LEARNING COUNTS", "RENEWALS MAKE IT BLIND"): "they disagree, none decides", ("RENEWALS COUNT", "LEARNING MAKES IT BLIND"): "they disagree, none decides"}.get((word[every], w), "at least one is size only: told as sizes, nothing decided"))
