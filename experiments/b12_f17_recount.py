"""Follow-up F17 of batch 12, the coordinator's reading by amendment 1, written before the first run.
    python experiments/b12_f17_recount.py          b12-f17/parts/thin-BETS-from100, -from300, -from1000, -new, and trunks/thin-BETS-P
    python experiments/b12_f17_recount.py try      the same on topic 84's longer runs, six bets: stays as from100, KS1 as from1000 and from300, N as new (known at 1,000: stays over KS1 1/1.252, N over KS1 0.948)
Errors: seeds by geometric means; parts of the error: plain means. Bands 90% t over the bets."""
import sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2") if TRY else ("3_2", "2_1", "3_1", "4_1"); ARMS = ("from100", "from300", "from1000", "new"); rows = []
for b in BETS:
    g = L.Game(f"{B}{'b12-f17' if not TRY else 't64' if b in BETS[:3] else 'b11-f14'}/games/thin_{b}.json")
    for a in ARMS:
        o, x = L.plays(f"{B}t84/long/thin-{b}-{dict(from100='stays', from300='KS1', from1000='KS1', new='N')[a]}" if TRY else f"{B}b12-f17/parts/thin-{b}-{a}", g); assert (o["alpha"], o["share"], o["rate"], o["end"], o["brake"], o["avg"], o["avg_from"], o["games"], o["noise"], o["turned"]) == (.1, .05, .003, 1, 4, .99, 0, 2000, 1, 0) and not o["clip"]
        if not TRY and a != "new":
            o, y = L.plays(f"{B}b12-f17/trunks/thin-{b}-P", g); t = int(a[4:]); assert (o["alpha"], o["share"], o["rate"], o["end"], o["brake"], o["clip"], o["avg_from"], o["games"]) == (.045, .05, .001, .1, 0, .2, 200, 2000)
            for s in (1, 2): assert abs(x["net", s, 0] - y["net", s, t]).max() <= 1e-12, (b, a)
        for (who, s, t), q in x.items(): e, A, C = g.parts(q); rows.append(dict(bets=b, arm=a, seed=s, t=t, who=who, error=e, A0=A[0], B0=C[0]))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b12-f17-own" + ("-try" if TRY else "") + ".csv", index=False); END = {300: (280, 290, 300), 1000: (980, 990, 1000)}
def table(who, T): return np.log(d[(d.who == who) & d.t.isin(T)].groupby(["bets", "arm", "seed"]).error.mean()).groupby(["bets", "arm"]).mean().unstack("arm")[list(ARMS)]
def says(m): return "START EARLY" if m[0] <= .85 and m[2] < 1 else "START LATE" if m[0] >= 1.15 and m[1] > 1 else "THE START HARDLY MATTERS" if m[1] >= .85 and m[2] <= 1.15 else "size only"
for who, name in (("avg", "AVERAGED (the line)"), ("net", "latest, beside")):
    for at, T in END.items():
        e = table(who, T); r = lambda a, c: L.band(e[a] - e[c]); m = r("from100", "from1000"); print(f"\n==== {name}, at pass {at}{' (THE LINE)' if (who, at) == ('avg', 300) else ' (second reading)' if who == 'avg' else ''}"); print(np.exp(e).round(4).to_string())
        print(f"  from 100 over from 1,000: {L.text(m)} {says(m)} | by bet", np.exp(e.from100 - e.from1000).round(2).to_dict()); print(f"  from 100 over new weights: {L.text(r('from100', 'new'))} (at most 1.15: no lasting harm) | from 300 over from 1,000 {L.text(r('from300', 'from1000'))} | from 100 over from 300 {L.text(r('from100', 'from300'))} | new over from 1,000 {L.text(r('new', 'from1000'))}")
        q = d[(d.who == who) & d.t.isin(T)].groupby(["arm", "bets"])[["A0", "B0"]].mean().groupby("arm").mean(); print("  part under 0.1%, plain means, way A / B:", {a: (round(float(q.A0[a]), 5), round(float(q.B0[a]), 5)) for a in ARMS})
for who in ("avg", "net"):
    print(f"\n{who}: error by pass, geometric mean"); print(np.exp(np.log(d[d.who == who].set_index(["arm", "t", "bets", "seed"]).error).groupby(["arm", "t"]).mean().unstack("t")).loc[list(ARMS)].round(4).to_string()); print("from 100 over from 1,000 by pass:", {t: L.text(L.band(table(who, (t,)).eval("from100 - from1000"))) for t in (100, 200, 300, 400, 500, 600, 800, 1000)})
