"""Topic 84, amendment 2: "more passes, once". The coordinator's reading, written before the longer runs.
    python experiments/t84_long_recount.py        t84/long, and that its first 300 passes repeat t84/parts bit for bit
    python experiments/t84_long_recount.py try    the same lines on t84/parts at 280, 290, 300 (known: repair 1.946, N over KS1 1.193)
Errors: seeds by geometric means; parts of the error: seeds by plain means. Bands 90% t over the six games."""
import sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); ARMS = dict(KS1=.1, stays=.1, N=.1); END = (280, 290, 300) if TRY else (980, 990, 1000); rows = []; same = 0
for b in BETS:
    old = b in BETS[:3]; g = L.Game(f"{H}{'t64' if old else 'b11-f14'}/games/thin_{b}.json"); ks = L.plays(f"{H}b11-f14/parts/thin-{b}-KS", g)[1]; p = L.plays(f"{H}t64/parts/thin-{b}-net-0p045" if old else f"{H}b11-f14/parts/thin-{b}-P", g)[1]
    for a, x in (("stored KS", ks), ("stored P", p)):
        for s in (1, 2): e, A, B = g.parts(x["avg", s, 1000]); rows.append(dict(bets=b, arm=a, seed=s, t=1000, who="avg", error=e, A0=A[0], B0=B[0])); e, A, B = g.parts(x["net", s, 1000]); rows.append(dict(bets=b, arm=a, seed=s, t=1000, who="net", error=e, A0=A[0], B0=B[0]))
    for a in ARMS:
        short, y = L.plays(f"{H}t84/parts/thin-{b}-{a}", g); o, x = (short, y) if TRY else L.plays(f"{H}t84/long/thin-{b}-{a}", g); assert o == short and (o["alpha"], o["rate"], o["end"], o["brake"], o["avg_from"]) == (.1, .003, 1, 4, 0) and not o["clip"]
        for k in y: assert (x[k] == y[k]).all(), (b, a, k); same += 1
        for (who, s, t), q in x.items(): e, A, B = g.parts(q); rows.append(dict(bets=b, arm=a, seed=s, t=t, who=who, error=e, A0=A[0], B0=B[0]))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t84-long-own" + ("-try" if TRY else "") + ".csv", index=False); print("policies of the first 300 passes that repeat bit for bit:", same)
for who, name in (("avg", "AVERAGED WEIGHTS (the lines)"), ("net", "latest weights, beside")):
    z = d[(d.who == who) & (d.t.isin(END) | d.arm.str.startswith("stored"))]; e = np.log(z.groupby(["bets", "arm", "seed"]).error.mean()).groupby(["bets", "arm"]).mean().unstack("arm"); r = lambda a, c: L.band(e[a] - e[c]); print(f"\n{name}"); print(np.exp(e).round(4).to_string())
    m, n, k = r("KS1", "stays"), r("N", "KS1"), r("stays", "stored KS"); w = "YES" if m[0] <= 1.25 and m[2] < 1.6 else "NO" if m[0] >= 1.6 else "size only"
    print(f"  repair, KS1 over stays {L.text(m)} {w if who == 'avg' else ''} | by game", np.exp(e.KS1 - e.stays).round(2).to_dict()); print(f"  starting anew, N over KS1 {L.text(n)} {('no worse' if n[0] <= 1.1 else 'worse') if who == 'avg' else ''}"); print(f"  stays over the stored KS {L.text(k)} (over 1.15: read KS1 against the stored KS) | KS1 over the stored KS {L.text(r('KS1', 'stored KS'))} | N over stays {L.text(r('N', 'stays'))}")
    q = z.groupby(["bets", "arm", "seed"])[["A0", "B0"]].mean().groupby(["bets", "arm"]).mean(); print("  part under 0.1%, plain means:", {a: (round(float(q.xs(a, level="arm").A0.mean()), 5), round(float(q.xs(a, level="arm").B0.mean()), 5)) for a in e})
    begin = d[(d.t == 0) & (d.arm == "KS1") & (d.who == who)].groupby("bets")[["A0", "B0"]].mean()
    for v in ("A0", "B0"): x, y = q.xs("KS1", level="arm")[v], begin[v]; print(f"   way {v[0]}: KS1 over its own start {L.text(L.band(np.log(np.maximum(x, 1e-7) / np.maximum(y, 1e-7))))}, less stays {(x - q.xs('stays', level='arm')[v]).mean():.5f}")
print("\nerror by pass, geometric mean over games and seeds"); print(np.exp(np.log(d[~d.arm.str.startswith("stored")].set_index(["who", "arm", "t", "bets", "seed"]).error).groupby(["who", "arm", "t"]).mean().unstack("t")).round(4).to_string())
