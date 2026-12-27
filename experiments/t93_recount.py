"""Topic 93, the coordinator's reading by the plan and amendment 1, written before the first run.
    python experiments/t93_recount.py          t93/parts/GAME-S, -RS, -KS (six thin dice games, two seeds) and t93/raw (tables), if there
    python experiments/t93_recount.py try      the same code on F19's signal and Leduc games (known: RS over S 0.23 and 0.77, KS over RS 0.95 and 0.92)
Error over the payoff range, averaged weights, mean of passes 800, 900, 1,000; seeds by geometric means, bands 90% t over games."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/" + ("b12-f19" if TRY else "t93"); rows = []; ARMS = dict(S=(.1, .001, .2, 0), RS=(.1, .003, .2, 0), KS=(.1, .003, 0, 4))
for f in sorted(Path(H, "games").glob("*.json")):
    g = L.Game(f); kind = "signal" if "signal" in f.stem else "leduc" if "leduc" in f.stem else "dice"
    for a, want in ARMS.items():
        o, x = L.plays(f"{H}/parts/{f.stem}-{a}", g); assert (o["alpha"], o["rate"], o["clip"], o["brake"]) == want and (o["share"], o["end"], o["avg"], o["avg_from"], o["noise"], o["every"]) == (.05, .1, .99, 200, 1, 100) and (TRY or o["games"] == 2000), (f.stem, a, o)
        for (who, s, t), q in x.items():
            if t % 100 == 0 and t: e, c, A, C = g.loss(q); rows.append(dict(kind=kind, game=f.stem[:40], arm=a, seed=s, who=who, t=t, error=e, A0=A[c < 1e-3].sum(), B0=C[c < 1e-3].sum(), A5=A[c < 5e-3].sum(), B5=C[c < 5e-3].sum()))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t93-own" + ("-try" if TRY else "") + ".csv", index=False); assert TRY or d.game.nunique() == 6; assert d.groupby(["game", "arm"]).seed.nunique().eq(2).all()
for who, name in (("avg", "AVERAGED (the lines)"), ("net", "latest, beside")):
    for k, z in d[d.who == who].groupby("kind"):
        e = np.log(z[z.t.isin((800, 900, 1000))].groupby(["game", "arm", "seed"]).error.mean()).unstack("arm")[list(ARMS)]; m = e.groupby("game").mean(); r = lambda a, c: L.band(m[a] - m[c]); print(f"\n==== {name}, {k}"); print(np.exp(m).round(4).to_string())
        harm = lambda q: " HARMFUL" if q[1] > 1 else ""; A, R, B = r("KS", "S"), r("RS", "S"), r("KS", "RS")
        w = ("yes" if A[0] <= .9 and A[2] < 1 else "no" if A[0] >= .95 else "size only", "yes" if R[0] <= .8 and R[2] < 1 else "no" if R[0] >= .95 else "size only", "yes" if B[0] <= .8 and B[2] < 1 else "no" if B[0] >= .9 else "size only")
        for n, q, v, a, c in (("ALL THREE, KS over S", A, w[0], "KS", "S"), ("THE RATE, RS over S", R, w[1], "RS", "S"), ("THE BRAKE FOR THE CLIP, KS over RS", B, w[2], "KS", "RS")): y = e[a] - e[c]; print(f"{n}: {L.text(q)} = {q[0]:.4f} {v.upper() + harm(q) if who == 'avg' else ''} | by game {np.exp(m[a] - m[c]).round(2).tolist()} | lower in {int((y < 0).sum())} of {len(y)} | by seed", [L.text(L.band(y.xs(s, level='seed'))) for s in (1, 2)], "| without one game", np.exp([(m[a] - m[c]).drop(i).mean() for i in m.index]).round(2).tolist())
        if who == "avg": print("OUTCOME:", {("yes", "yes"): "dice are like poker: all three", ("yes", "no"): "dice are like cards: pull and rate"}.get((w[0], w[2]), "dice stay with the pull alone" if w[0] == "no" else "size only"))
        p = z.set_index(["game", "seed", "arm", "t"]).error; b = (p.xs(1000, level="t") / p.xs(300, level="t")).unstack("arm"); print("runs that go bad (over 1.15 times pass 300):", (b > 1.15).sum().to_dict(), "of", len(b), "| luck of a run", {a: round(float(e[a].groupby("game").var(ddof=1).mean() ** .5), 2) for a in ARMS})
        print("error by pass:"); print(np.exp(np.log(p).groupby(["arm", "t"]).mean().unstack("t")).round(4).to_string()); print("plain means at 800 to 1,000:"); print(z[z.t.isin((800, 900, 1000))].groupby("arm")[["error", "A0", "B0", "A5", "B5"]].mean().round(4).to_string())
