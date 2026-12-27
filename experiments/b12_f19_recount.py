"""Follow-up F19 of batch 12, the coordinator's reading by the plan and amendment 1, written before the first run.
    python experiments/b12_f19_recount.py          b12-f19/parts/GAME-S, -RS, -KS, -RSB (RS with the brake, clip on) and games
    python experiments/b12_f19_recount.py try      on topic 85's thin card games: S as S and RS, KS as KS and RSB (known: S goes bad in 7 and 6 of 8 runs, KS in 3 of 16, KS over S 0.160 and 0.751)
Going bad: averaged weights, error of pass 1,000 over that of pass 300 above 1.15. Ratios: averaged weights, mean of passes 800, 900, 1,000, seeds by geometric means, bands 90% t over a kind's four games."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; H = B + ("t85" if TRY else "b12-f19"); rows = []
ARMS = dict(S=(.1, .001, .2, 0), RS=(.1, .003, .2, 0), KS=(.1, .003, 0, 4), RSB=(.1, .003, .2, 4)); AS = dict(S="thin-S", RS="thin-S", KS="thin-KS", RSB="thin-KS")
for f in sorted(Path(H, "games").glob("*.json")):
    g = L.Game(f); kind = "signal" if "signal" in f.stem else "leduc"
    for a, want in ARMS.items():
        o, x = L.plays(f"{H}/parts/{f.stem}-{AS[a] if TRY else a}", g); assert TRY or (o["alpha"], o["rate"], o["clip"], o["brake"]) == want, (f.stem, a, o); assert (o["share"], o["end"], o["avg"], o["avg_from"], o["noise"], o["games"]) == (.05, .1, .99, 200, 1, 2000 if kind == "signal" else 400), (f.stem, a, o)
        for (who, s, t), q in x.items():
            if t % 100 == 0 and t: e, A, C = g.parts(q); rows.append(dict(kind=kind, game=f.stem, arm=a, seed=s, who=who, t=t, error=e, A0=A[0], B0=C[0]))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b12-f19-own" + ("-try" if TRY else "") + ".csv", index=False); assert d.groupby("kind").game.nunique().eq(4).all() and d.groupby(["game", "arm"]).seed.nunique().eq(2).all()
for who, name in (("avg", "AVERAGED WEIGHTS (the lines)"), ("net", "latest weights, beside")):
    print(f"\n==== {name}"); p = d[d.who == who].set_index(["kind", "game", "arm", "seed", "t"]).error; q = np.log(p.xs(1000, level="t") / p.xs(300, level="t")); e = np.log(d[(d.who == who) & d.t.isin((800, 900, 1000))].groupby(["kind", "game", "arm", "seed"]).error.mean()).groupby(["kind", "game", "arm"]).mean().unstack("arm")[list(ARMS)]; print(np.exp(e).round(4).to_string())
    for k in ("signal", "leduc"):
        n = (q.xs(k) > np.log(1.15)).groupby("arm").sum(); ok = n.S >= 4; print(f"\n{k}: runs of 8 that go bad:", {a: int(n[a]) for a in ARMS}, "| S goes bad in at least half:", bool(ok), "->", {a: "keeps from going bad" if n[a] <= 2 else "doesn't" for a in ARMS if a != "S"} if ok else "NO WORD for this kind"); print("   error at 1,000 over 300:", {a: L.text(L.band(q.xs(k).xs(a, level="arm").groupby("game").mean())) for a in ARMS})
        z = e.xs(k); r = lambda a, c: L.band(z[a] - z[c]); w = lambda m, no: "YES" if m[0] <= .8 and m[2] < 1 else "NO" if m[0] >= no else "size only"
        for a, c, no, what in (("RS", "S", .95, "the rate helps"), ("KS", "RS", .9, "the brake in the clip's place belongs"), ("RSB", "RS", None, "beside: the brake alone"), ("KS", "RSB", None, "beside: taking the clip off"), ("KS", "S", None, "beside: all three"), ("RSB", "S", None, "beside: rate and brake with the clip")): m = r(a, c); print(f"   {what}: {a} over {c} {L.text(m)} {w(m, no) if no and who == 'avg' else ''} by game {np.exp(z[a] - z[c]).round(2).tolist()}")
    print("\nerror by pass"); print(np.exp(np.log(p).groupby(["kind", "arm", "t"]).mean().unstack("t")).round(4).to_string()); print("part under 0.1%, plain means, way A / B, pass 1,000:", {k: (round(float(v.A0), 4), round(float(v.B0), 4)) for k, v in d[(d.who == who) & (d.t == 1000)].groupby(["kind", "arm"])[["A0", "B0"]].mean().iterrows()})
