"""Topic 85, the coordinator's reading by the plan's lines and amendments 1 to 3, written before the first run.
    python experiments/t85_recount.py [HOME]        HOME (else t85) has parts and games; stored: S with 5 ranks from t64 and t87, S and KS with 20 ranks from t64 and b11-f14
Value of a run: averaged weights, mean of passes 800, 900 and 1,000, both seats, share of the payoff range; of a cell: mean of its seeds' logs. Bands 90% t over games."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; HOME = sys.argv[1] if len(sys.argv) > 1 else H + "t85"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); OLD = BETS[:3]; ARMS = {(.1, .001, .2, 0): "S", (.1, .003, 0, 4): "KS"}
there = lambda *x: next(f for f in x if os.path.exists(f)); G, rows = {}, []


def take(game, path, stem, arm, ways, games):
    g = G.setdefault(path, L.Game(path)); o, x = L.plays(stem, g); assert ARMS[o["alpha"], o["rate"], o["clip"] or 0, o.get("brake") or 0] == arm and o["games"] in games and (o["end"], o["share"], o["every"], o["avg"], o["avg_from"], o["noise"]) == (.1, .05, 100, .99, 200, 1) and not o.get("turned"), (stem, o)
    for s in (1, 2):
        r = dict(game=game, ways=ways, arm=arm, seed=s, places=g.n, games=o["games"])
        for who, name in (("avg", "error"), ("net", "last")):
            z = [g.parts(x[who, s, t]) for t in (800, 900, 1000)]; r[name] = np.mean([y[0] for y in z])
            for w in (0, 1): r |= {f"{name}_{'AB'[w]}{k}": np.mean([y[1 + w][k] for y in z]) for k in range(4)}
        f = L.follow(g, {t: x["net", s, t] for t in range(300, 1001, 100)}, range(300, 1000, 100)); r |= dict(share=f["pace"] * o["alpha"], stands=f["stands"]); rows.append(r)


for b in BETS:
    five, twenty = there(f"{H}t64/games/thick_{b}.json", f"{H}t87/games/thick_{b}.json"), there(f"{H}t64/games/thin_{b}.json", f"{H}b11-f14/games/thin_{b}.json")
    take(b, five, f"{H}t87/parts/few-{b}-S", "S", "five few", (2000,)); take(b, five, f"{H}t64/parts/thick-{b}-net-0p1" if b in OLD else f"{H}t87/parts/many-{b}-S", "S", "five many", (50000,))
    take(b, twenty, f"{H}t64/parts/thin-{b}-net-0p1" if b in OLD else f"{H}b11-f14/parts/thin-{b}-S", "S", "twenty few", (2000,)); take(b, twenty, f"{H}b11-f14/parts/thin-{b}-KS", "KS", "twenty few", (2000,))
    for w, n in (("few", 2000), ("many", 50000)): take(b, five, f"{HOME}/parts/{w}-{b}-KS", "KS", f"five {w}", (n,))
for f in sorted(Path(HOME, "games").glob("*.json")):
    for w, n in (("thin", (400,) if "leduc" in f.stem else (2000,)), ("thick", (49880,))):
        for a in ("S", "KS"): take(f.stem, str(f), f"{HOME}/parts/{f.stem}-{w}-{a}", a, w, n)
d = pd.DataFrame(rows); d["kind"] = np.where(d.ways.isin(["thin", "thick"]), np.where(d.game.str.contains("leduc"), "leduc", np.where(d.game.str.contains("signal"), "signal", "other")), "poker"); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t85-own" + ("-try" if len(sys.argv) > 1 else "") + ".csv", index=False)
fresh = d[d.kind != "poker"]; assert fresh.game.nunique() == 8 and (fresh.groupby(["game", "ways", "arm"]).size() == 2).all()
pd.set_option("display.width", 250)
for v in ("error", "last"):
    e = np.log(d.set_index(["game", "ways", "arm", "seed"])[v]).groupby(["game", "ways", "arm"]).mean().unstack("arm"); r = (e.KS - e.S).unstack("ways"); s = e.S.unstack("ways"); f, p = r.dropna(subset=["thin"]), r.dropna(subset=["five few"]); kind = np.where(f.index.str.contains("leduc"), "leduc", "signal"); show = lambda z: L.text(L.band(z))
    print(f"\n==== {'AVERAGED WEIGHTS (the lines)' if v == 'error' else 'latest weights, beside'}"); t = np.exp(e.unstack("ways")); t.columns = [f"{a} {w}" for a, w in t.columns]; print(t.loc[f.index].dropna(axis=1, how="all").round(4).to_string()); print(t.loc[p.index].dropna(axis=1, how="all").round(4).to_string())
    a, b, c = L.band(f.thin - f.thick), L.band(f.thin), L.band(p["five few"] - p["twenty few"]); worse = int((f.thin > np.log(1.15)).sum()); dull = L.band(s.thin.dropna() - s.thick.dropna())
    one = "YES" if a[0] <= .8 and a[2] < 1 else "NO" if a[0] >= .95 else "size only"; two = "YES" if b[0] <= .85 and b[2] < 1 and worse <= 1 else "NO" if b[0] >= .95 else "size only"; three = "YES" if c[0] >= 1.3 and c[1] > 1 else "NO" if c[0] <= 1.1 else "size only"
    say = lambda w: w if v == "error" else ""
    print(f"S, thin over thick {L.text(dull)}: {'room to gain' if dull[0] >= 1.5 else 'NO VERDICT on thin practice (at least 1.5 wanted)'}")
    print(f"thin practice decides: (KS over S, thin) over (KS over S, thick) {L.text(a)} {say(one)}"); print(f"the three first: KS over S, thin {L.text(b)}, games over 1.15: {worse} {say(two)} | thick {show(f.thick)}")
    for k in ("signal", "leduc"): z = f[kind == k]; print(f"   {k}: thin {show(z.thin)}, thick {show(z.thick)}, ratio {show(z.thin - z.thick)}")
    print(f"many places decide: (KS over S, 5 ranks) over (KS over S, 20 ranks), 2,000 games {L.text(c)} {say(three)} | KS over S: 5 ranks {show(p['five few'])}, 20 ranks {show(p['twenty few'])}, 5 ranks at 50,000 {show(p['five many'])}"); print(f"   beside, poker with 5 ranks: 2,000 over 50,000 {show(p['five few'] - p['five many'])}")
    if v == "error":                                                      # amendment 3
        q, k = L.band(p["five few"] - p["five many"]), L.band(p["five few"])[0]; few = q[0] <= .8 and q[2] < 1
        print("   SAYS:", "many places " + ("DECIDE" if k > .85 else "ADD TO IT") if three == "YES" else "", "| no, no: " + ("few games, but only in poker" if few else "the kind of game") if one == three == "NO" else "", "| words:", one, two, three)
    x = d.pivot_table(index=["kind", "ways", "arm", "game"], columns="seed", values=v); print("   luck of a run, sd of log:", ((np.log(x[1] / x[2]) ** 2 / 2).groupby(["kind", "ways", "arm"]).mean() ** .5).round(2).to_dict())
print("\nshare of the ask in 100 passes, the target stands; error's parts, averaged weights: under 0.1%, to 0.5%, to 10%, more")
for (k, w, a), z in d.groupby(["kind", "ways", "arm"]): print(f"  {k:7s}{w:11s}{a:3s} {z.share.mean():.2f} {z.stands.mean():.2f} | " + " | ".join(f"way {q} " + " ".join(f"{z[f'error_{q}{i}'].mean() / z.error.mean():.2f}" for i in range(4)) for q in "AB"))
