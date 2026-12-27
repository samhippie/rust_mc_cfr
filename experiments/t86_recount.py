"""Topic 86, the coordinator's reading by the plan's lines and amendment 1, written before the first run.
    python experiments/t86_recount.py [HOME]        HOME (else t86) has parts (GAME-ARM, GAME-ARM-more) and games
Error of the latest play: E and A at passes 960, 980, 1,000, B and B2 at 920, 960, 1,000 (the same points of their holds). A game is the mean of its seeds' logs, whatever their number. Bands 90% t over the games."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import b12_lib as L
HOME = sys.argv[1] if len(sys.argv) > 1 else "F:/claude-hdd-scratch/rust_mc_cfr-lab/t86"; ARMS = dict(E=(.045, 100, .05), A=(.09, 100, .05), B=(.045, 200, .05), B2=(.045, 200, .0975)); rows = []
for f in sorted(Path(HOME, "games").glob("*.json")):
    g = L.Game(f); fam = "dice" if "dice" in f.stem else "signal" if "signal" in f.stem else "poker"
    for a, want in ARMS.items():
        for more in ("", "-more"):
            stem = f"{HOME}/parts/{f.stem.replace('thin_', 'thin-')}-{a}{more}"
            if not os.path.exists(stem + ".json"): assert more and not (fam == "dice" and a in ("A", "B2")), stem; continue
            o, x = L.plays(stem, g); assert (o["alpha"], o["every"], o["share"]) == want and (o["rate"], o["end"], o["games"], o["touch"], o["clip"], o["avg"], o["avg_from"], o["noise"]) == (.002, .1, 2000, 1, .2, .99, 200, 1) and not o.get("brake") and not o.get("turned"), (stem, o); hold = want[1]
            for s in sorted({k[1] for k in x}):
                r = dict(game=f.stem, family=fam, arm=a, seed=s)
                for who, name in (("net", "last"), ("avg", "error")):
                    z = [g.parts(x[who, s, t]) for t in ((960, 980, 1000) if hold == 100 else (920, 960, 1000))]; r[name] = np.mean([y[0] for y in z]); r[name + "_end"] = z[-1][0]
                    for w in (0, 1): r |= {f"{name}_{'AB'[w]}{k}": np.mean([y[1 + w][k] for y in z]) for k in range(4)}
                q = L.follow(g, {t: x["net", s, t] for t in range(200, 1001, hold)}, range(200, 1000, hold), hold); r |= dict(share=q["pace"] * o["alpha"], stands=q["stands"], other=q["other"]); rows.append(r)
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t86-own" + ("-try" if len(sys.argv) > 1 else "") + ".csv", index=False); print("games", d.game.nunique(), "| runs", len(d)); kind = d.groupby("game").family.first(); show = lambda z: L.text(L.band(z)) if len(z) > 1 else "-"
for v, name in (("last", "LATEST PLAY (the line)"), ("last_end", "latest play, pass 1,000 alone"), ("error", "averaged weights")):
    e = np.log(d.set_index(["game", "arm", "seed"])[v]).groupby(["game", "arm"]).mean().unstack("arm")[list(ARMS)]; z = e.B2 - e.A; m, w = L.band(z), L.band(e.A - e.E); print(f"\n==== {name}"); print(np.exp(e).round(4).to_string())
    inside, outside = m[1] >= .8 and m[2] <= 1.25, m[2] < .9 or m[1] > 1.11; valid = w[2] < .95 or w[1] > 1.05; word = "ONE DIAL" if inside else ("TWO DIALS, B2 " + ("better" if m[0] < 1 else "worse")) if outside else "undecided"
    print(f"B2 over A {L.text(m)} {word if v == 'last' else ''} | bad cases, apart by more than 1.5: {int((abs(z) > np.log(1.5)).sum())} | by game", np.exp(z).round(2).tolist()); print(f"A over E {L.text(w)} -> {'valid' if valid else 'VOID: the pull does not matter here'}")
    print("beside: B over A", show(e.B - e.A), "| B2 over B", show(e.B2 - e.B), "| B over E", show(e.B - e.E)); [print(f"   {k}: B2 over A {show(z[kind == k])}, A over E {show((e.A - e.E)[kind == k])}, B over A {show((e.B - e.A)[kind == k])}") for k in ("poker", "signal", "dice")]
    x = d.assign(l=np.log(d[v])).groupby(["family", "arm", "game"]).l.var(ddof=1).groupby(["family", "arm"]).mean() ** .5; print("   luck of a run, sd of log:", x.round(2).to_dict())
print("\nbeside, a hold: share of the ask that comes, the target stands, other movement; error's parts, latest: under 0.1%, to 0.5%, to 10%, more")
for (k, a), z in d.groupby(["family", "arm"]): print(f"  {k:7s}{a:3s} {z.share.mean():.2f} {z.stands.mean():.2f} {z.other.mean():.2f} | " + " | ".join(f"way {q} " + " ".join(f"{z[f'last_{q}{i}'].mean() / z['last'].mean():.2f}" for i in range(4)) for q in "AB"))
