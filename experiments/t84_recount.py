"""Topic 84, the coordinator's reading by the plan's lines and amendment 1, written before the first branch.
    python experiments/t84_recount.py [FOLDER]        t84/parts (branches), stored KS from b11-f14/parts, P of pass 1,000 from the branches' own start and from the stored files
Pace: b12_lib.follow over passes 100 to 300. Error: averaged weights, mean of passes 280, 290, 300. A game is the mean of its seeds' logs, bands 90% t over the games."""
import os, sys
import numpy as np, pandas as pd
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); FIRST = lambda *x: next(f for f in x if os.path.exists(f))
#        pull rate games clip brake noise touch
ARMS = dict(slow=(.045, 1e-5, 2000, .2, 0, 1, 1), goes=(.045, 1e-4, 2000, .2, 0, 1, 1), P1=(.045, .001, 2000, .2, 0, 1, 1), R=(.045, .002, 2000, .2, 0, 1, 1), G=(.045, .001, 8000, .2, 0, 1, 1), GR=(.045, .002, 8000, .2, 0, 1, 1), N0=(.045, .001, None, .2, 0, 0, 0),
            S1=(.1, .001, 2000, .2, 0, 1, 1), KS1=(.1, .003, 2000, 0, 4, 1, 1), stays=(.1, .003, 2000, 0, 4, 1, 1), eased=(.045, .003, 2000, 0, 4, 1, 1), N=(.1, .003, 2000, 0, 4, 1, 1))
PARTS = sys.argv[1] if len(sys.argv) > 1 else H + "t84/parts"                 # another folder only for a try with made-up parts
rows = []
for b in BETS:
    g = L.Game(FIRST(f"{H}t64/games/thin_{b}.json", f"{H}b11-f14/games/thin_{b}.json")); trunk = {}
    for a, stem in (("P", FIRST(f"{H}t64/parts/thin-{b}-net-0p045.json", f"{H}b11-f14/parts/thin-{b}-P.json")), ("KS", f"{H}b11-f14/parts/thin-{b}-KS.json")):
        _, x = L.plays(stem[:-5], g); trunk[a] = x
        for s in (1, 2): rows.append(dict(bets=b, arm=f"stored {a}", seed=s, error=g.loss(x["avg", s, 1000])[0], last=g.loss(x["net", s, 1000])[0]))
    for a, want in ARMS.items():
        stem = f"{PARTS}/thin-{b}-{a}"
        if not os.path.exists(stem + ".csv"): print("not there:", b, a); continue
        o, x = L.plays(stem, g); assert (o["alpha"], o["rate"], o["games"] if o["noise"] else None, o["clip"] or 0, o["brake"], o["noise"], o["touch"]) == want and (o["end"], o["share"], o["every"], o["avg"], o["avg_from"]) == (1, .05, 100, .99, 0) and not o["turned"], (b, a, o)
        steps = pd.read_csv(stem + ".steps.csv"); assert sorted(steps.columns)[:1] and set(steps["seed"]) == {1, 2}; size = [c for c in steps if c not in ("pass", "seed", "t", "game")]
        for s in (1, 2):
            if a != "N": away = abs(x["net", s, 0] - trunk["KS" if a in ("stays", "eased") else "P"]["net", s, 1000]).max(); assert away < 1e-6, (b, a, s, away)
            f = L.follow(g, {t: x["net", s, t] for t in (100, 200, 300)}, (100, 200)); r = dict(bets=b, arm=a, seed=s, pace=f["pace"], share=f["pace"] * want[0], stands=f["stands"], other=f["other"])
            for who, name in (("avg", "error"), ("net", "last")):
                z = [g.parts(x[who, s, t]) for t in (280, 290, 300)]; r[name] = np.mean([y[0] for y in z])
                for w in (0, 1): r |= {f"{name}_{'AB'[w]}{k}": np.mean([y[1 + w][k] for y in z]) for k in range(4)}
            for c in size: v = steps[(steps.seed == s)]; r[f"step {c}"] = v[c].iloc[100:].mean()              # passes 101 to 300
            rows.append(r)
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t84-own" + ("-try" if len(sys.argv) > 1 else "") + ".csv", index=False); have = set(d.arm)
print(d.groupby("arm")[[c for c in d if c not in ("bets", "arm", "seed") and "_" not in c]].mean().reindex([a for a in ["stored P", "stored KS", *ARMS] if a in have]).round(4).to_string())


def ratio(a, c, v):
    x, y = (np.log(d[d.arm == k].set_index(["bets", "seed"])[v].clip(lower=1e-7)).groupby("bets").mean() for k in (a, c)); return (x - y).dropna()


def line(name, a, c, v, yes, no, up):
    """up: a yes is a large ratio. A yes needs its whole band on the near side of the `no` mark"""
    if not {a, c} <= have: return print(f"  {name}: not there") or ("", None)
    z = ratio(a, c, v); m = L.band(z); good = (m[0] >= yes and m[1] > no) if up else (m[0] <= yes and m[2] < no); bad = m[0] <= no if up else m[0] >= no; w = "YES" if good else "NO" if bad else "size only"
    print(f"  {name}: {a} over {c} in {v} {L.text(m)} -> {w} | by game", np.exp(z).round(2).to_dict()); return w, m


print("\nTHE LINES"); luck, n0 = line("luck", "N0", "P1", "pace", 2, 1.5, True); more, gg = line("more games", "G", "P1", "pace", 1.4, 1.15, True)
if luck == "NO" and more == "YES": z = L.band(ratio("G", "N0", "pace")); print("   both: G over N0", L.text(z), "-> look for an error" if z[1] > 1 else "-> size only for both")
for c in [c for c in d if c.startswith("step ")]: print(f"   {c}:", ", ".join(f"{a} over P1 {L.text(L.band(ratio(a, 'P1', c)))}" for a in ("N0", "G", "R", "GR") if a in have))
if {"slow", "goes"} <= have:
    p = d[d.arm.isin(["slow", "goes"])].groupby(["arm", "bets"]).pace.mean().unstack("bets"); print("  small steps, paces:", p.round(3).to_dict("index"))
    if (d[d.arm.isin(["slow", "goes"])].pace > 0).all(): z = L.band(ratio("goes", "slow", "pace")); q = np.log10(z); print(f"   power of the rate {q[0]:.2f} ({q[1]:.2f} to {q[2]:.2f}) ->", "YES" if q[0] >= .8 and q[1] > .5 else "NO" if q[0] <= .5 else "size only")
    else: print("   a pace at or below zero: pool both arms over the games by hand (amendment 1, point 4)")
drift = ratio("stays", "stored KS", "error") if "stays" in have else None
if drift is not None:
    m = L.band(drift); print("  stays over the stored KS (averaged, pass 1,000):", L.text(m)); base = "stays" if m[0] <= 1.15 else "stored KS"; w, _ = line("repair", "KS1", base, "error", 1.25, 1.6, False)
    if base != "stays" and w == "NO": print("   read against the stored KS a no doesn't count: size only")
    z = ratio("KS1", "stored P", "error"); print("   bad cases, KS1 above the averaged P of pass 1,000:", int((z > 0).sum()), "of", len(z), "| stored P over stored KS", L.text(L.band(ratio("stored P", "stored KS", "error"))), "| goes over stays", L.text(L.band(ratio("goes", "stays", "error"))))
    line("easing", "eased", "stays", "error", 1.2, 1.4, False)
print("  lost moves, averaged weights (the line needs both ways):", " ".join(line(f"way {w}", "KS1", "goes", f"error_{w}0", .5, .8, False)[0] for w in "AB")); print("   latest weights, beside:", [L.text(L.band(ratio("KS1", "goes", f"last_{w}0"))) for w in "AB"])
if "N" in have: print("  starting anew: N over KS1, averaged", L.text(L.band(ratio("N", "KS1", "error"))), "| latest", L.text(L.band(ratio("N", "KS1", "last"))), "(at most 1.1: no worse)")
print("\nBESIDE, error (averaged | latest)")
for a, c in (("GR", "R"), ("G", "P1"), ("N0", "P1"), ("R", "P1"), ("S1", "P1"), ("KS1", "S1"), ("KS1", "P1"), ("S1", "stays"), ("KS1", "goes"), ("P1", "goes")):
    if {a, c} <= have: print(f"  {a} over {c}:", L.text(L.band(ratio(a, c, "error"))), "|", L.text(L.band(ratio(a, c, "last"))))
for v, name in (("error", "averaged"), ("last", "latest")):
    print(f"\nparts of the error, {name}: under 0.1%, to 0.5%, to 10%, more")
    for a in [a for a in ARMS if a in have]: z = d[d.arm == a]; print(f"  {a:6s}{z[v].mean():.4f} ", " | ".join(f"way {w} " + " ".join(f"{z[f'{v}_{w}{k}'].mean():.4f}" for k in range(4)) for w in "AB"))
r = {a: d[d.arm == a].pivot(index="bets", columns="seed", values=v) for v in ("error",) for a in ARMS if a in have}; print("\nluck of a run, sd of log error:", {a: round(float(((np.log(x[1] / x[2]) ** 2).mean() / 2) ** .5), 2) for a, x in r.items()})
