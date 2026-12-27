"""Topic 87, the coordinator's reading by the plan's lines, written before the first run.
    python experiments/t87_recount.py try        stored thin and thick poker, three bets, P and S (known from the critic: share 0.24 and 0.17, stands 0.39 and 0.70; parts of thin P under 0.1%: 0.39 and 0.18)
    python experiments/t87_recount.py            with t87/parts
Corners: few = 5 ranks, 2,000 games; many = 5 ranks, 50,000; thin = 20 ranks, 2,000 (stored). Share = pull x pace over passes 300 to 1,000; error = averaged weights, mean of passes 800, 900, 1,000, latest beside. A game is the mean of its seeds' logs."""
import sys, os
import numpy as np, pandas as pd
import b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; TRY = sys.argv[1:] == ["try"]; OLD = ("1_1", "1_2", "2_4"); BETS = OLD if TRY else OLD + ("1_4", "3_3", "2_2"); PULL = dict(P=.045, S=.1); GAMES = dict(few=2000, many=50000, thin=2000)
first = lambda *x: next(f for f in x if os.path.exists(f))


def where(corner, b, a):
    old = f"{H}t64/parts/{'thin' if corner == 'thin' else 'thick'}-{b}-net-{'0p045' if a == 'P' else '0p1'}"
    if corner == "thin": return first(f"{H}t64/games/thin_{b}.json", f"{H}b11-f14/games/thin_{b}.json"), old if b in OLD else f"{H}b11-f14/parts/thin-{b}-{a}"
    return first(f"{H}t64/games/thick_{b}.json", f"{H}t87/games/thick_{b}.json"), old if corner == "many" and b in OLD else f"{H}t87/parts/{corner}-{b}-{a}"


rows = []
for corner in ("many", "thin") if TRY else ("few", "many", "thin"):
    for b in BETS:
        g = L.Game(where(corner, b, "P")[0]); assert g.n == (4880 if corner == "thin" else 320)
        for a in "PS":
            o, x = L.plays(where(corner, b, a)[1], g); assert (o["alpha"], o["games"], o["rate"], o["end"], o["clip"], o["share"], o["every"], o["avg"], o["avg_from"]) == (PULL[a], GAMES[corner], .001, .1, .2, .05, 100, .99, 200) and not o.get("brake") and not o.get("turned"), (corner, b, a, o)
            for s in (1, 2):
                f = L.follow(g, {t: x["net", s, t] for t in range(300, 1001, 100)}, range(300, 1000, 100)); r = dict(corner=corner, bets=b, arm=a, seed=s, share=f["pace"] * o["alpha"], pace=f["pace"], stands=f["stands"], other=f["other"], moves=f["moves"])
                for who, name in (("avg", "error"), ("net", "last")):
                    z = [g.parts(x[who, s, t]) for t in (800, 900, 1000)]; r[name] = np.mean([y[0] for y in z])
                    for w in (0, 1): r |= {f"{name}_{'AB'[w]}{k}": np.mean([y[1 + w][k] for y in z]) for k in range(4)}
                rows.append(r)
d = pd.DataFrame(rows); d.to_csv(f"C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t87-own{'-try' if TRY else ''}.csv", index=False)
m = lambda c, a, v: np.log(d[(d.corner == c) & (d.arm == a)].set_index(["bets", "seed"])[v]).groupby("bets").mean()
print("means over bets and seeds"); print(d.groupby(["corner", "arm"])[["share", "stands", "other", "moves", "error", "last"]].mean().round(4).to_string())
for v in ("last", "error"):
    print(f"\nparts of the error, {'latest' if v == 'last' else 'averaged'} weights: under 0.1%, to 0.5%, to 10%, more")
    for (c, a), z in d.groupby(["corner", "arm"]): print(f"  {c:5s}{a}", "| ".join(f"way {w} " + " ".join(f"{z[f'{v}_{w}{k}'].mean() / z[v].mean():.2f}" for k in range(4)) for w in "AB"))
if TRY:
    print("known product, many over thin, pull 0.045, three bets:", L.text(L.band(m("many", "P", "share") - m("thin", "P", "share"))))
else:
    g, p = L.band(m("many", "P", "share") - m("few", "P", "share")), L.band(m("few", "P", "share") - m("thin", "P", "share")); print("\nTHE LINES, pull 0.045"); print("  g, games: ", L.text(g)); print("  p, places:", L.text(p))
    print("  SAYS:", "FEW GAMES make it creep" if g[0] >= 1.3 and g[1] > 1 and p[0] <= 1.15 else "MANY PLACES make it creep" if p[0] >= 1.3 and p[1] > 1 and g[0] <= 1.15 else "sizes only")
    st = d[(d.corner == "few") & (d.arm == "P")].stands.mean(); e = L.band(m("few", "S", "error") - m("few", "P", "error")); ok = (.8 <= p[0] <= 1.25, st >= .6, e[0] <= .85 and e[2] < 1)
    print(f"  stand-in: p in 0.8 to 1.25 {ok[0]} | the target stands {st:.2f}, at least 0.6 {ok[1]} | S over P in error {L.text(e)} {ok[2]} ->", "A CHEAPER STAND-IN" if all(ok) else "later tests stay with 20 ranks")
    print("\nbeside:"); [print(f"  {t}", L.text(L.band(x))) for t, x in (("pull 0.1: games", m("many", "S", "share") - m("few", "S", "share")), ("pull 0.1: places", m("few", "S", "share") - m("thin", "S", "share")), ("many over thin, pull 0.045", m("many", "P", "share") - m("thin", "P", "share")), ("S over P in error, many", m("many", "S", "error") - m("many", "P", "error")), ("S over P in error, thin", m("thin", "S", "error") - m("thin", "P", "error")))]
    print(d[d.arm == "P"].groupby(["bets", "corner"]).share.mean().unstack().round(3).to_string())
