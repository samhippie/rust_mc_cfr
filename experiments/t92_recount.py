"""Topic 92, the coordinator's reading by the plan and amendment 1, written before any newly taught value was read.
    python experiments/t92_recount.py          t92/values/PLAYER-BUILD (seven builds a player)
    python experiments/t92_recount.py try      the stored players' own guesses only (known, both seeds, pooled: no lead for 0.89 of S's and 0.95 of KS's hole; credited -0.45 and -0.95)
A place counts if it has a choice, its best move leads the play there by over 0.08 (range 2) and is played under 0.5%. Weight: visits x lead. A guess gives no lead if the credit from it alone (the guess at the next own place, the result where none follows) puts the move level with the play there or below.
Fixed before reading: the share is pooled over bets, weighted by the hole, as in the draft; averaged weights of the value; ordinary loss = mean of guess less result squared over all own places of the fresh games, of `both` for its mean over the foe's cards, never told the card."""
import json, os, sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t92/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); BUILDS = ("on", "held", "apart", "odd", "facts", "wide", "both"); rows = []
def guessed(g, q, V):
    """credit of every move from the guess at the seat's next own place, or the result where none follows"""
    c = g.chances(q); come = [x.prod(1) for x in c]; num, den = np.zeros(g.n * g.A + 1), np.zeros(g.n * g.A + 1)
    for p in (0, 1):
        w = g.way[p]; later = np.cumprod(np.concatenate([np.ones((g.N, 1)), c[p][:, :0:-1]], 1), 1)[:, ::-1]
        for k in range(w.shape[1]):
            aim = g.pay * (1 - 2 * p); 
            if k + 1 < w.shape[1]: on = w[:, k + 1] < g.n * g.A; aim = np.where(on, np.append(V, 0)[np.where(on, w[:, k + 1] // g.A, g.n)], aim)
            z = g.luck * come[1 - p] * later[:, k]; num += np.bincount(w[:, k], z * aim, g.n * g.A + 1); den += np.bincount(w[:, k], z, g.n * g.A + 1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)[:-1].reshape(g.n, g.A)
def share(g, q, W, vis, V):
    U = (W * q).sum(1); i = np.arange(g.n); top = np.where(g.ok, W, -9).argmax(1); lead = W[i, top] - U; m = g.free & (lead > .08) & (q[i, top] < .005); G = guessed(g, q, V); GL = G[i, top] - (G * q).sum(1); w = (vis * lead)[m] / 2
    b4 = np.isin(g.before, (i * g.A + top)[m]); return w.sum(), w[GL[m] <= 0].sum(), (vis * GL)[m].sum() / 2, (vis[b4] * (V - U)[b4] ** 2).sum() / vis[b4].sum()
for b in BETS:
    g = L.Game(f"{H}../b12-f18/games/thin_{b}.json")
    for a in ("S", "KS"):
        for s in (1, 2):
            p = f"{H}{{}}/thin-{b}-{a}-s{s}"; t = np.load(p.format("truth") + ".npz"); q = np.where(g.ok, t["play"], 0); W, vis = g.worths(q); assert abs(vis - t["visits"]).max() < 1e-9 and abs(np.where(g.ok, W - t["move_worth"], 0)).max() < 1e-9
            own = np.fromfile(p.format("own") + ".f64", "<f8").reshape(2, g.n); rows.append((b, a, s, "own", "latest", *share(g, q, W, vis, own[0]), np.nan))
            if TRY: continue
            have = [os.path.exists(p.format("values") + f"-{k}.json") for k in BUILDS]; assert all(have) or (s == 2 and not any(have)), (b, a, s, have)
            for k in BUILDS if all(have) else ():
                j = json.load(open(p.format("values") + f"-{k}.json")); assert j["finite"] and j["weights_finite"] and j["rows"] == ["latest", "averaged"] and j["updates"] == 12800; x = np.fromfile(p.format("values") + f"-{k}.f64", "<f8").reshape(2, g.n)
                for r, V in zip(j["rows"], x): rows.append((b, a, s, k, r, *share(g, q, W, vis, V), j["loss"][r]["all_places"]))
d = pd.DataFrame(rows, columns="bets arm seed build weights hole denied credited off loss".split()); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t92-own" + ("-try" if TRY else "") + ".csv", index=False)
def pool(z, by): u = z.groupby(by)[["hole", "denied", "credited"]].sum(); return pd.DataFrame(dict(denied=u.denied / u.hole, credited=u.credited / u.hole))
print("the players' own guess, both seeds:"); print(pool(d[d.build == "own"], ["arm"]).round(3).to_string())
if TRY: sys.exit()
seeds = sorted(d[d.build != "own"].seed.unique()); own = d[(d.build == "own") & d.seed.isin(seeds)]; print("seeds taught:", seeds, "| own guess of these:", pool(own, ["arm"]).round(3).to_dict("index"))
for wt in ("averaged", "latest"):
    z = d[d.weights.eq(wt) & d.build.isin(BUILDS)]; S, byb = pool(z, ["arm", "build"]), pool(z, ["arm", "bets", "build"]).denied.unstack("build"); print(f"\n==== {wt} weights of the value", "(the lines)" if wt == "averaged" else "(beside)"); word = {}
    print(pd.concat({n: S[n].unstack("arm")[["S", "KS"]] for n in ("denied", "credited")} | {"ordinary loss": z.groupby(["build", "arm"]).loss.mean().unstack("arm")[["S", "KS"]].round(5), "off behind them (rms)": (z.groupby(["build", "arm"]).off.mean() ** .5).unstack("arm")[["S", "KS"]]}, axis=1).loc[list(BUILDS)].round(4).to_string())
    for a in ("S", "KS"):
        o = S.denied[a, "on"]; print(f"{a}: On leaves {o:.3f}", "-> 0.25 OR LESS: a still player and more lessons are the cure, nothing to compare" if o <= .25 else "")
        for ref in ("on", "held"):
            for k in BUILDS:
                if k == ref: continue
                r = S.denied[a, k] / S.denied[a, ref]; low = int((byb.loc[a][k] < byb.loc[a][ref]).sum())
                if ref == "on": word[a, k] = "right" if r <= .6 and low >= 5 else "wrong" if r >= .85 else "size"
                if ref == "on" or k != "on": print(f"   {k:6s} over {ref}: {r:.3f}, lower in {low} of 6 bets", word[a, k] if ref == "on" else "(beside)", "| by bet", byb.loc[a][k].round(2).to_dict() if ref == "on" else "")
    for k in BUILDS[1:]: w = (word["S", k], word["KS", k]); print(f"  {k:6s}:", "GUESSES RIGHT THERE" if w == ("right", "right") else "DOESN'T" if w == ("wrong", "wrong") else f"size only (S {w[0]}, KS {w[1]})")
    for n, arms in (("both arms", ("S", "KS")), ("S", ("S",)), ("KS", ("KS",))):
        l = z[z.arm.isin(arms)].groupby("build").loss.mean(); e = S.denied.unstack("arm")[list(arms)].mean(axis=1); c = l.idxmin(); print(f"SECOND LINE, {n}: lowest ordinary loss {c} leaves {e[c]:.3f}, the best is {e.idxmin()} with {e.min():.3f}:", "that loss can't choose a shape" if e[c] - e.min() >= .2 else "it can, by this line", "" if n == "both arms" else "(beside)", "| order by loss", l.sort_values().index.tolist())
