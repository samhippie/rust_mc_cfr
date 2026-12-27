"""Follow-up F18 of batch 12, the coordinator's reading by amendments 1 to 3, written before the first run.
    python experiments/b12_f18_recount.py          b12-f18/parts/thin-BETS-S-l0, -KS-l0 (seeds 1, 2), -S-l95 (seed 1): 12,080 places, the first 4,880 are the poker's own and the rest have one move
    python experiments/b12_f18_recount.py try      the same lines on stored runs without empty moves: S and KS (known from F14: KS over S 0.53), and S's seed 1 as control
Error: over the payoff range, latest weights, mean of passes 960, 980, 1,000 (the line, as in F14); averaged weights beside. Seeds by geometric means, parts by plain means, bands 90% t over the six bets."""
import json, os, sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); END = (960, 980, 1000); rows = []
WANT = dict(S=(.1, .05, .001, .1, .2, 0, .99, 200, 2000, 1), KS=(.1, .05, .003, .1, 0, 4, .99, 200, 2000, 1)); KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise")
def read(stem, g):
    j = json.load(open(stem + ".json")); n = j["infosets"]; x = np.memmap(stem + ".f64", "<f8", "r").reshape(len(j["index"]), n, g.A); assert n in (g.n, 12080)
    if n > g.n: assert (np.asarray(x[-1][g.n:]).max(1) == 1).all() and (np.asarray(x[-1][g.n:]).sum(1) == 1).all()
    return j, {tuple(k): np.where(g.ok, x[i][:g.n], 0) for i, k in enumerate(j["index"])}
def stored(b, a):
    s = f"{B}b11-f14/parts/thin-{b}-{a}"; return s if os.path.exists(s + ".json") else f"{B}t64/parts/thin-{b}-net-0p1"
for b in BETS:
    g = L.Game(f"{B}{'t64' if b in BETS[:3] else 'b11-f14'}/games/thin_{b}.json"); even = g.loss(g.ok / g.ok.sum(1, keepdims=True))[0]
    for name, a, lam, seeds, old in (("S0", "S", 0, (1, 2), False), ("KS0", "KS", 0, (1, 2), False), ("S95", "S", .95, (1,), False), ("stored S", "S", .95, (1, 2), True), ("stored KS", "KS", .95, (1, 2), True)):
        stem = stored(b, a) if old or TRY else f"{B}b12-f18/parts/thin-{b}-{a}-l{'95' if lam else '0'}"; j, x = read(stem, g); o = j["settings"]; assert tuple(o.get(k, 0) for k in KEYS) == WANT[a], (stem, o)
        if not (old or TRY): assert float(j.get("lambda", o.get("lambda"))) == lam and {k[1] for k in x} == set(seeds) and j["infosets"] == 12080, stem
        for s in seeds:
            for who in ("net", "avg"):
                r = dict(bets=b, arm=name, seed=s, who=who, even=even); z = []
                for t in END:
                    e, c, A, C = g.loss(x[who, s, t]); z.append([e, A[c < 1e-3].sum(), C[c < 1e-3].sum(), A[g.step == 0].sum(), C[g.step == 0].sum()])
                r |= dict(zip(("error", "A0", "B0", "firstA", "firstB"), np.mean(z, 0))); q = L.follow(g, {t: x["net", s, t] for t in range(300, 1001, 100)}, range(300, 1000, 100)); r["share"] = q["pace"] * o["alpha"]; rows.append(r)
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b12-f18-own" + ("-try" if TRY else "") + ".csv", index=False)
for who, name in (("net", "LATEST, as in F14 (the line)"), ("avg", "averaged, beside")):
    y = d[d.who == who]; l = np.log(y.set_index(["bets", "arm", "seed"]).error); e = l.groupby(["bets", "arm"]).mean().unstack("arm"); one = l.xs(1, level="seed").unstack("arm"); r = lambda a, c, e=e: L.band(e[a] - e[c]); m, s = r("KS0", "S0"), r("S0", "S95", one); even = y.groupby("bets").even.first(); void = [b for b in e.index if np.exp(e.S0[b]) > even[b] / 2]
    word = "HOLDS at the bot's share of guessed credit, in thin poker" if m[0] <= .75 and m[2] < 1 else ("STEP 3 LOSES ITS SUPPORT" if s[0] >= .9 else "lambda 0 does what the three do; nothing against step 3") if m[0] >= .95 else "weaker, size only"
    print(f"\n==== {name}"); print(np.exp(e).round(4).to_string()); print(f"  S at lambda 0 over half of even play's error ({(even / 2).round(3).to_dict()}): {void or 'in no bet'}")
    print(f"KS over S at lambda 0: {L.text(m)}  {word if who == 'net' else ''} | by bet", np.exp(e.KS0 - e.S0).round(2).to_dict()); print(f"S at 0 over S at 0.95, both with empty moves, seed 1: {L.text(s)}"); print(f"  stored neighbour, KS over S at 0.95 without them: {L.text(r('stored KS', 'stored S'))}")
    print(f"  beside: KS at 0 over the stored KS {L.text(r('KS0', 'stored KS'))} | S at 0 over the stored S {L.text(r('S0', 'stored S'))} | the empty moves alone, S at 0.95 with over without, seed 1 {L.text(r('S95', 'stored S', one))}")
    q = y.groupby(["arm", "bets"])[["error", "A0", "B0", "firstA", "firstB", "share"]].mean().groupby("arm").mean(); print("  plain means: whole error, under 0.1% by way A and B, at a seat's first choices by way A and B, share of the ask"); print(q.round(4).to_string())
    f = y.groupby(["bets", "arm"])[["error", "firstA", "firstB"]].mean(); rest = lambda v: np.log((f.error - f[v]).unstack("arm")); first = lambda v: np.log(f[v].unstack("arm")); print("  KS over S at 0, first choices alone: way A", L.text(r("KS0", "S0", first("firstA"))), "way B", L.text(r("KS0", "S0", first("firstB"))), "| later ones: way A", L.text(r("KS0", "S0", rest("firstA"))), "way B", L.text(r("KS0", "S0", rest("firstB"))))
    print("  luck of a run, sd of the log:", l.groupby(["arm", "bets"]).var(ddof=1).groupby("arm").mean().pow(.5).round(2).to_dict())
