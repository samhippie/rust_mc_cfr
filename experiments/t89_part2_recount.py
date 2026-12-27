"""Topic 89, part 2 (game T), the coordinator's reading by the plan and amendment 1, written before the look and before the first run that counts. Gates 2 and 3 (t89_gates.py) are read first.
    python experiments/t89_part2_recount.py          t89/parts2/T-BETS-ARM, eight bets, arms P-short, P-long, A, D, B, seeds 1, 2
    python experiments/t89_part2_recount.py try      the same code on stored runs in thin poker: P-short = topic 88's P, P-long = stored P, A = F18's KS at 0, D = stored KS, B = F18's S at 0 as a stand-in (known: D over A 1 / 2.249 = 0.445, last ratio 0.549 / 0.383 = 1.434)
Error over the payoff range, latest weights. Late: mean of passes 960, 980, 1,000; early: 280, 290, 300. Seeds by geometric means, parts by plain means, bands 90% t over the bets."""
import json, os, sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; T = B + "t89/"; KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise", "every"); rows = []
P, K = (.045, .05, .001, .1, .2, 0, .99, 200, 2000, 1, 100), (.1, .05, .003, .1, 0, 4, .99, 200, 2000, 1, 100); WANT = {"P-short": (P, 0, 0), "P-long": (P, .95, .95), "A": (K, 0, 0), "D": (K, .95, .95), "B": (K, 0, .95)}
BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2") if TRY else tuple(b.replace("-", "_") for b in json.load(open(T + "part2/chosen.json"))["bets"]); assert TRY or (len(BETS) == 8 and "2_2_3" not in BETS)
def old(b, a): s = f"{B}b11-f14/parts/thin-{b}-{a}"; return s if os.path.exists(s + ".json") else f"{B}t64/parts/thin-{b}-net-{dict(P='0p045', S='0p1', KS='0p1')[a]}"
def stem(b, a): return {"P-short": f"{B}t88/parts/thin-{b}-P-l0", "P-long": old(b, "P"), "A": f"{B}b12-f18/parts/thin-{b}-KS-l0", "D": old(b, "KS"), "B": f"{B}b12-f18/parts/thin-{b}-S-l0"}[a] if TRY else f"{T}parts2/T-{b}-{a}"
for b in BETS:
    g = L.Game(f"{B}{'t64' if b in BETS[:3] else 'b11-f14'}/games/thin_{b}.json" if TRY else f"{T}part2/games/T_{b}.json"); even = g.loss(g.ok / g.ok.sum(1, keepdims=True))[0]; assert TRY or g.n == 5300
    for a, (want, lam, aim) in WANT.items():
        s = stem(b, a); j = json.load(open(s + ".json")); o, n = j["settings"], j["infosets"]; x = np.memmap(s + ".f64", "<f8", "r").reshape(len(j["index"]), n, g.A)
        if not TRY: assert tuple(o.get(k, 0) for k in KEYS) == want and (float(j["lambda"]), float(j["lambda_value"])) == (lam, aim) and n == g.n, (s, o); assert (np.asarray(x[-1])[~g.free].max(1) == 1).all()
        ix = {tuple(k): i for i, k in enumerate(j["index"])}; assert {k[1] for k in ix} == {1, 2}
        for (who, k, t), i in ix.items():
            if t: e, c, A, C = g.loss(np.where(g.ok, x[i][:g.n], 0)); assert np.isfinite(e); rows.append(dict(bets=b, arm=a, seed=k, who=who, t=t, even=even, error=e, A0=A[c < 1e-3].sum(), B0=C[c < 1e-3].sum(), A5=A[c < 5e-3].sum(), B5=C[c < 5e-3].sum()))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t89b-own" + ("-try" if TRY else "") + ".csv", index=False); ev = d.groupby("bets").even.first()
def table(who, when, out=()): z = d[(d.who == who) & d.t.isin(when) & ~d.bets.isin(out)]; return np.log(z.groupby(["bets", "arm", "seed"]).error.mean()).unstack("arm")[list(WANT)]
late = np.exp(table("net", (960, 980, 1000)).groupby("bets").mean()); void = [b for b in BETS if max(late.A[b], late.D[b]) > ev[b] / 2]; print("GATE 1, A or D over half of even play's error:", void or "in no bet", "| THE GAME IS VOID" if len(void) >= 3 else "")
word = lambda q: "YES" if q[0] <= .85 and q[2] < 1 else "NO" if q[0] >= .9 else "size only"
OUT = {("YES", "YES"): "guessing costs, truer targets mend it: propose B", ("YES", "NO"): "the moves' own credit costs: C over A decides", ("NO", "YES"): "noise eats what results bring: B after a third seed", ("NO", "NO"): "a chain like the bot's costs too little to see: lambda stays"}
for who, when, name in (("net", (960, 980, 1000), "LATE, latest weights (the lines)"), ("net", (280, 290, 300), 'EARLY, latest weights (own word, "early")'), ("avg", (960, 980, 1000), "late, averaged, beside")):
    if TRY and when[0] == 280: when = (300,)
    e = table(who, when, void); m = e.groupby("bets").mean(); print(f"\n==== {name}"); print(np.exp(m).round(4).to_string()); print("  as shares of even play's:", {a: round(float(np.exp((m[a] - np.log(ev[m.index])).mean())), 3) for a in WANT})
    ratios = {"D over A": lambda f: f.D - f.A, "B over A": lambda f: f.B - f.A, "(A over P-short) over (D over P-long)": lambda f: f.A - f["P-short"] - f.D + f["P-long"]}; w = []
    for n, r in ratios.items():
        v = r(m); q = L.band(v); w.append(word(q) if "P-short" not in n else "F18'S WARNING STANDS" if q[0] >= 1.25 and q[1] > 1 else "it said too much" if q[0] <= 1.1 else "size only")
        print(f"{n}: {L.text(q)} = {q[0]:.5f} {w[-1]} | by bet {np.exp(v).round(2).to_dict()} | lower in {int((r(e) < 0).sum())} of {len(e)}"); print("    by seed", [L.text(L.band(r(e.xs(s, level='seed')))) for s in (1, 2)], "| without one bet", np.exp([v.drop(b).mean() for b in v.index]).round(2).tolist())
    print("OUTCOME:", OUT.get((w[0], w[1]), "size only in at least one: no proposal"), "| beside:", "P-long over P-short", L.text(L.band(m["P-long"] - m["P-short"])), "| A over P-short", L.text(L.band(m.A - m["P-short"])), "| D over P-long", L.text(L.band(m.D - m["P-long"])), "| B over D", L.text(L.band(m.B - m.D)))
    print("luck of a run, sd of the log", {a: round(float(e[a].groupby("bets").var(ddof=1).mean() ** .5), 2) for a in WANT}); print("plain means:"); print(d[(d.who == who) & d.t.isin(when) & ~d.bets.isin(void)].groupby(["arm", "bets"])[["error", "A0", "B0", "A5", "B5"]].mean().groupby("arm").mean().loc[list(WANT)].round(4).to_string())
p = np.log(d[(d.who == "net") & d.t.isin(range(100, 1001, 100)) & ~d.bets.isin(void)].groupby(["arm", "bets", "t"]).error.apply(lambda x: np.exp(np.log(x).mean()))); print("\nerror by pass, latest:"); print(np.exp(p.groupby(["arm", "t"]).mean().unstack("t")).loc[list(WANT)].round(4).to_string())
