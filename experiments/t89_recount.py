"""Topic 89, part 1, the coordinator's reading by the plan, written before the first run.
    python experiments/t89_recount.py          t89/parts/thin-BETS-S-l0, -KS-l0 (plain thin poker, lambda 0, seeds 1, 2) against the stored S and KS at lambda 0.95
    python experiments/t89_recount.py try      F18's S and KS at lambda 0 (with empty moves) in the new runs' place (known: S 1.588, KS over KS 2.249)
Error over the payoff range, latest weights, mean of passes 960, 980, 1,000. Seeds by geometric means, parts by plain means, bands 90% t over the six bets."""
import json, os, sys
import numpy as np, pandas as pd
import b12_lib as L
TRY = sys.argv[1:] == ["try"]; B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); END = (960, 980, 1000); rows = []; KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise", "every")
WANT = dict(S=(.1, .05, .001, .1, .2, 0, .99, 200, 2000, 1, 100), KS=(.1, .05, .003, .1, 0, 4, .99, 200, 2000, 1, 100))
def stem(b, a, new):
    if new: return f"{B}{'b12-f18' if TRY else 't89'}/parts/thin-{b}-{a}-l0"
    s = f"{B}b11-f14/parts/thin-{b}-{a}"; return s if os.path.exists(s + ".json") else f"{B}t64/parts/thin-{b}-net-0p1"
for b in BETS:
    g = L.Game(f"{B}{'t64' if b in BETS[:3] else 'b11-f14'}/games/thin_{b}.json")
    for a in WANT:
        for new in (True, False):
            s = stem(b, a, new); j = json.load(open(s + ".json")); n = j["infosets"]; o = j["settings"]; x = np.memmap(s + ".f64", "<f8", "r").reshape(len(j["index"]), n, g.A); assert tuple(o.get(k, 0) for k in KEYS) == WANT[a], (s, o); assert n == (12080 if new and TRY else g.n)
            assert not new or float(j["lambda"]) == 0; ix = {tuple(k): i for i, k in enumerate(j["index"])}; assert {k[1] for k in ix} == {1, 2}
            for (who, k, t), i in ix.items():
                if t: e, c, A, C = g.loss(np.where(g.ok, x[i][:g.n], 0)); rows.append(dict(bets=b, arm=a + ("0" if new else "95"), seed=k, who=who, t=t, error=e, A0=A[c < 1e-3].sum(), B0=C[c < 1e-3].sum(), A5=A[c < 5e-3].sum(), B5=C[c < 5e-3].sum()))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t89a-own" + ("-try" if TRY else "") + ".csv", index=False)
def table(who, T): return np.log(d[(d.who == who) & d.t.isin(T)].groupby(["bets", "arm", "seed"]).error.mean()).unstack("arm")
for who, name in (("net", "LATEST (the lines)"), ("avg", "averaged, beside")):
    e = table(who, END); m = e.groupby("bets").mean(); s = L.band(m.S0 - m.S95); w = m.KS0 - m.S0 - m.KS95 + m.S95; q = L.band(w)
    one = "GUESSING THE NEXT CHOICE COSTS, TOO" if s[0] >= 1.35 and s[1] > 1.1 else "it was the showdown's guess" if s[0] <= 1.15 else "size only"; two = "IT EATS THE THREE'S GAIN" if q[0] >= 1.25 and q[1] > 1 else "it doesn't" if q[0] <= 1.10 else "size only"
    print(f"\n==== {name}"); print(np.exp(m[["S0", "S95", "KS0", "KS95"]]).round(4).to_string()); print(f"LINE 1, S at 0 over S at 0.95: {L.text(s)} = {s[0]:.5f}  {one if who == 'net' else ''} | by bet", np.exp(m.S0 - m.S95).round(2).to_dict()); print(f"LINE 2, (KS over S at 0) over (the same at 0.95): {L.text(q)} = {q[0]:.5f}  {two if who == 'net' else ''} | by bet", np.exp(w).round(2).to_dict())
    for n, v in (("line 1", m.S0 - m.S95), ("line 2", w)): print("   ", n, "without one bet", {b: round(float(np.exp(v.drop(b).mean())), 2) for b in v.index})
    print("    by seed: line 1", [L.text(L.band((e.S0 - e.S95).xs(k, level="seed"))) for k in (1, 2)], "line 2", [L.text(L.band((e.KS0 - e.S0 - e.KS95 + e.S95).xs(k, level="seed"))) for k in (1, 2)], "| luck of a run", {a: round(float(e[a].groupby("bets").var(ddof=1).mean() ** .5), 2) for a in e})
    print("    beside: KS over S at 0", L.text(L.band(m.KS0 - m.S0)), "at 0.95", L.text(L.band(m.KS95 - m.S95)), "| KS at 0 over KS at 0.95", L.text(L.band(m.KS0 - m.KS95)))
    for t in (100, 200, 300, 500, 700, 1000):
        if who == "net" or t >= 200: k = table(who, (t,)).groupby("bets").mean(); print(f"    pass {t}: S {L.text(L.band(k.S0 - k.S95))} | KS {L.text(L.band(k.KS0 - k.KS95))} | line 2's ratio {L.text(L.band(k.KS0 - k.S0 - k.KS95 + k.S95))} | errors {np.exp(k.mean()).round(4).to_dict()}")
    print("    plain means: error, under 0.1% by way A and B, under 0.5% by way A and B"); print(d[(d.who == who) & d.t.isin(END)].groupby(["arm", "bets"])[["error", "A0", "B0", "A5", "B5"]].mean().groupby("arm").mean().round(4).to_string())
