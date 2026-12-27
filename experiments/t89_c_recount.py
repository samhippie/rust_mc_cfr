"""Topic 89, part 2, arm C (lambda 0.5 for credit and targets, all three remedies, 1,200 games a pass), the coordinator's reading by the plan and amendment 2, written before C's first run.   python experiments/t89_c_recount.py
The line: C over A, latest weights, passes 960 to 1,000: yes at 0.85 or less with the band under 1, no at 0.90 or more, else size only. A, D, B from t89_part2_recount.py's rows. Early (280 to 300) and averaged weights beside, and C over D."""
import json
import numpy as np, pandas as pd
import b12_lib as L
T = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t89/"; S = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/"; d = pd.read_csv(S + "t89b-own.csv"); rows = []; KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "games", "noise", "every")
for b in d.bets.unique():
    g = L.Game(f"{T}part2/games/T_{b}.json"); j = json.load(open(f"{T}parts2/T-{b}-C.json")); o = j["settings"]; assert tuple(o.get(k, 0) for k in KEYS) == (.1, .05, .003, .1, 0, 4, .99, 200, 1200, 1, 100) and (float(j["lambda"]), float(j["lambda_value"])) == (.5, .5) and j["infosets"] == g.n
    x = np.memmap(f"{T}parts2/T-{b}-C.f64", "<f8", "r").reshape(len(j["index"]), g.n, g.A); ix = {tuple(k): i for i, k in enumerate(j["index"])}; assert {k[1] for k in ix} == {1, 2}
    for (who, k, t), i in ix.items():
        if t: e, c, A, C = g.loss(np.where(g.ok, x[i], 0)); rows.append(dict(bets=b, arm="C", seed=k, who=who, t=t, error=e, A0=A[c < 1e-3].sum(), B0=C[c < 1e-3].sum(), A5=A[c < 5e-3].sum(), B5=C[c < 5e-3].sum()))
d = pd.concat([d, pd.DataFrame(rows)]); d.to_csv(S + "t89c-own.csv", index=False)
for who, when, n in (("net", (960, 980, 1000), "LATE, latest (the line)"), ("net", (280, 290, 300), "early"), ("avg", (960, 980, 1000), "late, averaged")):
    z = d[(d.who == who) & d.t.isin(when)]; e = np.log(z.groupby(["bets", "arm", "seed"]).error.mean()).unstack("arm"); m = e.groupby("bets").mean(); q = L.band(m.C - m.A); print(f"\n==== {n}"); print(np.exp(m[["A", "C", "D", "B"]]).round(4).to_string())
    print(f"C over A: {L.text(q)} = {q[0]:.5f}", "YES" if q[0] <= .85 and q[2] < 1 else "NO" if q[0] >= .9 else "size only", "| by bet", np.exp(m.C - m.A).round(2).to_dict(), "| by seed", [L.text(L.band((e.C - e.A).xs(s, level="seed"))) for s in (1, 2)], "| lower in", int(((e.C - e.A) < 0).sum()), "of 16"); print("beside: C over D", L.text(L.band(m.C - m.D)), "| C over B", L.text(L.band(m.C - m.B)), "| D over A", L.text(L.band(m.D - m.A)))
    print("plain means"); print(z[z.arm.isin(list("ACDB"))].groupby("arm")[["error", "A0", "B0", "A5", "B5"]].mean().round(4).to_string())
p = d[(d.who == "net") & d.t.isin(range(100, 1001, 100)) & d.arm.isin(list("ACDB"))]; print("\nby pass"); print(np.exp(np.log(p.set_index(["arm", "bets", "seed", "t"]).error).groupby(["arm", "t"]).mean().unstack("t")).round(4).to_string())
