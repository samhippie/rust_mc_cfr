"""F24 of batch 13's follow-ups (topic 92's On at the player's own rate, 0.001 for S and 0.003 for KS, seed 1), the coordinator's reading, written before any of the new values was read. Size only.   python b13_f24_recount.py [try]
Beside the player's own guess and the stored On (0.01) and held: the share of the hole at moves under 0.5% to which a guess gives no lead (t92_recount.py's count), and the same by sight's count at best moves under 0.5%, to 10%, over 10%, with credit from the guess alone (lambda 0); and the credit's error at moves played 10 to 50%. Averaged weights of the value, latest beside. try: without the new values (known: share for On 0.19 of S's own part, seed 1; the synthesis counted 0.049 -> 0.022 for S and 0.029 -> 0.018 for KS at 10 to 50%, weighted by play; here by visits alone, as in the gate of topic 89: 0.055 -> 0.026 and 0.034 -> 0.021)."""
import json, sys
import numpy as np, pandas as pd
import b12_lib as L, b13_lib as M
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); rows = []
for b in BETS:
    g = L.Game(f"{H}b12-f18/games/thin_{b}.json"); i = np.arange(g.n)
    for a in ("S", "KS"):
        n = f"thin-{b}-{a}-s1"; q = np.where(g.ok, np.load(f"{H}t92/truth/{n}.npz")["play"], 0); W, vis = g.worths(q); top = np.where(g.ok, W, -9).argmax(1); lead = W[i, top] - (W * q).sum(1); m = g.free & (lead > .08) & (q[i, top] < .005)
        have = {("own", "latest"): np.fromfile(f"{H}t92/own/{n}.f64", "<f8").reshape(2, g.n)[0]}
        for k in ("on", "held") + (() if TRY else ("onown",)):
            s = f"{H}{'b13-f24' if k == 'onown' else 't92'}/values/{n}-{k}"; j = json.load(open(s + ".json")); assert j["finite"] and j["weights_finite"] and j["updates"] == 12800 and j["rows"] == ["latest", "averaged"]; have |= {(k, r): x for r, x in zip(j["rows"], np.fromfile(s + ".f64", "<f8").reshape(2, g.n))}; rate = j.get("rate", j.get("settings", {}).get("rate")); assert k != "onown" or rate in (None, {"S": .001, "KS": .003}[a]), rate
        for (k, r), V in have.items(): C = M.credit(g, q, V, 0.); S, off = M.sight(g, q, C); K = C[i, top] - (C * q).sum(1); rows.append(dict(bets=b, arm=a, build=k, weights=r, off=off, none=(vis * lead)[m & (K <= 0)].sum() / 2, **{x + y: S[u][z] for u, x in enumerate(("all", "u05", "mid", "over10")) for z, y in enumerate((" hole", " shown"))}))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/f24" + ("-try" if TRY else "") + "-own.csv", index=False)
for a in ("S", "KS"):
    for w in ("averaged", "latest"):
        for k in ("own", "on", "onown", "held"):
            z = d[(d.arm == a) & (d.build == k) & (d.weights == ("latest" if k == "own" else w))]
            if len(z): print(f"{a:2s} {w:8s} {k:5s}: no lead for {z.none.sum() / z['u05 hole'].sum():.3f} of the rare hole | shown: {M.show(z)} | off by bet", z.set_index("bets").off.round(3).to_dict(), "| none by bet", (z.set_index("bets").none / z.set_index("bets")["u05 hole"]).round(2).to_dict())
