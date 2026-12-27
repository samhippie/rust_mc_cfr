"""Follow-up F20 of batch 12, the coordinator's reading by the plan and amendment 1, written before any run was read.
    python experiments/b12_f20_recount.py [HOME]        HOME (else b12-f20) has raw/BETS-ARM.csv, the lab's own rows
Error: NashConv of the average strategy over the payoff range, the networks' scale (even play agrees to 15 digits). Seeds by geometric means, bands 90% t over the six bets."""
import csv, sys
import numpy as np, pandas as pd
import b12_lib as L
B = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; HOME = sys.argv[1] if len(sys.argv) > 1 else B + "b12-f20"; BETS = ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"); ARMS = ("one-plain", "one-even", "every-plain", "every-even"); rows = []
for b in BETS:
    x, y = map(int, b.split("_")); old = b in BETS[:3]; g = L.Game(f"{B}{'t64' if old else 'b11-f14'}/games/thin_{b}.json"); wide = 2 * (1 + x + y)
    for a in ARMS:
        r = [q for q in csv.DictReader(z for z in open(f"{HOME}/raw/{b}-{a}.csv", encoding="utf-8") if z.strip() and z[0] != "#")]; assert len(r) == 8 and {q["game"] for q in r} == {f"leduc:ranks=20:suits=1:rounds=2:cap=1:independent=1:ante=1:bets={x}-{y}"} or HOME != B + "b12-f20", (b, a, len(r))
        for s in "1234":
            two = sorted((q for q in r if q["seed"] == s), key=lambda q: int(q["touches"])); assert len(two) == 2
            for m, q in zip((2, 4), two): rows.append(dict(bets=b, arm=a, seed=int(s), millions=m, steps=int(q["steps"]), nodes=int(q["touches"]), error=float(q["nash_conv"]) / wide, last=float(q["nash_conv_last"]) / wide))
    for a in ("KS", "S"):
        for stem in (f"{B}b11-f14/parts/thin-{b}-{a}", f"{B}t64/parts/thin-{b}-net-0p1"):
            try: x2 = L.plays(stem, g)[1]; break
            except FileNotFoundError: assert a == "S"
        for s in (1, 2):
            for m in (2, 4): rows.append(dict(bets=b, arm=a, seed=s, millions=m, steps=0, nodes=0, error=g.loss(x2["avg", s, 1000])[0], last=g.loss(x2["net", s, 1000])[0]))
d = pd.DataFrame(rows); d.to_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b12-f20-own.csv", index=False); e = np.log(d.set_index(["millions", "bets", "arm", "seed"]).error).groupby(["millions", "bets", "arm"]).mean().unstack("arm"); word = lambda m: "at most 0.5" if m[0] <= .5 else "at least 1" if m[0] >= 1 else "size only"
print("nodes a reading, millions:", (d[d.nodes > 0].groupby(["arm", "millions"]).nodes.mean() / 1e6).round(2).to_dict(), "| traversals:", (d[d.nodes > 0].groupby(["arm", "millions"]).steps.mean() / 1e6).round(2).to_dict())
for m in (2, 4): print(f"\n{m} million traversals of one path"); print(np.exp(e.loc[m]).round(4).to_string())
said = {}
for name, a, c in (("LINE 1, networks waste games: one path plain over KS", "one-plain", "KS"), ("LINE 2, credit for every move: every over one, plain", "every-plain", "one-plain"), ("LINE 2, even", "every-even", "one-even"), ("beside: our rule over KS", "every-even", "KS"), ("beside: one path even over KS", "one-even", "KS"), ("beside: even over plain, one path", "one-even", "one-plain"), ("beside: one path plain over S", "one-plain", "S")):
    out = []
    for m in (2, 4): z = L.band(e.loc[m][a] - e.loc[m][c]); said[name, m] = word(z); out.append(f"{m}M {L.text(z)} {word(z)}, by bet {np.exp(e.loc[m][a] - e.loc[m][c]).round(2).tolist()}")
    print(f"\n{name}\n   " + "\n   ".join(out))
for n in dict.fromkeys(k[0] for k in said if k[0].startswith("LINE")): w = {said[n, 2], said[n, 4]}; print(n, "->", w.pop() if len(w) == 1 else "the readings disagree: SIZE ONLY")
w = {said["LINE 2, credit for every move: every over one, plain", 2], said["LINE 2, even", 2]}; print("line 2 plain and even agree at 2M:", len(w) == 1)
print("luck of a run, sd of the log:", d.assign(l=np.log(d.error)).groupby(["arm", "millions", "bets"]).l.var(ddof=1).groupby(["arm", "millions"]).mean().pow(.5).round(2).to_dict())
