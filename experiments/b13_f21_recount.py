"""F21 of batch 13's follow-ups (A's stored players in game T, 500 more passes as A, as C, as D), the coordinator's reading by the plan and amendment 1, written before any run of it was read.   python b13_f21_recount.py [try]
Line 1, does a late change pay: then-C over then-A, latest weights, passes 460, 480, 500: yes at 0.85 or less with the band under 1, no at 0.95 or more, else size only.
Line 2, do 500 passes catch up: then-C over the stored C (960, 980, 1,000): yes at 1.1 or less, no at 1.25 or more with the band over 1, else size only.
try: the same code with the stored A, C, D at their late passes in the place of then-A, then-C, then-D (known: C over A 0.784, D over A 0.532, line 2 exactly 1; sight 0.43, 0.88, 1.00)."""
import json, sys
import numpy as np, pandas as pd
import b12_lib as L, b13_lib as M
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_1_1", "1_1_2", "1_2_2", "1_2_4", "1_3_3", "2_1_2", "2_2_2", "2_3_4"); LAM = dict(A=0., C=.5, D=.95); KEYS = ("alpha", "share", "rate", "end", "clip", "brake", "avg", "avg_from", "noise", "every"); rows, see = [], []
for b in BETS:
    path = f"{H}t89/part2/games/T_{b}.json"; g = L.Game(path); base = {}
    for a, lam in LAM.items():
        _, base[a] = L.plays(f"{H}t89/parts2/T-{b}-{a}", g)
        for new in (False, True):
            stem = f"{H}b13-f21/parts/T-{b}-A-then-{a}" if new and not TRY else f"{H}t89/parts2/T-{b}-{a}"; o, x = L.plays(stem, g) if new else (None, base[a]); late = (460, 480, 500) if new and not TRY else (960, 980, 1000)
            if new and not TRY:
                j = json.load(open(stem + ".json")); assert (j["lambda"], j["lambda_value"], o["games"]) == (lam, lam, 1200 if a == "C" else 2000) and tuple(o[k] for k in KEYS) == (.1, .05, .003, .1, 0, 4, .99, 100, 1, 100), o
                for s in (1, 2): assert ("net", s, 0) in x and abs(x["net", s, 0] - base["A"]["net", s, 1000]).max() < 2e-5
            for (who, s, t), q in x.items():
                if t in late or new and t % 100 == 0 and t: e, c, A, _ = g.loss(q); rows.append(dict(bets=b, arm=a, new=new, seed=s, who=who, t=t, late=t in late, error=e, A5=A[c < 5e-3].sum()))
            if new: see += [dict(bets=b, arm=a, **r) for r in M.look(g, path, stem, lam, (300, 1000) if TRY else (0, 300, 500), x)]
d, v = pd.DataFrame(rows), pd.DataFrame(see); S = "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/f21" + ("-try" if TRY else ""); d.to_csv(S + "-own.csv", index=False); v.to_csv(S + "-sight.csv", index=False)
for who in ("net", "avg"):
    e = np.log(d[(d.who == who) & d.late].groupby(["bets", "new", "arm", "seed"]).error.mean()).unstack(["new", "arm"]); m = e.groupby("bets").mean(); r = lambda f, a, b: L.band(f[a] - f[b]); N, O = True, False; print(f"\n==== {who}", "(the lines)" if who == "net" else "(beside)")
    q1, q2 = r(m, (N, "C"), (N, "A")), r(m, (N, "C"), (O, "C")); w1 = "YES" if q1[0] <= .85 and q1[2] < 1 else "NO" if q1[0] >= .95 else "size only"; w2 = "YES, 500 passes catch up" if q2[0] <= 1.1 else "NO" if q2[0] >= 1.25 and q2[1] > 1 else "size only"
    print(f"LINE 1, then-C over then-A: {L.text(q1)} = {q1[0]:.5f}", w1, "| by bet", np.exp(m[N, "C"] - m[N, "A"]).round(2).to_dict(), "| by seed", [L.text(r(e.xs(s, level="seed"), (N, "C"), (N, "A"))) for s in (1, 2)], "| lower in", int((e[N, "C"] < e[N, "A"]).sum()), "of 16"); print(f"LINE 2, then-C over stored C: {L.text(q2)} = {q2[0]:.5f}", w2, "| by bet", np.exp(m[N, "C"] - m[O, "C"]).round(2).to_dict())
    print("beside: then-D over then-A", L.text(r(m, (N, "D"), (N, "A"))), "| then-D over stored D", L.text(r(m, (N, "D"), (O, "D"))), "| then-C over stored A", L.text(r(m, (N, "C"), (O, "A"))), "| then-D over stored A", L.text(r(m, (N, "D"), (O, "A"))), "| then-A over stored A (passes and new rate alone)", L.text(r(m, (N, "A"), (O, "A"))))
    print("geometric means", {("then-" if n else "stored ") + a: round(float(np.exp(m[n, a].mean())), 4) for n in (O, N) for a in LAM}, "| under 0.5%, way A, plain", {("then-" if n else "stored ") + a: round(float(d[(d.who == who) & d.late & (d.arm == a) & (d.new == n)].A5.mean()), 4) for n in (O, N) for a in LAM})
p = d[(d.who == "net") & d.new & (d.t % 100 == 0)]; print("\nby pass, latest"); print(np.exp(np.log(p.set_index(["arm", "bets", "seed", "t"]).error).groupby(["arm", "t"]).mean().unstack("t")).round(4).to_string()); print("\nsight by each arm's own credit (hole in brackets)")
for a in LAM:
    for t in sorted(v.t.unique()): print(f"  then-{a} pass {t:4d}: {M.show(v[(v.arm == a) & (v.t == t)])}")
