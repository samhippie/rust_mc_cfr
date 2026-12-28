"""Follow-up F32 of batch 15, "Does push count when the number is the same?": the coordinator's reading by the plan and amendment 2, written before any run (counts places as t101_recount.py does).
    python b15_f32_recount.py         GAIN = the gain nine times at few random's winning places, PULL = the pull nine times there, both from phase 1's last players; rivals stored in t101/parts: FewRandom (neither) and Loud (both)
    python b15_f32_recount.py try     topic 101's Loud stands in for GAIN and its arm Pull for PULL. Its words mean nothing, but Loud over few random 1.39 (1.14 to 1.65) has to come out
RISE: ln chance of a raise now less the same at the turn, latest weights, mean over the raises that count (under 2% at the turn, half a visit a pass), seeds, then bets.   d = an arm's losing raises less few random's, by bet, plain mean, 90% t-band over six bets, PASS 100.
  THE GAIN CARRIES: d(GAIN) 0.7 or more, band over 0.   THE GAIN DOESN'T: 0.2 or less.   Else SIZE ONLY.   The same words for the pull.
  Pairs: gain yes, pull no: GAIN'S PUSH;  no, yes: IT WAS THE PULL;  yes, yes: EITHER PUSH;  no, no: ONLY TOGETHER (no word on which);  else OPEN.
Beside it, no line: the losers' own rise (over 0: carried beyond doubt, not only drowned), good raises less losing ones over few random (Loud: 0.31), gain + pull less Loud, the other passes, each run, how many runs sink by more than 3."""
import csv, json, os, sys
import numpy as np
import b12_lib as L
TRY, argv, sys.argv = sys.argv[1:] == ["try"], sys.argv, sys.argv[:1]                      # t101_recount has a "try" of its own
import t101_recount as T
assert not T.TRY; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; KEPT = (25, 50, 100, 150, 200); ARMS = ("few", "loud", "GAIN", "PULL"); WHERE = dict(few="t101/parts/thin-%s-FewRandom-%d", loud="t101/parts/thin-%s-Loud-%d", GAIN="b15-f32/parts/thin-%s-GainLoud-%d", PULL="b15-f32/parts/thin-%s-PullLoud-%d")
if TRY: WHERE |= dict(GAIN=WHERE["loud"], PULL="t101/parts/thin-%s-Pull-%d")
R, rows = {}, []
for b in T.BETS:
    for s in (1, 2):
        p0, out, both, gs, w, r = T.counting(b, s); g = gs["FewRandom"]; lose, win = out["Loud"]; line = []
        for a in ARMS:
            stem = H + WHERE[a] % (b, s); j = json.load(open(stem + ".json")); o, x = L.plays(stem, g); assert abs(x["net", s, 0][:, 2] - p0)[r].max() < 1e-12 and set(j["winning"]) == set(np.flatnonzero(w["Loud"] & r)), stem
            assert TRY or ((o["alpha"], o["share"], o["games"], o["rate"], o["end"], j["lambda"]) == (.1, .05, 2000, .001, 1, .95) and (j.get("loud_gain", 1), j.get("loud_pull", 1)) == dict(few=(1, 1), loud=(1, 1), GAIN=(9, 1), PULL=(1, 9))[a] and (a != "loud" or j["loud"] == 9)), (stem, o)
            for t in KEPT:
                z = np.log(np.maximum(x["net", s, t][:, 2], 1e-300) / np.maximum(p0, 1e-300)); R[a, "lose", t, b, s], R[a, "win", t, b, s] = z[lose].mean(), z[win].mean(); rows += [dict(bet=b, seed=s, t=t, arm=a, which=k, places=int(m.sum()), rise=float(z[m].mean())) for k, m in (("losers", lose), ("winners", win))]
            line.append(f"{a} {R[a, 'lose', 100, b, s]:+.2f}|{R[a, 'win', 100, b, s]:+.2f}")
        print(b, s, f"losers {lose.sum()}, winners {win.sum()} | rise at 100, losers|winners:", " ".join(line))
m = lambda a, k, t: np.array([np.mean([R[a, k, t, b, s] for s in (1, 2)]) for b in T.BETS]); band = lambda x: np.log(L.band(x)); show = lambda x: "%+.2f (%+.2f to %+.2f)" % tuple(band(x)); word = lambda z: "YES" if z[0] >= .7 and z[1] > 0 else "NO" if z[0] <= .2 else "SIZE ONLY"
def verdict(t):
    d = {a: m(a, "lose", t) - m("few", "lose", t) for a in ARMS[1:]}; g, p = (word(band(d[a])) for a in ("GAIN", "PULL")); pair = {("YES", "NO"): "GAIN'S PUSH", ("NO", "YES"): "IT WAS THE PULL", ("YES", "YES"): "EITHER PUSH", ("NO", "NO"): "ONLY TOGETHER"}.get((g, p), "OPEN")
    print(f"\npass {t}{'' if t == 100 else ' (beside)'}: {pair} | the gain carries: {g}, the pull carries: {p}\n   losers over few random: GAIN {show(d['GAIN'])}, PULL {show(d['PULL'])}, Loud {show(d['loud'])} | gain + pull less Loud {show(d['GAIN'] + d['PULL'] - d['loud'])}")
    print("   by bet:", "; ".join(f"{a} {np.round(v, 2).tolist()}" for a, v in d.items()), "\n   losers' own rise:", ", ".join(f"{a} {show(m(a, 'lose', t))}" for a in ARMS))
    print("   good less losing, over few random:", ", ".join(f"{a} {show(m(a, 'win', t) - m('few', 'win', t) - d[a])}" for a in ARMS[1:]), "| good raises over few random:", ", ".join(f"{a} {show(m(a, 'win', t) - m('few', 'win', t))}" for a in ARMS[1:]))
for t in (100, 25, 50, 150, 200): verdict(t)
print("\nruns whose losers sink by more than 3 at pass 100:", {a: sum(R[a, "lose", 100, b, s] < -3 for b in T.BETS for s in (1, 2)) for a in ARMS}, "| median over the 12 runs, over few random:", {a: round(float(np.median([R[a, "lose", 100, b, s] - R["few", "lose", 100, b, s] for b in T.BETS for s in (1, 2)])), 2) for a in ARMS[1:]})
if not TRY:
    with open("../results/b15-f32.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
