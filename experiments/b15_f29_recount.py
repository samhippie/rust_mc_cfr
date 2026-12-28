"""Follow-up F29 of batch 15, "Does a higher rate save rare moves when credit is dim, too?": the coordinator's reading by the plan and amendment 1, written before any run (own count: b12_lib, b13_lib).
    python b15_f29_recount.py         base: topic 103's stored player (lambda 0.6, pull 0.1); arms R60 (rate x 3) and K60 (rate x 3, brake, no clip), eight bets, seeds 1 and 2, latest weights
    python b15_f29_recount.py try     F18's lambda 0: S as the base, KS as both arms. Its words mean nothing, but 0.38 (0.22 to 0.52) and 0.0026 for 0.0029 at pass 1,000 have to come out
HOLE: what the best move would bring one decision ahead at places where it leads the play by over 0.08 and is played under 0.5% (share of the range, a game, both seats), summed over bets (seeds and passes by plain mean), arm over base; band 90% by drawing bets, 4,000 draws.
MIDDLE, passes 300, 400, 500: YES at 0.6 or less with the band under 1, NO at 0.9 or more, else SIZE ONLY.   A YES gets a second word from the END, passes 800, 900, 1,000: SAVES at 0.75 or less, DELAYS at 0.9 or more, else END OPEN.
Beside it, no line: the arm's middle over the base's END (a mere faster clock), the other classes of good moves and all together, the whole error, K60 over R60, each seed, every hundred, what the own credit shows of the leads at the saved passes."""
import csv, json, os, sys
import numpy as np
import b12_lib as L, b13_lib as M
from b15_look import classes, EDGE
TRY = sys.argv[1:] == ["try"]; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; MID, END, HUND = (300, 400, 500), (800, 900, 1000), tuple(range(100, 1001, 100)); NAMES = ("under 0.5%", "0.5 to 10%", "10 to 50%", "over 50%"); LAM = 0. if TRY else .6
BETS = ("1_1", "1_2", "1_4", "2_2", "2_4", "3_3") if TRY else ("1_3", "2_3", "3_4", "2_5", "3_2", "2_1", "3_1", "4_1"); PART = dict(base="b12-f18/parts/thin-%s-S-l0", R60="b12-f18/parts/thin-%s-KS-l0", K60="b12-f18/parts/thin-%s-KS-l0") if TRY else dict(base="t103/parts/thin-%s-S-l60", R60="b15-f29/parts/thin-%s-R60", K60="b15-f29/parts/thin-%s-K60")
WANT = dict(base=(.001, .2, 0), R60=(.003, .2, 0), K60=(.003, 0, 4)); D, S, rows = {}, {}, []


def shown(g, q, C):
    w, v = g.worths(q); i = np.arange(g.n); top = np.where(g.ok, w, -9).argmax(1); lead = w[i, top] - (w * q).sum(1); m = g.free & (lead > .08); k = np.digitize(q[i, top], EDGE)[m]
    return np.array([np.bincount(k, (v * y)[m] / 2, 4) for y in (lead, C[i, top] - (C * q).sum(1))])


for b in BETS:
    first = None
    for a, where in PART.items():
        stem = H + where % b; j = json.load(open(stem + ".json")); g = L.Game(j["file"]); o, x = L.plays(stem, g); X = np.array(json.load(open(j["file"]))["inputs"], float)
        assert (o["alpha"], o["share"], o["games"], o["end"], o["every"], j["lambda"]) == (.1, .05, 2000, .1, 100, LAM) and (TRY or ((o["rate"], o["clip"], o["brake"]) == WANT[a] and (o["rounds"], j["lambda_value"], j.get("coin") or 0, j.get("extra")) == (2, LAM, 0, None))), (stem, o)
        first = first or (j["file"], x); assert j["file"] == first[0] and all((x["net", s, 0] == first[1]["net", s, 0]).all() for s in (1, 2)), stem
        if not TRY and a != "base": assert not (x["net", 1, 100] == first[1]["net", 1, 100]).all(), stem
        for (who, s, t), q in x.items():
            if who == "net" and t in HUND: D[a, b, s, t] = np.append(classes(g, q), g.loss(q)[0]); rows.append(dict(arm=a, bet=b, seed=s, t=t, error=D[a, b, s, t][4], **dict(zip(NAMES, D[a, b, s, t][:4]))))
        for t in (300, 500, 1000):
            try: w = M.weights(stem, t)
            except KeyError: continue
            for r, s in enumerate((1, 2)): q, V = M.net(g, X, w, r); assert abs(q - x["net", s, t]).max() < 2e-5, stem; S[a, b, s, t] = shown(g, q, M.credit(g, q, V, LAM))
hole = lambda a, ts, i=(0,), seeds=(1, 2): np.array([np.mean([D[a, b, s, t][list(i)].sum() for s in seeds for t in ts]) for b in BETS]); draw = np.random.default_rng(29).integers(0, len(BETS), (4000, len(BETS)))
def over(x, y): z = x[draw].sum(1) / y[draw].sum(1); return x.sum() / y.sum(), *np.quantile(z, (.05, .95))
say = lambda r: "%.2f (%.2f to %.2f)" % r; err = lambda a, r, ts: L.text(L.band(np.log([[np.mean([D[a, b, s, t][4] for t in ts]) / np.mean([D[r, b, s, t][4] for t in ts]) for s in (1, 2)] for b in BETS]).mean(1)))
print("hole and (error) by pass, means over bets and seeds")
for a in PART: print(f"  {a:4s}", " ".join(f"{t}: {hole(a, (t,)).mean():.5f} ({np.exp(np.mean([np.log(D[a, b, s, t][4]) for b in BETS for s in (1, 2)])):.4f})" for t in HUND))
for a in ("R60", "K60"):
    m, e = over(hole(a, MID), hole("base", MID)), over(hole(a, END), hole("base", END)); word = "YES" if m[0] <= .6 and m[2] < 1 else "NO" if m[0] >= .9 else "SIZE ONLY"; two = ("SAVES" if e[0] <= .75 else "DELAYS" if e[0] >= .9 else "END OPEN") if word == "YES" else ""
    print(f"\n{a} OVER THE BASE: {word}{', ' + two if two else ''}\n   middle {say(m)} = {m[0]:.4f}, end {say(e)} = {e[0]:.4f} | middle over the base's end {say(over(hole(a, MID), hole('base', END)))}")
    print(f"   the same clock (added before reading, no line): by summed rate the arm's pass 200 is the base's pass 980, hole over the base's end {say(over(hole(a, (200,)), hole('base', END)))}, error {L.text(L.band(np.log([[D[a, b, s, 200][4] / np.mean([D['base', b, s, t][4] for t in END]) for s in (1, 2)] for b in BETS]).mean(1)))}")
    print("   seeds alone, middle and end:", ", ".join(f"{s}: {over(hole(a, MID, seeds=(s,)), hole('base', MID, seeds=(s,)))[0]:.2f}, {over(hole(a, END, seeds=(s,)), hole('base', END, seeds=(s,)))[0]:.2f}" for s in (1, 2)), "| by bet, middle:", dict(zip(BETS, (hole(a, MID) / np.maximum(hole("base", MID), 1e-12)).round(2).tolist())))
    print("   by hundred:", " ".join(f"{t}: {over(hole(a, (t,)), hole('base', (t,)))[0]:.2f}" for t in HUND if hole("base", (t,)).sum() > 0))
    for n, i in (*((NAMES[k], (k,)) for k in (1, 2, 3)), ("all clear leads", (0, 1, 2, 3))): print(f"   {n}: middle {say(over(hole(a, MID, i), hole('base', MID, i)))}, end {say(over(hole(a, END, i), hole('base', END, i)))}")
    print(f"   whole error, by bets: middle {err(a, 'base', MID)}, end {err(a, 'base', END)}")
print(f"\nK60 over R60: hole, middle {say(over(hole('K60', MID), hole('R60', MID)))}, end {say(over(hole('K60', END), hole('R60', END)))}; error, middle {err('K60', 'R60', MID)}, end {err('K60', 'R60', END)}")
print("noise: the base's seed 1 over seed 2, hole, middle %.2f, end %.2f" % tuple(hole("base", ts, seeds=(1,)).sum() / hole("base", ts, seeds=(2,)).sum() for ts in (MID, END)))
print("own credit shows of the lead, by class (under 0.5%, to 10%, to 50%, over):")
for a in PART:
    for t in (300, 500, 1000):
        z = [v for k, v in S.items() if k[0] == a and k[3] == t]
        if z: z = np.sum(z, 0); print(f"   {a} pass {t}:", " ".join("%.2f" % (z[1, i] / z[0, i]) if z[0, i] > 0 else "none" for i in range(4)))
if not TRY:
    with open("../results/b15-f29.csv", "w", newline="\n") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
