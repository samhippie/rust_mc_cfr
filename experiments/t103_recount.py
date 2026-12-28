"""Topic 103, "A small player that sees less at rare moves": the coordinator's reading by the plan and Amendment 1, written before any run (own count: b12_lib, b13_lib).
    python t103_recount.py            the base at lambda 0.6, eight bets, two seeds, latest weights (`05`: the second try at lambda 0.5, only if 0.6 failed)
    python t103_recount.py try        F18's stored players at lambda 0 and 0.95: 0.0029 and 0.0006 have to come out, by the critique
GATE: what the best move would bring one decision ahead (worths of the pure game under the player's own play, share of the payoff range, a game, both seats), summed over the places where it leads the play by more than 0.08 and is played under 0.5%.
  Mean of passes 960, 980 and 1,000, seeds joined, plain mean over the eight bets: 0.001 or more = PASSED.
Beside it, no line: the same at 0.5 to 10%, 10 to 50% and over 50%, every kept pass from 100 on, by bet and seed; what the player's own credit shows of the lead by those classes at passes 300 and 1,000 (the bot: 0.6 to 0.7, 0.6, 0.85); the exact error."""
import csv, json, sys
import numpy as np
import b12_lib as L, b13_lib as M
W = (sys.argv[1:] or ["06"])[0]; TRY = W == "try"; H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; EDGE = (.005, .1, .5); NAMES = ("under 0.5%", "0.5 to 10%", "10 to 50%", "over 50%")
SETS = [("lambda 0", 0., "b12-f18/parts/thin-%s-S-l0"), ("lambda 0.95", .95, "b12-f18/parts/thin-%s-S-l95")] if TRY else [(f"lambda 0.{W[1]}", float(f"0.{W[1]}"), f"t103/parts/thin-%s-S-l{W[1]}0")]; BETS = ("1_1", "1_2", "1_4", "2_2", "2_4", "3_3") if TRY else ("1_3", "2_3", "3_4", "2_5", "3_2", "2_1", "3_1", "4_1")


def classes(g, q, C=None):
    """by class of the best move's chance: the clear leads times visits, share of the range; the credit's part of it"""
    w, v = g.worths(q); i = np.arange(g.n); top = np.where(g.ok, w, -9).argmax(1); lead = w[i, top] - (w * q).sum(1); m = g.free & (lead > .08); k = np.digitize(q[i, top], EDGE)
    f = lambda y: np.bincount(k[m], (v * y)[m] / 2, 4); return f(lead) if C is None else np.array([f(lead), f(C[i, top] - (C * q).sum(1))])


for name, lam, where in SETS:
    G, S, E, rows = {}, {}, {}, []
    for b in BETS:
        stem = H + where % b; j = json.load(open(stem + ".json")); g = L.Game(j["file"]); o, x = L.plays(stem, g); X = np.array(json.load(open(j["file"]))["inputs"], float)
        assert (o["alpha"], o["share"], o["rate"], o["end"], o["games"], j["lambda"]) == (.1, .05, .001, .1, 2000, lam) and (TRY or (o["rounds"], j["lambda_value"], j.get("coin") or 0, j.get("extra")) == (2, lam, 0, None)), (stem, o, j["lambda"])       # the older parts don't store the last four
        for (who, s, t), q in x.items():
            if who == "net" and t: G[b, s, t] = classes(g, q); E[b, s, t] = g.loss(q)[0]; rows.append(dict(bet=b, seed=s, t=t, error="%.9g" % E[b, s, t], **{n: "%.9g" % z for n, z in zip(NAMES, G[b, s, t])}))
        for t in (300, 1000):
            try: w = M.weights(stem, t)
            except KeyError: continue
            for r, s in enumerate((1, 2)[:len(w[0])]): q, V = M.net(g, X, w, r); assert abs(q - x["net", s, t]).max() < 2e-5; S[b, s, t] = classes(g, q, M.credit(g, q, V, lam))
    SEEDS = tuple(sorted({u[1] for u in G})); assert SEEDS == (1, 2) or TRY, SEEDS                                    # F18's players at lambda 0.95 have one seed
    end = np.array([[np.mean([G[b, s, t] for t in (960, 980, 1000)], 0) for s in SEEDS] for b in BETS]); v = end[..., 0].mean(); print(f"\n{name}: GATE {'PASSED' if v >= .001 else 'FAILED'}, loss one decision ahead at good moves played under 0.5%: {v:.5f} (line 0.001) | by bet {np.round(end[..., 0].mean(1), 5).tolist()} | seeds {np.round(end[..., 0].mean(0), 5).tolist()}")
    one = [np.mean([G[b, s, t][0] for b in BETS for s in SEEDS]) for t in (960, 980, 1000)]; print("   passes 960, 980, 1,000 alone:", np.round(one, 5).tolist(), "| the last window by class:", dict(zip(NAMES, np.round(end.mean((0, 1)), 5).tolist())))
    print("   by pass, under 0.5% (all classes) error:", ", ".join(f"{t}: {np.mean([G[b, s, t][0] for b in BETS for s in SEEDS]):.4f} ({np.mean([G[b, s, t].sum() for b in BETS for s in SEEDS]):.4f}) {np.exp(np.mean([np.log(E[b, s, t]) for b in BETS for s in SEEDS])):.4f}" for t in range(100, 1001, 100)))
    for t in (300, 1000):
        k = [S[u] for u in S if u[2] == t]
        if k: z = np.sum(k, 0); print(f"   own credit shows of the lead, pass {t}:", ", ".join(f"{n} {z[1, i] / z[0, i]:.2f}" if z[0, i] > 0 else f"{n} none" for i, n in enumerate(NAMES)), f"| all {z[1].sum() / z[0].sum():.2f}")
    if not TRY:
        with open(f"../results/t103-{W}.csv", "w", newline="\n") as f: z = csv.DictWriter(f, rows[0]); z.writeheader(); z.writerows(rows)
