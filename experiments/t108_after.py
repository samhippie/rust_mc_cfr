"""Topic 108, looked at after its lines were read, no line: when does the strong pull's lead come? Exact error of S (pull 0.1) over P (0.045) at every kept hundred, exponents 1 and 1.2 for both, latest and averaged weights, and the errors themselves; topic 103's eight bets, seeds by geometric mean, 90% t-band over bets."""
import json, sys
import numpy as np
import b12_lib as L, b16_lib as B
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; BETS = ("1_3", "2_3", "3_4", "2_5", "3_2", "2_1", "3_1", "4_1"); T = range(100, 1001, 100); D = {}
for b in BETS:
    for a, w in (("P", "t108/parts/thin-%s-P-l60"), ("S", "t103/parts/thin-%s-S-l60")):
        g = L.Game(json.load(open(H + w % b + ".json"))["file"]); _, x = L.plays(H + w % b, g)
        for who in ("net", "avg"):
            for t in T:
                if (who, 1, t) in x: D[a, b, who, t] = np.mean([[np.log(g.loss(B.raised(x[who, s, t], g.ok, e))[0]) for e in (1, 1.2)] for s in (1, 2)], 0)
for who, n in (("avg", "averaged"), ("net", "latest")):
    print(n)
    for t in T:
        if ("P", "1_3", who, t) in D: p, s = (np.array([D[a, b, who, t] for b in BETS]) for a in "PS"); print(f"  pass {t}: P {np.exp(p[:, 0].mean()):.4f}, S {np.exp(s[:, 0].mean()):.4f} | S over P as trained {L.text(L.band(s[:, 0] - p[:, 0]))}, both at 1.2 {L.text(L.band(s[:, 1] - p[:, 1]))}")
