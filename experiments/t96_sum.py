"""Before topic 96: what the plan's statement foretells if every raise shares its weights alike with every other (K the same for all), the other end from `only its own place`. Raw leads and visits of a raise from stored players (thin poker, stronger pull, results, pass 300), play sunk by a fee of 0.2 over three settled holds, exact push at the turn: visits x chance x (1 - chance) x (lead + pull), and visits x e x lead for tries. Trains nothing.   python t96_sum.py"""
import numpy as np, b12_lib as L
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; al, sh = .1, .05; rng = np.random.default_rng(96); out = []
for b in ("1_1", "1_2", "2_4", "1_4", "3_3", "2_2"):
    old = b in ("1_1", "1_2", "2_4"); g = L.Game(H + ("t64" if old else "b11-f14") + f"/games/thin_{b}.json"); _, x = L.plays(H + (f"t64/parts/thin-{b}-net-0p1" if old else f"b11-f14/parts/thin-{b}-S"), g)
    for s in (1, 2):
        q = x["net", s, 300]; W, v = g.worths(q); r = g.ok[:, 2] & g.free; other = np.where(g.ok[:, 1], W[:, 1], W[:, 0]); raw, n = (W[:, 2] - other)[r], 2000 * v[r]; p = np.full(len(raw), .5)
        for _ in range(3): rho = (1 - sh) * p + sh / 2; o = np.log(rho / (1 - rho)) + (raw - .2) / al; p = 1 / (1 + np.exp(-o))
        rho = (1 - sh) * p + sh / 2; pull = al * (np.log(rho / p) - np.log((1 - rho) / (1 - p))); push = lambda pay: n * p * (1 - p) * (raw + pay + pull)
        T = rng.random((200, len(raw))) < .1; gift, fee = push(.1), push(-.2); sc = np.where(T, gift, fee).sum(1); t = lambda e: (T * n * e * (raw + .1)).sum(1); A = gift.sum(); m = (p < .01) & (raw + .1 >= .04) & (n >= .5); out.append((sc.mean() / A, t(.02).mean() / A, t(.2).mean() / A, m.sum() / 10, (n * p).sum(), (n * p)[m].sum() / 10, .02 * n.sum() / 10, .02 * n[m].sum() / 10))
        print(f"{b} seed {s}: Scattered / All {out[-1][0]:.2f} | Tries less Scattered over All {out[-1][1]:.2f}, with 20% {out[-1][2]:.2f} | places that count {out[-1][3]:.0f} | raises a pass at the turn {out[-1][4]:.0f}, at the counting places {out[-1][5]:.1f} | tries a pass {out[-1][6]:.1f}, at the counting places {out[-1][7]:.1f}")
print("means:", np.mean(out, 0).round(3))
