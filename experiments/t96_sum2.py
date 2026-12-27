"""Before topic 96, after amendment 2 (tries at half of the tenth only): own tries and spillover as the statement foretells them, with the REAL sharing of stored networks in place of `every raise alike`. Sharing: K of the plan's statement for the log odds of a raise against its rival, from the weights and play of stored players (thin poker, stronger pull, guessed credit) at pass 1,000, the only one whose weights are kept. Leads, visits, sunk play and pushes as in t96_sum.py. Plain first step, without Adam's divider and with no change of K on the way. Trains nothing.   python t96_sum2.py"""
import hashlib, json, math
import numpy as np, b12_lib as L, b13_lib as B
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; al, sh = .1, .05; AT = 1000; two = []; G = 1 / math.sqrt(2 * math.pi); out = []
num = lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16)
gelu = lambda z: z * .5 * (1 + B.ERF(z / 2 ** .5)); slope = lambda z: .5 * (1 + B.ERF(z / 2 ** .5)) + z * G * np.exp(-z * z / 2)


def sharing(x, w, r, o):
    """K between the raises' log odds: x inputs of the places, o the rival move"""
    a, b, c = (w[k][r].astype(float) for k in range(3)); d0, d1 = (w[k][r].astype(float).reshape(1, -1) for k in (3, 4)); z1 = x @ a + d0; h1 = gelu(z1); z2 = h1 @ b + d1; h2 = gelu(z2)
    e2 = (c[:, [2]] - c[:, o]).T * slope(z2); e1 = (e2 @ b.T) * slope(z1); same = 1. + (o[:, None] == o[None])
    return (h2 @ h2.T + 1) * same + (h1 @ h1.T + 1) * (e2 @ e2.T) + (x @ x.T + 1) * (e1 @ e1.T)


for b in ("1_1", "1_2", "1_4", "2_2", "2_4", "3_3"):
    game, stem = H + f"b12-f18/games/thin_{b}.json", H + f"b12-f18/parts/thin-{b}-S-l0"; g = L.Game(game); _, y = L.plays(stem, g); w = B.weights(stem, AT); inputs = np.array(json.load(open(game))["inputs"], float)
    for s in (1, 2):
        q = y["net", s, AT]; W, v = g.worths(q); at = np.flatnonzero(g.ok[:, 2] & g.free); o = np.where(g.ok[at, 1], 1, 0); raw, n = W[at, 2] - W[at, o], 2000 * v[at]; p = np.full(len(at), .5)
        for _ in range(3): rho = (1 - sh) * p + sh / 2; z = np.log(rho / (1 - rho)) + (raw - .2) / al; p = 1 / (1 + np.exp(-z))
        rho = (1 - sh) * p + sh / 2; pull = al * (np.log(rho / p) - np.log((1 - rho) / (1 - p))); push = lambda pay: n * p * (1 - p) * (raw + pay + pull)
        T = np.array([num(f"t96 {b} {i}") % 10 == 0 for i in at]); half = T & np.array([num(f"t96 try {b} {i}") % 2 == 0 for i in at]); K = sharing(inputs[at], w, s - 1, o); m = T & (p < .01) & (raw + .1 >= .04) & (n >= .5); A, C = m & half, m & ~half
        rise = lambda g: (1 - p) * (K @ g); every, few = rise(push(.1)), rise(np.where(T, push(.1), push(-.2))); base = every[m].mean(); row = [few[m].mean() / base]
        for e in (.02, .2): t = half * n * e * (raw + .1); r, own = rise(t), (1 - p) * np.diag(K) * t; row += [r[A].mean() / base, r[C].mean() / base, own[A].mean() / base]
        two.append([d for e in (.02, .2) for r in [rise(half * n * e * (raw + .1))] for d in ((r[A].mean() - r[C].mean()) / base, r[A].mean() / every[A].mean() - r[C].mean() / every[C].mean())]); out.append(row + [A.sum(), C.sum()]); print(f"{b} seed {s}: places that count {A.sum()} with tries, {C.sum()} without | Scattered / All {row[0]:.2f} | 2%: rise by tries, half with {row[1]:.3f}, half without {row[2]:.3f}, from the place's own output {row[3]:.4f} | 20%: {row[4]:.2f}, {row[5]:.2f}, {row[6]:.3f} | All's mean rise {base:.3g}, places it raises {(every[m] > 0).mean():.2f}")
M = np.mean(out, 0); print("means: Scattered / All %.2f | 2%%: with %.3f, without %.3f, less it %.3f (the place's own output %.4f) | 20%%: %.2f, %.2f, %.2f (%.3f) | places %.0f and %.0f" % (M[0], M[1], M[2], M[1] - M[2], M[3], M[4], M[5], M[4] - M[5], M[6], M[7], M[8]))
D = np.array(two); print("own tries as the statement foretells them, mean and spread over the twelve players:", *["%s %s: %.3f, sd %.3f |" % (("2%", "20%")[k // 2], ("half less half, over All", "each half over All at the same places")[k % 2], D[:, k].mean(), D[:, k].std(ddof=1)) for k in range(4)])
