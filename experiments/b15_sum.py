"""Before batch 15: what `don't push a move down where it is already rare` could change, from stored runs. No training, no line.   python b15_sum.py [floor]
Exact expected gradients of the pinned loss at stored players: gain = visits x chance x (worth - the place's mean), pull = alpha (0.1; 0.045 for L75-E after its change) x visits x chance x (log reference - log chance, less the place's mean of it); the pull is split into the old
copy and the 5% even share put into it. A slot is a move at a place; rare = under the floor (1% if not said); worths are true ones, so the player's guesses, the clip, Adam and the coin's luck are left out.
1  at rare slots: who pushes which way (own slot alone)
2  where all of the gain's downward push sits, by the move's chance
3  what reaches the good rare moves (worth 0.04 over the place's mean, half a visit a pass) THROUGH THE SHARED WEIGHTS: plain gradient through the stored network, change of ln chance, by source
4  if single negative credits are left out instead of the mean: the upward push of luck that stays (credit by results)
5  what a floor costs at once: every move under it lifted to it, the rest scaled, error over the stored one"""
import glob, json, math, sys
from collections import defaultdict
import numpy as np
import b12_lib as L, b13_lib as B
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; FLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else .01; SH = .05; G = 1 / math.sqrt(2 * math.pi); BINS = (.001, .01, .1)
f = lambda z: .5 * (1 + B.ERF(z / 2 ** .5)); gelu = lambda z: z * f(z); slope = lambda z: f(z) + z * G * np.exp(-z * z / 2)


def through(x, w, r):
    """-> function: gradient on the logits -> change of the logits after a step along it in the weights"""
    a, b, c = (w[k][r].astype(float) for k in range(3)); d0, d1, d2 = (w[k][r].astype(float).reshape(1, -1) for k in (3, 4, 5)); A = c.shape[1] - 1
    z1 = x @ a + d0; h1, s1 = gelu(z1), slope(z1); z2 = h1 @ b + d1; h2, s2 = gelu(z2), slope(z2); out = (h2 @ c + d2)[:, :A]; c = c[:, :A]
    def move(D):
        e2 = (D @ c.T) * s2; e1 = (e2 @ b.T) * s1; dh1 = s1 * (x @ (x.T @ e1) + e1.sum(0)); dh2 = s2 * (dh1 @ b + h1 @ (h1.T @ e2) + e2.sum(0)); return dh2 @ c + h2 @ (h2.T @ D) + D.sum(0)
    return out, move


def look(stem, g, x, w, s, t, ref, AL):
    q = x["net", s, t]; W, v = g.worths(q); V = (q * W).sum(1); u = g.ok & g.free[:, None]; lead = np.where(u, W - V[:, None], 0.); c = v[:, None] * q * lead; rare = u & (q < FLOOR); bad = lead < 0
    old = x["net", s, ref]; even = g.ok / g.ok.sum(1, keepdims=True); ln = lambda y: np.log(np.where(u, np.maximum(y, 1e-300), 1.)); copy = AL * v[:, None] * q * (ln(old) - ln(q)); share = AL * v[:, None] * q * (ln((1 - SH) * old + SH * even) - ln(old))
    net = lambda y: y - q * y.sum(1, keepdims=True); up = lambda y: y[rare & (y > 0)].sum(); down = lambda y: -y[rare & (y < 0)].sum(); D = down(c); C, E = net(copy), net(share); P = C + E
    one = [up(c) / D, down(C) / D, up(C) / D, down(E) / D, up(E) / D, down(P) / D, up(P) / D, (P < 0)[rare].mean()]
    d = -c[u & bad]; k = np.digitize(q[u & bad], BINS); two = np.bincount(k, d, 4) / d.sum()
    out, move = through(np.array(inputs[g.name]), w, s - 1); z = np.where(g.ok, out, -np.inf); z = np.exp(z - z.max(1, keepdims=True)); assert np.abs(z / z.sum(1, keepdims=True) - np.where(g.ok, q, 0)).max() < 1e-4, stem
    good = rare & (lead >= .04) & (2000 * v[:, None] >= .5); parts = [np.where(m, c, 0) for m in (rare & bad, rare & ~bad, u & ~rare & bad, u & ~rare & ~bad)]; three = []
    for y in [net(p) for p in parts] + [C, E]: m = move(y); m = np.where(g.ok, m, 0); three.append((m - (q * m).sum(1, keepdims=True))[good].mean() if good.any() else np.nan)
    three = np.array(three) / np.abs(three).sum(); three = np.append(three, [three.sum(), three.sum() > 0]); n = g.n * g.A; plus = np.zeros(n + 1); den = np.zeros(n + 1); ch = g.chances(q); come = [y.prod(1) for y in ch]
    for p in (0, 1):
        other = g.luck * come[1 - p]; later = np.cumprod(np.concatenate([np.ones((g.N, 1)), ch[p][:, :0:-1]], 1), 1)[:, ::-1]
        for j in range(g.way[p].shape[1]): at = g.way[p][:, j]; on = at < n; o = (other * later[:, j])[on]; r = g.pay[on] * (1 - 2 * p) - V[at[on] // g.A]; plus += np.bincount(at[on], o * np.maximum(r, 0), n + 1); den += np.bincount(at[on], o, n + 1)
    lucky = np.divide(plus, den, out=np.zeros(n + 1), where=den > 0)[:-1].reshape(g.n, g.A); m = rare & bad; assert (lucky[m] >= np.maximum(lead[m], 0) - 1e-9).all(); four = (v[:, None] * q * lucky)[m].sum() / D
    return one, two, three, [four, up(E) / D, (v[:, None] * q)[m].sum() / v[g.free].sum(), good.sum(), (v[:, None] * rare).sum() / v[g.free].sum(), -(v[:, None] * lead)[m].sum() * FLOOR / D]


inputs, T1, T2, T3, T4 = {}, *[defaultdict(list) for _ in range(4)]
jobs = [("96", b, H + f"t96/games/thin_{b}-f0p3-scattered.json", H + f"t96/parts/thin-{b}-f0p3-Scattered", ((0, 0), (50, 0), (100, 0), (300, 200))) for b in ("1_5", "2_6", "3_5", "4_2", "4_3", "5_2")]
jobs += [("T", b, H + f"t94/games/T_{b}.json", H + f"t94/parts/T-{b}-L75", ((300, 200), (1000, 900))) for b in ("1_1_3", "1_1_4", "1_2_3", "1_3_2", "1_3_4", "2_1_1", "2_1_3", "2_2_1")]
T_ = [(b, H + f"t94/games/T_{b}.json") for *_, b in [(z[1],) for z in jobs[6:]]]
jobs += [("T0", b, p, H + f"t94/parts/T-{b}-L0", ((1000, 900),)) for b, p in T_] + [("TE", b, p, H + f"b14/parts-T/T-{b}-L75-E", ((1000, 900),)) for b, p in T_]
for kind, b, path, stem, at in jobs:
    g = L.Game(path); j = json.load(open(path)); g.pay = np.array(j["value"], float); inputs = {g.name: j["inputs"]}; _, x = L.plays(stem, g)
    for t, ref in at:
        w = B.weights(stem, t); r = [look(stem, g, x, w, s, t, ref, .045 if kind == "TE" else .1) for s in (1, 2)]
        for T, k in zip((T1, T2, T3, T4), range(4)): T[kind, t].append(np.nanmean([y[k] for y in r], 0))
show = lambda T, d=2: [print(f"   {k[0]:>2} pass {k[1]:4d} ", *[f"{y:+.{d}f}" for y in np.nanmean(v, 0)], " | lowest and highest game of the first:", *[f"{y:+.{d}f}" for y in (min(z[0] for z in v), max(z[0] for z in v))]) for k, v in T.items()]
print(f"floor {FLOOR}. 96 = topic 96's Scattered (six bets), T = game T, L75 (eight bets), T0 = its L0, TE = its L75-E (weak pull since pass 501); means over bets and two seeds")
print("1  at rare slots, over the gain's downward push there: gain up | old copy down, up | even share down, up | whole pull down, up | part of the rare slots where the whole pull points down"); show(T1)
print("2  the gain's downward push over all slots, by the move's chance: under 0.1% | to 1% | to 10% | more"); show(T2)
print("3  what reaches the good rare moves through the shared weights (parts of the sum of sizes): gain at rare bad moves (LEFT OUT by the idea) | at rare good | at other bad | at other good | old copy | even share | all together | part of the runs where that points up"); show(T3)
print("4  upward push of luck that stays if single negative credits at rare bad moves are left out, over the downward push of the mean | even share's upward push, same unit | part of the visits that play a rare bad move | good rare moves | rare slots per visited place | downward push of the same places once their bad moves stand at the floor"); show(T4, 3)
print("5  error with every move under a floor lifted to it, over the stored error: floors 0.1%, 0.3%, 1% | stored error"); R = defaultdict(list)


def cost(kind, g, qs):
    e = [np.mean([g.loss(q if not c else (lambda y: y / y.sum(1, keepdims=True))(np.where(g.ok & g.free[:, None], np.maximum(q, c), np.where(g.ok, q, 0))))[0] for q in qs]) for c in (0, .001, .003, .01)]; R[kind].append([math.log(y / e[0]) for y in e[1:]] + [math.log(e[0])])


for kind, b, path, stem, _ in jobs[6:14]:
    g = L.Game(path); _, x = L.plays(stem, g)
    for s in (1, 2): cost("T, L75", g, [x["net", s, t] for t in (960, 980, 1000)])
side = {}
for l in open("../results/t98.csv").read().split("\n")[1:]:
    if l: r = l.split(","); side[r[0]] = r[2]
for p in sorted(glob.glob(H + "t98/parts/*-[SP].json")):
    j = json.load(open(p)); name = p.replace("\\", "/").split("/")[-1][:-7]; g = L.Game(H + f"t72/games/{name}.json"); _, x = L.plays(p[:-5], g); last = max(k[2] for k in x if k[0] == "net"); assert name in side, name
    for s in sorted({k[1] for k in x}): cost(f"98 {side[name]}, {p[-6]}", g, [x["net", s, last]])
for k, v in R.items(): m = np.exp(np.mean(v, 0)); print(f"   {k:12s} {len(v):3d} runs ", *[f"{y:.2f}" for y in m[:3]], f"| {m[3]:.4f} | worse at 1% in {sum(y[2] > 0 for y in v)}")
