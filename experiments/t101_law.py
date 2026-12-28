"""Topic 101: the forecast sum (draft c's law), own code. Within a hold the shared weights go by Adam along the EXPECTED gradient of all places at once; nothing is fitted.
At each place with a choice z = log odds of the raise (where there is none: of the second move) over the rival. J = its slope by every weight at the turn, kept fixed. One step: rate x G / sqrt(noise + G^2), G = J' [on N p (1 - p) (lead + pull (R - z))] / decisions / spread,
R = log odds of the reference with its even share; noise = second moment of one minibatch's gradient (125 games: luck of the results at hand, and the value's own loss), without momentum. Places that a pass of 2,000 games visits less than 0.1 times are left out, four steps stand for the 32 of a pass (tried on two old bets: all places, or eight steps, move the three means by 0.08 at most). Leads, visits and luck are those at the turn, results as credit.
    python t101_law.py old      topic 96's arms All, Scattered and Neutral (F28), whose outcomes are known: seen 2.86, 0.10, 2.03 at pass 100; draft c's own sum 2.77, -0.46, 2.18
    python t101_law.py new      topic 101: the seven arms from phase 1's last players and the drawn sets -> results/t101-forecast.csv, to be committed before phase 2 starts (python t101_law.py new try: topic 96's players under made-up sets, nothing written)"""
import json, sys
import numpy as np
import b12_lib as L, b13_lib as B
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; G0 = 1 / (2 * np.pi) ** .5; f = lambda z: .5 * (1 + B.ERF(z / 2 ** .5)); gelu = lambda z: z * f(z); slope = lambda z: f(z) + z * G0 * np.exp(-z * z / 2); sig = lambda z: 1 / (1 + np.exp(-z)); lo = lambda p: np.log(p / (1 - p))


def slopes(x, w, r, hi, o):
    a, b, c = (w[k][r].astype(float) for k in range(3)); d0, d1 = (w[k][r].astype(float).reshape(1, -1) for k in (3, 4)); z1 = x @ a + d0; h1 = gelu(z1); z2 = h1 @ b + d1; h2 = gelu(z2); s1, s2 = slope(z1), slope(z2); S, eye = len(x), np.eye(c.shape[1])
    def of(last): e2 = (last @ c.T) * s2; e1 = (e2 @ b.T) * s1; return np.concatenate([(p[:, :, None] * e[:, None]).reshape(S, -1) for p, e in ((x, e1), (h1, e2), (h2, last))] + [e1, e2, last], 1).astype("f4")
    return of(eye[hi] - eye[o]), of(np.repeat(eye[-1:], S, 0))


def luck(g, q):
    """by slot: worth, second moment of the result about the place's worth; visits by place"""
    W, v = g.worths(q); V = (q * W).sum(1); n = g.n * g.A; num, den = np.zeros(n + 1), np.zeros(n + 1); c = g.chances(q); come = [y.prod(1) for y in c]
    for p in (0, 1):
        other = g.luck * come[1 - p]; later = np.cumprod(np.concatenate([np.ones((g.N, 1)), c[p][:, :0:-1]], 1), 1)[:, ::-1]
        for k in range(g.way[p].shape[1]): at = g.way[p][:, k]; on = at < n; w = (other * later[:, k])[on]; num += np.bincount(at[on], w * (g.pay[on] * (1 - 2 * p) - V[at[on] // g.A]) ** 2, n + 1); den += np.bincount(at[on], w, n + 1)
    return W, np.divide(num, den, out=np.zeros_like(num), where=den > 0)[:-1].reshape(g.n, g.A), v, V


def foretell(arms, stem, x, s, t0, passes=(25, 50, 100), steps=4, least=.1):
    """arms: list of (game with its pay, loudness by place or None, pull, share). -> p at the turn, {pass: p by place and arm}, all by place of the game (where there is no choice nan), leads by arm"""
    g = arms[0][0]; _, y = L.plays(stem, g); q = y["net", s, t0]; w = B.weights(stem, t0); r = np.flatnonzero(g.free & (2000 * g.worths(q)[1] >= least)); assert (g.ok[r].sum(1) == 2).all(); hi = g.A - 1 - g.ok[r, ::-1].argmax(1); o = g.ok[r].argmax(1); J, Jv = slopes(x[r], w, s - 1, hi, o); J2, Jv2 = J ** 2, Jv ** 2; k = np.arange(len(r)); cols = []
    for a, loud, al, sh in arms:
        W, M, v, V = luck(a, q); tot = v.sum(); every = (v[:, None] * q * M).sum() / tot; here = q * M; cols.append((W[r, hi] - W[r, o], M[r, hi], M[r, o], here[r].sum(1), np.ones(len(r)) if loud is None else loud[r], np.full(len(r), al), np.full(len(r), sh), np.full(len(r), every ** .5)))
    lead, M1, M0, RV, on, al, sh, spread = (np.array(z).T for z in zip(*cols)); N = v[r][:, None]; mb = 125 * tot; z0 = lo(q[r, hi])[:, None]; z = np.repeat(z0, len(arms), 1); out = {}
    own = Jv2.T @ (N * RV / tot).astype("f4") / mb
    for t in range(1, max(passes) + 1):
        if t % 100 == 1: p = sig(z); R = lo((1 - sh) * p + sh / 2)
        if t <= 6 or t % 5 == 1: p = sig(z); noise = J2.T @ (on ** 2 * N * p * (1 - p) * ((1 - p) * M1 + p * M0) / tot / spread ** 2).astype("f4") / mb + own + 1e-20
        for _ in range(steps): p = sig(z); G = J.T @ (on * N * p * (1 - p) * (lead + al * (R - z)) / tot / spread).astype("f4"); z = z + J @ (.001 * 32 / steps * G / np.sqrt(noise + G ** 2))
        if t in passes: out[t] = np.full((g.n, len(arms)), np.nan); out[t][r] = sig(z)
    start = np.full(g.n, np.nan); start[r] = q[r, hi]; le = np.full((g.n, len(arms)), np.nan); le[r] = lead; return start, out, le, v, hi


def game(path, pay=None): g = L.Game(path); g.pay = np.array(json.load(open(path))["value"], float) if pay is None else pay; return g


if __name__ == "__main__" and sys.argv[1:] == ["old"]:
    import hashlib, time
    X = H + "t96/"; num = lambda t: int(hashlib.sha256(t.encode()).hexdigest(), 16); keep = []
    for b in ("1_5", "4_3"):
        every, some = (game(f"{X}games/thin_{b}-f0p3-{k}.json") for k in ("all", "scattered")); new = game(f"{X}games/thin_{b}-f0p3-scattered.json", some.pay + .75 * (every.pay - some.pay)); x = np.array(json.load(open(f"{X}games/thin_{b}.json"))["inputs"], float)
        for s in (1, 2):
            t = time.time(); p0, out, lead, v, hi = foretell([(every, None, .1, .05), (some, None, .1, .05), (new, None, .1, .05)], f"{X}parts/thin-{b}-f0p3-One", x, s, 300)
            r = every.ok[:, 2] & every.free; ten = np.array([num(f"t96 {b.replace('_', '-')} {i}") % 10 == 0 for i in range(every.n)]); C = r & ten & (p0 < .02) & (lead[:, 0] >= .04) & (lead[:, 1] >= .04) & (2000 * v >= .5)
            row = [np.log(out[u][C] / p0[C, None]).mean(0) for u in (25, 50, 100)]; keep.append(row); print(b, s, "places", int(np.isfinite(p0).sum()), "counting", C.sum(), "| All, Scattered, Neutral at 25, 50, 100:", " ".join(str(np.round(y, 2)) for y in row), f"| {time.time() - t:.0f} s", flush=True)
    print("means", np.round(np.mean(keep, 0), 2).tolist())

if __name__ == "__main__" and sys.argv[1:2] == ["new"]:
    import csv, time
    import t101_recount as T
    rows, F = [], {}; places = {b: 0 for b in T.BETS}
    for b in T.BETS if not T.TRY else T.BETS[:1]:
        for s in (1, 2):
            t = time.time(); p0, out, both, gs, w, r = T.counting(b, s); few = gs["FewRandom"]; x = np.array(json.load(open(T.path_of(b, "FewRandom", s)))["inputs"], float); places[b] += int(both["D"].sum())
            arms = [(gs[a], None, .1, .05) for a in T.FOUR] + [(few, np.where(w["Loud"] & r, 9., 1.), .1, .05), (few, None, .2, .05), (few, None, .2, 0.)]; start, now, lead, v, hi = foretell(arms, T.one(b), x, s, 300)
            assert all(np.isfinite(start[m]).all() and abs(start - p0)[m].max() < 1e-12 for a in T.ARMS for m in out[a] if m.any())
            for u, p in now.items():
                for (a, k), y in T.rises(p0, {a: p[:, i] for i, a in enumerate(T.ARMS)}, out, both).items(): F[b, s, u, a, k] = y; rows.append(dict(bet=b, seed=s, t=u, arm=a, which=k, rise="%.9g" % y))
            print(b, s, "foretold at pass 100, own losers and winners:", {a: (round(F[b, s, 100, a, "losers"], 2), round(F[b, s, 100, a, "winners"], 2)) for a in T.ARMS}, f"| {time.time() - t:.0f} s", flush=True)
    if not T.TRY:
        T.verdicts(F, 100, places)
        with open("../results/t101-forecast.csv", "w", newline="\n") as f: z = csv.DictWriter(f, rows[0]); z.writeheader(); z.writerows(rows)
