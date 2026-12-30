"""T50: the code against known answers, and the statements of T50-proofs.md by numbers, with attempts to break them. Trial seeds 1,009,xxx only.

    th50_tests.py            everything (about half a minute). Prints one line a check, ends with an error at the first failure
"""
import dataclasses
import time

from scipy.optimize import minimize

import th50_run as R
from th50_games import *

t0 = time.time()
HALF = dataclasses.replace(G.RULES["pdcfr+"], theta=0.5)


def say(what, *x):
    print(f"{time.time() - t0:5.1f} s  {what}", *x, flush=True)


# 1. a game solved by hand: a coin under one of three cups worth 1, 2, 3, the seeker lifts one. Shares 6 : 3 : 2, two rotations if chosen, none if dealt
cups = [(1, "look", [("end", -float(v) if j == s else 0.0) for j in range(3)]) for s, v in enumerate((1, 2, 3))]
g = twin(cups, None, "chosen")
s = G.solve(g, inner=True)
assert np.allclose(s.sigma[0][1:4], np.array([6, 3, 2]) / 11) and rank(g, s.used) == 2 and abs(s.value + 6 / 11) < 1e-12
assert counts([shifted(t, -6 / 11) for t in cups], np.array([6, 3, 2]) / 11) == (0, 2, 2, 1)
say("cups: shares 6:3:2, value -6/11, rotations 2 chosen and 0 dealt, m = 2, m2 = 1")

# 2. the planted counts: stash has m pinned mixes, m2 = max(m - 1, 0), 4 rotations if chosen, at every M. rank() agrees with the toolkit's own count
drawn = {}
for seed in range(1009000, 1009008):
    for m in range(4):
        kids, p, y = stash(seed, m)
        for M in (1, 10, 100):
            k, q = dear(kids, p, M)
            assert counts(k, q) == (4 - m, 4, m, max(m - 1, 0)), (seed, m, M, counts(k, q))
        g = twin(k, q, "split")
        s = G.solve(g, inner=True)
        assert rank(g, s.used) == 4 == G._shares(g, s.used)[0] - s.free[0] == G._shares(g, s.used)[1] - s.free[1]
for seed in range(1009130, 1009133):
    for corner in (0, 1):
        kids, p, _ = drawn[seed, corner] = bet(seed, corner)
        a = [counts(*dear(kids, p, M)) for M in (1, 10, 100)]
        assert a[0] == a[1] == a[2] and a[0][2:] == ((3, 2) if corner else (0, 0)) and a[0][1] >= 2, a
        for how in ("dealt", "chosen", "split"):                              # every secret is worth 0, so the value is 0 and the shares are right
            g = twin(kids, p, how)
            assert abs(G.solve(g).value) < 1e-9
say("planted counts hold: stash 8 seeds x 4, bet 3 x 2, M = 1, 10, 100")

# 3. chance deals: M drops out of the run, digit for digit up to rounding
for seed, m in ((1009001, 1), (1009004, 2)):
    kids, p, _ = stash(seed, m)
    e = [np.array(G.run(twin(*dear(kids, p, M), "dealt"), HALF, 60).errors()) * (1 - p[0] + p[0] / M) for M in (1, 7, 100)]
    assert np.allclose(e[0], e[1], rtol=1e-6) and np.allclose(e[0], e[2], rtol=1e-6)
say("dealt: errors after 60 passes agree for M = 1, 7, 100 (up to the common factor)")


# 4. P1: with sums that grow like M at the pick, the seeker's places and the dear secret's later play, the strengths fall like M^0 (one), M^-1/2, M^-1 (m2 of them)
def strengths(kids, p, M, how, sums):
    """the coupling's strengths at the planted solution, sums(player, key) -> S"""
    k, q = dear(kids, p, M)
    g = twin(k, q, how)
    s = G.solve(g, inner=True)
    S = [np.array([sums(i, key) for key in side.keys]) for i, side in enumerate(g.side)]
    n = rank(g, s.used)
    return np.linalg.svd(G.coupling(g, s.x, S), compute_uv=False)[:n], g, s


def natural(M, rng):
    a, b, c, first = rng.uniform(0.3, 3, 4)
    late = {}

    def f(i, key):
        if key in ("pick", "rare or not"):
            return a * M
        if i == 1:
            return late.setdefault(key, b * rng.uniform(0.5, 2)) * M
        z = late.setdefault(key, c * rng.uniform(0.5, 2))
        return z * M if key != "which" and 0 in key else z
    return f


def slopes(kids, p, how, seed):
    h = [strengths(kids, p, M, how, natural(M, np.random.default_rng(seed)))[0] for M in (1e4, 1e6)]
    return np.log(h[1] / h[0]) / np.log(100)


for seed in range(1009000, 1009004):
    for m in range(4):
        kids, p, _ = stash(seed, m)
        m2 = max(m - 1, 0)
        assert np.allclose(slopes(kids, p, "chosen", seed), [0] + [-0.5] * (3 - m2) + [-1] * m2, atol=0.03), (seed, m, slopes(kids, p, "chosen", seed))
        assert np.allclose(slopes(kids, p, "split", seed), [0] + [-0.5] * 3, atol=0.08), (seed, m, slopes(kids, p, "split", seed))
for (seed, corner), (kids, p, _) in drawn.items():
    z = slopes(kids, p, "chosen", seed)
    want = [0] + [-0.5] * (len(z) - 1 - 2 * corner) + [-1] * (2 * corner)
    assert np.allclose(z, want, atol=0.08), (seed, corner, z)
say("P1: the powers of the strengths are 0, -1/2 and -1 as counted, split 0 and -1/2, in both builders")

# 5. P2: for ANY sums the spread is at least C M if m2 >= 1. Try to beat it: random sums over eight decades, then a search. Split, or m2 = 0: the search gets below it
def floor(g, s, n_secrets=4):
    """C x M of P2, one seeker's place: the largest over v (at right angles to the dear row g0 and to all later play) of min_t sum |g0| |v + t y| / |others v|"""
    K = G.coupling(g, s.x)
    rows, names = np.flatnonzero(s.x[0] > 0)[1:], g.side[0].keys
    at = g.side[0].info[rows]
    pick = names.index("pick")
    g0, others, later = K[at == pick][0], K[at == pick][1:], K[at != pick]
    scale = 1 / np.abs(g0).max()
    A = np.vstack([g0 * scale, later / max(np.abs(later).max(), 1e-300)])
    u, w, vt = np.linalg.svd(A)
    null = vt[(np.r_[w, np.zeros(len(vt) - len(w))] > 1e-9)[: len(vt)].sum():]
    y, best, rng = s.sigma[1][s.x[1] > 0][1:], 0.0, np.random.default_rng(0)
    for _ in range(300):
        v = rng.normal(size=len(null)) @ null
        down = np.linalg.norm(others @ v)
        if down > 1e-9 * np.linalg.norm(v):
            t = np.r_[0.0, -v / y]                                            # a sum of |.| is least at one of its kinks
            best = max(best, min(np.abs(g0) @ np.abs(v + z * y) for z in t) / down)
    return best


def least_spread(g, s, tries, seed):
    rng, n = np.random.default_rng(seed), rank(g, s.used)
    sizes = [side.m for side in g.side]

    def kappa(z):
        h = np.linalg.svd(G.coupling(g, s.x, [np.exp(z[:sizes[0]]), np.exp(z[sizes[0]:])]), compute_uv=False)[:n]
        return np.log(h[0] / max(h[-1], 1e-300))
    starts = sorted((rng.uniform(-9, 9, sum(sizes)) for _ in range(tries)), key=kappa)[:2]
    return np.exp(min(minimize(kappa, z, method="Powell", options=dict(maxiter=40, xtol=1e-2, ftol=1e-3)).fun for z in starts))


for seed in range(1009000, 1009003):
    row = []
    for m, how in ((2, "chosen"), (3, "chosen"), (1, "chosen"), (3, "split")):
        kids, p, _ = stash(seed, m)
        out = []
        for M in (30, 3000):
            k, q = dear(kids, p, M)
            g = twin(k, q, how)
            s = G.solve(g, inner=True)
            least = least_spread(g, s, 60, seed)
            if how == "chosen" and m >= 2:
                c = floor(g, s)
                assert least >= 0.999 * c > 0, (seed, m, M, least, c)
                out.append((float(round(least / M, 3)), float(round(c / M, 3))))
            else:
                out.append(float(round(least, 1)))
        row.append(f"m = {m} {how}: {out}")
    say(f"P2, {seed}, M = 30 and 3,000. m2 >= 1: (least spread found / M, floor / M). Else the least spread found:", " | ".join(row))

# 6. P3: split, with the eased start, M drops out up to O(1/M)
for seed, m in ((1009000, 3), (1009003, 0)):
    kids, p, _ = stash(seed, m)
    e = []
    for M in (1e2, 1e3, 1e4, 1e6):
        k, q = dear(kids, p, M)
        out = []
        r = [R.spread(t) for t in kids]                                       # the same D / M for all M
        g = twin(k, q, "split")
        side = g.side[0]
        sigma, sums = g.uniform(), [np.zeros(x.m) for x in g.side]
        sigma[0][side.find("rare or not", 0)], sigma[0][side.find("rare or not", 1)] = 1 / M, 1 - 1 / M
        sums[0][side.keys.index("rare or not")] = M * M * max(r)
        G.run(g, HALF, 30, lambda t, z: out.append(np.r_[z.current()[1], z.current()[0][2:], M * z.current()[0][1]]), start=G.State(g, HALF, sigma, sums))
        e.append(np.array(out))
    d = [np.abs(x - e[-1]).max() for x in e[:-1]]
    assert d[0] > 5 * d[1] > 25 * d[2] and d[2] < 1e-3, d
    say(f"P3, {seed}, m = {m}: largest gap to M = 10^6 within 30 passes, of all shares and of M x the dear share, M = 100, 1,000, 10,000:", ["%.1e" % x for x in d])

# 7. passes by the lab's program are those of the toolkit
kids, p, _ = stash(1009002, 1)
k, q = dear(kids, p, 10)
g = twin(k, q, "chosen")
v = R.solve({"a": g}, {"HALF": R.RULES["HALF"]}, 3000, {"a": 1.0})[0]
seen = []
G.run(g, HALF, 3000, lambda t, r: seen.append(min(r.errors())))
above = np.flatnonzero(np.array(seen) > 1e-4)[-1] + 2
assert above <= v[1e-4] * 1.02 and v[1e-4] <= above * 1.2, (above, v)
say("lab and toolkit need the same passes to 1e-4:", v[1e-4], "stored,", above, "exact")
say("all good")
