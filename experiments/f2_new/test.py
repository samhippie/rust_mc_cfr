"""Tests of f2new.py (NumPy side). Everything on the slow side is written out from the
game file and the description, decision by decision, without using the summed-up code."""
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f2new as f

f.behave(22)
import numpy as np
from scipy.stats import chi2

PATH = f.GAMES + "/signal_seed_14863_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"
rng = np.random.default_rng(20261225)
game = f.Game(PATH)
A = game.A
layout = f.shapes(33, A)
LEGAL = [[a for a in range(A) if game.legal[i, a]] for i in range(game.places)]


def weights(scale, r):
    """Starting weights, with the policy part blown up so that play is far from uniform."""
    flat = f.start_weights(layout, A, r)
    w = f.views(flat, layout)
    w["W3"][:, :A] *= 100 * scale
    w["b3"][:A] *= 100 * scale
    return flat


def slow_outputs(flat):
    """Policy, its logarithm and value of every place, place by place, with math.erf."""
    w = f.views(flat, layout)
    pi, logp, V = [], [], []
    g = lambda v: np.array([x * 0.5 * (1 + math.erf(x / math.sqrt(2))) for x in v])
    for i in range(game.places):
        h = g(game.inputs[i] @ w["W1"] + w["b1"])
        h = g(h @ w["W2"] + w["b2"])
        o = h @ w["W3"] + w["b3"]
        s = sum(math.exp(o[a]) for a in LEGAL[i])
        pi.append([math.exp(o[a]) / s if a in LEGAL[i] else 0.0 for a in range(A)])
        logp.append([math.log(x) if x else None for x in pi[-1]])
        V.append(o[A])
    return pi, logp, V


def slow_advantages(V):
    """{(end, player): advantages}, as the sum of lambda^l times the later deltas."""
    out = {}
    for e in range(game.ends):
        for p in (0, 1):
            places = [s // A for s in game.own[e][p]]
            pay = game.value[e] if p == 0 else -game.value[e]
            v = [V[i] for i in places] + [pay]
            delta = [v[t + 1] - v[t] for t in range(len(places))]
            out[e, p] = [math.fsum(0.95 ** (l - t) * delta[l] for l in range(t, len(places)))
                         for t in range(len(places))]
    return out


def slow_decisions(ends, odd, adv):
    for e, o in zip(ends, odd):
        for p in (0, 1):
            if o == p + 1:
                continue
            for s, a in zip(game.own[e][p], adv[e, p]):
                yield s // A, s % A, a


# ---- 1. the advantages and the spread, game by game
old = weights(12.0, rng)
pi0, logp0, V0 = slow_outputs(old)
lp = f.Learner(game, old, 0.1, 0.05, 100, 10, 0.001, 0.1, False)
fast_pi, fast_logp, fast_V = lp.now()
print("policy of the test: smallest and largest chance of a legal action", min(x for r in pi0 for x in r if x), max(map(max, pi0)))
print("1a. outputs of the network, largest difference: policy",
      abs(fast_pi - np.array(pi0)).max(), "value", abs(fast_V - np.array(V0)).max())
adv_slow = slow_advantages(V0)
adv = f.advantages(game, fast_V)
worst, seen = 0, set()
for d in range(len(adv)):
    e, p = int(game.d_end[d]), int(game.d_player[d])
    t = game.own[e][p].index(int(game.d_slot[d]))
    worst = max(worst, abs(adv[d] - adv_slow[e, p][t]))
    seen.add((e, p, t))
print("1b. advantages:", len(adv), "decisions,", len(seen), "different, expected",
      sum(len(w) for o in game.own for w in o), "largest difference", worst,
      "size of the largest advantage", abs(adv).max())

kinds = f.kinds_of_games(4000, True)
ends, odd = f.draw(game, fast_pi, kinds, rng)
parts = f.split(kinds, rng)
weight = f.counts(game, ends, odd, parts)
plain = statistics.pstdev([a for _, _, a in slow_decisions(ends, odd, adv_slow)])
print("1c. spread:", f.spread_of(adv, weight.sum(0)), "slow", plain,
      "decisions", weight.sum(), "slow", sum(1 for _ in slow_decisions(ends, odd, adv_slow)))

# ---- 2. the loss, decision by decision, away from the old policy
new = old + 0.06 * rng.normal(size=old.size)
alpha, share = 0.1, 0.05
copy, _, _ = slow_outputs(weights(12.0, rng))
lp.set_copy(np.array(copy), None)
spread = plain + 1e-8


def slow_loss(flat, m, tally=None):
    pi, logp, V = slow_outputs(flat)
    gain, pull, value, n = [], [], [], 0
    mine = parts == m
    for i, a, ad in slow_decisions(ends[mine], odd[mine], adv_slow):
        r = pi[i][a] / pi0[i][a]
        gain.append(-min(r * ad, min(max(r, 0.8), 1.2) * ad) / spread)
        k = len(LEGAL[i])
        pull.append(alpha / spread * math.fsum(
            pi[i][b] * math.log(pi[i][b] / ((1 - share) * copy[i][b] + share / k)) for b in LEGAL[i]))
        value.append(0.5 * (V[i] - (ad + V0[i])) ** 2)
        n += 1
        if tally is not None:
            key = ("adv > 0" if ad > 0 else "adv < 0",
                   "ratio < 0.8" if r < 0.8 else "ratio > 1.2" if r > 1.2 else "between")
            tally[key] = tally.get(key, 0) + 1
    return tuple(math.fsum(x) / n for x in (gain, pull, value))


def fast_loss(flat, m, slopes=False):
    w = f.views(flat, layout)
    out, kept = f.forward(w, lp.X)
    b = f.Sums(game, adv, adv > 0, weight[m], True)
    terms, d = f.loss_and_slopes(out, game.legal, b, spread, fast_logp, fast_V, lp.logmix, alpha)
    if not slopes:
        return terms
    g = np.zeros_like(flat)
    f.backward(w, f.views(g, layout), lp.X, kept, d)
    return terms, g


tally = {}
for m in (0, 7):
    a, b = slow_loss(new, m, tally), fast_loss(new, m)
    print(f"2a. minibatch {m}: gain, pull, value", b, "minus slow", [x - y for x, y in zip(b, a)])
print("    decisions in them:", tally)

# ---- 3. slopes against finite differences, every single weight
t = time.time()
_, g = fast_loss(new, 7, True)
h, num = 1e-5, np.empty_like(g)
b7 = f.Sums(game, adv, adv > 0, weight[7], True)


def quick(flat):
    out, _ = f.forward(f.views(flat, layout), lp.X)
    return math.fsum(f.loss_and_slopes(out, game.legal, b7, spread, fast_logp, fast_V, lp.logmix, alpha)[0])


for i in range(g.size):
    x = new.copy()
    x[i] += h
    up = quick(x)
    x[i] -= 2 * h
    num[i] = (up - quick(x)) / (2 * h)
at = 0
for name, shape in layout:
    n = math.prod(shape)
    s = slice(at, at + n)
    at += n
    print(f"3a. {name}: {n} slopes, largest {abs(g[s]).max():.3e}, largest difference {abs(g[s] - num[s]).max():.1e}")
print(f"    whole gradient: |difference| / |gradient| = {np.linalg.norm(g - num) / np.linalg.norm(g):.1e}  ({time.time() - t:.0f} s)")
for j in range(3):   # the plain loss itself, along random directions
    v = rng.normal(size=g.size)
    v /= np.linalg.norm(v)
    s = (sum(slow_loss(new + 1e-5 * v, 7)) - sum(slow_loss(new - 1e-5 * v, 7))) / 2e-5
    print(f"3b. plain loss along a random direction: {s:.10f}, from the gradient {g @ v:.10f}")

# ---- 4. drawing
N = 4_000_000
for o in (0, 1, 2):
    exact = []
    for e in range(game.ends):
        c = game.chance[e]
        for p in (0, 1):
            for s in game.own[e][p]:
                q = pi0[s // A][s % A]
                c *= 0.5 * q + 0.5 / len(LEGAL[s // A]) if o == p + 1 else q
        exact.append(c)
    exact = np.array(exact)
    fast = f.end_chances(game, fast_pi, o)
    got, who = f.draw(game, fast_pi, [(o, N)], rng)
    assert (who == o).all()
    n = np.bincount(got, minlength=game.ends)
    big = exact * N >= 10
    rest = [] if big.all() else [~big]
    e = np.append(exact[big] * N, [exact[r].sum() * N for r in rest])
    k = np.append(n[big], [n[r].sum() for r in rest])
    x = ((k - e) ** 2 / e).sum()
    print(f"4. odd {o}: exact chances sum to {exact.sum():.15f}, largest difference to the program's "
          f"{abs(exact - fast).max():.1e}; {N} draws, chi-square {x:.0f} on {len(e) - 1}, "
          f"p = {chi2.sf(x, len(e) - 1):.3f}")

# ---- 5. minibatches
for name, on in (("a", False), ("d", True)):
    kinds = f.kinds_of_games(49880, on)
    one, two = f.split(kinds, rng), f.split(kinds, rng)
    print(f"5. arm {name}: kinds {kinds}; games a minibatch {np.bincount(one, minlength=16).tolist()}")
    at = 0
    for o, n in kinds:
        c = [np.bincount(x[at:at + n], minlength=16) for x in (one, two)]
        print(f"   kind {o}: {c[0].min()} to {c[0].max()}, sum {c[0].sum()}; second round {c[1].min()} to "
              f"{c[1].max()}; same minibatch in both rounds {np.mean(one[at:at + n] == two[at:at + n]):.4f} (chance 0.0625)")
        at += n
c = np.array([np.bincount(f.split([(0, 1000)], rng)[:3] * 1, minlength=16) for _ in range(4000)]).sum(0)
print("   first three games over 4000 splits, by minibatch (750 expected):", c.min(), "to", c.max())

# ---- 6. single precision
x = np.concatenate([np.linspace(-14, 14, 400001), rng.normal(size=100000)])
a, b = f.gelu(x), f.gelu(x.astype(np.float32))
y = x.astype(np.float32).astype(float)
a = f.gelu(y)
print("6a. GELU single against double, largest difference: value", abs(a[0] - b[0]).max(), "slope", abs(a[1] - b[1]).max())
q = f.start_weights(layout, A, rng)
w = f.views(q, layout)
print("6b. starting weights, largest size by layer:",
      {k: (float(abs(v[:, :3] if k == "W3" else v[:3] if k == "b3" else v).max()),
           float(abs(v[..., 3]).max()) if k in ("W3", "b3") else None) for k, v in w.items()},
      "limits", 33 ** -0.5, 0.125)
s = f.policy(f.forward(w, game.inputs)[0], game.legal)[0]
print("    largest distance of the starting policy from uniform", abs(s - game.uniform).max())
