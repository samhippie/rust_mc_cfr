"""T52: checks by numbers of T52-proofs.md, and attempts to break the statements. Generator seeds 1,029,100 to 1,029,199.

    python th52_proofs.py fold      1. one deck, fold first: the plan by hand is proved a solution in fractions, n rotations, for every allowed n up to 24
    python th52_proofs.py one       2. one bet each way, one deck: 1,500 hostile decks, and a control outside the conditions
    python th52_proofs.py zeros     3. zeros of c + sum of m U(s - t) against sign changes: logistic, normal, and Cauchy as a control
    python th52_proofs.py smooth    3. random betting trees with logistic and normal luck, 12 to 96 hands
    python th52_proofs.py odd       3b. a smooth rising table of the difference with n rotations, proved in fractions
    python th52_proofs.py orders    4. two orders after one bet: n rotations, proved in fractions, spread
"""
import sys
import time
from fractions import Fraction as Fr

import numpy as np
from scipy.special import erf

import th52_exact as X
import th52_games as P
from th52_games import G

t0 = time.time()


def known(game, play):
    """(rotations from both sides, proved?) of the strategies play(player, place, hand) -> shares, in fractions. `used` is what they play"""
    sigma = []
    for p, side in enumerate(game.side):
        s = np.ones(side.n)
        base = 0 if p == 0 else game.places[0] * game.hands[0]
        for k in range(side.m):
            at, hand = divmod(int(side.number[k]) - base, game.hands[p])
            s[side.start[k]:side.start[k] + side.count[k]] = play(p, at, hand)
        sigma.append(s)
    x = game.plans(sigma)
    return X.certificate(game, x, [v > 0 for v in x])


def fold_part():
    right, all_ = 0, []
    for n in range(2, 25):
        m = 5 * (n - 1) // 4 + 1
        t = m - 1.25 * (n - 1)
        allowed = 4 * m < 6 * (n - 1) and t * (1 + 5 * n / (3 * (n - 1))) < 2.25 - 1e-9
        b, r = float(Fr(2 * m, 3 * (n - 1))), float(Fr(2 * (n - 1) - m, 3 * (n - 1)))
        g = P.poker(P.fold_first(), P.by_rank(range(n + m)), P.deck(n + m))
        got = known(g, lambda p, at, h: (0, 1) if h >= n else (1 - b, b) if (p, at) == (0, 0) else (1 - r, r) if p == 1 else (1, 0)) if 0 < b < 1 and 0 < r < 1 else (None, None, False)
        all_.append((n, m, allowed, got))
        right += (got == (n, n, True)) == allowed
    print("n low cards, m high cards, allowed by the conditions, (rotations from each side, proved):")
    print("  ", all_)
    print(f"conditions and exact check agree in {right} of {len(all_)}; {sum(a[2] for a in all_)} decks allowed")


def one_part():
    rng, most, bad, n = np.random.default_rng(1_029_100), np.zeros(8, int), 0, 0
    wild = np.zeros(30, int)
    for k in range(1500):
        R = int(rng.integers(3, 22))
        p, r = (rng.dirichlet(np.full(R, a)) * (rng.random(R) < q) for a, q in ((rng.choice([0.2, 1, 20]), rng.choice([0.6, 1])) for _ in (0, 1)))
        p, r = np.where(p < 1e-5, 0, p), np.where(r < 1e-5, 0, r)                         # the solver can't tell chances like 1e-12 from none
        if k % 3 == 0:
            r = p.copy()
        eps = float(rng.choice([1, 1, 0.5, 0.25, rng.random()]))
        W = np.outer(p, r)
        W[np.diag_indices(R)] *= 1 - eps
        if (W > 0).sum() < 4:
            continue
        here = np.ix_(W.sum(1) > 0, W.sum(0) > 0)                                        # hands that never come are left out
        W, u = W[here], P.by_rank(range(R))[here]
        P1, Q = 1 + np.exp(rng.uniform(np.log(0.02), np.log(10), 2))
        tree = (0, [(1, [("end", 1.0, 0.0), (0, [("end", 0.0, -1.0), ("end", Q, 0.0)])]), (1, [("end", 0.0, 1.0), ("end", P1, 0.0)])])
        try:
            c = P.count(P.poker(tree, u, W))
        except (RuntimeError, np.linalg.LinAlgError):
            c = dict(ok=False)
        if c["ok"]:
            most[min(c["rotations"], 7)] += 1
        else:
            bad += 1
    for k in range(200):                                                                 # control: the same tree, 14 cards of 4 ranks, equal cards kept apart
        P1, Q = 1 + np.exp(rng.uniform(np.log(0.02), np.log(10), 2))
        tree = (0, [(1, [("end", 1.0, 0.0), (0, [("end", 0.0, -1.0), ("end", Q, 0.0)])]), (1, [("end", 0.0, 1.0), ("end", P1, 0.0)])])
        c = P.count(P.poker(tree, P.by_rank(np.sort(rng.integers(0, 4, 14))), P.deck(14)))
        wild[min(c["rotations"], 29)] += c["ok"]
    print("one bet each way, one deck, hostile decks. Rotations 0, 1, 2, ...:", most.tolist(), "| left out", bad)
    print("control, equal cards kept apart (outside the conditions):", np.trim_zeros(wild, "b").tolist())
    print(f"{time.time() - t0:.0f} s")


def zeros_part():
    rng = np.random.default_rng(1_029_120)
    for name, U in (("logistic", np.tanh), ("normal", erf), ("Cauchy", lambda d: np.arctan(d) * 2 / np.pi)):
        over, tight, n = 0, 0, 6000
        for _ in range(n):
            k = int(rng.integers(2, 9))
            s = np.sort(rng.normal(size=k) * rng.choice([0.5, 2, 5]))
            m = rng.normal(size=k) * np.exp(rng.normal(size=k) * 2)
            t = np.linspace(s[0] - 6, s[-1] + 6, 4001)
            v = m @ U(s[:, None] - t[None])
            v = v - rng.choice(v)                                                        # through a point it takes, else there are few zeros
            z = int((np.diff(np.sign(v[abs(v) > 1e-11 * abs(m).sum()])) != 0).sum())
            r = int((np.diff(np.sign(m)) != 0).sum())
            over, tight = over + (z > r + 1), tight + (z == r + 1)
        print(f"{name}: more zeros than sign changes + 1 in {over} of {n}, exactly as many in {tight}")
    # Cauchy built to break it: two weights of one sign around one of the other sign can give more, looked for on purpose
    hit = 0
    for _ in range(4000):
        s, m = np.array([0, rng.uniform(0.2, 1.5), rng.uniform(1.6, 4)]), np.array([1, -rng.uniform(0.5, 4), rng.uniform(0.2, 2)])
        t = np.linspace(-60, 60, 4001)
        d = m @ (1 / (1 + (s[:, None] - t[None]) ** 2))
        hit += (np.diff(np.sign(d)) != 0).sum() > 2
    print(f"   Cauchy density with 2 sign changes: more than 2 zeros in {hit} of 4000. {time.time() - t0:.0f} s")


def random_tree(rng, depth, who=0):
    if depth == 0 or (depth < 3 and rng.random() < 0.25):
        return ("end", 0.0, float(rng.normal())) if rng.random() < 0.35 else ("end", float(rng.uniform(0.3, 3)), float(rng.normal()) * 0.3)
    return (who, [random_tree(rng, depth - 1, 1 - who if rng.random() < 0.85 else who) for _ in range(rng.integers(2, 4))])


def smooth_part():
    rng, rows, bad = np.random.default_rng(1_029_140), [], 0
    for k in range(40):
        tree = random_tree(rng, int(rng.integers(3, 5)))
        U, width, row = (np.tanh, erf)[k % 2], float(rng.choice([0.15, 0.5, 2])), []
        for R in (12, 24, 48, 96):
            s, t = rng.random((2, R))
            c = P.count(P.poker(tree, U((s[:, None] - t[None]) / width), np.outer(*rng.dirichlet(np.ones(R), 2))), sides=R < 96)
            row.append(c["rotations"] if c["ok"] else -1)
        rows.append(row)
    a = np.array(rows)
    print("40 random trees, smooth luck. Rotations at 12, 24, 48, 96 hands: median", np.nanmedian(np.where(a < 0, np.nan, a), 0), "largest", a.max(0), "left out", (a < 0).sum(0),
          "| trees with 96 hands above 24 by more than 2:", int(((a[:, 3] > a[:, 1] + 2) & (a[:, 1] >= 0)).sum()), f"| {time.time() - t0:.0f} s")


def odd_part():
    for n in (2, 3, 5, 8, 12):
        e, eta, M2, M1 = Fr(1, 20), Fr(1, 100000), 2 * n, 5 * n
        weak = lambda d: (e if d >= 0 else 0) + eta * d
        U = {d: weak(d) for d in range(1 - n, n)}
        delta = {i: eta * (n + 1 - i) for i in range(1, n + 1)}
        for i in range(1, n + 1):
            U[i - M1 - M2] = -1 - delta[i]
            U[i - M2] = -1 + sum(weak(i - j) for j in range(1, n + 1)) / n + Fr(4, 3) * delta[i]
            U[M1 - i] = 1 + sum(weak(k - i) for k in range(1, n + 1)) / n
            U[M1 + M2 - i] = Fr(6, 5) + eta * (n + 1 - i)
        U[-M2], U[M1 - M2], U[M1] = Fr(-1), Fr(1, 10), Fr(6, 5)
        d = sorted(U)
        rising = all(U[a] < U[b] for a, b in zip(d, d[1:]))
        s = list(range(1, n + 1)) + [M1, M1 + M2]
        t = list(range(1, n + 1)) + [M2, M1 + M2]
        # exact payoffs: the certificate reads floats, so it gets the numerators over a common denominator (whole numbers below 2^53)
        L = np.lcm.reduce([int(v.denominator) for v in U.values()])
        u = np.array([[float(U[a - b] * int(L)) for b in t] for a in s])
        whole = all(abs(U[a - b] * int(L)) < 2 ** 53 for a in s for b in t)
        W = np.outer([4.0] * n + [3.0 * n, 2.0 * n], [4.0] * n + [3.0 * n, 2.0 * n])
        tree = (0, [(1, [("end", 1.0, 0.0), (0, [("end", 0.0, -float(L)), ("end", 2.0, 0.0)])]), (1, [("end", 0.0, float(L)), ("end", 2.0, 0.0)])])
        g = P.poker(tree, u, W)
        g.end_chance = np.round(g.end_chance * W.sum())                                  # whole weights instead of rounded chances: the same game times a constant

        def play(p, at, h):
            if h == n + 1:
                return (0, 1)
            if h == n:
                return (1, 0) if at == (0 if p == 0 else 0) else (0, 1)
            return (0.75, 0.25) if at == 0 else (1, 0)
        got = known(g, play)
        g2 = P.poker(P.betting(1, lambda path: 0.5), np.array([[float(U[a - b]) for b in t] for a in s]), W)
        c = P.count(g2)
        print(f"n = {n}: U rises strictly over all {len(d)} differences: {rising}, whole numbers: {whole}. By hand, in fractions: {got}. Solver: {c['rotations']}, sides {c['sides']}, {c['why'] or 'ok'}")


def orders_part():
    rng = np.random.default_rng(1_029_180)
    for n in (1, 2, 3, 6, 12, 20):
        b = float(rng.choice([0.5, 1, 2, 3]))
        q = float(rng.uniform(0.1, 0.9))                                                 # weight of the best hand, 1 for all bluffs together
        first = P.by_rank([*np.arange(n) * 2.0, 99], np.arange(n) * 2.0 + 1)
        second = P.by_rank([*-np.arange(n) * 2.0, 99], -np.arange(n) * 2.0 + 1)
        ok = q * b < (n + 1 + b) / n
        g = P.poker(P.small_tree(b), (first + second) / 2, np.outer(np.r_[np.full(n, 1 / n), q], np.full(n, 1 / n)))
        c = P.count(g)
        s = c["solution"]
        exact = X.certificate(g, s.x, s.used)
        beta, kappa = q * b * n / (n + 1 + b), (n + 1) / (n + 1 + b)
        a, z = P.shares(g, s, 0)[0], P.shares(g, s, 1)[0]
        print(f"n = {n}, bet {b}, allowed {ok}: solver {c['rotations']}, in fractions {exact}, bluffs {beta:.4f} by hand, {a[0][1]:.4f} to {a[n - 1][1]:.4f} solved, calls {kappa:.4f} by hand, {z[0][1]:.4f} solved, "
              f"smallest spread {P.best_spread(g, s, c['rotations'])[0]:.4f}, by hand {1 + n / (1 + b) if n > 1 else 1:.4f}")


dict(fold=fold_part, one=one_part, zeros=zeros_part, smooth=smooth_part, odd=odd_part, orders=orders_part)[sys.argv[1]]()
