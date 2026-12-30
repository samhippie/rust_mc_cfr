"""Checks of the proofs of topic T54 (topics/theory/side-2/T54-proofs.md). One rotation of strength h at held sums, players in turn, full steps, pull p:
    x <- x + h y - p (x - u)    u <- u + p (x - u)    y <- y - h x - p (y - v)    v <- v + p (y - v)        state s = (x, u, y, v)
python th54_theory.py"""
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import eigh


def matrix(h, p):
    M = np.eye(4)
    for i, row in ((0, [1 - p, p, h, 0]), (1, [p, 1 - p, 0, 0]), (2, [-h, 0, 1 - p, p]), (3, [0, 0, p, 1 - p])):
        a = np.eye(4)
        a[i] = row
        M = a @ M
    return M


def form(h, p):
    """V_p(s) as a symmetric matrix. m = 1 - p, W = m x + u, d = x - u, and the same with primes for player 2:
    V = W^2 + m W'^2 + m^2 d^2 + d'^2 / m + 2 h m / (1 + m)^2 (W + d)(W' + d') + (1 + m)^2 p / (h m) (W d' - m d W')"""
    m = 1 - p
    W, d, X, e = np.array([m, 1, 0, 0.0]), np.array([1, -1, 0, 0.0]), np.array([0, 0, m, 1.0]), np.array([0, 0, 1, -1.0])
    V = np.outer(W, W) + m * np.outer(X, X) + m * m * np.outer(d, d) + np.outer(e, e) / m + 2 * h * m / (1 + m) ** 2 * np.outer(W + d, X + e) \
        + (1 + m) ** 2 * p / (h * m) * (np.outer(W, e) - m * np.outer(d, X))
    return (V + V.T) / 2


def constant(h, p1, steps=400):
    """K so that |s_t| <= K prod(1 - p) |s_1| for EVERY falling sequence of pulls that starts at p1: the largest V of a unit state at p1, times all that V can gain while p falls
    from p1 to 0, over the smallest V of a unit state"""
    ps = np.linspace(p1, 0, steps + 1)
    V = [form(h, p) for p in ps]
    gain, worst, low = 0.0, 0.0, np.linalg.eigvalsh(V[0])[0]
    if low <= 0:
        return np.inf
    top = np.linalg.eigvalsh(V[0])[-1]
    worst = top / low
    for a, b in zip(V[:-1], V[1:]):
        gain += np.log(max(1.0, eigh(b, a, eigvals_only=True)[-1]))
        worst = max(worst, top * np.exp(gain) / np.linalg.eigvalsh(b)[0])
    return np.sqrt(worst)


if __name__ == "__main__":
    rng = np.random.default_rng(1_049_990)
    off = 0
    for _ in range(2000):
        h, p = rng.uniform(0.001, 2.5), rng.uniform(0, 0.5)
        M, V = matrix(h, p), form(h, p)
        off = max(off, np.abs(M.T @ V @ M - (1 - p) ** 2 * V).max() / np.abs(V).max())
    print(f"1. V(next state) = (1 - p)^2 V(state), 2,000 random h and p: largest relative miss {off:.1e}")
    print("2. V is positive just where all four eigenvalues have size 1 - p? Smallest eigenvalue of V against the critic's bounds 2p <= h <= (2 - p)^2 / (2 sqrt(1 - p))")
    n = wrong = narrower = 0
    for p in np.linspace(0.001, 0.4, 60):
        for h in np.geomspace(0.002, 2.5, 200):
            inside = 2 * p < h < (2 - p) ** 2 / (2 * np.sqrt(1 - p))
            positive = np.linalg.eigvalsh(form(h, p))[0] > 0
            n, wrong, narrower = n + 1, wrong + (positive and not inside), narrower + (inside and not positive)
    print(f"   {n} pairs: positive outside the bounds {wrong}, inside the bounds and not positive {narrower}")
    print("3. K(h, q), q = 2 p / h at the start: |s_t| <= K prod(1 - p) |s_1| for every falling sequence of pulls (a grid of pulls, upper bound only). Beside it the largest seen with")
    print("   p = 23 / (t + 46) from the very pull p = q h / 2 on, 200 starts. '-': p over 1/2, outside theorem 3. 'edge': condition (i) fails at that pull")
    for q in (0.25, 0.5, 0.75, 0.9):
        out = []
        for h in (0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 1.8):
            p1 = q * h / 2
            if p1 > 0.5:
                out.append(f"{h}: -")
                continue
            if h >= (2 - p1) ** 2 / (2 * np.sqrt(1 - p1)):
                out.append(f"{h}: edge")
                continue
            S = rng.standard_normal((4, 200))
            S /= np.linalg.norm(S, axis=0)
            t, left, seen, low = 23 / p1 - 46, 1.0, 1.0, 1.0
            for _ in range(min(int(60 / h) + 400, 4000)):
                p = 23 / (t + 46)
                S, left, t = matrix(h, p) @ S, left * (1 - p), t + 1
                size = np.linalg.norm(S, axis=0) / left
                seen, low = max(seen, size.max()), min(low, size.min())
            out.append(f"{h}: {constant(h, p1):.1f} ({seen:.1f}, least {low:.2f})")
        print(f"   q = {q}:  " + "  ".join(out))
    print("4. A slide alone: passes until a sum R0 is gone that loses g a pass, over R0 / g. Foretold in the limit: (2c + 1) / (c + 1), and 2 for the growing constant")
    for c in (5, 23, "log"):
        out = []
        for R0 in (1e2, 1e3, 1e4, 1e5, 1e6):
            R = U = R0
            t = 0
            while R > 0:
                t += 1
                k = 5 * np.log10(t + 1) if c == "log" else c
                p = k / (t + 2 * k)
                R += -1 - p * (R - U)
                U += p * (R - U)
            out.append(t / R0)
        k = 5 * np.log10(2e6) if c == "log" else c
        print(f"   c = {c}:", *(f"{v:.3f}" for v in out), f"  (2c + 1) / (c + 1) = {(2 * k + 1) / (k + 1):.3f}" + (" with c of the last pass" if c == "log" else ""))
