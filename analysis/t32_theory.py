"""Topic 32: the time on the 2 x 2 dial from first principles, against the lab's runs

    python analysis/t32_theory.py dial      the dial's runs (results/t32-dial.csv) against the formula
    python analysis/t32_theory.py predict   -> results/t32-predicted.csv: for which other share, prediction scale and first multiple of
                                            the sums the run is fast; written before the runs of experiments/t32_window.py

Setting: row 0 has the small share x* = d, player 1's row difference is y - y*, player 2's column difference x - x*, prediction
scale th, sums S1 and S2, g = y*^2 + (1 - y*)^2 (player 1's own factor is 1 up to order d).

Near the equilibrium a pass turns by h, h^2 = g / (S1 S2), and is stable for h < 2 / (1 + 2 th) (topic 19), that is
    S1 S2 > (1 + 2 th)^2 g / 4 =: P.                                                                               (1)
Below P x and y - y* stay of order d but do not settle. Write xi = x / d and eta = (y - y*) / d. With the sums held still, one pass is
    r' = max(r + eta, 0),  xi' = max(r' + th eta, 0) / S1,  eta' = eta - ((1 + th)(xi' - 1) - th (xi - 1)) g / S2,
in which d does not appear. The regrets it leaves behind add, per pass,
    S1' = - d^2 <xi eta>,        S2' = d^2 <(xi' - 1) eta> / g                                                       (2)
(<> the mean over the orbit; the 1 / g comes from y staying at y* while S2 grows). So the time to reach P is C / d^2 for every
rule scale th and start, and the exponent is exactly 2. Where S1 S2 > (1 + th) g / 2 the orbit is a two-cycle, xi = 0, 2, 0, 2, and
    S2' = (1 + 2 th) d^2 / (2 S2)
    S1' = d^2 ((1 + 2 th) g / S2 - 2 S1 / (1 + th))   while S1 S2 < (1 + th)(1 + 2 th) g / 4 (the rare row's sum is cut at 0)
        = (1 + 2 th) d^2 g / (2 S2)                    from there to P                                                (3)
Lower down the orbit is longer and `fast` takes its means numerically.
Start: the first passes at d = 0 leave S1 and Q1; then x = 0 while y climbs to y* along Q0^2 + Q1^2 = const, which takes about
Q1 (integral) / d passes and ends with S2 = Q1 / sqrt(g).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))


def kick(o, th, first=True, scale=1.0, alpha=2.3, passes=4000):
    """The sums the first passes leave as d -> 0. first: player 1, who moves first, has the rare row; else player 2 has the
    rare column (then S1 is the rare player's). Returns (rare player's sum, the other's Q1)"""
    d = 1e-9
    a, b = (d, o) if first else (o, d)
    A = np.array([[1 - a - b, -b], [-a, 0.0]])
    R, Q, m, q = (np.zeros(2) for _ in range(4))

    def play(z):
        z = np.maximum(z, 0)
        return z / z.sum() if z.sum() > 0 else np.full(2, 0.5)
    for t in range(1, passes + 1):
        if t > 1:
            f = (t - 1) ** alpha / ((t - 1) ** alpha + 1)
            R, Q = R * f, Q * f
        x, y = play(R + th * m), play(Q + th * q)
        u = A @ y
        m = u - x @ u
        R = np.maximum(R + m, 0)
        w = -(A.T @ play(R + th * m))
        q = w - y @ w
        Q = np.maximum(Q + q, 0)
        if t == 1 and scale != 1.0:
            R, Q, m, q = R * scale, Q * scale, m * scale, q * scale
    # payoffs here are not scaled to range 1; every quantity below is in these units
    return (R.sum(), Q) if first else (Q.sum(), R)


def fast(S1, S2, th, g, passes=4000, drop=1000):
    """The mean growth rates (2) of S1 and S2 over the orbit at these sums"""
    r, xi, eta, s1, s2 = 0.0, 0.0, -1.7 * g / S2, 0.0, 0.0
    for t in range(passes):
        old = eta
        r = max(r + eta, 0.0)
        new = max(r + th * eta, 0.0) / S1
        eta -= ((1 + th) * (new - 1) - th * (xi - 1)) * g / S2
        if t >= drop:
            s1 -= xi * old
            s2 += (new - 1) * old
        xi = new
    return np.array([s1, s2 / g]) / (passes - drop)


def cycle_time(S1, S2, th, g):
    """C = d^2 x passes until (1) holds: steps of 1% of S2, the mean rates from (3) or, lower down, from the orbit"""
    P, A, B = (1 + 2 * th) ** 2 * g / 4, (1 + th) * (1 + 2 * th) * g / 4, (1 + th) * g / 2
    tau, s = 0.0, np.array([S1, S2])

    def rate(s):
        p = s[0] * s[1]
        if p <= B * 1.02:
            return fast(*s, th, g)
        return np.array([(1 + 2 * th) * g / s[1] - 2 * s[0] / (1 + th) if p < A else (1 + 2 * th) * g / (2 * s[1]), (1 + 2 * th) / (2 * s[1])])
    while s[0] * s[1] < P:
        v = rate(s)
        h = 0.005 / max(abs(v / s))
        n = s + h * rate(s + h / 2 * v)
        if n[0] * n[1] >= P:
            return tau + h * (P - s[0] * s[1]) / (n[0] * n[1] - s[0] * s[1])
        s, tau = n, tau + h
    return 0.0


def formula(o, th, first=True, scale=1.0):
    """(C of the d^-2 term, S1 S2 / P at the start, sums at the start)"""
    g = o * o + (1 - o) ** 2
    S1, Q = kick(o, th, first, scale)
    S2 = np.hypot(*Q) / np.sqrt(g)
    return cycle_time(S1, S2, th, g), S1 * S2 / ((1 + 2 * th) ** 2 * g / 4), S1, S2


def dial():
    d = pd.read_csv(ROOT / "results" / "t32-dial.csv")
    d = d[(d.family != "cai") & (d.other != 0.5) & d.rule.isin(["full", "half"])]
    m = d.groupby(["family", "other", "rule", "d"]).best.median().unstack("d")
    print("C = passes x d^2; the formula's C has no fitted number")
    for (fam, o, rule), r in m.iterrows():
        C, ratio, S1, S2 = formula(o, 1.0 if rule == "full" else 0.5, fam == "x")
        print(f"{fam}* = d, other {o}, {rule}: start S1 {S1:.3f} S2 {S2:.3f}, S1 S2 / P = {ratio:.3f}, C formula {C:.4f} | lab "
              + "  ".join(f"{k:g}: {v * k * k:.4f}" for k, v in r.sort_index(ascending=False).items()))


THETAS, OTHERS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0), np.round(np.arange(0.03, 0.98, 0.02), 2)
FACTORS = (1, 2, 3, 4, 6, 8, 12, 20)


def predict():
    """Before the runs: where S1 S2 / P >= 1 at the start, so that the time goes like 1 / d and not 1 / d^2"""
    rows = []
    for first in (True, False):
        for th in THETAS:
            r = [formula_start(o, th, first) for o in OTHERS]
            rows.append(dict(test="window", family="x" if first else "y", th=th, fast=" ".join(f"{o:.2f}" for o, v in zip(OTHERS, r) if v >= 1), near=" ".join(f"{o:.2f}" for o, v in zip(OTHERS, r) if 0.95 <= v < 1.05)))
    for fam, o, th in (("x", 0.4, 1.0), ("x", 0.4, 0.5), ("x", 0.6, 1.0), ("y", 0.4, 1.0), ("y", 0.4, 0.5), ("y", 0.6, 0.5)):
        r = [formula_start(o, th, fam == "x", F) for F in FACTORS]
        rows.append(dict(test="initial", family=fam, th=th, other=o, fast=" ".join(str(F) for F, v in zip(FACTORS, r) if v >= 1), near=" ".join(f"{F}:{v:.2f}" for F, v in zip(FACTORS, r))))
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results" / "t32-predicted.csv", index=False)
    print(d.to_string(index=False))


def formula_start(o, th, first=True, scale=1.0):
    g = o * o + (1 - o) ** 2
    S1, Q = kick(o, th, first, scale, passes=400)
    return S1 * np.hypot(*Q) / np.sqrt(g) / ((1 + 2 * th) ** 2 * g / 4)


if __name__ == "__main__":
    {"dial": dial, "predict": predict}[sys.argv[1]]()
