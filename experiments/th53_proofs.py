"""Topic T53: the numbers in topics/theory/side-2/T53-proofs.md. Seed 1,039,990.

    python experiments/th53_proofs.py
"""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(1_039_990)


def loss(m, t, e_mean, e_var, cov):
    """E |lead| 1{sign of e is wrong} for a lead N(m, t^2) and an estimate e N(e_mean, e_var) with that covariance"""
    best = m * norm.cdf(m / t) + t * norm.pdf(m / t) if t > 0 else max(m, 0)                    # E max(lead, 0)
    if e_var == 0:
        return best - (m if e_mean > 0 else m / 2 if e_mean == 0 else 0)
    z = e_mean / np.sqrt(e_var)
    return best - (m * norm.cdf(z) + cov / np.sqrt(e_var) * norm.pdf(z))


def one_decision():
    print("1. One decision, many signals, mean lead m, usefulness t, luck of a mean 1 (n visits a signal). Loss of lean with the right weight over the better of apart and joined")
    grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    print("   m \\ t " + "".join(f"{t:7}" for t in grid[1:]))
    for m in grid:
        row = []
        for t in grid[1:]:
            w = t * t / (t * t + 1)
            apart, joined, lean = loss(m, t, m, t * t + 1, t * t), loss(m, t, m, 0, 0), loss(m, t, m, w * w * (t * t + 1), w * t * t)
            row.append(lean / min(apart, joined) if min(apart, joined) > 1e-4 else np.nan)
        print(f"   {m:5} " + "".join(f"{v:7.2f}" for v in row))


def estimated(k, moves=2, draws=20_000, visits=40):
    """The rule itself (luck and usefulness estimated from the same visits), one decision, k signals"""
    print(f"2. The same with k = {k} signals, {moves} moves, everything estimated by the topic's rule from {visits} visits a signal: loss over the better of apart and joined; and squared error over that of apart")
    grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    print("   m \\ t " + "".join(f"{t:7}" for t in grid) + "    squared error over apart's: " + "".join(f"{t:7}" for t in grid))
    p = moves - 1
    for m in grid:
        row, sq = [], []
        for t in grid:
            v = rng.standard_normal((draws, k, moves)) * t + np.r_[m, np.zeros(p)] * np.sqrt(2)      # values of the moves, so that leads have mean m root 2 and spread t root 2, luck root 2
            v -= v.mean(-1, keepdims=True)
            x = v + (lambda e: e - e.mean(-1, keepdims=True))(rng.standard_normal((draws, k, moves)))
            s2 = p * rng.chisquare(p * k * (visits - 1), draws) / (p * k * (visits - 1))            # luck of a mean, estimated from the scatter of the visits
            mean = x.mean(1, keepdims=True)
            useful = np.maximum((((x - mean) ** 2).sum((1, 2)) / (k - 1)) - s2, 0)                  # (sum n |m_c - m|^2 - (k - 1) luck) / (N - N / k), in units of a mean
            w = (useful / (useful + s2))[:, None, None]
            lean = (1 - w) * mean + w * x
            lost = [(v.max(-1) - np.take_along_axis(v, e.argmax(-1)[..., None], -1)[..., 0]).mean() for e in (x, np.broadcast_to(mean, x.shape), lean)]
            row.append(lost[2] / min(lost[:2]) if min(lost[:2]) > 1e-4 else np.nan)
            sq.append(((lean - v) ** 2).sum((1, 2)).mean() / ((x - v) ** 2).sum((1, 2)).mean())
        print(f"   {m:5} " + "".join(f"{v:7.2f}" for v in row) + " " * 33 + "".join(f"{v:7.2f}" for v in sq), flush=True)


def matched(q):
    q = np.maximum(q, 0)
    return q / q.sum() if q.sum() > 0 else np.full(len(q), 1 / len(q))


def play(leads, rounds, weight, guard=np.inf):
    """Every round each signal comes once. leads(signal, round, play) -> values of the moves. weight: a number, or None for the topic's estimate. Returns the largest regret of each signal over root of the sum of its squared regrets, and over the rounds"""
    k = 3 if weight is not None else 2
    R, Q, J, U, S = np.zeros((k, 2)), np.zeros(k), np.zeros(2), np.zeros((k, 2)), 0.0
    high = 0.0
    for i in range(rounds):
        for c in range(k):
            n = i + (np.arange(k) < c)
            N = n.sum()
            if weight is not None:
                w = weight
            elif i < 2:
                w = 0.0
            else:
                between, middle = (U**2).sum(1) @ (1 / n), (U.sum(0) ** 2).sum() / N
                luck = (S - between) / (N - k)
                t2 = max((between - middle - (k - 1) * luck) / (N - (n**2).sum() / N), 0)
                w = n[c] * t2 / (n[c] * t2 + luck) if t2 > 0 else 0.0
            if guard < np.inf and (np.maximum(R[c], 0) ** 2).sum() > guard**2 * Q[c]:
                w = 1.0
            s = matched((1 - w) * J / max(N, 1) + w * R[c] / max(n[c], 1))
            v = np.asarray(leads(c, i, s), float)
            r = v - s @ v
            R[c] += r
            J += r
            Q[c] += r @ r
            U[c] += v - v.mean()
            S += ((v - v.mean()) ** 2).sum()
            high = max(high, np.linalg.norm(np.maximum(R[c], 0)) / np.sqrt(Q[c]) if Q[c] > 0 else 0)
    return R.max(1) / rounds, high


def regret():
    print("3. A fixed weight w: signals 1 and 2 pay 1 for the first move, signal 3 pays d = (1 - w) / (1 + 2w) for the second. Largest regret a visit of signal 3 after 100, 1,000 and 10,000 rounds")
    for w in (0.0, 0.5, 0.9):
        d = (1 - w) / (1 + 2 * w)
        f = lambda c, i, s: (1, 0) if c < 2 else (0, d)
        print(f"   w = {w}: d = {d:.3f}; without the guard " + ", ".join(f"{play(f, T, w)[0][2]:.3f}" for T in (100, 1000, 10_000)) + "; with the guard at 2 " + ", ".join(f"{play(f, T, w, 2)[0][2]:.3f}" for T in (100, 1000, 10_000)))
    print("4. The estimated weight against an opponent who sees the play: both signals are pushed to one move until it is played for good, then for 20 rounds signal 1 is paid for the other move and signal 2 for this one, then the same with the moves exchanged")

    def foe():
        state = dict(move=0, sure=0, held=0)

        def pays(c, i, s):
            g = state["move"]
            if state["sure"] < 6:                                # visits in a row at which move g was played for good
                state["sure"] = state["sure"] + 1 if s[g] > 0.999 else 0
                return np.eye(2)[g]
            state["held"] += 1
            if state["held"] == 40:
                state.update(move=1 - g, sure=0, held=0)
            return np.eye(2)[1 - g if c == 0 else g]
        return pays

    for guard in (np.inf, 2.0):
        out = [play(foe(), T, None, guard) for T in (100, 1000, 10_000)]
        print(f"   guard {guard}: regret a visit of the two signals " + ", ".join("/".join(f"{x:.3f}" for x in o[0]) for o in out) + "; largest positive regret over root of the sum of squares " + ", ".join(f"{o[1]:.2f}" for o in out) + f" (proved: {np.sqrt(guard**2 + 1):.2f})")
    high = 0
    for t in range(200):
        A = rng.normal(size=(3, 2)) * rng.choice([0, 0.1, 1])
        noise = rng.normal(size=(300, 3, 2))
        sign = rng.choice([-1, 1], size=3)
        f = lambda c, i, s: A[c] + noise[i, c] + 0.5 * sign[c] * (np.arange(2) == s.argmax())
        high = max(high, play(f, 300, rng.random(), 2)[1])
    print(f"5. 200 random opponents, half of them set against the play, random fixed weights, guard 2: the largest ratio seen is {high:.2f}, proved {np.sqrt(5):.2f}")


if __name__ == "__main__":
    one_decision()
    estimated(16)
    estimated(16, 3)
    estimated(4)
    regret()
