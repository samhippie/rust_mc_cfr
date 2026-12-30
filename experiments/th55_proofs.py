"""Number checks for topics/theory/side-3/T55-proofs.md. Small tables that meet the conditions of its theorems: 3 x 3, each player has one free direction in the easy game (the third move is a
mix of the other two), and the change's solution lies inside. Half prediction. All games at once.

    th55_proofs.py        -> results/th55-proofs.md         seeds 1,109,960 to 1,109,963"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

say = []


def tell(*a):
    say.append(" ".join(map(str, a)))
    print(*a, flush=True)


def tables(many, seed):
    """Easy games A, changes B (both with payoffs in -1 to 1), and the solution of the change's own game on the easy solutions, inside by 0.05"""
    rng, A, B = np.random.default_rng(seed), [], []
    while len(A) < many:
        a, d, b, c = *rng.uniform(0.3, 1, 2), *rng.uniform(-1, -0.3, 2)
        k, m = rng.uniform(0.3, 0.7, 2)
        rows = np.array([[a, b], [c, d]])
        rows = np.r_[rows, [k * rows[0] + (1 - k) * rows[1]]]
        easy = np.c_[rows, m * rows[:, 0] + (1 - m) * rows[:, 1]]
        change = rng.uniform(-1, 1, (3, 3))
        full = easy + 1e-6 * change                                         # its solution uses all moves, if it is inside
        x = np.linalg.solve(np.c_[np.r_[full.T, [[1, 1, 1]]], [-1, -1, -1, 0]], [0, 0, 0, 1])[:3]
        y = np.linalg.solve(np.c_[np.r_[full, [[1, 1, 1]]], [-1, -1, -1, 0]], [0, 0, 0, 1])[:3]
        if min(x.min(), y.min()) > 0.05:
            A.append(easy)
            B.append(change)
    return np.array(A), np.array(B)


class Run:
    """Half prediction on many tables at once. turns: player 2 sees player 1's new play"""
    def __init__(self, M, turns=True, fade=True):
        g, n, m = M.shape
        self.M, self.turns, self.t, self.fade = M, turns, 0, fade
        self.R, self.r = [np.zeros((g, n)), np.zeros((g, m))], [np.zeros((g, n)), np.zeros((g, m))]
        self.x = [np.full((g, n), 1 / n), np.full((g, m), 1 / m)]
        self.mean, self.weight = [np.zeros((g, n)), np.zeros((g, m))], 0.0

    def play(self, p):
        v = np.maximum(self.R[p] + 0.5 * self.r[p], 0)
        s = v.sum(1, keepdims=True)
        return np.where(s > 0, v / np.where(s > 0, s, 1), 1 / v.shape[1])

    def gain(self, p, other):
        return np.einsum("gij,gj->gi", self.M, other) if p == 0 else -np.einsum("gij,gi->gj", self.M, other)

    def step(self):
        self.t += 1
        d = 1 if not self.fade or self.t == 1 else (self.t - 1) ** 2.3 / ((self.t - 1) ** 2.3 + 1)
        old = [x.copy() for x in self.x]
        w = float(self.t) ** 5
        self.weight += w
        for p in (0, 1):
            self.mean[p] += w * old[p]
        for p in (0, 1):
            u = self.gain(p, self.x[1 - p] if self.turns else old[1 - p])
            self.r[p] = u - (old[p] * u).sum(1, keepdims=True)
            self.R[p] = np.maximum(d * self.R[p] + self.r[p], 0)
            self.x[p] = self.play(p)

    def error(self, x):
        return self.gain(0, x[1]).max(1) + self.gain(1, x[0]).max(1)

    def average(self):
        return [m / self.weight for m in self.mean]

    def better(self):
        a, b = self.error(self.x), self.error(self.average())
        return np.minimum(a, b), b < a

    def take(self, which):
        """The average becomes the play where `which`: each side's sums keep their total, the last regrets are forgotten"""
        for p, a in enumerate(self.average()):
            self.R[p][which] = (self.R[p].sum(1, keepdims=True) * a)[which]
            self.r[p][which] = 0
            self.x[p] = self.play(p)

    def anew(self):
        self.mean, self.weight = [0 * m for m in self.mean], 0.0


def strength(M, x, S):
    """The largest strength of the easy game's rotations at plays x with sums of total S (used moves: all)"""
    W = [np.eye(3) - np.outer(z, np.ones(3)) for z in x]
    h = np.linalg.svd(W[0].T @ M @ W[1] / np.sqrt(S[0] * S[1]), compute_uv=False)
    return h[h > 1e-9]


# 1. the eigenvalues beside a rest point
A, B = tables(200, 1_109_960)
rng = np.random.default_rng(1_109_961)
worst, inside, count = 0.0, 0, 0
for M in A:
    pair = [None, None]
    for p, N in ((0, M.T), (1, M)):                                         # a random solution of the easy game, inside: exact one plus a step along the free direction
        z = np.linalg.lstsq(np.c_[np.r_[N, [[1, 1, 1]]], [-1, -1, -1, 0]], [0, 0, 0, 1], rcond=None)[0][:3]
        free = np.linalg.svd(np.r_[N, [[1, 1, 1]]])[2][-1]
        with np.errstate(divide="ignore"):
            s = np.sort(-z / free)
        low, high = max(s[s < 0], default=0), min(s[s > 0], default=0)
        z = z + rng.uniform(0.7 * low, 0.7 * high) * free
        if z.min() < 0.02:
            break
        pair[p] = z
    if pair[0] is None or pair[1] is None:
        continue
    S = rng.uniform(1, 6, 2)
    state = np.concatenate([S[0] * pair[0], np.zeros(3), S[1] * pair[1], np.zeros(3)])

    def go(v):
        r = Run(M[None], fade=False)
        r.R, r.r = [v[None, :3].copy(), v[None, 6:9].copy()], [v[None, 3:6].copy(), v[None, 9:].copy()]
        r.x = [r.play(0), r.play(1)]
        r.step()
        return np.concatenate([r.R[0][0], r.r[0][0], r.R[1][0], r.r[1][0]])

    J = np.array([(go(state + 1e-6 * e) - go(state - 1e-6 * e)) / 2e-6 for e in np.eye(12)]).T
    h = strength(M, pair, S)
    want = np.concatenate([np.ones(4)] + [np.roots([1, 2.25 * k * k - 2, 1 - 1.5 * k * k, 0.25 * k * k]) for k in h])      # two lengths and two free directions, then each rotation
    want = np.concatenate([want, np.zeros(12 - len(want))])
    got = np.linalg.eigvals(J)
    left = list(got)
    gap = 0.0
    for v in sorted(want, key=lambda v: -abs(v)):
        i = int(np.argmin([abs(v - g) for g in left]))
        gap = max(gap, abs(v - left.pop(i)))
    worst, count = max(worst, gap), count + 1
    others = got[np.argsort(abs(got - 1))[4:]]
    inside += (abs(others).max() < 1) == (h.max() < 1)
tell(f"1. EIGENVALUES of a pass beside a rest point, {count} tables: 1 four times (two lengths, two free directions), the cubic of 1.2 for each rotation, 0 for the rest. Largest gap {worst:.1e}. All others inside the unit circle exactly if h < 1: {inside} of {count}")

# 2. one curve in clock = size x passes
A, B = tables(40, 1_109_962)
SIZES, CLOCKS = (1e-2, 1e-3, 1e-4), (0.1, 0.3, 1.0, 3.0)
seen, plays, low, edge = {}, {}, np.ones(40), np.zeros(40)
for z in SIZES:
    r = Run(A + z * B)
    for c in CLOCKS:
        while r.t < round(c / z):
            r.step()
            if r.t >= 0.1 / z:
                low = np.minimum(low, np.minimum(r.x[0].min(1), r.x[1].min(1)))
        seen[z, c], plays[z, c] = r.error(r.x) / z, np.c_[r.x[0], r.x[1]]
        edge = np.maximum(edge, [strength(M, (x, y), (R1.sum(), R2.sum())).max() for M, x, y, R1, R2 in zip(A, *r.x, *r.R)])
meets = (low > 0.02) & (edge < 0.95)
tell(f"\n2. ONE CURVE. 40 tables. Conditions kept from clock 0.1 to 3 at all sizes (shares above 0.02, strength under 0.95 where looked): {meets.sum()}; a share under 0.02 in {(low <= 0.02).sum()}, strength over 0.95 in {(edge >= 0.95).sum()}. Last strategy, largest gap over clocks 0.1, 0.3, 1, 3 between neighbouring sizes, median (worst)")
for a, b in zip(SIZES, SIZES[1:]):
    e = np.max([abs(seen[a, c] - seen[b, c]) for c in CLOCKS], 0)
    q = np.max([abs(plays[a, c] - plays[b, c]).max(1) for c in CLOCKS], 0)
    tell(f"   {a:g} against {b:g}:", "; ".join(f"{name}: error/size {np.median(e[w]):.1e} ({e[w].max():.1e}), plays {np.median(q[w]):.1e} ({q[w].max():.1e})" for name, w in (("conditions kept", meets), ("the others", ~meets)) if w.any()))

# 3. the timed ladder
Q, FIRST = 1e-2, 1e-2
r, done, keep, look = Run(A + FIRST * B), np.full(40, -1), [None] * 40, 1
while (done < 0).any() and r.t < 60_000:                                    # each table stops at its own look: its state is kept
    r.step()
    if r.t >= look:
        look = max(look + 1, int(look * 1.1))
        e, mean = r.better()
        for g in np.flatnonzero((e <= Q * FIRST / 3) & (done < 0)):
            x = [a[g].copy() for a in (r.average() if mean[g] else r.x)]
            keep[g] = ([r.R[p][g].sum() * x[p] if mean[g] else r.R[p][g].copy() for p in (0, 1)], [0 * r.r[p][g] if mean[g] else r.r[p][g].copy() for p in (0, 1)], x, mean[g])
            done[g] = r.t
ok = np.flatnonzero(done > 0)
h = np.array([strength(A[g], keep[g][2], [v.sum() for v in keep[g][0]]).max() for g in ok])
share = np.array([min(x.min() for x in keep[g][2]) for g in ok])
tell(f"\n3. THE TIMED LADDER, error asked for: size/100. First rung (size {FIRST:g}) to a third of it: {len(ok)} of 40 tables there within 60,000 passes, median {np.median(done[ok]):.0f}, the average taken over in {sum(keep[g][3] for g in ok)}. Then a FIXED number of passes a rung. Last strategy's error/(size/100) at the rungs' ends, sizes 1e-3, 1e-4, .. 1e-8, median (worst)")
good = (h > 0.3) & (h < 0.95) & (share > 0.02)
for n in (20, 60, 200):
    s = Run((A + FIRST * B)[ok])
    s.fade = False                                                          # the pass count differs by table, so the fading is left out from here (under 1e-4 a pass)
    s.R, s.r = [np.array([keep[g][0][p] for g in ok]) for p in (0, 1)], [np.array([keep[g][1][p] for g in ok]) for p in (0, 1)]
    s.x = [s.play(0), s.play(1)]
    out = []
    for k in range(3, 9):
        s.M = (A + 10.0 ** -k * B)[ok]
        for _ in range(n):
            s.step()
        out.append(s.error(s.x) / (Q * 10.0 ** -k))
    for name, w in (("strength .3 to .95, shares over .02", good), ("the others", ~good)):
        if w.any():
            tell(f"   {n} passes a rung, {name} ({w.sum()}):", ", ".join(f"{np.median(e[w]):.2f} ({e[w].max():.3g})" for e in out))

# 4. the average's bound, both players at once
rng = np.random.default_rng(1_109_963)
A, B = tables(50, 1_109_962)
for name, turns, sets in (("both players at once, random tables", False, None), ("in turns, random tables", True, None), ("in turns, easy tables with a change of 1e-2", True, A + 1e-2 * B)):
    most, late = 0.0, 0.0
    for M in [sets] if sets is not None else [rng.uniform(-1, 1, (50, n, m)) for n, m in ((2, 2), (3, 5), (6, 4), (8, 8))]:
        r = Run(M, turns=turns)
        for _ in range(3000):
            r.step()
            if r.t in (1, 2, 5, 20, 100, 500, 3000):
                ratio = float((r.error(r.average()) * r.t / 6 / np.maximum(r.R[0].max(1) + r.R[1].max(1), 1e-300)).max())
                most, late = max(most, ratio), max(late, ratio if r.t >= 100 else 0)
    tell(f"\n4. THE AVERAGE'S BOUND 6S/t, {name}, 7 looks each up to pass 3,000: largest error over bound {most:.3f}, from pass 100 on {late:.3f}")
(Path(__file__).resolve().parent.parent / "results/th55-proofs.md").write_text("Number checks for T55-proofs.md, by th55_proofs.py.\n\n```\n" + "\n".join(say) + "\n```\n", encoding="utf-8", newline="\n")
