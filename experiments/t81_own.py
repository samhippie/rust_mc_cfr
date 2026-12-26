"""Topic 81, the coordinator's own look before any run: how exact must a value told both hands be, and can 800,000 games teach it?  Uses the draft's solver (d_turn.py) on stored networks; nothing is trained.
The worth of each pair (what I know, what the foe knows) at the end of the solved turn is its exact worth under the network's play, plus an error:
    a number SD:     the same normal error for every pair
    `games G`:       the error of a plain mean of the results of G games of the network against itself with 5% even play, pair by pair: what a table would learn, no guessing from like pairs; a pair never met gets the mean of its place
    python experiments/t81_own.py KIND FIRST LAST        ratio: what a perfect answer wins from S (pull 0.01, deduction, opt-out) over what it wins from the network"""
import os, sys, time
from pathlib import Path
import numpy as np
os.chdir("C:/Users/Sam/repos/claude-scratch"); sys.path[:0] = ["research_topics_11/candidates/d-scripts", "research_topics_11/checks"]; sys.dont_write_bytecode = True
import d_turn as T
SAY = os.environ.get("SAY", "state")


def pairs(s, B, p, k):
    """events' state at the end of the turn, all hands known: my move, the foe's answer, and the place of whoever is next (both, where both move at once). Exact mean and spread of the result (for seat 0) in each, its chance a game under
    95% B + 5% even play.  NOT "my next place and the foe's next place", as the plan has it: whether the foe has a next place, and which, hangs on what I do at mine (SAY = "next places" shows what that does)"""
    e = np.arange(s.E); f = s.f[p, :, min(k, s.D - 1)]; N = s.n * s.A; none = s.n; q = 1 - p; slot = lambda w, j: np.where(j < s.L[w], s.S[w, e, np.minimum(j, s.D)], N)
    x, r, foe = slot(p, np.full(s.E, k)), slot(q, f), slot(q, f + 1) // s.A
    if s.once: mine = slot(p, np.full(s.E, k + 1)) // s.A
    else:
        j = np.full(s.E, k + 1)                                             # my first decision after the foe's answer
        for _ in range(s.D): j += (j < s.L[p]) & (s.f[p, e, np.minimum(j, s.D - 1)] <= f) & (r < N)
        mine = slot(p, j) // s.A; first = (j < s.L[p]) & (s.f[p, e, np.minimum(j, s.D - 1)] == f + 1); foe, mine = np.where(first, none, foe), np.where(first | (foe == none), mine, none)
    if SAY == "next places": a, b = slot(p, np.full(s.E, k + 1)) // s.A, slot(q, f + 1) // s.A; live = (s.L[p] > k) & ((a < none) | (b < none)); key = np.unique(a * (none + 1) + b, return_inverse=True)[1].ravel()
    else: live = (s.L[p] > k) & ((mine < none) | (foe < none)); a = np.where(mine < none, mine, foe); key = np.unique(np.column_stack([x, r, mine, foe]), axis=0, return_inverse=True)[1].ravel()
    even = s.ok / s.ok.sum(1, keepdims=True); X = .95 * B + .05 * even; P, W = s.probs(B), s.probs(X); j = np.arange(s.D + 1)
    late = np.where(j > k, P[p], 1).prod(1) * np.where(j > f[:, None], P[q], 1).prod(1); w = s.c * late; n = key.max() + 1; m = np.bincount(key, w, n); mean = np.bincount(key, w * s.v, n) / np.maximum(m, 1e-300); sq = np.bincount(key, w * s.v ** 2, n) / np.maximum(m, 1e-300)
    met = np.bincount(key, s.c * W[0].prod(1) * W[1].prod(1), n); return live, key, mean, np.sqrt(np.maximum(sq - mean ** 2, 0)), met, a


def told(s, B, how, rng):
    real = s.v.copy(); plain = T.Turn.parts; seen = []
    def parts(B_, odds):
        for p in (0, 1):
            for k in range(s.D):
                if not (s.L[p] > k).any(): continue
                live, key, mean, sd, met, a = pairs(s, B, p, k)
                if how[0] == "games":
                    n = rng.poisson(met * how[1]); z = mean + np.where(n > 0, sd / np.sqrt(np.maximum(n, 1)), 0) * rng.standard_normal(len(mean)); w = np.zeros(len(mean)); w[key] = 1; low = n == 0
                    if low.any(): place = np.zeros(len(mean), int); place[key] = a; t = np.bincount(place, n * z, s.n + 1) / np.maximum(np.bincount(place, n, s.n + 1), 1); z[low] = t[place[low]]
                else: z = mean + how[1] * rng.standard_normal(len(mean))
                u = np.zeros(len(mean), bool); u[key[live]] = True; seen.append(((met[u] * (z - mean)[u] ** 2).sum(), met[u].sum(), u.sum())); s.v = np.where(live, z[key], real)
                for got in plain(s, B_, odds):
                    if got[0] == p and got[1] == k: yield got
                s.v = real
    s.parts = parts; out, gap, _ = s.solve(B, .01, "luck", True); del s.parts; s.v = real; x = np.array(seen); return out, gap, np.sqrt(x[:, 0].sum() / x[:, 1].sum()), int(x[:, 2].sum())


if __name__ == "__main__":
    kind, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t0 = time.process_time()
    for i, (g, r, B) in enumerate(T.runs(kind)):
        if not a <= i < b: continue
        e = g.best(B); base = g.solve(B, .01, "luck", True)[0]; line = f"{g.name} seed {r}: network {e:.4f}, S exact {g.best(base) / e:.2f} |"
        for how in (("sd", 0.),) if SAY != "state" else (("sd", 0.), ("sd", .02), ("sd", .05), ("sd", .1), ("sd", .2), ("games", 8e5), ("games", 8e6)): o, gap, err, n = told(g, B, how, np.random.default_rng([81, i])); line += f" {how[0]} {how[1]:g}: {g.best(o) / e:.2f} (error {err:.3f}, gap {gap:.0e});"
        print(line, f"pairs {n}, {time.process_time() - t0:.0f} s", flush=True)
