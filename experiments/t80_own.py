"""Topic 80, the coordinator's own code: the game "four against four" written anew from the plan's words (states by who is left, both choose at once), exact worths, visits and errors. No line of a80_game.py is used.
    python experiments/t80_own.py pull [DRAWS] [SEED]      before any run: what is a move worth here? The solution of each draw, the best move's worth over an even draw, over the mix and by round, the play's spread; and what a pull of 0.0045 to 0.1 costs at rest (until 17:00 this stopped after 2 / pull rounds a copy, before it rested, and gave 0.15 in place of 0.03 to 0.05 at pull 0.05: found by the helper of topic 80)"""
import itertools, sys
import numpy as np
SETS = {k: list(itertools.combinations(range(4), k)) for k in (4, 3, 2, 1)}


def without(s, i): return s[:i] + s[i + 1:]


def sweep(M, x, y, pick=None):
    """Works back from the last round. x[a, b], y[a, b]: chances [draw, move] in the state where a and b are left. pick: None both play on as given; 0 or 1: that seat answers best instead.
    -> value for seat 1 of every state, and the payoff matrix [draw, i, j] (this round's number / 3 + what follows) of every state with a choice"""
    V, Q = {}, {}
    for a, b in itertools.product(SETS[1], SETS[1]): V[a, b] = np.zeros(len(M))                 # three rounds: the last fighter of each side stays out
    for k in (2, 3, 4):
        for a, b in itertools.product(SETS[k], SETS[k]):
            q = np.empty((len(M), k, k))
            for i in range(k):
                for j in range(k): q[:, i, j] = M[:, a[i], b[j]] / 3 + (V[without(a, i), without(b, j)] if k > 2 else 0)
            Q[a, b] = q; u, w = np.einsum("dij,dj->di", q, y[a, b]), np.einsum("dij,di->dj", q, x[a, b])
            V[a, b] = u.max(1) if pick == 0 else w.min(1) if pick == 1 else (u * x[a, b]).sum(1)
    return V, Q


FULL = (0, 1, 2, 3), (0, 1, 2, 3)
STATES = [(a, b) for k in (4, 3, 2) for a, b in itertools.product(SETS[k], SETS[k])]


def error(M, x, y): return sweep(M, x, y, 0)[0][FULL] - sweep(M, x, y, 1)[0][FULL]


def even(n): return ({s: np.full((n, len(s[0])), 1 / len(s[0])) for s in STATES},) * 2


def visits(x, y):
    r = {s: 0 for s in STATES}; r[FULL] = np.ones(len(x[FULL]))
    for a, b in STATES:
        if len(a) > 2:
            for i in range(len(a)):
                for j in range(len(a)): r[without(a, i), without(b, j)] = r[without(a, i), without(b, j)] + r[a, b] * x[a, b][:, i] * y[a, b][:, j]
    return r


def soft(z): z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


def solved(M, pull, copies, inner=400):
    """Logit play held near a copy that is renewed `copies` times, in turn, state by state from the last round; many copies: the solution. share of even play in the copy: none"""
    x, y = ({s: v.copy() for s, v in z.items()} for z in even(len(M))); V = {}
    for a, b in itertools.product(SETS[1], SETS[1]): V[a, b] = np.zeros(len(M))                 # three rounds: the last fighter of each side stays out
    for k in (2, 3, 4):
        for a, b in itertools.product(SETS[k], SETS[k]):
            q = np.empty((len(M), k, k))
            for i in range(k):
                for j in range(k): q[:, i, j] = M[:, a[i], b[j]] / 3 + (V[without(a, i), without(b, j)] if k > 2 else 0)
            lx = ly = np.zeros((len(M), k)); p, r = x[a, b], y[a, b]
            for _ in range(copies):
                cx, cy, step = lx, ly, .5
                for _ in range(inner): lx = lx + step * (np.einsum("dij,dj->di", q, r) - pull * (lx - cx)); lx -= lx.max(1, keepdims=True); p = soft(lx); ly = ly + step * (-np.einsum("dij,di->dj", q, p) - pull * (ly - cy)); ly -= ly.max(1, keepdims=True); r = soft(ly)
            x[a, b], y[a, b] = p, r; V[a, b] = np.einsum("dij,di,dj->d", q, p, r)
    return x, y


if __name__ == "__main__" and sys.argv[1] == "pull":
    n, seed = int((sys.argv + [128])[2]) if len(sys.argv) > 2 else 128, int(sys.argv[3]) if len(sys.argv) > 3 else 1; M = np.random.default_rng(seed).uniform(-1, 1, (n, 4, 4)); u, v = even(n); E = error(M, u, v); print(f"{n} draws, even play's error {E.mean():.4f}")
    x, y = solved(M, .02, 60); print(f"solution: error {error(M, x, y).mean():.2e}, worst {error(M, x, y).max():.2e}"); V, Q = sweep(M, x, y); r = visits(x, y); rows = []
    for (a, b) in STATES:
        q, k = Q[a, b], len(a)
        for z, w in ((np.einsum("dij,dj->di", q, y[a, b]), x[a, b]), (-np.einsum("dij,di->dj", q, x[a, b]), y[a, b])): rows += [(k, r[a, b][d], z[d].max() - z[d].mean(), z[d].max() - z[d].min(), w[d].max() < .9) for d in range(n)]
    R = np.array(rows, float)
    for k in (4, 3, 2, 0): m = R[R[:, 0] == k] if k else R; w = m[:, 1] / m[:, 1].sum(); print(f"round {5 - k if k else 'all'}: best move over an even draw {w @ m[:, 2]:.4f}, best over worst {w @ m[:, 3]:.4f}, decisions that mix {w @ m[:, 4]:.2f}")
    G = np.zeros((n, 0)); g = np.random.default_rng(2); T = 200; P = []
    for d in range(n):
        for _ in range(T):
            a, b, s, adv = *FULL, 0., []
            while len(a) > 1: q = Q[a, b][d]; i, j = g.choice(len(a), p=x[a, b][d]), g.choice(len(a), p=y[a, b][d]); adv.append((V[a, b][d], s)); s += M[d, a[i], b[j]] / 3; a, b = without(a, i), without(b, j)
            P += [s - before - val for val, before in adv]
    print(f"spread of a decision's result less its worth: {np.std(P):.3f}")
    for pull in (.0045, .01, .022, .05, .1): a, b = solved(M, pull, 1, int(24 / pull)); c, d = solved(M, pull, 8, int(24 / pull)); print(f"pull {pull}: error over even play's at rest from an even copy {error(M, a, b).mean() / E.mean():.2f}, after 8 copies {error(M, c, d).mean() / E.mean():.3f}")
