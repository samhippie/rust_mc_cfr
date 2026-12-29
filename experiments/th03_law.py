"""Topic T3: the rest of a CFR+ run, foretold from its state after one pass. Nothing is fitted, and the rule isn't run on.

    import th03_law as T                              # ~/.venvs/cfr-lab. CFR+: players in turn, sums floored at 0, averages weighted by the pass
    D = T.run([dict(name="a", game=game, passes=10_000, states=[1000], ends=[316, 1000, 7499, 10_000])], "mine")         # th03_run.rs
    f = T.foretell(game, D["a"], 0, 1000, [8660])     # from its first state, which is after pass 1000: a list, one dictionary a time
    f[0]["last"], f[0]["average"]                     # mean ln of the two errors (NashConv, in payoffs) around pass 8660
    f[0]["parts"]                                     # the average's error alone from: what early passes left, the swings, the sums' growth
    o = T.Own(game, R); z = o.swings(o.R)[2]; T.clock(o, z), T.feeding(o, z)       # how soon the sums double; which swings feed themselves

WORDS. Place: information set. A move is in play while its regret sum is above 0. rho_I: length of the regret sums at place I. A player's
SIZE: L = sum over the player's places of (own reach) x |shares| x rho. Swing: one pair of directions (e, f) in which the last play turns.
h: its step, a singular value of the coupling (th_games.coupling with sums), it turns by 2 arcsin(h/2) a pass. A: how far it swings, in
regrets scaled by sqrt(reach / sum). psi: the same as an angle, psi^2 = A^2 / L. P = A^2 / (4 tan(half the turn a pass)): its action.

THE LAW (small swings, no move comes into play or goes out). The run's OWN SOLUTION: of all solutions on the moves in play the one with
the least sum_I rho_I |x_I| - R.x. So it moves with the lengths if somebody is free. Around it, with the lengths held, each P stands
still. The lengths grow, exactly by |regrets|^2 a pass in rho^2. Averaged over the turns that gives for each P and each rho_I
    d ln P_j = sum_k C_jk P_k,    d rho_I = sum_k q_kI P_k    a pass.   `rates` works C and q out for any tree and any step.
THE CLOCK. The sums double in D = 4 / sum_k h_k^2 psi_k^2 passes, both players alike. One swing in a table, kappa = 1/2 + |x|^2 (1.e)^2 +
|y|^2 (1.f)^2: after pass T0 D grows by 3 + kappa a pass, and with B = 1 + (3 + kappa) (T - T0) / D(T0)
    size of the sums x B^(1/(3 + kappa)),     last error x B^(-(1 + kappa) / (2 (3 + kappa))).      Even solution: powers 2/7 and -3/14.
THE AVERAGE (weights 1, 2, 3, ...). T(T+1)/2 x its error = what best answers gain on  E + T w + (T R - sum of R over the passes),  with E
what the passes up to T0 left for good, w the swings' regrets and R the balanced sums at T. So three parts: 2E/T^2, 2w/T and the growth.
With one swing left they go like T^-2, T^-(5 + 3 kappa)/(6 + 2 kappa) and T^-(2 + kappa)/(3 + kappa). In the long run the last one leads,
unless the solution is even: then it is 0. No swing at all: only the first part, so 1/T^2 for good.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th_games as G                                              # noqa: E402  (sets the number of threads first)
import numpy as np                                                # noqa: E402
import scipy.sparse as sp                                         # noqa: E402
from scipy.optimize import linear_sum_assignment                  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/theory/T03")
DUST = 1e-12                                                      # of the payoff range: a smaller regret sum counts as 0

# ------------------------------------------------------------------------------------------------ the runner


def watched(game, s):
    """The moves that the solution s mixes with at places that both get to"""
    out = []
    for p, side in enumerate(game.side):
        here = (s.x[p][side.parent] > 0) & (game.reach(p, s.x) > 0)
        w = s.used[p] & np.r_[False, np.repeat(here, side.count)]
        out.append(w & np.r_[False, np.repeat(side.sums(w.astype(float)) > 1, side.count)])
    return out


def _text(j):
    whole = lambda v: " ".join(map(str, np.asarray(v, int).tolist()))
    real = lambda v: " ".join(map(repr, np.asarray(v, float).tolist()))
    g, a = j["game"], j["game"].A.tocoo()
    out = [j["name"], j["passes"], repr(float(j.get("theta", 0)))]
    for side in g.side:
        out += [side.m, side.n, whole(side.parent), whole(side.start), whole(side.count)]
    out += [a.nnz, " ".join(f"{i} {k} {v!r}" for i, k, v in zip(a.row.tolist(), a.col.tolist(), a.data.tolist()))]
    out += [whole(w) for w in j.get("watch") or [np.zeros(side.n) for side in g.side]]
    out += [0] if j.get("start") is None else [1, *(real(r) for r in j["start"])]
    out += [len(j["states"]), whole(j["states"]), len(j["ends"]), whole(j["ends"]), repr(DUST * g.size)]
    return " ".join(map(str, out))


def run(jobs, name):
    """CFR+ in turn. A job: name, game, passes, states (passes after which to keep everything), ends (last passes of the windows),
    theta (share of prediction), start (regret sums), watch (moves). Returns by name t, R, G by state (R: regret sums, G: the
    payoffs added up with weight t) and the windows, a line each: last pass, passes, mean ln and largest last error, mean ln of the
    average's error, passes with a watched move at 0, the last such, passes in which a move came into play or went out, the last such"""
    (HOME / f"{name}.txt").write_text("\n".join(map(_text, jobs)))
    r = subprocess.run([HOME / "run.exe", HOME / f"{name}.txt", HOME / f"{name}.bin"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    lines, z, at, out = {}, np.fromfile(HOME / f"{name}.bin"), 0, {}
    for text in r.stdout.splitlines():
        w = text.split()
        lines.setdefault(w[0], []).append([float(v) for v in w[1:]])
    for j in jobs:
        n, k = [side.n for side in j["game"].side], len(j["states"])
        q = z[at:at + k * (1 + 2 * sum(n))].reshape(k, -1)
        c, at = np.cumsum([1, *n, *n]), at + q.size
        out[j["name"]] = dict(t=q[:, 0], R=[q[:, c[0]:c[1]], q[:, c[1]:c[2]]], G=[q[:, c[2]:c[3]], q[:, c[3]:c[4]]],
                              win=np.array(lines.get(j["name"], [])))
    return out


# ------------------------------------------------------------------------------------------------ the state after one pass


def groups(h):
    """Swings of the same speed are locked together: the number of each one's group"""
    return np.r_[0, np.cumsum(h[:-1] - h[1:] > 1e-6 * h[:-1])] if len(h) else np.zeros(0, int)


class Own:
    """The run's own solution and its swings. After `at`: x (plans), sig, S (sums at balance), h, e, f, L. ok: every move in play has a
    share above 0. Regret sums R come by sequence, lengths rho by place.
    MENDED on 29 December 2026, after T3's test half was read: a sum that is only rounding counts as 0 from the start. Before, it kept the
    moves behind it in play. The forecasts in results/th03-*-test.csv are from before (commit e5cfa77): signal-119 and leduc-093 have none
    there and get one now, the others move by 0.4% at most. What that would do to the lines: T3.md, How firm"""

    def __init__(self, game, R):
        self.game, self.sides = game, game.side
        self.R = [np.where(r > DUST * game.size, r, 0.0) for r in R]
        self.now = game.plans([side.share(r) for side, r in zip(game.side, self.R)])
        self.on = [np.flatnonzero((x > 0) & (r > 0)) for x, r in zip(self.now, self.R)]
        self.info = [side.info[on] for side, on in zip(game.side, self.on)]
        self.up = [side.above[on] for side, on in zip(game.side, self.on)]
        self.fixed = game.strategies(self.now)                    # at places without sums above 0 it plays on as it does now
        W = self.turns(self.fixed)
        K = np.asarray(W[0] @ (game.A @ W[1].T))
        self.free, self.some = [], []
        for p, M in ((0, K.T), (1, K)):                           # plans that leave the other's moves in play equally good
            goal = W[1 - p] @ game.gradient(1 - p, self.now[p]) * (1 if p == 0 else -1)
            U, d, V = np.linalg.svd(M)
            r = int((d > 1e-9 * max(d.max(initial=0), 1e-300)).sum())
            self.some.append(self.now[p] + W[p].T @ (V[:r].T @ ((U[:, :r].T @ goal) / d[:r])))
            q, d, _ = np.linalg.svd(W[p].T @ V[r:].T, full_matrices=False)
            self.free.append(q[:, d > 1e-9])
        self.where = [np.zeros(b.shape[1]) for b in self.free]
        self.rho0 = [np.sqrt(self.by_place(p, self.R[p][self.on[p]] ** 2)) for p in (0, 1)]
        self.at(self.rho0)

    def by_place(self, p, v):
        return np.bincount(self.info[p], v, self.sides[p].m)

    def turns(self, sigma):
        """Per player and move in play: how the plan changes if that move is played instead of the mix, per own reach"""
        return [side.regrets(np.eye(side.n), s)[on] for side, s, on in zip(self.sides, sigma, self.on)]

    def _solve(self, p, rho):
        B, on, info = self.free[p], self.on[p], self.info[p]
        if not B.shape[1]:
            return self.some[p]
        B, x, C, c, r = B[on], self.some[p][on], self.R[p][on], self.where[p], rho[p]

        def value(c):
            v = x + B @ c
            n = np.sqrt(self.by_place(p, v * v))
            return v, np.maximum(n, 1e-300), r @ n - C @ v
        v, n, now = value(c)
        for _ in range(200):                                      # Newton: the function is convex
            slope, hess = self._bend(p, B, v, n, r)
            slope = B.T @ ((r / n)[info] * v - C)
            d, t = -np.linalg.lstsq(hess + 1e-13 * np.trace(hess) * np.eye(len(c)), slope, rcond=None)[0], 1.0
            while (new := value(c + t * d))[2] > now + 1e-4 * t * (slope @ d) and t > 1e-10:
                t /= 2
            c, (v, n, now) = c + t * d, new
            if abs(slope @ d) < 1e-20 * max(1, abs(now)) or t <= 1e-10:
                break
        self.where[p] = c
        return self.some[p] + self.free[p] @ c

    def _bend(self, p, B, v, n, r):
        along = np.zeros((self.sides[p].m, B.shape[1]))
        np.add.at(along, self.info[p], (v / n[self.info[p]])[:, None] * B)
        return along, (B * (r / n)[self.info[p]][:, None]).T @ B - (along * (r / n)[:, None]).T @ along

    def at(self, rho):
        self.rho, self.x = rho, [self._solve(p, rho) for p in (0, 1)]
        self.ok = all((self.x[p][self.on[p]] > 1e-12).all() for p in (0, 1))
        if not self.ok:
            return self
        self.reach = [x[u] for x, u in zip(self.x, self.up)]
        self.sig = [x[on] / r for x, on, r in zip(self.x, self.on, self.reach)]
        norm = [np.sqrt(self.by_place(p, self.sig[p] ** 2)) for p in (0, 1)]
        self.S = [np.divide(r, n, out=np.zeros_like(r), where=n > 0) for r, n in zip(rho, norm)]
        self.weight = [np.zeros_like(n) for n in norm]            # |x_I|: own reach x length of the shares
        for p in (0, 1):
            self.weight[p][self.info[p]] = self.reach[p] * norm[p][self.info[p]]
        self.root = [np.sqrt(self.reach[p] / self.S[p][self.info[p]]) for p in (0, 1)]
        self.mid = [self.S[p][self.info[p]] * self.sig[p] for p in (0, 1)]       # regret sums at balance, moves in play
        self.L = [float(w @ r) for w, r in zip(self.weight, rho)]
        sigma = [s.copy() for s in self.fixed]
        for p in (0, 1):
            sigma[p][self.on[p]] = self.sig[p]
        self.W = self.turns(sigma)
        U, h, V = np.linalg.svd(self.root[0][:, None] * np.asarray(self.W[0] @ (self.game.A @ self.W[1].T)) * self.root[1],
                                full_matrices=False)
        r = int((h > 1e-7 * max(h.max(initial=0), 1e-300)).sum())
        self.h, self.e, self.f = h[:r], U[:, :r], V[:r].T
        return self

    def swings(self, R):
        """(a, b, z): the state as coordinates of the swings, and as complex numbers with |z|^2 = action"""
        a, b = (F.T @ (self.root[p] * (R[p][self.on[p]] - self.mid[p])) for p, F in enumerate((self.e, self.f)))
        half = np.arcsin(np.minimum(self.h / 2, 1 - 1e-9))
        return a, b, (a - 1j * (b + a * self.h / 2) / np.cos(half)) / np.sqrt(4 * np.tan(half))

    def angle2(self, z):
        """Square of each swing as an angle"""
        return 4 * np.tan(np.arcsin(np.minimum(self.h / 2, 1 - 1e-9))) * np.abs(z) ** 2 / (sum(self.L) / 2)


# ------------------------------------------------------------------------------------------------ the law


class Next:
    """A player's next plan as a function of its payoff sums, many at once (rows), lengths held: at each place the sums less the number
    that gives them their length again"""

    def __init__(self, o, p):
        side, on = o.sides[p], o.on[p]
        self.o, self.p, self.levels, live = o, p, [], np.bincount(o.info[p], minlength=side.m) > 0
        ones = lambda rows, cols, shape: sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
        for sets, seq in side.levels:
            k, here, every = np.arange(sets.start, sets.stop), on[(on >= seq.start) & (on < seq.stop)], np.arange(seq.start, seq.stop)
            i, j = side.info[here] - sets.start, side.info[every] - sets.start
            self.levels.append((k, here, i, ones(np.arange(len(here)), i, (len(here), len(k))), every,
                                ones(np.arange(len(every)), j, (len(every), len(k))), ones(np.arange(len(k)), side.parent[k], (len(k), side.n)),
                                live[k], np.setdiff1d(every[live[k][j]], here)))

    def __call__(self, U):
        """(strategies, plans)"""
        o, p = self.o, self.p
        u, s, x = np.array(U, float), np.tile(o.fixed[p], (len(U), 1)), np.ones(U.shape)
        for k, on, i, mine, every, all_, up, live, off in reversed(self.levels):
            n, v = np.maximum(np.asarray(mine.sum(0)).ravel(), 1), u[:, on]
            m = (v @ mine) / n
            c = m - np.sqrt(np.maximum((o.rho[p][k] ** 2 - (v - m[:, i]) ** 2 @ mine) / n, 0))
            Q = v - c[:, i]
            c = np.where(live, c, (u[:, every] * o.fixed[p][every]) @ all_)
            s[:, on], s[:, off] = Q / (Q @ mine)[:, i], 0.0
            u += c @ up
        for _, _, _, _, every, *_ in self.levels:
            x[:, every] = x[:, o.sides[p].above[every]] * s[:, every]
        return s, x

    def growth(self, s, g):
        """|regrets|^2 by place, moves in play only, of the strategies s against the payoffs g (rows)"""
        u, out = np.array(g, float), np.zeros((len(g), self.o.sides[self.p].m))
        for k, on, i, mine, every, all_, up, _, _ in reversed(self.levels):
            v = (u[:, every] * s[:, every]) @ all_
            out[:, k] = (u[:, on] - v[:, i]) ** 2 @ mine
            u += v @ up
        return out


def _drift(o, p):
    """d (sums at balance, by sequence) / d rho_I, a column a place, own solution moving along"""
    side, on, info, m = o.sides[p], o.on[p], o.info[p], o.sides[p].m
    v = o.x[p][on]
    n = np.maximum(np.sqrt(o.by_place(p, v * v)), 1e-300)
    M, B = np.zeros((side.n, m)), o.free[p][on]
    M[on, info] = v / n[info]
    if B.shape[1]:
        along, hess = o._bend(p, B, v, n, o.rho[p])
        dx, turn = B @ -np.linalg.lstsq(hess, along.T, rcond=1e-12)[0], np.zeros((m, m))
        np.add.at(turn, info, (v / n[info])[:, None] * dx)
        M[on] += (o.rho[p] / n)[info][:, None] * (dx - (v / n[info])[:, None] * turn[info])
    return M


def rates(o, z, eps=1e-3, grid=5, one_pace=False):
    """(C, q, g, P): d ln P_j = sum_k C[j, k] P_k and d rho_I = sum_k P_k q[p][k, I] a pass, by group g of swings with one speed.
    A pass with the lengths held is brought to normal form up to its square terms. Then the change of P that the growing lengths make is
    averaged over the turns, exactly for all terms of fourth order, on a grid of angles with swings of the tiny size eps. Near a
    resonance 1/D is replaced by D/(D^2 + W^2), W the width over which two swings lock at their present size (critique 1).
    one_pace: as if the sums of all of a player's places grew at the pace of their size L"""
    game, h, r = o.game, o.h, len(o.h)
    half, both = np.arcsin(np.minimum(h / 2, 1 - 1e-9)), np.r_[np.arange(r), np.arange(r)]
    c, g, play = np.sqrt(4 * np.tan(half)), groups(h), [Next(o, p) for p in (0, 1)]
    ng, unit = g.max() + 1, sum(o.L) ** .5 / 2 ** .5
    T = o.root[0][:, None] * o.e, o.root[1][:, None] * o.f
    to = [np.asarray(game.AT @ (o.W[0].T @ T[0])).T, -np.asarray(game.A @ (o.W[1].T @ T[1])).T]    # (a' - a) from y, (b' - b) from x
    start = [np.zeros(side.n) for side in o.sides]
    for p in (0, 1):
        start[p][o.on[p]] = o.mid[p]
    sums = lambda p, w: start[p] + (w / h) @ (-to[1] if p == 0 else to[0])   # payoff sums at the swings' coordinates w (rows)
    second = []                                                   # second derivatives of the plans, seen by the other's swings
    i, j = np.triu_indices(r)
    for p in (0, 1):
        d, I = 2e-3 * unit, np.eye(r) * 2e-3 * unit
        f = lambda w: (play[p](sums(p, w))[1] - o.x[p]) @ to[1 - p].T
        v, t = (f(I[i] + I[j]) + f(-I[i] - I[j]) - f(I[i] - I[j]) - f(I[j] - I[i])) / (4 * d * d), np.zeros((r, r, r))
        t[:, i, j] = t[:, j, i] = v.T
        second.append(t)
    # Coordinates after the update of player O, the other one, N, moving next: A = c Re w of N, B = -c Im(w e^(i half)) of O
    lam = np.exp(2j * np.r_[half, -half])
    al, be = np.r_[c, c] / 2, np.r_[1j * c * np.exp(1j * half), -1j * c * np.exp(-1j * half)] / 2
    LA, LB = (1 - 1j * np.tan(half)) / c, -1j / (c * np.cos(half))
    P = np.bincount(g, np.abs(z) ** 2, ng)
    shape, amp, C, q = z / np.sqrt(np.maximum(P, 1e-300))[g], np.sqrt(P.sum()), np.zeros((ng, ng)), [np.zeros((ng, s.m)) for s in o.sides]
    turn, e0, pairs = np.exp(2j * np.pi * np.arange(grid) / grid), eps * unit, [(k, l) for k in range(ng) for l in range(k, ng)]
    w = np.concatenate([(turn[:, None, None] * np.where(g == k, shape, 0) + (turn[None, :, None] * np.where(g == l, shape, 0) if l > k else 0)
                         + np.zeros((grid, grid, 1))).reshape(-1, r) for k, l in pairs]) * e0
    w2 = np.concatenate([w, w.conj()], 1)
    for O, Y, X, sign in ((1, second[1], second[0], 1), (0, second[0], -second[1], -1)):
        N, on, info = 1 - O, o.on[O], o.info[O]
        live = np.flatnonzero((np.bincount(info, minlength=o.sides[O].m) > 1) & (o.weight[O] > 0))
        next_ = al + h[both] * be
        YY, XX = Y[:, both][:, :, both] * be[:, None] * be, X[:, both][:, :, both] * next_[:, None] * next_
        F, D = (LA[:, None, None] * YY + LB[:, None, None] * (XX - h[:, None, None] * YY)) / 2, lam[:r, None, None] - lam[:, None] * lam
        H = F * D.conj() / (np.abs(D) ** 2 + (2 * np.abs(F) * amp) ** 2 + 1e-300)                                   # the normal form
        move = -sign * LB[:, None] * (T[O].T @ (o.W[O] @ _drift(o, O)[:, live]))
        move = np.concatenate([move, move.conj()])                                                                  # the balance moves
        E = (o.e, o.f)[O]
        share = np.array([E[info == k].T @ E[info == k] / o.rho[O][k] for k in live]).reshape(len(live), r, r)
        gap = np.where((g[:, None] == g[both]) & (np.arange(2 * r) < r), np.inf, lam[:r, None] - lam)
        mix = (h * (h * LB - LA))[:, None] * share[:, :, both] * be / gap + 2 * np.einsum("jpq,qI->Ijp", H, move)   # the swings mix
        real = w - np.einsum("jpq,bp,bq->bj", H, w2, w2, optimize=True)
        a = 2 * (real * al[:r]).real
        b = 2 * (real * be[:r]).real
        before = b + h * a - np.einsum("kpq,bp,bq->bk", X, a, a, optimize=True) / 2
        s, _ = play[O](sums(O, sign * before))
        _, other = play[N](sums(N, a))
        grow = play[O].growth(s, np.asarray((game.A @ other.T).T) if O == 0 else -np.asarray((game.AT @ other.T).T))[:, live] / (2 * o.rho[O][live])
        if one_pace:
            grow = ((grow @ o.weight[O][live]) / (o.weight[O][live] @ o.rho[O][live]))[:, None] * o.rho[O][live]
        change = np.einsum("bj,jI,bI->bj", w.conj(), move[:r], grow, optimize=True) + np.einsum("bj,Ijp,bp,bI->bj", w.conj(), mix, w2, grow, optimize=True)
        dP = 2 * change.real.reshape(len(pairs), grid * grid, r).mean(1)
        got = {k: np.bincount(g, v, ng) / e0 ** 4 for k, v in zip(pairs, dP)}
        for n, (k, l) in enumerate(pairs):
            if k == l:
                C[k, k] += got[k, k][k]
                q[O][k, live] = grow.reshape(len(pairs), grid * grid, -1).mean(1)[n] / e0 ** 2
            else:
                C[k, l] += got[k, l][k] - got[k, k][k]
                C[l, k] += got[k, l][l] - got[l, l][l]
    return C, q, g, P


def clock(o, z):
    """Passes in which the sums would double at their present pace"""
    return 4 / (o.h ** 2 @ o.angle2(z))


def feeding(o, z, one_pace=False):
    """(alone, together): d ln(swing as an angle) / d ln(size of the sums), for each group of swings if it swung alone, and for the sum of
    all squares as they stand now. Above 0 it feeds itself. In a table alone is -(1 + kappa)/2. nan: this swing stands at 0"""
    C, q, g, P = rates(o, z, one_pace=one_pace)
    square = np.bincount(g, o.angle2(z), len(P))

    def shrink(k, new):                                           # what sums that grow by `new` (by place) take off the angle squared of group k
        size, slower, i = sum(o.weight[p] @ new[p] for p in (0, 1)) / sum(o.L), 0.0, np.flatnonzero(g == k)
        for p in (0, 1):
            sits = np.bincount(o.info[p], np.abs((o.e, o.f)[p][:, i] @ z[i]) ** 2 / P[k], o.sides[p].m)
            slower += sits @ np.divide(new[p], o.rho[p], out=np.zeros_like(o.rho[p]), where=o.rho[p] > 0) / 2 / (1 - o.h[i[0]] ** 2 / 4)
        return slower + size, size
    alone, total, every = np.full(len(P), np.nan), 0.0, [P @ v for v in q]
    for k in np.flatnonzero(P > 1e-20 * P.sum()):
        less, size = shrink(k, [v[k] for v in q])
        alone[k] = (C[k, k] - less) / 2 / size
        less, size = shrink(k, every)
        total += square[k] * (C[k] @ P - less) / 2 / size
    return alone, total / square.sum()


def follow(o, z, t0, times, grow=0.2, one_pace=False):
    """From the state (o, z) after pass t0. Yields at each time (pass, z, integral of the balanced sums over the passes)"""
    t, area = float(t0), [np.zeros(len(on)) for on in o.on]
    for goal in times:
        while t < goal - 1e-9:
            C, q, g, P = rates(o, z, one_pace=one_pace)
            up, faster = [P @ v for v in q], C @ P
            rel = max(np.divide(2 * u, r, out=np.zeros_like(r), where=r > 0).max(initial=0) for u, r in zip(up, o.rho))
            dt = min(goal - t, grow / max(rel, 1e-300), 0.35 * t, 0.15 / max(np.abs(faster).max(initial=0), 1e-300))
            e, f, mid, z = o.e, o.f, o.mid, z * np.exp(faster * dt / 2)[g]
            o.at([np.sqrt(r * r + 2 * r * u * dt) for r, u in zip(o.rho, up)])
            if not o.ok or len(o.h) != len(z):
                return
            area = [a + dt * (m + n) / 2 for a, m, n in zip(area, mid, o.mid)]
            over = (o.e.T @ e + o.f.T @ f) / 2                    # which swing is which, after the lengths have changed
            new, old = linear_sum_assignment(-np.abs(over))
            z, before = np.zeros(len(z), complex), z
            for i, j in zip(new, old):
                m = np.flatnonzero(g == g[j])
                z[i] = over[i, m] @ before[m] if len(m) > 1 else before[j]
            t += dt
        yield goal, z, area


def foretell(game, D, k, t0, times, turns=64, seed=0):
    """From state k of a run D, taken after pass t0. For each time: t, last, average (mean ln of the errors over the turns), parts, seen (the
    number of swings that aren't 0), clock, h, angle2, L, z. The list ends early if by the law itself a move in play goes out, and is
    empty if the moves in play hold no solution"""
    o, rng, out = Own(game, [r[k] for r in D["R"]]), np.random.default_rng(seed), []
    if not o.ok or not len(o.h) or game.nash_conv(game.plans(game.strategies([np.maximum(x, 0) for x in o.x]))) > 1e-9 * game.range:
        return out
    a0, b0, z = o.swings(o.R)
    G0, n0, mid0 = [g[k] for g in D["G"]], t0 * (t0 + 1) / 2, o.mid
    against = [game.gradient(p, o.x[1 - p]) for p in (0, 1)]      # what every move gets against the own solution
    # E: the weighted payoffs of the passes up to t0 less what swings and balance hold of them. Player 2's regrets come half a pass later
    # than the plans that the weights belong to, hence t0 + 1
    early = [G0[0].copy(), G0[1] + (t0 + 1) * (game.gradient(1, o.now[0]) - against[1])]
    early[0][o.on[0]] -= t0 * (o.R[0][o.on[0]] - mid0[0]) + o.e @ (b0 / o.h + a0) / o.root[0]
    early[1][o.on[1]] -= (t0 + 1) * o.R[1][o.on[1]] - t0 * mid0[1] - o.f @ (a0 / o.h) / o.root[1]
    for T, z, area in follow(o, z, t0, times):
        n, g, half, x = T * (T + 1) / 2, groups(o.h), np.arcsin(np.minimum(o.h / 2, 1 - 1e-9)), o.x
        size, step, rows = np.sqrt(4 * np.tan(half)), 2.0, []
        gain = lambda f, p: game.side[p].values(f)[0][0] - x[p] @ f
        rest = [(n - n0) * v for v in against]
        growth = [T * m - s - t0 * m0 for m, s, m0 in zip(o.mid, area, mid0)]
        paid = sum(x[p] @ G0[p] for p in (0, 1))
        for _ in range(60):                                       # angles that fill the torus of the turns evenly
            step = (1 + step) ** (1 / (g.max() + 2))
        start, step = rng.uniform(size=g.max() + 1), step ** -(1.0 + np.arange(g.max() + 1))
        for i in range(turns):
            w = size * z * np.exp(2j * np.pi * (start + i * step))[g]
            a, b = w.real, -(w * np.exp(1j * half)).imag
            swing = o.e @ a / o.root[0], o.f @ b / o.root[1]
            held = T * swing[0] + o.e @ (b / o.h + a) / o.root[0], T * swing[1] - o.f @ (a / o.h) / o.root[1]
            sigma, total, only = [s.copy() for s in o.fixed], paid, 0.0
            for p in (0, 1):
                R, f, v = np.maximum(o.mid[p] + swing[p], 0), early[p] + rest[p], rest[p].copy()
                sigma[p][o.on[p]] = R / np.maximum(o.by_place(p, R), 1e-300)[o.info[p]]
                f[o.on[p]] += held[p] + growth[p]
                v[o.on[p]] += held[p]
                total, only = total + gain(f, p), only + gain(v, p)
            rows.append((np.log(max(game.nash_conv(game.plans(sigma)), 1e-300)), np.log(max(total / n, 1e-300)), only / n))
        for p in (0, 1):
            growth[p], v = rest[p].copy(), growth[p]
            growth[p][o.on[p]] += v
        last, average, swings = np.mean(rows, 0).tolist()
        parts = dict(early=(paid + sum(gain(early[p] + rest[p], p) for p in (0, 1))) / n, swing=swings, growth=sum(gain(growth[p], p) for p in (0, 1)) / n)
        P = np.bincount(g, np.abs(z) ** 2)
        out.append(dict(t=T, last=last, average=average, parts=parts, seen=int((P > 1e-12 * P.sum()).sum()), clock=clock(o, z), h=o.h.copy(),
                        angle2=o.angle2(z), L=sum(o.L) / 2, z=z.copy()))
    return out
