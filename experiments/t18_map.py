"""Topic 18: one pass of alternating pdcfr+ as a map, its derivative, and the modes of that derivative

    python experiments/t18_map.py check          trees, engine, Jacobian and theorem checks -> results/t18-check.txt

The engine is topic 03's (experiments/t03_neartie.py `Run`, rule pdcfr+), which reproduces `lab run`'s
pdcfr+. One pass t, as the code does it (R: positive regret sums, m: the last instantaneous regrets):

    R_p <- d(t-1) R_p, for both players              d(t) = t^2.3 / (t^2.3 + 1)
    s_p = match(R_p + theta m_p), x_p = plan(s_p), for both players
    r_0 = regrets of s_0 against x_1;   R_0 <- max(R_0 + r_0, 0), m_0 = r_0;  s_0', x_0' = match, plan
    r_1 = regrets of s_1 against x_0' (player 0's NEW plan);  R_1 <- max(R_1 + r_1, 0), m_1 = r_1

So each player's regret is measured against its own strategy from before the update, and player 1's
against player 0's strategy from after it. The strategy player p plays depends on z_p = R_p + theta m_p only.

`pass_jacobian` is the exact derivative of that pass at any state (forward mode: every tangent vector is
carried through the same operations, clipping and all). Nothing is differenced.

`Local` is the derivative at an equilibrium on the settled support, where it has a closed form. Write x_I for
the player's own reach of infoset I, S_I for its regret sum, s_I for its strategy, and
  P_p[(I,a), s] = x_p(s) / x_p(I,a) for a sequence s at or below (I,a), 0 elsewhere,
  C_p = per infoset, identity - 1 s_I^T,  W_p = C_p P_p,  T_p = diag(x_I / S_I).
Every supported action of an infoset has the same counterfactual value there, so a change of a player's own
strategy does not move its own regrets, and
  dr_0 = K T_1 dz_1,  dr_1 = -K^T T_0 dz_0,  K = W_0 A W_1^T      (A the payoff matrix on the support).
The two cross gains are each other's transpose with a minus sign. With H = T_0^(1/2) K T_1^(1/2) and its
singular value decomposition H = U diag(h) V^T, the pass falls apart into one 4x4 map per singular value h
(state a, alpha, b, beta: the components of T^(1/2) R and T^(1/2) m along u and v):
  r = h (b + theta beta);  a += r, alpha = r;  q = -h (a + theta alpha);  b += q, beta = q.
Its eigenvalues are 0 and the roots of  l (l-1)^2 + h^2 (l + theta (l-1))^2 = 0:
  small h: a rotation by the angle h a pass, of modulus 1 - theta h^2;
  a root at -1 exactly at h = 2 / (1 + 2 theta).
Singular values of 0 are the neutral directions: N_0 + N_1 - 2 rank(H) eigenvalues at exactly 1 (N_p the
supported sequences of player p, the empty one left out).
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t18")
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/n10/bin/lab-33aca84+n10.exe"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# topic 03's driver by path (analysis/ holds a module of the same name), on the pinned binary
t03 = sys.modules.get("t03_neartie") or load_module("t03_neartie", ROOT / "experiments" / "t03_neartie.py")
t03.LAB = LAB
t03.equilibria.LAB = LAB
ALPHA = t03.ALPHA
SEVEN = ["duel:seed=9", "duel:seed=68", "duel:seed=10", "duel:seed=64", "duel:seed=932+reveal:0.7", "duel:seed=55", "duel:seed=56"]


def scaled(raw, k):
    """The tree with every payoff times k (a rounding copy: the same game in exact arithmetic)"""
    if float(k) == 1.0:
        return raw
    nodes, children, chance, player = raw
    return [(kind, first, edges, inf, value * float(k) if kind == 0 else value) for kind, first, edges, inf, value in nodes], children, chance, player


def engine(name, k="1"):
    return t03.Engine(t03.build(name, scaled(t03.export(name), k)))


# ---------------------------------------------------------------- the engine with a prediction scale


class Run:
    """t03.Run's pdcfr+ with the prediction scaled by theta (a number, or per player an array over sequences).
    theta = 1 plays t03.Run bit for bit (checked). It keeps no support record; `sigma` is the strategy the
    next pass starts from, as there."""

    def __init__(self, eng, theta=1.0):
        self.eng = eng
        self.R = [np.zeros(px.n) for px in eng.px]
        self.m = [np.zeros(px.n) for px in eng.px]
        self.t = 0
        self.set_theta(theta)

    def set_theta(self, theta):
        self.theta = list(theta) if isinstance(theta, (list, tuple)) else [theta, theta]

    @classmethod
    def at(cls, eng, R, m, t, theta=1.0):
        """From a state after pass t"""
        r = cls(eng, theta)
        r.R, r.m, r.t = [a.copy() for a in R], [a.copy() for a in m], t
        return r

    def step(self):
        eng, px = self.eng, self.eng.px
        t = self.t = self.t + 1
        if t > 1:
            f = t03.d(t - 1)
            self.R = [r * f for r in self.R]
        th = self.theta
        sig0 = px[0].match(self.R[0] + th[0] * self.m[0])
        sig1 = px[1].match(self.R[1] + th[1] * self.m[1])
        x1 = px[1].plan(sig1)
        r, _ = px[0].regrets(sig0, eng.gradient(0, x1))
        self.R[0] = np.maximum(self.R[0] + r, 0.0)
        self.m[0] = r
        x0 = px[0].plan(px[0].match(self.R[0] + th[0] * r))
        r, _ = px[1].regrets(sig1, eng.gradient(1, x0))
        self.R[1] = np.maximum(self.R[1] + r, 0.0)
        self.m[1] = r

    def sigma(self):
        f = t03.d(self.t) if self.t else 1.0
        return [self.eng.px[p].match(self.R[p] * f + self.theta[p] * self.m[p]) for p in (0, 1)]

    def plans(self):
        return [self.eng.px[p].plan(s) for p, s in enumerate(self.sigma())]

    def nash_conv(self):
        return self.eng.nash_conv(self.plans()) / self.eng.range


def support(eng, sigma, tau=1e-9):
    """Per player, the sequences played (behaviour above tau) at infosets the player's own play reaches"""
    out = []
    for p in (0, 1):
        px = eng.px[p]
        x = px.plan(sigma[p])
        on = np.zeros(px.n, bool)
        on[1:] = (sigma[p][1:] > tau) & (x[px.seq_parent[1:]] > tau)
        out.append(on)
    return out


# ---------------------------------------------------------------- the exact derivative at any state


def _seg_sum(px, v):
    """sums over each infoset's sequences of the rows of v (rows: all sequences)"""
    return np.add.reduceat(v[1:], px.red, axis=0)


def _d_match(px, z, dz):
    """match(z) and its derivative applied to the columns of dz"""
    on = (z > 0)
    on[0] = False
    pos = np.where(on, z, 0.0)
    tot = _seg_sum(px, pos)
    s = px.match(z)
    d = np.where(on[:, None], dz, 0.0)
    dtot = _seg_sum(px, d)
    inf = px.seq_inf[1:]
    ok = tot[inf] > 0
    out = np.zeros_like(dz)
    out[1:] = np.where(ok[:, None], (d[1:] - s[1:, None] * dtot[inf]) / np.where(ok, tot[inf], 1.0)[:, None], 0.0)
    return s, out


def _d_plan(px, s, ds):
    x = px.plan(s)
    dx = np.zeros_like(ds)
    for k0, k1, s0, s1, off, par in px.levels:
        pr = px.seq_parent[s0:s1]
        dx[s0:s1] = dx[pr] * s[s0:s1, None] + x[pr, None] * ds[s0:s1]
    return x, dx


def _d_regrets(px, s, ds, g, dg):
    u, du = g.copy(), dg.copy()
    r, dr = np.zeros(px.n), np.zeros_like(ds)
    for k0, k1, s0, s1, off, par in reversed(px.levels):
        v = np.add.reduceat(s[s0:s1] * u[s0:s1], off)
        dv = np.add.reduceat(ds[s0:s1] * u[s0:s1, None] + s[s0:s1, None] * du[s0:s1], off, axis=0)
        lens = px.lens[k0:k1]
        r[s0:s1] = u[s0:s1] - np.repeat(v, lens)
        dr[s0:s1] = du[s0:s1] - np.repeat(dv, lens, axis=0)
        np.add.at(u, par, v)
        np.add.at(du, par, dv)
    return r, dr


def propagate(eng, R, m, V, theta=(1.0, 1.0), d=1.0):
    """One pass from the state (R, m) and its derivative applied to the tangent vectors in V's columns.
    V stacks [dR_0, dm_0, dR_1, dm_1] over all sequences. d is the discount applied to R at the start.
    Returns the new (R, m) and the new tangents, stacked the same way."""
    px = eng.px
    n0, n1 = px[0].n, px[1].n
    V = np.asarray(V, float).reshape(2 * (n0 + n1), -1)
    dR0, dm0, dR1, dm1 = d * V[:n0], V[n0:2 * n0], d * V[2 * n0:2 * n0 + n1], V[2 * n0 + n1:]
    R0, R1 = R[0] * d, R[1] * d
    t0, t1 = (np.broadcast_to(np.asarray(t, float), (px[p].n,)) for p, t in enumerate(theta))
    s0, ds0 = _d_match(px[0], R0 + t0 * m[0], dR0 + t0[:, None] * dm0)
    s1, ds1 = _d_match(px[1], R1 + t1 * m[1], dR1 + t1[:, None] * dm1)
    x1, dx1 = _d_plan(px[1], s1, ds1)
    r0, dr0 = _d_regrets(px[0], s0, ds0, eng.A @ x1, eng.A @ dx1)
    on = (R0 + r0 > 0)[:, None]
    nR0, dnR0 = np.maximum(R0 + r0, 0.0), np.where(on, dR0 + dr0, 0.0)
    q0, dq0 = _d_match(px[0], nR0 + t0 * r0, dnR0 + t0[:, None] * dr0)
    x0, dx0 = _d_plan(px[0], q0, dq0)
    r1, dr1 = _d_regrets(px[1], s1, ds1, -(eng.AT @ x0), -(eng.AT @ dx0))
    on = (R1 + r1 > 0)[:, None]
    nR1, dnR1 = np.maximum(R1 + r1, 0.0), np.where(on, dR1 + dr1, 0.0)
    return ([nR0, nR1], [r0, r1]), np.vstack([dnR0, dr0, dnR1, dr1])


def pass_jacobian(eng, R, m, theta=(1.0, 1.0), d=1.0, on=None):
    """The derivative of one pass, on the coordinates of the supported sequences `on` (R and m of each):
    [R_0, m_0, R_1, m_1]. Also returns the largest derivative of a supported coordinate with respect to an
    unsupported one (0 where the support's block feeds on nothing else)."""
    n0, n1 = eng.px[0].n, eng.px[1].n
    full = propagate(eng, R, m, np.eye(2 * (n0 + n1)), theta, d)[1]
    if on is None:
        return full, 0.0
    keep = np.concatenate([on[0], on[0], on[1], on[1]])
    leak = np.abs(full[np.ix_(keep, ~keep)]).max() if (~keep).any() else 0.0
    return full[np.ix_(keep, keep)], float(leak)


def frozen_jacobian(eng, sigma, S, on, theta=(1.0, 1.0), own=True):
    """The derivative of a pass with every coefficient taken at the one profile `sigma` (behaviour, full arrays) and the
    sums S (per infoset), all supported sequences `on` counted as played: the pass as it would be if `sigma` stood
    still. At an equilibrium with its sums it is `pass_jacobian` there; at another profile (the midpoint of a cycle)
    the regrets are not 0, a player's own strategy change moves its own regrets, and `own` keeps those terms.
    theta: per player a number or an array over sequences. Coordinates: [R_0, m_0, R_1, m_1] on the support.
    Also returns, per player, the derivative of the strategy with respect to z (support x support)."""
    px = eng.px
    idx = [np.flatnonzero(o) for o in on]
    s, x, D = [], [], []
    for p in (0, 1):
        q = np.where(on[p], sigma[p], 0.0)
        tot = np.add.reduceat(q[1:], px[p].red)[px[p].seq_inf[1:]]
        q[1:] = np.where(tot > 0, q[1:] / np.where(tot > 0, tot, 1.0), 0.0)
        s.append(q)
        y = np.zeros(px[p].n)
        y[0] = 1.0
        for k0, k1, s0, s1, off, par in px[p].levels:
            y[s0:s1] = y[px[p].seq_parent[s0:s1]] * q[s0:s1]
        x.append(y)
        inf = px[p].seq_inf[idx[p]]
        same = inf[:, None] == inf[None, :]
        sums_ = np.asarray(S[p])[inf]
        d = (np.eye(len(inf)) - q[idx[p]][:, None] * same) * np.divide(1.0, sums_, out=np.zeros(len(inf)), where=sums_ > 0)[:, None]
        full = np.zeros((px[p].n, len(inf)))
        full[idx[p]] = d
        D.append(full)
    G = [[None, None], [None, None]]
    grad = [eng.A @ x[1], -(eng.AT @ x[0])]
    for p in (0, 1):
        o = 1 - p
        G[p][p] = _d_regrets(px[p], s[p], D[p], grad[p], np.zeros_like(D[p]))[1][idx[p]] if own else np.zeros((len(idx[p]),) * 2)
        dx = np.zeros_like(D[o])
        for k0, k1, s0, s1, off, par in px[o].levels:
            pr = px[o].seq_parent[s0:s1]
            dx[s0:s1] = dx[pr] * s[o][s0:s1, None] + x[o][pr, None] * D[o][s0:s1]
        dg = eng.A @ dx if p == 0 else -(eng.AT @ dx)
        G[p][o] = _d_regrets(px[p], s[p], np.zeros((px[p].n, dg.shape[1])), grad[p], dg)[1][idx[p]]
    n0, n1 = len(idx[0]), len(idx[1])
    th = [np.broadcast_to(np.asarray(t, float), (px[p].n,))[idx[p]] for p, t in enumerate(theta)]
    I0, I1 = np.eye(n0), np.eye(n1)
    Z01, Z10 = np.zeros((n0, n1)), np.zeros((n1, n0))
    R0, m0 = np.hstack([I0, 0 * I0, Z01, Z01]), np.hstack([0 * I0, I0, Z01, Z01])
    R1, m1 = np.hstack([Z10, Z10, I1, 0 * I1]), np.hstack([Z10, Z10, 0 * I1, I1])
    z0, z1 = R0 + th[0][:, None] * m0, R1 + th[1][:, None] * m1
    r0 = G[0][0] @ z0 + G[0][1] @ z1
    R0, z0 = R0 + r0, R0 + r0 + th[0][:, None] * r0
    r1 = G[1][1] @ z1 + G[1][0] @ z0
    return np.vstack([R0, r0, R1 + r1, r1]), [D[p][idx[p]] for p in (0, 1)], idx, G


# ---------------------------------------------------------------- the closed form at an equilibrium


def subtree(px, on, x):
    """P over the supported sequences: P[(I,a), s] = x(s) / x(I,a) for s at or below (I,a).
    Rows: supported sequences; columns: the empty sequence and the supported sequences."""
    idx = np.flatnonzero(on)
    col = np.full(px.n, -1)
    col[0] = 0
    col[idx] = np.arange(1, len(idx) + 1)
    P = np.zeros((len(idx), len(idx) + 1))
    for i, j in enumerate(idx):
        P[i, i + 1] = 1.0
        a = px.seq_parent[j]
        while a != 0:
            P[col[a] - 1, i + 1] = x[j] / x[a]
            a = px.seq_parent[a]
    return P, idx


def centre(px, idx, s, M):
    """C M: from every row subtract its infoset's strategy-weighted mean of rows"""
    inf = px.seq_inf[idx]
    _, first, inv = np.unique(inf, return_index=True, return_inverse=True)
    mean = np.add.reduceat(s[idx][:, None] * M, first, axis=0)
    return M - mean[inv]


def cubic_roots(h, theta=1.0):
    """The three roots of l (l-1)^2 + h^2 (l + theta (l-1))^2 = 0"""
    b = 1.0 + theta
    return np.roots([1.0, h * h * b * b - 2.0, 1.0 - 2.0 * h * h * b * theta, h * h * theta * theta])


def log_modulus(h, theta=1.0):
    """log of the largest modulus among the roots, accurate for small h (where the modulus is within rounding
    of 1): Newton on w = log l in 2 sinh(w/2) = i h (1 + theta (1 - e^-w)) from w = i h - theta h^2"""
    if h <= 0:
        return 0.0
    if h < 0.05:
        w = 1j * h - theta * h * h
        for _ in range(30):
            f = 2 * np.sinh(w / 2) - 1j * h * (1 - theta * np.expm1(-w))
            g = np.cosh(w / 2) - 1j * h * theta * np.exp(-w)
            step = f / g
            w -= step
            if abs(step) < 1e-18:
                break
        return float(w.real)
    return float(np.log(np.abs(cubic_roots(h, theta)).max()))


def mode_matrix(h, theta=1.0):
    """The 4x4 map of one singular value, on (a, alpha, b, beta)"""
    def f(v):
        a, al, b, be = v
        r = h * (b + theta * be)
        a, al = a + r, r
        q = -h * (a + theta * al)
        return np.array([a, al, b + q, q])
    return np.column_stack([f(e) for e in np.eye(4)])


class Local:
    """The closed form at strategies `sigma` (an equilibrium on the support `on`) with regret sums S (per
    infoset, internal numbering). theta must be one number here."""

    def __init__(self, eng, on, sigma, S, theta=1.0):
        self.eng, self.on, self.theta, self.sums = eng, on, theta, S
        self.idx, self.W, self.x, self.w, self.Sseq, self.s = [], [], [], [], [], []
        for p in (0, 1):
            px = eng.px[p]
            s = np.where(on[p], sigma[p], 0.0)
            tot = np.add.reduceat(s[1:], px.red)[px.seq_inf[1:]]
            s[1:] = np.where(tot > 0, s[1:] / np.where(tot > 0, tot, 1.0), 0.0)
            x = np.zeros(px.n)
            x[0] = 1.0
            for k0, k1, s0, s1, off, par in px.levels:
                x[s0:s1] = x[px.seq_parent[s0:s1]] * s[s0:s1]
            P, idx = subtree(px, on[p], x)
            self.idx.append(idx)
            self.W.append(centre(px, idx, s, P))
            self.x.append(x)
            self.s.append(s)
            sums = np.asarray(S[p])[px.seq_inf[idx]]
            self.Sseq.append(sums)
            # T^(1/2); 0 at an infoset with an empty regret sum (never moved: checked in `dead`)
            self.w.append(np.sqrt(np.divide(x[px.seq_parent[idx]], sums, out=np.zeros(len(idx)), where=sums > 0)))
        cols = [np.concatenate([[0], i]) for i in self.idx]
        self.cols = cols
        A = eng.A[cols[0]][:, cols[1]]
        self.K = self.W[0] @ (A @ self.W[1].T)
        self.H = self.w[0][:, None] * self.K * self.w[1][None, :]
        # supported sequences at infosets whose sum is 0, and the largest coupling entry they have (0 if they
        # are out of the opponent's reach on the support, so that nothing there moves or matters)
        d0, d1 = self.w[0] == 0, self.w[1] == 0
        self.dead = int(d0.sum() + d1.sum())
        self.dead_coupling = float(max(np.abs(self.K[d0]).max(initial=0.0), np.abs(self.K[:, d1]).max(initial=0.0)))
        self.N = [len(i) for i in self.idx]
        self.infosets = [len(np.unique(eng.px[p].seq_inf[self.idx[p]])) for p in (0, 1)]

    def svd(self):
        if not hasattr(self, "U"):
            self.U, self.h, self.Vt = np.linalg.svd(self.H, full_matrices=True)
            tol = max(self.H.shape) * np.finfo(float).eps * (self.h[0] if len(self.h) else 0.0)
            self.rank = int((self.h > tol).sum())
        return self.h[:self.rank]

    def expected_rank(self):
        """The rank the game's own structure gives, from the realisation plans and not from H: the free
        directions of each player's plan on the support, less those that leave every supported regret of the
        opponent where it is (the moves inside the equilibrium set). Per player: (degrees of freedom, moves)."""
        out = []
        for p in (0, 1):
            px, q = self.eng.px[p], 1 - p
            idx = self.idx[p]
            inf = px.seq_inf[idx]
            un, inv = np.unique(inf, return_inverse=True)
            E = np.zeros((len(un) + 1, len(idx) + 1))
            E[0, 0] = 1.0
            col = np.full(px.n, -1)
            col[0] = 0
            col[idx] = np.arange(1, len(idx) + 1)
            E[inv + 1, np.arange(1, len(idx) + 1)] = 1.0
            for i, k in enumerate(un):
                E[i + 1, col[px.parent[k]]] = -1.0
            A = self.eng.A[self.cols[0]][:, self.cols[1]].toarray()
            G = A if p == 1 else A.T                          # opponent's sequences x p's sequences
            # the opponent's supported regrets are 0 iff its values telescope: G x = F^T v for some v
            opx, oidx = self.eng.px[q], self.idx[q]
            oinf = opx.seq_inf[oidx]
            oun, oinv = np.unique(oinf, return_inverse=True)
            ocol = np.full(opx.n, -1)
            ocol[0] = 0
            ocol[oidx] = np.arange(1, len(oidx) + 1)
            F = np.zeros((len(oun) + 1, len(oidx) + 1))
            F[0, 0] = 1.0
            F[oinv + 1, np.arange(1, len(oidx) + 1)] = 1.0
            for i, k in enumerate(oun):
                F[i + 1, ocol[opx.parent[k]]] = -1.0
            nx, nv = len(idx) + 1, len(oun) + 1
            scale = np.abs(G).max()
            big = np.block([[E, np.zeros((len(un) + 1, nv))], [G / scale, -F.T]])
            sv = np.linalg.svd(big, compute_uv=False)
            rk = int((sv > max(big.shape) * np.finfo(float).eps * sv[0]).sum())
            gap = (sv[rk - 1] / sv[0], sv[rk] / sv[0] if rk < len(sv) else 0.0)
            out.append((len(idx) - len(un), nx + nv - rk, gap))
        return out

    def equilibrium(self):
        """The nearest strategies on the support with every supported regret 0 (least squares in the plans).
        Returns the corrected sigma (full arrays), and the size of the plans' correction"""
        eng = self.eng
        new = [None, None]
        size = 0.0
        for p in (0, 1):
            q = 1 - p
            px = eng.px[p]
            idx, cols = self.idx[p], self.cols[p]
            A = eng.A[self.cols[0]][:, self.cols[1]]
            G = (self.W[0] @ A.toarray()) if p == 1 else -(self.W[1] @ A.toarray().T)
            un, inv = np.unique(px.seq_inf[idx], return_inverse=True)
            E = np.zeros((len(un) + 1, len(cols)))
            E[0, 0] = 1.0
            col = np.full(px.n, -1)
            col[cols] = np.arange(len(cols))
            E[inv + 1, np.arange(1, len(cols))] = 1.0
            for i, k in enumerate(un):
                E[i + 1, col[px.parent[k]]] = -1.0
            x = self.x[p][cols]
            scale = max(np.abs(G).max(), 1e-300)
            M = np.vstack([G / scale, E])
            rhs = -np.concatenate([G @ x / scale, np.zeros(len(E))])
            dx = np.linalg.lstsq(M, rhs, rcond=1e-13)[0]
            y = np.zeros(px.n)
            y[cols] = x + dx
            size = max(size, float(np.abs(dx).max()))
            s = np.zeros(px.n)
            s[idx] = y[idx] / y[px.seq_parent[idx]]
            new[p] = s
        return new, size

    # state <-> modes: the deviation of (R, m) from the fixed point, in symmetrised coordinates

    def modes(self, R, m):
        """The components along the singular vectors of the state (R, m), and the fixed point it circles:
        returns the mode amplitudes (rank x 4: a, alpha, b, beta) and R's neutral part"""
        self.svd()
        k = self.rank
        y = [self.w[p] * R[p][self.idx[p]] for p in (0, 1)]
        mu = [self.w[p] * m[p][self.idx[p]] for p in (0, 1)]
        U, V = self.U[:, :k], self.Vt[:k].T
        a, al, b, be = U.T @ y[0], U.T @ mu[0], V.T @ y[1], V.T @ mu[1]
        rest = [y[0] - U @ a, y[1] - V @ b]
        return np.column_stack([a, al, b, be]), rest

    def state(self, amp, rest):
        """(R, m) over all sequences from mode amplitudes and the neutral part (0 off the support)"""
        k = self.rank
        U, V = self.U[:, :k], self.Vt[:k].T
        R, m = [np.zeros(px.n) for px in self.eng.px], [np.zeros(px.n) for px in self.eng.px]
        over = [np.divide(1.0, w, out=np.zeros(len(w)), where=w > 0) for w in self.w]
        R[0][self.idx[0]] = (rest[0] + U @ amp[:, 0]) * over[0]
        m[0][self.idx[0]] = (U @ amp[:, 1]) * over[0]
        R[1][self.idx[1]] = (rest[1] + V @ amp[:, 2]) * over[1]
        m[1][self.idx[1]] = (V @ amp[:, 3]) * over[1]
        return R, m

    def flow(self, amp):
        """The linear map's course from the mode amplitudes: a function of the number of passes. The slow pair's
        modulus comes from `log_modulus`, not from the 4x4 eigenvalues, whose rounding a million passes would show"""
        k = self.rank
        mats = np.stack([mode_matrix(h, self.theta) for h in self.h[:k]])
        lam, vec = np.linalg.eig(mats)
        lam, vec = lam.astype(complex), vec.astype(complex)
        c = np.linalg.solve(vec, amp.astype(complex)[:, :, None])[:, :, 0]
        zero = np.abs(lam) < 1e-300
        w = np.log(np.where(zero, 1.0, lam))
        small = self.h[:k] < 0.05
        lm = np.array([log_modulus(h, self.theta) for h in self.h[:k]])
        w = np.where(small[:, None] & (np.abs(lam) > 0.5), lm[:, None] + 1j * w.imag, w)

        def at(passes):
            f = np.exp(w * passes)
            if passes:
                f = np.where(zero, 0.0, f)
            return np.real(np.einsum("kij,kj->ki", vec, f * c))
        return at

    def advance(self, amp, passes):
        """The amplitudes after so many passes of the linear map"""
        return self.flow(amp)(passes)

    def nash_conv(self, amp, rest):
        """NashConv over the range of the strategy the next pass starts from, at a state given by its modes"""
        R, m = self.state(amp, rest)
        px = self.eng.px
        return self.eng.nash_conv([px[p].plan(px[p].match(R[p] + self.theta * m[p])) for p in (0, 1)]) / self.eng.range

    def curve(self, amp, rest, passes):
        """NashConv along the linear map's course, after each of `passes` passes"""
        at = self.flow(amp)
        return np.array([self.nash_conv(at(n), rest) for n in passes])


def sums(eng, R, m, theta=(1.0, 1.0)):
    """Per infoset, the sum the strategy is normalised by"""
    return [eng.px[p].positive_sum(R[p] + theta[p] * m[p]) for p in (0, 1)]


def fixed_point(eng, R, m, theta=1.0, on=None):
    """Local at the fixed point the state (R, m) circles: the equilibrium on its support nearest to it and each
    infoset's sum there, S_I = R_I . s_I / |s_I|^2 (R_I's component along the equilibrium's strategy, the part
    the linear map leaves alone when the equilibrium is unique on the support)"""
    th = (theta, theta)
    sig = [eng.px[p].match(R[p] + th[p] * m[p]) for p in (0, 1)]
    on = on or support(eng, sig)
    S = sums(eng, R, m, th)
    L = Local(eng, on, sig, S, theta)
    s, moved = L.equilibrium()
    S2 = []
    for p in (0, 1):
        px = eng.px[p]
        num = np.add.reduceat((R[p] * s[p])[1:], px.red)
        den = np.add.reduceat((s[p] ** 2)[1:], px.red)
        S2.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), S[p]))
    F = Local(eng, on, s, S2, theta)
    F.moved, F.raw, F.S = moved, L, S2
    return F


def decades(logmod):
    """decades of fall per 100,000 passes from a log modulus per pass"""
    return -logmod * 1e5 / np.log(10.0)


def slope(t, nc):
    """Decades of fall per 100,000 passes, and R^2, of a line through log10 NashConv"""
    t, y = np.asarray(t, float), np.log10(np.asarray(nc, float))
    b, a = np.polyfit(t, y, 1)
    res = y - (a + b * t)
    return -b * 1e5, 1 - res @ res / max(((y - y.mean()) ** 2).sum(), 1e-300)


# ---------------------------------------------------------------- checks


def dd_jacobian(eng, R, m, t, on, eps=1e-10):
    """The derivative of pass t from (R, m) (the state after pass t-1) by central differences in double-double,
    on the supported coordinates; relative to each infoset's sum. The truncation error is about eps^2."""
    f03 = sys.modules.get("f03_drift")
    if f03 is None:
        sys.modules.setdefault("t03_neartie", t03)
        f03 = load_module("f03_drift", ROOT / "experiments" / "f03_drift.py")
    n = [eng.px[0].n, eng.px[1].n]
    where = [("R", 0, j) for j in np.flatnonzero(on[0])] + [("m", 0, j) for j in np.flatnonzero(on[0])] + \
            [("R", 1, j) for j in np.flatnonzero(on[1])] + [("m", 1, j) for j in np.flatnonzero(on[1])]
    S = sums(eng, R, m)
    base = f03.DDRun(eng)
    cols = []
    for kind, p, j in where:
        step = eps * S[p][eng.px[p].seq_inf[j]]
        ends = []
        for sign in (1.0, -1.0):
            run = base
            run.t = t - 1
            run.R, run.m = [f03.dd(a) for a in R], [f03.dd(a) for a in m]
            arr = (run.R if kind == "R" else run.m)[p]
            e = np.zeros(n[p])
            e[j] = sign * step
            new = f03.dd_add(arr, (e, np.zeros(n[p])))
            if kind == "R":
                run.R[p] = new
            else:
                run.m[p] = new
            run.step()
            ends.append(([(a[0].copy(), a[1].copy()) for a in run.R], [(a[0].copy(), a[1].copy()) for a in run.m]))
        diff = lambda a, b: f03.dd_float(f03.dd_sub(a, b)) / (2 * step)
        cols.append(np.concatenate([diff(ends[0][0][0], ends[1][0][0])[on[0]], diff(ends[0][1][0], ends[1][1][0])[on[0]],
                                    diff(ends[0][0][1], ends[1][0][1])[on[1]], diff(ends[0][1][1], ends[1][1][1])[on[1]]]))
    return np.column_stack(cols)


def predicted_spectrum(h, N, theta=1.0):
    """The full spectrum the closed form gives for the 2 (N_0 + N_1) coordinates"""
    ev = []
    for x in h:
        ev += list(cubic_roots(x, theta)) + [0.0]
    k = len(h)
    ones = N[0] + N[1] - 2 * k
    return np.array(ev + [1.0] * ones + [0.0] * ones, complex)


def match_spectra(a, b):
    """Largest distance between two spectra under the best one-to-one matching"""
    from scipy.optimize import linear_sum_assignment
    c = np.abs(a[:, None] - b[None, :])
    i, j = linear_sum_assignment(c)
    return float(c[i, j].max())


def check():
    t03.lower_priority()
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    say("experiments/t18_map.py check")
    say(f"binary {LAB}")
    say()
    say("Exported trees, pinned binary against target-alt2/release/lab.exe and the old target/release/lab.exe (2026-12-16):")
    import subprocess
    import tempfile
    for g in SEVEN + ["leduc:cap=1", "signal:seed=5", "leduc:bets=2-2"]:
        got = []
        for b in (LAB, str(ROOT / "target-alt2" / "release" / "lab.exe"), str(ROOT / "target" / "release" / "lab.exe")):
            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / "tree.bin"
                subprocess.run([b, "export", g, str(f)], check=True, capture_output=True)
                got.append(f.read_bytes())
        say(f"  {g}: alt2 {'identical' if got[0] == got[1] else 'DIFFERS'}, old {'identical' if got[0] == got[2] else 'DIFFERS'} ({len(got[0])} bytes)")
    say()
    say("Engine: t18_map.Run (theta 1) against t03.Run, 3,000 passes from the start (R, m and the strategy):")
    for g in SEVEN + ["leduc:cap=1"]:
        eng = engine(g)
        a, b = t03.Run(eng, "pdcfr+"), Run(eng)
        for _ in range(3000):
            a.step()
            b.step()
        same = all(np.array_equal(x, y) for x, y in zip(a.R + a.m + a.sigma, b.R + b.m + b.sigma()))
        say(f"  {g}: {'bit for bit equal' if same else 'DIFFERS'}")
    say()
    say("The derivative on the small duels, at the state after pass T and at the fixed point it circles:")
    for g, T in (("duel:seed=9", 200_000), ("duel:seed=56", 200_000), ("duel:seed=64", 200_000)):
        eng = engine(g)
        r = Run(eng)
        while r.t < T:
            r.step()
        d = t03.d(T)
        on = support(eng, r.sigma())
        J, leak = pass_jacobian(eng, r.R, r.m, d=d, on=on)
        JF = dd_jacobian(eng, r.R, r.m, T + 1, on)
        F = fixed_point(eng, r.R, r.m, on=on)
        h = F.svd()
        zero = [np.zeros(eng.px[p].n) for p in (0, 1)]
        Rstar = [np.where(on[p], F.s[p] * F.S[p][eng.px[p].seq_inf], 0.0) for p in (0, 1)]
        Jstar, leak2 = pass_jacobian(eng, Rstar, zero, on=on)
        Jstar_d, _ = pass_jacobian(eng, Rstar, zero, d=d, on=on)
        ev = np.linalg.eigvals(Jstar)
        pred = predicted_spectrum(h, F.N)
        say(f"  {g} at {T:,}: {F.N[0]} + {F.N[1]} supported sequences in {F.infosets[0]} + {F.infosets[1]} infosets; NashConv {r.nash_conv():.2e}")
        say(f"    derivative against double-double central differences: largest error {np.abs(J - JF).max():.1e} (largest entry {np.abs(J).max():.2f});"
            f" support's block fed by other coordinates: {leak:.1e}, {leak2:.1e}")
        say(f"    distance to the fixed point (plans, largest entry) {F.moved:.1e}; singular values h {np.array2string(h, precision=6)}")
        say(f"    spectrum of the derivative at the fixed point against the closed form: largest distance {match_spectra(ev, pred):.1e}")
        ones = F.N[0] + F.N[1] - 2 * F.rank
        e = F.expected_rank()
        say(f"    eigenvalues at exactly 1: closed form {ones}; the game's count {F.infosets[0]} + {F.infosets[1]} scales + {e[0][1]} + {e[1][1]} moves inside"
            f" the equilibrium set = {F.infosets[0] + F.infosets[1] + e[0][1] + e[1][1]}; computed |l - 1| < 1e-9: {(np.abs(ev - 1) < 1e-9).sum()}")
        say(f"    the frozen derivative (used for the cycles and the dip) against it at the fixed point: {np.abs(frozen_jacobian(eng, F.s, F.S, on)[0] - Jstar).max():.1e}")
        slow = ev[(np.abs(ev - 1) >= 1e-9) & (np.abs(ev) < 1 + 1e-9)]
        lead = slow[np.argmax(np.abs(slow))]
        say(f"    slowest mode: 1 - |l| = {1 - np.abs(lead):.6e} from the eigenvalues, {-np.expm1(log_modulus(h[-1])):.6e} from the closed form,"
            f" |l - 1| = {np.abs(lead - 1):.2e}")
        dd_ = 1 - d
        say(f"    tail discount: 1 - d({T:,}) = {dd_:.1e} a pass, {dd_ / -np.expm1(log_modulus(h[-1])):.1e} of the slow mode's decay; with d in the map the"
            f" spectrum moves by {match_spectra(np.linalg.eigvals(Jstar_d), ev):.1e}")
        # the raw state's own derivative
        evr = np.linalg.eigvals(J)
        near = np.sort(np.abs(evr - 1))[:ones + 2]
        say(f"    at the raw state instead: |l - 1| of the {ones + 2} eigenvalues nearest 1: {np.array2string(near, precision=2)}")
        # propagation over 1,000 real passes: the run itself, and the difference two nearby runs make
        amp, rest = F.modes(r.R, r.m)
        real = Run.at(eng, r.R, r.m, r.t)
        for _ in range(1000):
            real.step()
        a1, rest1 = F.modes(real.R, real.m)
        lin = F.advance(amp, 1000)
        say(f"    1,000 real passes against the linear map: mode amplitudes, |real - map| / |start| = {np.linalg.norm(a1 - lin) / np.linalg.norm(amp):.1e}"
            f" (|real| / |start| = {np.linalg.norm(a1) / np.linalg.norm(amp):.4f})")
        rng = np.random.default_rng(18)
        # a random deviation 1e-6 of the sums, 1,000 passes with and without it
        V = []
        for p in (0, 1):
            e = np.where(on[p], rng.standard_normal(eng.px[p].n) * F.S[p][eng.px[p].seq_inf], 0.0) * 1e-6
            V.append(e)
        kicked = Run.at(eng, [r.R[p] + V[p] for p in (0, 1)], r.m, r.t)
        for _ in range(1000):
            kicked.step()
        da0, dr0 = F.modes(V, zero)
        da1, dr1 = F.modes([kicked.R[p] - real.R[p] for p in (0, 1)], [kicked.m[p] - real.m[p] for p in (0, 1)])
        lin = F.advance(da0, 1000)
        keep = np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(dr0, dr1)))
        say(f"    a random deviation of 1e-6 of the sums, 1,000 passes with against without it: |real - map| / |start| = "
            f"{np.linalg.norm(da1 - lin) / np.linalg.norm(da0):.1e} on the modes, {keep / np.sqrt(sum((x ** 2).sum() for x in dr0)):.1e} on the neutral part")
    (RESULTS / "t18-check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        raise SystemExit(__doc__)
