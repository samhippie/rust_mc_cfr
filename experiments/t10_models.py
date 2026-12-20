"""Topic 10: exact small models for the derivations in analysis/t10_notes.md

    python experiments/t10_models.py PART

Every model here is small enough that each quantity is exact; each part checks one
derivation of the notes against a simulation of the actual nonlinear update (regret
matching+ with the floor, the prediction, and where named gainp's fit and the pace).

p2       Problem 2 / P2. One infoset with n actions whose utilities respond to its own
         strategy, u = -c K0 (sigma - sigma*), sigma* with the cycling action at share s.
         For each (n, s, K0's kind, theta): the onset scale c* found by bisection on the
         simulated update (a perturbation of 1e-7 grows over 4,000 passes, or not), against
         the linear prediction (the largest real eigenvalue of Q K / S reaching 2/(1+2 theta),
         Q = (I - sigma 1')(I - 1 sigma')) and against the raw rank-one form
         c* / S = 2/(1+2 theta) / (1 - 2s + n s^2). Also the lab's projected fit of k read
         off the simulated passes just above onset, against S times that eigenvalue.
         -> results/t10-p2-model.csv
thresh   Problem 2, coupling. (a) The scalar recurrence with a complex gain mu = |mu| e^{i phi}
         (a rotating response, possible only with three or more actions or two infosets):
         the stable band of |mu| for each phi and theta. (b) Topic 07's alternating pair
         (self term g, cross term h): the band of g where the 4x4 map is stable, per h and
         theta. -> results/t10-thresh.csv
restart  Problem 3 / P4. Restarted PDCFR+ (from the average since the last restart, when
         its NashConv has halved; checked every 10 passes) on 2x2 and 3x3 games, with the
         restart setting each player's regret sum S to (a) what it was (the lab's restarts),
         (b) K |r| (topic 09's /unit:K; K 1, 3, 10, 30), (c) k_hat / g* (the running
         projected fit over a target gain g* = 0.5; the "gain-safe" sum). Passes to 1e-12,
         the last 1,000 passes' rate, and whether the last iterate swings with period two.
         -> results/t10-restart.csv
forget   Problem 4. Cai et al.'s A_delta = [[1/2+delta, 1/2], [0, 1]] under the pair
         machinery (alternating RM+ with the prediction, gainp, the pace): passes to 1e-10
         against delta, with and without the pace, to see whether PDCFR+-style RM+ has the
         1/delta slow phase and whether the pace removes it. -> results/t10-forget.csv
noise    Problem 5. One two-action infoset with its own response k and an outside push xi
         (Gaussian, size sd) on its advantage each pass. gainp's running fit k_hat over S
         against the true g = k/S, as S grows, against the derived floor
         E[max(0, k + eps)] / S with eps the fit's per-pass noise. -> results/t10-noise.csv
ident    Notes 2 and 5. An infoset with no response of its own, moved only by an outside
         push (white, AR(1), alternating, sinusoids): the pooled projected fit over S against
         the formula push_reading(c1, c2, theta); an alternating push reads exactly the cycle
         threshold 2/(1+2 theta). -> results/t10-ident.csv
dips     The dips problem. Two coupled two-action infosets under alternating RM+ with gainp
         and the pace (no restarts, so no undo): whether one-sided shrinking at the fit's
         troughs makes a slow swing grow, its period, and the swing in k.
         -> results/t10-dips.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


# ---------------------------------------------------------------- one infoset, n actions


def q_matrix(sig):
    n = len(sig)
    B = np.eye(n) - np.outer(sig, np.ones(n))
    return B @ B.T


def k0_kind(kind, n, a, rng):
    """The response shape: 'own' (rank one: only the cycling action's utility falls with its
    own share), 'psd' (a random symmetric positive semidefinite response), 'rot' (own plus a
    rotation between the cycling action and the next one)"""
    if kind == "own":
        K = np.zeros((n, n))
        K[a, a] = 1.0
    elif kind == "psd":
        X = rng.standard_normal((n, n))
        K = X @ X.T / n
    elif kind == "rot":
        K = np.zeros((n, n))
        K[a, a] = 1.0
        b = (a + 1) % n
        K[a, b], K[b, a] = 0.6, -0.6
    return K


def simulate_infoset(K, sig_star, S, theta, passes=4000, eps=1e-7, seed=0, fit=False):
    """RM+ with the floor and the prediction (theta times the last pass's regrets), utilities
    u = -K (sigma - sigma*), the regret sum held at S (rescaled after each pass). Returns the final deviation's size over the start's, and with
    fit the lab's projected per-pass k fits (median over the last half)."""
    n = len(sig_star)
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(n)
    d -= d.mean()
    R = S * sig_star + eps * S * d
    R = np.maximum(R, 0.0)
    m = np.zeros(n)
    start = None
    prev_sig, prev_r = None, None
    ks = []
    for t in range(passes):
        v = np.maximum(R + theta * m, 0.0)
        sig = v / v.sum()
        if start is None:
            start = np.abs(sig - sig_star).sum()
        u = -K @ (sig - sig_star)
        r = u - sig @ u
        if fit and prev_sig is not None:
            dr, dx = r - prev_r, sig - prev_sig
            sq = dx @ dx
            if sq > 1e-30:
                cross = dr @ dx - (0.5 * (sig + prev_sig) @ dx) * dr.sum()
                ks.append(-cross / sq)
        prev_sig, prev_r = sig, r
        R = np.maximum(R + r, 0.0)
        R *= S / R.sum()  # the model's S is fixed (a cycle would otherwise grow S and end itself)
        m = r
    v = np.maximum(R + theta * m, 0.0)
    sig = v / v.sum()
    growth = np.abs(sig - sig_star).sum() / start
    kfit = np.median(ks[len(ks) // 2:]) if ks else np.nan
    return growth, kfit


def onset(K, sig_star, theta, lo=1e-3, hi=1e3, iters=40):
    """The smallest scale c (utilities -c K (sigma - sigma*), S = 1) at which a small
    perturbation grows, by bisection in log c"""
    grows = lambda c: simulate_infoset(c * K, sig_star, 1.0, theta)[0] > 1.0
    if grows(lo) or not grows(hi):
        return np.nan
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if grows(mid):
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


def p2():
    rows = []
    rng = np.random.default_rng(10)
    for kind in ("own", "psd", "rot"):
        for n in (2, 3, 5, 10):
            if kind == "rot" and n < 3:
                continue
            for s in (0.003, 0.03, 0.1, 0.3):
                if s * 2 > 1:
                    continue
                a = 0
                sig_star = np.full(n, (1 - s) / (n - 1))
                sig_star[a] = s
                K = k0_kind(kind, n, a, rng)
                Q = q_matrix(sig_star)
                ev = np.linalg.eigvals(Q @ K)
                ev_real = ev[np.abs(ev.imag) < 1e-9 * max(1, np.abs(ev).max())].real
                mu = ev[np.argmax(np.abs(ev))]
                for theta in (0.0, 0.5, 1.0):
                    thr = 2 / (1 + 2 * theta)
                    c = onset(K, sig_star, theta)
                    pred_real = thr / ev_real.max() if len(ev_real) and ev_real.max() > 0 else np.nan
                    pred_c = complex_onset_scale(mu, theta)
                    raw = thr / (1 - 2 * s + n * s * s) if kind == "own" else np.nan
                    # the projected fit just above onset, against S mu (S = 1)
                    kfit = simulate_infoset(1.02 * c * K, sig_star, 1.0, theta, passes=600, fit=True)[1] if np.isfinite(c) else np.nan
                    rows.append(dict(kind=kind, n=n, share=s, theta=theta, onset=c, pred_eig=pred_real, pred_complex=pred_c,
                                     pred_raw=raw, mu_re=mu.real, mu_im=mu.imag, q_aa=Q[a, a],
                                     ratio_eig=c / pred_real if np.isfinite(pred_real) else np.nan,
                                     ratio_complex=c / pred_c if np.isfinite(pred_c) else np.nan,
                                     ratio_raw=c / raw if np.isfinite(raw) else np.nan,
                                     kfit_over_c_mu=kfit / (1.02 * c * abs(mu)) if np.isfinite(c) else np.nan))
                    print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-p2-model.csv", index=False)
    return d


# ---------------------------------------------------------------- complex gains and the pair


def scalar_radius(mu, theta):
    """The spectral radius of e_{t+1} = (1 - (1+theta) mu) e_t + theta mu e_{t-1}"""
    roots = np.roots([1.0, -(1 - (1 + theta) * mu), -theta * mu])
    return np.abs(roots).max()


def complex_onset_scale(mu, theta, hi=1e4):
    """The smallest c > 0 with the recurrence at gain c mu unstable (bisection after a scan)"""
    cs = np.logspace(-4, np.log10(hi), 400)
    rad = np.array([scalar_radius(c * mu, theta) for c in cs])
    bad = np.flatnonzero(rad > 1 + 1e-12)
    if not len(bad):
        return np.nan
    j = bad[0]
    if j == 0:
        return 0.0
    lo, hi = cs[j - 1], cs[j]
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if scalar_radius(mid * mu, theta) > 1 + 1e-12:
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


def pair_map(g, h, theta, alternating=True):
    """topic 07's 4x4 linear map (experiments/t07_coupling.py), copied"""
    M = np.zeros((4, 4))
    for j in range(4):
        x1, m1, x2, m2 = np.eye(4)[j]
        e1, e2 = x1 + theta * m1, x2 + theta * m2
        r1 = -g * e1 + h * e2
        x1, m1 = x1 + r1, r1
        if alternating:
            e1 = x1 + theta * m1
        r2 = -g * e2 - h * e1
        x2, m2 = x2 + r2, r2
        M[:, j] = (x1, m1, x2, m2)
    return M


def pair_fit(g, h, theta, passes=400):
    """Iterate topic 07's linear pair (alternating) from a small start; each infoset's fit
    -dr/de over the last half (e = x + theta m, its share's deviation as the next pass plays
    it; r the regret it got)"""
    x1 = m1 = x2 = m2 = 0.0
    x1 = 1e-9
    hist = []
    for _ in range(passes):
        e1, e2 = x1 + theta * m1, x2 + theta * m2
        r1 = -g * e1 + h * e2
        x1, m1 = x1 + r1, r1
        e1b = x1 + theta * m1
        r2 = -g * e2 - h * e1b
        x2, m2 = x2 + r2, r2
        hist.append((e1, r1, e2, r2))
    a = np.array(hist[passes // 2:])
    k1 = -np.diff(a[:, 1]) @ np.diff(a[:, 0]) / (np.diff(a[:, 0]) @ np.diff(a[:, 0]))
    k2 = -np.diff(a[:, 3]) @ np.diff(a[:, 2]) / (np.diff(a[:, 2]) @ np.diff(a[:, 2]))
    return dict(fit1=k1, fit2=k2, g_plus_h=g + h)


def band(radius_of, grid):
    """The stable stretch of a grid (radius < 1): its first and last values, or NaN"""
    ok = np.array([radius_of(x) < 1 - 1e-12 for x in grid])
    if not ok.any():
        return np.nan, np.nan
    idx = np.flatnonzero(ok)
    return grid[idx[0]], grid[idx[-1]]


def thresh():
    rows = []
    mags = np.linspace(1e-4, 4, 40001)
    for theta in (0.0, 0.5, 1.0):
        for phi_deg in (0, 10, 20, 30, 45, 60, 75, 85):
            phi = np.deg2rad(phi_deg)
            lo, hi = band(lambda r: scalar_radius(r * np.exp(1j * phi), theta), mags)
            rows.append(dict(model="complex", theta=theta, phi_deg=phi_deg, h=np.nan, low=lo, high=hi,
                             high_over_real=hi / (2 / (1 + 2 * theta)) if np.isfinite(hi) else np.nan))
    gs = np.linspace(1e-4, 4, 8001)
    for alternating in (True, False):
        for theta in (0.0, 0.5, 1.0):
            for h in (0.0, 0.03, 0.1, 0.3, 0.6, 1.0):
                lo, hi = band(lambda g: np.abs(np.linalg.eigvals(pair_map(g, h, theta, alternating))).max(), gs)
                rows.append(dict(model="pair-alt" if alternating else "pair-sim", theta=theta, phi_deg=np.nan, h=h, low=lo, high=hi,
                                 high_over_real=hi / (2 / (1 + 2 * theta)) if np.isfinite(hi) else np.nan))
    # what a per-infoset fit (k = -dr/de, the lab's fit for two actions) reads on the
    # alternating pair just above its onset, against g + h
    for theta in (0.0, 0.5, 1.0):
        for h in (0.03, 0.1, 0.3):
            g = 2 / (1 + 2 * theta) - h + 0.002
            rows.append(dict(model="pair-alt fit", theta=theta, h=h, g=g, **pair_fit(g, h, theta)))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-thresh.csv", index=False)
    print(d.to_string())
    return d


# ---------------------------------------------------------------- matrix-game PDCFR+ with restarts


ALPHA, GAMMA = 2.3, 5.0
GAMES = {
    "rare (2x2)": [[1.0, 0.0], [0.0, 0.25]],
    "rare2 (2x2)": [[1.0, 0.0], [-24.0, 25.0]],
    "A_0.05 (2x2)": [[0.55, 0.5], [0.0, 1.0]],
    "farina (3x3)": [[3.0, 0.0, -3.0], [0.0, 3.0, -4.0], [0.0, 0.0, 1.0]],
    "rps-skew (3x3)": [[0.0, -1.0, 2.0], [1.0, 0.0, -1.0], [-2.0, 1.0, 0.0]],
}


class Matrix:
    """PDCFR+ as the lab runs it on a matrix game (one infoset a player): alternating
    passes, positive regrets discounted by t^2.3/(t^2.3+1) at the start of each iteration,
    the floor, the prediction (the last pass's regrets, scale theta), the average weighted
    t^5 since the last restart; gainp's projected fit of k per player."""

    def __init__(self, A, theta=1.0, memory=10):
        self.A = np.asarray(A, float)
        self.n = self.A.shape
        self.theta, self.memory = theta, memory
        self.R = [np.zeros(k) for k in self.n]
        self.m = [np.zeros(k) for k in self.n]
        self.t = 0
        self.avg = [np.zeros(k) for k in self.n]
        self.wsum = 0.0
        self.k = [0.0, 0.0]
        self.count = [0, 0]
        self.prev = [None, None]

    def strategy(self, p):
        v = np.maximum(self.R[p] + self.theta * self.m[p], 0.0)
        s = v.sum()
        return v / s if s > 0 else np.full(self.n[p], 1.0 / self.n[p])

    def regret(self, p, sig):
        u = self.A @ sig[1] if p == 0 else -(sig[0] @ self.A)
        return u - sig[p] @ u

    def step(self):
        self.t += 1
        t = self.t
        if t > 1:
            f = (t - 1) ** ALPHA / ((t - 1) ** ALPHA + 1)
            self.R = [r * f for r in self.R]
        sig = [self.strategy(0), self.strategy(1)]
        for p in (0, 1):
            r = self.regret(p, sig)
            if self.prev[p] is not None:
                ps, pr = self.prev[p]
                dx, dr = sig[p] - ps, r - pr
                sq = dx @ dx
                if sq > 1e-24:
                    cross = dr @ dx - (0.5 * (sig[p] + ps) @ dx) * dr.sum()
                    n = min(max(self.count[p], 1), self.memory)
                    self.count[p] = min(self.count[p] + 1, self.memory + 1)
                    self.k[p] += (max(-cross / sq, 0.0) - self.k[p]) / n
            self.prev[p] = (sig[p].copy(), r.copy())
            self.R[p] = np.maximum(self.R[p] + r, 0.0)
            self.m[p] = r
            sig[p] = self.strategy(p)
        w = t ** GAMMA
        self.wsum += w
        for p in (0, 1):
            self.avg[p] += w * (sig[p] - self.avg[p]) / self.wsum

    def nash_conv(self, sig):
        return (self.A @ sig[1]).max() - (sig[0] @ self.A).min()

    def last(self):
        return [self.strategy(0), self.strategy(1)]

    def restart(self, mode, K=None, g_star=0.5):
        """The iterate set to the average; each player's regret sum S by mode"""
        target = [a.copy() for a in self.avg]
        for p in (0, 1):
            S = np.maximum(self.R[p], 0).sum()
            if mode == "keep":
                S_new = S
            elif mode == "unit":
                S_new = K * np.abs(self.m[p]).sum()
            elif mode == "gain":
                S_new = self.k[p] / g_star if self.k[p] > 0 else S
            S_new = max(S_new, 1e-300)
            self.R[p] = S_new * target[p]
            self.m[p] = np.zeros(self.n[p])
            self.prev[p] = None
        self.avg = [np.zeros(k) for k in self.n]
        self.wsum = 0.0


def restart_run(A, mode, K=None, passes=20000, beta=0.5, every=10, floor=1e-12):
    A = np.asarray(A, float)
    rng_ = A.max() - A.min()
    g = Matrix(A)
    anchor = None
    hit, restarts = None, 0
    ncs = []
    swing = back = np.nan
    hist = []
    post = []
    swings = {}
    for t in range(1, passes + 1):
        g.step()
        for j, pr_ in enumerate(post):
            if t - pr_["t"] <= 20:
                pr_.setdefault("nc_max", 0.0)
                pr_["nc_max"] = max(pr_["nc_max"], g.nash_conv(g.last()) / rng_)
        x = g.last()
        nc = g.nash_conv(x) / rng_
        ncs.append(nc)
        hist.append(np.concatenate(x))
        if len(hist) > 3:
            hist.pop(0)
        if nc <= floor and hit is None:
            hit = t
            break
        if mode != "none" and t % every == 0:
            na = g.nash_conv(g.avg) / rng_
            if anchor is None:
                anchor = na
            elif na <= beta * anchor:
                g.restart(mode, K)
                anchor = na
                restarts += 1
                post.append(dict(t=t, g_after=max(g.k[p] / max(np.maximum(g.R[p], 0).sum(), 1e-300) for p in (0, 1)),
                                 nc_before=nc, x0=np.concatenate(g.last())))
    if len(hist) == 3:
        swing = np.abs(hist[2] - hist[1]).sum()
        back = np.abs(hist[2] - hist[0]).sum()
    ncs = np.array(ncs)
    tail = ncs[-1000:]
    rate = (np.log10(max(tail[-1], 1e-300)) - np.log10(max(tail[0], 1e-300))) / len(tail) if len(tail) > 1 else np.nan
    g_after = np.median([q["g_after"] for q in post]) if post else np.nan
    spike = np.median([q.get("nc_max", np.nan) / q["nc_before"] for q in post]) if post else np.nan
    return dict(passes=hit, final=ncs[-1], best=ncs.min(), restarts=restarts, decades_per_1000=1000 * rate,
                g_after_median=g_after, spike_median=spike,
                swing=swing, back=back, period2=bool(hit is None and swing > 1e-6 and back < 0.25 * swing))


def restart():
    rows = []
    for gname, A in GAMES.items():
        for mode, K in [("none", None), ("keep", None), ("unit", 1), ("unit", 3), ("unit", 10), ("unit", 30), ("gain", None)]:
            r = restart_run(A, mode, K)
            rows.append(dict(game=gname, mode=mode if K is None else f"unit:{K}", **r))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-restart.csv", index=False)
    return d


# ---------------------------------------------------------------- forgetting on A_delta


def pair_class():
    sys.path.insert(0, str(ROOT / "experiments"))
    import t07_coupling
    return t07_coupling.Pair


def refund_pair(Pair):
    class RefundPair(Pair):
        """topic 07's Pair with E18's refund: where g > HI the regrets grow by
        min(g/HI, 1/product), giving back what the pace took and no more"""

        def __init__(self, M, high=1.0, **kw):
            super().__init__(M, **kw)
            self.high = high

        def pass_(self, p):
            super().pass_(p)
            if self.count[p] >= 2 and self.product[p] < 1.0:
                g = self.gain(p)
                if g > self.high:
                    f = min(g / self.high, 1.0 / self.product[p])
                    self.product[p] *= f
                    self.R[p] = self.R[p] * f
    return RefundPair


def forget():
    """A_delta under the pair machinery. Also P1 there: during the slow stage (P1's second
    action share below 1e-9 while P2 moves), P2's measured speed (L1 change of its strategy
    a pass) against |r|_1 / S, P1's formula with reach 1 and margin delta."""
    Pair = pair_class()
    RefundPair = refund_pair(Pair)
    rules = {"theta 1": (Pair, dict(gainp=False)), "theta 0": (Pair, dict(gainp=False, theta=0.0)), "gainp": (Pair, dict()),
             "gainp+pace": (Pair, dict(pace=True)), "gainp+pace cap100 free0.001": (Pair, dict(pace=True, cap=100.0, free=0.001)),
             "gainp+pace refund above 1": (RefundPair, dict(pace=True, high=1.0))}
    rows = []
    for delta in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001):
        M = np.array([[0.5 + delta, 0.5], [0.0, 1.0]])
        rng_ = M.max() - M.min()
        for rname, (cls, kw) in rules.items():
            pr = cls(M, **kw)
            hit = None
            plateau = 0
            speeds, preds = [], []
            y_prev = None
            for t in range(1, 400_001):
                pr.step()
                nc = pr.nash_conv(M) / rng_
                if nc > 1e-3:
                    plateau = t
                if nc <= 1e-10:
                    hit = t
                    break
                if t <= 100_000:
                    sx, sy = pr.strategy(0), pr.strategy(1)
                    if y_prev is not None and sx[1] < 1e-9 and 0.55 < sy[0] < 0.9:
                        r_y = -(sx @ M)
                        r_y = r_y - sy @ r_y
                        speeds.append(np.abs(sy - y_prev).sum())
                        preds.append(np.abs(r_y).sum() / pr.R[1].clip(min=0).sum())
                    y_prev = sy
            rows.append(dict(delta=delta, rule=rname, passes=hit, final=nc, last_above_1e3=plateau,
                             S1=pr.R[0].sum(), S2=pr.R[1].sum(), product1=pr.product[0], product2=pr.product[1],
                             crawl_passes=len(speeds), crawl_speed=np.mean(speeds) if speeds else np.nan,
                             crawl_pred=np.mean(preds) if preds else np.nan,
                             crawl_ratio=np.mean(speeds) / np.mean(preds) if speeds else np.nan))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-forget.csv", index=False)
    return d


# ---------------------------------------------------------------- the fit's noise floor


def noise():
    """One two-action infoset: advantage of action 1 = k (s* - s) + xi_t, xi ~ N(0, sd^2)
    (white: a push from the rest of the game that the infoset does not cause); RM+ with the
    floor and the prediction at scale theta, S held fixed by rescaling R after each pass (so
    the true g = k/S is fixed). gainp's per-pass projected fit; its running mean (memory 10,
    each pass clipped at 0, as the lab); the pooled fit (sum of -dx.dr over sum of |dx|^2);
    the share of passes whose running g_hat is above 1.2 and 2 (E17's lifts fired above HI);
    and the derived floor for a push the infoset does not cause, (1+theta)/((1+theta)^2+theta^2)."""
    rows = []
    k, s_star = 1.0, 0.3
    for theta in (1.0, 0.0):
        for sd in (1e-3, 1e-2):
            for S in (2.0, 5.0, 20.0, 100.0, 500.0, 2000.0):
                rng = np.random.default_rng(5)
                R = S * np.array([1 - s_star, s_star])
                m = np.zeros(2)
                prev = None
                khat, cnt = 0.0, 0
                raw, num, den, ghat = [], 0.0, 0.0, []
                for t in range(20000):
                    v = np.maximum(R + theta * m, 0.0)
                    sig = v / v.sum()
                    adv = k * (s_star - sig[1]) + sd * rng.standard_normal()
                    u = np.array([0.0, adv])
                    r = u - sig @ u
                    if prev is not None:
                        ps, pr_ = prev
                        dx, dr = sig - ps, r - pr_
                        sq = dx @ dx
                        if sq > 1e-30:
                            cross = dr @ dx - (0.5 * (sig + ps) @ dx) * dr.sum()
                            kt = -cross / sq
                            n = min(max(cnt, 1), 10)
                            cnt = min(cnt + 1, 11)
                            khat += (max(kt, 0.0) - khat) / n
                            if t >= 1000:
                                raw.append(kt)
                                num += -cross
                                den += sq
                                ghat.append(khat / S)
                    prev = (sig.copy(), r.copy())
                    R = np.maximum(R + r, 0.0)
                    R *= S / R.sum()
                    m = r
                raw, ghat = np.array(raw), np.array(ghat)
                rows.append(dict(theta=theta, sd=sd, S=S, g_true=k / S, ghat_median=np.median(ghat), ghat_mean=ghat.mean(),
                                 pooled_over_S=num / den / S, median_k_over_S=np.median(raw) / S,
                                 share_negative=(raw < 0).mean(), share_ghat_above_1_2=(ghat > 1.2).mean(),
                                 share_ghat_above_2=(ghat > 2).mean(),
                                 floor_pred=(1 + theta) / ((1 + theta) ** 2 + theta ** 2)))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-noise.csv", index=False)
    return d


def push_reading(c1, c2, theta):
    """What the per-pass projected fit reads, over S, on an infoset with no response of its
    own, moved only by a stationary outside push with lag-1 and lag-2 autocorrelations c1,
    c2 (analysis/t10_notes.md, note 5)"""
    return ((1 + theta) - (1 + 2 * theta) * c1 + theta * c2) / ((1 + theta) ** 2 + theta ** 2 - 2 * theta * (1 + theta) * c1)


def ident():
    """The fit on motion the infoset doesn't cause: an n-action infoset with no response of
    its own (u = push only), S held fixed, pushed along a fixed direction by white noise,
    an AR(1) series, an alternating series, or a sinusoid of period P. The pooled projected
    fit (sum of -dx.P dr over sum of |dx|^2) over S, against push_reading."""
    rows = []
    pushes = [("white", None), ("ar1 0.5", 0.5), ("ar1 0.9", 0.9), ("ar1 -0.5", -0.5), ("alternating", "alt"),
              ("sine P 4", 4), ("sine P 19", 19), ("sine P 100", 100)]
    for n in (2, 3, 5):
        for theta in (0.0, 0.5, 1.0):
            for name, spec in pushes:
                rng = np.random.default_rng(3)
                v = rng.standard_normal(n)
                v -= v.mean()
                S = 10.0
                R = S * np.full(n, 1.0 / n)
                m = np.zeros(n)
                prev = None
                num = den = 0.0
                x = 0.0
                for t in range(6000):
                    if spec is None:
                        x = rng.standard_normal()
                    elif spec == "alt":
                        x = (-1.0) ** t
                    elif isinstance(spec, float):
                        x = spec * x + rng.standard_normal()
                    else:
                        x = np.sin(2 * np.pi * t / spec + 0.3)
                    w = np.maximum(R + theta * m, 0.0)
                    sig = w / w.sum()
                    u = 1e-3 * x * v
                    r = u - sig @ u
                    if prev is not None and t > 100:
                        ps, pr_ = prev
                        dx, dr = sig - ps, r - pr_
                        num += -(dr @ dx - (0.5 * (sig + ps) @ dx) * dr.sum())
                        den += dx @ dx
                    prev = (sig, r)
                    R = np.maximum(R + r, 0.0)
                    R *= S / R.sum()
                    m = r
                if spec is None:
                    c1 = c2 = 0.0
                elif spec == "alt":
                    c1, c2 = -1.0, 1.0
                elif isinstance(spec, float):
                    c1, c2 = spec, spec ** 2
                else:
                    c1, c2 = np.cos(2 * np.pi / spec), np.cos(4 * np.pi / spec)
                rows.append(dict(n=n, theta=theta, push=name, fit_over_S=num / den / S, formula=push_reading(c1, c2, theta),
                                 threshold=2 / (1 + 2 * theta)))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-ident.csv", index=False)
    return d


def rotation_period(h):
    """Alternating pair with no self term (g = 0) and cross gain h: the map's eigenvalues
    are e^{+-i phi} with cos phi = 1 - h^2/2, so the period is 2 pi / phi (note 6)"""
    return 2 * np.pi / np.arccos(1 - h * h / 2) if h < 2 else np.nan


def dips_run(a, c, theta, pace, passes=6000, lo=0.1, rate=0.5, memory=10):
    """Two two-action infosets, alternating, linear responses in absolute units:
    r1 = -a p1 + c p2, r2 = -a p2 - c p1 (p the played share deviation: base + theta r_last / S);
    base shares move by r / S. Each infoset fits k per pass (-dr dp / dp^2, clipped at 0,
    running mean over `memory`) and, with the pace, where 0 < k/S < lo multiplies S by
    max(k/S/lo, rate). Returns the trajectory."""
    S = np.array([1.0, 1.0])
    e = np.array([1e-3, 0.0])
    m = np.zeros(2)
    k = np.zeros(2)
    cnt = np.zeros(2, dtype=int)
    prev = [None, None]
    rows = []
    for t in range(passes):
        p = e + theta * m / S
        r1 = -a * p[0] + c * p[1]
        e[0] += r1 / S[0]
        m[0] = r1
        p0 = e[0] + theta * m[0] / S[0]
        r2 = -a * p[1] - c * p0
        e[1] += r2 / S[1]
        m[1] = r2
        for i, (pi, ri) in enumerate(((p[0], r1), (p[1], r2))):
            if prev[i] is not None:
                dp, dr = pi - prev[i][0], ri - prev[i][1]
                if dp * dp > 0:
                    kt = max(-dr * dp / (dp * dp), 0.0)
                    cnt[i] += 1
                    n = min(cnt[i], memory)
                    k[i] += (kt - k[i]) / n
            prev[i] = (pi, ri)
            if pace and cnt[i] >= 2:
                g = k[i] / S[i]
                if 0 < g < lo:
                    S[i] *= max(g / lo, rate)
        rows.append((t, e[0], e[1], k[0], k[1], S[0], S[1]))
    return np.array(rows)


def dips():
    """The dips (E19: leduc:bets=2-2, period about 19, k swinging 24x): a slow oscillation
    of a coupled pair is a rotation, period set by the cross gain h = c/S (rotation_period),
    damped by the self gain a/S. Per case: the period measured (zero crossings over the last
    third), the predicted one, the swing of infoset 1's running k (max/min over the last
    third, when positive), the amplitude's growth per period, the final S; with and without
    the pace (LO 0.1, RATE 0.5)."""
    rows = []
    for theta in (1.0, 0.0):
        for a, c in ((0.0, 0.33), (0.005, 0.33), (0.02, 0.33), (0.005, 0.1), (0.02, 0.1)):
            for pace in (False, True):
                tr = dips_run(a, c, theta, pace)
                last = tr[len(tr) * 2 // 3:]
                x = last[:, 1]
                z = np.flatnonzero(np.sign(x[1:]) != np.sign(x[:-1]))
                period = 2 * np.mean(np.diff(z)) if len(z) > 2 else np.nan
                amp = np.abs(tr[:, 1:3]).max(axis=1)
                # amplitude growth per period from the envelope of the last third against the first third
                a0, a1 = amp[: len(tr) // 3].max(), amp[len(tr) * 2 // 3:].max()
                n_per = (len(tr) * 2 / 3) / period if period > 0 else np.nan
                kk = last[:, 3]
                swing = kk.max() / kk[kk > 0].min() if (kk > 0).any() else np.nan
                rows.append(dict(theta=theta, a=a, c=c, pace=pace, h_start=c, period=period,
                                 period_pred_start=rotation_period(c), period_pred_end=rotation_period(c / np.sqrt(tr[-1, 5] * tr[-1, 6])),
                                 k_swing=swing, growth_per_period=(a1 / a0) ** (1 / n_per) if n_per and a0 > 0 else np.nan,
                                 S1_end=tr[-1, 5], S2_end=tr[-1, 6]))
                print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "t10-dips.csv", index=False)
    return d


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"p2": p2, "thresh": thresh, "restart": restart, "forget": forget, "noise": noise, "ident": ident, "dips": dips}.get(part)
    if fn is None:
        sys.exit(__doc__)
    fn()


if __name__ == "__main__":
    main()
