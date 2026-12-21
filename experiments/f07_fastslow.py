"""Topic 07 follow-up 3: fast against slow feedback, in the pair model

    python experiments/f07_fastslow.py table       theta*(g, h) from P2's linear pair model, on a fine grid
    python experiments/f07_fastslow.py pair        the fast/slow rule against gainp and theta 1 in the pair

The rule (fixed before any run of it was read). Topic 07's `Pair` (experiments/t07_coupling.py): a
2x2 zero-sum game, one infoset per player, floored regret sums, the guess times a scale, alternating
passes, no discount. At each pass of infoset I (player p) the change in I's regrets that comes from
its partner J (the other player's infoset), with I's own strategy held at the one it plays now,

    P(t) = r_I(sigma_I(t), sigma_J(t)) - r_I(sigma_I(t), sigma_J(t-1)),

is split by when J's move answered I's:

- fast: J's update between I's two passes saw I's newest strategy sigma_I(t). Redoing that update
  with I's previous strategy sigma_I(t-1) gives sigma_J^cf(t), where J would be had I not moved.
  fast(t) = r_I(sigma_I(t), sigma_J(t)) - r_I(sigma_I(t), sigma_J^cf(t)): the part of J's answer
  that comes back within the pass, in the alternating order.
- slow: P(t) - fast(t), J's move that would have come anyway, from its accumulated regrets.

g (the fast part as a self term) is k_fast / S_I, k_fast the running mean (memory 10, as gainp's
k) of gainp's projected fit of the fast part on I's own move dx_I(t); h (the slow part as a cross
term) is c_slow / S_I, c_slow the square root of the running mean of |slow|^2 over that of J's slow
move |sigma_J^cf(t) - sigma_J(t-1)|^2; S_I is I's positive regret sum, as in gainp's g. The scale
is theta*(g, h) from P2's table (alternating passes, the radius minimised over theta in [0, 4]),
interpolated bilinearly in log g and log h on a fine grid, and held to [0, 1] (the lab's guess
scale never exceeds 1). Until I has a fit the scale is 1, as gainp's is. Variants: `fast/slow,
up to 4` (not held to 1) and `table, g = 0` (theta*(0, h): the pair's true structure, no own
downstream term).

Prediction (topic 07 follow-up 3): on `rare2` the rule converges (NashConv <= 1e-12 of the range)
in under 2,000 passes where gainp stalls, and on `rare` and `skew` it takes at most 1.5 times
gainp's passes. Also run, as an extra check: 30 random 2x2 zero-sum games with an interior
equilibrium (seeded).

Writes results/f07-pair.csv (passes per game and rule) and results/f07-pair-est.csv (the rule's
g, h and scale along the run on the three named games).
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("t07_driver", ROOT / "experiments" / "t07_coupling.py")
t07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t07)

RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f07")
G_GRID = np.concatenate([[0.0], np.logspace(-5, 1, 97)])
H_GRID = np.concatenate([[0.0], np.logspace(-5, 1, 97)])
THETAS = np.round(np.arange(0, 4.0001, 0.01), 4)


# ---------------------------------------------------------------- theta*(g, h)


def pair_maps(g, h, thetas):
    """t07.pair_map (alternating) for every theta at once: (len(thetas), 4, 4)"""
    th = np.asarray(thetas, float)
    M = np.zeros((len(th), 4, 4))
    for j in range(4):
        x1, m1, x2, m2 = np.eye(4)[j]
        e1, e2 = x1 + th * m1, x2 + th * m2
        r1 = -g * e1 + h * e2
        nx1, nm1 = x1 + r1, r1
        e1n = nx1 + th * nm1
        r2 = -g * e2 - h * e1n
        nx2, nm2 = x2 + r2, r2
        M[:, 0, j], M[:, 1, j], M[:, 2, j], M[:, 3, j] = nx1, nm1, nx2, nm2
    return M


def theta_table():
    path = SCRATCH / "f07-theta-table.npz"
    if path.exists():
        z = np.load(path)
        return z["best"], z["radius"]
    best = np.ones((len(G_GRID), len(H_GRID)))
    radius = np.ones((len(G_GRID), len(H_GRID)))
    for i, g in enumerate(G_GRID):
        for j, h in enumerate(H_GRID):
            if g == 0 and h == 0:
                continue
            rad = np.abs(np.linalg.eigvals(pair_maps(g, h, THETAS))).max(axis=1)
            k = int(np.argmin(rad))
            best[i, j], radius[i, j] = THETAS[k], rad[k]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    np.savez(path, best=best, radius=radius)
    return best, radius


def check_table(best):
    """the fine table against t07's P2 table at its grid points"""
    d = pd.read_csv(RESULTS / "t07-pair-linear.csv")
    d = d[d.alternating & (d.g > 0) & (d.h > 0)]
    err = []
    for _, r in d.iterrows():
        err.append(abs(lookup(best, r.g, r.h) - r.best_theta))
    return float(np.max(err)), float(np.median(err))


_LG = np.log10(G_GRID[1:])
_LH = np.log10(H_GRID[1:])


def _axis(grid_log, v):
    """index and weight into [0] + logspace for value v >= 0 (0 maps to index 0)"""
    if v <= 0:
        return 0, 0, 0.0
    lv = np.log10(v)
    if lv <= grid_log[0]:
        # between 0 and the first grid point: use the first point
        return 1, 1, 0.0
    if lv >= grid_log[-1]:
        n = len(grid_log)
        return n, n, 0.0
    k = int(np.searchsorted(grid_log, lv)) - 1
    w = (lv - grid_log[k]) / (grid_log[k + 1] - grid_log[k])
    return k + 1, k + 2, w


def lookup(best, g, h):
    i0, i1, wi = _axis(_LG, g)
    j0, j1, wj = _axis(_LH, h)
    return ((1 - wi) * (1 - wj) * best[i0, j0] + wi * (1 - wj) * best[i1, j0]
            + (1 - wi) * wj * best[i0, j1] + wi * wj * best[i1, j1])


# ---------------------------------------------------------------- the rule in the pair


class PairFS(t07.Pair):
    """t07.Pair with the guess scale set per infoset from the fast/slow split (mode "fs"), the
    same not held to 1 ("fs4"), or theta*(0, h) ("g0")"""

    def __init__(self, M, best, mode="fs", memory=10, record=False):
        super().__init__(M, theta=1.0, gainp=False, memory=memory)
        self.best, self.mode = best, mode
        self.last_played = [None, None]   # each player's strategy at its last pass
        self.seen_partner = [None, None]  # the partner's strategy at that pass
        self.cf_partner = [None, None]    # the partner's strategy had this player not made its latest move
        self.kf = [0.0, 0.0]
        self.nf = [0, 0]
        self.slow2 = [0.0, 0.0]
        self.move2 = [0.0, 0.0]
        self.ns = [0, 0]
        self.theta_p = [1.0, 1.0]
        self.est = [(np.nan, np.nan), (np.nan, np.nan)]
        self.record = [] if record else None
        self.passes = 0

    def scale(self, p):
        return self.theta_p[p]

    def regrets_vs(self, p, own, other):
        u = self.M @ other if p == 0 else -(other @ self.M)
        return u - own @ u

    @staticmethod
    def match_from(R, inst, scale):
        v = np.maximum(R + scale * inst, 0.0)
        t = v.sum()
        return v / t if t > 0 else np.full(2, 0.5)

    def pass_(self, p):
        o = 1 - p
        self.passes += 1
        sig = [self.strategy(0), self.strategy(1)]
        self.sigma = sig
        own, other = sig[p], sig[o]
        # the split of the partner's part of I's regret change (own strategy held at this pass's)
        if self.last_played[p] is not None and self.seen_partner[p] is not None and self.cf_partner[p] is not None:
            now = self.regrets_vs(p, own, other)
            fast = now - self.regrets_vs(p, own, self.cf_partner[p])
            slow = self.regrets_vs(p, own, self.cf_partner[p]) - self.regrets_vs(p, own, self.seen_partner[p])
            prev_own = self.last_played[p]
            dx = own - prev_own
            square = dx @ dx
            if square > 1e-18:
                cross = fast @ dx - (0.5 * (own + prev_own) @ dx) * fast.sum()
                self.nf[p] = min(self.nf[p] + 1, self.memory)
                self.kf[p] += (max(-cross / square, 0.0) - self.kf[p]) / self.nf[p]
            dJ = self.cf_partner[p] - self.seen_partner[p]
            if dJ @ dJ > 1e-30:
                self.ns[p] = min(self.ns[p] + 1, self.memory)
                self.slow2[p] += (slow @ slow - self.slow2[p]) / self.ns[p]
                self.move2[p] += (dJ @ dJ - self.move2[p]) / self.ns[p]
        # this pass's regrets and update (t07.Pair's, without gainp or the pace)
        R_before = self.R[p].copy()
        r = self.regrets(p)
        self.inst[p] = r
        self.R[p] = np.maximum(self.R[p] + r, 0.0)
        # the scale from the estimates
        S = self.R[p].clip(min=0).sum()
        if self.nf[p] >= 1 and self.ns[p] >= 1 and S > 0:
            g = self.kf[p] / S
            h = np.sqrt(self.slow2[p] / self.move2[p]) / S if self.move2[p] > 0 else 0.0
            self.est[p] = (g, h)
            if self.mode == "g0":
                th = lookup(self.best, 0.0, h) if h > 0 else 1.0
            elif g == 0 and h == 0:
                th = 1.0
            else:
                th = lookup(self.best, g, h)
            self.theta_p[p] = th if self.mode == "fs4" else min(th, 1.0)
        # the counterfactual for the partner: this update redone against the partner's strategy
        # before its latest move, at the scale the partner will see
        if self.last_played[o] is not None:
            r_cf = self.regrets_vs(p, own, self.last_played[o])
            self.cf_partner[o] = self.match_from(np.maximum(R_before + r_cf, 0.0), r_cf, self.theta_p[p])
        self.seen_partner[p] = other.copy()
        self.last_played[p] = own.copy()
        if self.record is not None:
            self.record.append((self.passes, p, self.est[p][0], self.est[p][1], self.theta_p[p], S))


def run(M, best, mode, passes=30000, floor=1e-12, record=False):
    M = np.asarray(M, float)
    rng = M.max() - M.min()
    if mode in ("fs", "fs4", "g0"):
        pr = PairFS(M, best, mode, record=record)
    else:
        pr = t07.Pair(M, **t07.PAIR_RULES[mode])
    hit, at300 = None, None
    for t in range(1, passes + 1):
        pr.step()
        if t == 300:
            at300 = [pr.scale(0), pr.scale(1)]
        nc = pr.nash_conv(M) / rng
        if nc <= floor:
            hit = t
            break
    row = {"passes": hit, "final_nash_conv": nc, "scale0_300": at300[0] if at300 else np.nan,
           "scale1_300": at300[1] if at300 else np.nan, "scale0_end": pr.scale(0), "scale1_end": pr.scale(1)}
    if isinstance(pr, PairFS):
        row.update({"g0_end": pr.est[0][0], "h0_end": pr.est[0][1], "g1_end": pr.est[1][0], "h1_end": pr.est[1][1]})
    return row, (pr.record if isinstance(pr, PairFS) else None)


def random_games(n=30, seed=20261221):
    """2x2 zero-sum games with an interior (fully mixed) equilibrium, entries uniform in [-1, 1]"""
    rng = np.random.default_rng(seed)
    out = {}
    while len(out) < n:
        M = rng.uniform(-1, 1, (2, 2))
        a, b, c, d = M.ravel()
        den = a - b - c + d
        if abs(den) < 1e-3:
            continue
        p = (d - c) / den   # P1's share of its first action
        q = (d - b) / den   # P2's share of its first action
        if 0.01 < p < 0.99 and 0.01 < q < 0.99:
            out[f"rand{len(out):02d}"] = M
    return out


RULES = ["gainp", "theta 1", "theta 0", "fs", "fs4", "g0"]


def pair():
    best, _ = theta_table()
    mx, med = check_table(best)
    print(f"theta table against t07's P2 grid: max |diff| {mx:.3f}, median {med:.3f}", flush=True)
    rows, recs = [], []
    games = dict(t07.PAIR_GAMES)
    games.update(random_games())
    for gname, M in games.items():
        for rule in RULES:
            t0 = time.time()
            row, rec = run(M, best, rule, record=gname in t07.PAIR_GAMES and rule in ("fs", "fs4", "g0"))
            rows.append({"game": gname, "rule": rule, "seconds": time.time() - t0, **row})
            if rec:
                recs.extend({"game": gname, "rule": rule, "pass": a, "player": b, "g": c, "h": d, "scale": e, "S": f}
                            for a, b, c, d, e, f in rec if a <= 400 or a % 50 == 0)
            print(f"  {gname} {rule}: {row['passes']} ({row['final_nash_conv']:.1e})", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "f07-pair.csv", index=False)
    pd.DataFrame(recs).to_csv(RESULTS / "f07-pair-est.csv", index=False)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    t07.lower_priority()
    if part == "table":
        best, rad = theta_table()
        print(check_table(best))
    elif part == "pair":
        pair()
    else:
        sys.exit(__doc__)
    print("done", flush=True)
