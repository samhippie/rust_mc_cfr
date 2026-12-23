"""Topic 30, step 1: how low the choice of the regret sums can bring kappa = h_max / h_min

    python experiments/t30_kappa.py check        reduction, gradient, the bound on matrices with a known optimum -> results/t30-check.txt
    python experiments/t30_kappa.py run [JOBS]   topic 18's 49 settled runs, two copies -> parts on F:
    python experiments/t30_kappa.py collect      -> results/t30-kappa.csv, t30-kappa-sums.csv (.csv.gz)

The closed form (t18_map.Local): H = T_0^(1/2) K T_1^(1/2), T = own reach of the infoset / its sum. Every played strategy is a
null vector of K on its infoset, and a sum is shared by its infoset's actions, so with Q_p an orthonormal basis of each infoset's
complement of its strategy, H's nonzero singular values are those of D_0 (Q_0^T K Q_1) D_1, one factor per *mixing* infoset the
opponent reaches (`Scaling`). The rank r is the game's own (`expected_rank`: degrees of freedom less moves inside the equilibrium set); the reduced
matrix is written as U s V^T with r columns once, and every scaled one goes through two QR factors to an r x r matrix, so no
tolerance decides later which singular values are 0.

The sums compared, all at the run's own equilibrium and support:
  own      the run's own (each infoset's component along the equilibrium strategy)
  norm     every mixing infoset's block of H has the same Frobenius norm as the player's others, by the pilot's recipe (300 half steps
           from equal sums); norm10 is 10 half steps, and norm_limit the scaling run to convergence, which not every pattern of
           blocks has (`norm_limit_miss`: the largest relative miss left; no kappa where it is 1e-6 or more)
  equal    all sums equal
  reach    sums proportional to the infoset's own reach (T constant)
  near     the sums nearest to the run's own (least squares in the logs, a common factor per player left out) with kappa within 5%
           of the best; the best itself can lie at infinite ratios
  best     minimum of kappa: v_q = log |h|_q + log |1/h|_q for q = 2, 8, ..., 2048 by L-BFGS from several starts, best kappa seen
Lower bound: log kappa >= v_q - (2/q) log r, and where the reduced K is square and invertible v_q is convex in the log sums, so
its minimum bounds every kappa from below: `bound` = max over q of exp(v_q(z_q) - (2/q) log r), with `bound_grad` the largest
entry of v_q's gradient at that z_q (0 at the exact minimum).
"""

import pickle
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402
import t30_states as S0  # noqa: E402
from t19_long import prune  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

t03 = M.t03
SCRATCH, COPIES = S0.SCRATCH, S0.COPIES
QS = (2, 8, 32, 128, 512, 2048)
RARE = 1e-3


def complement(s, start, n):
    """Orthonormal basis (columns) of the complement of each infoset's strategy, block by block"""
    cols, block = [], []
    for b, (a, m) in enumerate(zip(start, n)):
        if m < 2:
            continue
        v = s[a:a + m] / np.linalg.norm(s[a:a + m])
        B = np.linalg.qr(np.column_stack([v, np.eye(m)]))[0][:, 1:m]
        for j in range(m - 1):
            c = np.zeros(len(s))
            c[a:a + m] = B[:, j]
            cols.append(c)
            block.append(b)
    return (np.column_stack(cols) if cols else np.zeros((len(s), 0))), np.array(block, int)


class Scaling:
    """kappa as a function of z, the log sums of the mixing infosets (player 0's, then player 1's)"""

    def __init__(self, L, rank=None):
        self.L, eng = L, L.eng
        red, blocks, infs = [], [], []
        for p in (0, 1):
            px, idx = eng.px[p], L.idx[p]
            un, first, cnt = np.unique(px.seq_inf[idx], return_index=True, return_counts=True)
            B, blk = complement(L.s[p][idx], first, cnt)
            red.append(B)
            blocks.append(blk)
            infs.append(un)
        K = red[0].T @ L.K @ red[1]                                  # both sides' complements of the null space every sum keeps
        self.infs, self.block, self.reach, self.uncoupled = [], [], [], 0
        keep = []
        for p in (0, 1):                                             # an infoset the opponent never reaches has an empty block: its sum has no effect
            size = (K ** 2).sum(axis=1 - p)
            norm = np.bincount(blocks[p], size, len(infs[p]))
            mix = np.flatnonzero(norm > 1e-26 * size.max())
            self.uncoupled += len(np.unique(blocks[p])) - len(mix)
            pos = np.full(len(infs[p]), -1)
            pos[mix] = np.arange(len(mix))
            keep.append(pos[blocks[p]] >= 0)
            self.infs.append(infs[p][mix])
            self.block.append(pos[blocks[p]][keep[p]])
            self.reach.append(L.x[p][eng.px[p].parent[infs[p][mix]]])
        K = K[keep[0]][:, keep[1]]
        self.n = [len(i) for i in self.infs]
        w = [np.sqrt(self.reach[p][self.block[p]]) for p in (0, 1)]
        self.K = w[0][:, None] * K * w[1][None]                      # so that D = exp(-z / 2)
        U, s, Vt = np.linalg.svd(self.K, full_matrices=False)
        tol = max(self.K.shape) * np.finfo(float).eps * (s[0] if len(s) else 0.0)
        self.numerical_rank = int((s > tol).sum())
        self.rank = self.numerical_rank if rank is None else rank
        r = self.rank
        self.gap = (s[r - 1] / s[0], s[r] / s[0] if len(s) > r else 0.0)
        self.U, self.V = U[:, :r] * np.sqrt(s[:r]), Vt[:r].T * np.sqrt(s[:r])
        self.square = self.K.shape[0] == self.K.shape[1] == r

    def full(self, z):
        """Per player, one value per infoset of the game from z (NaN at infosets that don't mix)"""
        out = []
        for p in (0, 1):
            v = np.full(len(self.L.eng.px[p].lens), np.nan)
            v[self.infs[p]] = z[:self.n[0]] if p == 0 else z[self.n[0]:]
            out.append(v)
        return out

    def own(self, sums):
        return np.log(np.concatenate([np.asarray(sums[p])[self.infs[p]] for p in (0, 1)]))

    def factor(self, z):
        d0 = np.exp(-z[:self.n[0]] / 2)[self.block[0]]
        d1 = np.exp(-z[self.n[0]:] / 2)[self.block[1]]
        return d0[:, None] * self.U, d1[:, None] * self.V

    def svd(self, z, vectors=False):
        A, B = self.factor(z)
        if not vectors:
            return np.linalg.svd(np.linalg.qr(A, mode="r") @ np.linalg.qr(B, mode="r").T, compute_uv=False)
        qa, ra = np.linalg.qr(A)
        qb, rb = np.linalg.qr(B)
        u, h, vt = np.linalg.svd(ra @ rb.T)
        return qa @ u, h, qb @ vt.T

    def kappa(self, z):
        h = self.svd(z)
        return h[0] / h[-1]

    def value(self, z, q):
        """v_q and its gradient"""
        U, h, V = self.svd(z, True)
        l = np.log(h)
        a, b = q * (l - l[0]), -q * (l - l[-1])
        wa, wb = np.exp(a), np.exp(b)
        v = l[0] + np.log(wa.sum()) / q - l[-1] + np.log(wb.sum()) / q
        c = wa / wa.sum() - wb / wb.sum()                            # d v / d log h_i
        g = [-np.bincount(self.block[0], (U ** 2) @ c, self.n[0]) / 2, -np.bincount(self.block[1], (V ** 2) @ c, self.n[1]) / 2]
        return v, np.concatenate(g)

    def weights(self, z, i):
        """Mode i's weight on each mixing infoset (each player's sum to 1)"""
        U, h, V = self.svd(z, True)
        return np.concatenate([np.bincount(self.block[0], U[:, i] ** 2, self.n[0]), np.bincount(self.block[1], V[:, i] ** 2, self.n[1])])

    def norms(self):
        """Squared Frobenius norm of every block (player 0's infoset, player 1's infoset), at sums of 1"""
        N = np.zeros((self.n[0], self.n[1]))
        np.add.at(N, (self.block[0][:, None], self.block[1][None]), (self.U @ self.V.T) ** 2)
        return N

    def equal_norms(self, rounds=300):
        """The analysis session's recipe (30-pilot.py): from equal sums, `rounds` half steps towards blocks of norm 1, both
        players at once. Returns z and the largest relative miss left"""
        N, z = self.norms(), np.zeros(sum(self.n))
        a, b = slice(0, self.n[0]), slice(self.n[0], None)
        for _ in range(rounds):
            A = N * np.exp(-z[a])[:, None] * np.exp(-z[b])[None]
            z = z + 0.5 * np.log(np.concatenate([A.sum(axis=1), A.sum(axis=0)]))
        A = N * np.exp(-z[a])[:, None] * np.exp(-z[b])[None]
        return z, max(np.abs(x / x.mean() - 1).max() for x in (A.sum(axis=1), A.sum(axis=0)))

    def equal_norms_limit(self, rounds=5000, tol=1e-10):
        """Alternating scaling until each player's blocks have equal norms; also returns the largest relative miss left. Where the
        pattern of the blocks allows no such sums, the misses shrink slowly and some sums run off to 0 or infinity"""
        N = self.norms()
        z = np.zeros(sum(self.n))
        a, b = np.ones(self.n[0]), np.ones(self.n[1])
        miss = np.inf
        for _ in range(rounds):
            row = N @ b
            if not (np.isfinite(row).all() and (row > 1e-280).all() and row.max() / row.min() < 1e250):
                return np.zeros(sum(self.n)), np.inf                 # run off to 0 or infinity
            a = 1.0 / row
            col = N.T @ a
            miss = np.abs(b * col * len(col) / (b @ col) - 1).max()
            b = 1.0 / col
            b /= np.exp(np.log(b).mean())
            if miss < tol:
                break
        z = -np.log(np.concatenate([a, b]))                          # exp(-z) multiplies the squared norms
        return z, miss

    def best(self, starts, qs=QS):
        """The lowest kappa over the starts; per start its end; the convex bound; and (q, z_q)"""
        ends, bound, top = [], (0.0, np.nan, 0), (np.inf, None)
        for z in starts:
            low = np.inf
            for q in qs:
                r = minimize(self.value, z, args=(q,), jac=True, method="L-BFGS-B", options={"maxiter": 500, "maxfun": 600, "maxcor": 20})
                z = r.x
                k = self.kappa(z)
                if k < low:
                    low = k
                if k < top[0]:
                    top = (k, z.copy())
                lb = np.exp(r.fun - 2 * np.log(self.rank) / q)
                if self.square and lb > bound[0]:
                    bound = (lb, np.abs(r.jac).max(), q)
            ends.append(low)
        return top[0], top[1], np.array(ends), bound

    def distance(self, z, own):
        """Root mean square of the change of the log sums, each player's common factor left out"""
        d = z - own
        n = self.n[0]
        return float(np.sqrt(np.mean(np.concatenate([d[:n] - d[:n].mean(), d[n:] - d[n:].mean()]) ** 2)))

    def near(self, own, best, slack=1.05, rounds=8):
        """The relative sums nearest to `own` with kappa within `slack` of the best: v_q plus a penalty lam x (distance to own)^2,
        the largest lam that keeps to the slack"""
        n, most = self.n[0], slack * self.kappa(best)
        if self.kappa(own) <= most:
            return own.copy()

        def f(z, q, lam):
            v, g = self.value(z, q)
            d = z - own
            d = np.concatenate([d[:n] - d[:n].mean(), d[n:] - d[n:].mean()])
            return v + lam * (d @ d) / len(d), g + 2 * lam * d / len(d)
        ok, lo, hi = best.copy(), -7.0, 1.0
        for _ in range(rounds):                                           # bisection on log10 lam, each from the last sums that kept to the slack
            lam, z = (lo + hi) / 2, ok
            for q in (8, 64, 512):
                z = minimize(f, z, args=(q, 10.0 ** lam), jac=True, method="L-BFGS-B", options={"maxiter": 200, "maxfun": 250, "maxcor": 20}).x
            if self.kappa(z) <= most:
                ok, lo = z, lam
            else:
                hi = lam
        return ok

    def starts(self, own, norm, seed, n=10):
        rng = np.random.default_rng(seed)
        m = sum(self.n)
        s = [own, norm, np.zeros(m), np.log(np.concatenate(self.reach))]
        return s + [own + w * rng.normal(size=m) for w in (0.5, 1, 1, 2, 2, 3, 3)][:max(0, n - len(s))]


def game_rank(L):
    e = L.expected_rank()
    r = [e[p][0] - e[p][1] for p in (0, 1)]
    return r, e


def without_rare(eng, F, cut=RARE):
    """The closed form without sequences of small own weight and what lies below them; None where there are none"""
    on = [F.on[p] & (F.x[p] >= cut) for p in (0, 1)]
    on = prune(eng, on)
    drop = int(sum((F.on[p] & ~on[p]).sum() for p in (0, 1)))
    return (M.Local(eng, on, F.s, F.S), drop) if drop else (None, 0)


def table(sc, own, seed, nstarts):
    """The five sums' kappas at one support"""
    norm, miss = sc.equal_norms()
    n10, _ = sc.equal_norms(10)
    lim, lmiss = sc.equal_norms_limit()
    zr = np.log(np.concatenate(sc.reach))
    k, z, ends, bound = sc.best(sc.starts(own, norm, seed, nstarts))
    row = {"kappa_own": sc.kappa(own), "kappa_norm": sc.kappa(norm), "kappa_equal": sc.kappa(np.zeros(len(own))), "kappa_reach": sc.kappa(zr), "kappa_best": k,
           "norm_miss": miss, "kappa_norm10": sc.kappa(n10), "kappa_norm_limit": sc.kappa(lim) if lmiss < 1e-6 else np.nan, "norm_limit_miss": lmiss,
           "norm_limit_spread": max(np.ptp(lim[:sc.n[0]]), np.ptp(lim[sc.n[0]:])), "starts": len(ends), "starts_within_1pct": int((ends <= 1.01 * k).sum()), "starts_worst": ends.max(),
           "bound": bound[0] if sc.square else np.nan, "bound_grad": bound[1], "bound_q": bound[2]}
    nr = sc.near(own, z)
    row.update({"kappa_near": sc.kappa(nr), **{f"{a}_{b}": x for a, y in (("best", z), ("near", nr), ("norm10", n10)) for b, x in
                                               (("distance", sc.distance(y, own)), ("largest_change", np.exp(np.abs(np.concatenate(
                                                   [v - np.median(v) for v in ((y - own)[:sc.n[0]], (y - own)[sc.n[0]:])])).max())))}})
    return row, {"own": own, "norm": norm, "equal": np.zeros(len(own)), "reach": zr, "best": z, "near": nr}


def one(args):
    game, k = args
    out = SCRATCH / "kappa"
    out.mkdir(parents=True, exist_ok=True)
    out = out / f"{t03.safe(game)}__{k}.pkl"
    if out.exists():
        return args
    t0 = time.process_time()
    eng = M.engine(game, k)
    T, R, m, flips = S0.end_state(game, k)
    F = M.fixed_point(eng, R, m)
    (r0, r1), e = game_rank(F)
    sc = Scaling(F, min(r0, r1))
    seed = zlib.crc32(game.encode())
    own = sc.own(F.S)
    rec = S0.recorded().loc[(game, k)]
    h = sc.svd(own)
    row = {"game": game, "copy": k, "T": T, "infosets_p1": F.infosets[0], "infosets_p2": F.infosets[1], "mixing_p1": sc.n[0], "mixing_p2": sc.n[1], "mixing_uncoupled": sc.uncoupled,
           "rows": sc.K.shape[0], "columns": sc.K.shape[1], "rank_game_p1": r0, "rank_game_p2": r1, "rank_numerical": sc.numerical_rank, "moves_p1": e[0][1],
           "moves_p2": e[1][1], "square": sc.square, "sv_last_kept": sc.gap[0], "sv_first_dropped": sc.gap[1], "h_max": h[0], "h_min": h[-1],
           "h_max_recorded": rec.h_max, "h_min_recorded": rec.h_min, "T_recorded": int(rec.T_end),
           "flickering": -1 if flips is None else int(sum((f >= 20).sum() for f in flips)), "changed_last_40": -1 if flips is None else int(sum((f > 0).sum() for f in flips))}
    a, zs = table(sc, own, seed, (1 if sc.rank > 200 else 3) if sc.square else 11)
    row.update(a)
    names = [f"P{p + 1}I{Q.infoset_ids(eng, p)[q]}" for p in (0, 1) for q in sc.infs[p]]
    least = np.concatenate([[F.s[p][(eng.px[p].seq_inf == q) & F.on[p]].min() for q in sc.infs[p]] for p in (0, 1)])
    reach = np.concatenate(sc.reach)
    sums = []
    for lab in ("own", "norm", "best"):
        for end, i in (("min", -1), ("max", 0)):
            w = sc.weights(zs[lab], i)
            j = int(np.argmax(w))
            row.update({f"{lab}_{end}_infoset": names[j], f"{lab}_{end}_weight": w[j] / 2, f"{lab}_{end}_least_share": least[j], f"{lab}_{end}_reach": reach[j]})
    for j, nm in enumerate(names):
        sums.append({"game": game, "copy": k, "infoset": nm, "reach": reach[j], "least_share": least[j], **{f"log_{lab}": zs[lab][j] for lab in ("own", "norm", "best", "near")}})
    L2, drop = without_rare(eng, F)
    row["rare_dropped"] = drop
    if drop:
        (a0, a1), _ = game_rank(L2)
        s2 = Scaling(L2, min(a0, a1))
        b, _ = table(s2, s2.own(F.S), seed, (1 if s2.rank > 200 else 3) if s2.square else 11)
        row.update({"core_rank_p1": a0, "core_rank_p2": a1, "core_rank_numerical": s2.numerical_rank, "core_square": s2.square, "core_mixing": sum(s2.n),
                    **{f"core_{x}": y for x, y in b.items()}})
    row["seconds"] = time.process_time() - t0
    Q.save(out, {"row": row, "sums": sums, "z": zs, "infs": sc.infs, "F": (F.on, F.s, F.S)})
    print(f"{game} x{k}: mixing {sc.n} rank {r0},{r1}/{sc.numerical_rank} {'square' if sc.square else 'deficient'} own {row['kappa_own']:.2f} norm {row['kappa_norm']:.2f} "
          f"equal {row['kappa_equal']:.2f} reach {row['kappa_reach']:.2f} best {row['kappa_best']:.2f} bound {row['bound']:.2f} ({row['bound_grad']:.0e}) "
          f"starts {row['starts_within_1pct']}/{row['starts']} [{row['seconds']:.0f}s]", flush=True)
    return args


def check():
    out = []

    def say(s):
        print(s, flush=True)
        out.append(s)

    rng = np.random.default_rng(30)
    say("experiments/t30_kappa.py check")
    for g in ("duel:seed=10", "duel:seed=9", "matrix:seed=27", "leduc:cap=1", "signal:seed=43"):
        eng = M.engine(g)
        T, R, m, _ = S0.end_state(g, "1")
        F = M.fixed_point(eng, R, m)
        (r0, r1), e = game_rank(F)
        sc = Scaling(F, min(r0, r1))
        worst = 0.0
        for i in range(20):                                          # the reduced matrix against topic 18's H, own sums and random ones
            z = sc.own(F.S) + (0 if i == 0 else 1) * rng.normal(size=sum(sc.n)) * 2
            S = [np.where(np.isnan(v), F.S[p], np.exp(v)) for p, v in enumerate(sc.full(z))]
            h = np.linalg.svd(M.Local(eng, F.on, F.s, S).H, compute_uv=False)
            worst = max(worst, np.abs(sc.svd(z) / h[:sc.rank] - 1).max())
            left = h[sc.rank] / h[0] if len(h) > sc.rank else 0.0
        z = sc.own(F.S) + rng.normal(size=sum(sc.n))
        gerr = 0.0
        for q in (1, 16, 256):
            v, gr = sc.value(z, q)
            d = rng.normal(size=len(z))
            num = (sc.value(z + 1e-6 * d, q)[0] - sc.value(z - 1e-6 * d, q)[0]) / 2e-6
            gerr = max(gerr, abs(num - gr @ d) / max(abs(num), 1e-3))
        say(f"{g}: rank by the game {r0}, {r1}, numerical {sc.numerical_rank}; nonzero singular values of the reduced matrix against topic 18's H at 20 random sums: "
            f"relative {worst:.1e} (next singular value of H {left:.1e} of the largest); gradient of v_q against differences {gerr:.1e}")

    class Bare(Scaling):                                             # a matrix with one row and column per infoset
        def __init__(self, K):
            self.K, self.n = K, list(K.shape)
            self.block = [np.arange(K.shape[0]), np.arange(K.shape[1])]
            U, s, Vt = np.linalg.svd(K, full_matrices=False)
            self.rank = min(K.shape)
            self.square = K.shape[0] == K.shape[1]
            self.U, self.V = U * np.sqrt(s), Vt.T * np.sqrt(s)
            self.reach = [np.ones(K.shape[0]), np.ones(K.shape[1])]

    # orthogonal matrices times diagonals: the optimum is 1
    for n in (3, 12, 40):
        O = np.linalg.qr(rng.normal(size=(n, n)))[0]
        b = Bare(np.exp(2 * rng.normal(size=n))[:, None] * O * np.exp(2 * rng.normal(size=n))[None])
        k, z, ends, bound = b.best([np.zeros(2 * n)])
        say(f"orthogonal {n} x {n} times random diagonals: kappa {b.kappa(np.zeros(2 * n)):.1f}, best {k:.6f} (1 is exact), lower bound {bound[0]:.4f} at q = {bound[2]} with gradient {bound[1]:.0e}")
    # 2 x 2: the best kappa has a closed form. With r = |ad / bc| (or its inverse, at least 1), kappa = (sqrt r + 1) / (sqrt r - 1) if ad and bc have one sign, 1 if not
    e = 0.0
    for _ in range(200):
        K = rng.normal(size=(2, 2))
        ad, bc = K[0, 0] * K[1, 1], K[0, 1] * K[1, 0]
        r = max(abs(ad / bc), abs(bc / ad))
        true = (np.sqrt(r) + 1) / (np.sqrt(r) - 1) if ad * bc > 0 else 1.0
        if true < 1e4:
            k, _, _, bound = Bare(K).best([np.zeros(4)])
            e = max(e, abs(k / true - 1), bound[0] / true - 1)
    say(f"200 random 2 x 2 matrices against the closed form of the best kappa: largest relative error (or excess of the bound) {e:.1e}")
    # convexity of v_q along random lines for a random square matrix, and for a tall one, where it is not claimed
    for shape in ((8, 8), (10, 6)):
        worst = np.inf
        for _ in range(300):
            b = Bare(rng.normal(size=shape))
            u, w = rng.normal(size=(2, sum(shape))) * 2
            f = [b.value(u + t * w, 64)[0] for t in (-1, 0, 1)]
            worst = min(worst, (f[0] + f[2]) / 2 - f[1])
        say(f"midpoint convexity of v_64 on 300 random {shape[0]} x {shape[1]} matrices: smallest (ends' mean - middle) {worst:.2e}")
    (M.RESULTS / "t30-check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def collect():
    parts = [pickle.load(open(f, "rb")) for f in sorted((SCRATCH / "kappa").glob("*.pkl"))]
    Q.write("t30-kappa", [x["row"] for x in parts], "%.9g")
    Q.write("t30-kappa-sums", [y for x in parts for y in x["sums"]], "%.7g")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "check":
        check()
    elif what == "run":
        rec = S0.recorded().sort_values("rank", ascending=False)
        Q.pooled(one, list(rec.index), int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        collect()
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
