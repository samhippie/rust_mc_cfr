"""Topic T4 of the theory branch, SEEN AFTERWARDS: assumption A on the test's planted games (16 actions), and a corrected law. No line of the plan hangs on it.

    python experiments/th04_after.py run             flat, one side split, both split again to 1e-6, now with their regret sums -> F:/.../T04/after-16.npz
    python experiments/th04_after.py longer          the flat runs that hit 30,000 passes, on to 300,000 -> F:/.../T04/after-longer.npz
    python experiments/th04_after.py read            the tables
    ... look                                         the same on look games (seeds 935,040 on, 40 draws), where the corrected law was chosen

Assumption A: every decision has seen the same swings of the other player, even in all directions, so S = |D A| / |shares|.
Corrected ("steps"): with half prediction a regret r stands at a right angle to R + r_before / 2, so |R|^2 = 1/2 sum |r - r_before|^2 + 1/2 |r_last|^2: sums are made of
the other player's STEPS, not of its swings. A step is N A' (own swing), N = sum (chance / S) D'D of the other player. Own swings even: S = |D A N A'| / |shares|.
"""
import os
import sys

from th04_games import *

LOOK = "look" in sys.argv
HOME, EPS, DRAWS, FIRST, MOST = "F:/claude-hdd-scratch/theory/T04", (0.1, 0.2, 0.4, 0.7, 1.0, 1.4, 2.0, 3.0), 40 if LOOK else 48, 935040 if LOOK else 933100, 30000
NAME = HOME + ("/look-after" if LOOK else "/after")
ARMS = ("flat", "one", "both")
mean = lambda logs: float(np.exp(np.mean(logs)))


def games():
    """[(payoffs over their range, the two players' groups)], first all draws of the first eps"""
    drawn = [planted(4, 4, eps, np.random.default_rng(FIRST + d)) for eps in EPS for d in range(DRAWS)]
    return [(A / np.ptp(A), own) for A, own in drawn]


def trees(own, arm):
    return [own[0] if arm != "flat" else flat(16), own[1] if arm == "both" else flat(16)]


def run():
    """Per arm: end (first look with the better error below 1e-6, inf if none) and, at that look or the last: sums of the decisions [game, player, (first question, then the
    small ones)], and for player 0's decisions the four parts of |R|^2: [sum |r|^2, 2 sum d r.R, sum cut^2, 1/2 sum |r - r_before|^2], |R|^2 after 1% and at the end, and
    W = 1/2 sum of the other player's steps, squared. All with the rule's discount"""
    drawn, out = games(), {}
    for arm in ARMS:
        many = Many([Shot(A) for A, _ in drawn], [[{0: t} for t in trees(own, arm)] for _, own in drawn])
        s, n, side = G.State(many, HALF), len(drawn), many.side[0]
        sets = [[[g] + np.flatnonzero((q.parent >= q.start[g]) & (q.parent < q.start[g] + q.count[g])).tolist() for g in range(n)] for q in many.side]
        add = lambda v: np.bincount(side.info[1:], v[1:], side.m)
        end, sums, parts, W = np.full(n, np.inf), np.full((n, 2, 5), np.nan), np.full((n, 5, 6), np.nan), np.zeros((n, 16, 16))
        acc, before, y_before, kept, trail = np.zeros((4, side.m)), None, None, np.zeros((n, 16, 16)), {}
        done, last = np.zeros(n, bool), max(t for t in LOOKS if t <= MOST)
        while s.t < last and not done.all():
            R = s.R[0]
            s.step()
            c = (s.t - 1) ** HALF.alpha
            d, r = c / (c + 1) if s.t > 1 else 1.0, s.m[0]
            y = many.side[1].plan(s.current()[1])[many.at[1]].reshape(n, 17)[:, 1:]
            acc = d * d * acc + np.stack([add(r * r), add(2 * d * r * R), add(np.minimum(d * R + r, 0) ** 2), add((r - before) ** 2) / 2 if before is not None else 0 * acc[0]])
            if y_before is not None and not done.all():
                step = y - y_before
                W = d * d * W + step[:, :, None] * step[:, None, :] / 2
            before, y_before = r, y
            if s.t not in LOOKS:
                continue
            total, S = add(s.R[0] ** 2), s.sums()
            trail[s.t] = total
            new = (np.stack([many.errors(x) for x in plays(many, s)], 1).min(1) / many.range < 1e-6) & ~done
            for g in np.flatnonzero(new | (~done & (s.t == last))):
                for p in (0, 1):
                    sums[g, p, :len(sets[p][g])] = S[p][sets[p][g]]
                k = sets[0][g]
                early = trail[next(t for t in LOOKS if t >= s.t / 100)]
                parts[g, :len(k)] = np.stack([*acc[:, k], early[k], total[k]], 1)
                kept[g] = W[g]
            end[new], done = s.t, done | new
        out |= {f"{arm}|end": end, f"{arm}|sums": sums, f"{arm}|parts": parts, f"{arm}|steps": kept}
    np.savez_compressed(NAME + "-16.npz", **out)


def longer(most=300000):
    drawn, ends = games(), np.load(NAME + "-16.npz")["flat|end"]
    late = np.flatnonzero(np.isinf(ends))
    many = Many([Shot(drawn[g][0]) for g in late])
    s, at, e = G.State(many, HALF), sorted({round(10 ** (k / 20)) for k in range(90, 121)}), []
    at = [t for t in at if t <= most]
    for t in at:
        while s.t < t:
            s.step()
        e.append(np.stack([many.errors(x) for x in plays(many, s)], 1) / many.range[:, None])
    np.savez_compressed(NAME + "-longer.npz", game=late, end=first_below(np.array(at), np.array(e), 1e-6)[:, 0], most=np.array(at[-1]))


# ------------------------------------------------------------------------------------------------ the law

def shape(tree, x):
    """[(D: a row for each used part, its play less the decision's average; the chance to be there; the used parts' shares)] of a tree at the play x: first question first"""
    out, todo = [], [tree]
    while todo:
        t = todo.pop(0)
        todo += [u for u in t if isinstance(u, tuple)]
        plays_ = np.array([np.where(np.isin(np.arange(len(x)), leaves(u)), x, 0) for u in t])
        q = plays_.sum(1)
        plays_, q = plays_[q > 1e-9], q[q > 1e-9]
        D = plays_ / q[:, None]
        out.append((D - q @ D / q.sum() if len(q) else D, q.sum(), q / max(q.sum(), 1e-300)))
    return out


matrix = lambda sh, S, n: sum((reach / v * D.T @ D for (D, reach, q), v in zip(sh, S) if len(q) > 1), np.zeros((n, n)))


def strengths(A, sh, S, x):
    """The squared strengths of the run's rotations, largest first"""
    h2 = np.sort(np.linalg.eigvals(matrix(sh[0], S[0], 16) @ A @ matrix(sh[1], S[1], 16) @ A.T).real)[::-1]
    return h2[:min((x[0] > 0).sum(), (x[1] > 0).sum()) - 1]


def law(A, pair, x, steps, rounds=300):
    """Both players' sums, each side's first question = 1, under A or (steps) the corrected law"""
    sh = [shape(t, v) for t, v in zip(pair, x)]
    even, S = np.eye(16) - 1 / 16, [np.ones(len(s)) for s in sh]
    for _ in range(rounds if steps else 1):
        N, M = matrix(sh[1], S[1], 16), matrix(sh[0], S[0], 16)
        seen = (A @ N @ A.T @ even, A.T @ M @ A @ even) if steps else (A @ even, A.T @ even)
        new = [np.array([np.linalg.norm(D @ K) / np.linalg.norm(q) if len(q) > 1 else np.nan for D, _, q in s]) for s, K in zip(sh, seen)]
        new = [np.where(np.isnan(v), 1, v) / (v[0] if v[0] > 0 else 1) for v in new]
        S, old = ([np.sqrt(a * b) for a, b in zip(new, S)] if steps else new), S
        if max(abs(np.log(a / b)).max() for a, b in zip(S, old)) < 1e-9:
            break
    return sh, S


def spreads(A, own, arm, x, steps):
    h2 = strengths(A, *law(A, trees(own, arm), x, steps), x)
    return h2[0] / h2[-1]


def read():
    f, drawn, most = np.load(NAME + "-16.npz"), games(), max(t for t in LOOKS if t <= MOST)
    end = {a: f[f"{a}|end"] for a in ARMS}
    if not LOOK:                                                  # the runs of the test, by its own files
        t = np.load(HOME + "/dial-16.npz")
        same = [np.array_equal(first_below(t[f"16|{a}|at"], t[f"16|{a}|errors"], 1e-6)[:, 0], end[a]) for a in ARMS]
        print("the runs are those of the test (same passes to 1e-6 in every game):", same)
    x = [[np.where(v[1:] > 1e-9, v[1:], 0) for v in G.solve(G.Game.matrix(A)).x] for A, _ in drawn]
    even = [np.full(16, 1 / 16)] * 2
    block = lambda i: range(i * DRAWS, (i + 1) * DRAWS)
    print("\n1. SUMS. One side split, at each run's own end. Small decisions' sums over the first question's, geometric means (small decisions there more than 2% of the time, two moves in use)\n"
          "eps | decisions | measured | A | measured over A (middle half; below A) | corrected | measured over corrected || of the miss: the other player's steps x cuts at zero | "
          "its steps in the 3 strongest of 15 directions | |R|^2 there after 1% of the run")
    everything = []
    for i, eps in enumerate(EPS):
        rows, strong, early = [], [], []
        for g in block(i):
            A, own = drawn[g]
            S, parts, W = f["one|sums"][g, 0], f["one|parts"][g], f["one|steps"][g]
            if np.isinf(end["one"][g]):
                continue
            sh, a = law(A, trees(own, "one"), x[g], False)
            b = law(A, trees(own, "one"), x[g], True)[1]
            C = A - A.mean(0)
            V = np.linalg.svd(C - C.mean(1, keepdims=True))[2][:3]
            strong.append(np.trace(V @ W @ V.T) / np.trace(W))
            for j in range(1, 5):
                if len(sh[0][0][2]) > 1 and len(sh[0][j][2]) > 1 and sh[0][j][1] > 0.02:
                    size = np.linalg.norm(sh[0][j][2]) / np.linalg.norm(sh[0][0][2])
                    rows.append(np.log([S[j] / S[0], a[0][j], b[0][j], np.sqrt(parts[j, 3] / parts[0, 3]) / (a[0][j] * size), np.sqrt(parts[j, 5] / parts[0, 5] / (parts[j, 3] / parts[0, 3]))]))
                    early.append(parts[j, 4] / parts[j, 5])
        r = np.array(rows)
        miss = r[:, 0] - r[:, 1]
        everything += miss.tolist()
        m = np.exp(r.mean(0))
        print(f"{eps:3} | {len(r):3} | {m[0]:.3f} | {m[1]:.3f} | {mean(miss):.2f} ({np.exp(np.quantile(miss, .25)):.2f} to {np.exp(np.quantile(miss, .75)):.2f}; {np.mean(miss < 0):.0%}) | {m[2]:.3f} | "
              f"{mean(r[:, 0] - r[:, 2]):.2f} || {m[3]:.2f} x {m[4]:.2f} | {np.mean(strong):.0%} | {np.median(early):.0%}")
    print(f"all {len(everything)} decisions: measured over A {mean(everything):.2f}, below A in {np.mean(np.array(everything) < 0):.0%}")

    more = np.load(NAME + "-longer.npz") if os.path.exists(NAME + "-longer.npz") else None
    flat_end = end["flat"].copy()
    if more is not None:
        flat_end[more["game"]] = more["end"]
        print(f"\n2. FLAT RUNS THAT HIT {MOST:,} PASSES: {len(more['game'])}, of these {np.isfinite(more['end']).sum()} arrived by {int(more['most']):,}")
    limit = lambda v, m: np.minimum(v, m)
    for arm in ("one", "both"):
        print(f"\n3. GAINS, {'one side' if arm == 'one' else 'both sides'} split, passes to 1e-6, flat over split. Geometric means\n"
              "eps | as the plan counts | flat run on | A, even play (the plan's forecast) | A at the solution's play | corrected, even play | corrected, at the solution's play || kappa^2 with the sums reached | "
              "strongest h: flat, split | passes x weakest h^2: flat, split")
        table = {}
        for i, eps in enumerate(EPS):
            v = []
            for g in block(i):
                A, own = drawn[g]
                if min((q > 0).sum() for q in x[g]) < 2:
                    continue
                fore = [np.log(spreads(A, own, "flat", p, False) / spreads(A, own, arm, p, s)) for s in (False, True) for p in (even, x[g])]
                got = [np.log(limit(end["flat"][g], most) / limit(end[arm][g], most)), np.log(limit(flat_end[g], 300000) / limit(end[arm][g], most))]
                h = [strengths(A, [shape(t, q) for t, q in zip(trees(own, a), x[g])], [f[f"{a}|sums"][g, p][:len(shape(trees(own, a)[p], x[g][p]))] for p in (0, 1)], x[g]) for a in ("flat", arm)]
                ends = limit(flat_end[g], 300000), limit(end[arm][g], most)
                v.append(got + fore + [np.log(h[0][0] / h[0][-1] / (h[1][0] / h[1][-1])), *(np.log(k[0]) / 2 for k in h), *(np.log(e * k[-1]) for e, k in zip(ends, h))])
            v = np.array(v)
            for j, name in enumerate(("A, even play", "A at the play", "corrected, even play", "corrected at the play")):
                table.setdefault(name, []).append((v[:, 1] - v[:, 2 + j]).mean())
            m = np.exp(v.mean(0))
            print(f"{eps:3} | {m[0]:5.2f} | {m[1]:5.2f} | {m[2]:5.2f} | {m[3]:5.2f} | {m[4]:5.2f} | {m[5]:5.2f} || {m[6]:5.2f} | {m[7]:.2f}, {m[8]:.2f} | {m[9]:.1f}, {m[10]:.1f}   ({len(v)} games)")
        for name, m in table.items():
            m = np.array(m)
            print(f"   {name:22} {(abs(m) <= np.log(1.5)).sum()} of 8 settings within 1.5 times (flat run on), typical miss x{np.exp(np.sqrt((m ** 2).mean())):.2f}, measured over it {np.round(np.exp(m), 2).tolist()}")


if __name__ == "__main__":
    for what in sys.argv[1:]:
        if what != "look":
            dict(run=run, longer=longer, read=read)[what]()
