"""Topic T3: tests of th03_law, th03_games and th03_run against known answers. `python th03_tests.py`, through th_slot.py, a few core-seconds.

1 the law against the closed formula for tables    2 a tree with two lengths, worked out by hand    3 powers of 2x2 games (Kitsugi; critique 1)
4 the 3x3 game of arXiv 2311.00676    5 the 24 runs of critique 1 (printed.txt, even.py)    6 the runner against the toolkit
7 what the sums grow by with prediction (exact)    8 "both or none" in trees: its two inequalities (T3-proofs.md)
9 Kitsugi's 3x3 game, the one proved to swing for ever
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th03_games as M                                            # noqa: E402  (th_games sets the number of threads first)
import th03_law as T                                              # noqa: E402
import th_games as G                                              # noqa: E402
import th_pool as P                                               # noqa: E402
import numpy as np                                                # noqa: E402

BAD = []


def check(name, value, limit):
    BAD.extend([name] if not value <= limit else [])
    print(f"{'ok  ' if value <= limit else 'BAD '} {name}: {value:.2g} (at most {limit:.2g})")


def projected(rng, x, y):
    """A table with normal payoffs of which (x, y) is the solution, value 0"""
    A = rng.normal(size=(len(x), len(y)))
    A = A - np.outer(np.ones(len(x)), x @ A)
    return A - np.outer(A @ y, np.ones(len(y)))


def as_table(A, x, y):
    U, s, V = np.linalg.svd(A)
    n = len(A) - 1
    beta = (x @ x) * U[:, :n].sum(0) ** 2 + (y @ y) * V[:n].sum(1) ** 2
    return M.Table(G.Game.matrix(A), x, y, s[:n], beta, M.kappas(s[:n], beta), U[:, :n], V[:n].T)


def at_rest(game, x, sizes, angle=1e-3):
    """Own solution, and all swings at one small angle, with sums of the given lengths (a list by place for each player)"""
    R = [np.where(side.info >= 0, v * np.r_[1, np.array(k)][side.info + 1] / np.maximum(np.r_[1, np.sqrt(side.sums(side.share(v) ** 2))][side.info + 1], 1e-300), 0)
         for side, v, k in zip(game.side, game.strategies(x), sizes)]
    o = T.Own(game, R)
    return o, angle * np.sqrt(sum(o.L) / 2 / (4 * np.tan(np.arcsin(o.h / 2)))) + 0j


def closed_formula():
    rng, worst = np.random.default_rng(937_100), 0
    for n in (2, 3, 4):
        x, y = rng.dirichlet(np.full(n, 3)), rng.dirichlet(np.full(n, 3))
        t, L = as_table(projected(rng, x, y), x, y), 3000.0
        o, z = at_rest(t.game, [np.r_[1, x], np.r_[1, y]], [[L / np.linalg.norm(x)], [L / np.linalg.norm(y)]])
        C, q, g, _ = T.rates(o, z)
        c = 1 + 2 * t.beta[:, None] * M.shares(t.speeds).T
        np.fill_diagonal(c, t.kappa)
        worst = max(worst, np.abs(C - (1 - c) * (q[0][:, 0] / o.rho[0][0])).max() / np.abs(C).max())
    check("1. law against the closed formula, tables of 2, 3, 4 moves, relative", worst, 2e-3)


def two_lengths():
    """Chance deals one of two 2x2 tables, both players see which. By hand: two tables with payoffs p s, sums of their own, nothing shared.
    x = y = (1/4, 3/4) has sigma = 1/2, so kappa = 1; the even one has 1/2. With the step h and |x|^2 = X, a pass adds h^2 X rho P (...) to
    rho, and P falls by (kappa - 1) times that growth: 0 for the first table, it gains half of it for the second"""
    one = lambda a, b: np.outer([1 - a, -a], [1 - b, -b])         # value 0, solution (a, 1-a), (b, 1-b), speed |(1-a, a)| |(1-b, b)|
    tables, chance, a = [one(.25, .25), one(.5, .5)], [.7, .3], [.25, .5]
    leaf = lambda k, i: G.Decision(1, f"y{k}", {str(j): G.End(float(tables[k][i, j])) for j in (0, 1)})
    game = G.Game.from_tree(G.Chance([(chance[k], G.Decision(0, f"x{k}", {str(i): leaf(k, i) for i in (0, 1)})) for k in (0, 1)]))
    order = [[int(key[1]) for key in side.keys] for side in game.side]
    x = [np.concatenate([[1.0], *([a[k], 1 - a[k]] for k in ks)]) for ks in order]
    lengths = {0: 400.0, 1: 90.0}
    o, z = at_rest(game, x, [[lengths[k] for k in ks] for ks in order])
    C, q, g, _ = T.rates(o, z)
    size = [a[k] ** 2 + (1 - a[k]) ** 2 for k in (0, 1)]          # |x|^2, and the speed is chance times this
    h = [chance[k] * size[k] * size[k] / (size[k] ** .5 * lengths[k]) for k in (0, 1)]           # s |x| |y| / L, L = |x| rho
    fast = int(np.argmax(h))
    who = [fast, 1 - fast]                                        # swings come fastest first
    check("2. two lengths by hand: the steps", np.abs(o.h / np.array(h)[who] - 1).max(), 1e-9)
    # d ln rho = 1/4 h^2 psi^2 and psi^2 = 4 tan(half) P / L = 2 h P / L (small steps): 1/2 h^3 P / L for each P
    grow = np.array([h[k] ** 3 / 2 / (size[k] ** .5 * lengths[k]) for k in who])
    kappa = np.array([[1.0, 0.5][k] for k in who])
    check("   the law: nothing shared, and each its own", np.abs(C - np.diag((1 - kappa) * grow)).max() / grow.max(), 2e-3)
    up = np.array([[q[0][j][order[0].index(k)] / lengths[k] for k in who] for j in (0, 1)])
    check("   the growth of the two lengths", np.abs(up - np.diag(grow)).max() / grow.max(), 2e-3)


def powers():
    """2x2 games: sums T^(2/(7+2 sigma)), last T^-((3+2 sigma)/(14+4 sigma)), average T^-((5+2 sigma)/(7+2 sigma)). Kitsugi: 5/7 (sigma to 0) is
    the border no 2x2 game reaches, one game has 3/4 (sigma 1/2). At sigma = 0 itself the sums' growth gives best answers nothing, the swing's
    part is left: T^-13/14"""
    jobs, sigma = [], {}
    for a, b in ((.5, .5), (.25, .25), (.2, .1)):
        name = f"{a}-{b}"
        sigma[name] = (2 * a - 1) ** 2 + (2 * b - 1) ** 2
        jobs.append(dict(name=name, game=G.Game.matrix(np.outer([1 - a, -a], [1 - b, -b])), passes=3_000_000, states=[30_000, 3_000_000],
                         ends=[15_000, 30_000, 1_500_000, 3_000_000], start=[np.r_[0, .02, .01], np.r_[0, .01, .01]]))     # even play solves the first
    D = T.run(jobs, "tests")
    for name, s in sigma.items():
        W, R = D[name]["win"], D[name]["R"][0]
        got = np.array([np.log(np.linalg.norm(R[1]) / np.linalg.norm(R[0])), W[3, 2] - W[1, 2], W[3, 4] - W[1, 4]]) / np.log(100)
        told = np.array([2, -(3 + 2 * s) / 2, -(5 + 2 * s) if s else -6.5]) / (7 + 2 * s)
        check(f"3. 2x2, sigma {s:.2f}: powers of sums, last, average told {told.round(3).tolist()}, run {got.round(3).tolist()}", np.abs(got - told).max(), 0.02)


def cai():
    A, x, y = np.array([[3., 0, -3], [0, 3, -4], [0, 0, 1]]), np.array([1, 1, 10]) / 12, np.array([4, 5, 3]) / 12
    t = as_table(A - x @ A @ y, x, y)
    check("4. 2311.00676: ratio of the speeds less 1.9947", abs(t.speeds[0] / t.speeds[1] - 1.9947), 1e-4)
    check("   kappa of the slow swing over -52.73, less 1", abs(t.kappa[1] / -52.73 - 1), 1e-3)
    W = T.run([dict(name="cai", game=G.Game.matrix(A), passes=10_000_000, states=[1], ends=[500_000, 1_000_000, 5_000_000, 10_000_000])], "tests")["cai"]["win"]
    check(f"   its last strategy doesn't fall: over a factor 10 to {np.exp(W[3, 2] - W[1, 2]):.3f}, off by", abs(W[1, 2] - W[3, 2]), 0.02)
    power = (W[1, 4] - W[3, 4]) / np.log(10)
    check(f"   its average falls like T^-1/2 (Farina et al. 2023, 2305.14709, measured 0.497): {power:.3f}, off by", abs(power - .5), 0.02)


def critique():
    """The angle at T over that at T/101, T = 3,000,000, as printed there, against th03_games.course"""
    printed = dict(even=[[.43, .43, .43]] * 4, uneven=[[.31, 1.55, .31], [.32, 1.39, .31], [.34, 1.59, .31], [.31, .34, .31]])
    rng, rows = np.random.default_rng(77), []
    for name, x, y in (("even", np.ones(3) / 3, np.ones(3) / 3), ("uneven", np.array([1, 1, 10]) / 12, np.array([4, 5, 3]) / 12)):
        for g in range(3):
            U, _, V = np.linalg.svd(projected(rng, x, y))
            for k, r in enumerate((1.90, 1.95, 1.99, 2.03)):
                t = as_table(r * np.outer(U[:, 0], V[0]) + np.outer(U[:, 1], V[1]), x, y)
                a = M.course(t, 0.06, 1 / (4 * r), [3e6 / 101, 3e6])
                rows.append((name, g, r, a[1] / a[0], printed[name][k][g], t.beta[0], M.held(t)))
    fed, apart = [v for v in rows if v[4] > 1], [v for v in rows if v[2] > 2 and v[5] > 1]
    check("5. critique 1: 20 runs that aren't fed, told over run, largest ln", max(abs(np.log(v[3] / v[4])) for v in rows if v[4] < 1 and v not in apart), 0.08)
    print("     left out, just above 1 : 2 with much unevenness: the fast swing is left over, which `course` doesn't follow:", [(v[2], round(v[3], 2), v[4]) for v in apart])
    print("     the three fed ones (ratio, told, run, held size, wall at about 0.1):", [(v[2], round(v[3], 2), v[4], round(v[6], 3)) for v in fed])
    check("   they grow in both, told over run, largest ln", max(abs(np.log(v[3] / v[4])) for v in fed), 0.25)


def runner():
    worst = 0
    for name in ("duel-005", "signal-016", "liars-dice-012"):
        game, s = P.load(name)
        got, last = T.run([dict(name="a", game=game, passes=100, states=[100], ends=list(range(1, 101)))], "tests")["a"]["win"], []
        G.run(game, G.RULES["plus"], 100, look=lambda t, r: last.append(np.log(np.maximum(r.errors(), 1e-300))))
        worst = max(worst, np.abs(np.array(last)[:, ::-1] - got[:, [2, 4]]).max())
    check("6. runner against toolkit, three trees, 100 passes, ln of both errors", worst, 1e-6)


def account():
    """|R_T|^2 = theta sum |r_t - r_(t-1)|^2 + (1 - 2 theta) sum |r_t|^2 + theta |r_T|^2 if nothing is cut (the coordinator's, from T4)"""
    t, theta, worst = M.table(kappa=0, n=3, seed=937_101), 0.3, 0
    A, R, old = t.game.A.toarray()[1:, 1:], [r[1:].copy() for r in M.on_swing(t, 0.05, 0.1)], [np.zeros(3), np.zeros(3)]
    begun, steps, all_ = [r @ r for r in R], [0.0, 0.0], [0.0, 0.0]
    play = lambda p: (R[p] + theta * old[p]) / (R[p] + theta * old[p]).sum()
    for _ in range(2000):
        for p in (0, 1):
            u = A @ play(1) if p == 0 else -play(0) @ A
            r = u - play(p) @ u
            steps[p] += (r - old[p]) @ (r - old[p])
            all_[p] += r @ r
            R[p], old[p] = R[p] + r, r
            assert R[p].min() > 0
    for p in (0, 1):
        worst = max(worst, abs((R[p] @ R[p] - begun[p]) / (theta * steps[p] + (1 - 2 * theta) * all_[p] + theta * old[p] @ old[p]) - 1))
    check("7. what the sums grow by at a share of 0.3 of prediction, relative", worst, 1e-8)


def both_or_none():
    """Place by place 1/2 <= S' g / (rho'^2 - rho^2) <= 1, and the g, times the own reach after the pass, add up to what the player gained"""
    low, high, off, apart = 1.0, 0.0, 0.0, 0.0
    for name in ("signal-066", "duel-024", "leduc-033", "goofspiel-006"):
        game, _ = P.load(name)
        r, gained = G.State(game, G.RULES["plus"]), [0.0, 0.0]
        r.step()
        for _ in range(200):
            R, x = [v.copy() for v in r.R], game.plans(r.current())
            r.step()
            new = game.plans(r.current())
            pays = lambda a, b: float(a @ (game.A @ b))
            for p, side in enumerate(game.side):
                G_ = pays(new[0], x[1]) - pays(x[0], x[1]) if p == 0 else pays(new[0], x[1]) - pays(new[0], new[1])
                regret = side.regrets(game.gradient(p, x[1] if p == 0 else new[0]), side.share(np.maximum(R[p], 0)))
                before, after, S = side.sums(R[p] ** 2), side.sums(r.R[p] ** 2), side.sums(r.R[p])
                g = side.sums(side.share(r.R[p]) * regret)
                off, gained[p] = max(off, abs(new[p][side.parent] @ g - G_) / game.range), gained[p] + G_
                ok = (after - before > 1e-9 * game.range ** 2) & (S > 0) & (before > 0)
                ratio = S[ok] * g[ok] / (after - before)[ok]
                low, high = min(low, ratio.min(initial=1)), max(high, ratio.max(initial=0))
            apart = max(apart, abs(gained[0] - gained[1]) / game.range)
    check("8. both or none in trees: what the places add up to, off by", off, 1e-12)
    check(f"   the ratio lies in [1/2, 1]: {low:.4f} to {high:.4f}, outside by", max(0.5 - low, high - 1, 0), 1e-6)
    check("   the two players' gains stay within the payoff range of each other", apart, 1)


def proved():
    """Kitsugi's 3x3 game, exactly 1 : 2, proved to swing for ever from even play (github.com/CLOViZ-inc/alternating-rm-plus, `three`). Proved:
    the step at pass 999,614 is 0.01348 to 0.01350. Ours: the size at which its two swings stay, locked in phase"""
    A, x, y = np.array([[6., 7, -13], [-6, 13, -7], [0, -4, 4]]), np.array([1, 1, 5]) / 7, np.ones(3) / 3
    game, (U, s, V) = G.Game.matrix(A, "kitsugi"), np.linalg.svd(A)
    D = T.run([dict(name="k", game=game, passes=1_000_000, states=[999_614], ends=[90_000, 100_000, 900_000, 1_000_000])], "tests")["k"]
    o, p, q = T.Own(game, [r[0] for r in D["R"]]), U[:, :2], V[:2].T
    beta, z = (x @ x) * p.sum(0) ** 2 + (y @ y) * q.sum(0) ** 2, o.swings(o.R)[2]
    t = M.Table(game, x, y, np.array([2.0, 1.0]), beta, None, p, q)
    fast, slow = np.sqrt(o.angle2(z))
    check("9. Kitsugi's 3x3 game: the step at pass 999,614 less 0.01349", abs(o.h[1] - 0.01349), 1e-5)
    check(f"   its last strategy doesn't get better: over a factor 10 to {np.exp(D['win'][3, 2] - D['win'][1, 2]):.2f}, below 1 by", 1 - np.exp(D["win"][3, 2] - D["win"][1, 2]), 0.05)
    check(f"   slow swing {slow:.4f}, told in the end {M.held(t):.4f}, ln", abs(np.log(slow / M.held(t))), 0.12)
    check(f"   fast over slow {fast / slow:.3f}, told 0.707, ln", abs(np.log(fast / slow * 2 ** 0.5)), 0.03)
    check("   out of phase by, in degrees", abs(np.angle(z[0] * np.conj(z[1]) ** 2, deg=True)), 3)


for test in (closed_formula, two_lengths, powers, cai, critique, runner, account, both_or_none, proved):
    test()
print("ALL PASS" if not BAD else f"{len(BAD)} BAD")
sys.exit(bool(BAD))
