"""Tables with a dial: how fast the slow swing of CFR+ dies, or how large it stays for good. Topic T3, parts 1 and 4.

    import th03_games as M
    t = M.table(kappa=-3, n=3, seed=937_000)          # one solution, everything mixed, value 0, kappa of the slow swing as asked
    t.game, t.x, t.y, t.speeds, t.beta, t.kappa       # a th_games.Game, its solution, and by swing, fastest first: speed, unevenness, kappa
    M.held(t)                                         # how large the slow swing stays, as an angle. 0: it dies
    M.dose(t), M.dose(t, 0.05, 100)                   # the share of prediction above which it dies, and dies from .05 within 100 times the passes
    M.table(ratio=2.05, n=4, seed=937_000)            # same solution and directions, another ratio of the first two speeds
    M.table(ratio=2, n=4, seed=937_000)               # exactly 1 : 2
    M.table(ratio=1.95, n=4, seed=937_000, even=True) # an even solution. Its kappas are 1/2 at any ratio, every swing dies (reading 3b, W7)
    M.on_swing(t, angle=0.05, step=0.1)               # regret sums that set only the slow swing going (th03_law.run, start=)
    M.course(t, 0.05, 0.1, [1e5, 1e7], theta=0)       # its angle after so many passes from there

THE LAW (critique 1, Theorem 1; reading 3b, W9). Small swings, small steps, CFR+ with players in turn. If only swing i is left,
    kappa_i = 1/2 + beta_i - sum over k of beta_k / (4 - (s_k / s_i)^2),    beta_k = |x|^2 (1.p_k)^2 + |y|^2 (1.q_k)^2,
its angle goes like (size of the sums)^(-(1 + kappa_i)/2). Below kappa = -1 it feeds itself.
THE DIAL. s_1/s_2 a little under 2 makes kappa_2 as low as you like, a little over 2 as high. beta_1, how uneven the solution is along the
fast swing, sets how near to 2 that has to be.
HOW LARGE IT STAYS (T3, for d = 2 - s_1/s_2 small, nothing cut). The slow swing z_2 drags the fast one along, z_1 = v exp(2i phi_2), with
    v = (d - sqrt(d^2 + 3/4 beta_1 N)) / (3/2 sqrt(beta_1)),   N = |z_1|^2 + |z_2|^2.
Feeding works through v, which grows more slowly than N, damping doesn't. They meet at about 0.43 (4 - s_1^2/s_2^2) / sqrt(beta_1) for
kappa = -3. So a swing far smaller than that is needed to see the law's power, and a share comes to 0 only if this angle is large enough.
EXACTLY 1 : 2, `table(ratio=2)`. The law has no number there, but this does: the two swings lock in phase, the fast one's square at half of the
slow one's, and small ones are always fed if beta_1 > 0. They stay at an angle of about 0.1 sqrt(beta_1). In Kitsugi's 3x3 game, the one
that is proved to swing for ever, it tells .068 and .047, and after three million passes the run stands at .064 and .045, still growing.
WHO GETS THERE. With the slow swing left the fast one dies. With the fast one left the slow one dies, too, if beta_1 < 1/2 + 0.8 beta_2 +
1/4 beta_3. `table` avoids that (margin), but then it gains only like a small power of the sums. So from the usual start the first passes
decide for a long time. `on_swing` settles it.
PREDICTION. If the rule plays from R + theta r (r the last regrets), a pass takes theta h^2 off a swing, and the sums grow by
(1 - 2 theta) |r|^2 + theta |change of r|^2, exactly. So feeding is weaker by 1 - 2 theta and gone at 1/2.
"""
import sys
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th_games as G                                              # noqa: E402
import numpy as np                                                # noqa: E402
from scipy.integrate import solve_ivp                             # noqa: E402
from scipy.optimize import brentq                                 # noqa: E402

Table = namedtuple("Table", "game x y speeds beta kappa p q")
THIRD = 0.3                                                       # speed of the third swing, and of each further one by the one before


def shares(speeds):
    """g[i, k] = s_i^2 / (4 s_i^2 - s_k^2)"""
    s2 = np.asarray(speeds, float) ** 2
    with np.errstate(divide="ignore"):                            # exactly 1 : 2 is allowed here
        return s2[:, None] / (4 * s2[:, None] - s2)


def kappas(speeds, beta):
    g = np.where(np.asarray(beta) > 0, shares(speeds), 0.0)
    return 0.5 + beta - (g @ beta - np.diag(g) * beta)


def directions(n, rng, least, margin):
    """A solution (x, y) and for each swing a pair of directions, all orthonormal, such that the slow swing gets in from everywhere"""
    g = shares(np.r_[2.0, THIRD ** np.arange(n - 2.0)])
    while True:
        x, y = rng.dirichlet(np.full(n, 3.0)), rng.dirichlet(np.full(n, 3.0))
        if min(x.min(), y.min()) < least:
            continue
        p, q = (np.linalg.svd(v[None])[2][1:].T @ np.linalg.qr(rng.normal(size=(n - 1, n - 1)))[0] for v in (x, y))
        beta = (x @ x) * p.sum(0) ** 2 + (y @ y) * q.sum(0) ** 2
        if beta[0] - g[0, 1:] @ beta[1:] - 0.5 - 2 * beta[1] * g[0, 1] > margin:
            return x, y, p, q, beta


def table(kappa=None, ratio=None, n=3, seed=0, even=False, least=0.08, margin=0.1):
    """kappa: of the slow swing, or ratio: of the first two speeds. The slow swing's speed is 1. The seed fixes solution and directions, so
    arms with one seed differ in the ratio only (and with even=True in solution and directions). least: smallest share of a move"""
    rng = np.random.default_rng(seed)
    x, y, p, q, beta = directions(n, rng, least, margin)
    rest = THIRD ** np.arange(n - 2.0)
    if ratio is None:
        far = 0.5 + beta[1] - (beta[2:] / (4 - rest[1:] ** 2)).sum()
        if even or beta[0] / (far - kappa) >= 4:
            raise ValueError("no ratio gives this kappa with these directions")
        ratio = float(np.sqrt(4 - beta[0] / (far - kappa)))
    if even:
        x = y = np.full(n, 1 / n)
        p, q = (np.linalg.svd(x[None])[2][1:].T @ np.linalg.qr(rng.normal(size=(n - 1, n - 1)))[0] for _ in (0, 1))
        beta = np.zeros(n - 1)
    s = np.r_[ratio, rest]
    return Table(G.Game.matrix((p * s) @ q.T, f"table-{n}-{seed}-{ratio:.5f}{'-even' * even}"), x, y, s, beta, kappas(s, beta), p, q)


def on_swing(t, angle=0.01, step=0.1, k=1):
    """Regret sums (by sequence) at balance except for swing k, which stands at `angle`, and so large that it takes the step h = step"""
    size = t.speeds[k] * np.linalg.norm(t.x) * np.linalg.norm(t.y) / step
    return [np.r_[0.0, size / np.linalg.norm(v) * (v / np.linalg.norm(v) + angle * d)] for v, d in ((t.x, t.p[:, k]), (t.y, 0 * t.q[:, k]))]


def balance(t, square):
    """Where |z_1|^2 + |z_2|^2 = square: (|z_2|^2, d ln square / d ln (size of the sums)), the fast swing dragged along by the slow one"""
    d, b, g = 2 - t.speeds[0] / t.speeds[1], t.beta, shares(t.speeds / t.speeds[1])
    v = np.sqrt(b[0]) * square / 2 / (abs(d) + np.sqrt(d * d + 0.75 * b[0] * square))         # the size of the fast one
    slow, fast = square - v * v, v * v
    part = 4 * fast / (slow + 4 * fast)                           # of the sums' growth: the fast swing's
    feed = np.sqrt(b[0]) * v * slow / (square * (slow + 4 * fast)) * (1 if d >= 0 else -1)    # beyond 1 : 2 it stands the other way round
    own = 0.5 + b[1] - b[0] / 16 - g[1, 2:] @ b[2:], 0.5 + b[0] - g[0, 1:] @ b[1:]
    damp = slow * (1 + own[0] * (1 - part) + (1 + 2 * b[1] * g[0, 1]) * part) + fast * (1 + own[1] * part + (1 + b[0] / 8) * (1 - part))
    return slow, feed - damp / square


def course(t, angle, step, passes, theta=0.0):
    """From a start on the slow swing (`on_swing`) and with a share theta of prediction: its angle after each of the passes (rising)"""
    def split(square):                                            # the parts of |z_2|^2 and |z_1|^2 in N, and d ln N / d ln (size of the sums)
        if not t.beta[0]:
            return 1.0, 0.0, -1.5
        square = max(square, 1e-30)
        slow, up = balance(t, square)
        return slow / square, 1 - slow / square, up

    def rate(ln_t, y):
        slow, fast, up = split(np.exp(y[0]))
        pace = step ** 2 * np.exp(ln_t - 2 * y[1]) * (slow + 4 * fast)            # of the turning, squared, per ln t
        grow = (1 - 2 * theta) * pace * np.exp(y[0]) / 4
        return [up * grow - 2 * theta * pace, grow]
    r = solve_ivp(rate, (0, np.log(passes[-1])), [2 * np.log(angle), 0.0], method="LSODA", t_eval=np.log(passes), rtol=1e-6, atol=1e-8)
    return np.array([np.exp(v / 2) * np.sqrt(split(np.exp(v))[0]) for v in r.y[0]])


def _end(t):
    """The square at which feeding and damping meet, 0 if the swing dies"""
    if t.speeds[0] > 2 * t.speeds[1] or not t.beta[0] or balance(t, 1e-12)[1] <= 0:
        return 0.0
    return brentq(lambda u: balance(t, u * u)[1], 1e-6, 1e4) ** 2


def held(t):
    """The angle at which the slow swing stays, 0 if it dies. An upper limit if a share comes to 0 before"""
    end = _end(t)
    return float(np.sqrt(balance(t, end)[0])) if end else 0.0


def dose(t, square=0.0, times=None):
    """The share of prediction above which the slow swing dies. With `square`, the swing's angle squared at some pass, and `times`: above
    which it is dead after that many times the passes (the square falls by 8 theta for each factor e in the sums, they grow like sqrt(T))"""
    end = _end(t)
    c = max(u * u * balance(t, u * u)[1] for u in np.linspace(1e-6, np.sqrt(end), 200)) / 8 if end else 0.0
    return c / (1 + 2 * c) + (square / (4 * np.log(times)) if times else 0.0)


def two_steps(seed):
    """Critique 1's random tree: each player chooses twice, two moves each time, and sees nothing of the other. One solution, all shares
    from 0.2 to 0.8, value 0, normal payoffs otherwise"""
    rng = np.random.default_rng(seed)
    s = rng.uniform(.2, .8, 6)
    x, y = (np.array([a * b, a * (1 - b), (1 - a) * c, (1 - a) * (1 - c)]) for a, b, c in (s[:3], s[3:]))
    A = rng.normal(size=(4, 4))
    A = A - np.outer(np.ones(4), x @ A)
    A = A - np.outer(A @ y, np.ones(4))
    twice = lambda p, end: G.Decision(p, "first", {i: G.Decision(p, f"after {i}", {j: end(2 * i + j) for j in (0, 1)}) for i in (0, 1)})
    return G.Game.from_tree(twice(0, lambda k: twice(1, lambda m: G.End(float(A[k, m])))), f"two-steps-{seed}")
